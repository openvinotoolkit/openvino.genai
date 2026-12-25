// SPDX-License-Identifier: Apache-2.0
// Standalone diagnostic only. No callbacks, counters or CL dependencies in the GenAI patch.
#pragma once
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include <openvino/runtime/remote_context.hpp>
#include <openvino/runtime/intel_gpu/remote_properties.hpp>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <opencl/source/tracing/tracing_api.h>

namespace observation {
using Json = nlohmann::json;
using Address = uintptr_t;
struct Allocation {
    Address id;
    cl_context ctx;
    std::string kind, phase;
    cl_mem_flags flags;
    size_t refs=1;
    bool usm_confirmed=false;
    size_t physical_range=0;
    size_t actual=0;
    std::string tag;
    std::map<std::string,std::map<std::string,size_t>> kernels;
    std::map<std::string,size_t> transfer_bytes;
};

struct Kernel {
    std::string name;
    std::map<unsigned,size_t> args;
};

struct Recorder {
    std::mutex mu;
    std::string phase="load";
    size_t tensor_size=0;
    std::vector<Allocation> watched;
    std::map<cl_kernel,Kernel> kernels;
    std::map<std::string,std::map<std::string,size_t>> bytes;
    std::map<std::string,std::map<std::string,size_t>> sizes;
    std::map<std::string,size_t> dispatches;
    std::map<std::string,size_t> topk_launches;
    std::map<std::string,std::map<std::string,size_t>> stage_copies;
    std::atomic<bool> lost{false};
    size_t aliases=0;
    static constexpr size_t missing=size_t(-1);

    std::map<Address,Allocation> pending;
    std::map<Address,size_t> indices;
    size_t find(const void* p) const {
        if (!p || !indices.size()) return missing;
        auto ptr=Address(p);
        auto it=indices.upper_bound(ptr);
        if (it==indices.begin()) return missing;
        --it;
        const auto& a=watched[it->second];
        return a.refs && (ptr==a.id || (a.kind!="cl_buffer" && ptr-a.id<a.actual))
              ? it->second:missing;
    }
    void watch(const char* name,void* p, size_t n) {
        std::lock_guard lock(mu);
        bind(name,p,n);
    }
    void bind(const char* name,const void* p,size_t n) {
        auto it=pending.find(Address(p));
        if (it==pending.end()) {
            if(auto i=find(p);i!=missing && watched[i].tag==name)return;
            lost=true;
            return;
        }
        auto a=std::move(it->second);
        pending.erase(it);
        a.tag=name;
        if (a.actual<n) lost=true;
        indices[a.id]=watched.size(); watched.push_back(std::move(a));
    }
    void alloc(const void* p,cl_context ctx,const std::string& kind,size_t n,cl_mem_flags flags=0) {
        if (!p) return;
        bytes[phase][kind]+=n;
        if (n>=tensor_size) ++sizes[phase][kind+":"+std::to_string(n)];
        if (n>=4096) {
            auto a=Allocation{Address(p),ctx,kind,phase,flags}; a.actual=n;
            pending[a.id]=std::move(a);
        }
    }
    void refs(const void* p,int delta) {
        auto i=find(p);
        if(i!=missing) {
            auto& a=watched[i];
            if (!delta || !(a.refs+=delta)) { a.refs=0; indices.erase(a.id); }
        } else if(auto it=pending.find(Address(p));it!=pending.end()){
            if (!delta || !(it->second.refs+=delta)) pending.erase(it);
        }
    }
    void transfer(const void* p,size_t n,const char* op) {
        auto i=find(p);
        if (i!=missing) watched[i].transfer_bytes[phase+":"+op]+=n?n:watched[i].actual;
        else if(auto it=pending.find(Address(p));it!=pending.end())
            it->second.transfer_bytes[phase+":"+op]+=n?n:it->second.actual;
    }
    void copy(const void* src,const void* dest,size_t n) {
        auto i=find(src);
        if(i==missing || watched[i].kind!="host")return;
        const auto source=watched[i].tag;
        if(!source.starts_with("key_cache.") && !source.starts_with("value_cache."))return;
        auto j=find(dest);
        if(j==missing && pending.count(Address(dest))) {
            const auto tag="scratch."+source.substr(0,source.find('.'))+"."+std::to_string(watched.size());
            bind(tag.c_str(),dest,n);
            j=find(dest);
        }
        if(j!=missing)stage_copies[phase+":"+source][watched[j].tag]+=n;
    }
    void arg(cl_kernel h,unsigned pos,const void* p) {
        auto& k=kernels[h];
        auto i=find(p);
        if (i==missing) k.args.erase(pos);
        else k.args[pos]=i;
    }
    void launch(cl_kernel h) {
        ++dispatches[phase];
        auto& k=kernels[h];
        if (k.name.find("topk")!=std::string::npos) ++topk_launches[phase+":"+k.name];
        for (auto [pos,i]: k.args) {
            if (watched[i].refs) ++watched[i].kernels[phase][(k.name.empty()?"unknown":k.name)+"/arg"+std::to_string(pos)];
        }
    }
    template<class T> static T result(cl_callback_data* d) {
        T x{};
        std::memcpy(&x,d->functionReturnValue,sizeof(x));
        return x;
    }
    static size_t box(const size_t* region) { return region[0]*region[1]*region[2]; }

    // Record successful CL calls on exit, without calling the driver inside its callback.
    void record(ClFunctionId id,cl_callback_data* d) {
        if (d->site!=CL_CALLBACK_SITE_EXIT || !d->functionReturnValue) return;
        std::lock_guard lock(mu);
#define EV(name) case CL_FUNCTION_cl##name: { \
        auto& p=*static_cast<const cl_params_cl##name*>(d->functionParams);
#define OK(name) EV(name) if (result<cl_int>(d)!=CL_SUCCESS) break;
#define END break; }
#define BUFFER(name) EV(name) alloc(result<cl_mem>(d),*p.context,"cl_buffer",*p.size,*p.flags); END
#define USM(name,kind) EV(name) alloc(result<void*>(d),*p.context,kind,*p.size); END
#define COPY(name) OK(name) copy(*p.srcPtr,*p.dstPtr,*p.size); transfer(*p.srcPtr,*p.size,#name); transfer(*p.dstPtr,*p.size,#name); END
#define FREE(name) OK(name) refs(*p.ptr,0); END
        switch (id) {
        BUFFER(CreateBuffer)
        BUFFER(CreateBufferWithProperties)
        BUFFER(CreateBufferWithPropertiesINTEL)
        USM(HostMemAllocINTEL,"host")
        USM(DeviceMemAllocINTEL,"device")
        USM(SharedMemAllocINTEL,"shared")
        FREE(MemFreeINTEL)
        FREE(MemBlockingFreeINTEL)
        OK(RetainMemObject) refs(*p.memobj,1); END
        OK(ReleaseMemObject) refs(*p.memobj,-1); END
        EV(CreateSubBuffer) if(find(*p.buffer)!=missing && result<cl_mem>(d)) ++aliases; END
        EV(CreateKernel) if(auto h=result<cl_kernel>(d)) kernels[h]=Kernel{*p.kernelName}; END
        EV(CloneKernel) if(auto h=result<cl_kernel>(d)) kernels[h]=kernels[*p.sourceKernel]; END
        OK(SetKernelArg)
            void* v=nullptr;
            if (*p.argValue && *p.argSize==sizeof(v)) std::memcpy(&v,*p.argValue,sizeof(v));
            arg(*p.kernel,*p.argIndex,v);
        END
        OK(SetKernelArgMemPointerINTEL) arg(*p.kernel,*p.argIndex,*p.argValue); END
        OK(SetKernelArgSVMPointer) arg(*p.kernel,*p.argIndex,*p.argValue); END
        OK(EnqueueNDRangeKernel) launch(*p.kernel); END
        OK(EnqueueNDCountKernelINTEL) launch(*p.kernel); END
        COPY(EnqueueMemcpyINTEL)
        COPY(EnqueueSVMMemcpy)
        OK(EnqueueCopyBuffer) transfer(*p.srcBuffer,*p.cb,"copy"); transfer(*p.dstBuffer,*p.cb,"copy"); END
        OK(EnqueueCopyBufferRect) transfer(*p.srcBuffer,box(*p.region),"rect"); transfer(*p.dstBuffer,box(*p.region),"rect"); END
        OK(EnqueueReadBuffer) transfer(*p.buffer,*p.cb,"read"); transfer(*p.ptr,*p.cb,"read"); END
        OK(EnqueueWriteBuffer) transfer(*p.buffer,*p.cb,"write"); transfer(*p.ptr,*p.cb,"write"); END
        OK(EnqueueReadBufferRect) transfer(*p.buffer,box(*p.region),"read_rect"); transfer(*p.ptr,box(*p.region),"read_rect"); END
        OK(EnqueueWriteBufferRect) transfer(*p.buffer,box(*p.region),"write_rect"); transfer(*p.ptr,box(*p.region),"write_rect"); END
        EV(EnqueueMapBuffer) if (result<void*>(d)) transfer(*p.buffer,*p.cb,"map"); END
        OK(EnqueueMigrateMemINTEL) transfer(*p.ptr,*p.size,"migrate"); END
        OK(EnqueueMigrateMemObjects)
            for (cl_uint j=0;j<*p.numMemObjects;++j) transfer((*p.memObjects)[j],0,"migrate");
        END
        default: break;
        }
#undef FREE
#undef COPY
#undef USM
#undef BUFFER
#undef END
#undef OK
#undef EV
    }
    static void callback(ClFunctionId f,cl_callback_data* data,void* ctx) noexcept {
        auto& r=*static_cast<Recorder*>(ctx);
        try { r.record(f,data); } catch (...) { r.lost=true; }
    }
    Json dump() const {
        Json a=Json::array();
        for(auto& t:watched)
            a.push_back({{"tag",t.tag},{"bytes",t.actual},{"kind",t.kind},{"phase",t.phase},{"flags",t.flags},{"live",t.refs!=0},
                         {"usm_confirmed",t.usm_confirmed},{"queried_bytes",t.physical_range},
                         {"kernels",t.kernels},{"transfer_bytes",t.transfer_bytes}});
        return {{"large_allocation_threshold",tensor_size},{"matched_allocations",a},{"calls_lost",lost.load()},
                {"large_allocations",sizes},{"gross_bytes",bytes},{"dispatches",dispatches},{"subbuffers",aliases},
                {"topk",topk_launches},{"scratch_transfers",stage_copies}};
    }
};
} // namespace observation

class Observer {
    observation::Recorder r;
    bool started=false, enabled=false, complete=false;
    std::string driver;
    cl_tracing_handle handle=nullptr;
    decltype(&clDisableTracingINTEL) disable=nullptr;
    decltype(&clDestroyTracingHandleINTEL) destroy=nullptr;
    clGetMemAllocInfoINTEL_fn info=nullptr;
    static void require(bool ok,const std::string& what) {
        if (!ok) throw std::runtime_error("OpenCL tracing unavailable or incomplete: "+what);
    }
    template<typename T> static T symbol(const char* name) {
#ifdef _WIN32
        static auto loader=LoadLibraryExW(L"OpenCL.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        T v=loader ? reinterpret_cast<T>(GetProcAddress(loader,name)) : nullptr;
#else
        static auto loader=dlopen("libOpenCL.so.1",RTLD_NOW|RTLD_LOCAL);
        T v=loader ? reinterpret_cast<T>(dlsym(loader,name)) : nullptr;
#endif
        require(v!=nullptr,name);
        return v;
    }
    void stop() noexcept {
        if (enabled && disable(handle)!=CL_SUCCESS) r.lost=true;
        enabled=false;
        if (handle && destroy && destroy(handle)!=CL_SUCCESS) r.lost=true;
        handle=nullptr;
    }
public:
    Observer()=default;
    Observer(const Observer&)=delete;
    ~Observer() { stop(); }
    void start(const ov::RemoteContext& context,size_t per_tensor) {
        using namespace ov::intel_gpu;
        started=true;
        auto p=context.get_params();
        require(p.at(context_type.name()).as<ContextType>()==ContextType::OCL,"stock context is not OpenCL");
        auto ctx=static_cast<cl_context>(p.at(ocl_context.name()).as<void*>());
        auto context_info=symbol<decltype(&clGetContextInfo)>("clGetContextInfo");
        auto device_info=symbol<decltype(&clGetDeviceInfo)>("clGetDeviceInfo");
        auto resolve=symbol<decltype(&clGetExtensionFunctionAddressForPlatform)>("clGetExtensionFunctionAddressForPlatform");
        cl_device_id dev=nullptr;
        cl_platform_id platform=nullptr;
        size_t len=0;
        require(context_info(ctx,CL_CONTEXT_DEVICES,sizeof(dev),&dev,&len)==CL_SUCCESS &&
                len==sizeof(dev) && dev,"single context device");
        require(device_info(dev,CL_DEVICE_PLATFORM,sizeof(platform),&platform,nullptr)==CL_SUCCESS,"device platform");
        char version[512]={};
        require(device_info(dev,CL_DRIVER_VERSION,sizeof(version),version,nullptr)==CL_SUCCESS,"driver version");
        driver=version;
#define EXT(name) reinterpret_cast<decltype(&name)>(resolve(platform,#name))
        auto create=EXT(clCreateTracingHandleINTEL);
        auto point=EXT(clSetTracingPointINTEL);
        auto enable=EXT(clEnableTracingINTEL);
        disable=EXT(clDisableTracingINTEL);
        destroy=EXT(clDestroyTracingHandleINTEL);
        info=reinterpret_cast<clGetMemAllocInfoINTEL_fn>(resolve(platform,"clGetMemAllocInfoINTEL"));
#undef EXT
        require(create && point && enable && disable && destroy && info,"Intel tracing or USM query extension");
        r.tensor_size=per_tensor;
        require(create(dev,observation::Recorder::callback,&r,&handle)==CL_SUCCESS,"create handle");
#define F(fn) CL_FUNCTION_cl##fn
        const ClFunctionId events[]={F(CreateBuffer),F(CreateBufferWithProperties),F(CreateBufferWithPropertiesINTEL),
            F(HostMemAllocINTEL),F(DeviceMemAllocINTEL),F(SharedMemAllocINTEL),F(MemFreeINTEL),F(MemBlockingFreeINTEL),
            F(RetainMemObject),F(ReleaseMemObject),F(CreateSubBuffer),F(CreateKernel),F(CloneKernel),
            F(SetKernelArg),F(SetKernelArgMemPointerINTEL),F(SetKernelArgSVMPointer),F(EnqueueNDRangeKernel),
            F(EnqueueNDCountKernelINTEL),F(EnqueueMemcpyINTEL),F(EnqueueSVMMemcpy),F(EnqueueCopyBuffer),
            F(EnqueueCopyBufferRect),F(EnqueueReadBuffer),F(EnqueueWriteBuffer),F(EnqueueReadBufferRect),
            F(EnqueueWriteBufferRect),F(EnqueueMapBuffer),F(EnqueueMigrateMemINTEL),F(EnqueueMigrateMemObjects)};
#undef F
        for (auto id:events) require(point(handle,id,CL_TRUE)==CL_SUCCESS,"trace point "+std::to_string(id));
        require(enable(handle)==CL_SUCCESS,"enable");
        enabled=true;
    }
    void watch(const char* name,void* p,size_t n){ if(enabled)r.watch(name,p,n); }
    void phase(const char* name) {
        if (!enabled) return;
        std::lock_guard lock(r.mu);
        r.phase=name;
    }
    void finish() {
        if (!enabled) return;
        stop();
        // After synchronous steps and before pipe destruction, query the actual live USM allocation.
        for(auto& a:r.watched) {
            if ((a.kind!="host" && a.kind!="device") || !a.refs) continue;
            void* base=nullptr;
            auto ptr=reinterpret_cast<void*>(a.id);
            cl_unified_shared_memory_type_intel type=0;
            auto get=[&](cl_mem_info_intel what,auto& v) {
                return info(a.ctx,ptr,what,sizeof(v),&v,nullptr)==CL_SUCCESS;
            };
            a.usm_confirmed=get(CL_MEM_ALLOC_TYPE_INTEL,type) && get(CL_MEM_ALLOC_BASE_PTR_INTEL,base)
                && get(CL_MEM_ALLOC_SIZE_INTEL,a.physical_range) && a.physical_range>=a.actual && base==ptr
                && type==(a.kind=="host" ? CL_MEM_TYPE_HOST_INTEL : CL_MEM_TYPE_DEVICE_INTEL);
        }
        complete=!r.lost;
    }
    nlohmann::json report() {
        stop();
        if (!started) return nullptr;
        auto data=r.dump();
        data["complete"]=complete;
        data["driver"]=driver;
        return data;
    }
};
