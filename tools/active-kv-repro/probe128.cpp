// SPDX-License-Identifier: Apache-2.0
// Run a single cold VLMPipeline request via the real continuous-batching adapter.
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
#include <nlohmann/json.hpp>
#include <openvino/openvino.hpp>
#include <openvino/genai/visual_language/pipeline.hpp>
#include <openvino/genai/continuous_batching_pipeline.hpp>
#include <numeric>
#include <openvino/genai/version.hpp>
#include "observer.hpp"
#include "memory.hpp"

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static size_t number(const std::string& s) {
    size_t n;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != std::errc{} || r.ptr != s.data()+s.size())
        throw std::runtime_error("Expected an unsigned decimal number");
    return n;
}

static json modules() {
    std::set<std::string> paths;
#ifdef _WIN32
    for (auto name : {L"openvino.dll", L"openvino_genai.dll", L"openvino_tokenizers.dll",
                      L"openvino_intel_gpu_plugin.dll", L"openvino_intel_cpu_plugin.dll", L"OpenCL.dll"}) {
        auto h = GetModuleHandleW(name);
        wchar_t s[32768];
        if (h && GetModuleFileNameW(h, s, 32768)) {
            auto u = std::filesystem::path(s).u8string();
            paths.emplace(u.begin(), u.end());
        }
    }
#else
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line); )
        if (line.find("/libopenvino") != std::string::npos && line.find(".so") != std::string::npos)
            paths.emplace(line.substr(line.find('/')));
#endif
    return paths;
}


#include <thread>
#include <atomic>
#include <algorithm>
#include <mutex>
struct Watch {
    Memory m;
    std::atomic<bool> running{false};
    std::thread t;
    json& out;
    json peak = json::object();
    std::mutex mtx;
    size_t ns=0;
    explicit Watch(json& o):out(o){}
    void start(ov::Core& core,const std::string& dev) {
        m.open(core,dev,out);
        if (!out.contains("adapter_luid")) throw std::runtime_error("DXGI attribution required");
        snap(0);
        running=true;
        t=std::thread([this]{
            while(running) {
                update();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
    }
    json update() {
        std::lock_guard l(mtx);
        json x;
        m.sample(0,x); if(!x.contains("wddm"))return {};
        json a=x["wddm"].back();
        MEMORYSTATUSEX st{}; st.dwLength=sizeof(st);
        if(GlobalMemoryStatusEx(&st)) {
            a["system_used"]=st.ullTotalPhys-st.ullAvailPhys;
            a["available"]=st.ullAvailPhys;
            a["commit_free"]=st.ullAvailPageFile;
        }
        ++ns;
        for(auto key:{"local","nonlocal","working_set","private_commit","system_used"}) {
            const auto v=a.value(key,0ull);
            if(!peak.contains(key) || peak[key].get<unsigned long long>()<v)peak[key]=v;
        }
        return a;
    }
    void snap(size_t step) {
        auto a=update();
        if (!a.contains("local_budget") || !a.contains("available")) throw std::runtime_error("Lost memory accounting");
        a["step"]=step;
        out["wddm"].push_back(a);
        auto local=a["local"].get<unsigned long long>();
        auto budget=a["local_budget"].get<unsigned long long>();
        constexpr auto MiB=1024ull*1024;
        if (local+512*MiB>budget || local>23040*MiB)
            throw std::runtime_error("Probe guard: less than 512 MiB DXGI reserve or >22.5 GiB used by this process");
        if (a["available"].get<unsigned long long>()<8192*MiB || a["commit_free"].get<unsigned long long>()<8192*MiB)
            throw std::runtime_error("Probe guard: physical or commit reserve below 8 GiB");
    }
    ~Watch(){running=false; if(t.joinable())t.join();out["peak"]=peak; out["samples"]=ns;}
};

static json binds=json::array();
static std::vector<size_t> scheduled;
static size_t actual=0,hits=0;
static Observer* observer=nullptr;
static size_t step_index=0;
static Clock::time_point begin_infer;
static json plan;
static void budget(size_t gpu,size_t host,size_t stage,size_t topk,size_t cap,size_t phys,size_t commit,size_t maxalloc){
    plan={{"gpu_cache",gpu},{"host_cache",host},{"prefill_scratch",stage},{"topk_scratch",topk},{"available_gpu",cap},
          {"physical_free",phys},{"commit_free",commit},{"max_alloc",maxalloc}};
    std::cerr<<"ADMISSION "<<plan<<std::endl;
}
static void binding(const char* name, void* p,size_t n,const char* precision,const char* backing,const char* dims) {
    if(observer)observer->watch(name,p,n);
    binds.push_back({{"name",name},{"step",step_index},{"n",n},{"dtype",precision},{"type",backing},{"shape",dims}});
}
static void step_observed(size_t prompt,size_t cached,size_t n){
    actual=prompt; hits=cached; scheduled.push_back(n); ++step_index;
    if(step_index<=2 || step_index%64==0)
        std::cerr<<"STEP "<<step_index<<" n="<<n<<" cache_hit="<<hits<<" t_ms="
                 <<std::chrono::duration<double,std::milli>(Clock::now()-begin_infer).count()<<std::endl;
}
static std::string slurp(const std::filesystem::path& p) {
    std::ifstream f(p,std::ios::binary);
    if (!f) throw std::runtime_error("Unable to open input fixture");
    return std::string(std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>());
}
static void prepare(const std::filesystem::path& model,const std::filesystem::path& templ,
                    size_t count,const std::string& dest) {
    ov::genai::Tokenizer tk(model);
    auto t=slurp(templ);
    size_t split=t.find("[LEDGER]");
    if (split==std::string::npos) throw std::runtime_error("Template mismatch");
    auto pre=t.substr(0,split),post=t.substr(split+8);
    auto encode=[&](const std::string& s){return tk.encode(s,{{"add_special_tokens",false}}).input_ids;};
    std::vector<std::string> colors={"red","blue","green","brown","grey","white","black","silver","pink","purple","gold","yellow"};
    std::vector<std::string> goods={"paper","cotton","flour","linen","steel","copper","tin","books","canvas","silk","grain","wood","glass"};
    std::string data;
    std::vector<size_t> lens{0};
    uint32_t r=2759683;
    auto next=[&](){r=r*1664525u+1013904223u;return r;};
    for(size_t i=1;i<=count/14+100;i++){
        auto color=colors[next()%colors.size()], good=goods[next()%goods.size()];
        auto n=std::to_string(100u+next()%899u);
        data+="Record "+std::to_string(i)+": "+n+" boxes of "+good+" arrived at the "+color+" warehouse.\n";
        lens.push_back(data.size());
    }
    size_t rows=std::min(count/21,lens.size()-1);
    std::string body;
    for(int j=0;j<8;j++){
        body=data.substr(0,lens[rows]); auto size=encode(pre+body+post).get_size();
        if(size<=count && count-size<80)break;
        size_t guess=(rows*(count-42))/size;
        if(size>count && guess>=rows)guess=rows-1;
        rows=std::min(guess,lens.size()-1);
    }
    for(int j=0;j<256 && rows && encode(pre+body+post).get_size()>count;j++)body=data.substr(0,lens[--rows]);
    auto used=encode(pre+body+post).get_size();
    if(used>count || count-used>1024) throw std::runtime_error("Ledger size calibration failed");
    for(size_t i=used;i<count;i++)body+=" box";
    for(int j=0;j<6;++j){
        auto rendered=pre+body+post;
        auto ids=encode(rendered);
        if(ids.get_size()==count && ids.get_element_type()==ov::element::i64){
            std::ofstream f(dest,std::ios::binary); f<<rendered;f.close();
            std::ofstream b(dest+".ids",std::ios::binary);
            b.write(reinterpret_cast<const char*>(ids.data<const int64_t>()),ids.get_byte_size()); b.close();
            if(!f || !b)throw std::runtime_error("Prompt write failure");
            std::cout<<"Prepared "<<count<<" tokens, "<<rows<<" full records, "<<rendered.size()<<" bytes\n";
            return;
        }
        if (ids.get_size()>count && body.ends_with(" box"))body.resize(body.size()-4);
        else body+=" box";
    }
    throw std::runtime_error("Exact token count not achieved");
}


struct TokenClock final : ov::genai::StreamerBase {
    Observer& trace;
    std::vector<int64_t> tokens;
    std::vector<double> times;
    explicit TokenClock(Observer& o):trace(o){}
    ov::genai::StreamingStatus write(int64_t id) override {
        const auto now=Clock::now();
        times.push_back(std::chrono::duration<double,std::milli>(now-begin_infer).count());
        tokens.push_back(id);
        if (tokens.size()==1) {
            trace.phase("decode");
            std::cerr<<"FIRST_TOKEN ms="<<times.front()<<std::endl;
        }
        return ov::genai::StreamingStatus::RUNNING;
    }
    void end() override {}
};

static void run(char** a, json& out, Observer& obs) {
    const std::string device(a[2]), mode(a[8]);
    const auto cap=number(a[3]),banks=number(a[4]),target=number(a[6]),nout=number(a[7]);
    const bool trace=std::string(a[5])=="trace";
    const bool accelerated=mode=="staged";
    if(device.rfind("GPU.",0)!=0 || banks>10 || (!trace&&std::string(a[5])!="plain") ||
       (!accelerated && mode!="direct" && mode!="default") || (mode=="default")!=(banks==0) ||
       (cap!=131072 && cap!=524288) || nout<2 || nout>2048 || target<256 || target>cap-nout)
        throw std::runtime_error("Invalid controlled arm");

    ov::AnyMap language{ov::num_streams(1),ov::enable_profiling(false),ov::hint::enable_cpu_pinning(true)};
    if(banks) language.emplace("indexed_host_kv_pairs",size_t(banks));
    if(accelerated) language.emplace("GPU_ENABLE_QSA_HOST_KV",true);
    ov::genai::SchedulerConfig sc;
    sc.cache_size=0;
    sc.max_num_batched_tokens=2048;
    sc.max_num_seqs=1;
    sc.enable_prefix_caching=true;
    sc.use_cache_eviction=false;
    sc.use_sparse_attention=false;
    sc.dynamic_split_fuse=true;
    // Stock 128K preset leaves cache_interval_multiplier unset (automatic).
    if (cap != 131072 || target != 130560 || nout != 512)
        throw std::runtime_error("The 128K control requires 130560+512");
    sc.num_linear_attention_blocks=43;  // reserve the same 41 checkpoints plus two spare in both arms
    sc.num_kv_blocks=cap/16+64;
    ov::AnyMap props{ov::cache_dir(""),ov::hint::kv_cache_precision(ov::element::u4)};
    props.emplace("scheduler_config",sc);
    props.emplace("MODEL_PROPERTIES",ov::AnyMap{{"language_model",language}});
    out={{"device",device},{"context",cap},{"input_target",target},{"output_target",nout},{"host_banks",banks},
         {"trace_requested",trace},{"profile",a[8]},
         {"genai",ov::genai::get_version().buildNumber},{"ov",ov::get_openvino_version().buildNumber},
         {"settings",{{"cache_precision","u4"},{"mtp",false},{"expert_offload",false},
          {"batch",sc.max_num_batched_tokens},{"seqs",sc.max_num_seqs},{"cache_size",sc.cache_size},
          {"kv_blocks",sc.num_kv_blocks},{"la_blocks",sc.num_linear_attention_blocks},
          {"checkpoint_multiplier",sc.cache_interval_multiplier?std::to_string(*sc.cache_interval_multiplier):"auto"},
          {"reuse",sc.enable_prefix_caching},{"dynamic_split_fuse",sc.dynamic_split_fuse}}}};
    const auto prompt=slurp(a[9]);
    using Attach=void (*)(decltype(&binding),decltype(&step_observed),decltype(&budget));
    auto attach=reinterpret_cast<Attach>(GetProcAddress(GetModuleHandleW(L"openvino_genai.dll"),"probe_set_hooks"));
    out["observer_build"]=attach!=nullptr;
    if (!attach && trace)throw std::runtime_error("Trace requires the instrumented test build");
    observer=&obs;
    if (attach)attach(binding,step_observed,budget);
    ov::Core core;
    Watch watch(out);
    out["device_name"]=core.get_property(device,ov::device::full_name);
    if (core.get_property(device,ov::device::type)!=ov::device::Type::DISCRETE ||
        out["device_name"].get<std::string>().find("B60")==std::string::npos)
        throw std::runtime_error("Not the requested B60");
    watch.start(core,device);
    if (trace)obs.start(core.get_default_context(device),1024*1024);
    out["stage"]="compile_and_admit";
    std::cerr<<"Compiling on "<<out["device_name"]<<" banks="<<banks<<" profile="<<a[8]<<std::endl;
    out["modules"]=modules();
    const auto start=Clock::now();
    ov::genai::VLMPipeline pipe(std::filesystem::path(a[1]),device,props);
    out["load_ms"]=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    out["modules"]=modules();
    watch.snap(0);
    out["stage"]="render_check";
    auto tk=pipe.get_tokenizer();
    auto encoded=tk.encode(prompt,{{"add_special_tokens",false}});
    auto& ids=encoded.input_ids;
    auto ref=slurp(std::string(a[9])+".ids");
    if (ids.get_element_type()!=ov::element::i64 || ids.get_shape()!=ov::Shape{1,target} ||
        ref.size()!=ids.get_byte_size() || std::memcmp(ids.data<const int64_t>(),ref.data(),ref.size()))
        throw std::runtime_error("Preflight token IDs changed");
    out["input_ids_checked"]=ids.get_size();
    auto gen=pipe.get_generation_config();
    gen.do_sample=true;
    gen.temperature=1.0f; gen.top_p=.95f;gen.top_k=20;gen.min_p=0.f;
    gen.presence_penalty=0.f; gen.frequency_penalty=0.f; gen.repetition_penalty=1.f;
    gen.num_beams=gen.num_return_sequences=1;
    // As with a default application request, leave the runtime's seed unchanged and record it.
    gen.ignore_eos=false;
    gen.apply_chat_template=false;
    gen.max_new_tokens=nout;
    out["generation"]={{"seed",gen.rng_seed},{"sample",gen.do_sample},{"temperature",gen.temperature},
        {"top_p",gen.top_p},{"top_k",gen.top_k},{"min_p",gen.min_p},{"presence_penalty",gen.presence_penalty},
        {"frequency_penalty",gen.frequency_penalty},{"repetition_penalty",gen.repetition_penalty},
        {"ignore_eos",gen.ignore_eos},{"max_new",gen.max_new_tokens},{"apply_chat_template",gen.apply_chat_template}};

    out["stage"]="generate";
    auto recorder=std::make_shared<TokenClock>(obs);
    std::shared_ptr<ov::genai::StreamerBase> streamer=recorder;
    std::cerr<<"Loaded ms="<<out["load_ms"]<<" local="<<out["wddm"].back()["local"]<<" input="<<ids.get_size()<<std::endl;
    obs.phase("prefill");
    begin_infer=Clock::now();
    auto results=pipe.generate(prompt,std::vector<ov::Tensor>{},gen,streamer);
    out["elapsed_ms"]=std::chrono::duration<double,std::milli>(Clock::now()-begin_infer).count();
    obs.finish();
    watch.snap(scheduled.size());
    auto& m=results.perf_metrics;
    out["metrics"]={{"in",m.get_num_input_tokens()},{"out",m.get_num_generated_tokens()},
                    {"hits",m.get_num_prefix_cache_hit_tokens()},{"ttft_ms",m.get_ttft().mean},
                    {"generate_ms",m.get_generate_duration().mean},{"tpot_ms",m.get_tpot().mean},
                    {"decode_tps",m.get_throughput().mean},{"prepare_embeddings_ms",m.get_prepare_embeddings_duration().mean},
                    {"text_embedding_ms",m.get_text_embedding_duration().mean}};
    out["modules"]=modules();
    const auto& tokens=recorder->tokens;
    const auto& times=recorder->times;
    out["output_ids"]=tokens;
    out["delivery_ms"]=times;
    out["generated"]=tokens.size();
    if(tokens.size()<2 || times.back()<=times.front())throw std::runtime_error("Generation incomplete");
    out["ttft_ms"]=times.front();
    out["decode_tps"]=1000.0*(tokens.size()-1)/(times.back()-times.front());
    out["effective_pp"]=1000.0*ids.get_size()/times.front();
    auto accounted=std::accumulate(scheduled.begin(),scheduled.end(),size_t{0});
    out["forwarded"]=accounted;
    out["steps"]=scheduled.size();
    if(attach && (actual!=target || hits!=0 || accounted!=target+tokens.size()-1))
        throw std::runtime_error("Processed input or prefix mismatch");
    if(m.get_num_input_tokens()!=target || m.get_num_prefix_cache_hit_tokens()!=0 || m.get_num_generated_tokens()!=tokens.size())
        throw std::runtime_error("GenAI metrics do not agree with the input IDs or the output callbacks");
    auto answer=tk.decode(tokens,{{"skip_special_tokens",false}});
    auto pos=answer.find("</think>");
    out["thought_closed"]=pos!=std::string::npos;
    out["marker_any"]=answer.find("AMBER FALCON 7391")!=std::string::npos;
    std::string visible;
    if (pos!=std::string::npos) {
        visible=answer.substr(pos+8);
        visible.erase(0,visible.find_first_not_of(" \t\r\n"));
    }
    out["visible"]=visible;
    out["marker_final"]=visible.starts_with("AMBER FALCON 7391\n");
    out["stage"]="complete";
    if(tokens.size()!=nout)throw std::runtime_error("EOS before target output length");
    if(cap==524288 && target==523776 && !out["marker_final"].get<bool>())
        throw std::runtime_error("Early retrieval marker was not at start of final answer");
    out["ok"]=true;
}
int main(int argc, char** argv) {
    if (argc==2 && std::string(argv[1])=="--list-gpus") {
        try {
            ov::Core core;
            for (const auto& dev:core.get_available_devices()) {
                if (dev.rfind("GPU",0)==0) {
                    std::cout<<dev<<"  "<<core.get_property(dev,ov::device::full_name)
                             <<"  "<<core.get_property(dev,ov::device::type)<<'\n';
                }
            }
            return 0;
        } catch(const std::exception& e) {
            std::cerr<<e.what()<<'\n';
            return 1;
        }
    }
    if (argc==6 && std::string(argv[1])=="--prepare") {
        try {prepare(argv[2],argv[3],number(argv[4]),argv[5]);return 0;}
        catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
    }
    if (argc!=11) {
        std::cerr<<"probe MODEL_DIR GPU.1 CONTEXT BANKS plain|trace NIN NOUT default|direct|staged PROMPT OUTPUT.json\n";
        return 2;
    }
    json out;
    Observer obs;
    try { run(argv,out,obs); }
    catch (const std::exception& e) {
        out["ok"]=false;
        out["error"]=e.what();
        std::cerr<<e.what()<<'\n';
    }
    out["plan"]=plan;
    out["trace"]=obs.report();
    out["bindings"]=binds;out["scheduled"]=scheduled;if(!scheduled.empty()){out["actual_input"]=actual;out["reused"]=hits;}
    std::ofstream f(argv[10]);
    f<<out.dump(-1,' ',false,json::error_handler_t::replace)<<'\n';
    f.close();
    return f && out.value("ok",false)?0:1;
}
