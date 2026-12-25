// SPDX-License-Identifier: Apache-2.0
// Supplement CL calls with process-local WDDM snapshots. Never sample another process.
#pragma once
#include <nlohmann/json.hpp>
#include <openvino/openvino.hpp>
#ifdef _WIN32
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <psapi.h>
#include <cstring>

class Memory {
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
public:
    void open(ov::Core& core, const std::string& device, nlohmann::json& out) {
        try {
            auto lid=core.get_property(device,ov::device::luid);
            Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
            if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())))) return;
            for (UINT i=0;;i++) {
                Microsoft::WRL::ComPtr<IDXGIAdapter1> a;
                if (FAILED(factory->EnumAdapters1(i,a.GetAddressOf()))) return;
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(a->GetDesc1(&desc)) && !std::memcmp(&desc.AdapterLuid,lid.luid.data(),8)) {
                    if (SUCCEEDED(a.As(&adapter))) out["adapter_luid"]=lid.luid;
                    return;
                }
            }
        } catch (const ov::Exception&) {} // no attribution when the LUID cannot be read
    }
    void sample(size_t step, nlohmann::json& out) {
        if (!adapter) return;
        DXGI_QUERY_VIDEO_MEMORY_INFO local{}, host{};
        if (FAILED(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&local)) ||
            FAILED(adapter->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,&host))) return;
        nlohmann::json item{{"step",step},{"local",local.CurrentUsage},{"nonlocal",host.CurrentUsage},
                            {"local_budget",local.Budget}};
        PROCESS_MEMORY_COUNTERS_EX counters{};
        if (GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                                 sizeof(counters))) {
            item["working_set"]=counters.WorkingSetSize;
            item["private_commit"]=counters.PrivateUsage;
        }
        out["wddm"].push_back(item);
    }
};
#else
class Memory {
public:
    void open(ov::Core&, const std::string&, nlohmann::json&) {}
    void sample(size_t,nlohmann::json&) {}
};
#endif
