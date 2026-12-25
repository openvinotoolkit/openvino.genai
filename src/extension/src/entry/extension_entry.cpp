// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstring>
#include <memory>
#include <string>

#include "entry/composable_provider.hpp"
#include "entry/model_exporter.hpp"
#include "families/family_registry.hpp"
#include "openvino/core/version.hpp"
#include "openvino/genai/extension_sdk/extension_sdk.hpp"
#include "openvino/genai/extension_sdk/generic_pipeline_provider.hpp"
#include "openvino/genai/extension_sdk/model_exporter.hpp"

namespace {

using namespace ov::genai;

class GenAIExtensionModule final : public extension_sdk::IExtensionModule {
public:
    explicit GenAIExtensionModule(extension_sdk::IHostServices* host)
        : m_provider(host, pipeline::ext::builtin_families()),
          m_exporter(pipeline::ext::builtin_families(), host) {}

    const char* name() const noexcept override {
        return "openvino_genai_extension";
    }

    void* query_capability(extension_sdk::CapabilityId id) noexcept override {
        switch (id) {
        case extension_sdk::CapabilityId::GenericPipelineProvider:
            return m_provider.empty() ? nullptr : static_cast<extension_sdk::IGenericPipelineProvider*>(&m_provider);
        case extension_sdk::CapabilityId::ModelExporter:
            return m_exporter.empty() ? nullptr : static_cast<extension_sdk::IModelExporter*>(&m_exporter);
        default:
            return nullptr;
        }
    }

private:
    pipeline::ext::ComposablePipelineProvider m_provider;
    pipeline::ext::ComposableModelExporter m_exporter;
};

}  // namespace

extern "C" OV_GENAI_EXTENSION_EXPORT int ov_genai_query_extension(const OvGenaiExtensionHostInfo* host,
                                                                  OvGenaiExtensionManifest* out) noexcept {
    // `out->struct_size` is the capacity the caller provides, read on this side only: it must reach the first field that
    // is not part of the SPI 1.0 manifest before anything is written through `out`. On success the extension reports the
    // size it actually filled.
    if (!host || !out || host->struct_size < sizeof(OvGenaiExtensionHostInfo) ||
        out->struct_size < OV_GENAI_EXTENSION_MANIFEST_TARGET_VERSION_OFFSET || !host->services) {
        return OV_GENAI_EXT_ERR_BAD_ARGS;
    }
    // GA-12: reject an incompatible host before any C++ object is built from its services pointer. A mismatched host
    // (other SPI major, a host older than this extension's SPI minor, or another compile configuration) has a different
    // IHostServices vtable layout and a different std::string/container ABI, so constructing the module first would
    // cross an incompatible boundary and could corrupt memory instead of failing the handshake.
    if (host->spi_major != OV_GENAI_EXTENSION_SDK_SPI_MAJOR || host->spi_minor < OV_GENAI_EXTENSION_SDK_SPI_MINOR ||
        host->abi_tag == nullptr || std::strcmp(host->abi_tag, extension_sdk::abi_tag()) != 0) {
        return OV_GENAI_EXT_ERR_UNSUPPORTED;
    }
    // The appended field exists only when the caller's capacity reaches past it: an SPI 1.0 caller keeps a 72 byte
    // manifest and nothing is written beyond it.
    const bool has_target_version =
        out->struct_size >= OV_GENAI_EXTENSION_MANIFEST_TARGET_VERSION_OFFSET + sizeof(const char*);
    out->struct_size = has_target_version ? sizeof(OvGenaiExtensionManifest)
                                          : OV_GENAI_EXTENSION_MANIFEST_TARGET_VERSION_OFFSET;
    out->spi_major = OV_GENAI_EXTENSION_SDK_SPI_MAJOR;
    out->spi_minor = OV_GENAI_EXTENSION_SDK_SPI_MINOR;
    out->abi_tag = extension_sdk::abi_tag();
    out->name = "openvino_genai_extension";
    out->version = "1";
#ifdef GENAI_EXT_RUNTIME_EXTENSION_SONAME
    static const char* const kRuntimeExtensionSonames[] = {GENAI_EXT_RUNTIME_EXTENSION_SONAME};
    out->runtime_extension_sonames = kRuntimeExtensionSonames;
    out->runtime_extension_count = 1;
    if (has_target_version) {
        static const std::string kTargetOvVersion =
            std::to_string(OPENVINO_VERSION_MAJOR) + "." + std::to_string(OPENVINO_VERSION_MINOR);
        out->runtime_extension_target_version = kTargetOvVersion.c_str();
    }
#else
    out->runtime_extension_sonames = nullptr;
    out->runtime_extension_count = 0;
    if (has_target_version) {
        out->runtime_extension_target_version = nullptr;
    }
#endif
    try {
        out->module = new GenAIExtensionModule(host->services);
    } catch (...) {
        return OV_GENAI_EXT_ERR_INTERNAL;
    }
    out->destroy = [](extension_sdk::IExtensionModule* module) {
        delete static_cast<GenAIExtensionModule*>(module);
    };
    return OV_GENAI_EXT_OK;
}
