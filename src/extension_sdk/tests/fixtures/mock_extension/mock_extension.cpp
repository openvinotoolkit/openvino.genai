// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Minimal GenAI extension used by the host tests. Behavior is selected at compile time:
//   MOCK_TASK              task name served (default "ext_echo")
//   MOCK_BAD_SPI           reports SPI major + 1
//   MOCK_BAD_ABI           reports a wrong abi_tag
//   MOCK_NO_GENAI_ENTRY    does not export ov_genai_query_extension
//   MOCK_OV_CREATE_EXTENSIONS  also exports the OpenVINO `create_extensions` entry (empty list)
//   MOCK_OV_FAIL           also exports `ov_create_runtime_extensions` that fails the OpenVINO handshake
//   MOCK_OV_QUERY_ONLY     also exports `ov_query_runtime_extension` (fails the OpenVINO handshake)
//   MOCK_NO_PROVIDER       does not offer the GenericPipelineProvider capability
//   MOCK_NO_TASKS          offers a GenericPipelineProvider that declares no task
//   MOCK_DUP_TASK          the Provider declares its task twice: a duplicate registration inside one extension
//   MOCK_EXPORT_TYPE       also offers the ModelExporter capability for this model type
//   MOCK_DEP_SONAME        declares this library as a Runtime extension dependency in the manifest
//   MOCK_DEP_LINKED        also references a symbol of that library, so it is a DT_NEEDED of this one
//   MOCK_DEP_MODULE        Windows only, with MOCK_FORWARD_OV_ENTRY: module name that defines create_extensions
//   MOCK_UNDEFINED_SYMBOL  references a function that nothing provides (RTLD_NOW must reject the load)
//   MOCK_NAME              manifest `name` (default "mock_extension"); two libraries with the same name are a conflict
//   MOCK_TARGET_VERSION    manifest `runtime_extension_target_version` (default: field left null)
//   MOCK_LEGACY_MANIFEST   reports a SPI 1.0 `struct_size` (before the target version field) and leaves it null

#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "openvino/core/extension.hpp"
#if defined(HAVE_OV_EXTENSION_ABI)
#    include "openvino/core/extension_abi.h"  // test only: the OpenVINO side of the dual-entry mocks
#endif
#include "openvino/genai/dev/generic_streamer.hpp"  // header only use: GenericStreamerCallback type
#include "openvino/genai/extension_sdk/extension_sdk.hpp"
#include "openvino/genai/extension_sdk/generic_pipeline_provider.hpp"
#include "openvino/genai/extension_sdk/model_exporter.hpp"
#include "openvino/runtime/tensor.hpp"

#ifndef MOCK_TASK
#    define MOCK_TASK "ext_echo"
#endif

#ifndef MOCK_NAME
#    define MOCK_NAME "mock_extension"
#endif

// The OpenVINO entry points below need the OpenVINO developer header above: only the builds that have it export them.
#if !defined(HAVE_OV_EXTENSION_ABI)
#    ifdef MOCK_OV_CREATE_EXTENSIONS
#        undef MOCK_OV_CREATE_EXTENSIONS
#    endif
#    ifdef MOCK_OV_FAIL
#        undef MOCK_OV_FAIL
#    endif
#    ifdef MOCK_OV_QUERY_ONLY
#        undef MOCK_OV_QUERY_ONLY
#    endif
#endif

// Both functions are DEFINED elsewhere: libmock_rt_ext.dll/.so (MOCK_DEP_LINKED) or nowhere at all
// (MOCK_UNDEFINED_SYMBOL). Declaring them with OV_GENAI_EXTENSION_EXPORT was wrong twice: __declspec(dllexport) turns a
// declaration into an export of a symbol this library does not define (a link error on Windows), and a POSIX build has
// no need for anything but the plain declaration.
#if defined(_WIN32)
#    define MOCK_IMPORTED_SYMBOL __declspec(dllimport)
#else
#    define MOCK_IMPORTED_SYMBOL
#endif
#ifdef MOCK_DEP_LINKED
extern "C" MOCK_IMPORTED_SYMBOL int mock_unrelated_symbol();
#    ifdef MOCK_FORWARD_OV_ENTRY
#        if defined(_WIN32)
// Windows: this DLL must EXPORT create_extensions, and GetProcAddress() searches one module only -- never its
// dependencies -- so linking the import library of the dependency is not enough. The linker export directive defines no
// body: it forwards the export to the copy inside the dependency (which the import library loads), and the forwarder
// then has an export in its own export directory. The declaration is openvino/core/extension.hpp's (dllimport in a
// consumer), so it is not repeated here: a redeclaration would be a C4273 inconsistency.
#            if !defined(MOCK_DEP_MODULE)
#                error "MOCK_FORWARD_OV_ENTRY on Windows needs MOCK_DEP_MODULE: the module that defines create_extensions"
#            endif
#            pragma comment(linker, "/export:create_extensions=" MOCK_DEP_MODULE ".create_extensions")
#        else
// The reference below is the only thing that keeps the dependency in the dynamic section: this library has no GenAI
// entry, so the mock never calls it.
extern "C" __attribute__((visibility("default"))) void create_extensions(std::vector<ov::Extension::Ptr>& ext);
#        endif
#    endif
#endif
#ifdef MOCK_UNDEFINED_SYMBOL
extern "C" MOCK_IMPORTED_SYMBOL int mock_function_nobody_provides();
#endif

namespace {

using namespace ov::genai::extension_sdk;

struct NotCanonical {
    int value = 1;
};

// Output tensors own their memory through a custom allocator implemented inside this library.
class CountingAllocator {
public:
    void* allocate(size_t bytes, size_t) const {
        return ::operator new(bytes);
    }
    void deallocate(void* ptr, size_t, size_t) const noexcept {
        ::operator delete(ptr);
    }
    bool is_equal(const CountingAllocator&) const noexcept {
        return true;
    }
};

class EchoRunner final : public IGenericRunner {
public:
    EchoRunner(std::string device, const ov::AnyMap& props) : m_device(std::move(device)), m_props(props) {}

    ov::AnyMap generate(const ov::AnyMap& in) override {
        ov::AnyMap out;
        out["device"] = m_device;
        std::vector<std::string> keys;
        for (const auto& kv : m_props) {
            keys.push_back(kv.first);
        }
        out["prop_keys"] = keys;

        for (const auto& [key, value] : in) {
            if (key == "throw") {
                throw std::runtime_error(value.as<std::string>());
            }
            if (key == "make_tensor") {
                const auto n = static_cast<size_t>(value.as<int64_t>());
                ov::Tensor t(ov::element::f32, ov::Shape{n}, ov::Allocator(CountingAllocator{}));
                for (size_t i = 0; i < n; ++i) {
                    t.data<float>()[i] = static_cast<float>(i);
                }
                out["tensor"] = t;
            } else if (key == "empty_tensor") {
                out["empty"] = ov::Tensor();
            } else if (key == "empty_any") {
                out["emptyany"] = ov::Any();
            } else if (key == "bad_output") {
                out["bad"] = NotCanonical{};
            } else if (key == "callback_output") {
                out["cb"] = std::function<void()>([] {});
            } else if (key == "stream") {
                stream(in, static_cast<int64_t>(value.as<int64_t>()), out);
            } else if (key == "nested_map" || key == "listed_map") {
                continue;  // inputs of nested_callbacks: never echoed back
            } else if (key == "video_streamer") {
                continue;  // callbacks are never echoed back
            } else if (key == "chunk") {
                // Template of the streamed chunk: each chunk the callback receives starts with a copy of it (keys of
                // `chunk` are not echoed in `out` either). Without `stream` no chunk is sent, see stream_chunk().
                continue;
            } else if (key == "nested_tensor") {
                // The tensor stored under "y" of the map the caller passed as `nested_map`, echoed as a top level
                // output: a caller that cannot hand the extension a top level input tensor (Python) sees a top level
                // output that borrows an input all the same.
                const auto map_it = in.find("nested_map");
                const auto& map = map_it->second.as<ov::AnyMap>();
                const auto tensor_it = map.find("y");
                if (tensor_it != map.end() && tensor_it->second.is<ov::Tensor>()) {
                    out["tensor"] = tensor_it->second;
                }
            } else if (key == "echo_prop" || key == "echo_nested_prop") {
                // Reads a property the pipeline was constructed with back out of m_props, as the value the runner stored
                // (for a tensor, the bytes it received at construction), so the caller sees whether those bytes still
                // hold what they held back then. `echo_prop` names a top level property, `echo_nested_prop` a
                // "<key>.<sub key>" path into a property holding an ov::AnyMap.
                const std::string& name = value.as<std::string>();
                out[key] = key == "echo_prop" ? echo_prop(name) : echo_nested_prop(name);
            } else {
                out["type_of_" + key] = type_name(value);
                out[key] = value;
            }
        }
        // Not part of the if / else chain above, whose `make_tensor` head is false for it: the chunk is sent through the
        // callbacks the caller passed inside containers.
        if (in.count("nested_callbacks")) {
            nested_callbacks(in, out);
        }
        const auto chunk_it = in.find("chunk");
        if (chunk_it != in.end()) {
            stream_chunk(in, chunk_it->second.as<ov::AnyMap>(), out);
        }
        return out;
    }

private:
    using Callback = ov::genai::dev::GenericStreamerCallback;

    // The property itself, by name.
    ov::Any echo_prop(const std::string& name) const {
        const auto it = m_props.find(name);
        if (it == m_props.end()) {
            throw std::runtime_error("no such property: " + name);
        }
        return it->second;
    }

    // A sub value of a property that holds an ov::AnyMap, by the "<key>.<sub key>" path: the nested-dict counterpart of
    // echo_prop().
    ov::Any echo_nested_prop(const std::string& path) const {
        const auto dot = path.find('.');
        if (dot == std::string::npos) {
            throw std::runtime_error("echo_nested_prop needs '<key>.<sub key>': " + path);
        }
        const ov::Any parent = echo_prop(path.substr(0, dot));
        if (!parent.is<ov::AnyMap>()) {
            throw std::runtime_error("property '" + path.substr(0, dot) + "' is not a map");
        }
        const ov::AnyMap& map = parent.as<ov::AnyMap>();
        const auto it = map.find(path.substr(dot + 1));
        if (it == map.end()) {
            throw std::runtime_error("no such nested property: " + path);
        }
        return it->second;
    }

    // A canonicalized map: the map itself, or the text it prints as (ov::Any reports a readable conversion).
    static bool is_map_value(const ov::Any& v) {
        return (v.type_info() == typeid(ov::AnyMap) && !v.is<std::string>()) ||
               (v.is<std::string>() && v.as<std::string>().rfind("{\n", 0) == 0);
    }

    static std::string type_name(const ov::Any& v) {
        if (v.is<int64_t>()) return "int64";
        if (v.is<uint64_t>()) return "uint64";
        if (v.is<double>()) return "double";
        if (v.is<bool>()) return "bool";
        if (v.is<std::string>()) return "string";
        if (v.is<ov::Tensor>()) return "tensor";
        if (v.is<std::vector<int64_t>>()) return "vec_int64";
        if (v.is<std::vector<uint64_t>>()) return "vec_uint64";
        if (v.is<std::vector<double>>()) return "vec_double";
        if (v.is<std::vector<std::string>>()) return "vec_string";
        // A map cannot be recognized with is<ov::AnyMap>(): that also accepts the text a map prints as.
        if (is_map_value(v)) return "map";
        if (v.is<std::vector<ov::AnyMap>>()) return "vec_map";
        if (v.is<Callback>()) return "callback";
        return "other";
    }

    static void stream(const ov::AnyMap& in, int64_t count, ov::AnyMap& out) {
        auto it = in.find("video_streamer");
        if (it == in.end() || !it->second.is<Callback>()) {
            throw std::runtime_error("stream requires 'video_streamer' callback");
        }
        const auto& cb = it->second.as<Callback>();
        // Every chunk starts with the values of the `chunk` template; without one it carries a lone "video":
        // a u8 {1,1,1,2,2} tensor filled with the chunk index.
        const auto chunk_it = in.find("chunk");
        const auto template_chunk = chunk_it == in.end() ? ov::AnyMap{} : chunk_it->second.as<ov::AnyMap>();
        int64_t sent = 0;
        int64_t status = 0;
        for (int64_t i = 0; i < count; ++i) {
            ov::AnyMap payload = template_chunk;
            ov::Tensor video(ov::element::u8, ov::Shape{1, 1, 1, 2, 2});
            std::memset(video.data(), static_cast<int>(i), video.get_byte_size());
            payload.emplace("video", video);  // a template key wins
            ++sent;
            status = static_cast<int64_t>(cb(payload));
            if (status != 0) {
                break;
            }
        }
        if (status == 0) {
            cb(ov::AnyMap{{"end", true}});
        }
        out["chunks_sent"] = sent;
        out["status"] = status;
    }

    // Streams the `chunk` template once, as it is, when the caller asked for a streamer without `stream` (one chunk, no
    // end marker): the C++ -> Python conversion of a chunk is testable without the streaming contract, and a chunk
    // tensor still borrows the input of the template -- the host detaches it, not this runner. No streamer, nothing.
    static void stream_chunk(const ov::AnyMap& in, const ov::AnyMap& chunk, ov::AnyMap& /*out*/) {
        auto it = in.find("video_streamer");
        if (it == in.end() || !it->second.is<Callback>()) {
            return;
        }
        if (in.count("stream")) {
            return;  // stream() already sent the chunks, this one is its last one
        }
        it->second.as<Callback>()(chunk);
    }

    // Sends the `chunk` template once through the callback held by the map under "nested_map" and through the callback
    // of the first element of the list of maps under "listed_map", and reports the status each of them returned.
    static void nested_callbacks(const ov::AnyMap& in, ov::AnyMap& out) {
        const auto call = [](const ov::AnyMap& callback, const ov::AnyMap& chunk) {
            const auto it = callback.find("video_streamer");
            if (it == callback.end() || !it->second.is<Callback>()) {
                throw std::runtime_error("nested_callbacks requires a 'video_streamer' callback");
            }
            return static_cast<int64_t>(it->second.as<Callback>()(chunk));
        };
        const ov::AnyMap chunk = in.at("chunk").as<ov::AnyMap>();
        if (in.count("nested_map")) {
            out["nested_status"] = call(in.at("nested_map").as<ov::AnyMap>(), chunk);
        }
        if (in.count("listed_map")) {
            out["listed_status"] = call(in.at("listed_map").as<std::vector<ov::AnyMap>>().at(0), chunk);
        }
    }

    std::string m_device;
    ov::AnyMap m_props;
};

class EchoProvider final : public IGenericPipelineProvider {
public:
    std::vector<std::string> declared_tasks() const override {
#ifdef MOCK_NO_TASKS
        return {};
#elif defined(MOCK_DUP_TASK)
        return {MOCK_TASK, MOCK_TASK};
#else
        return {MOCK_TASK};
#endif
    }

    std::unique_ptr<IGenericRunner> create_runner(const std::string& task,
                                                  const std::filesystem::path& models_path,
                                                  const std::string& device,
                                                  const ov::AnyMap& props) override {
        if (task != MOCK_TASK) {
            throw std::runtime_error("unexpected task " + task);
        }
        if (props.count("fail_create")) {
            throw std::runtime_error("create_runner failure requested");
        }
        return std::make_unique<EchoRunner>(device + "@" + models_path.filename().string(), props);
    }
};

#ifdef MOCK_EXPORT_TYPE
// Converts MOCK_EXPORT_TYPE checkpoints. It writes two "IR" files into output_dir (dit.xml, small.xml) and reports them;
// `--weight-format int8` asks for the compression of dit only. Options it does not know are rejected like an extension
// rejects them: `unsupported`. `fail_after_write` throws after the files are written (cleanup tests). `dry_run` only
// describes the result.
class MockExporter final : public IModelExporter {
public:
    std::vector<std::string> declared_model_types() const override {
        return {MOCK_EXPORT_TYPE};
    }
    ov::AnyMap export_model(const ov::AnyMap& request) override {
        if (request.count("unsupported")) {
            throw std::runtime_error("--unsupported is not supported");
        }
        std::vector<ov::AnyMap> submodels;
        ov::AnyMap dit = {{"name", std::string("dit")}, {"file", std::string("dit.xml")}};
        if (request.count("weight_format") && request.at("weight_format").as<std::string>() == "int8") {
            dit["compression"] = ov::AnyMap{{"mode", std::string("int8_asym")}, {"ratio", 1.0}, {"group_size", int64_t{-1}}};
        }
        submodels.push_back(dit);
        submodels.push_back(ov::AnyMap{{"name", std::string("small")}, {"file", std::string("small.xml")}});
        ov::AnyMap report = {{"submodels", submodels}};
        if (request.count("dry_run")) {
            return report;
        }
        const std::filesystem::path output = request.at("output_dir").as<std::string>();
        std::filesystem::create_directories(output);
        for (const auto& name : {"dit.xml", "small.xml"}) {
            std::ofstream(output / name) << "ir from " << request.at("model_dir").as<std::string>() << "\n";
        }
        if (request.count("fail_after_write")) {
            throw std::runtime_error("conversion failed");
        }
        return report;
    }
};
#endif

class MockModule final : public IExtensionModule {
public:
    const char* name() const noexcept override {
#ifdef MOCK_DEP_LINKED
        static volatile int sink = mock_unrelated_symbol();  // keeps the DT_NEEDED entry under --as-needed
        (void)sink;
#endif
#ifdef MOCK_UNDEFINED_SYMBOL
        static volatile int sink2 = mock_function_nobody_provides();
        (void)sink2;
#endif
        return "mock_extension_" MOCK_TASK;
    }
    void register_capabilities(IRegistrar& registrar) override {
        if (m_register_calls++ > 0) {
            throw std::runtime_error("register_capabilities() called more than once");
        }
#ifndef MOCK_NO_PROVIDER
        registrar.add_generic_pipeline_provider(&m_provider);
#endif
#ifdef MOCK_EXPORT_TYPE
        registrar.add_model_exporter(&m_exporter);
#endif
    }

private:
    // The host calls register_capabilities() once per module: a second call is a host bug this mock reports.
    int m_register_calls = 0;
    EchoProvider m_provider;
#ifdef MOCK_EXPORT_TYPE
    MockExporter m_exporter;
#endif
};

}  // namespace

#ifndef MOCK_NO_GENAI_ENTRY
extern "C" OV_GENAI_EXTENSION_EXPORT int ov_genai_query_extension(const OvGenaiExtensionHostInfo* host,
                                                                  OvGenaiExtensionManifest* out) noexcept {
    if (!host || !out || host->struct_size < sizeof(OvGenaiExtensionHostInfo)) {
        return OV_GENAI_EXT_ERR_BAD_ARGS;
    }
#    ifdef MOCK_LEGACY_MANIFEST
    // SPI 1.0 manifest: the host must not read the appended target version field of such a manifest.
    out->struct_size = OV_GENAI_EXTENSION_MANIFEST_TARGET_VERSION_OFFSET;
#    else
    out->struct_size = sizeof(OvGenaiExtensionManifest);
#    endif
#    ifdef MOCK_BAD_SPI
    out->spi_major = OV_GENAI_EXTENSION_SDK_SPI_MAJOR + 1;
#    else
    out->spi_major = OV_GENAI_EXTENSION_SDK_SPI_MAJOR;
#    endif
    out->spi_minor = OV_GENAI_EXTENSION_SDK_SPI_MINOR;
#    ifdef MOCK_BAD_ABI
    out->abi_tag = "linux-x86_64;gcc-0;cxx11abi=9;genai=0.0";
#    else
    out->abi_tag = ov::genai::extension_sdk::abi_tag();
#    endif
    out->name = MOCK_NAME;
    out->version = "1";
#    ifdef MOCK_TARGET_VERSION
    out->runtime_extension_target_version = MOCK_TARGET_VERSION;
#    endif
#    ifdef MOCK_DEP_SONAME
    static const char* const kDeps[] = {MOCK_DEP_SONAME};
    out->runtime_extension_sonames = kDeps;
    out->runtime_extension_count = 1;
#    else
    out->runtime_extension_sonames = nullptr;
    out->runtime_extension_count = 0;
#    endif
    try {
        out->module = new MockModule();
    } catch (...) {
        return OV_GENAI_EXT_ERR_INTERNAL;
    }
    out->destroy = [](IExtensionModule* module) {
        delete static_cast<MockModule*>(module);
    };
    return OV_GENAI_EXT_OK;
}
#else
extern "C" OV_GENAI_EXTENSION_EXPORT int mock_unrelated_symbol() {
    return 0;
}
#endif

#ifdef MOCK_OV_CREATE_EXTENSIONS
extern "C" OPENVINO_EXTENSION_C_API void create_extensions(std::vector<ov::Extension::Ptr>& ext) {
    ext.clear();
}
#endif

#ifdef MOCK_FORWARD_OV_ENTRY
// D5: the legacy entry point this library only forwards. It is not defined by a body here: a POSIX build references the
// definition of libmock_rt_ext, a Windows build takes the address through that library's import library (which the
// export directive above needs as well) and exports it itself.
namespace {
void (*volatile keeps_the_forwarded_symbol)(std::vector<ov::Extension::Ptr>&) = &create_extensions;
}  // namespace
#endif

#ifdef MOCK_OV_FAIL
extern "C" OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionPayload*) {
    return OV_EXT_STATUS_INTERNAL_ERROR;
}
#endif

#ifdef MOCK_OV_QUERY_ONLY
extern "C" OPENVINO_EXTENSION_C_API int32_t ov_query_runtime_extension(OvRuntimeExtensionInfo*) {
    return OV_EXT_STATUS_INTERNAL_ERROR;
}
#endif
