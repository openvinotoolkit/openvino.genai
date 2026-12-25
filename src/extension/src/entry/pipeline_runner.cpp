// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "entry/pipeline_runner.hpp"

#ifdef GENAI_EXT_WITH_LEGACY_YAML
#include "entry/legacy_yaml_loader.hpp"
#endif

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>

#include "engine/environment/pipeline_environment.hpp"
#include "engine/utils/compile_cache_resolver.hpp"
#include "engine/utils/streamer_utils.hpp"
#include "openvino/genai/dev/generic_streamer.hpp"
#include "engine/utils/json_config_utils.hpp"
#include "openvino/core/except.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

namespace {

constexpr const char* kDefaultPipelineConfig = "openvino_genai_pipeline.json";
constexpr const char* kLegacyYamlSuffix = ".yaml";
constexpr const char* kDevicePlaceholder = "${device}";
constexpr const char* kConfigProperty = "pipeline_config";
constexpr const char* kCacheDirProperty = "cache_dir";

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    OPENVINO_ASSERT(in.good(), "Cannot open pipeline config '", path.string(), "'");
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Replaces ${device} in every string value of the parsed AST. Substituting on AST strings (not on the raw text) keeps a
// device name such as "CPU" from ever changing the config's structure, e.g. inside a key or a JSON escape.
void substitute_device(nlohmann::ordered_json& node, const std::string& device) {
    if (node.is_string()) {
        std::string& text = *node.get_ptr<std::string*>();
        for (size_t pos = text.find(kDevicePlaceholder); pos != std::string::npos;
             pos = text.find(kDevicePlaceholder, pos + device.size())) {
            text.replace(pos, std::char_traits<char>::length(kDevicePlaceholder), device);
        }
    } else if (node.is_array()) {
        for (auto& item : node) {
            substitute_device(item, device);
        }
    } else if (node.is_object()) {
        for (auto& item : node.items()) {
            substitute_device(item.value(), device);
        }
    }
}

// Typed module property -> JSON value, so a double keeps every bit of precision it was given (GA-14) instead of being
// rounded through the string form the previous YAML-based path used.
nlohmann::ordered_json property_to_json(const std::string& key, const ov::Any& value) {
    if (value.is<std::string>()) return nlohmann::ordered_json(value.as<std::string>());
    if (value.is<bool>()) return nlohmann::ordered_json(value.as<bool>());
    if (value.is<int64_t>()) return nlohmann::ordered_json(value.as<int64_t>());
    if (value.is<uint64_t>()) return nlohmann::ordered_json(value.as<uint64_t>());
    if (value.is<double>()) return nlohmann::ordered_json(value.as<double>());
    OPENVINO_THROW("property '", key, "' must be a string, bool or number");
}

std::string scalar_to_string(const std::string& key, const ov::Any& value) {
    if (value.is<std::string>()) return value.as<std::string>();
    if (value.is<bool>()) return value.as<bool>() ? "true" : "false";
    if (value.is<int64_t>()) return std::to_string(value.as<int64_t>());
    if (value.is<uint64_t>()) return std::to_string(value.as<uint64_t>());
    if (value.is<double>()) return value.as<std::string>();
    OPENVINO_THROW("property '", key, "' must be a string, bool or number");
}

void apply_properties(nlohmann::ordered_json& root, const ov::AnyMap& properties) {
    auto modules = root.find("pipeline_modules");
    OPENVINO_ASSERT(modules != root.end() && modules->is_object(), "pipeline config has no 'pipeline_modules'");
    std::string cache_dir;
    for (const auto& [key, value] : properties) {
        if (key == kConfigProperty) continue;
        if (key == kCacheDirProperty) {
            cache_dir = scalar_to_string(key, value);
            continue;
        }
        const auto dot = key.find('.');
        OPENVINO_ASSERT(dot != std::string::npos && dot > 0 && dot + 1 < key.size(),
                        "unknown property '", key, "' (expected '", kConfigProperty, "', '", kCacheDirProperty,
                        "' or '<module>.<param>')");
        const std::string module = key.substr(0, dot);
        const std::string param = key.substr(dot + 1);
        auto module_it = modules->find(module);
        OPENVINO_ASSERT(module_it != modules->end(),
                        "property '", key, "': pipeline config has no module '", module, "'");
        (*module_it)["params"][param] = property_to_json(key, value);
    }
    if (!cache_dir.empty()) {
        for (auto& [module_name, module] : modules->items()) {
            auto params = module.find("params");
            if (params != module.end() && params->is_object() && params->contains(kCacheDirProperty)) {
                (*params)[kCacheDirProperty] = (std::filesystem::path(cache_dir) / module_name).string();
            }
        }
    }
}

// A `cache_dir` of the pipeline config names a directory inside the model; the application may override it with the
// `cache_dir` property, which is applied afterwards and is not restricted. Must run before apply_properties(): once
// there, a bundle value and an application value are the same string.
void check_bundle_cache_dirs(const nlohmann::ordered_json& root, const std::filesystem::path& bundle_dir) {
    const auto check = [&](const nlohmann::ordered_json& module) {
        if (!module.is_object()) {
            return;
        }
        const auto params = module.find("params");
        if (params == module.end() || !params->is_object()) {
            return;
        }
        const auto cache_dir = params->find(kCacheDirProperty);
        if (cache_dir != params->end() && cache_dir->is_string()) {
            ov::pipeline::utils::check_bundle_cache_dir(bundle_dir, cache_dir->get<std::string>());
        }
    };
    if (const auto it = root.find("pipeline_modules"); it != root.end() && it->is_object()) {
        for (const auto& module : it->items()) {
            check(module.value());
        }
    }
    if (const auto it = root.find("sub_modules"); it != root.end() && it->is_array()) {
        for (const auto& block : *it) {
            if (block.is_object()) {
                for (const auto& entry : block.items()) {
                    check(entry.value());
                }
            }
        }
    }
}

// A .yaml pipeline config is only reachable through the isolated legacy front-end, and only when it was built in.
nlohmann::ordered_json parse_config(const std::string& text, const std::string& config_name) {
    if (config_name.size() >= std::char_traits<char>::length(kLegacyYamlSuffix) &&
        config_name.compare(config_name.size() - std::char_traits<char>::length(kLegacyYamlSuffix),
                            std::char_traits<char>::length(kLegacyYamlSuffix),
                            kLegacyYamlSuffix) == 0) {
#ifdef GENAI_EXT_WITH_LEGACY_YAML
        return ov::pipeline::ext::parse_legacy_yaml(text, config_name);
#else
        OPENVINO_THROW("pipeline config '",
                       config_name,
                       "' is YAML, but this build has no legacy YAML front-end (GENAI_EXT_WITH_LEGACY_YAML=OFF); "
                       "convert it to JSON with tools/yaml_to_json.py");
#endif
    }
    nlohmann::ordered_json root;
    try {
        root = nlohmann::ordered_json::parse(text);
    } catch (const nlohmann::ordered_json::exception& ex) {
        OPENVINO_THROW("pipeline config '", config_name, "' is not valid JSON: ", ex.what());
    }
    return root;
}

// A config whose top level "task" names another task does not describe this request. The field is optional (the default
// config carries it, a variant may omit it), but when it is present it must equal the routed task.
void check_declared_task(const nlohmann::ordered_json& root, const std::string& task, const std::string& config_name) {
    auto declared = root.find("task");
    if (declared == root.end()) {
        return;
    }
    OPENVINO_ASSERT(declared->is_string(), "pipeline config '", config_name, "': 'task' must be a string, got ",
                    declared->type_name());
    const std::string declared_task = declared->get<std::string>();
    OPENVINO_ASSERT(declared_task == task,
                    "pipeline config '",
                    config_name,
                    "' declares task '",
                    declared_task,
                    "' but the request was routed on task '",
                    task,
                    "'");
}

// The engine may keep port values after generate() returns; the canonical callback must not outlive the call.
struct CallbackSlot {
    ov::genai::dev::GenericStreamerCallback callback;
    std::exception_ptr error;  // first exception thrown by the callback; rethrown by generate()
};

class CallbackVideoStreamer final : public ov::pipeline::VideoStreamerBase {
public:
    explicit CallbackVideoStreamer(std::shared_ptr<CallbackSlot> slot) : m_slot(std::move(slot)) {}

    ov::genai::StreamingStatus write(const ov::Tensor& frames) override {
        return call(ov::AnyMap{{"video", frames}}, ov::genai::StreamingStatus::STOP);
    }

    void end() override {
        call(ov::AnyMap{{"end", true}}, ov::genai::StreamingStatus::RUNNING);
    }

private:
    ov::genai::StreamingStatus call(const ov::AnyMap& chunk, ov::genai::StreamingStatus no_callback) {
        if (!m_slot->callback) {
            return no_callback;
        }
        if (m_slot->error) {
            return ov::genai::StreamingStatus::STOP;  // the callback already failed: no further chunks
        }
        try {
            return m_slot->callback(chunk);
        } catch (...) {
            m_slot->error = std::current_exception();
            return ov::genai::StreamingStatus::STOP;
        }
    }

    std::shared_ptr<CallbackSlot> m_slot;
};

// GA-14: an Int port is int32 on the wire, while the canonical host value is int64. A silent static_cast would wrap a
// large value into the opposite sign (or into a small one) and let a wrong request reach the module, so the narrowing
// is range checked here and rejected at the boundary instead.
int checked_int_cast(int64_t value, const std::string& port_name) {
    OPENVINO_ASSERT(value >= std::numeric_limits<int>::min() && value <= std::numeric_limits<int>::max(),
                    "generate() input '", port_name, "' = ", value, " does not fit the Int (int32) port: the range is [",
                    std::numeric_limits<int>::min(), ", ", std::numeric_limits<int>::max(), "]");
    return static_cast<int>(value);
}

// Canonical scalars are int64 / double / callbacks; ports are declared as Int / Float / VideoStreamerVariantPtr.
ov::AnyMap to_engine_inputs(const ov::AnyMap& canonical,
                            const ov::pipeline::PipelineDesc& desc,
                            std::vector<std::shared_ptr<CallbackSlot>>& slots) {
    ov::AnyMap result = canonical;
    for (const auto& [name, module] : desc.main_pipeline_desc) {
        if (module->type_name != ov::pipeline::kParameterModuleTypeName) continue;
        for (const auto& port : module->outputs) {
            auto it = result.find(port.name);
            if (it == result.end()) {
                // An optional streamer is "absent" as an inactive streamer, so the module sees monostate.
                if (port.dt_type == ov::pipeline::DataType::VideoStreamerVariantPtr) {
                    result[port.name] = ov::Any(std::make_shared<ov::pipeline::VideoStreamerVariant>(std::monostate{}));
                }
                continue;
            }
            if (port.dt_type == ov::pipeline::DataType::Int && it->second.is<int64_t>()) {
                it->second = ov::Any(checked_int_cast(it->second.as<int64_t>(), port.name));
            } else if (port.dt_type == ov::pipeline::DataType::Float && it->second.is<double>()) {
                it->second = ov::Any(static_cast<float>(it->second.as<double>()));
            } else if (port.dt_type == ov::pipeline::DataType::VideoStreamerVariantPtr &&
                       it->second.is<ov::genai::dev::GenericStreamerCallback>()) {
                auto slot = std::make_shared<CallbackSlot>();
                slot->callback = it->second.as<ov::genai::dev::GenericStreamerCallback>();
                slots.push_back(slot);
                std::shared_ptr<ov::pipeline::VideoStreamerBase> streamer = std::make_shared<CallbackVideoStreamer>(slot);
                it->second = ov::Any(std::make_shared<ov::pipeline::VideoStreamerVariant>(std::move(streamer)));
            }
        }
    }
    return result;
}

}  // namespace

PipelineRunner::PipelineRunner(const std::filesystem::path& models_path,
                               const std::string& task,
                               const std::string& device,
                               const ov::AnyMap& properties,
                               extension_sdk::IHostServices& host,
                               std::shared_ptr<ov::pipeline::ModuleFactory> factory) {
    const auto config_it = properties.find(kConfigProperty);
    const bool custom_config = config_it != properties.end();
    const std::string config_name = custom_config ? config_it->second.as<std::string>() : kDefaultPipelineConfig;
    OPENVINO_ASSERT(std::filesystem::path(config_name).filename() == config_name,
                    "pipeline_config must be a file name inside the model directory, got '",
                    config_name,
                    "'");
    const std::string text = read_text(models_path / config_name);

    // G14 ('model_provider_paths' / 'plugin' are rejected) is enforced once, by load_config_from_node() ->
    // validate_config_schema() below, which covers the top level, 'global_context' and every module.
    nlohmann::ordered_json root = parse_config(text, config_name);
    check_bundle_cache_dirs(root, models_path);
    apply_properties(root, properties);
    substitute_device(root, device);
    // GA-14: an explicitly selected config file must agree with the task the host routed the request on. The top level
    // "task" is erased below (the engine schema has none), so a mismatch checked any later would be silently accepted and
    // a pipeline of another task would run under this task's contract. The default config is the one the family ships
    // for its task and is exempt; the same declaration comparison is used either way.
    if (custom_config) {
        check_declared_task(root, task, config_name);
    }
    root.erase("task");  // routed by the host; not part of the engine schema

    auto desc = ov::pipeline::utils::load_config_from_node(root, models_path.string());
    OPENVINO_ASSERT(desc != nullptr, "Failed to parse '", (models_path / config_name).string(), "'");
    m_desc = desc;

    auto env = std::make_shared<ov::pipeline::PipelineEnvironment>(
        std::move(factory), ov::pipeline::PipelineEnvironment::borrow_core(host.core()));
    m_impl = std::make_shared<ov::pipeline::ModulePipelineImpl>(desc, ov::AnyMap{}, env);
}

ov::AnyMap PipelineRunner::generate(const ov::AnyMap& canonical_inputs) {
    std::vector<std::shared_ptr<CallbackSlot>> slots;
    ov::AnyMap inputs = to_engine_inputs(canonical_inputs, *m_desc, slots);
    struct SlotCleaner {
        std::vector<std::shared_ptr<CallbackSlot>>& slots;
        ~SlotCleaner() {
            for (auto& slot : slots) slot->callback = nullptr;
        }
    } cleaner{slots};
    m_impl->generate(inputs);
    for (const auto& slot : slots) {
        if (slot->error) {
            try {
                std::rethrow_exception(slot->error);
            } catch (const std::exception& e) {
                OPENVINO_THROW("streaming callback failed: ", e.what());
            }
        }
    }
    return m_impl->get_outputs();
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
