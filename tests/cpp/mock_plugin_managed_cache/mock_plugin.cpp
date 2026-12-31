// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/isync_infer_request.hpp"
#include "openvino/runtime/plugin_managed_cache.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

class MockSyncInferRequest : public ov::ISyncInferRequest {
public:
    explicit MockSyncInferRequest(const std::shared_ptr<const ov::ICompiledModel>& compiled_model)
        : ov::ISyncInferRequest(compiled_model) {}

    void infer() override {}

    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
};

class MockCompiledModel : public ov::ICompiledModel {
public:
    MockCompiledModel(const std::shared_ptr<const ov::Model>& model,
                      const std::shared_ptr<const ov::IPlugin>& plugin,
                      ov::PluginManagedCache cache,
                      std::vector<std::string> execution_devices)
        : ov::ICompiledModel(model, plugin),
          m_model(model),
          m_cache(std::move(cache)),
          m_execution_devices(std::move(execution_devices)) {}

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return std::make_shared<MockSyncInferRequest>(shared_from_this());
    }

    void export_model(std::ostream&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }

    void set_property(const ov::AnyMap&) override {}

    ov::Any get_property(const std::string& name) const override {
        if (name == ov::supported_properties.name()) {
            std::vector<ov::PropertyName> props = {ov::supported_properties.name(), ov::execution_devices.name()};
            if (m_cache) {
                props.push_back(ov::plugin_managed_cache.name());
            }
            return props;
        }
        if (name == ov::execution_devices.name()) {
            return m_execution_devices;
        }
        if (name == ov::plugin_managed_cache.name()) {
            OPENVINO_ASSERT(m_cache, "MockCompiledModel has no plugin-managed cache");
            return m_cache;
        }
        OPENVINO_THROW("Unsupported property on MockCompiledModel: ", name);
    }

private:
    std::shared_ptr<const ov::Model> m_model;
    ov::PluginManagedCache m_cache;
    std::vector<std::string> m_execution_devices;
};

class MockPlugin : public ov::IPlugin {
public:
    MockPlugin() {
        set_device_name("MOCK_MP");
    }

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                      const ov::AnyMap& properties) const override {
        ov::PluginManagedCache cache;
        if (const auto it = properties.find("MOCK_PLUGIN_MANAGED_CACHE"); it != properties.end()) {
            cache = it->second.as<ov::PluginManagedCache>();
        }
        std::vector<std::string> devices = {"GPU.0", "GPU.1"};
        if (const auto it = properties.find("MOCK_EXECUTION_DEVICES"); it != properties.end()) {
            devices = it->second.as<std::vector<std::string>>();
        }
        return std::make_shared<MockCompiledModel>(model, shared_from_this(), std::move(cache), std::move(devices));
    }

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>& model,
                                                      const ov::AnyMap& properties,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        return compile_model(model, properties);
    }

    void set_property(const ov::AnyMap&) override {}

    ov::Any get_property(const std::string& name, const ov::AnyMap&) const override {
        if (name == ov::supported_properties.name()) {
            return std::vector<ov::PropertyName>{ov::supported_properties.name(), ov::available_devices.name()};
        }
        if (name == "INTERNAL_SUPPORTED_PROPERTIES") {
            return std::vector<ov::PropertyName>{};
        }
        if (name == ov::available_devices.name()) {
            return std::vector<std::string>{""};
        }
        OPENVINO_THROW("Unsupported property on MockPlugin: ", name);
    }

    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        return {};
    }
};

}  // namespace

static const ov::Version version = {"0.0.0", "openvino_mock_plugin_managed_cache"};
OV_DEFINE_PLUGIN_CREATE_FUNCTION(MockPlugin, version)
