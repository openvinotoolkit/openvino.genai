// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "extension_host/generic_adapter.hpp"

#include "extension_host/canonical_value.hpp"
#include "openvino/core/except.hpp"
#include "openvino/genai/dev/generic_streamer.hpp"

namespace ov {
namespace genai {
namespace detail {

namespace {

// A chunk reaches the caller's callback, which may keep it after generate() returned: a chunk tensor that borrows an
// input is replaced by an owning copy before the callback sees it.
void detach_callbacks(ov::AnyMap& map, const ByteRanges& borrowed) {
    // By key: assigning through the `value` reference may reallocate the map, which invalidates the iterators it came from.
    std::vector<std::string> callback_keys;
    // A callback inside a list of maps cannot be reached by key: the list is rebuilt with every element wrapped.
    std::vector<std::string> map_list_keys;
    for (auto& [key, value] : map) {
        if (value.is<dev::GenericStreamerCallback>()) {
            callback_keys.push_back(key);
        } else if (value.is<ov::AnyMap>()) {
            detach_callbacks(value.as<ov::AnyMap>(), borrowed);
        } else if (value.is<std::vector<ov::AnyMap>>()) {
            map_list_keys.push_back(key);
        }
    }
    for (const auto& key : callback_keys) {
        const auto user = map.at(key).as<dev::GenericStreamerCallback>();
        map[key] = dev::GenericStreamerCallback([user, borrowed](const ov::AnyMap& chunk) {
            ov::AnyMap detached = chunk;
            detach_borrowed(detached, borrowed);
            return user(detached);
        });
    }
    for (const auto& key : map_list_keys) {
        auto maps = map.at(key).as<std::vector<ov::AnyMap>>();
        for (auto& element : maps) {
            detach_callbacks(element, borrowed);
        }
        map[key] = std::move(maps);
    }
}

}  // namespace

ExtensionGenericAdapter::ExtensionGenericAdapter(const RouteMatch& route,
                                                 const std::filesystem::path& models_path,
                                                 const std::string& device,
                                                 const ov::AnyMap& properties)
    : m_extension(route.extension),
      m_task(route.task) {
    const auto canonical_props = canonicalize_inputs(properties, "properties");
    const auto provider = route.provider;
    try {
        m_runner = provider->create_runner(m_task, models_path, device, canonical_props);
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception& e) {
        OPENVINO_THROW("GenAI extension '", m_extension->name, "': create_runner failed: ", e.what());
    } catch (...) {
        // Anything but std::exception (a foreign exception from another runtime, an int, ...) must not cross the ABI
        // boundary into the host's callers.
        OPENVINO_THROW("GenAI extension '", m_extension->name, "': create_runner failed with an unknown exception");
    }
    OPENVINO_ASSERT(m_runner != nullptr, "GenAI extension '", m_extension->name, "': create_runner returned null");
}

ov::AnyMap ExtensionGenericAdapter::generate(const ov::AnyMap& inputs) {
    ov::AnyMap canonical_inputs = canonicalize_inputs(inputs, "inputs");
    const ByteRanges borrowed = tensor_ranges(canonical_inputs);
    detach_callbacks(canonical_inputs, borrowed);
    ov::AnyMap outputs;
    try {
        outputs = m_runner->generate(canonical_inputs);
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception& e) {
        OPENVINO_THROW("GenAI extension '", m_extension->name, "': generate failed: ", e.what());
    } catch (...) {
        OPENVINO_THROW("GenAI extension '", m_extension->name, "': generate failed with an unknown exception");
    }
    ov::AnyMap result = rewrap_outputs(outputs, "outputs");
    detach_borrowed(result, borrowed);
    return result;
}

}  // namespace detail
}  // namespace genai
}  // namespace ov
