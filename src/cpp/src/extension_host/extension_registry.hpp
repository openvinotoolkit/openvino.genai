// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "openvino/genai/extension_sdk/extension_sdk.hpp"
#include "openvino/genai/extension_sdk/generic_pipeline_provider.hpp"
#include "openvino/genai/extension_sdk/model_exporter.hpp"

namespace ov {
namespace genai {
namespace detail {

/** A GenAI extension that passed the handshake. The library handle is never released (process lifetime). */
struct LoadedExtension {
    LoadedExtension() = default;
    LoadedExtension(const LoadedExtension&) = delete;
    LoadedExtension& operator=(const LoadedExtension&) = delete;
    ~LoadedExtension();

    std::filesystem::path path;
    void* library = nullptr;
    std::string name;
    std::string version;
    extension_sdk::IExtensionModule* module = nullptr;
    void (*destroy)(extension_sdk::IExtensionModule*) = nullptr;
    std::vector<std::string> runtime_extension_sonames;
};

/** The kind of a key of the extension index: a task or a model type. */
enum class KeyKind : uint32_t {
    Task = 1,       // the key is a `declared_tasks()` entry of an IGenericPipelineProvider
    ModelType = 2,  // the key is a `declared_model_types()` entry of an IModelExporter
};

/** One key of the extension index: which extension serves `(first, second)`. */
using CapabilityKey = std::pair<KeyKind, std::string>;

/**
 * One entry of the extension index: the extension and the capability object that serves the key, typed by the kind of
 * the key.
 */
struct CapabilityEntry {
    std::shared_ptr<LoadedExtension> extension;
    extension_sdk::IGenericPipelineProvider* provider = nullptr;  // KeyKind::Task
    extension_sdk::IModelExporter* exporter = nullptr;            // KeyKind::ModelType
};

struct RouteMatch {
    std::shared_ptr<LoadedExtension> extension;
    std::string task;
    extension_sdk::IGenericPipelineProvider* provider = nullptr;
};

/**
 * Process wide registry of explicitly loaded extension libraries.
 * It is intentionally never destroyed: loaded libraries are pinned for the process lifetime.
 */
class ExtensionRegistry {
public:
    static ExtensionRegistry& instance();

    /**
     * Loads an extension library. A library that exports the GenAI entry point runs the GenAI handshake and registers
     * the Runtime extension it declares. Any other library is handed to the OpenVINO Core with the argument the caller
     * gave, unchanged and without a duplicate check of the host, like `ov::Core::add_extension()`.
     */
    void add_library(const std::filesystem::path& library_path);

    /**
     * Picks the extension that declares the task of the request or throws. The task is `requested_task` or, if empty,
     * the top level `task` of `<models_path>/openvino_genai_pipeline.json`.
     */
    RouteMatch resolve(const std::string& requested_task, const std::filesystem::path& models_path);

    /**
     * Converts a checkpoint with the extension that declares `model_type`, or returns nullopt if no loaded extension
     * does. `options` are the user's genai-cli export options (canonical values). Throws if the extension rejects them
     * or the conversion fails. The returned report gets the key `ov_extensions`: every library this process registered
     * with the Core, report only (no library is deduplicated by it).
     */
    std::optional<ov::AnyMap> export_model(const std::string& model_type,
                                           const std::filesystem::path& model_dir,
                                           const std::filesystem::path& output_dir,
                                           const ov::AnyMap& options,
                                           bool dry_run);

    /** The `model_type`s declared by the loaded extensions, sorted and without duplicates (diagnostics only). */
    std::vector<std::string> declared_model_types();

private:
    ExtensionRegistry() = default;

    std::mutex m_mutex;
    std::set<std::filesystem::path> m_paths;
    // Every path handed to the Core of this process, in order and without duplicates: the Runtime extensions the GenAI
    // extensions declare, and the libraries of the OpenVINO channel. Reported by export_model(), never a dedup key.
    std::vector<std::filesystem::path> m_ov_extension_paths;
    std::vector<std::shared_ptr<LoadedExtension>> m_extensions;
    // The single index of the host: `(kind, key)` -> who serves it. Conflicting registrations are rejected against
    // this map only.
    std::map<CapabilityKey, CapabilityEntry> m_capabilities;
};

}  // namespace detail
}  // namespace genai
}  // namespace ov
