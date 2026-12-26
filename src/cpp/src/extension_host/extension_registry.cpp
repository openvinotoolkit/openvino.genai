// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "extension_host/extension_registry.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#    if defined(__APPLE__)
#        include <mach-o/dyld.h>  // _dyld_image_count / _dyld_get_image_name: the loaded images, by file name
#    endif
#endif

#include <nlohmann/json.hpp>

#include "extension_host/canonical_value.hpp"
#include "extension_host/library_stem.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/version.hpp"
#include "openvino/genai/version.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {
namespace detail {

namespace {

constexpr const char* kPipelineConfigName = "openvino_genai_pipeline.json";
constexpr std::uintmax_t kMaxPipelineConfigBytes = 1u << 20;
constexpr const char* kOvQueryEntryName = "ov_query_runtime_extension";
constexpr const char* kOvEntryName = "ov_create_runtime_extensions";
constexpr const char* kOvLegacyEntryName = "create_extensions";

// Libraries are pinned for the process lifetime: the handle is never released.
#ifdef _WIN32
void* open_library(const std::filesystem::path& path) {
    HMODULE handle = nullptr;
    if (path.has_parent_path()) {
        // Same search order as ov::util::load_shared_object(): the library's own directory serves its dependencies.
        std::wstring previous(GetDllDirectoryW(0, nullptr), L'\0');
        if (!previous.empty()) {
            previous.resize(GetDllDirectoryW(static_cast<DWORD>(previous.size()), previous.data()));
        }
        SetDllDirectoryW(path.parent_path().c_str());
        handle = LoadLibraryW(path.wstring().c_str());
        const DWORD error = GetLastError();
        // nullptr, not L"": an empty string would *add* the current directory to the search order instead of restoring
        // the previous state, which no directory at all spells as nullptr.
        SetDllDirectoryW(previous.empty() ? nullptr : previous.c_str());
        SetLastError(error);
    } else {
        handle = LoadLibraryW(path.wstring().c_str());  // bare name: system search
    }
    const DWORD error = GetLastError();
    OPENVINO_ASSERT(handle != nullptr, "Cannot load extension library '", path.string(), "': error ", error);
    return reinterpret_cast<void*>(handle);
}

void* find_symbol(void* library, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(library), name));
}

// GetProcAddress() already reads the module's own export table (a PE import is a separate thunk, never an export), so
// the lookup is the ownership check on Windows.
void* find_own_symbol(void* library, const char* name) {
    return find_symbol(library, name);
}

// Path of an already loaded library given by its module name; empty if it is not loaded.
std::filesystem::path loaded_library_path(const std::string& name) {
    HMODULE handle = GetModuleHandleA(name.c_str());
    if (handle == nullptr) {
        return {};
    }
    std::wstring buffer(32768, L'\0');
    const DWORD size = GetModuleFileNameW(handle, buffer.data(), static_cast<DWORD>(buffer.size()));
    buffer.resize(size);
    return std::filesystem::path(buffer);
}

// Canonical path of the library `library` was loaded from; empty if Windows cannot tell.
std::filesystem::path module_path(void* library) {
    std::wstring buffer(32768, L'\0');
    const DWORD size = GetModuleFileNameW(reinterpret_cast<HMODULE>(library),
                                          buffer.data(),
                                          static_cast<DWORD>(buffer.size()));
    if (size == 0 || size >= buffer.size()) {
        return {};
    }
    buffer.resize(size);
    return std::filesystem::path(buffer);
}
#else
// RTLD_FIRST (Apple): dlsym(handle) searches this image only, never its dependencies, which is the ownership check
// find_own_symbol() needs there. A Linux handle needs no such flag: the glibc branch below compares the load biases.
#    if defined(__APPLE__)
constexpr int kDlFlags = RTLD_NOW | RTLD_LOCAL | RTLD_FIRST;
#    else
constexpr int kDlFlags = RTLD_NOW | RTLD_LOCAL;
#    endif

void* open_library(const std::filesystem::path& path) {
    void* handle = dlopen(path.c_str(), kDlFlags);
    if (handle == nullptr) {
        const char* reason = dlerror();
        OPENVINO_THROW("Cannot load extension library '", path.string(), "': ", reason ? reason : "unknown error");
    }
    return handle;
}

void* find_symbol(void* library, const char* name) {
    return dlsym(library, name);
}

#    if defined(__APPLE__)
// RTLD_FIRST already limits dlsym() to the image the handle was opened for: no ownership check is needed.
void* find_own_symbol(void* library, const char* name) {
    return dlsym(library, name);
}
#    elif defined(__GLIBC__) && !defined(__ANDROID__)
// The link map of `library` itself. RTLD_DI_LINKMAP (glibc) reports the object dlopen() returned a handle for -- never
// one of its DT_NEEDED dependencies -- which is what module_path() below and the symbol ownership check need.
//
// The struct is declared here instead of including <link.h>: glibc spells dlinfo's dladdr-style enumeration `enum { ...
// RTLD_DI_LINKMAP = 2, ... }`, i.e. without a tag, so the enumerator never reaches the preprocessor and `#ifdef
// RTLD_DI_LINKMAP` is always false. glibc's <link.h> itself declares `struct link_map` and uses this same spelling for
// RTLD_DI_LINKMAP, so both spellings name the one type the C library fills in; the two leading members are the ones
// glibc documents for it (public since 2.3.3, unchanged through 2.39) and neither file is available on other POSIX
// systems, where RTLD_DI_LINKMAP itself is absent.
struct link_map {
    // Declared as in glibc's <link.h>: it is a pointer, not an integer, because some architectures pack flags into the low
    // bits of the bias there.
    char* l_addr;  // the ELF load bias: reinterpret_cast<void*>(l_addr) is the dli_fbase dladdr() reports
    const char* l_name;
};

link_map* own_link_map(void* library) {
    link_map* map = nullptr;
    if (dlinfo(library, RTLD_DI_LINKMAP, &map) != 0 || map == nullptr) {
        return nullptr;
    }
    return map;
}

// Base address of `library` itself (its ELF load bias): a symbol defined by this shared object -- and not by one of its
// DT_NEEDED dependencies -- maps into [l_addr, ...) and therefore carries exactly this dli_fbase.
void* own_base_address(void* library) {
    const link_map* map = own_link_map(library);
    return map == nullptr ? nullptr : reinterpret_cast<void*>(map->l_addr);
}

// dlopen() lookup, restricted to symbols the library itself defines. `dlsym(handle, name)` searches the whole dependency
// closure: a GenAI extension that links the Runtime extension resolved `ov_query_runtime_extension` out of
// libopenvino_runtime_extension.so and was then reported as having its own OpenVINO entry point.
void* find_own_symbol(void* library, const char* name) {
    void* symbol = dlsym(library, name);
    const void* base = own_base_address(library);
    if (symbol == nullptr || base == nullptr) {
        return nullptr;
    }
    Dl_info info{};
    if (dladdr(symbol, &info) == 0 || info.dli_fbase != base) {
        return nullptr;  // defined by a DT_NEEDED dependency of this library
    }
    return symbol;
}
#    else
// No RTLD_FIRST (Apple only) and no RTLD_DI_LINKMAP (glibc only): the owner of a definition is the object RTLD_NOLOAD
// returns for the file dladdr() reports, which loads nothing.
void* find_own_symbol(void* library, const char* name) {
    void* symbol = dlsym(library, name);
    Dl_info info{};
    if (symbol == nullptr || dladdr(symbol, &info) == 0 || info.dli_fname == nullptr) {
        return nullptr;
    }
    void* owner = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    if (owner != nullptr) {
        dlclose(owner);  // drops only the reference taken above
    }
    return owner == library ? symbol : nullptr;
}
#    endif

#    if defined(__APPLE__)
// Path of an already loaded library given by its file name; empty if it is not loaded. Never loads anything: dlopen() by
// a leaf name is not reliable on dyld, so the loaded images are walked instead.
std::filesystem::path loaded_library_path(const std::string& name) {
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const char* image = _dyld_get_image_name(i);
        if (image != nullptr && std::filesystem::path(image).filename() == name) {
            return image;
        }
    }
    return {};
}
#    else
// Path of an already loaded library given by its soname; empty if it is not loaded. Never loads anything.
std::filesystem::path loaded_library_path(const std::string& soname) {
    void* handle = dlopen(soname.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) {
        return {};
    }
    void* symbol = nullptr;
    for (const char* name : {kOvQueryEntryName, kOvEntryName, kOvLegacyEntryName}) {
        symbol = find_own_symbol(handle, name);
        if (symbol != nullptr) {
            break;
        }
    }
    std::filesystem::path result;
    Dl_info info{};
    if (symbol != nullptr && dladdr(symbol, &info) != 0 && info.dli_fname != nullptr) {
        result = info.dli_fname;
    }
    dlclose(handle);  // only drops the reference taken by dlopen above
    return result;
}
#    endif

// Canonical path of the file `library` was loaded from: the glibc link map names it directly, which is the file the
// handle was opened for. Elsewhere -- and on glibc for a handle opened by a name it kept verbatim -- the address of a
// symbol this library itself defines maps to that file through dladdr instead.
std::filesystem::path module_path(void* library) {
#    if defined(__GLIBC__) && !defined(__ANDROID__)
    if (const link_map* map = own_link_map(library); map != nullptr && map->l_name != nullptr &&
        map->l_name[0] != '\0') {
        return std::filesystem::path(map->l_name);
    }
#    endif
    void* symbol = nullptr;
    for (const char* name : {OV_GENAI_EXTENSION_ENTRY_NAME, kOvQueryEntryName, kOvEntryName, kOvLegacyEntryName}) {
        symbol = find_own_symbol(library, name);
        if (symbol != nullptr) {
            break;
        }
    }
    if (symbol == nullptr) {
        // No entry point at all: the handle is not a code address inside the library (on glibc it is the link_map*), so
        // dladdr() cannot resolve it and the path stays the one the caller gave.
        symbol = library;
    }
    Dl_info info{};
    if (dladdr(symbol, &info) == 0 || info.dli_fname == nullptr) {
        return {};
    }
    return std::filesystem::path(info.dli_fname);
}
#endif

std::filesystem::path canonical_path(const std::filesystem::path& path) {
    std::error_code ec;
    auto result = std::filesystem::weakly_canonical(path, ec);
    return ec ? std::filesystem::absolute(path) : result;
}

bool path_exists(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && !ec;
}

// A library named by a bare file name only ("libfoo.so"): no directory part, so the loader has to look it up.
bool is_bare_name(const std::filesystem::path& path) {
    return !path.has_parent_path();
}

// The path handed to dlopen / LoadLibraryW: the canonical file when it exists, else the input as is. A bare library
// name that names no file in the current directory (e.g. "libfoo.so") must reach the loader unchanged so that the
// loader's own search (LD_LIBRARY_PATH, DYLD_LIBRARY_PATH, %PATH%) finds it, as ov::detail::resolve_extension_path
// does. weak_canonical() would otherwise turn it into a CWD anchored absolute path the loader never searches.
std::filesystem::path resolve_library_path(const std::filesystem::path& path) {
    if (is_bare_name(path) && !path_exists(path)) {
        return path;
    }
    const std::filesystem::path absolute = canonical_path(path);
    return path_exists(absolute) ? absolute : path;
}

// OpenVINO runtime of this process: the stable numeric macros (the buildNumber of a developer build also carries the
// commit, e.g. "2026.5.0-23668-174dcd29cff"). Both the runtime extension check below and the version a GenAI extension
// declares are about major.minor.
constexpr uint32_t kOpenVinoVersionMajor = OPENVINO_VERSION_MAJOR;
constexpr uint32_t kOpenVinoVersionMinor = OPENVINO_VERSION_MINOR;

// Its OpenVINO version as a `major.minor[.patch]` tuple for the diagnostics below.
std::string openvino_version_string() {
    return std::to_string(kOpenVinoVersionMajor) + "." + std::to_string(kOpenVinoVersionMinor) + "." +
           std::to_string(OPENVINO_VERSION_PATCH);
}

// "2026.5" / "2026.5.0" / "2026.5.0-23668-abc" -> {2026, 5, 0}; `patch` stays 0 when the string has no patch part.
// Parsing stops at the first character that is neither a digit nor a '.' between the numbers, so the build suffix of a
// developer version is ignored. Returns nullopt when no major.minor pair can be read.
std::optional<std::vector<uint32_t>> parse_version(const std::string& version) {
    std::vector<uint32_t> parts;
    std::size_t pos = 0;
    while (parts.size() < 3 && pos < version.size()) {
        std::size_t end = pos;
        uint64_t number = 0;
        while (end < version.size() && version[end] >= '0' && version[end] <= '9') {
            number = number * 10 + static_cast<uint64_t>(version[end] - '0');
            if (number > std::numeric_limits<uint32_t>::max()) {
                return std::nullopt;
            }
            ++end;
        }
        if (end == pos) {
            return std::nullopt;
        }
        parts.push_back(static_cast<uint32_t>(number));
        pos = end;
        if (pos < version.size() && version[pos] == '.') {
            ++pos;  // continue with the next number; a trailing '.' ends the parse with what was read
            if (pos == version.size()) {
                break;
            }
        } else {
            break;  // e.g. the '-' of "2026.5.0-23668-..." or a pre-release suffix
        }
    }
    if (parts.size() < 2) {
        return std::nullopt;
    }
    if (parts.size() < 3) {
        parts.push_back(0);
    }
    return parts;
}

// Fails unless the OpenVINO runtime of this process can serve the runtime extension target version of the extension.
// The runtime extension ABI is only guaranteed inside one OpenVINO release series: the same major and at least the
// minor the extension was built against.
void validate_runtime_extension_target_version(const std::string& where, const std::string& target) {
    if (target.empty()) {
        return;  // the extension does not constrain the OpenVINO runtime
    }
    const auto parsed = parse_version(target);
    OPENVINO_ASSERT(parsed.has_value(),
                    where,
                    ": invalid runtime extension target version '",
                    target,
                    "' (expected 'major.minor[.patch]', e.g. '",
                    kOpenVinoVersionMajor,
                    ".",
                    kOpenVinoVersionMinor,
                    "')");
    const auto& target_version = *parsed;
    OPENVINO_ASSERT(target_version[0] == kOpenVinoVersionMajor && target_version[1] <= kOpenVinoVersionMinor,
                    where,
                    ": built for OpenVINO ",
                    target,
                    ", which the OpenVINO runtime of this process (",
                    openvino_version_string(),
                    ") cannot serve: the runtime extension ABI is only valid within one OpenVINO release series");
}

class HostServices final : public extension_sdk::IHostServices {
public:
    ov::Core& core() override {
        return utils::singleton_core();
    }
};

HostServices& host_services() {
    static HostServices services;
    return services;
}

// Collects what one extension submits through `register_capabilities()`: the keys it declares are written to the local
// `pending` index, and the single index of the host is only read, to reject a key another extension already serves.
class Registrar final : public extension_sdk::IRegistrar {
public:
    Registrar(std::string where, const std::map<CapabilityKey, CapabilityEntry>& index)
        : m_where(std::move(where)),
          m_index(index) {}

    void add_generic_pipeline_provider(extension_sdk::IGenericPipelineProvider* provider) override {
        OPENVINO_ASSERT(provider != nullptr, m_where, ": add_generic_pipeline_provider(nullptr)");
        OPENVINO_ASSERT(!m_provider, m_where, ": registers a GenericPipelineProvider more than once");
        m_provider = provider;
        // And every key it declares, in the order it declares them: the first problem reached fails the load. A key can
        // be rejected two ways: it collides with the index of the host, which is recorded and raised by the host after
        // the hook returned, or it is malformed (an empty name), which is recorded the same way instead of thrown, so
        // that the extension cannot swallow its own verdict by catching inside register_capabilities().
        const std::vector<std::string> tasks = provider->declared_tasks();
        for (const auto& task : tasks) {
            add({KeyKind::Task, task}, provider, "task");
        }
    }

    void add_model_exporter(extension_sdk::IModelExporter* exporter) override {
        OPENVINO_ASSERT(exporter != nullptr, m_where, ": add_model_exporter(nullptr)");
        OPENVINO_ASSERT(!m_exporter, m_where, ": registers a ModelExporter more than once");
        m_exporter = exporter;
        const std::vector<std::string> model_types = exporter->declared_model_types();
        record(!model_types.empty(), ": ModelExporter declares no model types");
        for (const auto& model_type : model_types) {
            add({KeyKind::ModelType, model_type}, exporter, "model type");
        }
    }

    /** The keys this extension declares, each with the capability that serves it. */
    const std::map<CapabilityKey, CapabilityEntry>& pending() const {
        return m_pending;
    }

    /**
     * The first key another extension already serves, as the diagnostic of this layer spells it; empty when there is
     * none. Recorded rather than thrown: the host raises it after `register_capabilities()` returned, so that an
     * extension cannot swallow the conflict by catching it inside its own registration hook.
     */
    const std::string& conflict() const {
        return m_conflict;
    }

private:
    // The conflict check of the host: one key serves exactly one capability. `name` spells the kind as the diagnostics
    // of this layer always have.
    void add(const CapabilityKey& key, void* capability, const char* name) {
        record(!key.second.empty(), ": declares an empty ", name, " name");
        if (key.second.empty()) {
            return;  // malformed: it is no key of the index, only the recorded diagnostic stays
        }
        const auto [entry, inserted] = m_pending.emplace(key, CapabilityEntry{});
        // Both registrations come from this extension: it is its own predecessor.
        record(inserted, ": declares ", name, " '", key.second, "' which is already declared by the extension itself");
        if (!inserted) {
            return;
        }
        if (key.first == KeyKind::Task) {
            entry->second.provider = static_cast<extension_sdk::IGenericPipelineProvider*>(capability);
        } else {
            entry->second.exporter = static_cast<extension_sdk::IModelExporter*>(capability);
        }
        const auto registered = m_index.find(key);
        if (registered != m_index.end()) {
            record(false,
                   ": declares ",
                   name,
                   " '",
                   key.second,
                   "' which is already declared by '",
                   registered->second.extension->path.string(),
                   "'");
        }
    }

    template <typename... Args>
    void record(bool ok, const Args&... parts) {
        if (ok || !m_conflict.empty()) {
            return;  // the first conflict reached fails the load
        }
        std::ostringstream stream;
        stream << m_where;
        (stream << ... << parts);
        m_conflict = stream.str();
    }

    std::string m_where;
    const std::map<CapabilityKey, CapabilityEntry>& m_index;  // read only: what the loaded extensions serve
    std::map<CapabilityKey, CapabilityEntry> m_pending;       // what this extension declares
    std::string m_conflict;
    extension_sdk::IGenericPipelineProvider* m_provider = nullptr;
    extension_sdk::IModelExporter* m_exporter = nullptr;
};

// The name of a manifest only identifies an extension when it was actually declared: the host substitutes a placeholder
// for an unnamed extension, and two of those are not a conflict.
bool manifest_name_is_identity(const std::string& name) {
    return !name.empty() && name != "<unnamed>";
}

// Runs the handshake. Throws ov::Exception, never leaves a half initialized module behind. The keys of the extension
// come back in `submitted`, stamped with the owner; a key that `registered` (the index of the host) already serves
// fails the load, and the caller adds `submitted` to that index only when its whole load succeeds. `loaded` names the
// extensions the host already accepted: the manifest name of this one must not be claimed by any of them.
std::shared_ptr<LoadedExtension> handshake(const std::filesystem::path& path,
                                           void* library,
                                           void* entry_symbol,
                                           const std::vector<std::shared_ptr<LoadedExtension>>& loaded,
                                           const std::map<CapabilityKey, CapabilityEntry>& registered,
                                           std::map<CapabilityKey, CapabilityEntry>& submitted) {
    submitted.clear();
    static const std::string genai_version = ov::genai::get_version().buildNumber;
    const char* host_tag = extension_sdk::abi_tag();

    OvGenaiExtensionHostInfo host{};
    host.struct_size = sizeof(host);
    host.spi_major = OV_GENAI_EXTENSION_SDK_SPI_MAJOR;
    host.spi_minor = OV_GENAI_EXTENSION_SDK_SPI_MINOR;
    host.abi_tag = host_tag;
    host.genai_version = genai_version.c_str();
    host.services = &host_services();

    OvGenaiExtensionManifest manifest{};
    manifest.struct_size = sizeof(manifest);
    const int status = reinterpret_cast<ov_genai_query_extension_fn>(entry_symbol)(&host, &manifest);

    auto result = std::make_shared<LoadedExtension>();
    result->library = library;
    result->module = manifest.module;
    result->destroy = manifest.destroy;  // ~LoadedExtension releases the module on any failure below

    const std::string where = "GenAI extension '" + path.string() + "'";
    OPENVINO_ASSERT(status == OV_GENAI_EXT_OK, where, ": entry point failed with status ", status);
    OPENVINO_ASSERT(manifest.struct_size >= OV_GENAI_EXTENSION_MANIFEST_TARGET_VERSION_OFFSET,
                    where,
                    ": manifest is too small (",
                    manifest.struct_size,
                    " < ",
                    OV_GENAI_EXTENSION_MANIFEST_TARGET_VERSION_OFFSET,
                    ")");
    OPENVINO_ASSERT(manifest.spi_major == OV_GENAI_EXTENSION_SDK_SPI_MAJOR &&
                        manifest.spi_minor <= OV_GENAI_EXTENSION_SDK_SPI_MINOR,
                    where,
                    ": SPI version mismatch, extension ",
                    manifest.spi_major,
                    ".",
                    manifest.spi_minor,
                    " vs host ",
                    OV_GENAI_EXTENSION_SDK_SPI_MAJOR,
                    ".",
                    OV_GENAI_EXTENSION_SDK_SPI_MINOR);
    OPENVINO_ASSERT(manifest.abi_tag != nullptr && std::strcmp(manifest.abi_tag, host_tag) == 0,
                    where,
                    ": ABI mismatch, extension '",
                    manifest.abi_tag ? manifest.abi_tag : "<null>",
                    "' vs host '",
                    host_tag,
                    "'");
    OPENVINO_ASSERT(manifest.module != nullptr && manifest.destroy != nullptr,
                    where,
                    ": manifest has no module or no destroy function");

    result->name = manifest.name ? manifest.name : "<unnamed>";
    result->version = manifest.version ? manifest.version : "";
    result->path = path;
    if (manifest.struct_size >= OV_GENAI_EXTENSION_MANIFEST_TARGET_VERSION_OFFSET + sizeof(manifest.runtime_extension_target_version) &&
        manifest.runtime_extension_target_version != nullptr) {
        // SPI 1.0 additive field: only read when the extension reports a manifest big enough to hold it.
        validate_runtime_extension_target_version(where, manifest.runtime_extension_target_version);
    }
    if (manifest.runtime_extension_count > 0) {
        OPENVINO_ASSERT(manifest.runtime_extension_sonames != nullptr,
                        where,
                        ": runtime_extension_count > 0 but no sonames");
        for (uint32_t i = 0; i < manifest.runtime_extension_count; ++i) {
            OPENVINO_ASSERT(manifest.runtime_extension_sonames[i] != nullptr &&
                                manifest.runtime_extension_sonames[i][0] != '\0',
                            where,
                            ": empty runtime extension soname");
            result->runtime_extension_sonames.emplace_back(manifest.runtime_extension_sonames[i]);
        }
    }
    // Manifest names identify an extension across builds: two different libraries claiming the same name are a
    // packaging error (a stale copy, a renamed fork) and would make the diagnostics of the router ambiguous. Checked
    // before the hook runs, so that the rejected name causes no registration of any kind.
    if (manifest_name_is_identity(result->name)) {
        for (const auto& existing : loaded) {
            if (existing->name == result->name) {
                OPENVINO_THROW("GenAI extension '",
                               path.string(),
                               "' declares the name '",
                               result->name,
                               "' which is already claimed by '",
                               existing->path.string(),
                               "'. Load only one of them.");
            }
        }
    }
    // The module submits its capabilities; the registrar rejects the keys another extension already serves, so that the
    // load fails right here. `LoadedExtension::destroy` releases the module on that path. The hook is not noexcept: an
    // exception of its own is reported like any other, and a conflict it caught itself is raised below.
    Registrar registrar(where, registered);
    try {
        manifest.module->register_capabilities(registrar);
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception& e) {
        OPENVINO_THROW(where, ": ", e.what());
    } catch (...) {
        OPENVINO_THROW(where, ": register_capabilities() failed with an unknown exception");
    }
    // Raised outside the try block: the host owns the verdict on the keys, whatever the extension caught and dropped.
    OPENVINO_ASSERT(registrar.conflict().empty(), registrar.conflict());
    const auto& declared = registrar.pending();
    OPENVINO_ASSERT(!declared.empty() || !result->runtime_extension_sonames.empty(),
                    where,
                    ": provides none of the capabilities of this host (GenericPipelineProvider, ModelExporter, a "
                    "Runtime extension)");
    // `submitted` is this function's own out-parameter; the keys get their owner here, so that the index of the host
    // is filled with complete entries only.
    for (const auto& [key, entry] : declared) {
        submitted.insert_or_assign(key, CapabilityEntry{result, entry.provider, entry.exporter});
    }
    return result;
}

bool has_ov_entry(void* library) {
    // Only entry points the library defines itself: dlsym() also reaches the DT_NEEDED dependencies, and a GenAI
    // extension that links the Runtime extension must not be mistaken for one that provides it.
    return find_own_symbol(library, kOvQueryEntryName) != nullptr ||
           find_own_symbol(library, kOvEntryName) != nullptr ||
           find_own_symbol(library, kOvLegacyEntryName) != nullptr;
}

// Top level `task` of <models_path>/openvino_genai_pipeline.json; empty if the file does not exist.
std::string read_pipeline_task(const std::filesystem::path& models_path) {
    const auto config = models_path / kPipelineConfigName;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(config, ec)) {
        return {};
    }
    const auto size = std::filesystem::file_size(config, ec);
    OPENVINO_ASSERT(!ec && size <= kMaxPipelineConfigBytes,
                    "'",
                    config.string(),
                    "' is unreadable or larger than ",
                    kMaxPipelineConfigBytes,
                    " bytes");
    std::ifstream stream(config, std::ios::binary);
    OPENVINO_ASSERT(stream.good(), "'", config.string(), "' cannot be opened for reading");
    const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    // A short read is not a JSON error: assert on the stream state first, so that an I/O failure while reading is
    // reported as such instead of as "not valid JSON".
    OPENVINO_ASSERT(!stream.bad(), "'", config.string(), "' cannot be read: ", std::strerror(errno));
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& e) {
        OPENVINO_THROW("'", config.string(), "' is not valid JSON: ", e.what());
    }
    OPENVINO_ASSERT(json.is_object() && json.contains("task") && json["task"].is_string() &&
                        !json["task"].get<std::string>().empty(),
                    "'",
                    config.string(),
                    "' must be a JSON object with a non-empty string field 'task'");
    return json["task"].get<std::string>();
}

}  // namespace

LoadedExtension::~LoadedExtension() {
    if (module != nullptr && destroy != nullptr) {
        destroy(module);
    }
}

ExtensionRegistry& ExtensionRegistry::instance() {
    static ExtensionRegistry* registry = new ExtensionRegistry();
    return *registry;
}

void ExtensionRegistry::add_library(const std::filesystem::path& library_path) {
    // A path that exists on disk is canonicalized; a bare library name ("libfoo.so" found through LD_LIBRARY_PATH) is
    // handed to the loader as is and its real location is learned from the loaded module below.
    const std::filesystem::path requested = resolve_library_path(library_path);

    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_paths.count(requested) || m_paths.count(canonical_path(requested))) {
        return;
    }

    void* library = open_library(requested);
    // Dedup key: the file the loader actually opened, not the string the caller passed. Loading "libfoo.so" through
    // the system search and the same file by its full path must register the extension once.
    const std::filesystem::path path = [&] {
        const std::filesystem::path resolved = module_path(library);
#    if defined(__APPLE__)
        // A library loaded by a bare file name that exports no entry point has no code symbol to attribute to it; an
        // empty answer keeps the bare name, which the loader itself resolves, instead of anchoring it to the current
        // directory.
        if (resolved.empty() && is_bare_name(requested)) {
            return requested;
        }
#    endif
        return resolved.empty() ? canonical_path(requested) : canonical_path(resolved);
    }();
    if (m_paths.count(path)) {
        return;  // the same file was registered under its canonical path already
    }
    // D5: a library is a GenAI extension when it exports the GenAI entry, an OpenVINO extension when it exports one of
    // its own; a library with neither may still be an OpenVINO extension that forwards `create_extensions` out of a
    // dependency, which the OpenVINO loader has always accepted. It is handed to the Core, which accepts or rejects it,
    // unless it also exports the GenAI entry and fails that handshake.
    void* genai_entry = find_own_symbol(library, OV_GENAI_EXTENSION_ENTRY_NAME);
    const bool ov_entry = has_ov_entry(library);

    // Everything that can be rejected is checked before the first registration with the OpenVINO Core.
    std::shared_ptr<LoadedExtension> loaded;
    // The keys the GenAI extension declares: they reach the index only once the whole load succeeded.
    std::map<CapabilityKey, CapabilityEntry> declared;
    std::vector<std::filesystem::path> ov_paths;  // libraries to register with the Core, in order
    std::set<std::filesystem::path> dependencies;  // the subset of ov_paths a GenAI extension declares
    if (genai_entry != nullptr) {
        // The manifest name is checked inside the handshake, before the extension registers anything.
        loaded = handshake(path, library, genai_entry, m_extensions, m_capabilities, declared);
        for (const auto& soname : loaded->runtime_extension_sonames) {
            const auto dependency = loaded_library_path(soname);
            if (dependency.empty()) {
                OPENVINO_THROW("GenAI extension '",
                               path.string(),
                               "' depends on '",
                               soname,
                               "' which is not loaded: the DT_NEEDED entry of the extension does not match its "
                               "manifest or the installation layout");
            }
            ov_paths.push_back(canonical_path(dependency));
            dependencies.insert(ov_paths.back());
        }
    }
    if (ov_entry) {
        ov_paths.push_back(path);
    }
    if (genai_entry == nullptr && !ov_entry) {
        ov_paths.push_back(path);  // possibly a library forwarding the OpenVINO entry from its dependency (D5)
    }

    // One copy per process of a Runtime extension a GenAI extension depends on. Unrelated OpenVINO extensions that only
    // share a file name are independent libraries, as they are for ov::Core.
    for (const auto& ov_path : ov_paths) {
        for (const auto& registered : m_ov_extension_paths) {
            if (registered == ov_path || library_stem(registered) != library_stem(ov_path)) {
                continue;
            }
            OPENVINO_ASSERT(!dependencies.count(ov_path) && !m_dependency_paths.count(registered),
                            "OpenVINO extension '",
                            ov_path.string(),
                            "' is a second copy of '",
                            registered.string(),
                            "' that is already registered. Load only one copy: the one the GenAI extension links "
                            "against.");
        }
    }

    for (const auto& ov_path : ov_paths) {
        if (m_paths.count(ov_path)) {
            continue;  // loaded explicitly before: one registration per file
        }
        // OpenVINO runs its own handshake and pins the library; a failure here leaves the GenAI channel unregistered,
        // because its keys are still in `declared`.
        utils::singleton_core().add_extension(ov_path);
        m_ov_extension_paths.push_back(ov_path);
        m_paths.insert(ov_path);
        // A registered dependency is remembered right away: a Core failure of a later path of this list must not make
        // the next load mistake this registration for the second copy of an unregistered extension.
        if (dependencies.count(ov_path)) {
            m_dependency_paths.insert(ov_path);
        }
    }

    if (loaded) {
        m_extensions.push_back(std::move(loaded));
        // Only a load that reached its end adds keys: a rejected one leaves the index of the host untouched.
        m_capabilities.merge(declared);
    }
    m_paths.insert(path);
}

RouteMatch ExtensionRegistry::resolve(const std::string& requested_task, const std::filesystem::path& models_path) {
    const std::string config_task = read_pipeline_task(models_path);
    std::string task = requested_task;
    if (task.empty()) {
        OPENVINO_ASSERT(!config_task.empty(),
                        "GenericPipeline needs a task_type or '",
                        kPipelineConfigName,
                        "' in '",
                        models_path.string(),
                        "'");
        task = config_task;
    } else {
        OPENVINO_ASSERT(config_task.empty() || config_task == task,
                        "task_type '",
                        task,
                        "' does not match the task '",
                        config_task,
                        "' of '",
                        (models_path / kPipelineConfigName).string(),
                        "'");
    }

    {
        std::lock_guard<std::mutex> lock(m_mutex);
        const auto it = m_capabilities.find({KeyKind::Task, task});
        if (it != m_capabilities.end()) {
            // One entry per task: the index rejects a second one at load time.
            return {it->second.extension, task, it->second.provider};
        }
    }
    OPENVINO_THROW("no registered extension declares task '",
                   task,
                   "'. Call ov::genai::dev::add_extension(...) first.");
}

std::optional<ov::AnyMap> ExtensionRegistry::export_model(const std::string& model_type,
                                                          const std::filesystem::path& model_dir,
                                                          const std::filesystem::path& output_dir,
                                                          const ov::AnyMap& options,
                                                          bool dry_run) {
    std::shared_ptr<LoadedExtension> owner;
    extension_sdk::IModelExporter* exporter = nullptr;
    std::vector<std::string> ov_extensions;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        const auto it = m_capabilities.find({KeyKind::ModelType, model_type});
        if (it != m_capabilities.end()) {
            owner = it->second.extension;  // one entry per model type: rejected at load time otherwise
            exporter = it->second.exporter;
        }
        for (const auto& path : m_ov_extension_paths) {
            ov_extensions.push_back(path.string());
        }
    }
    if (!owner) {
        return std::nullopt;
    }

    ov::AnyMap request = options;
    request["model_type"] = model_type;
    request["model_dir"] = model_dir.string();
    request["output_dir"] = output_dir.string();
    if (dry_run) {
        request["dry_run"] = true;
    }
    try {
        // The report comes from the extension library: rebuild every ov::Any wrapper inside the host DSO, exactly as
        // for the outputs of GenericPipeline, so that the caller holds host owned, canonical values only.
        ov::AnyMap report = rewrap_outputs(exporter->export_model(request), "report");
        report["ov_extensions"] = ov_extensions;
        return report;
    } catch (const std::exception& e) {
        OPENVINO_THROW("GenAI extension '", owner->path.string(), "': ", e.what());
    } catch (...) {
        OPENVINO_THROW("GenAI extension '", owner->path.string(), "': export failed with an unknown exception");
    }
}

std::vector<std::string> ExtensionRegistry::declared_model_types() {
    std::set<std::string> types;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto& [key, entry] : m_capabilities) {
            if (key.first == KeyKind::ModelType) {
                types.insert(key.second);
            }
        }
    }
    return {types.begin(), types.end()};
}

}  // namespace detail
}  // namespace genai
}  // namespace ov
