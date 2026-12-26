// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <thread>
#include <vector>
#ifdef _WIN32
#    include <process.h>  // _getpid: <unistd.h> and getpid() do not exist on Windows
#else
#    include <unistd.h>
#endif

#include "openvino/genai/extensions.hpp"
#include "openvino/genai/dev/extension_export.hpp"
#include "openvino/genai/dev/extensions.hpp"
#include "openvino/genai/dev/generic_pipeline.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/tensor.hpp"

namespace {

/// The process id, portable: Windows spells it _getpid() from <process.h>, POSIX getpid() from <unistd.h>. It only
/// makes the temporary directories of the tests unique per process.
long current_process_id() {
#ifdef _WIN32
    return static_cast<long>(::_getpid());
#else
    return static_cast<long>(::getpid());
#endif
}

std::string mock_path(const std::string& name) {
    return std::string(MOCK_EXT_DIR) + "/" + name + MOCK_EXT_SUFFIX;
}

/// Directory of the mock extension libraries: the loader searches it when it is given a bare library name.
std::string mock_dir() {
    return MOCK_EXT_DIR;
}

/// Bare library name of a mock, the way a user passes a library found through RPATH / LD_LIBRARY_PATH / PATH.
std::string mock_bare_name(const std::string& name) {
    return name + MOCK_EXT_SUFFIX;
}

/// Sets / restores one environment variable for the lifetime of the object (the loader reads LD_LIBRARY_PATH / PATH at
/// the first dlopen / LoadLibraryW that needs the search path, so it must be set before the load under test).
class ScopedPathEnv {
public:
    ScopedPathEnv(const char* name, const std::string& value) : m_name(name) {
        const char* previous = std::getenv(name);
        m_had_previous = previous != nullptr;
        m_previous = previous ? previous : "";
#ifdef _WIN32
        _putenv_s(name, value.c_str());
#else
        ::setenv(name, value.c_str(), 1);
#endif
    }
    ~ScopedPathEnv() {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), m_had_previous ? m_previous.c_str() : "");
#else
        if (m_had_previous) {
            ::setenv(m_name.c_str(), m_previous.c_str(), 1);
        } else {
            ::unsetenv(m_name.c_str());
        }
#endif
    }
    ScopedPathEnv(const ScopedPathEnv&) = delete;
    ScopedPathEnv& operator=(const ScopedPathEnv&) = delete;

private:
    std::string m_name;
    std::string m_previous;
    bool m_had_previous = false;
};

// Creates a model directory whose openvino_genai_pipeline.json names the task of `marker` ("" = no JSON file).
std::filesystem::path make_model_dir(const std::string& name, const std::string& marker) {
    static const auto root = std::filesystem::temp_directory_path() /
                             ("genai_ext_host_tests_" + std::to_string(current_process_id()));
    static const std::map<std::string, std::string> tasks = {{"echo.marker", "ext_echo"},
                                                              {"echo2.marker", "ext_echo2"},
                                                              {"echo3.marker", "ext_echo3"},
                                                              {"dual.marker", "ext_dual"},
                                                              {"any.marker", "ext_echo"},
                                                              {"nestedcb.marker", "ext_nested_cb"}};
    auto dir = root / name;
    std::filesystem::create_directories(dir);
    if (!marker.empty()) {
        std::ofstream(dir / "openvino_genai_pipeline.json") << "{\"task\": \"" << tasks.at(marker) << "\"}";
    }
    return dir;
}

std::filesystem::path make_model_dir_with_json(const std::string& name, const std::string& json) {
    auto dir = make_model_dir(name, "");
    std::ofstream(dir / "openvino_genai_pipeline.json") << json;
    return dir;
}

template <typename F>
std::string error_of(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

class HostExtensionTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ov::genai::dev::add_extension(mock_path("mock_ok"));
    }
};

}  // namespace

TEST_F(HostExtensionTest, AddExtensionIsIdempotent) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok")));
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok")));
}

#if !defined(_WIN32) && !defined(__APPLE__)
// Unix only: dlopen() has a search path an env variable can extend without touching the loader's cache. dyld reads
// DYLD_LIBRARY_PATH once, at process startup, so an Apple process cannot change it from inside a test.
TEST_F(HostExtensionTest, BareLibraryNameIsResolvedThroughLD_LIBRARY_PATH) {
    // mock_ok is already registered by SetUpTestSuite through its full path: the bare name must be a no-op, not a
    // second registration of the same file.
    ScopedPathEnv library_path("LD_LIBRARY_PATH", mock_dir());
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_bare_name("mock_ok")));
    // Still exactly one registration: the duplicate task of a second load would be rejected.
    auto dir = make_model_dir("bare_idempotent", "echo.marker");
    EXPECT_EQ(ov::genai::dev::GenericPipeline(dir, "CPU").task_type(), "ext_echo");
}
#endif

TEST_F(HostExtensionTest, BareLibraryNameInCurrentDirectoryIsDeduplicatedWithTheFullPath) {
    // A bare name of a file in the current directory: the load path is the loader's own (`dlopen("mock_ok3.so")` /
    // `LoadLibraryW`), and the dedup key must be the canonical file the loader opened, so that the full path of the
    // same file does not register the extension twice.
    const auto cwd = std::filesystem::current_path();
    std::filesystem::current_path(mock_dir());
    auto restore = [&cwd] {
        std::filesystem::current_path(cwd);
    };
    const std::string bare = mock_bare_name("mock_ok3");
    try {
        EXPECT_NO_THROW(ov::genai::dev::add_extension(bare));
    } catch (...) {
        restore();
        throw;
    }
    restore();

    // Same file, full path: one registration per file. A second registration would trip the duplicate task check.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok3")));
    auto dir = make_model_dir("bare_cwd", "echo3.marker");
    EXPECT_EQ(ov::genai::dev::GenericPipeline(dir, "CPU").task_type(), "ext_echo3");
}

#if !defined(_WIN32) && !defined(__APPLE__)
// GA-4. Every other bare-name case either finds the mock in the current directory or resolves a library that is already
// registered. This one runs in its own process (CTest ENVIRONMENT, src/extension_sdk/tests/CMakeLists.txt) whose
// LD_LIBRARY_PATH names the fixture directory, so the first load of "mock_ok3.so" is a genuine loader search path lookup
// of a file that is NOT in the current directory: only the path the loader reports, not the input string, can be the
// dedup key. The full path of the same file must then be a no-op, and its task must be served exactly once.
TEST_F(HostExtensionTest, BareLibraryNameIsResolvedThroughTheSearchPathAndDeduplicatedWithTheFullPath) {
    const char* search_path = std::getenv("LD_LIBRARY_PATH");
    if (search_path == nullptr || std::string(search_path).find(mock_dir()) == std::string::npos) {
        GTEST_SKIP() << "run through CTest: this case needs LD_LIBRARY_PATH=" << mock_dir()
                     << " at process startup";
    }
    // otherwise a file in the current directory would shadow the search path
    ASSERT_NE(std::filesystem::current_path(), std::filesystem::path(mock_dir()));
    ASSERT_FALSE(std::filesystem::exists(mock_bare_name("mock_ok3"))) << "the current directory holds the mock";

    // Nothing has loaded mock_ok3 in this process yet: the bare name is the first load and only the loader's search path
    // can find it. A dedup key taken from the input string would not match the full path below.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_bare_name("mock_ok3")));
    auto dir = make_model_dir("bare_search_path", "echo3.marker");
    EXPECT_EQ(ov::genai::dev::GenericPipeline(dir, "CPU").task_type(), "ext_echo3");

    // The same file by its full path: one registration per file. A second registration would trip the duplicate task
    // check of add_library.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok3")));
    EXPECT_EQ(ov::genai::dev::GenericPipeline(dir, "CPU").task_type(), "ext_echo3");
}
#endif

TEST_F(HostExtensionTest, BareLibraryNameThatTheLoaderCanNotFindIsReported) {
    // No directory separator and no such file: the bare name goes to the loader as is (system search), which fails
    // with the library name in its diagnostic.
    auto msg = error_of([] {
        ov::genai::dev::add_extension(std::filesystem::path("libnothing_is_here.so"));
    });
    EXPECT_NE(msg.find("Cannot load extension library"), std::string::npos) << msg;
    EXPECT_NE(msg.find("libnothing_is_here.so"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, LibraryWithoutAnyEntryIsHandedToTheCore) {
    // D5: the OpenVINO loader accepts `create_extensions` that a library only re-exports, and a library with no entry of
    // its own cannot be told apart from one here. It goes to the Core, whose loader refuses it.
    auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_no_entry"));
    });
    EXPECT_FALSE(msg.empty());
    EXPECT_EQ(msg.find("not an OpenVINO / GenAI extension"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, MissingFileIsRejected) {
    auto msg = error_of([] {
        ov::genai::dev::add_extension(std::filesystem::path("/nonexistent/libnothing.so"));
    });
    EXPECT_NE(msg.find("Cannot load extension library"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, SpiMismatchRollsBack) {
    auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_bad_spi"));
    });
    EXPECT_NE(msg.find("SPI version mismatch"), std::string::npos) << msg;
    auto dir = make_model_dir("bad_spi", "");
    auto msg2 = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_bad_spi", dir, "CPU");
    });
    EXPECT_NE(msg2.find("no registered extension declares task 'ext_bad_spi'"), std::string::npos) << msg2;
    // retry still fails the same way: nothing was recorded
    EXPECT_FALSE(error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_bad_spi"));
    }).empty());
}

TEST_F(HostExtensionTest, AbiTagMismatchIsRejected) {
    auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_bad_abi"));
    });
    EXPECT_NE(msg.find("ABI mismatch"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, UndefinedSymbolIsRejectedAtLoadTime) {
#ifdef _WIN32
    // The fixture is Unix only (src/extension_sdk/tests/CMakeLists.txt): on Windows an unresolved import fails the
    // link of the mock itself, so there is no library left to load.
    GTEST_SKIP() << "mock_undefined_symbol is built only on Unix (-undefined dynamic_lookup / --unresolved-symbols)";
#else
    // RTLD_NOW resolves every symbol in dlopen; RTLD_LAZY would only fail when the function is first called.
    auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_undefined_symbol"));
    });
    EXPECT_NE(msg.find("Cannot load extension library"), std::string::npos) << msg;
#endif
}

// The test fixture loads mock_ok, whose task is "ext_echo": a second library claiming that task is a duplicate
// registration on the `(KeyKind, key)` entry of the host index, so its load fails and the first one keeps the key.
// The failure is immediate (no task is registered for the rejected library) and the first owner keeps serving the key.
TEST_F(HostExtensionTest, DuplicateTaskIsRejected) {
    auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_dup_task"));
    });
    EXPECT_NE(msg.find("declares task 'ext_echo'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("already declared"), std::string::npos) << msg;
    auto dir = make_model_dir("dup_task_owner", "echo.marker");
    EXPECT_EQ(ov::genai::dev::GenericPipeline(dir, "CPU").task_type(), "ext_echo");
}

// One extension may declare a key twice as well: the second registration of the same `(KeyKind, key)` entry is a
// conflict even when both come from the same extension.
TEST_F(HostExtensionTest, DuplicateTaskOfOneExtensionIsRejected) {
    auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_dup_task_in_extension"));
    });
    EXPECT_NE(msg.find("declares task 'ext_dup_task_in_extension'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("already declared"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, DualChannelLibraryLoadsBothEntries) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dual")));
    auto dir = make_model_dir("dual", "dual.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    EXPECT_EQ(pipe.task_type(), "ext_dual");
    // The same file also exports the OpenVINO entry point: it reached the Core as well, and the report lists it once.
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto report = ov::genai::dev::export_model_with_extensions("mock_model", "/m", "/o", {}, /*dry_run=*/true);
    ASSERT_TRUE(report.has_value());
    const auto ov_extensions = report->at("ov_extensions").as<std::vector<std::string>>();
    const auto dual_entries = std::count_if(ov_extensions.begin(), ov_extensions.end(), [](const std::string& path) {
        return std::filesystem::path(path).stem().string() == "mock_dual";
    });
    EXPECT_EQ(dual_entries, 1);
}

// A library the user passes that is no GenAI extension is forwarded to the Core unchanged and recorded for the report:
// a caller that loads it for its own Core (genai-cli: the ops of its IRs) has to see it there.
TEST_F(HostExtensionTest, OpenVinoOnlyLibraryIsForwardedToCore) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ov_only")));
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto report = ov::genai::dev::export_model_with_extensions("mock_model", "/m", "/o", {}, /*dry_run=*/true);
    ASSERT_TRUE(report.has_value());
    const auto ov_extensions = report->at("ov_extensions").as<std::vector<std::string>>();
    EXPECT_EQ(std::count_if(ov_extensions.begin(), ov_extensions.end(), [](const std::string& path) {
                  return std::filesystem::path(path).stem().string() == "mock_ov_only";
              }),
              1);
}

TEST_F(HostExtensionTest, FailedOpenVinoChannelRollsBackGenAiChannel) {
    auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_ov_fail"));
    });
    EXPECT_FALSE(msg.empty());
    auto dir = make_model_dir("ov_fail", "");
    auto msg2 = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_ov_fail", dir, "CPU");
    });
    EXPECT_NE(msg2.find("no registered extension declares task 'ext_ov_fail'"), std::string::npos) << msg2;
}

TEST_F(HostExtensionTest, RoutesByJsonTask) {
    ov::genai::dev::add_extension(mock_path("mock_ok2"));
    auto dir1 = make_model_dir("route1", "echo.marker");
    auto dir2 = make_model_dir("route2", "echo2.marker");
    EXPECT_EQ(ov::genai::dev::GenericPipeline(dir1, "CPU").task_type(), "ext_echo");
    EXPECT_EQ(ov::genai::dev::GenericPipeline(dir2, "CPU").task_type(), "ext_echo2");
    EXPECT_EQ(ov::genai::dev::GenericPipeline("ext_echo", dir1, "CPU").task_type(), "ext_echo");
}

TEST_F(HostExtensionTest, NoTaskAndNoJsonIsRejected) {
    auto dir = make_model_dir("unclaimed", "");
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU");
    });
    EXPECT_NE(msg.find("needs a task_type or 'openvino_genai_pipeline.json'"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, ExplicitTaskMustMatchJson) {
    auto dir = make_model_dir("wrong_task", "echo2.marker");
    ov::genai::dev::add_extension(mock_path("mock_ok2"));
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_echo", dir, "CPU");
    });
    EXPECT_NE(msg.find("does not match the task 'ext_echo2'"), std::string::npos) << msg;
    // Both tasks are declared by a loaded extension, so nothing but the comparison of the two names can reject it, and
    // the diagnostic names both of them and the file they disagree about.
    EXPECT_NE(msg.find("task_type 'ext_echo'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("openvino_genai_pipeline.json"), std::string::npos) << msg;
    // without a JSON file the explicit task alone is enough, and must be declared by some extension
    auto no_json = make_model_dir("no_json", "");
    auto msg2 = error_of([&] {
        ov::genai::dev::GenericPipeline("no_such_task", no_json, "CPU");
    });
    EXPECT_NE(msg2.find("no registered extension declares task 'no_such_task'"), std::string::npos) << msg2;
    EXPECT_EQ(ov::genai::dev::GenericPipeline("ext_echo", no_json, "CPU").task_type(), "ext_echo");
}

TEST_F(HostExtensionTest, MalformedPipelineJsonIsRejected) {
    for (const std::string& json : {std::string("{not json"), std::string("[]"), std::string("{\"task\": 5}"),
                                    std::string("{\"task\": \"\"}"), std::string("{}")}) {
        auto dir = make_model_dir_with_json("bad_json", json);
        auto msg = error_of([&] {
            ov::genai::dev::GenericPipeline(dir, "CPU");
        });
        EXPECT_NE(msg.find("openvino_genai_pipeline.json"), std::string::npos) << json << " -> " << msg;
    }
}

TEST_F(HostExtensionTest, OversizedPipelineJsonIsRejected) {
    auto dir = make_model_dir_with_json("huge_json", "{\"task\": \"ext_echo\", \"pad\": \"" +
                                                        std::string(2u << 20, 'x') + "\"}");
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU");
    });
    EXPECT_NE(msg.find("larger than"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, DeviceAndPropertiesReachTheRunner) {
    auto dir = make_model_dir("props", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "GPU", {{"cache_dir", "./c"}, {"depth", 3}});
    auto out = pipe.generate(ov::AnyMap{});
    EXPECT_EQ(out.at("device").as<std::string>(), "GPU@props");
    auto keys = out.at("prop_keys").as<std::vector<std::string>>();
    EXPECT_EQ(keys, (std::vector<std::string>{"cache_dir", "depth"}));
}

TEST_F(HostExtensionTest, VariadicConstructorsCompile) {
    auto dir = make_model_dir("variadic", "echo.marker");
    ov::genai::dev::GenericPipeline a(dir, "CPU", std::pair<std::string, ov::Any>{"cache_dir", "x"});
    ov::genai::dev::GenericPipeline b("ext_echo", dir, "CPU", std::pair<std::string, ov::Any>{"cache_dir", "x"});
    auto out = a.generate(std::pair<std::string, ov::Any>{"k", int64_t{1}});
    EXPECT_EQ(out.at("k").as<int64_t>(), 1);
}

TEST_F(HostExtensionTest, ExtensionsPropertyLoadsThroughTheRegistryAndIsStripped) {
    // mock_ok2 is not loaded explicitly: the property alone makes its task resolvable.
    auto dir = make_model_dir("strip", "echo2.marker");
    ov::genai::dev::GenericPipeline pipe(dir,
                                    "CPU",
                                    {ov::genai::extensions(std::vector<std::filesystem::path>{mock_path("mock_ok2")}),
                                     {"keep", 1}});
    EXPECT_EQ(pipe.task_type(), "ext_echo2");
    auto keys = pipe.generate(ov::AnyMap{}).at("prop_keys").as<std::vector<std::string>>();
    EXPECT_EQ(keys, (std::vector<std::string>{"keep"}));
    // Same library again, by property and explicitly: one registration.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok2")));
    EXPECT_NO_THROW(ov::genai::dev::GenericPipeline(
        dir,
        "CPU",
        {ov::genai::extensions(std::vector<std::filesystem::path>{mock_path("mock_ok2")})}));
}

// The `extensions` property is loaded before the task is routed. Both are arguments of one construction, and C++ leaves
// their evaluation order unspecified: only a statement sequence makes the order independent of the compiler.
TEST_F(HostExtensionTest, TaskOfAPropertyOnlyExtensionIsResolved) {
    auto dir = make_model_dir("lazy", "");
    const ov::AnyMap properties{
        ov::genai::extensions(std::vector<std::filesystem::path>{mock_path("mock_lazy")})};
    ov::genai::dev::GenericPipeline pipe("ext_lazy", dir, "CPU", properties);
    EXPECT_EQ(pipe.task_type(), "ext_lazy");
}

TEST_F(HostExtensionTest, ExtensionsPropertyWithRejectedLibraryFails) {
    auto dir = make_model_dir("strip_bad", "echo.marker");
    const auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(
            dir,
            "CPU",
            {ov::genai::extensions(std::vector<std::filesystem::path>{"/does/not/matter.so"})});
    });
    EXPECT_NE(msg.find("Cannot load extension library"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, ExporterOnlyLibraryIsAccepted) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_exporter_only")));
    const auto report = ov::genai::dev::export_model_with_extensions("mock_model_only", "/model", "/out", {}, true);
    EXPECT_TRUE(report.has_value());
}

// A provider that declares no task is a capability that is absent, not an error: the other capabilities of the extension
// (here the exporter) are kept.
TEST_F(HostExtensionTest, ExtensionDeclaringNoTasksKeepsItsOtherCapabilities) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_no_tasks_exporter")));
    const auto types = ov::genai::dev::declared_model_types();
    EXPECT_NE(std::find(types.begin(), types.end(), "mock_model_no_tasks"), types.end());
}

// MOCK_DIR_USER exists only where the mock does; _WIN32 alone is not enough (the fixture needs the OpenVINO developer API).
#ifdef MOCK_DIR_USER
// The dependency sits next to the library, in a directory no search path names: only the library's own directory search
// (which the OpenVINO loader performs) finds it.
TEST_F(HostExtensionTest, DependencyNextToTheLibraryIsFound) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(std::filesystem::path(MOCK_DIR_USER)));
}
#endif

TEST_F(HostExtensionTest, LibraryWithoutAnyCapabilityIsRejected) {
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_no_capability"));
    });
    EXPECT_NE(msg.find("provides none of the capabilities"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, OpenVinoQueryEntryAloneIsRecognizedAsAnExtension) {
    // Forwarded to the OpenVINO Core, whose handshake rejects it: not the "neither entry point" error of the host.
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_ov_query_only"));
    });
    EXPECT_FALSE(msg.empty());
    EXPECT_EQ(msg.find("not an OpenVINO / GenAI extension"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, LibraryForwardingCreateExtensionsFromItsDependencyIsHandedToTheCore) {
    // D5: a library with no GenAI entry and no OpenVINO entry of its own is a library for ov::Core to accept or reject --
    // here it exports `create_extensions` only through the Runtime extension it links, which is what the OpenVINO loader
    // has always accepted, so the host must not refuse it for having neither entry point.
#ifndef MOCK_HAS_OV_FORWARDER
    // The fixture links the OpenVINO developer target: a build without it cannot express the case.
    GTEST_SKIP() << "mock_ov_forwarder is built only with openvino::core::dev";
#else
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_ov_forwarder"));
    });
    EXPECT_EQ(msg.find("not an OpenVINO / GenAI extension"), std::string::npos) << msg;
    // Accepted or rejected by the Core: here accepted, and registered once.
    EXPECT_EQ(error_of([] { ov::genai::dev::add_extension(mock_path("mock_ov_forwarder")); }), "");
#endif
}

TEST_F(HostExtensionTest, NonCanonicalPropertyIsRejectedWithPath) {
    struct Custom {};
    auto dir = make_model_dir("badprop", "echo.marker");
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU", {{"custom", Custom{}}});
    });
    EXPECT_NE(msg.find("properties.custom"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, InputsAreNormalizedToCanonicalTypes) {
    auto dir = make_model_dir("normalize", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    ov::AnyMap in{{"i32", int32_t{7}},
                  {"i16", int16_t{-3}},
                  {"u8", uint8_t{200}},
                  {"f32", 1.5f},
                  {"b", true},
                  {"s", std::string("txt")},
                  {"cstr", "literal"},
                  {"vi", std::vector<int>{1, 2}},
                  {"vf", std::vector<float>{0.5f}},
                  {"vs", std::vector<std::string>{"a"}},
                  {"m", ov::AnyMap{{"inner", int32_t{1}}}},
                  {"vm", std::vector<ov::AnyMap>{{{"k", float{2}}}}}};
    auto out = pipe.generate(in);
    EXPECT_EQ(out.at("type_of_i32").as<std::string>(), "int64");
    EXPECT_EQ(out.at("type_of_i16").as<std::string>(), "int64");
    EXPECT_EQ(out.at("type_of_u8").as<std::string>(), "uint64");
    EXPECT_EQ(out.at("type_of_f32").as<std::string>(), "double");
    EXPECT_EQ(out.at("type_of_b").as<std::string>(), "bool");
    EXPECT_EQ(out.at("type_of_cstr").as<std::string>(), "string");
    EXPECT_EQ(out.at("type_of_vi").as<std::string>(), "vec_int64");
    EXPECT_EQ(out.at("type_of_vf").as<std::string>(), "vec_double");
    EXPECT_EQ(out.at("type_of_vs").as<std::string>(), "vec_string");
    EXPECT_EQ(out.at("type_of_m").as<std::string>(), "map");
    EXPECT_EQ(out.at("type_of_vm").as<std::string>(), "vec_map");
    EXPECT_EQ(out.at("i32").as<int64_t>(), 7);
    EXPECT_EQ(out.at("u8").as<uint64_t>(), 200u);
    EXPECT_DOUBLE_EQ(out.at("f32").as<double>(), 1.5);
    EXPECT_EQ(out.at("cstr").as<std::string>(), "literal");
    const auto& inner = out.at("m").as<ov::AnyMap>();
    EXPECT_EQ(inner.at("inner").as<int64_t>(), 1);
}

TEST_F(HostExtensionTest, NonCanonicalInputIsRejectedWithKeyPath) {
    struct Custom {};
    auto dir = make_model_dir("badinput", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    auto msg = error_of([&] {
        pipe.generate(ov::AnyMap{{"x", Custom{}}});
    });
    EXPECT_NE(msg.find("inputs.x"), std::string::npos) << msg;
    EXPECT_NE(msg.find("canonical"), std::string::npos) << msg;

    auto msg2 = error_of([&] {
        pipe.generate(ov::AnyMap{{"m", ov::AnyMap{{"deep", ov::AnyMap{{"bad", Custom{}}}}}}});
    });
    EXPECT_NE(msg2.find("inputs.m.deep.bad"), std::string::npos) << msg2;

    auto msg3 = error_of([&] {
        pipe.generate(ov::AnyMap{{"vm", std::vector<ov::AnyMap>{{}, {{"bad", Custom{}}}}}});
    });
    EXPECT_NE(msg3.find("inputs.vm[1].bad"), std::string::npos) << msg3;
}

TEST_F(HostExtensionTest, OutputTensorOutlivesPipeline) {
    auto dir = make_model_dir("outlive", "echo.marker");
    ov::Tensor tensor;
    {
        ov::genai::dev::GenericPipeline pipe(dir, "CPU");
        auto out = pipe.generate(ov::AnyMap{{"make_tensor", int64_t{16}}});
        tensor = out.at("tensor").as<ov::Tensor>();
    }
    ASSERT_EQ(tensor.get_size(), 16u);
    for (size_t i = 0; i < 16; ++i) {
        EXPECT_FLOAT_EQ(tensor.data<float>()[i], static_cast<float>(i));
    }
}

TEST_F(HostExtensionTest, EmptyOutputTensorIsDropped) {
    auto dir = make_model_dir("emptyout", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    auto out = pipe.generate(ov::AnyMap{{"empty_tensor", true}});
    EXPECT_EQ(out.count("empty"), 0u);
    auto out2 = pipe.generate(ov::AnyMap{{"empty_any", true}});
    EXPECT_EQ(out2.count("emptyany"), 0u);
}

TEST_F(HostExtensionTest, NonCanonicalOutputIsRejected) {
    auto dir = make_model_dir("badoutput", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    auto msg = error_of([&] {
        pipe.generate(ov::AnyMap{{"bad_output", true}});
    });
    EXPECT_NE(msg.find("outputs.bad"), std::string::npos) << msg;
    auto msg2 = error_of([&] {
        pipe.generate(ov::AnyMap{{"callback_output", true}});
    });
    EXPECT_NE(msg2.find("outputs.cb"), std::string::npos) << msg2;
}

// v5.7 5.1: an output owns its memory. The echo runner returns its inputs as is, so an output that is not detached
// still points into the caller's buffer.
TEST_F(HostExtensionTest, PassthroughOutputsDoNotBorrowInputMemory) {
    auto dir = make_model_dir("passthrough", "any.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    std::vector<float> buffer{1.f, 2.f, 3.f, 4.f};
    const ov::Tensor input(ov::element::f32, ov::Shape{4}, buffer.data());
    auto out = pipe.generate(ov::AnyMap{{"x", input}, {"v", std::vector<ov::Tensor>{input}}});
    const auto x = out.at("x").as<ov::Tensor>();
    const auto v = out.at("v").as<std::vector<ov::Tensor>>().at(0);
    buffer.assign(4, -1.f);
    EXPECT_NE(x.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(x.data<float>()[0], 1.f);
    EXPECT_NE(v.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(v.data<float>()[3], 4.f);
}

TEST_F(HostExtensionTest, NestedPassthroughOutputsDoNotBorrowInputMemory) {
    // The echo runner returns each input value as is, a tensor inside a map or a list of maps included: every one of
    // them is detached, not only the top level output.
    auto dir = make_model_dir("nested_passthrough", "any.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    std::vector<float> buffer{1.f, 2.f, 3.f, 4.f};
    const ov::Tensor input(ov::element::f32, ov::Shape{4}, buffer.data());
    auto out = pipe.generate(ov::AnyMap{{"m", ov::AnyMap{{"y", input}}},
                                        {"vm", std::vector<ov::AnyMap>{{{"y", input}}}}});
    const auto m = out.at("m").as<ov::AnyMap>().at("y").as<ov::Tensor>();
    const auto vm = out.at("vm").as<std::vector<ov::AnyMap>>().at(0).at("y").as<ov::Tensor>();
    buffer.assign(4, -1.f);
    EXPECT_NE(m.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(m.data<float>()[0], 1.f);
    EXPECT_NE(vm.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(vm.data<float>()[3], 4.f);
}

TEST_F(HostExtensionTest, NestedInputEchoedToTopLevelOutputDoesNotBorrowInputMemory) {
    // The echo runner answers `nested_tensor` with the tensor of the nested input map: a top level output that borrows
    // an input found one level down.
    auto dir = make_model_dir("nested_input_echo", "any.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    std::vector<float> buffer{1.f, 2.f, 3.f, 4.f};
    const ov::Tensor input(ov::element::f32, ov::Shape{4}, buffer.data());
    auto out = pipe.generate(ov::AnyMap{{"nested_map", ov::AnyMap{{"y", input}}}, {"nested_tensor", true}});
    const auto nested = out.at("tensor").as<ov::Tensor>();
    buffer.assign(4, -1.f);
    EXPECT_NE(nested.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(nested.data<float>()[3], 4.f);
}

// A chunk is handed to the caller's callback, which may keep it: it must not borrow the input either.
// A chunk is handed to the caller's callback, which may keep it: it must not borrow the input either.
TEST_F(HostExtensionTest, StreamedChunksDoNotBorrowInputMemory) {
    auto dir = make_model_dir("chunk_passthrough", "any.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    std::vector<float> buffer{1.f, 2.f};
    ov::Tensor seen;
    // The mock streams the `chunk` template as it is, so the chunk tensor is the input tensor: the host is the only one
    // that can detach it. A tensor of the chunk is taken by value: a reference would be a view of the chunk object, not
    // of its buffer.
    ov::genai::dev::GenericStreamerCallback cb = [&](const ov::AnyMap& chunk) {
        seen = chunk.at("t").as<ov::Tensor>();
        return ov::genai::StreamingStatus::RUNNING;
    };
    const ov::Tensor input(ov::element::f32, ov::Shape{2}, buffer.data());
    pipe.generate(ov::AnyMap{{"chunk", ov::AnyMap{{"t", input}}}, {"video_streamer", cb}});
    ASSERT_TRUE(seen);
    buffer.assign(2, -1.f);
    EXPECT_NE(seen.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(seen.data<float>()[1], 2.f);
}

TEST_F(HostExtensionTest, NestedStreamedChunksDoNotBorrowInputMemory) {
    // The same for a chunk tensor inside a map, a list of tensors or a list of maps: the callback may keep all of them.
    auto dir = make_model_dir("nested_chunk_passthrough", "any.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    std::vector<float> buffer{1.f, 2.f};
    ov::AnyMap seen;
    const ov::Tensor input(ov::element::f32, ov::Shape{2}, buffer.data());
    ov::genai::dev::GenericStreamerCallback cb = [&](const ov::AnyMap& chunk) {
        seen = chunk;
        return ov::genai::StreamingStatus::RUNNING;
    };
    pipe.generate(ov::AnyMap{{"chunk",
                              ov::AnyMap{{"m", ov::AnyMap{{"y", input}}},
                                         {"v", std::vector<ov::Tensor>{input}},
                                         {"vm", std::vector<ov::AnyMap>{{{"y", input}}}}}},
                             {"video_streamer", cb}});
    ASSERT_FALSE(seen.empty());
    const auto m = seen.at("m").as<ov::AnyMap>().at("y").as<ov::Tensor>();
    const auto v = seen.at("v").as<std::vector<ov::Tensor>>().at(0);
    const auto vm = seen.at("vm").as<std::vector<ov::AnyMap>>().at(0).at("y").as<ov::Tensor>();
    buffer.assign(2, -1.f);
    EXPECT_NE(m.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(m.data<float>()[0], 1.f);
    EXPECT_NE(v.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(v.data<float>()[1], 2.f);
    EXPECT_NE(vm.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(vm.data<float>()[1], 2.f);
}

TEST_F(HostExtensionTest, NestedCallbackChunksDoNotBorrowInputMemory) {
    // A callback held by a map, or by an element of a list of maps, is handed to the runner like any other input value
    // and sees the chunk the extension sends through it: those chunks follow the same rule as a top level callback.
    ov::genai::dev::add_extension(mock_path("mock_nested_cb"));  // owns its task: no other test loads it
    auto dir = make_model_dir("nested_callback", "nestedcb.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    std::vector<float> buffer{1.f, 2.f};
    const ov::Tensor input(ov::element::f32, ov::Shape{2}, buffer.data());
    // A status is a small integer: RUNNING (0) for a chunk detached or not, so each callback answers RUNNING only when the
    // tensor it saw no longer borrows the input, STOP otherwise; the task reports the statuses it got back.
    ov::Tensor nested_seen;
    ov::Tensor listed_seen;
    ov::genai::dev::GenericStreamerCallback nested_cb = [&](const ov::AnyMap& chunk) {
        nested_seen = chunk.at("t").as<ov::Tensor>();
        return nested_seen.data<float>() == buffer.data() ? ov::genai::StreamingStatus::STOP
                                                          : ov::genai::StreamingStatus::RUNNING;
    };
    ov::genai::dev::GenericStreamerCallback listed_cb = [&](const ov::AnyMap& chunk) {
        listed_seen = chunk.at("t").as<ov::Tensor>();
        return listed_seen.data<float>() == buffer.data() ? ov::genai::StreamingStatus::STOP
                                                          : ov::genai::StreamingStatus::RUNNING;
    };
    auto out = pipe.generate(ov::AnyMap{{"nested_callbacks", true},
                                        {"chunk", ov::AnyMap{{"t", input}}},
                                        {"nested_map", ov::AnyMap{{"video_streamer", nested_cb}}},
                                        {"listed_map", std::vector<ov::AnyMap>{{{"video_streamer", listed_cb}}}}});
    ASSERT_TRUE(nested_seen) << "the callback inside a map was never called";
    ASSERT_TRUE(listed_seen) << "the callback inside a list of maps was never called";
    EXPECT_EQ(out.at("nested_status").as<int64_t>(), 0) << "a chunk of a nested callback borrows the input";
    EXPECT_EQ(out.at("listed_status").as<int64_t>(), 0) << "a chunk of a listed callback borrows the input";
    buffer.assign(2, -1.f);
    EXPECT_NE(nested_seen.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(nested_seen.data<float>()[1], 2.f);
    EXPECT_NE(listed_seen.data<float>(), buffer.data());
    EXPECT_FLOAT_EQ(listed_seen.data<float>()[1], 2.f);
}

TEST_F(HostExtensionTest, ExtensionExceptionIsTranslated) {
    auto dir = make_model_dir("throws", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    auto msg = error_of([&] {
        pipe.generate(ov::AnyMap{{"throw", std::string("boom 42")}});
    });
    EXPECT_NE(msg.find("boom 42"), std::string::npos) << msg;
    EXPECT_THROW(pipe.generate(ov::AnyMap{{"throw", std::string("x")}}), ov::Exception);
    // pipeline is still usable afterwards
    EXPECT_NO_THROW(pipe.generate(ov::AnyMap{{"k", int64_t{1}}}));
}

TEST_F(HostExtensionTest, CreateRunnerFailureIsTranslated) {
    auto dir = make_model_dir("createfail", "echo.marker");
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU", {{"fail_create", true}});
    });
    EXPECT_NE(msg.find("create_runner failure requested"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, StreamingCallbackReceivesChunksAndEnd) {
    auto dir = make_model_dir("stream", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    int chunks = 0;
    bool ended = false;
    std::vector<uint8_t> first_values;
    ov::genai::dev::GenericStreamerCallback cb = [&](const ov::AnyMap& chunk) {
        if (chunk.count("video")) {
            auto t = chunk.at("video").as<ov::Tensor>();
            first_values.push_back(t.data<uint8_t>()[0]);
            ++chunks;
        }
        if (chunk.count("end")) {
            ended = chunk.at("end").as<bool>();
        }
        return ov::genai::StreamingStatus::RUNNING;
    };
    auto out = pipe.generate(ov::AnyMap{{"stream", int64_t{3}}, {"video_streamer", cb}});
    EXPECT_EQ(chunks, 3);
    EXPECT_TRUE(ended);
    EXPECT_EQ(first_values, (std::vector<uint8_t>{0, 1, 2}));
    EXPECT_EQ(out.at("chunks_sent").as<int64_t>(), 3);
}

TEST_F(HostExtensionTest, StreamingCallbackExceptionIsReported) {
    auto dir = make_model_dir("stream_throw", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    ov::genai::dev::GenericStreamerCallback cb = [](const ov::AnyMap&) -> ov::genai::StreamingStatus {
        throw std::runtime_error("callback boom");
    };
    auto msg = error_of([&] {
        pipe.generate(ov::AnyMap{{"stream", int64_t{3}}, {"video_streamer", cb}});
    });
    EXPECT_NE(msg.find("callback boom"), std::string::npos) << msg;
}

TEST_F(HostExtensionTest, StreamingCallbackCanStopAndCancel) {
    auto dir = make_model_dir("stop", "echo.marker");
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    for (auto status : {ov::genai::StreamingStatus::STOP, ov::genai::StreamingStatus::CANCEL}) {
        int chunks = 0;
        bool ended = false;
        ov::genai::dev::GenericStreamerCallback cb = [&](const ov::AnyMap& chunk) {
            if (chunk.count("end")) {
                ended = true;
            }
            if (chunk.count("video") && ++chunks == 2) {
                return status;
            }
            return ov::genai::StreamingStatus::RUNNING;
        };
        auto out = pipe.generate(ov::AnyMap{{"stream", int64_t{10}}, {"video_streamer", cb}});
        EXPECT_EQ(chunks, 2);
        EXPECT_FALSE(ended);
        EXPECT_EQ(out.at("chunks_sent").as<int64_t>(), 2);
        EXPECT_EQ(out.at("status").as<int64_t>(), static_cast<int64_t>(status));
    }
}

TEST_F(HostExtensionTest, ConcurrentLoadAndConstruct) {
    auto dir = make_model_dir("threads", "echo.marker");
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&, i] {
            try {
                ov::genai::dev::add_extension(mock_path("mock_ok"));
                for (int j = 0; j < 5; ++j) {
                    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
                    auto out = pipe.generate(ov::AnyMap{{"make_tensor", int64_t{4}}});
                    if (out.at("tensor").as<ov::Tensor>().get_size() != 4) {
                        ++failures;
                    }
                }
            } catch (...) {
                ++failures;
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    EXPECT_EQ(failures.load(), 0);
}

// The `extensions` property is the only way to register extension objects: dev::add_extension() takes a library path and
// nothing else, and the property goes through the private entry of the host.
TEST_F(HostExtensionTest, ExtensionObjectsAreRegisteredOnlyThroughTheProperty) {
    auto dir = make_model_dir("objects", "echo.marker");
    // The property carries extension objects with no library path: it reaches the Core and is stripped before the
    // pipeline is routed, so the task is resolved and nothing of the property is left as a compile_model property.
    ov::genai::dev::GenericPipeline pipe(dir,
                                         "CPU",
                                         {ov::genai::extensions(std::vector<std::shared_ptr<ov::Extension>>{
                                              std::make_shared<ov::OpExtension<ov::op::v0::Relu>>()}),
                                          {"keep", 1}});
    EXPECT_EQ(pipe.task_type(), "ext_echo");
    auto keys = pipe.generate(ov::AnyMap{}).at("prop_keys").as<std::vector<std::string>>();
    EXPECT_EQ(keys, (std::vector<std::string>{"keep"}));
}

TEST_F(HostExtensionTest, ExportIsNulloptForModelTypesNoExtensionDeclares) {
    // Neither mock_ok (no ModelExporter capability, an optional capability) nor any other loaded extension
    // declares "llama": the caller converts the model itself.
    EXPECT_FALSE(ov::genai::dev::export_model_with_extensions("llama", "/model", "/out").has_value());
}

TEST_F(HostExtensionTest, DeclaredModelTypesListsTheLoadedExporters) {
    // mock_exporter declares exactly one model type; the accessor is scoped to the extensions loaded in this process, so
    // it never reports a type no exporter of this test declares (other tests load mock_exporter too: same library, one
    // registration).
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto types = ov::genai::dev::declared_model_types();
    EXPECT_EQ(std::find(types.begin(), types.end(), "mock_model") != types.end(), true) << [&types] {
        std::string joined;
        for (const auto& type : types) joined += type + " ";
        return joined;
    }();
    // Sorted and without duplicates (add_library rejects a model type declared twice, so this is the extension list).
    EXPECT_TRUE(std::is_sorted(types.begin(), types.end()));
    EXPECT_EQ(std::adjacent_find(types.begin(), types.end()), types.end());
}

TEST_F(HostExtensionTest, DryRunDescribesTheConversionWithoutWritingAnything) {
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto out = std::filesystem::temp_directory_path() / ("genai_ext_dry_run_" + std::to_string(current_process_id()));
    const auto report = ov::genai::dev::export_model_with_extensions(
        "mock_model", "/model", out, ov::AnyMap{{"weight_format", std::string("int8")}}, /*dry_run=*/true);
    ASSERT_TRUE(report.has_value());
    EXPECT_FALSE(std::filesystem::exists(out));
    const auto submodels = report->at("submodels").as<std::vector<ov::AnyMap>>();
    ASSERT_EQ(submodels.size(), 2u);
    EXPECT_EQ(submodels[0].at("name").as<std::string>(), "dit");
    EXPECT_EQ(submodels[0].at("compression").as<ov::AnyMap>().at("mode").as<std::string>(), "int8_asym");
    EXPECT_EQ(submodels[1].count("compression"), 0u);
}

TEST_F(HostExtensionTest, ExportRunsInProcessAndReportsTheOpenVinoExtensions) {
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto out = std::filesystem::temp_directory_path() / ("genai_ext_export_" + std::to_string(current_process_id()));
    std::filesystem::remove_all(out);
    const auto report = ov::genai::dev::export_model_with_extensions("mock_model", "/model", out);
    ASSERT_TRUE(report.has_value());
    EXPECT_TRUE(std::filesystem::exists(out / "dit.xml"));
    EXPECT_TRUE(std::filesystem::exists(out / "small.xml"));
    // The libraries loaded with an OpenVINO entry point (mock_exporter exports create_extensions), added by the host.
    const auto ov_extensions = report->at("ov_extensions").as<std::vector<std::string>>();
    EXPECT_TRUE(std::any_of(ov_extensions.begin(), ov_extensions.end(), [](const std::string& path) {
        return path.find("mock_exporter") != std::string::npos;
    }));
    // Other model types are still not declared.
    EXPECT_FALSE(ov::genai::dev::export_model_with_extensions("llama", "/model", out).has_value());
    std::filesystem::remove_all(out);
}

TEST_F(HostExtensionTest, ExtensionRejectingAnOptionFailsWithoutFallback) {
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto msg = error_of([] {
        ov::genai::dev::export_model_with_extensions("mock_model", "/model", "/out", ov::AnyMap{{"unsupported", true}});
    });
    EXPECT_NE(msg.find("--unsupported is not supported"), std::string::npos) << msg;
    EXPECT_NE(msg.find("mock_exporter"), std::string::npos) << msg;  // names the extension
}

TEST_F(HostExtensionTest, FailedConversionPropagatesTheExtensionError) {
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto out = std::filesystem::temp_directory_path() / ("genai_ext_export_fail_" + std::to_string(current_process_id()));
    const auto msg = error_of([&] {
        ov::genai::dev::export_model_with_extensions("mock_model", "/model", out, ov::AnyMap{{"fail_after_write", true}});
    });
    EXPECT_NE(msg.find("conversion failed"), std::string::npos) << msg;
    std::filesystem::remove_all(out);
}
