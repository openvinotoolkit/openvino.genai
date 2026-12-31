// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Runs in its own process: the tests change which Runtime extension libraries are registered.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#ifdef _WIN32
#    include <process.h>  // _getpid: <unistd.h> and getpid() do not exist on Windows
#else
#    include <unistd.h>
#endif

#include "openvino/genai/dev/extension_export.hpp"
#include "openvino/genai/dev/extensions.hpp"
#include "openvino/genai/dev/generic_pipeline.hpp"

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

template <typename F>
std::string error_of(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

}  // namespace

TEST(HostExtensionConflict, DuplicateModelTypeIsRejectedAndLeavesNoState) {
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_exporter_dup"));
    });
    EXPECT_NE(msg.find("model type 'mock_model'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("already declared"), std::string::npos) << msg;
    // Nothing of the rejected extension is routable: not its own task, not the model type of the first exporter.
    const auto dir = std::filesystem::temp_directory_path() /
                     ("genai_ext_exporter_dup_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    const auto no_task = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_exporter_dup", dir, "CPU");
    });
    EXPECT_NE(no_task.find("no registered extension declares task 'ext_exporter_dup'"), std::string::npos) << no_task;
    std::filesystem::remove_all(dir);
    // The first extension still serves the model type; the rejected one left nothing behind.
    const auto report = ov::genai::dev::export_model_with_extensions("mock_model", "/m", "/o", {}, /*dry_run=*/true);
    ASSERT_TRUE(report.has_value());
    for (const auto& path : report->at("ov_extensions").as<std::vector<std::string>>()) {
        EXPECT_EQ(path.find("mock_exporter_dup"), std::string::npos) << path;
    }
    // Retrying fails with the same diagnostic: the rejected load left no entry behind that a retry would trip over.
    const auto retry = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_exporter_dup"));
    });
    EXPECT_EQ(retry, msg);
}

TEST(HostExtensionConflict, MissingDependencyIsRejectedAndLeavesNoState) {
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_dep_missing"));
    });
    EXPECT_NE(msg.find("depends on 'libmock_not_loaded.so'"), std::string::npos) << msg;
    const auto dir = std::filesystem::temp_directory_path() / ("genai_ext_dep_missing_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    const auto msg2 = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_dep_missing", dir, "CPU");
    });
    EXPECT_NE(msg2.find("no registered extension declares task 'ext_dep_missing'"), std::string::npos) << msg2;
    std::filesystem::remove_all(dir);
}

// The dependency first, then the GenAI extension that declares it: the host has to recognise the file the explicit
// load already registered with the Core and add no second registration for it. mock_exporter is only the loaded exporter
// that makes the report available; it declares no Runtime extension itself.
TEST(HostExtensionConflict, DependencyLoadedBeforeItsUserIsRegisteredOnce) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_exporter")));
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("libmock_rt_ext")));
    const auto runtime_extension_entries = [] {
        const auto report =
            ov::genai::dev::export_model_with_extensions("mock_model", "/m", "/o", {}, /*dry_run=*/true);
        EXPECT_TRUE(report.has_value());
        const auto paths = report->at("ov_extensions").as<std::vector<std::string>>();
        return std::count_if(paths.begin(), paths.end(), [](const std::string& path) {
            return std::filesystem::path(path).stem().string() == "libmock_rt_ext";
        });
    };
    // The explicit load reached the Core, listed once.
    EXPECT_EQ(runtime_extension_entries(), 1);
    // mock_dep_ok links libmock_rt_ext.so (DT_NEEDED) and declares it: the dependency is already registered, so this load
    // must neither register it a second time with the Core nor list it twice.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dep_ok")));
    EXPECT_EQ(runtime_extension_entries(), 1);
    const auto dir = std::filesystem::temp_directory_path() / ("genai_ext_dep_ok_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    EXPECT_EQ(ov::genai::dev::GenericPipeline("ext_dep_ok", dir, "CPU").task_type(), "ext_dep_ok");
    std::filesystem::remove_all(dir);
}

TEST(HostExtensionConflict, DependencyIsRegisteredOnceAndExplicitLoadIsIdempotent) {
    // mock_dep_ok links libmock_rt_ext.so (DT_NEEDED) and declares it: the host registers that instance itself.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_exporter")));
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dep_ok")));
    // Positive side of the rule, before anything loads the dependency explicitly: the dependency the manifest declares
    // really reached the Core, and it is listed exactly once. mock_exporter is the loaded exporter that makes the report
    // available; it declares no Runtime extension itself.
    const auto report = ov::genai::dev::export_model_with_extensions("mock_model", "/m", "/o", {}, /*dry_run=*/true);
    ASSERT_TRUE(report.has_value());
    const auto runtime_extension_entries = [&report] {
        const auto paths = report->at("ov_extensions").as<std::vector<std::string>>();
        return std::count_if(paths.begin(), paths.end(), [](const std::string& path) {
            return std::filesystem::path(path).stem().string() == "libmock_rt_ext";
        });
    };
    EXPECT_EQ(runtime_extension_entries(), 1);
    // The reverse order is DependencyLoadedBeforeItsUserIsRegisteredOnce; here the explicit load comes after.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("libmock_rt_ext")));  // same file: no second registration
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dep_ok")));
    // Still one entry: the explicit load of the same file added nothing.
    EXPECT_EQ(runtime_extension_entries(), 1);
    const auto dir = std::filesystem::temp_directory_path() / ("genai_ext_dep_ok_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    EXPECT_EQ(ov::genai::dev::GenericPipeline("ext_dep_ok", dir, "CPU").task_type(), "ext_dep_ok");
    std::filesystem::remove_all(dir);
}

// A library that exports no GenAI entry point is not a capability of this host at any time: it goes to the Core, and no
// task of it ever becomes routable through this host. mock_ov_only is such a library.
TEST(HostExtensionConflict, LibraryOfTheCoreAloneExposesNoTask) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ov_only")));
    const auto dir = std::filesystem::temp_directory_path() /
                     ("genai_ext_ov_only_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    // mock_ov_only declares no task of its own; the name of a task it does not declare is never routable.
    const auto no_task = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_ov_only", dir, "CPU");
    });
    EXPECT_NE(no_task.find("no registered extension declares task 'ext_ov_only'"), std::string::npos) << no_task;
    std::filesystem::remove_all(dir);
}

// Two unrelated OpenVINO extensions that only share a file name are independent libraries, as they are for ov::Core: the
// one copy per process rule is about the Runtime extension a GenAI extension depends on (the case above).
TEST(HostExtensionConflict, SameNamedUnrelatedOpenVinoLibrariesBothLoad) {
    const auto root = std::filesystem::temp_directory_path() /
                      ("genai_ext_same_name_" + std::to_string(current_process_id()));
    for (const char* sub : {"model_a", "model_b"}) {
        std::filesystem::create_directories(root / sub);
        const auto lib = root / sub / (std::string("libuser_ov_extensions") + MOCK_EXT_SUFFIX);
        std::filesystem::copy_file(mock_path("mock_ov_only"), lib, std::filesystem::copy_options::overwrite_existing);
        EXPECT_NO_THROW(ov::genai::dev::add_extension(lib)) << lib;
    }
}

// GA-4/GA-5: dlsym(handle, name) searches the DT_NEEDED closure, so loading mock_dep_ok -- a GenAI extension that links
// libmock_rt_ext.so, which exports ov_query_runtime_extension -- used to make the host believe mock_dep_ok itself has an
// OpenVINO entry point, and register it with the Core a second time as an OpenVINO extension. Only an entry point the
// loaded file defines itself counts; the dependency is still registered, because the manifest declares it.
TEST(HostExtensionConflict, DependencyEntryPointIsNotAttributedToTheExtension) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dep_ok")));
    const auto dir = std::filesystem::temp_directory_path() / ("genai_ext_dep_attr_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    EXPECT_EQ(ov::genai::dev::GenericPipeline("ext_dep_ok", dir, "CPU").task_type(), "ext_dep_ok");
    std::filesystem::remove_all(dir);
}

// GA-12 #3: two different libraries declaring one manifest `name` are a packaging error (a stale copy, a fork that kept
// the name). The rejection happens before any registration, and the first extension keeps working.
TEST(HostExtensionConflict, DuplicateManifestNameIsRejectedAndLeavesNoState) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok")));
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_ok_dup_name"));
    });
    EXPECT_NE(msg.find("declares the name 'mock_ok'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("already claimed by"), std::string::npos) << msg;
    // The name is what is rejected, not the task: the duplicate declares a task nothing else declares.
    EXPECT_EQ(msg.find("declares task"), std::string::npos) << msg;
    // The first extension still serves its task, and the rejected one left nothing behind.
    const auto dir = std::filesystem::temp_directory_path() / ("genai_ext_dup_name_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    EXPECT_EQ(ov::genai::dev::GenericPipeline("ext_echo", dir, "CPU").task_type(), "ext_echo");
    const auto msg2 = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_dup_name", dir, "CPU");
    });
    EXPECT_NE(msg2.find("no registered extension declares task 'ext_dup_name'"), std::string::npos) << msg2;
    std::filesystem::remove_all(dir);
}

// Nothing is served through a GenericPipelineProvider, but the manifest declares a Runtime extension, which is a
// capability of its own.
TEST(HostExtensionConflict, ExtensionWithOnlyARuntimeDependencyIsAccepted) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_no_tasks_dep")));
}

// A Provider is not a capability by itself: one that declares no task, next to no exporter and no Runtime extension
// dependency, leaves the extension with nothing to provide -- and says so instead of loading empty.
TEST(HostExtensionConflict, ProviderWithoutTasksIsRejected) {
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_no_tasks"));
    });
    EXPECT_NE(msg.find("provides none of the capabilities"), std::string::npos) << msg;
}

// A distinct name or no name at all is not a conflict: only two declared, equal names are.
TEST(HostExtensionConflict, DistinctAndEmptyManifestNamesAreAccepted) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok")));
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok_named")));
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_ok_unnamed")));
}

// The manifest carries no size and no version of the Runtime extension: the two sided handshake is the only version gate,
// and the SPI major is part of it. mock_bad_spi reports `spi_major + 1` (there is no newer-minor mock: the handshake
// accepts any minor <= the host one).
TEST(HostExtensionConflict, ExtensionOfANewerSpiMajorIsRejected) {
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_bad_spi"));
    });
    EXPECT_NE(msg.find("SPI version mismatch"), std::string::npos) << msg;
}
