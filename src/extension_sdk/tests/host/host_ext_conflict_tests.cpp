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

TEST(HostExtensionConflict, DependencyIsRegisteredOnceAndExplicitLoadIsIdempotent) {
    // mock_dep_ok links libmock_rt_ext.so (DT_NEEDED) and declares it: the host registers that instance itself.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dep_ok")));
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("libmock_rt_ext")));  // same file: no second registration
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dep_ok")));
    const auto dir = std::filesystem::temp_directory_path() / ("genai_ext_dep_ok_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    EXPECT_EQ(ov::genai::dev::GenericPipeline("ext_dep_ok", dir, "CPU").task_type(), "ext_dep_ok");
    std::filesystem::remove_all(dir);
}

// One copy per process of a Runtime extension a GenAI extension declares: mock_no_tasks_dep registers libmock_rt_ext,
// and a file of the same name in another directory is rejected. The copy is mock_dual, a GenAI extension of its own, so
// a host that merged its GenAI channel before rejecting the Runtime channel would leave the task 'ext_dual' routable.
TEST(HostExtensionConflict, SecondCopyOfARegisteredRuntimeExtensionIsRejected) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_no_tasks_dep")));
    const auto copy_dir =
        std::filesystem::temp_directory_path() / ("genai_ext_copy_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(copy_dir);
#ifdef _WIN32
    const auto copy = copy_dir / (std::string("mock_rt_ext") + MOCK_EXT_SUFFIX);
#else
    const auto copy = copy_dir / (std::string("libmock_rt_ext") + MOCK_EXT_SUFFIX);
#endif
    std::filesystem::copy_file(mock_path("mock_dual"), copy, std::filesystem::copy_options::overwrite_existing);
    const auto msg = error_of([&] {
        ov::genai::dev::add_extension(copy);
    });
    EXPECT_NE(msg.find("second copy"), std::string::npos) << msg;
    // The manifest name of the copy is not part of the diagnostic: its GenAI channel was never registered.
    EXPECT_EQ(msg.find("ext_dual"), std::string::npos) << msg;
    const auto dir =
        std::filesystem::temp_directory_path() / ("genai_ext_copy_task_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    const auto no_task = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_dual", dir, "CPU");
    });
    EXPECT_NE(no_task.find("no registered extension declares task 'ext_dual'"), std::string::npos) << no_task;
    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(copy_dir);
}

// A GenAI extension whose OpenVINO channel fails is rejected as a whole: the task of its GenAI channel must not stay
// routable after add_library() threw.
TEST(HostExtensionConflict, RejectedOpenVinoChannelLeavesNoTaskBehind) {
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_ov_fail"));
    });
    EXPECT_FALSE(msg.empty());
    const auto dir = std::filesystem::temp_directory_path() /
                     ("genai_ext_ov_fail_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    const auto no_task = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_ov_fail", dir, "CPU");
    });
    EXPECT_NE(no_task.find("no registered extension declares task 'ext_ov_fail'"), std::string::npos) << no_task;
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

// GA-12 #2: `runtime_extension_target_version` is checked against the OpenVINO runtime of the process when it is set.
TEST(HostExtensionConflict, RuntimeExtensionTargetVersionIsChecked) {
    // The OpenVINO release of this process: what a matching extension declares, and must be accepted.
    const std::string matching = MOCK_HOST_OV_VERSION;
    EXPECT_NE(matching.find('.'), std::string::npos) << matching;
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_target_ok")));

    const auto major = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_target_major"));
    });
    EXPECT_NE(major.find("built for OpenVINO 1.0"), std::string::npos) << major;
    EXPECT_NE(major.find("OpenVINO runtime of this process"), std::string::npos) << major;

    const auto future = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_target_future"));
    });
    EXPECT_NE(future.find("built for OpenVINO 2999.0"), std::string::npos) << future;

    const auto garbage = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_target_garbage"));
    });
    EXPECT_NE(garbage.find("invalid runtime extension target version 'not-a-version'"), std::string::npos) << garbage;
}

// A SPI 1.0 manifest does not reach the appended field: the host must not read past the `struct_size` it reports.
TEST(HostExtensionConflict, TargetVersionOfALegacyManifestIsNotRead) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_legacy_manifest")));
}
