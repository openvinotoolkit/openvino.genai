// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Path security of the shared model path resolver (GA-8).
//
// A model asset declared by a pipeline config must resolve strictly inside the model directory: absolute values and
// ".." escapes are rejected before any filesystem access, there is no process-working-directory fallback and no
// $PIPELINE_MODEL_ROOT override. Media paths keep the legacy "config directory, then working directory" ladder.

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "engine/utils/compile_cache_resolver.hpp"
#include "engine/utils/model_path_resolver.hpp"
#include "pipeline/engine/core/exceptions.hpp"

namespace {

namespace fs = std::filesystem;
using ov::pipeline::IBaseModuleDesc;
using ov::pipeline::PipelineException;

/// A module descriptor for the resolver: the parameter map plus the model directory it was parsed from.
class Desc : public IBaseModuleDesc {
public:
    Desc(const fs::path& model_dir, const std::string& param, const std::string& value) {
        name = "probe";
        type_name = "ProbeModule";
        config_root_path = model_dir;
        params.emplace(param, value);
    }
};

/// A temporary model directory with a file at every requested relative location.
class ModelDir {
public:
    explicit ModelDir(const std::vector<std::string>& files = {}) {
        static int counter = 0;
        m_root = fs::temp_directory_path() / ("ov_ext_path_security_" + std::to_string(++counter) + "_" +
                                             std::to_string(std::rand()));
        fs::create_directories(m_root);
        for (const auto& file : files) {
            const fs::path path = m_root / file;
            fs::create_directories(path.parent_path());
            std::ofstream(path) << "<net/>";
        }
    }
    ~ModelDir() {
        std::error_code ec;
        fs::remove_all(m_root, ec);
    }
    ModelDir(const ModelDir&) = delete;
    ModelDir& operator=(const ModelDir&) = delete;

    const fs::path& path() const {
        return m_root;
    }

private:
    fs::path m_root;
};

/// Writes a file outside the model directory, next to it, to prove an escape would otherwise resolve.
void write_sibling(const fs::path& model_dir, const std::string& name) {
    std::ofstream(model_dir.parent_path() / name) << "<net/>";
}

// --- accepted values ------------------------------------------------------------------------------------------------

TEST(ModelPathSecurity, ResolvesRelativeFileInsideModelDir) {
    ModelDir dir({"dit.xml"});
    const auto resolved = ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", "dit.xml"), "model_path");
    EXPECT_EQ(resolved.lexically_normal(), (dir.path() / "dit.xml").lexically_normal());
    EXPECT_TRUE(fs::exists(resolved));
}

TEST(ModelPathSecurity, ResolvesRelativeValueInSubdirectory) {
    ModelDir dir({"sub/model.xml"});
    const auto resolved =
        ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", "sub/model.xml"), "model_path");
    EXPECT_EQ(resolved.lexically_normal(), (dir.path() / "sub" / "model.xml").lexically_normal());
}

TEST(ModelPathSecurity, ResolvesBundleRootAsDot) {
    // The shipped pipeline templates declare "model_path": "." for the bundle root.
    // "." joins to the model directory itself: operator/ keeps a trailing separator, which compares equal to the
    // directory for callers that append to it, so the comparison below strips it on both sides.
    ModelDir dir({"openvino_genai_pipeline.json"});
    const auto resolved = ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", "."), "model_path");
    EXPECT_EQ(resolved.string().back() == '/' ? resolved.string().substr(0, resolved.string().size() - 1)
                                              : resolved.string(),
              dir.path().string());
    EXPECT_TRUE(fs::equivalent(resolved, dir.path()));
}

TEST(ModelPathSecurity, AcceptsInnerDotDotThatStaysInside) {
    // "sub/../dit.xml" normalizes to "dit.xml": an inner ".." that never leaves the model directory is legitimate.
    ModelDir dir({"dit.xml", "sub/model.xml"});
    const auto resolved =
        ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", "sub/../dit.xml"), "model_path");
    EXPECT_EQ(resolved.lexically_normal(), (dir.path() / "dit.xml").lexically_normal());
}

TEST(ModelPathSecurity, AcceptsTrailingSlashInModelDirectory) {
    // A directory-style model directory ("<abs>/m/" or "./m/") keeps a trailing empty filename element in fs::path; a
    // component-wise confinement check that does not drop it compares {".", "m", ""} against {"/", "tmp", "m", "dit.xml"}
    // and rejects an asset that is plainly inside the directory.
    ModelDir dir({"dit.xml"});
    for (const std::string suffix : {std::string("/"), std::string("//")}) {
        SCOPED_TRACE(suffix);
        const fs::path model_dir = dir.path().string() + suffix;
        const auto resolved = ov::pipeline::utils::resolve_model_path(Desc(model_dir, "model_path", "dit.xml"), "model_path");
        EXPECT_EQ(resolved.lexically_normal(), (dir.path() / "dit.xml").lexically_normal());
        EXPECT_TRUE(fs::exists(resolved));
    }
}

TEST(ModelPathSecurity, AcceptsRelativeModelDirectoryWithTrailingSlash) {
    // The same trailing separator on a *relative* model directory ("./m/"): after absolute() the base carries the
    // process working directory, so the trailing element must be dropped before the component-wise comparison.
    ModelDir dir({"dit.xml"});
    const fs::path saved_cwd = fs::current_path();
    fs::current_path(dir.path().parent_path());
    const std::string name = dir.path().filename().string();
    for (const std::string spelled : {"./" + name, "./" + name + "/", name + "/"}) {
        SCOPED_TRACE(spelled);
        const auto resolved =
            ov::pipeline::utils::resolve_model_path(Desc(fs::path(spelled), "model_path", "dit.xml"), "model_path");
        // The resolved value stays relative to the configured directory; fs::equivalent pins it to the real asset.
        EXPECT_TRUE(fs::equivalent(resolved, dir.path() / "dit.xml")) << resolved;
    }
    fs::current_path(saved_cwd);
}

TEST(ModelPathSecurity, TrailingSlashInModelDirectoryStillRejectsTraversal) {
    // Dropping the separator must not weaken the check: an escape through a directory-style model root stays refused.
    ModelDir dir({"dit.xml"});
    write_sibling(dir.path(), "secret");
    const fs::path model_dir = dir.path().string() + "/";
    EXPECT_THROW(ov::pipeline::utils::resolve_model_path(Desc(model_dir, "model_path", "../secret"), "model_path"),
                 PipelineException);
    EXPECT_THROW(ov::pipeline::utils::resolve_model_path(Desc(model_dir, "model_path", "/etc/passwd"), "model_path"),
                 PipelineException);
}

// --- the caching directory of a module ------------------------------------------------------------------------------

TEST(ModelPathSecurity, BundleCacheDirMustStayInsideTheModelDir) {
    // A pipeline config is model data, not an instruction: a cache_dir in it names a directory inside the bundle only.
    // A directory the application sets is not restricted, so this check must not sit in with_cache_dir_property().
    ModelDir dir({"dit.xml", "sub/model.xml"});
    write_sibling(dir.path(), "secret");
    using ov::pipeline::utils::check_bundle_cache_dir;
    EXPECT_NO_THROW(check_bundle_cache_dir(dir.path(), ""));
    EXPECT_NO_THROW(check_bundle_cache_dir(dir.path(), "./ov_cache/vae_decoder"));
    EXPECT_NO_THROW(check_bundle_cache_dir(dir.path(), "sub/../ov_cache"));
    EXPECT_NO_THROW(check_bundle_cache_dir(dir.path().string() + "/", "./ov_cache"));
    for (const std::string bad : {"/tmp/evil", "../evil", "a/../../evil", "../secret"}) {
        SCOPED_TRACE(bad);
        EXPECT_THROW(check_bundle_cache_dir(dir.path(), bad), PipelineException);
    }
    // A symbolic link inside the bundle that points outside it is an escape as well.
    const fs::path link = dir.path() / "linked";
    std::error_code ec;
    fs::create_directory_symlink(dir.path().parent_path(), link, ec);
    if (!ec) {
        EXPECT_THROW(check_bundle_cache_dir(dir.path(), "linked/cache"), PipelineException);
        // Also when the directory in front of the link does not exist: its weakly_canonical() resolution still follows
        // the link, and the ".." only cancels the part that is not there.
        EXPECT_THROW(check_bundle_cache_dir(dir.path(), "nonexist/../linked/cache"), PipelineException);
    }
}

// --- rejected values ------------------------------------------------------------------------------------------------

TEST(ModelPathSecurity, RejectsParentTraversal) {
    ModelDir dir({"dit.xml"});
    write_sibling(dir.path(), "secret");
    EXPECT_THROW(ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", "../secret"), "model_path"),
                 PipelineException);
}

TEST(ModelPathSecurity, RejectsAbsolutePath) {
    // /etc/passwd exists on the target platforms, so only the lexical rejection can refuse it.
    ModelDir dir({"dit.xml"});
    EXPECT_THROW(ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", "/etc/passwd"), "model_path"),
                 PipelineException);
}

TEST(ModelPathSecurity, RejectsAbsolutePathInsideModelDir) {
    // Even a value that really is inside the model directory is refused when it is spelled as an absolute path: the
    // resolved asset must be expressed relative to the bundle so the bundle stays relocatable.
    ModelDir dir({"dit.xml"});
    const std::string absolute = (dir.path() / "dit.xml").string();
    EXPECT_THROW(ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", absolute), "model_path"),
                 PipelineException);
}

TEST(ModelPathSecurity, RejectsNestedTraversalEscape) {
    ModelDir dir({"dit.xml", "sub/model.xml"});
    write_sibling(dir.path(), "escape");
    EXPECT_THROW(
        ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", "sub/../../escape"), "model_path"),
        PipelineException);
}

TEST(ModelPathSecurity, RejectsTraversalThatEscapesThroughTheWorkingDirectory) {
    ModelDir dir({"dit.xml"});
    EXPECT_THROW(ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", "../../../../../etc/passwd"),
                                                         "model_path"),
                 PipelineException);
}

TEST(ModelPathSecurity, RejectsMissingFileWithoutWorkingDirectoryFallback) {
    // The file exists in the process working directory only: model assets must never be resolved there.
    ModelDir dir({});
    const fs::path cwd = fs::current_path();
    const std::string cwd_file = "ov_ext_path_security_cwd_only.xml";
    std::ofstream(cwd / cwd_file) << "<net/>";
    EXPECT_THROW(ov::pipeline::utils::resolve_model_path(Desc(dir.path(), "model_path", cwd_file), "model_path"),
                 PipelineException);
    std::error_code ec;
    fs::remove(cwd / cwd_file, ec);
}

TEST(ModelPathSecurity, IgnoresPipelineModelRootOverride) {
    // $PIPELINE_MODEL_ROOT is gone: setting it must neither rescue a missing asset nor relocate an existing one.
    ModelDir model_root({"relocated.xml"});
    ModelDir model_dir({});
#ifdef _WIN32
    _putenv_s("PIPELINE_MODEL_ROOT", model_root.path().string().c_str());
#else
    setenv("PIPELINE_MODEL_ROOT", model_root.path().c_str(), 1);
#endif
    EXPECT_THROW(ov::pipeline::utils::resolve_model_path(Desc(model_dir.path(), "model_path", "relocated.xml"),
                                                         "model_path"),
                 PipelineException);
#ifdef _WIN32
    _putenv_s("PIPELINE_MODEL_ROOT", "");
#else
    unsetenv("PIPELINE_MODEL_ROOT");
#endif
}

TEST(ModelPathSecurity, OptionalModelPathRejectsTraversal) {
    ModelDir dir({"dit.xml"});
    write_sibling(dir.path(), "secret");
    EXPECT_THROW(ov::pipeline::utils::resolve_optional_model_path(Desc(dir.path(), "decode_model_path", "../secret"),
                                                                  "decode_model_path"),
                 PipelineException);
}

TEST(ModelPathSecurity, OptionalModelPathIsNulloptWhenAbsent) {
    ModelDir dir({});
    EXPECT_FALSE(ov::pipeline::utils::resolve_optional_model_path(Desc(dir.path(), "other", "x"), "decode_model_path")
                     .has_value());
}

// --- media paths keep the legacy ladder -----------------------------------------------------------------------------

TEST(ModelPathSecurity, MediaPathStillAcceptsAbsoluteAndTraversal) {
    // Media is user input referenced from the config, not a bundle asset: the legacy resolution is unchanged.
    ModelDir dir({"clip.mp4"});
    const auto in_dir = ov::pipeline::utils::resolve_media_path(Desc(dir.path(), "input", "clip.mp4"), "input");
    EXPECT_EQ(in_dir.lexically_normal(), (dir.path() / "clip.mp4").lexically_normal());
    const auto absolute = ov::pipeline::utils::resolve_media_path(
        Desc(dir.path(), "input", (dir.path() / "clip.mp4").string()),
        "input");
    EXPECT_TRUE(fs::exists(absolute));
}

}  // namespace
