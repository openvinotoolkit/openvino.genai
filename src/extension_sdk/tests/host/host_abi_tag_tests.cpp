// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>

#include "openvino/core/version.hpp"
#include "openvino/genai/extension_sdk/abi.hpp"

// The tag names every layout and calling-convention property that has to match between the host and an extension. It is a
// sorted `;` list (the OS-arch pair is the first field), so an exact string catches a property that silently disappears.
TEST(HostAbiTag, IsTheExpectedList) {
    const std::string tag = ov::genai::extension_sdk::abi_tag();
    // Same compiler selection as abi_tag(): clang-cl defines _MSC_VER too but reports the clang tag.
#if defined(_MSC_VER) && !defined(__clang__)
    const std::string compiler = "msvc-" OV_GENAI_SDK_STR(_MSC_VER);
#elif defined(__clang__)
    const std::string compiler = "clang-" OV_GENAI_SDK_STR(__clang_major__);
#elif defined(__GNUC__)
    const std::string compiler = "gcc-" OV_GENAI_SDK_STR(__GNUC__);
#else
    const std::string compiler = "unknown";
#endif
#if defined(_MSC_VER)
    // abi.hpp: crt=<kind>[-debug];idl=<level>, the same composition as OV_GENAI_SDK_TAG_RUNTIME.
    const std::string runtime = OV_GENAI_SDK_TAG_RUNTIME;
#elif defined(_LIBCPP_VERSION)
    const std::string runtime = "libc++-abi" OV_GENAI_SDK_STR(_LIBCPP_ABI_VERSION);
#elif defined(_GLIBCXX_DEBUG)
    const std::string runtime = "libstdc++;cxx11abi=" OV_GENAI_SDK_STR(_GLIBCXX_USE_CXX11_ABI) ";debug";
#elif defined(_GLIBCXX_USE_CXX11_ABI)
    const std::string runtime = "libstdc++;cxx11abi=" OV_GENAI_SDK_STR(_GLIBCXX_USE_CXX11_ABI);
#else
    const std::string runtime = "stdlib=unknown";
#endif
    const std::string expected = std::string(OV_GENAI_SDK_TAG_OS) + "-" + OV_GENAI_SDK_TAG_ARCH + ";" + compiler + ";" +
                                 runtime + ";genai=" + OV_GENAI_SDK_STR(OPENVINO_GENAI_VERSION_MAJOR) + "." +
                                 OV_GENAI_SDK_STR(OPENVINO_GENAI_VERSION_MINOR) + ";ov=" +
                                 std::to_string(OPENVINO_VERSION_MAJOR) + "." + std::to_string(OPENVINO_VERSION_MINOR);
    EXPECT_EQ(tag, expected);
}

TEST(HostAbiTag, CarriesTheOpenVinoRelease) {
    const std::string tag = ov::genai::extension_sdk::abi_tag();
    const std::string expected =
        ";ov=" + std::to_string(OPENVINO_VERSION_MAJOR) + "." + std::to_string(OPENVINO_VERSION_MINOR);
    EXPECT_NE(tag.find(expected), std::string::npos) << tag;
}

#ifdef _MSC_VER
TEST(HostAbiTag, SeparatesDebugAndReleaseRuntimes) {
    const std::string tag = ov::genai::extension_sdk::abi_tag();
#    ifdef _DEBUG
    EXPECT_NE(tag.find("-debug"), std::string::npos) << tag;
#    else
    EXPECT_EQ(tag.find("-debug"), std::string::npos) << tag;
#    endif
    EXPECT_NE(tag.find(";idl="), std::string::npos) << tag;
}
#endif
