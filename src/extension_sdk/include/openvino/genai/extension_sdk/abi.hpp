// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @file abi.hpp
 * @brief SPI version and the compile time `abi_tag` compared by the host and an extension during the handshake.
 */

#pragma once

#include <string>  // defines _GLIBCXX_USE_CXX11_ABI and _ITERATOR_DEBUG_LEVEL

#include "openvino/core/version.hpp"
#include "openvino/genai/version.hpp"

#define OV_GENAI_EXTENSION_SDK_SPI_MAJOR 1u
#define OV_GENAI_EXTENSION_SDK_SPI_MINOR 0u

#define OV_GENAI_SDK_STR_IMPL(x) #x
#define OV_GENAI_SDK_STR(x) OV_GENAI_SDK_STR_IMPL(x)

#if defined(_WIN32)
#    define OV_GENAI_SDK_TAG_OS "windows"
#elif defined(__APPLE__)
#    define OV_GENAI_SDK_TAG_OS "macos"
#else
#    define OV_GENAI_SDK_TAG_OS "linux"
#endif

#if defined(__x86_64__) || defined(_M_X64)
#    define OV_GENAI_SDK_TAG_ARCH "x86_64"
#elif defined(__aarch64__) || defined(_M_ARM64)
#    define OV_GENAI_SDK_TAG_ARCH "arm64"
#else
#    define OV_GENAI_SDK_TAG_ARCH "unknown"
#endif

// The C++ ABI family, not the compiler release: every VS 2015..2022 toolset is binary compatible, and gcc and clang share
// the Itanium ABI within one standard library (the standard library fields below tell them apart).
#if defined(_MSC_VER)  // also clang-cl, which has the MSVC ABI
#    if _MSC_VER >= 1900 && _MSC_VER < 2000
#        define OV_GENAI_SDK_TAG_ABI "msvc-v14x"
#    else
#        define OV_GENAI_SDK_TAG_ABI "msvc-" OV_GENAI_SDK_STR(_MSC_VER)
#    endif
#else
#    define OV_GENAI_SDK_TAG_ABI "itanium"
#endif

#if defined(_MSC_VER)
#    ifdef _DLL
#        define OV_GENAI_SDK_TAG_CRT "crt=dynamic"
#    else
#        define OV_GENAI_SDK_TAG_CRT "crt=static"
#    endif
#    ifdef _DEBUG
#        define OV_GENAI_SDK_TAG_CRT_KIND "-debug"
#    else
#        define OV_GENAI_SDK_TAG_CRT_KIND ""
#    endif
#    define OV_GENAI_SDK_TAG_RUNTIME OV_GENAI_SDK_TAG_CRT OV_GENAI_SDK_TAG_CRT_KIND ";idl=" OV_GENAI_SDK_STR(_ITERATOR_DEBUG_LEVEL)
#elif defined(_LIBCPP_VERSION)
#    define OV_GENAI_SDK_TAG_RUNTIME "libc++-abi" OV_GENAI_SDK_STR(_LIBCPP_ABI_VERSION)
#elif defined(_GLIBCXX_DEBUG)
#    define OV_GENAI_SDK_TAG_RUNTIME "libstdc++;cxx11abi=" OV_GENAI_SDK_STR(_GLIBCXX_USE_CXX11_ABI) ";debug"
#elif defined(_GLIBCXX_USE_CXX11_ABI)  // also without the macro: libstdc++ defaults to the new ABI, spelled out above
#    define OV_GENAI_SDK_TAG_RUNTIME "libstdc++;cxx11abi=" OV_GENAI_SDK_STR(_GLIBCXX_USE_CXX11_ABI)
#else
#    define OV_GENAI_SDK_TAG_RUNTIME "stdlib=unknown"
#endif

namespace ov {
namespace genai {
namespace extension_sdk {

/**
 * @brief Build configuration string, e.g. `linux-x86_64;itanium;libstdc++;cxx11abi=1;genai=2027.0;ov=2027.0`. The host and
 * an extension must produce the same string; otherwise the extension is rejected before any C++ object crosses the
 * boundary. `ov` is the OpenVINO release: `ov::Core`, `ov::Tensor` and `ov::Any` cross it as well, and their ABI is only
 * guaranteed inside one release series.
 */
inline const char* abi_tag() noexcept {
    return OV_GENAI_SDK_TAG_OS "-" OV_GENAI_SDK_TAG_ARCH ";" OV_GENAI_SDK_TAG_ABI ";" OV_GENAI_SDK_TAG_RUNTIME
           ";genai=" OV_GENAI_SDK_STR(OPENVINO_GENAI_VERSION_MAJOR) "." OV_GENAI_SDK_STR(OPENVINO_GENAI_VERSION_MINOR)  //
           ";ov=" OV_GENAI_SDK_STR(OPENVINO_VERSION_MAJOR) "." OV_GENAI_SDK_STR(OPENVINO_VERSION_MINOR);
}

}  // namespace extension_sdk
}  // namespace genai
}  // namespace ov
