#!/usr/bin/env bash
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Builds the extension host layer (src/cpp/src/extension_host) standalone with a sanitizer and runs the host tests.
# The host layer only needs ov::Core and utils::singleton_core(), so a two-line stub replaces the rest of genai.
#
#   run_sanitizers.sh <address|thread> <genai_build_dir> <openvino_src_dir> <openvino_bin_dir>
# <genai_build_dir> must be a configured genai build with ENABLE_TESTS=ON (gtest + mock libs are reused).
set -euo pipefail

SAN="${1:?sanitizer: address|thread}"
BUILD="${2:?genai build dir}"
OV_SRC="${3:?openvino source dir}"
OV_BIN="${4:?openvino binary dir (contains libopenvino.so)}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GENAI="$(cd "$HERE/../../../.." && pwd)"
OUT="$BUILD/sanitizer_$SAN"
mkdir -p "$OUT/stub/openvino/genai"

cat > "$OUT/stub/utils.hpp" <<'EOF'
#pragma once
#include "openvino/runtime/core.hpp"
namespace ov::genai::utils { ov::Core& singleton_core(); }
EOF
cat > "$OUT/stub.cpp" <<'EOF'
#include "utils.hpp"
#include "openvino/core/version.hpp"
namespace ov::genai::utils { ov::Core& singleton_core() { static ov::Core core; return core; } }
namespace ov::genai { const ov::Version get_version() { return {"stub", "stub"}; } }
EOF
cat > "$OUT/stub/openvino/genai/version.hpp" <<'EOF'
#pragma once
#include "openvino/core/version.hpp"
namespace ov::genai { const ov::Version get_version(); }
EOF

OV_INC=("-I$OV_SRC/src/core/include" "-I$OV_SRC/src/inference/include" "-I$OV_SRC/src/common/util/include")
GTEST_INC="-I$BUILD/_deps/googletest-src/googletest/include"
FLAGS=(-std=c++20 -g -O1 -fno-omit-frame-pointer "-fsanitize=$SAN" -DOV_THREAD=OV_THREAD_TBB_ADAPTIVE -w)

SRCS=("$GENAI"/src/cpp/src/extension_host/*.cpp "$OUT/stub.cpp")
for TEST in host_ext_tests host_ext_conflict_tests; do
    g++ "${FLAGS[@]}" -I"$OUT/stub" -I"$GENAI/src/cpp/src" -I"$GENAI/src/cpp/include" "${OV_INC[@]}" "$GTEST_INC" \
        -DMOCK_EXT_DIR="\"$BUILD/genai_ext_fixtures\"" -DMOCK_EXT_SUFFIX="\".so\"" \
        "${SRCS[@]}" "$HERE/$TEST.cpp" \
        -L"$OV_BIN" -lopenvino "$BUILD/lib/libgtest.a" "$BUILD/lib/libgtest_main.a" -lpthread \
        -Wl,-rpath,"$OV_BIN" -o "$OUT/$TEST"
    echo "== $SAN: $TEST"
    # TSAN needs ASLR off on kernels with a large mmap_rnd_bits
    TSAN_OPTIONS="halt_on_error=1" ASAN_OPTIONS="detect_leaks=1" setarch "$(uname -m)" -R "$OUT/$TEST"
done
