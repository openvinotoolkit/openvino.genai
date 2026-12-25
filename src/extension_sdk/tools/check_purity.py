#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Checks the purity rules of the GenAI extension design v4 (G1-G5, G6/G8/G10, G17).

check_purity.py --genai-tree [--base master]
    G1/G3: every change outside the own directories must be on the whitelist and must only add lines to existing
    files; the top level public headers and existing src/cpp/src files have zero changes (except
    EDITABLE_WHITELIST: utils.cpp, extract_extensions_to_core); nothing outside
    extension_host/ may include it.
    The changes are read from git (`diff` against BASE and the tracked files only): an untracked workspace file is
    not part of the change and is not reported. Outside a git checkout (installed tree, tarball) the check reports
    that it was skipped instead of failing: there is no baseline to compare against there.
check_purity.py --symbols LIB --baseline FILE
    G2: exports of LIB minus the baseline must be ov::genai::dev:: symbols, or weak ov::Any::Impl<...> template
    artifacts. `FILE` is `nm -D --defined-only -C <master lib>` with the address and type columns removed, sorted.
    Use --write-baseline to create it.
check_purity.py --extension-sources
    G4/G6/G8/G10/G15: source level rules inside src/extension/src, plus the yaml-cpp isolation rule of G-GA-1:
    only the legacy YAML front-end (entry/legacy_yaml_loader.{hpp,cpp}) may reference YAML:: or yaml-cpp.
"""

import argparse
import re
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

OWN_PREFIXES = (
    "src/extension/",
    "src/extension_sdk/",
    "src/cpp/src/extension_host/",
    "src/cpp/include/openvino/genai/dev/",
)

# Existing files that may receive additions (design section 8).
MODIFIED_WHITELIST = {
    "src/python/py_openvino_genai.cpp",
    "src/python/openvino_genai/__init__.py",
    "src/python/openvino_genai/py_openvino_genai.pyi",
    "src/CMakeLists.txt",
    # genai-cli: `--extension` and the call of the extension converter.
    "src/python/openvino_genai/_cli/args.py",
    "src/python/openvino_genai/_cli/main.py",
}

# Existing files that may be edited in place: `ov::genai::extensions(...)` must load through ov::genai::dev::add_extension.
EDITABLE_WHITELIST = {
    "src/cpp/src/utils.cpp",
}
# New binding / CLI files outside the own directories.
ADDED_WHITELIST = {
    "src/python/openvino_genai/_cli/extension_export.py",
    "src/python/py_dev.cpp",
}

ALLOWED_NEW_EXPORT = re.compile(
    r"ov::genai::dev::|ov::genai::extension_sdk::|^(void |std::pair<)?std::|ov::Any::Any<|"
    r"ov::Any::Impl<|guard variable for ov::Any::Impl<|typeinfo (name )?for ov::Any::Impl<|"
    r"typeinfo (name )?for std::(vector|_Vector_base|monostate)"
)  # dev API plus its weak template instantiations; libopenvino_genai does not hide non-API symbols.
# GA-17 #1: `ov::genai::detail::` used to be whitelisted to tolerate leaked host internals. It is not any more: the host
# layer of the extension lives in `ov::genai::detail` but is compiled into libopenvino_genai, so every such symbol would
# be a new export. `nm -D -C build/openvino_genai/libopenvino_genai.so | grep -c 'ov::genai::detail'` is 0 on this
# branch, and the check now keeps it that way.

# Only these two files may touch yaml-cpp: the optional legacy front-end is the single place the JSON native engine
# gets a YAML input from (G-GA-1: everything else must stay YAML free, so that -DGENAI_EXT_WITH_LEGACY_YAML=OFF drops it).
YAML_ALLOWED = ("entry/legacy_yaml_loader.hpp", "entry/legacy_yaml_loader.cpp")
YAML_PATTERN = re.compile(r"\bYAML::|yaml-cpp|\byaml\.h\b")


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout


def git_available():
    """True when REPO is the top level of a git checkout: the baseline of check_tree only exists there."""
    if shutil.which("git") is None or not (REPO / ".git").exists():
        return False
    probe = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True
    )
    return probe.returncode == 0 and probe.stdout.strip() == "true"


def check_tree(base):
    errors = []
    if not git_available():
        # An installed tree or a tarball has no baseline: there is nothing to compare, and reporting every file as
        # untracked would fail the check for a reason the release artifact cannot influence. Say so and skip.
        print(f"check_tree: skipped, {REPO} is not a git checkout (installed tree or tarball)")
        return errors
    # git tracked files and the working tree diff only: an untracked file is not part of the change (GA-17 #1). A new
    # file the change adds is staged, so it shows up in the diff once `git add` ran, which the commit gate needs anyway.
    status = git("diff", "--name-status", "--no-renames", base, "--").splitlines()
    numstat = {}
    for line in git("diff", "--numstat", "--no-renames", base, "--").splitlines():
        added, deleted, path = line.split("\t")
        numstat[path] = (added, deleted)
    for line in status:
        code, path = line.split("\t", 1)
        if path.startswith(OWN_PREFIXES):
            continue
        if code == "A":
            if path not in ADDED_WHITELIST and path not in MODIFIED_WHITELIST:
                errors.append(f"G1: new file outside allowed places: {path}")
        elif code == "M":
            if path in EDITABLE_WHITELIST:
                continue
            if path not in MODIFIED_WHITELIST:
                errors.append(f"G1: existing file modified but not whitelisted: {path}")
            elif numstat.get(path, ("0", "0"))[1] not in ("0",):
                errors.append(f"G1: whitelisted file has deleted/changed lines (must be add only): {path}")
        else:
            errors.append(f"G1: unexpected change {code} {path}")

    for path in (REPO / "src").rglob("*"):
        if path.suffix not in (".cpp", ".hpp", ".h", ".c") or not path.is_file():
            continue
        rel = path.relative_to(REPO).as_posix()
        if rel.startswith(OWN_PREFIXES) or "/build" in rel:
            continue
        if "extension_host/" in path.read_text(errors="ignore"):
            errors.append(f"G3: {rel} includes extension_host")

    for path in (REPO / "src/cpp/src/extension_host").glob("*.[ch]pp"):
        for i, text in enumerate(path.read_text().splitlines(), 1):
            m = re.match(r'#\s*include\s+"([^"]+)"', text)
            if m and not re.match(r"(extension_host/|openvino/|utils\.hpp$)", m.group(1)):
                errors.append(f"G3: {path.name}:{i} includes disallowed header {m.group(1)}")
            if m and re.match(r"openvino/(extension/dev/|core/extension_abi\.h)", m.group(1)):
                errors.append(f"G3: {path.name}:{i} includes OpenVINO extension developer header {m.group(1)}")
    return errors


def exports(lib):
    out = subprocess.run(["nm", "-D", "--defined-only", "-C", lib], check=True, capture_output=True, text=True).stdout
    lines = set()
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            lines.add(parts[2])
    return lines


def check_symbols(lib, baseline):
    base = set(Path(baseline).read_text().splitlines())
    base_stripped = {b.strip() for b in base}
    new = {n for n in exports(lib) if n.strip() not in base_stripped}
    errors = [f"G2: unexpected new export: {n}" for n in sorted(new) if not ALLOWED_NEW_EXPORT.search(n)]
    if not any("ov::genai::dev::add_extension" in n for n in new):
        errors.append("G2: dev::add_extension is not exported")
    if not any("dev::GenericPipeline" in n for n in new):
        errors.append("G2: dev::GenericPipeline is not exported")
    needed = subprocess.run(["readelf", "-d", lib], capture_output=True, text=True).stdout
    if re.search(r"NEEDED.*extension", needed):
        errors.append("G2: host library links an extension library")
    return errors


ALLOWED_NEEDED = re.compile(
    r"^(libopenvino\.so.*|libopenvino_runtime_extension\.so.*|libtbb.*\.so.*|libstdc\+\+\.so.*|libgcc_s\.so.*|libc\.so.*|"
    r"libm\.so.*|ld-linux.*|libpthread.*|libdl.*|librt.*)$"
)


def check_extension_binary(lib):
    """G4/G5: the extension exports one symbol and links only OpenVINO, TBB and system libraries."""
    errors = []
    syms = [s for s in exports(lib)]
    if syms != ["ov_genai_query_extension"]:
        errors.append(f"G5: exported symbols must be exactly ov_genai_query_extension, got {sorted(syms)[:5]}")
    needed = subprocess.run(["readelf", "-d", lib], capture_output=True, text=True).stdout
    for m in re.finditer(r"NEEDED.*\[(.+?)\]", needed):
        if not ALLOWED_NEEDED.match(m.group(1)):
            errors.append(f"G4: unexpected NEEDED library {m.group(1)}")
    return errors


def check_extension_sources():
    """G6/G8/G10/G15 plus the yaml-cpp isolation of G-GA-1: source level rules inside src/extension/src."""
    errors = []
    root = REPO / "src/extension/src"
    for path in root.rglob("*"):
        if path.suffix not in (".cpp", ".hpp", ".h") or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(errors="ignore")
        if re.search(
            r"\bcore(\(\))?\s*(\.|->)\s*set_property\s*\(|\bm_core->set_property|\bget_core\(\)->set_property", text
        ):
            errors.append(f"G10: set_property on a shared ov::Core in {rel}")
        if re.search(
            r'^\s*#\s*include\s+"openvino/genai/(?!extension_sdk/|dev/generic_streamer\.hpp|streamer_base\.hpp|version\.hpp)',
            text,
            re.M,
        ):
            errors.append(f"G4: {rel} includes a genai header that implies linking the host")
        owner = re.match(r"families/([^/]+)/", rel)
        for m in re.finditer(r'#\s*include\s+"families/([^/"]+)/', text):
            if not owner or m.group(1) != owner.group(1):
                errors.append(f"G8: {rel} includes family '{m.group(1)}' from outside it")
        if owner is None and re.search(r'#\s*include\s+"families/(?!family_registry\.hpp)', text):
            errors.append(f"G8: engine / entry file {rel} includes a family")
        if rel.startswith(("engine/", "modules/")) and re.search(r'#\s*include\s+"capabilities/', text):
            errors.append(f"G15: {rel} is below the capability layer but includes it")
        if rel not in YAML_ALLOWED:
            for i, line in enumerate(text.splitlines(), 1):
                if YAML_PATTERN.search(line):
                    errors.append(
                        f"G6: {rel}:{i} uses yaml-cpp outside {YAML_ALLOWED[0]} / {YAML_ALLOWED[1]}: {line.strip()}"
                    )
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genai-tree", action="store_true")
    ap.add_argument("--base", default="master")
    ap.add_argument("--symbols")
    ap.add_argument("--baseline")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--extension", help="path to libopenvino_genai_extension.so (G4/G5)")
    ap.add_argument("--extension-sources", action="store_true", help="G4/G6/G8/G10 source scan")
    args = ap.parse_args()

    errors = []
    if args.genai_tree:
        errors += check_tree(args.base)
    if args.symbols:
        if args.write_baseline:
            Path(args.baseline).write_text("\n".join(sorted(exports(args.symbols))) + "\n")
        else:
            errors += check_symbols(args.symbols, args.baseline)
    if args.extension:
        errors += check_extension_binary(args.extension)
    if args.extension_sources:
        errors += check_extension_sources()
    for e in errors:
        print(e)
    print("check_purity: " + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
