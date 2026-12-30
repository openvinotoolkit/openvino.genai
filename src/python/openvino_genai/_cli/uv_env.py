# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Provide export dependencies with ``uv`` without changing packages installed in the active environment.

An exporter that requires a particular transformers version is run with that version. Instead of installing it into
the user's environment, genai-cli re-executes itself under::

    uv run --active --no-project --with transformers==<X> python -m openvino_genai._cli ...

uv layers the requested packages in a cached ephemeral environment on top of the active environment,
so the user's virtual environment is never modified.

Exporters can also explicitly call ``provide_packages`` for packages they need at an exact version: it installs them
without their dependencies into the genai-cli cache and makes them importable in the current process.
"""

import hashlib
import importlib
import json
import logging
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from types import ModuleType

logger = logging.getLogger(__name__)

# JSON list of requirement specifiers already overlaid by a parent genai-cli process.
_OVERLAY_ENV = "GENAI_CLI_UV_OVERLAY"
# sys.prefix of the user's environment that the overlays are layered on.
_BASE_PREFIX_ENV = "GENAI_CLI_BASE_PREFIX"


def installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def installed_requirement(distribution: str) -> str | None:
    """The requirement that reproduces the installed ``distribution``, None if it is not installed.

    Distributions installed from a direct URL (a Git commit, a local checkout or an archive, recorded in
    ``direct_url.json`` as specified by PEP 610) give ``name @ url``, so that a resolver gets the same sources instead of
    looking the version up in an index; other distributions give ``name==version``.
    """
    try:
        dist = metadata.distribution(distribution)
    except metadata.PackageNotFoundError:
        return None
    direct_url = dist.read_text("direct_url.json")
    if not direct_url:
        return f"{distribution}=={dist.version}"
    info = json.loads(direct_url)
    url = info["url"]
    vcs_info = info.get("vcs_info")
    if vcs_info is not None:
        url = f"{vcs_info['vcs']}+{url}@{vcs_info['commit_id']}"
    if info.get("subdirectory"):
        url += f"#subdirectory={info['subdirectory']}"
    return f"{distribution} @ {url}"


def is_satisfied(requirement: str) -> bool:
    """Whether the current environment satisfies a requirement specifier such as ``transformers==4.57.6``."""
    from packaging.requirements import Requirement

    req = Requirement(requirement)
    version = installed_version(req.name)
    return version is not None and req.specifier.contains(version, prereleases=True)


def _normalize(name: str) -> str:
    from packaging.utils import canonicalize_name

    return canonicalize_name(name)


def find_uv() -> str:
    try:
        from uv import find_uv_bin

        return find_uv_bin()
    except (ImportError, FileNotFoundError):
        pass
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError(
            "genai-cli needs `uv` to provide the package versions required by the model. "
            "Install the export dependencies with `pip install openvino-genai[export]`."
        )
    return uv


def cache_dir() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root) / "openvino_genai" / "genai-cli"


def compile_requirements(requirements: list[str], exclude: Iterable[str] = ()) -> dict[str, str]:
    """Resolves requirements with ``uv pip compile`` (metadata only, nothing is installed).

    Distributions in ``exclude`` are dropped from the resolution together with their own dependencies.
    Returns pinned requirements (``name==version`` or ``name @ url``) keyed by normalized distribution name.
    """
    from packaging.requirements import Requirement

    cmd = [find_uv(), "pip", "compile", "-", "--python", sys.executable, "--no-header", "--no-annotate", "--quiet"]
    with tempfile.TemporaryDirectory() as tmp:
        if exclude:
            overrides = Path(tmp) / "overrides.txt"
            overrides.write_text("".join(f"{name}; sys_platform == 'never'\n" for name in exclude))
            cmd += ["--override", str(overrides)]
        result = subprocess.run(cmd, input="\n".join(requirements), capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"uv cannot resolve {requirements}:\n{result.stderr}")
    pins = {}
    for line in result.stdout.splitlines():
        # A comment starts at a `#` at the beginning of the line or after whitespace; `#` inside a URL starts a
        # fragment (e.g. `#sha256=...` or `#subdirectory=...`) that is part of the requirement.
        line = re.split(r"(?:^|\s)#", line, maxsplit=1)[0].strip()
        if line and not line.startswith("-"):
            pins[_normalize(Requirement(line).name)] = line
    return pins


def pinned_version(requirement: str) -> str | None:
    """``X`` for a ``name==X`` requirement, None otherwise (e.g. for direct URL requirements)."""
    from packaging.requirements import Requirement

    specifiers = list(Requirement(requirement).specifier)
    return specifiers[0].version if len(specifiers) == 1 and specifiers[0].operator == "==" else None


def install_to_target(requirements: list[str], target: Path) -> None:
    """Installs exact requirements without their dependencies into ``target`` (a directory for PYTHONPATH)."""
    marker = target / ".genai-cli-complete"
    if marker.is_file():
        return
    cmd = [find_uv(), "pip", "install", "--python", sys.executable, "--target", str(target), "--no-deps", *requirements]
    subprocess.run(cmd, check=True)
    marker.touch()


def _is_loaded_from(module: ModuleType | None, directory: Path) -> bool:
    locations = [getattr(module, "__file__", None), *(getattr(module, "__path__", None) or [])]
    locations = [location for location in locations if location]
    return bool(locations) and all(Path(location).is_relative_to(directory) for location in locations)


def provide_packages(requirements: list[str]) -> None:
    """Makes exact requirements (``name==version``) importable in the current process.

    Unsatisfied requirements are installed without their dependencies into a cache directory put first on ``sys.path``,
    so it takes precedence over other installed versions. Raises RuntimeError if one of their packages is already
    imported from elsewhere, since its modules could then mix with the provisioned ones. The check covers top-level
    regular packages and ``.py`` modules with all their submodules, but not top-level namespace packages or compiled
    extension modules.
    """
    missing = [requirement for requirement in requirements if not is_satisfied(requirement)]
    if not missing:
        return
    target = cache_dir() / hashlib.sha256("\n".join(missing).encode()).hexdigest()[:16]
    logger.info(f"Providing {', '.join(missing)} from {target}")
    install_to_target(missing, target)
    packages = {path.stem for path in target.iterdir() if path.suffix == ".py" or (path / "__init__.py").is_file()}
    imported = sorted(
        {
            name.partition(".")[0]
            for name, module in list(sys.modules.items())
            if name.partition(".")[0] in packages and not _is_loaded_from(module, target)
        }
    )
    if imported:
        raise RuntimeError(
            f"Cannot provide {', '.join(missing)}: {', '.join(imported)} is already imported from another installation."
        )
    sys.path.insert(0, str(target))
    importlib.invalidate_caches()


def reexec_with(
    requirements: list[str], argv: list[str], pythonpath: Path | None = None, replace_overlay: bool = False
) -> int:
    """Runs ``genai-cli <argv>`` again in a uv overlay providing ``requirements``; returns its exit code.

    A requirement replaces an already overlaid requirement on the same distribution. With ``replace_overlay`` the
    overlay of the parent genai-cli process is dropped and ``requirements`` form the whole new overlay.
    """
    from packaging.requirements import Requirement

    previous = {_normalize(Requirement(req).name): req for req in json.loads(os.environ.get(_OVERLAY_ENV, "[]"))}
    overlay = {} if replace_overlay else dict(previous)
    for req in requirements:
        overlay[_normalize(Requirement(req).name)] = req
    changed = overlay != previous
    if not changed and pythonpath is None:
        raise RuntimeError(
            f"genai-cli is already running in a uv overlay with {list(overlay.values())}, but the requirements "
            f"{requirements} are still not satisfied."
        )

    env = dict(os.environ)
    env[_OVERLAY_ENV] = json.dumps(list(overlay.values()))
    if pythonpath is not None:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(pythonpath), env.get("PYTHONPATH")]))
    base_prefix = os.environ.get(_BASE_PREFIX_ENV)
    if base_prefix is None and sys.prefix != sys.base_prefix:
        base_prefix = sys.prefix
    cmd = [find_uv(), "run"]
    if base_prefix is not None:
        # `--active` makes uv layer the overlay on top of the environment genai-cli was started from.
        env[_BASE_PREFIX_ENV] = base_prefix
        env["VIRTUAL_ENV"] = base_prefix
        cmd.append("--active")
    else:
        cmd += ["--python", sys.executable]
    cmd.append("--no-project")
    for requirement in overlay.values():
        cmd += ["--with", requirement]
    cmd += ["python", "-m", "openvino_genai._cli", *argv]

    logger.info(f"Re-running genai-cli with {', '.join(overlay.values())} provided by uv")
    logger.debug(" ".join(cmd))
    return subprocess.call(cmd, env=env)
