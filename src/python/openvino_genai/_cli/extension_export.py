# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Conversion of models with the modeling code of OpenVINO GenAI extensions: ``genai-cli export --extension LIB ...``.

The libraries given with ``--extension`` are loaded with ``openvino_genai.dev.add_extension``. A GenAI extension
registers the OpenVINO runtime extension it links against itself, so usually only the GenAI extension is given. A loaded
GenAI extension declares the model types (``model_type`` of the checkpoint's config.json) it converts and converts them
itself, in this process (``openvino_genai.dev.export_model_with_extensions``); for every other model
``export_with_extensions`` returns None and genai-cli converts the model itself (natively or with optimum-intel).

The options of ``genai-cli export`` the user set are passed to the extension, which accepts the ones it supports and
rejects the others before it reads a weight. An option the user did not set is not passed: the extension uses its own
defaults. The extension resolves the weight compression options into a compression per IR (see its report); the NNCF
call is the shared one of genai-cli (``WeightCompressionConfig.compress``).
"""

import gc
import importlib.util
import os
import re
import shutil
import signal
import sys
import tempfile
from argparse import ArgumentParser, Namespace
from pathlib import Path

# genai-cli's own options that are not export options of the model: how genai-cli resolves and runs the export, never
# something an extension converts with. They must not be forwarded as extension export kwargs.
_NOT_OPTIONS = {
    "command",
    "model",
    "output",
    "extension",
    "cache_dir",  # where the Hub model is downloaded; the extension only reads a local checkpoint
    "task",  # the optimum-intel export task: the extension derives it from its own model type
    "library",  # the transformers family optimum-intel loads the model with
}


def strip_extension_args(argv: list[str]) -> list[str]:
    """``argv`` without ``--extension LIB`` / ``--extension=LIB``: optimum-cli does not know them."""
    stripped, skip = [], False
    for item in argv:
        if skip:
            skip = False
        elif item == "--extension":
            skip = True
        elif not item.startswith("--extension="):
            stripped.append(item)
    return stripped


def _host():
    import openvino_genai

    return openvino_genai.dev


def _user_options(parser: ArgumentParser, args: Namespace) -> dict:
    """The export options the user set (different from the default), by long name with '_'."""
    defaults = vars(parser.parse_args(["export", "-m", "_", "_"]))
    return {key: value for key, value in vars(args).items() if key not in _NOT_OPTIONS and value != defaults.get(key)}


def _message(error: Exception) -> str:
    """The text of an OpenVINO exception without its `Exception from <source>:<line>:` and `Check '...' failed at
    <source>:<line>:` prefixes."""
    text = re.sub(r"Exception from \S+:\d+:", " ", str(error))
    text = re.sub(r"Check '.*?' failed at \S+:\d+:", " ", text)
    return " ".join(text.split())


def _remove_staging(staging: Path) -> None:
    """Removes the temporary staging directory this call created (never a pre-existing path: its name is unique)."""
    shutil.rmtree(staging, ignore_errors=True)


def _declared_model_types(host) -> list:
    """The ``model_type``s declared by the loaded extensions, for a diagnostic. Best effort: a host build without the
    accessor reports nothing rather than failing the export for a message."""
    accessor = getattr(host, "declared_model_types", None)
    if accessor is None:
        return []
    try:
        return sorted(str(model_type) for model_type in accessor())
    except Exception:  # diagnostic only
        return []


def _require_compression_dependencies(report: dict, parser: ArgumentParser) -> None:
    """Fails (usage error, code 2) when the extension asked for weight compression and NNCF is not installed.

    Checked on the dry run report, before the conversion reads a weight: a missing NNCF must not waste minutes of export
    only to fail in ``WeightCompressionConfig.compress``. Only looks the module up: nothing is imported here.
    """
    if not any("compression" in submodel for submodel in report.get("submodels", [])):
        return
    if importlib.util.find_spec("nncf") is None:
        parser.error(
            'the extension asked for weight compression, which needs nncf: pip install "openvino-genai[export]" '
            "(or export with --weight-format fp16 / fp32)"
        )


def _compress_submodels(report: dict, bundle: Path) -> None:
    """Applies the weight compression the extension asked for, IR by IR (read, compress, save, release)."""
    submodels = [submodel for submodel in report.get("submodels", []) if "compression" in submodel]
    if not submodels:
        return
    import openvino as ov

    from openvino_genai._cli.exporters.common import WeightCompressionConfig

    # The IRs hold operations of the OpenVINO runtime extension: this Core needs it too.
    core = ov.Core()
    for library in report.get("ov_extensions", []):
        core.add_extension(library)
    for submodel in submodels:
        xml = bundle / submodel["file"]
        compressed = xml.with_name(xml.stem + ".nncf.xml")
        mode = submodel["compression"]["mode"]
        print(f"[genai-cli] {submodel['name']}: applying {mode} weight compression", file=sys.stderr)
        model = core.read_model(xml)
        model = WeightCompressionConfig(**submodel["compression"]).compress(model)
        # Not over the IR itself: its constants may still be memory mapped from the .bin.
        ov.save_model(model, compressed, compress_to_fp16=True)
        del model
        gc.collect()
        os.replace(compressed, xml)
        os.replace(compressed.with_suffix(".bin"), xml.with_suffix(".bin"))


def export_with_extensions(parser: ArgumentParser, args: Namespace, config: dict | None) -> int | None:
    """Exports the model with the GenAI extensions given with ``--extension``.

    Returns the exit code of the conversion, or None when this function did not convert: without ``--extension``
    (nothing to do), or when no loaded extension converts the model. With ``--extension`` an unclaimed ``model_type`` is
    a usage error (code 2) instead of a None return: ``--extension`` is an explicit request, so a silent fall back to
    optimum-intel would convert the model with code the user did not ask for. Options and checkpoints the extension
    rejects are usage errors (code 2) too.
    """
    if not args.extension:
        return None
    host = _host()
    for library in args.extension:
        try:
            host.add_extension(library)
        except Exception as error:
            parser.error(f"cannot load the extension {library}: {_message(error)}")

    model_type = config.get("model_type") if config else None
    if not model_type:
        parser.error(
            f"--extension was given, but the checkpoint `{args.model}` has no model_type in its config.json: "
            "no loaded extension can declare it."
        )
    model = Path(args.model)
    output = Path(args.output)
    # The staging directory lives in the output's parent, which does not exist for a nested `--output a/b/c`.
    output.parent.mkdir(parents=True, exist_ok=True)
    # Read and validate the user options before anything is created: a rejected option cannot leave a staging directory.
    options = _user_options(parser, args)
    # mkdtemp() creates the directory 0700. os.replace() keeps the mode, so the exported model would stay readable only by
    # this user: the staging directory gets the mode a plain mkdir() would give it under the current umask.
    umask = os.umask(0)
    os.umask(umask)
    # Staging directory next to the output (the move at the end must stay on one file system) with a unique name: a
    # "<output>.tmp" left by another process or by the user is never touched, and the export never removes it.
    # BaseException, not Exception: parser.error() raises SystemExit, which must not leave the directory behind either.
    staging = None
    # Claim check and validation of the options: nothing is read or written.
    try:
        staging = Path(tempfile.mkdtemp(prefix=output.name + ".tmp-", dir=output.parent))
        os.chmod(staging, 0o777 & ~umask)
        plan = host.export_model_with_extensions(model_type, model, staging, options, True)
        if plan is None:
            declared = _declared_model_types(host) or ["<none reported>"]
            parser.error(
                f"--extension was given, but no loaded extension converts `{model_type}` models. "
                f"Model types declared by the loaded extensions: {', '.join(declared)}. "
                "Load the extension of this model type, or drop --extension to let genai-cli convert the model itself."
            )
        if not model.is_dir():
            parser.error(f"`{model_type}` models are converted from a local checkpoint directory, got `{args.model}`.")
        _require_compression_dependencies(plan, parser)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error(f"the output directory `{output}` exists and is not empty.")
    except Exception as error:
        _remove_staging(staging)
        parser.error(
            f"`{model_type}` models are converted by an extension, which rejects this export: {_message(error)}"
        )
    except BaseException:
        _remove_staging(staging)
        raise

    print(f"[genai-cli] Exporting `{model_type}` with the extension", file=sys.stderr)
    # The conversion blocks in C++ for minutes: let Ctrl-C end the process instead of waiting for Python to see it.
    try:
        previous_handler = signal.signal(signal.SIGINT, signal.SIG_DFL)
    except ValueError:  # not the main thread
        previous_handler = None
    try:
        report = host.export_model_with_extensions(model_type, model, staging, options)
        _compress_submodels(report, staging)
        # Converted next to the output and moved at the end, so that a failed export leaves no partial model.
        os.replace(staging, output)
    except Exception as error:
        print(f"[genai-cli] The export of `{model_type}` failed: {_message(error)}", file=sys.stderr)
        _remove_staging(staging)
        return 1
    except BaseException:
        _remove_staging(staging)
        raise
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
    print(f"[genai-cli] Exported `{model_type}` to {output}", file=sys.stderr)
    return 0
