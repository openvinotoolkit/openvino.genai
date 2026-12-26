# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`genai-cli export --extension` (CPU only, no model data, no torch, no OpenVINO Python package).

The genai-cli sources are imported from the source tree and call the real host through py_openvino_genai. The extensions
are the SDK fixtures: the mock exporter (writes two fake IRs; tests the genai-cli side) and a mock GenAI extension
without an exporter (`mock_ok`, an ordinary library of the host task table).

Environment:
  MOCK_EXPORTER         path to the mock_exporter library (tests/fixtures/mock_extension, model type `mock_model`)
  MOCK_EXT_DIR          directory with the mock_*.so fixtures (genai_ext_fixtures)
  OV_GENAI_PY_DIR       directory containing py_openvino_genai
  GENAI_PY_SRC          src/python of the genai source tree (the openvino_genai/_cli sources)
  OPENVINO_LIB_PATHS    Windows only: directories of the OpenVINO libraries (set by setupvars)
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

# On Windows the built extension and libopenvino_genai.dll are found through the DLL search path, not PATH.
if hasattr(os, "add_dll_directory"):
    for _dir in os.environ.get("OPENVINO_LIB_PATHS", "").split(os.pathsep):
        if _dir and os.path.isdir(_dir):
            os.add_dll_directory(_dir)

sys.path.insert(0, os.environ["OV_GENAI_PY_DIR"])
import py_openvino_genai  # noqa: E402

if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(os.environ["OV_GENAI_PY_DIR"])

host = py_openvino_genai.dev

# The CLI sources without the compiled openvino_genai package: only the _cli subpackage is used.
_package = types.ModuleType("openvino_genai")
_package.__path__ = [os.path.join(os.environ["GENAI_PY_SRC"], "openvino_genai")]
sys.modules["openvino_genai"] = _package

from openvino_genai._cli import extension_export, main as cli_main  # noqa: E402

MOCK_EXPORTER = os.environ["MOCK_EXPORTER"]
# The mock is <name>.dll on Windows, <name>.dylib on macOS and <name>.so everywhere else (CMAKE_SHARED_LIBRARY_SUFFIX).
EXT_LIBRARY = os.path.join(
    os.environ["MOCK_EXT_DIR"], "mock_ok" + {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
)


class ExportTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        host.add_extension(EXT_LIBRARY)
        host.add_extension(MOCK_EXPORTER)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        # genai-cli calls the host through openvino_genai: here the module of the build tree.
        patcher = mock.patch.object(extension_export, "_host", return_value=host)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.checkpoint = self.root / "ckpt"
        self.checkpoint.mkdir()
        self.output = self.root / "out"

    def checkpoint_with(self, model_type):
        (self.checkpoint / "config.json").write_text(json.dumps({"model_type": model_type}))

    def args(self, *argv):
        parser = cli_main._build_parser()
        args = parser.parse_args(
            [
                "export",
                "-m",
                str(self.checkpoint),
                "--extension",
                EXT_LIBRARY,
                "--extension",
                MOCK_EXPORTER,
                *argv,
                str(self.output),
            ]
        )
        return parser, args

    def export(self, *argv, config=None):
        parser, args = self.args(*argv)
        if config is None:
            config = json.loads((self.checkpoint / "config.json").read_text())
        return extension_export.export_with_extensions(parser, args, config)

    def staging_dirs(self):
        """The staging directories genai-cli created next to the output (unique names, removed again on failure)."""
        return sorted(p.name for p in self.root.glob("out.tmp-*"))

    def rejected(self, *argv):
        """The usage error message of an export the extension rejects."""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            self.export(*argv)
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / "out.tmp").exists())
        self.assertEqual(self.staging_dirs(), [])  # the staging directory of the failed run is gone
        return stderr.getvalue()


class MockExtensionExportTest(ExportTestBase):
    def test_declared_model_type_is_converted_in_process(self):
        self.checkpoint_with("mock_model")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.export(), 0)
        self.assertTrue((self.output / "dit.xml").read_text().startswith("ir from"))
        self.assertTrue((self.output / "small.xml").is_file())
        self.assertFalse((self.root / "out.tmp").exists())

    def test_no_extension_given_leaves_the_model_to_genai_cli(self):
        """Without --extension genai-cli never asks the host: export_with_extensions returns None (the caller converts)."""
        self.checkpoint_with("llama")
        parser, args = self.args()
        args.extension = None
        self.assertIsNone(extension_export.export_with_extensions(parser, args, {"model_type": "llama"}))
        self.assertFalse(self.output.exists())

    def test_no_matching_exporter_is_a_usage_error_listing_the_declared_model_types(self):
        """GA-9: an explicit --extension with 0 matching exporters fails (code 2) instead of falling back to optimum-cli."""
        self.checkpoint_with("llama")
        message = self.rejected()  # no callback: bare --extension still reaches export_with_extensions
        self.assertIn("no loaded extension converts `llama` models", message)
        self.assertIn("mock_model", message)  # the model types the loaded extensions declare

    def test_main_does_not_fall_back_to_optimum_cli_for_an_unclaimed_model_type(self):
        """--extension is an explicit request: genai-cli exits 2 before optimum-cli is even considered."""
        self.checkpoint_with("llama")
        argv = ["export", "-m", str(self.checkpoint), "--extension", MOCK_EXPORTER, str(self.output)]
        fallback = mock.patch.object(cli_main, "_export_openvino", side_effect=AssertionError("optimum-cli"))
        with fallback as optimum, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            cli_main.main(argv)
        self.assertEqual(error.exception.code, 2)
        optimum.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_checkpoint_without_model_type_is_a_usage_error(self):
        """A checkpoint whose config.json has no model_type can never be claimed: --extension must not fall back."""
        (self.checkpoint / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
        message = self.rejected()
        self.assertIn("has no model_type", message)

    def test_failed_conversion_returns_1_and_leaves_nothing(self):
        self.checkpoint_with("mock_model")
        options = {"fail_after_write": True}
        stderr = io.StringIO()
        with (
            mock.patch.object(extension_export, "_user_options", return_value=options),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(self.export(), 1)
        self.assertIn("conversion failed", stderr.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / "out.tmp").exists())

    def test_extension_rejecting_an_option_is_a_usage_error_before_anything_is_written(self):
        self.checkpoint_with("mock_model")
        with mock.patch.object(extension_export, "_user_options", return_value={"unsupported": True}):
            message = self.rejected()
        self.assertIn("--unsupported is not supported", message)

    def test_model_must_be_a_local_directory_and_output_empty(self):
        self.checkpoint_with("mock_model")
        parser, args = self.args()
        args.model = str(self.root / "hub-id")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            extension_export.export_with_extensions(parser, args, {"model_type": "mock_model"})
        self.assertIn("local checkpoint directory", stderr.getvalue())
        self.output.mkdir()
        (self.output / "old").write_text("")
        self.assertIn("not empty", self.rejected_after_checks())

    def rejected_after_checks(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.export()
        return stderr.getvalue()

    def test_compression_of_the_report_is_executed_per_ir(self):
        """--weight-format int8: the extension asks for the compression of `dit` only; genai-cli runs it for that IR."""
        self.checkpoint_with("mock_model")
        calls = []

        def fake_compress(report, bundle):
            calls.append(([s["name"] for s in report["submodels"] if "compression" in s], Path(bundle)))

        with (
            mock.patch.object(extension_export, "_compress_submodels", side_effect=fake_compress),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(self.export("--weight-format", "int8"), 0)
        self.assertEqual([names for names, _ in calls], [["dit"]])
        # Compressed in the staging directory, before the move. The directory is unique (tempfile.mkdtemp), never the
        # fixed "<output>.tmp" name a previous or concurrent run may own.
        self.assertEqual(calls[0][1].parent, self.root)
        self.assertTrue(calls[0][1].name.startswith("out.tmp-"), calls[0][1])
        self.assertNotEqual(calls[0][1], self.root / "out.tmp")

    def test_main_converts_before_the_export_requirements_are_checked(self):
        self.checkpoint_with("mock_model")
        argv = [
            "export",
            "-m",
            str(self.checkpoint),
            "--extension",
            EXT_LIBRARY,
            "--extension",
            MOCK_EXPORTER,
            str(self.output),
        ]
        # torch / transformers / nncf are not installed here: reaching the requirements check would exit with code 2.
        with mock.patch.object(cli_main, "_missing_export_requirements", side_effect=AssertionError("checked")):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli_main.main(argv), 0)
        self.assertTrue((self.output / "dit.xml").is_file())

    def test_preexisting_tmp_directory_is_not_touched(self):
        """GA-13: a "<output>.tmp" that existed before the export belongs to whoever made it: never removed, never reused."""
        self.checkpoint_with("mock_model")
        staging_left = self.root / "out.tmp"
        staging_left.mkdir()
        (staging_left / "keep.txt").write_text("not ours")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.export(), 0)
        self.assertEqual((staging_left / "keep.txt").read_text(), "not ours")
        self.assertEqual(sorted(p.name for p in staging_left.iterdir()), ["keep.txt"])
        self.assertTrue((self.output / "dit.xml").is_file())
        # The export created its own staging directory and moved it into place: nothing of it is left behind.
        self.assertEqual(self.staging_dirs(), [])

    def test_preexisting_tmp_directory_is_not_touched_by_a_failing_export(self):
        """The same protection on the failure path, where the cleanup of a "<output>.tmp" used to rmtree the user's data."""
        self.checkpoint_with("mock_model")
        staging_left = self.root / "out.tmp"
        staging_left.mkdir()
        (staging_left / "keep.txt").write_text("not ours")
        options = {"fail_after_write": True}
        with (
            mock.patch.object(extension_export, "_user_options", return_value=options),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(self.export(), 1)
        self.assertEqual((staging_left / "keep.txt").read_text(), "not ours")
        self.assertFalse(self.output.exists())
        self.assertEqual(self.staging_dirs(), [])

    def test_missing_nncf_fails_before_the_export_runs(self):
        """GA-13: a compression the extension asks for needs nncf; checked on the dry run, before minutes of conversion."""
        self.checkpoint_with("mock_model")
        calls = []

        def host_export(*args):
            calls.append(args)
            if len(args) == 5:  # the dry run (options, dry_run=True)
                return {
                    "submodels": [
                        {
                            "name": "dit",
                            "file": "dit.xml",
                            "compression": {"mode": "int8_asym", "ratio": 1.0, "group_size": -1},
                        }
                    ]
                }
            raise AssertionError("the conversion must not start")

        with (
            mock.patch.object(extension_export, "_host") as host_module,
            mock.patch.object(extension_export.importlib.util, "find_spec", return_value=None),
        ):
            host_module.return_value = types.SimpleNamespace(
                add_extension=lambda library: None, export_model_with_extensions=host_export
            )
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
                self.export()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("needs nncf", stderr.getvalue())
        self.assertEqual(len(calls), 1)  # only the dry run ran
        self.assertFalse(self.output.exists())
        self.assertEqual(self.staging_dirs(), [])

    def test_compression_with_nncf_installed_proceeds(self):
        """The dependency check only reports what is missing: with nncf installed the export runs and compresses."""
        self.checkpoint_with("mock_model")
        calls = []

        def fake_compress(report, bundle):
            calls.append([s["name"] for s in report["submodels"] if "compression" in s])

        with (
            mock.patch.object(extension_export.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(extension_export, "_compress_submodels", side_effect=fake_compress),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(self.export("--weight-format", "int8"), 0)
        self.assertEqual(calls, [["dit"]])

    def test_non_export_options_are_not_forwarded_to_the_extension(self):
        """GA-13: cache_dir / task / library configure genai-cli, not the extension conversion."""
        parser, args = self.args(
            "--cache_dir", str(self.root / "hub"), "--task", "text-generation", "--library", "transformers"
        )
        options = extension_export._user_options(parser, args)
        for key in ("cache_dir", "task", "library", "extension", "model", "output", "command"):
            self.assertNotIn(key, options)
        self.assertEqual(options, {})  # nothing the user set: every option left default
        parser, args = self.args("--weight-format", "int8")
        self.assertEqual(extension_export._user_options(parser, args), {"weight_format": "int8"})

    def test_openvino_exception_prefixes_are_removed(self):
        error = RuntimeError(
            "GenAI extension '/x.so': Exception from /src/a.cpp:16:\nCheck 'a == b' failed at /src/b.cpp:62: "
            "models do not support it"
        )
        self.assertEqual(extension_export._message(error), "GenAI extension '/x.so': models do not support it")

    def test_strip_extension_args(self):
        self.assertEqual(
            extension_export.strip_extension_args(
                ["-m", "x", "--extension", "a.so", "--weight-format", "fp16", "--extension=b.so", "out"]
            ),
            ["-m", "x", "--weight-format", "fp16", "out"],
        )


class CompressSubmodelsTest(unittest.TestCase):
    """The NNCF step with fake openvino / WeightCompressionConfig modules: the IR is replaced after the save."""

    def test_ir_is_replaced_by_the_compressed_one_and_the_extensions_are_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle / "dit.xml").write_text("original xml")
            (bundle / "dit.bin").write_text("original bin")
            (bundle / "small.xml").write_text("small xml")
            events = []

            class FakeCore:
                def add_extension(self, library):
                    events.append(("add_extension", library))

                def read_model(self, path):
                    events.append(("read_model", Path(path).name))
                    return "model"

            def save_model(model, path, compress_to_fp16):
                events.append(("save_model", model, Path(path).name, compress_to_fp16))
                Path(path).write_text("compressed xml")
                Path(path).with_suffix(".bin").write_text("compressed bin")

            class FakeConfig:
                def __init__(self, **kwargs):
                    events.append(("config", kwargs))

                def compress(self, model):
                    return "compressed " + model

            fake_ov = types.ModuleType("openvino")
            fake_ov.Core = FakeCore
            fake_ov.save_model = save_model
            fake_common = types.ModuleType("openvino_genai._cli.exporters.common")
            fake_common.WeightCompressionConfig = FakeConfig
            report = {
                "ov_extensions": ["/x/libopenvino_runtime_extension.so"],
                "submodels": [
                    {
                        "name": "dit",
                        "file": "dit.xml",
                        "compression": {"mode": "int8_asym", "ratio": 1.0, "group_size": -1},
                    },
                    {"name": "small", "file": "small.xml"},
                ],
            }
            with (
                mock.patch.dict(
                    sys.modules, {"openvino": fake_ov, "openvino_genai._cli.exporters.common": fake_common}
                ),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                extension_export._compress_submodels(report, bundle)

            self.assertEqual(events[0], ("add_extension", "/x/libopenvino_runtime_extension.so"))
            self.assertIn(("config", {"mode": "int8_asym", "ratio": 1.0, "group_size": -1}), events)
            self.assertIn(("save_model", "compressed model", "dit.nncf.xml", True), events)
            self.assertEqual((bundle / "dit.xml").read_text(), "compressed xml")
            self.assertEqual((bundle / "dit.bin").read_text(), "compressed bin")
            self.assertEqual((bundle / "small.xml").read_text(), "small xml")  # no compression asked for
            self.assertFalse((bundle / "dit.nncf.xml").exists())

    def test_nothing_to_compress_does_not_import_openvino(self):
        with mock.patch.dict(sys.modules, {"openvino": None}):
            extension_export._compress_submodels({"submodels": [{"name": "dit", "file": "dit.xml"}]}, Path("/nowhere"))


if __name__ == "__main__":
    unittest.main()
