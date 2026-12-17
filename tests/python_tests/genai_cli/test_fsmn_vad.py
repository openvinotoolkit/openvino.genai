# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests of the genai-cli FSMN-VAD exporter."""

import json
import logging
import shutil
import sys
from pathlib import Path

import pytest
from openvino_genai._cli import main as cli_main
from openvino_genai._cli.exporters import get_native_exporter

from genai_cli.utils import (
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_VAD_ARCHITECTURES,
    download,
    export,
    num_compressed_weight_nodes,
)

_FSMN_VAD_REPO_ID = SUPPORTED_ARCHITECTURES["fsmn_vad"].repo_id


def _fsmn_vad_checkpoint(tmp_path: Path, edit_config=None, missing_file: str | None = None) -> Path:
    import yaml

    from openvino_genai._cli.exporters.fsmn_vad import export as fsmn_vad
    from openvino_genai._cli.exporters.fsmn_vad.model import ENCODER_CONF

    model_dir = tmp_path / "fsmn-vad"
    model_dir.mkdir(parents=True)
    config = {
        "frontend": "WavFrontendOnline",
        "frontend_conf": dict(fsmn_vad._FRONTEND_CONF),
        "model": "FsmnVADStreaming",
        "encoder": "FSMN",
        "encoder_conf": dict(ENCODER_CONF),
    }
    if edit_config is not None:
        edit_config(config)
    files = {"config.yaml": yaml.safe_dump(config), "am.mvn": "<Nnet>\n", "model.pt": "not deserialized"}
    for name, content in files.items():
        if name != missing_file:
            (model_dir / name).write_text(content)
    return model_dir


def _export_args(model, output: Path):
    return cli_main._build_parser().parse_args(["export", "-m", str(model), str(output)])


@pytest.fixture(scope="module", params=SUPPORTED_VAD_ARCHITECTURES)
def vad_checkpoint(request) -> tuple[str, Path]:
    return request.param, download(request.param)


@pytest.fixture(scope="module")
def vad_export(vad_checkpoint, tmp_path_factory) -> tuple[str, Path, Path]:
    model_type, model_dir = vad_checkpoint
    output = tmp_path_factory.mktemp(f"{model_type}-fp32")
    export(model_dir, output, model_type)
    return model_type, model_dir, output


def _port_signature(ports):
    return [(port.get_names(), port.get_element_type(), str(port.get_partial_shape())) for port in ports]


def _state_ops(model):
    return [op for op in model.get_ops() if op.get_type_name() in ("ReadValue", "Assign")]


def _has_f16_constants(model) -> bool:
    import openvino as ov

    return any(op.get_element_type() == ov.Type.f16 for op in model.get_ops() if op.get_type_name() == "Constant")


def _assert_fsmn_vad_ports(model):
    import openvino as ov

    cache_port = "[1,128,19,1]"
    assert _port_signature(model.inputs) == [({"speech"}, ov.Type.f32, "[1,?,400]")] + [
        ({f"in_cache{i}"}, ov.Type.f32, cache_port) for i in range(4)
    ]
    assert _port_signature(model.outputs) == [({"probabilities"}, ov.Type.f32, "[1,?,248]")] + [
        ({f"out_cache{i}"}, ov.Type.f32, cache_port) for i in range(4)
    ]
    assert not _state_ops(model)


def _check_fsmn_vad_inference(model) -> None:
    import numpy as np
    import openvino as ov

    frame = np.arange(20, dtype=np.float32)[:, None]
    feature = np.arange(400, dtype=np.float32)[None, :]
    speech = np.sin(0.37 * frame + 0.05 * feature)[None]
    caches = {f"in_cache{i}": np.zeros((1, 128, 19, 1), dtype=np.float32) for i in range(4)}
    compiled = ov.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    result = compiled({"speech": speech, **caches})
    for name in ["probabilities", *(f"out_cache{i}" for i in range(4))]:
        assert np.isfinite(result[name]).all(), name
    probabilities = result["probabilities"]
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-5)


_ARCHITECTURE_INFERENCE_CHECKS = {"fsmn_vad": _check_fsmn_vad_inference}


def test_fsmn_vad_is_found_through_its_config_yaml(tmp_path):
    from openvino_genai._cli.exporters.fsmn_vad import FSMNVADExporter

    model_dir = _fsmn_vad_checkpoint(tmp_path)
    assert cli_main.native_exporter_for_model(str(model_dir)) == ("fsmn_vad", FSMNVADExporter)
    assert cli_main.native_exporter_for_model(str(model_dir), "diffusers") == (None, None)
    (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert cli_main.native_exporter_for_model(str(model_dir)) == ("llama", None)


def test_fsmn_vad_hub_repository_is_found_through_its_config_yaml(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    from openvino_genai._cli.exporters.fsmn_vad import FSMNVADExporter

    config_yaml = _fsmn_vad_checkpoint(tmp_path) / "config.yaml"
    requested = []

    def download(repo_id, filename, cache_dir=None):
        requested.append((repo_id, filename))
        if filename == "config.yaml":
            return str(config_yaml)
        raise EntryNotFoundError(f"{filename} is not in {repo_id}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert cli_main.native_exporter_for_model(_FSMN_VAD_REPO_ID) == ("fsmn_vad", FSMNVADExporter)
    assert {filename for _, filename in requested} == {"config.json", "config.yaml"}


@pytest.mark.parametrize(
    "options, edit_config, missing_file, message",
    [
        (["--variant", "fp16"], None, None, "--variant is not supported"),
        ([], None, "am.mvn", "has no am.mvn"),
        ([], lambda config: config["frontend_conf"].update(fs=8000), None, "frontend_conf.fs"),
        ([], lambda config: config["encoder_conf"].update(use_softmax=None), None, "encoder_conf.use_softmax"),
        ([], lambda config: config.update(frontend="WavFrontend"), None, "frontend is 'WavFrontend'"),
        ([], lambda config: config.update(model_conf={"detect_mode": 0}), None, "model_conf.detect_mode"),
    ],
)
def test_fsmn_vad_exporter_rejects_unsupported_checkpoints(
    tmp_path, capsys, options, edit_config, missing_file, message
):
    model_dir = _fsmn_vad_checkpoint(tmp_path, edit_config, missing_file)
    with pytest.raises(SystemExit) as error:
        cli_main.main(["export", "-m", str(model_dir), *options, str(tmp_path / "out")])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_fsmn_vad_exporter_warns_about_segmenter_settings(tmp_path, caplog):
    from openvino_genai._cli.exporters.fsmn_vad import FSMNVADExporter
    from openvino_genai._cli.exporters.fsmn_vad import export as fsmn_vad

    model_conf = {"max_end_silence_time": 500, "speech_noise_thres": 0.6, "snr_mode": 1}
    model_dir = _fsmn_vad_checkpoint(tmp_path, lambda config: config.update(model_conf=model_conf))

    FSMNVADExporter.validate_args(_export_args(model_dir, tmp_path / "out"))
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == fsmn_vad.__name__ and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "model_conf.max_end_silence_time" in warnings[0]
    assert "500" in warnings[0]


@pytest.mark.parametrize("value, accepted", [("1e-4", True), ("'1e-4'", False)])
def test_fsmn_vad_reads_config_numbers_like_funasr(tmp_path, value, accepted):
    from openvino_genai._cli.exporters.fsmn_vad import FSMNVADExporter

    model_dir = _fsmn_vad_checkpoint(tmp_path)
    with (model_dir / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"model_conf:\n  fe_prior_thres: {value}\n")
    args = _export_args(model_dir, tmp_path / "out")
    if accepted:
        FSMNVADExporter.validate_args(args)
    else:
        with pytest.raises(ValueError, match="model_conf.fe_prior_thres is '1e-4', expected 0.0001"):
            FSMNVADExporter.validate_args(args)


def test_fsmn_vad_export_of_a_corrupt_checkpoint_leaves_no_output(tmp_path):
    from openvino_genai._cli.exporters.fsmn_vad import FSMNVADExporter

    model_dir = _fsmn_vad_checkpoint(tmp_path)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Cannot read") as error:
        FSMNVADExporter(_export_args(model_dir, output)).export()
    assert str(model_dir / "model.pt") in str(error.value)
    assert not output.exists()


def test_fsmn_vad_export_validates_the_snapshot_it_loads(tmp_path, monkeypatch):
    from openvino_genai._cli.exporters.fsmn_vad import FSMNVADExporter
    from openvino_genai._cli.exporters.fsmn_vad import export as fsmn_vad

    snapshots = [
        _fsmn_vad_checkpoint(tmp_path / "a"),
        _fsmn_vad_checkpoint(tmp_path / "b", lambda config: config["encoder_conf"].update(lstride=2)),
    ]
    monkeypatch.setattr(fsmn_vad, "resolve_model_dir", lambda *args: snapshots.pop(0))
    output = tmp_path / "out"
    args = _export_args(_FSMN_VAD_REPO_ID, output)

    FSMNVADExporter.validate_args(args)
    with pytest.raises(ValueError, match="encoder_conf.lstride is 2, expected 1"):
        FSMNVADExporter(args).export()
    assert not output.exists()


def test_fsmn_vad_failed_funasr_import_restores_the_root_logger(tmp_path, monkeypatch):
    from openvino_genai._cli.exporters.fsmn_vad import model

    package = tmp_path / "funasr"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import logging\n"
        "logging.root.addHandler(logging.StreamHandler())\n"
        "logging.root.setLevel(logging.DEBUG)\n"
        "raise ImportError('simulated FunASR import failure')\n"
    )
    for name in [name for name in sys.modules if name.split(".")[0] == "funasr"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    handlers, level = list(logging.root.handlers), logging.root.level

    with pytest.raises(ImportError, match="simulated FunASR import failure"):
        model._import_funasr_encoder()
    assert logging.root.handlers == handlers
    assert logging.root.level == level


def test_fsmn_vad_load_encoder_rejects_a_wrapped_state_dict(tmp_path):
    import torch

    from openvino_genai._cli.exporters.fsmn_vad.model import load_encoder

    state_dict = torch.load(download("fsmn_vad") / "model.pt", map_location="cpu", weights_only=True)
    checkpoint = _fsmn_vad_checkpoint(tmp_path) / "model.pt"
    torch.save({"state_dict": state_dict}, checkpoint)
    with pytest.raises(ValueError, match="does not match the FunASR FSMN-VAD encoder") as error:
        load_encoder(checkpoint)
    assert str(checkpoint) in str(error.value)


def test_fsmn_vad_in_place_export_keeps_the_source_config(tmp_path):
    model_dir = _fsmn_vad_checkpoint(tmp_path)
    shutil.copyfile(download("fsmn_vad") / "model.pt", model_dir / "model.pt")
    config = {"model_type": "fsmn_vad", "sampling_rate": 16000}
    blob = tmp_path / "config-blob.json"
    blob.write_text(json.dumps(config))
    blob_bytes = blob.read_bytes()
    config_path = model_dir / "config.json"
    # Use a hard link on Windows to avoid requiring symlink privileges.
    if sys.platform == "win32":
        config_path.hardlink_to(blob)
    else:
        config_path.symlink_to(blob)
    assert config_path.samefile(blob)

    assert cli_main.main(["export", "-m", str(model_dir), str(model_dir)]) == 0
    assert (model_dir / "am.mvn").read_text() == "<Nnet>\n"
    assert not config_path.samefile(blob)
    assert json.loads(config_path.read_text(encoding="utf-8")) == config
    assert blob.read_bytes() == blob_bytes


def test_fsmn_vad_export_removes_a_previous_supporting_file_the_checkpoint_lacks(tmp_path):
    model_dir = _fsmn_vad_checkpoint(tmp_path)
    shutil.copyfile(download("fsmn_vad") / "model.pt", model_dir / "model.pt")
    (model_dir / "configuration.json").write_text("{}")
    output = tmp_path / "out"
    assert cli_main.main(["export", "-m", str(model_dir), str(output)]) == 0
    assert (output / "configuration.json").is_file()

    (model_dir / "configuration.json").unlink()
    assert cli_main.main(["export", "-m", str(model_dir), str(output)]) == 0
    assert not (output / "configuration.json").exists()
    assert (output / "am.mvn").is_file()


def test_vad_export(tmp_path, vad_export):
    import openvino as ov

    model_type, model_dir, output = vad_export
    assert json.loads((output / "config.json").read_text(encoding="utf-8"))["model_type"] == model_type
    model = ov.Core().read_model(output / "openvino_model.xml")
    assert bool(_state_ops(model)) == get_native_exporter(model_type, None).STATEFUL
    assert not _has_f16_constants(model)
    _ARCHITECTURE_INFERENCE_CHECKS[model_type](model)

    export(model_dir, tmp_path, model_type, ["--weight-format", "fp16"])
    fp16_model = ov.Core().read_model(tmp_path / "openvino_model.xml")
    assert _port_signature(fp16_model.inputs) == _port_signature(model.inputs)
    assert _port_signature(fp16_model.outputs) == _port_signature(model.outputs)
    assert _has_f16_constants(fp16_model)
    _ARCHITECTURE_INFERENCE_CHECKS[model_type](fp16_model)


@pytest.mark.parametrize("weight_format, mode", [("int8", "int8_asym"), ("int4", "int4_asym")])
def test_vad_integer_weight_compression(tmp_path, vad_export, weight_format, mode):
    import openvino as ov

    model_type, model_dir, fp32_output = vad_export
    export(model_dir, tmp_path, model_type, ["--weight-format", weight_format])
    model = ov.Core().read_model(tmp_path / "openvino_model.xml")
    fp32_model = ov.Core().read_model(fp32_output / "openvino_model.xml")
    assert _port_signature(model.inputs) == _port_signature(fp32_model.inputs)
    assert _port_signature(model.outputs) == _port_signature(fp32_model.outputs)
    assert num_compressed_weight_nodes(model).get(weight_format, 0) > 0
    assert model.get_rt_info()["nncf"]["weight_compression"]["mode"].value == mode
    _ARCHITECTURE_INFERENCE_CHECKS[model_type](model)


def test_fsmn_vad_export_matches_the_reference(tmp_path):
    import numpy as np
    import openvino as ov
    import torch

    from huggingface_hub.utils import filter_repo_objects

    from openvino_genai._cli.exporters.fsmn_vad.export import _ALLOW_PATTERNS
    from openvino_genai._cli.exporters.fsmn_vad.model import load_encoder

    snapshot = download("fsmn_vad")
    model_dir = tmp_path / "fsmn-vad"
    snapshot_files = [path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*") if path.is_file()]
    for name in filter_repo_objects(snapshot_files, allow_patterns=_ALLOW_PATTERNS):
        (model_dir / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snapshot / name, model_dir / name)
    output = tmp_path / "fsmn-vad-ov"
    export(model_dir, output, "fsmn_vad", ["--disable-stateful"])

    assert sorted(path.name for path in output.iterdir()) == [
        "am.mvn",
        "config.json",
        "config.yaml",
        "configuration.json",
        "openvino_model.bin",
        "openvino_model.xml",
    ]
    for name in ("am.mvn", "config.yaml", "configuration.json"):
        assert (output / name).read_bytes() == (model_dir / name).read_bytes()
    assert json.loads((output / "config.json").read_text(encoding="utf-8")) == {"model_type": "fsmn_vad"}

    model = ov.Core().read_model(output / "openvino_model.xml")
    _assert_fsmn_vad_ports(model)

    compiled = ov.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    encoder = load_encoder(model_dir / "model.pt")
    zero_caches = [np.zeros((1, 128, 19, 1), dtype=np.float32)] * 4
    output_names = ["probabilities", *(f"out_cache{i}" for i in range(4))]

    def run(speech, caches):
        result = compiled({"speech": speech, **{f"in_cache{i}": cache for i, cache in enumerate(caches)}})
        return [result[name] for name in output_names]

    def run_torch(speech, caches):
        with torch.no_grad():
            probabilities, out_caches = encoder(
                torch.from_numpy(speech), *(torch.from_numpy(cache) for cache in caches)
            )
        return [probabilities.numpy(), *(cache.numpy() for cache in out_caches)]

    def assert_close(actual_outputs, expected_outputs, context):
        for name, actual, expected in zip(output_names, actual_outputs, expected_outputs):
            assert actual.shape == expected.shape, (name, context)
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, err_msg=f"{name}, {context}")

    frame = np.arange(77, dtype=np.float64)[:, None]
    feature = np.arange(400, dtype=np.float64)[None, :]
    speech = (np.sin(0.37 * (frame * 400 + feature)) + np.cos(0.05 * frame * (feature % 80))).astype(np.float32)[None]

    ov_caches = torch_caches = zero_caches
    chunk_probabilities, start = [], 0
    for frames in (1, 7, 19, 50):
        chunk = speech[:, start : start + frames]
        ov_outputs = run(chunk, ov_caches)
        torch_outputs = run_torch(chunk, torch_caches)
        assert_close(ov_outputs, torch_outputs, f"chunk T={frames}")
        chunk_probabilities.append(ov_outputs[0])
        ov_caches, torch_caches, start = ov_outputs[1:], torch_outputs[1:], start + frames

    whole = run(speech, zero_caches)
    assert_close([np.concatenate(chunk_probabilities, axis=1), *ov_caches], whole, "chunks vs whole sequence")

    # Reference: official ONNX funasr/fsmn-vad-onnx@f6e9fbb4cefa7397216c763f21307993f147f585 model.onnx (SHA-256
    # 756887ce01695a9bb00dd85ca0f743653de03b18ba54d2e9ef4f4bb9b3edbf9f) on OpenVINO 2027.0.0-23953 CPU with f32
    # inference precision, given the `speech` above and zero caches.
    reference_probabilities = {
        (0, 0): 0.2171424,
        (7, 0): 0.4795648,
        (8, 0): 0.1378016,
        (26, 0): 0.1547447,
        (26, 196): 0.199229,
        (27, 229): 0.3015217,
    }
    reference_caches = {(0, 127, 18): 11.37203, (1, 0, 0): -3.891153, (2, 63, 9): 4.520502, (3, 63, 9): -3.349579}
    actual = [whole[0][0, t, k] for t, k in reference_probabilities]
    actual += [whole[1 + layer][0, channel, t, 0] for layer, channel, t in reference_caches]
    expected = [*reference_probabilities.values(), *reference_caches.values()]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
