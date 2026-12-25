# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests of the genai-cli FSMN-VAD exporter."""

import json
import logging
import shutil
import sys

import numpy as np
import openvino as ov
import pytest
from openvino_genai._cli import main as cli_main
from openvino_genai._cli.exporters.fsmn_vad import export as fsmn_vad

from genai_cli.utils import (
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_VAD_ARCHITECTURES,
    download,
    export,
    num_compressed_weight_nodes,
)

_FSMN_VAD_REPO_ID = SUPPORTED_ARCHITECTURES["fsmn_vad"].repo_id
_ENCODER = {
    "input_dim": 400,
    "input_affine_dim": 140,
    "fsmn_layers": 4,
    "linear_dim": 250,
    "proj_dim": 128,
    "lorder": 20,
    "rorder": 0,
    "lstride": 1,
    "rstride": 0,
    "output_affine_dim": 140,
    "output_dim": 248,
}

_FRONTEND = {
    "fs": 16000,
    "window": "hamming",
    "n_mels": 80,
    "frame_length": 25,
    "frame_shift": 10,
    "dither": 0.0,
    "lfr_m": 5,
    "lfr_n": 1,
}
_SEGMENTATION = {
    "window_size_ms": 200,
    "sil_to_speech_time_thres": 150,
    "speech_to_sil_time_thres": 150,
    "lookback_time_start_point": 200,
    "lookahead_time_end_point": 100,
    "max_end_silence_time": 800,
    "max_single_segment_time": 60000,
    "noise_frame_num_used_for_snr": 100,
    "speech_2_noise_ratio": 1.0,
    "speech_noise_thres": 0.6,
    "snr_thres": -100.0,
    "decibel_thres": -100.0,
}
_EXPECTED_CONFIG = {"model_type": "fsmn_vad", "frontend_conf": _FRONTEND, "model_conf": _SEGMENTATION}


def _checkpoint(path, **overrides):
    import yaml

    path.mkdir()
    config = {
        "model": "FsmnVADStreaming",
        "frontend": "WavFrontendOnline",
        "frontend_conf": _FRONTEND,
        "encoder": "FSMN",
        "encoder_conf": _ENCODER,
        **overrides,
    }
    (path / "config.yaml").write_text(yaml.safe_dump(config))
    (path / "am.mvn").write_text("<Nnet>\n")
    (path / "model.pt").write_text("not deserialized")
    return path


def _args(model, output):
    return cli_main._build_parser().parse_args(["export", "-m", str(model), str(output)])


@pytest.mark.parametrize("hub", [False, True])
def test_fsmn_vad_discovery(tmp_path, monkeypatch, hub):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    source = _checkpoint(tmp_path / "vad")
    requested = []

    def find_file(repo_id, filename, cache_dir=None):
        assert repo_id == _FSMN_VAD_REPO_ID
        requested.append(filename)
        if filename != "config.yaml":
            raise EntryNotFoundError(filename)
        return str(source / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", find_file)
    model = _FSMN_VAD_REPO_ID if hub else str(source)
    assert cli_main.native_exporter_for_model(model) == ("fsmn_vad", fsmn_vad.FSMNVADExporter)
    if hub:
        assert set(requested) == {"config.json", "config.yaml"}
    else:
        assert cli_main.native_exporter_for_model(model, "diffusers") == (None, None)
        (source / "config.json").write_text(json.dumps({"model_type": "llama"}))
        assert cli_main.native_exporter_for_model(model) == ("llama", None)


@pytest.mark.parametrize(
    "key, value",
    [
        ("frontend_conf.fs", 8000),
        ("frontend", "WavFrontend"),
        ("encoder_conf.use_softmax", None),
        ("encoder_conf.rorder", 1),
        ("encoder_conf.lorder", 1),
        ("model_conf.detect_mode", 0),
        ("detect_mode", 0),
        ("model_conf.speech_to_sil_time_thres", -15),
        ("model_conf.frame_in_ms", 20),
        ("model_conf.lookback_time_start_point", True),
        ("model_conf.window_size_ms", 9),
        ("model_conf.noise_frame_num_used_for_snr", 0),
        ("model_conf.speech_2_noise_ratio", -0.5),
        ("model_conf.speech_noise_thres", None),
        ("model_conf.snr_thres", "loud"),
        pytest.param("model_conf.speech_2_noise_ratio", 10**400, id="speech_2_noise_ratio-overflow"),
    ],
)
def test_invalid_config(tmp_path, capsys, key, value):
    config = {"frontend_conf": dict(_FRONTEND), "encoder_conf": dict(_ENCODER), "model_conf": {"detect_mode": 1}}
    section, _, field = key.rpartition(".")
    target = config[section] if section else config
    target[field] = value
    _assert_rejected(_checkpoint(tmp_path / "vad", **config), capsys, f": {key} is {value!r}")


def _assert_rejected(model_dir, capsys, message, *options):
    with pytest.raises(SystemExit) as error:
        cli_main.main(["export", "-m", str(model_dir), *options, str(model_dir.parent / "out")])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("options", [("--variant", "fp16"), ("--disable-stateful",)])
def test_unsupported_options(tmp_path, capsys, options):
    _assert_rejected(_checkpoint(tmp_path / "vad"), capsys, f"{options[0]} is not supported", *options)


def test_missing_cmvn(tmp_path, capsys):
    model_dir = _checkpoint(tmp_path / "vad")
    (model_dir / "am.mvn").unlink()
    _assert_rejected(model_dir, capsys, "has no am.mvn")


@pytest.mark.parametrize("value, accepted", [("1e-4", True), ("'1e-4'", False)])
def test_fsmn_vad_reads_config_numbers_like_funasr(tmp_path, value, accepted):
    model_dir = _checkpoint(tmp_path / "vad")
    with (model_dir / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"model_conf:\n  fe_prior_thres: {value}\n")
    args = _args(model_dir, tmp_path / "out")
    if accepted:
        fsmn_vad.FSMNVADExporter.validate_args(args)
    else:
        with pytest.raises(ValueError, match="model_conf.fe_prior_thres is '1e-4', expected a finite number below 1"):
            fsmn_vad.FSMNVADExporter.validate_args(args)


def test_corrupt_checkpoint_leaves_no_output(tmp_path):
    model_dir = _checkpoint(tmp_path / "vad")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Cannot read") as error:
        fsmn_vad.FSMNVADExporter(_args(model_dir, output)).export()
    assert str(model_dir / "model.pt") in str(error.value)
    assert not output.exists()


def test_export_validates_the_snapshot_it_loads(tmp_path, monkeypatch):
    snapshots = [
        _checkpoint(tmp_path / "a"),
        _checkpoint(tmp_path / "b", encoder_conf={**_ENCODER, "rorder": 1}),
    ]
    monkeypatch.setattr(fsmn_vad, "resolve_model_dir", lambda *args: snapshots.pop(0))
    output = tmp_path / "out"
    args = _args(_FSMN_VAD_REPO_ID, output)

    fsmn_vad.FSMNVADExporter.validate_args(args)
    with pytest.raises(ValueError, match="encoder_conf.rorder is 1, expected 0"):
        fsmn_vad.FSMNVADExporter(args).export()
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
    for name in [name for name in sys.modules if name.partition(".")[0] == "funasr"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    handlers, level = list(logging.root.handlers), logging.root.level

    with pytest.raises(ImportError, match="simulated FunASR import failure"):
        model._import_funasr_encoder()
    assert logging.root.handlers == handlers
    assert logging.root.level == level


@pytest.fixture(scope="module", params=SUPPORTED_VAD_ARCHITECTURES)
def vad_checkpoint(request):
    return request.param, download(request.param)


@pytest.fixture(scope="module")
def fsmn_snapshot(vad_checkpoint):
    model_type, snapshot = vad_checkpoint
    if model_type != "fsmn_vad":
        pytest.skip("Requires FunASR FSMN weights")
    return snapshot


@pytest.mark.parametrize("case", ["wrapped", "collision"])
def test_malformed_weights(tmp_path, fsmn_snapshot, case):
    import torch
    from openvino_genai._cli.exporters.fsmn_vad.model import load_encoder

    weights = torch.load(fsmn_snapshot / "model.pt", map_location="cpu", weights_only=True)
    if case == "wrapped":
        weights = {"state_dict": weights}
        message = "does not match the FunASR FSMN-VAD encoder"
    else:
        key, value = next(iter(weights.items()))
        weights[key.removeprefix("encoder.")] = value
        message = "differ only by the 'encoder.' prefix"
    checkpoint = tmp_path / "model.pt"
    torch.save(weights, checkpoint)
    with pytest.raises(ValueError, match=message) as error:
        load_encoder(checkpoint, _ENCODER)
    assert str(checkpoint) in str(error.value)


def test_in_place_export_preserves_source_files(tmp_path, fsmn_snapshot):
    model_dir = _checkpoint(tmp_path / "vad")
    shutil.copyfile(fsmn_snapshot / "model.pt", model_dir / "model.pt")
    blob = tmp_path / "config-blob.json"
    metadata = {"model_type": "fsmn_vad", "sampling_rate": 16000}
    blob_bytes = json.dumps({**metadata, "model_conf": {"window_size_ms": 1}}).encode()
    blob.write_bytes(blob_bytes)
    config_yaml = (model_dir / "config.yaml").read_bytes()
    config_path = model_dir / "config.json"
    # Use a hard link on Windows to avoid requiring symlink privileges.
    if sys.platform == "win32":
        config_path.hardlink_to(blob)
    else:
        config_path.symlink_to(blob)
    assert config_path.samefile(blob)

    assert cli_main.main(["export", "-m", str(model_dir), str(model_dir)]) == 0
    assert (model_dir / "am.mvn").read_text() == "<Nnet>\n"
    assert (model_dir / "config.yaml").read_bytes() == config_yaml
    assert not config_path.samefile(blob)
    assert json.loads(config_path.read_bytes()) == {**metadata, **_EXPECTED_CONFIG}
    assert blob.read_bytes() == blob_bytes


@pytest.fixture(scope="module")
def vad_export(vad_checkpoint, tmp_path_factory):
    from huggingface_hub.utils import filter_repo_objects

    model_type, snapshot = vad_checkpoint
    source = snapshot
    if model_type == "fsmn_vad":
        # Exercise the Hub file selection for FP32 and use the full snapshot for compression.
        source = tmp_path_factory.mktemp("filtered")
        files = [p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()]
        for name in filter_repo_objects(files, allow_patterns=fsmn_vad._ALLOW_PATTERNS):
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(snapshot / name, source / name)
    output = tmp_path_factory.mktemp(model_type)
    export(source, output, model_type)
    assert json.loads((output / "config.json").read_bytes())["model_type"] == model_type
    return output


def _signature(model):
    def ports(items):
        return [(p.get_names(), p.get_element_type(), str(p.get_partial_shape())) for p in items]

    states = [v.get_info() for v in model.get_variables()]
    variables = sorted((s.data_type.get_type_name(), str(s.data_shape)) for s in states)
    return ports(model.inputs), ports(model.outputs), variables


def _speech_features(frames):
    frame = np.arange(frames, dtype=np.float64)[:, None]
    feature = np.arange(400, dtype=np.float64)[None, :]
    return (np.sin(0.37 * (frame * 400 + feature)) + np.cos(0.05 * frame * (feature % 80))).astype(np.float32)[None]


def _compile(model):
    return ov.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})


@pytest.mark.parametrize("weight_format", ["fp16", "int8", "int4"])
def test_vad_compression(tmp_path, vad_checkpoint, vad_export, weight_format):
    model_type, source = vad_checkpoint
    export(source, tmp_path, model_type, ["--weight-format", weight_format])
    model = ov.Core().read_model(tmp_path / "openvino_model.xml")
    fp32 = ov.Core().read_model(vad_export / "openvino_model.xml")
    assert _signature(model) == _signature(fp32)
    assert model.get_variables()
    if weight_format in ("int8", "int4"):
        assert num_compressed_weight_nodes(model).get(weight_format, 0) > 0
        assert model.get_rt_info()["nncf"]["weight_compression"]["mode"].value == f"{weight_format}_asym"
    else:
        assert not _has_f16_constants(fp32)
        assert _has_f16_constants(model)
        _INFERENCE_CHECKS[model_type](fp32)
    _INFERENCE_CHECKS[model_type](model)


def _has_f16_constants(model):
    return any(op.get_element_type() == ov.Type.f16 for op in model.get_ops() if op.get_type_name() == "Constant")


def _check_inference(model):
    request = _compile(model).create_infer_request()
    probabilities = request.infer({"speech": _speech_features(20)})["probabilities"]
    assert np.isfinite(probabilities).all()
    for state in request.query_state():
        assert np.isfinite(state.state.data).all(), state.name
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-5)


_INFERENCE_CHECKS = {"fsmn_vad": _check_inference}


def _check_streaming(model, encoder, chunk_frames, layers, cache_shape, output_dim):
    import torch

    inputs, outputs, states = _signature(model)
    assert inputs == [({"speech"}, ov.Type.f32, "[1,?,400]")]
    assert outputs == [({"probabilities"}, ov.Type.f32, f"[1,?,{output_dim}]")]
    assert states == [("f32", str(ov.PartialShape(list(cache_shape))))] * layers
    ops = [op.get_type_name() for op in model.get_ops()]
    assert ops.count("ReadValue") == ops.count("Assign") == layers
    compiled = _compile(model)
    speech = _speech_features(sum(chunk_frames))
    zero_caches = [torch.zeros(cache_shape) for _ in range(layers)]
    caches = zero_caches

    def infer(request, features):
        output = request.infer({"speech": features})["probabilities"].copy()
        state = {s.name: s.state.data.copy() for s in request.query_state()}
        return [output, *(state[f"in_cache{i}out_cache{i}"] for i in range(layers))]

    def check_torch(actual, features, history):
        with torch.no_grad():
            expected, updated = encoder(torch.from_numpy(features), *history)
        for i, (result, ref) in enumerate(zip(actual, [expected, *updated], strict=True)):
            context = f"T={features.shape[1]}, output {i}"
            np.testing.assert_allclose(result, ref.numpy(), rtol=1e-4, atol=1e-4, err_msg=context)
        return updated

    request = compiled.create_infer_request()
    chunks = []
    for chunk in np.split(speech, np.cumsum(chunk_frames)[:-1], axis=1):
        actual = infer(request, chunk)
        caches = check_torch(actual, chunk, caches)
        chunks.append(actual[0])

    request.reset_state()
    reset = infer(request, speech)
    whole = infer(compiled.create_infer_request(), speech)
    check_torch(whole, speech, zero_caches)
    chunked = [np.concatenate(chunks, axis=1), *actual[1:]]
    for after_reset, one_pass, streamed in zip(reset, whole, chunked, strict=True):
        np.testing.assert_array_equal(after_reset, one_pass, err_msg="reset_state vs new infer request")
        np.testing.assert_allclose(streamed, one_pass, rtol=1e-4, atol=1e-4)
    return whole


def test_fsmn_vad_export_matches_the_reference(fsmn_snapshot, vad_export):
    from openvino_genai._cli.exporters.fsmn_vad.model import load_encoder

    output = vad_export
    assert {p.name for p in output.iterdir()} == {"am.mvn", "config.json", "openvino_model.bin", "openvino_model.xml"}
    assert (output / "am.mvn").read_bytes() == (fsmn_snapshot / "am.mvn").read_bytes()
    assert json.loads((output / "config.json").read_bytes()) == _EXPECTED_CONFIG
    model = ov.Core().read_model(output / "openvino_model.xml")
    encoder = load_encoder(fsmn_snapshot / "model.pt", _ENCODER)
    whole = _check_streaming(model, encoder, (1, 7, 19, 50), 4, (1, 128, 19, 1), 248)

    # Reference: official ONNX funasr/fsmn-vad-onnx@f6e9fbb4cefa7397216c763f21307993f147f585 model.onnx (SHA-256
    # 756887ce01695a9bb00dd85ca0f743653de03b18ba54d2e9ef4f4bb9b3edbf9f) on OpenVINO 2027.0.0-23953 CPU with f32
    # inference precision, given _speech_features(77) and zero caches.
    scores, s0, s1, s2, s3 = whole
    probabilities = scores[0, [0, 7, 8, 26, 26, 27], [0, 0, 0, 0, 196, 229]]
    expected = [0.2171424, 0.4795648, 0.1378016, 0.1547447, 0.199229, 0.3015217]
    np.testing.assert_allclose(probabilities, expected, rtol=1e-4, atol=1e-4)
    caches = [s0[0, 127, 18, 0], s1[0, 0, 0, 0], s2[0, 63, 9, 0], s3[0, 63, 9, 0]]
    np.testing.assert_allclose(caches, [11.37203, -3.891153, 4.520502, -3.349579], rtol=1e-4, atol=1e-4)


def test_fsmn_vad_export_of_a_non_default_checkpoint(tmp_path):
    import torch
    from openvino_genai._cli.exporters.fsmn_vad.model import FUNASR_REQUIREMENT, _import_funasr_encoder
    from openvino_genai._cli.uv_env import provide_packages

    encoder_conf = {
        **_ENCODER,
        "input_affine_dim": 24,
        "fsmn_layers": 3,
        "linear_dim": 32,
        "proj_dim": 16,
        "lorder": 5,
        "lstride": 2,
        "rstride": 1,
        "output_affine_dim": 20,
        "output_dim": 6,
    }
    overrides = {
        "window_size_ms": 305,
        "sil_to_speech_time_thres": 400,
        "speech_to_sil_time_thres": 0,
        "lookback_time_start_point": 0,
        "max_end_silence_time": 500,
        "max_single_segment_time": 15000,
        "speech_2_noise_ratio": 0,
        "speech_noise_thres": 0.25,
        "snr_thres": -40,
    }
    model_dir = _checkpoint(
        tmp_path / "vad",
        encoder_conf=encoder_conf,
        model_conf={**overrides, "snr_mode": 1, "max_start_silence_time": 1},
        max_end_silence_time=300,
    )
    provide_packages([FUNASR_REQUIREMENT])
    FSMN, FSMNExport = _import_funasr_encoder()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        encoder = FSMN(**encoder_conf)
    torch.save({f"encoder.{k}": v for k, v in encoder.state_dict().items()}, model_dir / "model.pt")
    output = tmp_path / "out"
    export(model_dir, output, "fsmn_vad")
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    expected = {**_SEGMENTATION, **overrides, "max_end_silence_time": 300}
    assert config == {**_EXPECTED_CONFIG, "model_conf": expected}
    thresholds = ("speech_2_noise_ratio", "speech_noise_thres", "snr_thres", "decibel_thres")
    assert all(isinstance(config["model_conf"][key], float) for key in thresholds)
    model = ov.Core().read_model(output / "openvino_model.xml")
    _check_streaming(model, FSMNExport(encoder).eval(), (1, 3, 9, 27), 3, (1, 16, 8, 1), 6)
