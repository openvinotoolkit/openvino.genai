# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Voxtral Realtime native-export tests."""

import base64
import json
import subprocess  # nosec B404
from pathlib import Path

import numpy as np
import openvino as ov
import pytest
import torch
from openvino._offline_transformations import paged_attention_transformation
from openvino_genai._cli import main as cli_main
from openvino_genai._cli import uv_env
from openvino_genai._cli.exporters.voxtral_realtime import VoxtralRealtimeExporter
from openvino_genai._cli.exporters.voxtral_realtime.export import (
    _audio_adapter,
    _audio_conv,
    _paged_attention_masks,
)
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.voxtral_realtime.configuration_voxtral_realtime import VoxtralRealtimeConfig
from transformers.models.voxtral_realtime.feature_extraction_voxtral_realtime import VoxtralRealtimeFeatureExtractor
from transformers.models.voxtral_realtime.modeling_voxtral_realtime import VoxtralRealtimeForConditionalGeneration


def _export_args(*argv: str):
    return cli_main._build_parser().parse_args(["export", *argv])


def _make_tiny_checkpoint(tmp_path: Path):
    config = VoxtralRealtimeConfig(
        audio_config={
            "model_type": "voxtral_realtime_encoder",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_mel_bins": 8,
            "head_dim": 8,
            "max_position_embeddings": 256,
            "sliding_window": 32,
        },
        text_config={
            "model_type": "voxtral_realtime_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "max_position_embeddings": 256,
            "sliding_window": 32,
        },
    )
    checkpoint = tmp_path / "checkpoint"
    torch.manual_seed(10)
    VoxtralRealtimeForConditionalGeneration(config).save_pretrained(checkpoint)
    VoxtralRealtimeFeatureExtractor(feature_size=config.audio_config.num_mel_bins).save_pretrained(checkpoint)
    tekken = {
        "config": {"pattern": r"\S+|\s+", "default_vocab_size": 5, "default_num_special_tokens": 2},
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": True},
            {"rank": 1, "token_str": "<s>", "is_control": True},
        ],
        "vocab": [
            {"rank": rank, "token_bytes": base64.b64encode(token).decode("ascii")}
            for rank, token in enumerate((b"a", b"b", b"c", b"ab"))
        ],
    }
    (checkpoint / "tekken.json").write_text(json.dumps(tekken), encoding="utf-8")
    return config, checkpoint


def _assert_split_artifacts(output: Path):
    for submodel in (
        "openvino_text_embeddings_model.xml",
        "openvino_language_model.xml",
        "audio_conv/openvino_model.xml",
        "audio_transformer/openvino_model.xml",
        "audio_adapter/openvino_model.xml",
    ):
        assert (output / submodel).is_file()


def _assert_paged_attention(output: Path, config):
    for submodel, model_config in (
        ("openvino_language_model.xml", config.text_config),
        ("audio_transformer/openvino_model.xml", config.audio_config),
    ):
        model = ov.Core().read_model(output / submodel)
        assert model.get_sinks()
        assert "beam_idx" in {name for port in model.inputs for name in port.get_names()}
        paged_attention_transformation(model)
        paged_nodes = [node for node in model.get_ops() if node.get_type_name() == "PagedAttentionExtension"]
        assert len(paged_nodes) == model_config.num_hidden_layers
        for node in paged_nodes:
            window = node.input_value(10).get_node()
            while window.get_type_name() in ("Convert", "Squeeze", "Unsqueeze", "Reshape"):
                window = window.input_value(0).get_node()
            assert window.get_type_name() == "Constant"
            assert int(window.get_data().flatten()[0]) == model_config.sliding_window
        ov.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"})


def _assert_compression(output: Path, weight_format: str):
    element_types = (ov.Type.i8, ov.Type.u8) if weight_format == "int8" else (ov.Type.i4, ov.Type.u4)
    for submodel in (
        "openvino_language_model.xml",
        "audio_transformer/openvino_model.xml",
        "audio_adapter/openvino_model.xml",
    ):
        model = ov.Core().read_model(output / submodel)
        assert any(
            node.get_type_name() == "Constant" and node.get_element_type() in element_types for node in model.get_ops()
        ), submodel


def _compile_fp32_streaming_models(output: Path):
    core = ov.Core()
    properties = {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"}
    conv = core.compile_model(output / "audio_conv/openvino_model.xml", "CPU", properties)
    audio = core.compile_model(output / "audio_transformer/openvino_model.xml", "CPU", properties)
    text = core.compile_model(output / "openvino_language_model.xml", "CPU", properties)
    return {
        "conv": conv,
        "audio": audio,
        "adapter": core.compile_model(output / "audio_adapter/openvino_model.xml", "CPU", properties),
        "embeddings": core.compile_model(output / "openvino_text_embeddings_model.xml", "CPU", properties),
        "text": text,
        "audio_request": audio.create_infer_request(),
        "text_request": text.create_infer_request(),
    }


def _run_conv_chunk(models, references, conv_caches, features):
    with torch.no_grad():
        expected_conv = references["conv"](features, *conv_caches)
    actual_conv = (
        models["conv"]
        .create_infer_request()
        .infer(
            {
                "input_features": features.numpy(),
                "conv1_cache": conv_caches[0].numpy(),
                "conv2_cache": conv_caches[1].numpy(),
            }
        )
    )
    for index, name in enumerate(("inputs_embeds", "conv1_cache", "conv2_cache")):
        np.testing.assert_allclose(
            actual_conv[models["conv"].output(index)], expected_conv[name].numpy(), rtol=1e-4, atol=1e-5
        )
    return expected_conv, (expected_conv["conv1_cache"], expected_conv["conv2_cache"])


def _run_audio_chunk(models, references, audio_cache, audio_length, expected_conv):
    audio_input = expected_conv["inputs_embeds"]
    chunk_length = audio_input.shape[1]
    audio_mask = torch.ones(expected_conv["inputs_embeds"].shape[0], audio_length + chunk_length, dtype=torch.int64)
    audio_positions = torch.arange(audio_length, audio_length + chunk_length).repeat(audio_input.shape[0], 1)
    with torch.no_grad():
        expected_audio = references["audio"](
            inputs_embeds=audio_input,
            attention_mask=audio_mask,
            position_ids=audio_positions,
            past_key_values=audio_cache,
            use_cache=True,
        )
    actual_audio = models["audio_request"].infer(
        {
            "inputs_embeds": audio_input.numpy(),
            "attention_mask": audio_mask.numpy(),
            "position_ids": audio_positions.numpy(),
            "beam_idx": np.arange(audio_input.shape[0], dtype=np.int32),
        }
    )
    np.testing.assert_allclose(
        actual_audio["last_hidden_state"], expected_audio["last_hidden_state"].numpy(), rtol=1e-4, atol=1e-5
    )
    new_audio_cache = expected_audio.past_key_values
    return actual_audio, expected_audio, new_audio_cache, chunk_length


def _run_text_chunk(models, references, config, text_cache, text_length, actual_audio, expected_audio):
    with torch.no_grad():
        expected_adapter = references["adapter"](expected_audio["last_hidden_state"])["audio_embeddings"]
    actual_adapter = models["adapter"]({"hidden_states": actual_audio["last_hidden_state"]})["audio_embeddings"]
    np.testing.assert_allclose(actual_adapter, expected_adapter.numpy(), rtol=1e-4, atol=1e-5)

    token_ids = torch.randint(config.text_config.vocab_size, (actual_adapter.shape[0], actual_adapter.shape[1]))
    with torch.no_grad():
        expected_embeddings = references["reference"].model.language_model.get_input_embeddings()(token_ids)
    actual_embeddings = models["embeddings"]({"input": token_ids.numpy()})["inputs_embeds"]
    np.testing.assert_allclose(actual_embeddings, expected_embeddings.numpy(), rtol=1e-5, atol=1e-6)

    text_input = expected_embeddings + expected_adapter
    text_chunk_length = text_input.shape[1]
    text_mask = torch.ones(actual_adapter.shape[0], text_length + text_chunk_length, dtype=torch.int64)
    text_positions = torch.arange(text_length, text_length + text_chunk_length).repeat(actual_adapter.shape[0], 1)
    with torch.no_grad():
        time_condition = references["reference"].model.time_embedding(torch.tensor([6.0]))[None, ...]
        expected_text = references["text"](
            inputs_embeds=text_input,
            attention_mask=text_mask,
            position_ids=text_positions,
            past_key_values=text_cache,
            use_cache=True,
            t_cond=time_condition,
        )
        expected_logits = references["reference"].lm_head(expected_text.last_hidden_state)
    actual_text = models["text_request"].infer(
        {
            "inputs_embeds": text_input.numpy(),
            "attention_mask": text_mask.numpy(),
            "position_ids": text_positions.numpy(),
            "num_delay_tokens": np.array([6.0], dtype=np.float32),
            "beam_idx": np.arange(actual_adapter.shape[0], dtype=np.int32),
        }
    )
    np.testing.assert_allclose(actual_text["logits"], expected_logits.numpy(), rtol=1e-4, atol=1e-5)
    new_text_cache = expected_text.past_key_values
    return new_text_cache, text_chunk_length


def _run_fp32_streaming_chunk(models, references, state, config, features):
    expected_conv, conv_caches = _run_conv_chunk(models, references, state["conv_caches"], features)
    actual_audio, expected_audio, audio_cache, chunk_length = _run_audio_chunk(
        models,
        references,
        state["audio_cache"],
        state["audio_length"],
        expected_conv,
    )
    text_cache, text_chunk_length = _run_text_chunk(
        models,
        references,
        config,
        state["text_cache"],
        state["text_length"],
        actual_audio,
        expected_audio,
    )
    return {
        "conv_caches": conv_caches,
        "audio_cache": audio_cache,
        "text_cache": text_cache,
        "audio_length": state["audio_length"] + chunk_length,
        "text_length": state["text_length"] + text_chunk_length,
    }


def _paged_cache_inputs(batch_size, past_length, sequence_length, num_heads, head_dim, num_blocks=32, block_size=32):
    blocks_per_sequence = (past_length + sequence_length + block_size - 1) // block_size
    total_blocks = blocks_per_sequence * batch_size
    block_indices_begins = np.arange(batch_size + 1, dtype=np.int32) * blocks_per_sequence
    block_indices = np.concatenate(
        [np.arange(i * blocks_per_sequence, (i + 1) * blocks_per_sequence, dtype=np.int32) for i in range(batch_size)]
    )
    return {
        "max_context_len": np.array(past_length + sequence_length, dtype=np.int32),
        "past_lens": np.full(batch_size, past_length, dtype=np.int32),
        "subsequence_begins": np.arange(0, (batch_size + 1) * sequence_length, sequence_length, dtype=np.int32),
        "block_indices_begins": block_indices_begins,
        "block_indices": block_indices,
        "key_cache": np.zeros((num_blocks, num_heads, block_size, head_dim), dtype=np.float32),
        "value_cache": np.zeros((num_blocks, num_heads, block_size, head_dim), dtype=np.float32),
        "blocks_per_sequence": blocks_per_sequence,
        "total_blocks": total_blocks,
    }


def _infer_paged_text(output: Path, config, reference):
    core = ov.Core()
    model = core.read_model(output / "openvino_language_model.xml")
    paged_attention_transformation(model)
    compiled = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"})

    batch_size = 2
    text_cache = DynamicCache(config=config.text_config)
    key_cache = value_cache = None
    past_length = 0
    for sequence_length in (16, 48, 16, 8, 48, 16):
        inputs_embeds = torch.randn(batch_size, sequence_length, config.text_config.hidden_size)
        attention_mask = torch.ones(batch_size, past_length + sequence_length, dtype=torch.int64)
        position_ids = torch.arange(past_length, past_length + sequence_length).repeat(batch_size, 1)
        time_condition = reference.model.time_embedding(torch.tensor([6.0]))[None, ...]
        with torch.no_grad():
            expected = reference.model.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=text_cache,
                use_cache=True,
                t_cond=time_condition,
            )
        expected_logits = reference.lm_head(expected.last_hidden_state)

        paged = _paged_cache_inputs(
            batch_size,
            past_length,
            sequence_length,
            config.text_config.num_key_value_heads,
            config.text_config.head_dim,
        )
        if key_cache is None:
            key_cache = paged["key_cache"]
            value_cache = paged["value_cache"]
        feed = {
            "inputs_embeds": inputs_embeds.reshape(batch_size * sequence_length, -1).numpy(),
            "position_ids": torch.cat(
                [torch.arange(past_length, past_length + sequence_length) for _ in range(batch_size)]
            ).numpy(),
            "num_delay_tokens": np.array([6.0], dtype=np.float32),
            "max_context_len": paged["max_context_len"],
            "past_lens": paged["past_lens"],
            "subsequence_begins": paged["subsequence_begins"],
            "block_indices_begins": paged["block_indices_begins"],
            "block_indices": paged["block_indices"],
        }
        for layer in range(config.text_config.num_hidden_layers):
            feed[f"key_cache.{layer}"] = key_cache
            feed[f"value_cache.{layer}"] = value_cache
        actual = compiled.create_infer_request().infer(feed)
        actual_logits = actual["logits"][..., : config.text_config.vocab_size].reshape(
            batch_size, sequence_length, config.text_config.vocab_size
        )
        np.testing.assert_allclose(actual_logits, expected_logits.detach().numpy(), rtol=1e-3, atol=2e-3)
        past_length += sequence_length


def _infer_paged_audio(output: Path, config, reference):
    core = ov.Core()
    model = core.read_model(output / "audio_transformer/openvino_model.xml")
    paged_attention_transformation(model)
    compiled = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"})

    batch_size = 2
    audio_cache = DynamicCache(config=config.audio_config)
    key_cache = value_cache = None
    past_length = 0
    for sequence_length in (16, 48, 16, 8, 48, 16):
        inputs_embeds = torch.randn(batch_size, sequence_length, config.audio_config.hidden_size)
        attention_mask = torch.ones(batch_size, past_length + sequence_length, dtype=torch.int64)
        position_ids = torch.arange(past_length, past_length + sequence_length).repeat(batch_size, 1)
        with torch.no_grad():
            expected = reference.model.audio_tower(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=audio_cache,
                use_cache=True,
            )

        paged = _paged_cache_inputs(
            batch_size,
            past_length,
            sequence_length,
            config.audio_config.num_attention_heads,
            config.audio_config.head_dim,
        )
        if key_cache is None:
            key_cache = paged["key_cache"]
            value_cache = paged["value_cache"]
        feed = {
            "inputs_embeds": inputs_embeds.reshape(batch_size * sequence_length, -1).numpy(),
            "position_ids": torch.cat(
                [torch.arange(past_length, past_length + sequence_length) for _ in range(batch_size)]
            ).numpy(),
            "max_context_len": paged["max_context_len"],
            "past_lens": paged["past_lens"],
            "subsequence_begins": paged["subsequence_begins"],
            "block_indices_begins": paged["block_indices_begins"],
            "block_indices": paged["block_indices"],
        }
        for layer in range(config.audio_config.num_hidden_layers):
            feed[f"key_cache.{layer}"] = key_cache
            feed[f"value_cache.{layer}"] = value_cache
        actual = compiled.create_infer_request().infer(feed)
        actual_hidden = actual["last_hidden_state"][...].reshape(
            batch_size, sequence_length, config.audio_config.hidden_size
        )
        np.testing.assert_allclose(actual_hidden, expected.last_hidden_state.detach().numpy(), rtol=1e-3, atol=2e-2)
        past_length += sequence_length


def _compare_fp32_streaming(output: Path, checkpoint: Path, config):
    reference = VoxtralRealtimeForConditionalGeneration.from_pretrained(checkpoint, attn_implementation="sdpa").eval()
    references = {
        "reference": reference,
        "conv": _audio_conv(reference.model.audio_tower).eval(),
        "audio": reference.model.audio_tower,
        "adapter": _audio_adapter(
            reference.model.audio_tower, reference.model.multi_modal_projector, config.downsample_factor
        ).eval(),
        "text": reference.model.language_model,
    }
    models = _compile_fp32_streaming_models(output)
    batch_size = 2
    state = {
        "conv_caches": (
            torch.zeros(batch_size, config.audio_config.num_mel_bins, 2),
            torch.zeros(batch_size, config.audio_config.hidden_size, 1),
        ),
        "audio_cache": None,
        "text_cache": None,
        "audio_length": 0,
        "text_length": 0,
    }
    for frames in (16, 48, 16, 8, 256, 16):
        features = torch.randn(batch_size, config.audio_config.num_mel_bins, frames)
        state = _run_fp32_streaming_chunk(models, references, state, config, features)
    assert state["audio_length"] > config.audio_config.sliding_window
    _infer_paged_text(output, config, reference)
    _infer_paged_audio(output, config, reference)
    assert state["text_length"] > config.text_config.sliding_window


def test_voxtral_realtime_exporter_metadata_and_masks():
    from openvino_genai._cli.exporters import get_native_exporter

    assert get_native_exporter("voxtral_realtime", None) is VoxtralRealtimeExporter
    assert get_native_exporter("voxtral_realtime", "transformers") is VoxtralRealtimeExporter
    assert get_native_exporter("voxtral_realtime", "diffusers") is None
    assert VoxtralRealtimeExporter.MODEL_TYPE == "voxtral_realtime"
    assert VoxtralRealtimeExporter.TASKS == ("automatic-speech-recognition",)
    assert VoxtralRealtimeExporter.TRANSFORMERS_VERSION == "5.15.1"
    VoxtralRealtimeExporter.validate_args(_export_args("-m", "model", "--task", "automatic-speech-recognition", "out"))

    attention_mask = torch.ones((1, 5), dtype=torch.int64)
    full_mask, no_sliding_mask = _paged_attention_masks(attention_mask, 2, None, torch.float32)
    assert no_sliding_mask is None
    assert full_mask.shape == (1, 1, 2, 5)
    assert full_mask[0, 0, 0, 4] == torch.finfo(torch.float32).min
    _, sliding_mask = _paged_attention_masks(attention_mask, 2, 2, torch.float32)
    assert sliding_mask[0, 0, 1, 2] == torch.finfo(torch.float32).min


@pytest.mark.parametrize("weight_format", ["fp32", "int8", "int4"], ids=["fp32", "int8", "int4"])
@pytest.mark.parametrize("disable_tokenizer", [False, True], ids=["with-tokenizer", "without-tokenizer"])
def test_voxtral_realtime_native_export(tmp_path, weight_format, disable_tokenizer, request):
    if not uv_env.is_satisfied(f"transformers=={VoxtralRealtimeExporter.TRANSFORMERS_VERSION}"):
        from genai_cli.test_inference import _python_with_transformers

        python, env = _python_with_transformers(VoxtralRealtimeExporter.TRANSFORMERS_VERSION)
        subprocess.run(
            [
                *python,
                "-m",
                "pytest",
                "-q",
                f"--confcutdir={Path(__file__).parent}",
                f"{__file__}::{request.node.name}",
            ],
            env=env,
            check=True,
        )
        return

    config, checkpoint = _make_tiny_checkpoint(tmp_path)
    output = tmp_path / "exported"
    options = ["--group-size", "32"] if weight_format == "int4" else []
    if disable_tokenizer:
        options.append("--disable-convert-tokenizer")
    assert (
        cli_main.main(["export", "-m", str(checkpoint), "--weight-format", weight_format, *options, str(output)]) == 0
    )

    _assert_split_artifacts(output)
    assert (output / "tekken.json").is_file()
    assert (output / "preprocessor_config.json").is_file()
    assert (output / "tokenizer.json").is_file()
    tokenizer = AutoTokenizer.from_pretrained(output, mistral_format=False)
    assert len(tokenizer) == 5
    assert tokenizer.encode("ab", add_special_tokens=False) == [2, 3]
    assert (output / "openvino_tokenizer.xml").exists() is not disable_tokenizer
    assert (output / "openvino_detokenizer.xml").exists() is not disable_tokenizer
    if not disable_tokenizer:
        from openvino_genai import Tokenizer

        assert Tokenizer(output).encode("ab").input_ids.data.tolist() == [[2, 3]]
    _assert_paged_attention(output, config)
    if weight_format in ("int8", "int4"):
        _assert_compression(output, weight_format)
    else:
        _compare_fp32_streaming(output, checkpoint, config)
