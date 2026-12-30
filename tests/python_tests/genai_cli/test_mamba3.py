# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests of the native Mamba-3 exporter of genai-cli (openvino_genai._cli.exporters.mamba3).

The exporter runs transformers' Mamba3ForCausalLM (huggingface/transformers#50926) with the selective scan as
OpenVINO's SelectiveSSM operation. The scan is compared to the step-by-step reference recurrence of the ``mamba_ssm``
tests and to the transformers implementation, on tiny random checkpoints (no download, CPU only).
"""

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.mamba3", reason="needs transformers with Mamba-3 (transformers#50926)")

from openvino_genai._cli import main as cli_main
from openvino_genai._cli import optimum_fallback
from openvino_genai._cli.exporters.mamba3.export import (
    Mamba3Exporter,
    _build_export_module,
    load_config,
    load_model,
    mamba3_scan,
    read_model,
    selective_ssm_scan,
    zero_states,
)
from transformers import Mamba3ForCausalLM
from transformers.models.mamba3 import modeling_mamba3

# A mamba_ssm config.json (no model_type), as in the state-spaces repositories.
TINY_CONFIG = {
    "d_model": 64,
    "d_intermediate": 96,
    "n_layer": 2,
    "vocab_size": 250,
    "ssm_cfg": {
        "layer": "Mamba3",
        "d_state": 16,
        "expand": 2,
        "headdim": 8,
        "ngroups": 1,
        "rope_fraction": 0.5,
        "A_floor": 0.0001,
        "chunk_size": 8,
        "is_mimo": False,
        "is_outproj_norm": False,
        "dt_min": 0.001,
        "dt_max": 0.1,
        "dt_init_floor": 0.0001,
    },
    "attn_layer_idx": [],
    "attn_cfg": {},
    "rms_norm": True,
    "residual_in_fp32": True,
    "fused_add_norm": True,
    "pad_vocab_size_multiple": 16,
    "tie_embeddings": True,
}


def mamba3_siso_step_ref(Q, K, V, ADT, DT, Trap, Q_bias, K_bias, Angles, D, Z, Input_States):
    """``mamba3_siso_step_ref`` of state-spaces/mamba tests/ops/triton/test_mamba3_siso.py (Q / K with one head per
    V head), the recurrence the Triton and CuTe kernels are tested against."""
    seqlen = Q.shape[1]
    Angles = torch.tanh(Angles) * math.pi

    def apply_rotary_emb(tensor, cos, sin):
        tensor_reshaped = tensor.view(*tensor.shape[:-1], -1, 2)
        tensor_0 = tensor_reshaped[..., 0]
        tensor_1 = tensor_reshaped[..., 1]
        if cos.shape[-1] < tensor_0.shape[-1]:
            pad_size = tensor_0.shape[-1] - cos.shape[-1]
            cos = F.pad(cos, (0, pad_size), value=1.0)
            sin = F.pad(sin, (0, pad_size), value=0.0)
        rotated_0 = tensor_0 * cos - tensor_1 * sin
        rotated_1 = tensor_0 * sin + tensor_1 * cos
        return torch.stack([rotated_0, rotated_1], dim=-1).view_as(tensor)

    Angle_State, SSM_State, K_State, V_State = (state.clone() for state in Input_States)
    TWO_PI = 2 * math.pi
    out_arr = []
    for idx in range(seqlen):
        q = Q[:, idx, :, :] + Q_bias.unsqueeze(0)
        k = K[:, idx, :, :] + K_bias.unsqueeze(0)
        v = V[:, idx, :, :]
        adt = ADT[:, :, idx]
        dt = DT[:, :, idx]
        trap = Trap[:, :, idx]
        z = Z[:, idx, :, :]
        angles = Angles[:, idx, :, :]

        Angle_State = Angle_State + angles * dt.unsqueeze(-1)
        Angle_State = Angle_State - TWO_PI * torch.floor(Angle_State / TWO_PI)
        cos_angles = torch.cos(Angle_State)
        sin_angles = torch.sin(Angle_State)
        q_rot = apply_rotary_emb(q, cos_angles, sin_angles)
        k_rot = apply_rotary_emb(k, cos_angles, sin_angles)

        trap = torch.sigmoid(trap)
        alpha = torch.exp(adt)
        beta = (1 - trap) * dt * alpha
        gamma = trap * dt

        SSM_State = alpha.unsqueeze(-1).unsqueeze(-1) * SSM_State
        SSM_State = SSM_State + beta.unsqueeze(-1).unsqueeze(-1) * (K_State.unsqueeze(-2) * V_State.unsqueeze(-1))
        SSM_State = SSM_State + gamma.unsqueeze(-1).unsqueeze(-1) * (k_rot.unsqueeze(-2) * v.unsqueeze(-1))

        out = torch.einsum("bhdD, bhD -> bhd", SSM_State, q_rot.to(SSM_State.dtype))
        out = out + D[None, :, None] * v
        out = out * z * torch.sigmoid(z)
        out_arr.append(out)
        K_State = k_rot
        V_State = v

    return torch.stack(out_arr, dim=1), (Angle_State, SSM_State, K_State, V_State)


def scan_inputs(seq_len: int, batch: int = 2, heads: int = 4, groups: int = 1, head_dim: int = 8, state: int = 16):
    """Random arguments of transformers' mamba3_siso_combined, with random (or zero) initial states."""
    torch.manual_seed(seq_len)
    num_angles = state // 4
    DT = F.softplus(torch.randn(batch, heads, seq_len) - 2)
    return {
        "Q": torch.randn(batch, seq_len, groups, state),
        "K": torch.randn(batch, seq_len, groups, state),
        "V": torch.randn(batch, seq_len, heads, head_dim),
        "ADT": -(torch.rand(batch, heads, seq_len) + 0.1) * DT,
        "DT": DT,
        "Trap": torch.randn(batch, heads, seq_len),
        "Q_bias": torch.randn(heads, state),
        "K_bias": torch.randn(heads, state),
        "Angles": torch.randn(batch, seq_len, heads, num_angles),
        "D": torch.randn(heads),
        "Z": torch.randn(batch, seq_len, heads, head_dim),
        "Input_States": (
            torch.rand(batch, heads, num_angles) * 2 * math.pi,  # angles are kept in [0, 2*pi)
            torch.randn(batch, heads, head_dim, state),
            torch.randn(batch, heads, state),
            torch.randn(batch, heads, head_dim),
        ),
    }


@pytest.mark.parametrize("seq_len", [1, 5, 8, 21])
@pytest.mark.parametrize("groups", [1, 4])
def test_selective_ssm_scan_matches_step_reference(seq_len, groups):
    inputs = scan_inputs(seq_len, groups=groups)
    heads_per_group = 4 // groups
    with torch.no_grad():
        out, *states = mamba3_scan(**inputs, return_final_states=True)
        ref_out, ref_states = mamba3_siso_step_ref(
            **dict(
                inputs,
                Q=inputs["Q"].repeat_interleave(heads_per_group, dim=2),
                K=inputs["K"].repeat_interleave(heads_per_group, dim=2),
                Trap=torch.as_tensor(inputs["Trap"]),
            )
        )
    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)
    for name, state, ref_state in zip(("angle", "ssm", "k", "v"), states, ref_states):
        if name == "angle":  # the same angle up to 2*pi (wrapped with remainder vs floor)
            diff = (state - ref_state).abs()
            state, ref_state = torch.minimum(diff, 2 * math.pi - diff), torch.zeros_like(diff)
        torch.testing.assert_close(state, ref_state, rtol=1e-4, atol=1e-4, msg=f"{name} state differs")


@pytest.mark.parametrize("seq_len", [1, 21])
def test_selective_ssm_scan_matches_transformers_scan(seq_len):
    inputs = scan_inputs(seq_len)
    with torch.no_grad():
        got = mamba3_scan(**inputs, chunk_size=8, return_final_states=True)
        expected = modeling_mamba3.mamba3_siso_combined(**inputs, chunk_size=8, return_final_states=True)
    for tensor, expected_tensor in zip(got, expected):
        torch.testing.assert_close(tensor, expected_tensor, rtol=1e-4, atol=1e-4)


def tiny_model(seed: int = 0, vocab_size: int | None = None) -> Mamba3ForCausalLM:
    config = load_config(dict(TINY_CONFIG, vocab_size=vocab_size or TINY_CONFIG["vocab_size"]))
    torch.manual_seed(seed)
    model = Mamba3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("norm.weight", "norm_f.weight")):
                parameter.uniform_(0.5, 1.5)
            elif name.endswith("dt_bias"):
                parameter.uniform_(-4.0, 0.0)  # dt in ~[0.02, 0.7]
            else:
                parameter.normal_(0.0, 0.3)
    return model


def export_module_outputs(model, input_ids, attention_mask, states):
    """The module genai-cli exports (with the SelectiveSSM scan), run eagerly."""
    with torch.no_grad(), selective_ssm_scan():
        logits, *new_states = _build_export_module()(model)(input_ids, attention_mask, states)
    return logits, new_states


def test_export_module_matches_transformers():
    model = tiny_model()
    input_ids = torch.randint(0, model.config.vocab_size, (2, 19))
    logits, _ = export_module_outputs(model, input_ids, torch.ones_like(input_ids), zero_states(model.config, 2))
    with torch.no_grad():
        expected = model(input_ids).logits
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)


def test_prefill_then_decode_matches_one_prefill():
    model = tiny_model()
    input_ids = torch.randint(0, model.config.vocab_size, (2, 19))
    logits, states = export_module_outputs(model, input_ids, torch.ones_like(input_ids), zero_states(model.config, 2))
    # The prompt in two parts, then token by token, with the attention mask covering the history.
    step_logits, step_states = export_module_outputs(
        model, input_ids[:, :11], torch.ones(2, 11), zero_states(model.config, 2)
    )
    all_logits = [step_logits]
    for i in range(11, 19):
        step_logits, step_states = export_module_outputs(
            model, input_ids[:, i : i + 1], torch.ones(2, i + 1), step_states
        )
        all_logits.append(step_logits)

    torch.testing.assert_close(torch.cat(all_logits, dim=1), logits, rtol=1e-4, atol=1e-4)
    for index, (state, step_state) in enumerate(zip(states, step_states)):
        if index % 4 == 0:  # angles: the same up to 2*pi
            diff = (state - step_state).abs()
            state, step_state = torch.minimum(diff, 2 * math.pi - diff), torch.zeros_like(diff)
        # The SSM states of the random model reach |50|, the fp32 summation order differs by ~1e-3.
        torch.testing.assert_close(step_state, state, rtol=1e-3, atol=1e-3)


def test_left_padding_does_not_change_the_sequence():
    model = tiny_model()
    long_ids = torch.randint(0, model.config.vocab_size, (1, 13))
    short_ids = torch.randint(0, model.config.vocab_size, (1, 6))
    padded = torch.cat([long_ids, F.pad(short_ids, (7, 0), value=0)])
    mask = torch.ones_like(padded)
    mask[1, :7] = 0
    logits, states = export_module_outputs(model, padded, mask, zero_states(model.config, 2))
    short_logits, short_states = export_module_outputs(
        model, short_ids, torch.ones_like(short_ids), zero_states(model.config, 1)
    )
    # A generation step after the padded prompt continues the unpadded sequence.
    next_ids = torch.randint(0, model.config.vocab_size, (2, 1))
    next_logits, _ = export_module_outputs(model, next_ids, torch.cat([mask, torch.ones(2, 1)], dim=1), states)
    short_next_logits, _ = export_module_outputs(model, next_ids[1:], torch.ones(1, 7), short_states)

    torch.testing.assert_close(logits[1, 7:], short_logits[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(next_logits[1:], short_next_logits, rtol=1e-4, atol=1e-4)


def test_unsupported_configs_are_rejected():
    for ssm_cfg in ({"is_mimo": True}, {"is_outproj_norm": True}):
        with pytest.raises(ValueError, match="Only SISO"):
            load_config(dict(TINY_CONFIG, ssm_cfg=dict(TINY_CONFIG["ssm_cfg"], **ssm_cfg)))
    with pytest.raises(ValueError, match="Only SISO"):
        load_config(dict(TINY_CONFIG, attn_layer_idx=[1]))


# genai-cli: detection, --tokenizer and an end-to-end export.

# A vocabulary large enough for a byte-level BPE tokenizer (256 byte tokens + merges + special tokens).
E2E_VOCAB_SIZE = 320


def _write_mamba_ssm_checkpoint(model_dir: Path, model: Mamba3ForCausalLM, config: dict) -> None:
    """The model as mamba_ssm saves it: its config.json and bf16 weights with the mamba_ssm parameter names."""
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(config))
    state_dict = {}
    for name, tensor in model.state_dict().items():
        if ".mlp.gate_proj." in name:
            continue
        if ".mlp.up_proj." in name:  # mamba_ssm GatedMLP: `up, gate = fc1(x).chunk(2)`
            gate = model.state_dict()[name.replace("up_proj", "gate_proj")]
            name, tensor = name.replace("up_proj", "fc1"), torch.cat([tensor, gate])
        name = name.replace("embeddings.", "embedding.").replace(".mlp_norm.", ".norm2.").replace("down_proj", "fc2")
        state_dict[name] = tensor.to(torch.bfloat16)
    torch.save(state_dict, model_dir / "pytorch_model.bin")


def _write_tokenizer(tokenizer_dir: Path) -> None:
    """A small byte-level BPE tokenizer (the same type as the Llama 3 one), trained on the fly."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=E2E_VOCAB_SIZE,
        special_tokens=["<|begin_of_text|>", "<|end_of_text|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(["The capital of France is Paris. State space models scan sequences."] * 20, trainer)
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>"
    ).save_pretrained(tokenizer_dir)


def test_mamba_ssm_checkpoint_is_claimed_by_its_config(tmp_path):
    # The mamba_ssm config.json has no model_type: the exporter recognizes ssm_cfg.layer.
    _write_mamba_ssm_checkpoint(tmp_path / "mamba3", tiny_model(), TINY_CONFIG)
    assert cli_main.native_exporter_for_model(str(tmp_path / "mamba3")) == ("mamba3", Mamba3Exporter)

    mamba2_dir = tmp_path / "mamba2"
    mamba2_dir.mkdir()
    (mamba2_dir / "config.json").write_text(json.dumps(dict(TINY_CONFIG, ssm_cfg={"layer": "Mamba2"})))
    assert cli_main.native_exporter_for_model(str(mamba2_dir)) == (None, None)


def test_tokenizer_option_is_rejected_for_models_exported_by_optimum_intel(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(optimum_fallback, "export_with_optimum_intel", lambda *args: pytest.fail("must not export"))
    model_dir = tmp_path / "checkpoint"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    with pytest.raises(SystemExit):
        cli_main.main(["export", "-m", str(model_dir), "--tokenizer", "some/tokenizer", str(tmp_path / "out")])
    assert "--tokenizer is only supported by native genai-cli exporters" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options, message",
    [
        (["--disable-stateful"], "--disable-stateful is not supported"),
        (["--tokenizer", "t", "--disable-convert-tokenizer"], "--tokenizer has no effect"),
        (["--task", "feature-extraction"], "Task `feature-extraction` is not supported"),
    ],
)
def test_mamba3_exporter_rejects_unsupported_options(tmp_path, options, message):
    args = cli_main._build_parser().parse_args(["export", "-m", "m", *options, str(tmp_path / "out")])
    with pytest.raises(ValueError, match=message):
        Mamba3Exporter.validate_args(args)


def test_missing_tokenizer_with_another_vocabulary_asks_for_the_tokenizer_option(tmp_path):
    model_dir = tmp_path / "checkpoint"
    _write_mamba_ssm_checkpoint(model_dir, tiny_model(), TINY_CONFIG)
    args = cli_main._build_parser().parse_args(["export", "-m", str(model_dir), str(tmp_path / "out")])
    with pytest.raises(ValueError, match="Please pass the tokenizer with --tokenizer"):
        Mamba3Exporter(args).export()


@pytest.mark.parametrize("checkpoint_format", ["mamba_ssm", "transformers"])
def test_export_generates_like_transformers(tmp_path, checkpoint_format):
    import openvino as ov
    import openvino_genai as ov_genai

    config = dict(TINY_CONFIG, vocab_size=E2E_VOCAB_SIZE)
    model = tiny_model(vocab_size=E2E_VOCAB_SIZE)
    model_dir, tokenizer_dir, output = tmp_path / "checkpoint", tmp_path / "tokenizer", tmp_path / "ov"
    _write_tokenizer(tokenizer_dir)
    if checkpoint_format == "mamba_ssm":
        _write_mamba_ssm_checkpoint(model_dir, model, config)
    else:
        model.to(torch.bfloat16).save_pretrained(model_dir)

    assert cli_main.main(["export", "-m", str(model_dir), "--tokenizer", str(tokenizer_dir), str(output)]) == 0

    ov_model = read_model(output / "openvino_model.xml")
    assert sorted(port.get_any_name() for port in ov_model.inputs) == ["attention_mask", "beam_idx", "input_ids"]
    assert len(ov_model.get_sinks()) == 4 * config["n_layer"]  # the recurrent states, no KV cache
    # The scan of every layer is one SelectiveSSM operation.
    assert [op.get_type_name() for op in ov_model.get_ops()].count("SelectiveSSM") == config["n_layer"]
    assert json.loads((output / "config.json").read_text())["model_type"] == "mamba3"
    assert {"tokenizer.json", "openvino_tokenizer.xml", "openvino_detokenizer.xml"} <= {
        path.name for path in output.iterdir()
    }

    # The weights are bf16 in the checkpoint: compare with the model the exporter loads.
    reference = load_model(model_dir, json.loads((model_dir / "config.json").read_text()))
    pipe = ov_genai.LLMPipeline(output, "CPU", ATTENTION_BACKEND="SDPA", INFERENCE_PRECISION_HINT="f32")
    max_new_tokens = 12
    for prompt in ([0, 40, 51, 300, 77], [0, 120, 9]):
        input_ids = torch.tensor([prompt])
        with torch.no_grad():
            expected = reference.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                min_new_tokens=max_new_tokens,
            )[0, len(prompt) :].tolist()
        result = pipe.generate(
            ov_genai.TokenizedInputs(ov.Tensor(input_ids.numpy()), ov.Tensor(torch.ones_like(input_ids).numpy())),
            ov_genai.GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, ignore_eos=True),
        )
        assert list(result.tokens[0]) == expected
