# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests of the native Mamba-3 exporter of genai-cli (openvino_genai._cli.exporters.mamba3).

The chunked PyTorch implementation that is exported is compared to the step-by-step reference recurrence of the
``mamba_ssm`` tests, on tiny random checkpoints (no download, CPU only).
"""

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from openvino_genai._cli import main as cli_main
from openvino_genai._cli import optimum_fallback
from openvino_genai._cli.exporters.mamba3.export import Mamba3Exporter
from openvino_genai._cli.exporters.mamba3.modeling import Mamba3Config, Mamba3LMHeadModel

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


def reference_mixer(mixer, u, states):
    """``mamba_ssm.modules.mamba3.Mamba3.forward`` (SISO) with the scan of mamba3_siso_step_ref."""
    c = mixer.config
    z, x, B, C, dd_dt, dd_A, trap, angles = torch.split(mixer.in_proj(u), mixer.split_sizes, dim=-1)
    z = z.unflatten(-1, (c.nheads, c.headdim))
    x = x.unflatten(-1, (c.nheads, c.headdim))
    B = mixer.B_norm(B.unflatten(-1, (c.ngroups, c.d_state))).repeat_interleave(c.nheads // c.ngroups, dim=2)
    C = mixer.C_norm(C.unflatten(-1, (c.ngroups, c.d_state))).repeat_interleave(c.nheads // c.ngroups, dim=2)
    neg, pos = dd_A.clamp_max(0), dd_A.clamp_min(0)
    A = torch.clamp(-(pos + torch.reciprocal(1 - neg)), max=-c.A_floor)  # -heavy_tail_activation
    DT = F.softplus(dd_dt + mixer.dt_bias)
    ADT = (A * DT).transpose(1, 2)
    angles = angles.unsqueeze(-2).expand(-1, -1, c.nheads, -1)
    y, new_states = mamba3_siso_step_ref(
        C,
        B,
        x,
        ADT,
        DT.transpose(1, 2),
        trap.transpose(1, 2),
        mixer.C_bias.squeeze(1),
        mixer.B_bias.squeeze(1),
        angles,
        mixer.D,
        z,
        states,
    )
    return mixer.out_proj(y.flatten(-2)), new_states


def tiny_model(seed: int = 0, **ssm_cfg) -> Mamba3LMHeadModel:
    config = dict(TINY_CONFIG, ssm_cfg=dict(TINY_CONFIG["ssm_cfg"], **ssm_cfg))
    torch.manual_seed(seed)
    model = Mamba3LMHeadModel(Mamba3Config.from_dict(config)).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("norm.weight", "norm2.weight", "norm_f.weight")):
                parameter.uniform_(0.5, 1.5)
            elif name.endswith("dt_bias"):
                parameter.uniform_(-4.0, 0.0)  # dt in ~[0.02, 0.7]
            else:
                parameter.normal_(0.0, 0.3)
    return model


def random_states(model: Mamba3LMHeadModel, batch: int) -> list[torch.Tensor]:
    states = []
    for state in model.zero_states(batch):
        states.append(torch.randn_like(state) * 0.5)
    for i in range(0, len(states), 4):
        states[i] = torch.rand_like(states[i]) * 2 * math.pi  # angles are kept in [0, 2*pi)
    return states


@pytest.mark.parametrize("seq_len", [1, 5, 8, 21])
@pytest.mark.parametrize("initial_states", ["zero", "random"])
@pytest.mark.parametrize("ngroups", [1, 4])
def test_mixer_matches_step_reference(seq_len, initial_states, ngroups):
    model = tiny_model(ngroups=ngroups)
    mixer = model.backbone.layers[0].mixer
    batch = 2
    u = torch.randn(batch, seq_len, model.config.d_model)
    states = model.zero_states(batch) if initial_states == "zero" else random_states(model, batch)

    with torch.no_grad():
        out, new_states = mixer(u, torch.ones(batch, seq_len), *states[:4])
        ref_out, ref_states = reference_mixer(mixer, u, tuple(states[:4]))

    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)
    for name, state, ref_state in zip(("angle", "ssm", "k", "v"), new_states, ref_states):
        torch.testing.assert_close(state, ref_state, rtol=1e-4, atol=1e-4, msg=f"{name} state differs")


def test_prefill_then_decode_matches_one_prefill():
    model = tiny_model()
    input_ids = torch.randint(0, model.config.vocab_size, (2, 19))
    with torch.no_grad():
        logits, states = model(input_ids, torch.ones_like(input_ids), model.zero_states(2))
        # The prompt in two parts, then token by token, with the attention mask covering the history.
        step_logits, step_states = model(input_ids[:, :11], torch.ones(2, 11), model.zero_states(2))
        all_logits = [step_logits]
        for i in range(11, 19):
            step_logits, step_states = model(input_ids[:, i : i + 1], torch.ones(2, i + 1), step_states)
            all_logits.append(step_logits)

    torch.testing.assert_close(torch.cat(all_logits, dim=1), logits, rtol=1e-4, atol=1e-4)
    for state, step_state in zip(states, step_states):
        # The SSM states of the random model reach |50|, the fp32 summation order differs by ~1e-3 (1e-12 in fp64).
        torch.testing.assert_close(step_state, state, rtol=1e-3, atol=1e-3)


def test_left_padding_is_skipped():
    model = tiny_model()
    long_ids = torch.randint(0, model.config.vocab_size, (1, 13))
    short_ids = torch.randint(0, model.config.vocab_size, (1, 6))
    padded = torch.cat([long_ids, F.pad(short_ids, (7, 0), value=0)])
    mask = torch.ones_like(padded)
    mask[1, :7] = 0
    with torch.no_grad():
        logits, states = model(padded, mask, model.zero_states(2))
        short_logits, short_states = model(short_ids, torch.ones_like(short_ids), model.zero_states(1))
        # A generation step after the padded prompt continues the unpadded sequence.
        next_ids = torch.randint(0, model.config.vocab_size, (2, 1))
        next_logits, _ = model(next_ids, torch.cat([mask, torch.ones(2, 1)], dim=1), states)
        short_next_logits, _ = model(next_ids[1:], torch.ones(1, 7), short_states)

    torch.testing.assert_close(logits[1, 7:], short_logits[0], rtol=1e-4, atol=1e-4)
    for state, short_state in zip(states, short_states):
        torch.testing.assert_close(state[1:], short_state, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(next_logits[1:], short_next_logits, rtol=1e-4, atol=1e-4)


def test_unsupported_configs_are_rejected():
    for ssm_cfg, message in [
        ({"layer": "Mamba2"}, "only Mamba3"),
        ({"is_mimo": True}, "only SISO"),
        ({"is_outproj_norm": True}, "is_outproj_norm"),
    ]:
        with pytest.raises(ValueError, match=message):
            Mamba3Config.from_dict(dict(TINY_CONFIG, ssm_cfg=dict(TINY_CONFIG["ssm_cfg"], **ssm_cfg)))
    with pytest.raises(ValueError, match="attention layers"):
        Mamba3Config.from_dict(dict(TINY_CONFIG, attn_layer_idx=[1]))


# genai-cli: detection, --tokenizer and an end-to-end export.

# A vocabulary large enough for a byte-level BPE tokenizer (256 byte tokens + merges + special tokens).
E2E_VOCAB_SIZE = 320


def _write_checkpoint(model_dir: Path, model: Mamba3LMHeadModel, config: dict) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(config))
    # mamba_ssm saves bf16 weights, the tied head included.
    torch.save(
        {name: tensor.to(torch.bfloat16) for name, tensor in model.state_dict().items()},
        model_dir / "pytorch_model.bin",
    )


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
    _write_checkpoint(tmp_path / "mamba3", tiny_model(), TINY_CONFIG)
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
    _write_checkpoint(model_dir, tiny_model(), TINY_CONFIG)
    args = cli_main._build_parser().parse_args(["export", "-m", str(model_dir), str(tmp_path / "out")])
    with pytest.raises(ValueError, match="Please pass the tokenizer with --tokenizer"):
        Mamba3Exporter(args).export()


def test_export_generates_like_the_pytorch_model(tmp_path):
    import openvino as ov
    import openvino_genai as ov_genai

    config = dict(TINY_CONFIG, vocab_size=E2E_VOCAB_SIZE)
    model = tiny_model()
    # The tiny model with the vocabulary of the test tokenizer.
    torch.manual_seed(1)
    with torch.no_grad():
        model.backbone.embedding = torch.nn.Embedding(E2E_VOCAB_SIZE, config["d_model"])
        model.backbone.embedding.weight.normal_(0.0, 0.3)
        model.lm_head = torch.nn.Linear(config["d_model"], E2E_VOCAB_SIZE, bias=False)
        model.lm_head.weight = model.backbone.embedding.weight
    model.config = Mamba3Config.from_dict(config)
    model_dir, tokenizer_dir, output = tmp_path / "checkpoint", tmp_path / "tokenizer", tmp_path / "ov"
    _write_checkpoint(model_dir, model, config)
    _write_tokenizer(tokenizer_dir)

    assert cli_main.main(["export", "-m", str(model_dir), "--tokenizer", str(tokenizer_dir), str(output)]) == 0

    ov_model = ov.Core().read_model(output / "openvino_model.xml")
    assert sorted(port.get_any_name() for port in ov_model.inputs) == ["attention_mask", "beam_idx", "input_ids"]
    assert len(ov_model.get_sinks()) == 4 * config["n_layer"]  # the recurrent states, no KV cache
    assert json.loads((output / "generation_config.json").read_text()) == {"bos_token_id": 0, "eos_token_id": 1}
    assert {"tokenizer.json", "openvino_tokenizer.xml", "openvino_detokenizer.xml", "config.json"} <= {
        path.name for path in output.iterdir()
    }

    # The weights are bf16 in the checkpoint: compare with the model the exporter loads.
    from openvino_genai._cli.exporters.mamba3.export import load_model

    reference = load_model(model_dir)
    pipe = ov_genai.LLMPipeline(output, "CPU", ATTENTION_BACKEND="SDPA", INFERENCE_PRECISION_HINT="f32")
    max_new_tokens = 12
    prompts = [[0, 40, 51, 300, 77], [0, 120, 9]]
    for prompt in prompts:
        input_ids = torch.tensor([prompt])
        expected = []
        with torch.no_grad():
            logits, states = reference(input_ids, torch.ones_like(input_ids), reference.zero_states(1))
            for _ in range(max_new_tokens):
                expected.append(int(logits[0, -1].argmax()))
                logits, states = reference(torch.tensor([expected[-1:]]), torch.ones(1, 1), states)
        result = pipe.generate(
            ov_genai.TokenizedInputs(ov.Tensor(input_ids.numpy()), ov.Tensor(torch.ones_like(input_ids).numpy())),
            ov_genai.GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, ignore_eos=True),
        )
        assert list(result.tokens[0]) == expected
