# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of Mamba-3 SISO language models (state-spaces/mamba3-siso-1.5b) with transformers' Mamba3ForCausalLM.

The model is the transformers implementation of Mamba-3 (huggingface/transformers#50926, not released yet: genai-cli
provides it with a uv overlay). The exporter

* loads ``mamba_ssm`` checkpoints (config.json without ``model_type``, recognized by ``ssm_cfg.layer == "Mamba3"``)
  through the conversion of that pull request (``convert_config`` and the ``mamba3`` weight renames), as well as
  checkpoints already converted to transformers (``model_type: mamba3``),
* converts it to ``openvino_model.xml``, a stateful decoder with the ``input_ids``, ``attention_mask`` and ``beam_idx``
  inputs of OpenVINO GenAI's LLMPipeline (no ``position_ids``: the model has no positional embeddings). The four
  recurrent states of every layer are the model states; OpenVINO GenAI recognizes them as linear attention states
  (``ov::genai::utils::get_cache_types``), so it re-runs the prompt instead of trimming them,
* runs the selective scan of every layer as one OpenVINO ``SelectiveSSM`` operation (see the SelectiveSSM section below),
* converts the tokenizer named by the model card (meta-llama/Llama-3.1-8B, a gated repository) unless --tokenizer
  gives another one or the checkpoint directory holds tokenizer files.
"""

import functools
import gc
import glob
import importlib.util
import json
import logging
import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import openvino as ov

from openvino_genai._cli.exporters.base import NativeExporter, register_exporter
from openvino_genai._cli.exporters.common import (
    convert_exported_program,
    convert_tokenizer,
    copy_model_files,
    make_stateful,
    resolve_compression,
    resolve_model_dir,
    save_submodel,
    torch_export,
    weight_compression_config_from_args,
)

logger = logging.getLogger(__name__)

# The state-spaces Mamba-3 checkpoints are trained with the Llama 3.1 tokenizer (see their model cards).
DEFAULT_TOKENIZER = "meta-llama/Llama-3.1-8B"
_DEFAULT_TOKENIZER_VOCAB_SIZE = 128256

# The recurrent states of a Mamba-3 mixer, in the order of transformers' cache (state_idx 0..3).
STATE_NAMES = ("angle", "ssm", "k", "v")

_MODEL_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin", "*.model", "*.txt", "*.tiktoken"]
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


# ---- The Mamba-3 SISO scan as OpenVINO's SelectiveSSM operation ----
#
# OpenVINO runs the selective state-space recurrence of Mamba-2 as one operation, ``ov::op::internal::SelectiveSSM``
# (CPU and GPU kernels):
#
#     state_t = state_{t-1} * exp(A * dt_t) + (dt_t * B_t) (x) x_t,      y_t = sum_n state_t * C_t
#
# with ``A`` [num_heads] constant over time. Mamba-3 differs in three ways, all mapped onto that form exactly:
#
# * the decay ``exp(ADT_t)`` is data-dependent: ``A = -1`` and ``dt_t = -ADT_t`` (positive, ``ADT = A_t * DT_t``),
# * the trapezoidal discretization adds the previous token's ``k_{t-1} v_{t-1}`` to every step:
#
#       h_t = alpha_t h_{t-1} + alpha_t (1 - trap_t) DT_t k_{t-1} v_{t-1}^T + gamma_t k_t v_t^T,   gamma_t = trap_t DT_t
#
#   With ``z_t = h_t - gamma_t k_t v_t^T`` the recurrence is ``z_t = alpha_t z_{t-1} + alpha_t w_{t-1} k_{t-1} v_{t-1}^T``
#   where ``w_{t-1} = gamma_{t-1} + (1 - trap_t) DT_t``: a rank-1 update by the previous token's key and value, i.e.
#   SelectiveSSM with ``B_t = sqrt(r_t) k_{t-1}``, ``x_t = sqrt(r_t) v_{t-1}``, ``r_t = alpha_t w_{t-1} / dt_t``
#   (the square root keeps both factors in a moderate range). The cached ``ssm`` state is ``h``: it initializes ``z``
#   (``gamma_{-1} = 0``), and ``h_T = z_T + gamma_T k_T v_T^T``. The output adds ``gamma_t (q_t . k_t) v_t``.
# * B and C get a data-dependent rotary embedding, applied before the operation (B, C per head: num_groups = num_heads).
#
# SelectiveSSM is not part of a public opset: the exported IR holds it as ``<layer type="SelectiveSSM"
# version="extension">``, which ``ov::Core`` reads once ``ov::OpExtension<ov::op::internal::SelectiveSSM>`` is
# registered (OpenVINO GenAI does; with plain OpenVINO, ``core.add_extension(<OpenVINO CPU plugin library>)``).

OP_NAME = "genai_cli::selective_ssm"
OV_TYPE_NAME = "SelectiveSSM"


@functools.cache
def _register_torch_op():
    """``genai_cli::selective_ssm``: a torch operation with SelectiveSSM semantics that torch.export keeps whole."""
    import torch

    @torch.library.custom_op(OP_NAME, mutates_args=())
    def selective_ssm(
        A: torch.Tensor, dt: torch.Tensor, B: torch.Tensor, x: torch.Tensor, C: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Reference recurrence, used when the patched model runs eagerly (the export only traces the fake below).
        heads_per_group = x.shape[2] // B.shape[2]
        B, C = B.repeat_interleave(heads_per_group, dim=2), C.repeat_interleave(heads_per_group, dim=2)
        decay = torch.exp(A * dt)[..., None, None]
        dtB = dt[..., None] * B
        outputs = []
        for t in range(x.shape[1]):
            state = state * decay[:, t] + dtB[:, t, :, None, :] * x[:, t, :, :, None]
            outputs.append((state * C[:, t, :, None, :]).sum(-1))
        return torch.stack(outputs, dim=1) if outputs else x.clone(), state.clone()

    @selective_ssm.register_fake
    def _(A, dt, B, x, C, state):
        return torch.empty_like(x), torch.empty_like(state)

    return selective_ssm


def selective_ssm(A, dt, B, x, C, state):
    return _register_torch_op()(A, dt, B, x, C, state)


class SelectiveSSM(ov.Op):
    """Python stand-in of ``ov::op::internal::SelectiveSSM``: serialized under the same type name and version
    ("extension"), so reading the IR back with the extension registered creates the OpenVINO operation."""

    def __init__(self, inputs=None):
        super().__init__(self, inputs)
        if inputs is not None:
            self.constructor_validate_and_infer_types()

    def get_type_info(self):  # the type info of the C++ operation
        return ov.DiscreteTypeInfo(OV_TYPE_NAME, "extension")

    def validate_and_infer_types(self):
        self.set_output_type(0, self.get_input_element_type(3), self.get_input_partial_shape(3))
        self.set_output_type(1, self.get_input_element_type(5), self.get_input_partial_shape(5))

    def clone_with_new_inputs(self, new_inputs):
        return SelectiveSSM(new_inputs)

    def visit_attributes(self, visitor):
        return True


def conversion_extensions() -> list:
    """The ConversionExtension of ov.convert_model that turns ``genai_cli::selective_ssm`` into SelectiveSSM."""
    from openvino.frontend.pytorch import ConversionExtension

    def convert(context):
        node = SelectiveSSM([context.get_input(i) for i in range(6)])
        return list(node.outputs())

    return [ConversionExtension(f"{OP_NAME.replace('::', '.')}.default", convert)]


@functools.cache
def _cpu_plugin_library() -> str | None:
    libs = glob.glob(os.path.join(os.path.dirname(ov.__file__), "libs", "*openvino_intel_cpu_plugin*"))
    return libs[0] if libs else None


def core_with_selective_ssm() -> ov.Core:
    """An ov.Core that reads IRs with SelectiveSSM layers: the OpenVINO CPU plugin library registers the operation."""
    core = ov.Core()
    library = _cpu_plugin_library()
    if library is None:
        raise RuntimeError("Reading SelectiveSSM layers needs the OpenVINO CPU plugin library, which is not installed")
    core.add_extension(library)
    return core


def read_model(path: Path) -> ov.Model:
    return core_with_selective_ssm().read_model(path)


def mamba3_scan(
    Q,
    K,
    V,
    ADT,
    DT,
    Trap,
    Q_bias,
    K_bias,
    Angles,
    D=None,
    Z=None,
    Input_States=None,
    chunk_size: int = 64,
    return_final_states: bool = False,
    **kwargs,
):
    """Drop-in replacement of transformers' ``mamba3_siso_combined`` (same arguments) computing the scan with
    ``genai_cli::selective_ssm``. Shapes: Q/K ``(b, l, g, n)``, V/Z ``(b, l, h, p)``, ADT/DT/Trap ``(b, h, l)``,
    Angles ``(b, l, h, a)``; states ``(angle (b, h, a), ssm (b, h, p, n), k (b, h, n), v (b, h, p))``."""
    import torch
    import torch.nn.functional as F
    from transformers.models.mamba3.modeling_mamba3 import apply_rotary_pairs

    batch_size, seq_len, num_heads, head_dim = V.shape
    group_size = num_heads // Q.shape[2]
    q = Q.float().repeat_interleave(group_size, dim=2) + Q_bias.float()
    k = K.float().repeat_interleave(group_size, dim=2) + K_bias.float()
    v = V.float()
    adt, dt, trap = ADT.float().transpose(1, 2), DT.float().transpose(1, 2), torch.sigmoid(Trap.float()).transpose(1, 2)

    if Input_States is None:
        angle_state = q.new_zeros(batch_size, num_heads, Angles.shape[-1])
        ssm_state = q.new_zeros(batch_size, num_heads, head_dim, q.shape[-1])
        k_state = q.new_zeros(batch_size, num_heads, q.shape[-1])
        v_state = q.new_zeros(batch_size, num_heads, head_dim)
    else:
        angle_state, ssm_state, k_state, v_state = (state.float() for state in Input_States)

    # Data-dependent rotary: angles accumulate `tanh(angle) * pi * dt` over time
    angles = torch.tanh(Angles.float()) * math.pi * dt[..., None]
    angles = torch.remainder(angles.cumsum(dim=1) + angle_state[:, None], 2 * math.pi)
    cos, sin = angles.cos(), angles.sin()
    q, k = apply_rotary_pairs(q, cos, sin), apply_rotary_pairs(k, cos, sin)

    gamma = trap * dt

    def previous(tensor, first):
        # The previous token's values: `first` then tensor[:, :-1] (sliced from length + 1, which torch.export keeps
        # dynamic for any length).
        return torch.cat([first[:, None], tensor], dim=1)[:, :seq_len]

    # w_{t-1} = gamma_{t-1} + (1 - trap_t) dt_t, gamma_{-1} = 0: the previous call's gamma is in the cached ssm state
    w_prev = previous(gamma, torch.zeros_like(gamma[:, 0])) + (1 - trap) * dt
    k_prev, v_prev = previous(k, k_state), previous(v, v_state)
    # SelectiveSSM time step: dt > 0 (the decay rate A_t <= -A_floor < 0 and DT = softplus(.) > 0); clamped so the
    # division stays finite if softplus underflows.
    ssm_dt = (-adt).clamp_min(1e-30)
    scale = torch.sqrt(torch.exp(adt) * w_prev / ssm_dt)[..., None]
    minus_one = -torch.ones(num_heads, dtype=q.dtype, device=q.device)
    out, z_state = selective_ssm(minus_one, ssm_dt, k_prev * scale, v_prev * scale, q, ssm_state)

    out = out + (gamma * (q * k).sum(-1))[..., None] * v
    if D is not None:
        out = out + D.float()[:, None] * v
    if Z is not None:
        out = out * F.silu(Z.float())
    out = out.to(V.dtype)

    if return_final_states:
        k_last, v_last = k[:, -1], v[:, -1]
        ssm_state = z_state + gamma[:, -1, :, None, None] * v_last[..., None] * k_last[..., None, :]
        return out, angles[:, -1], ssm_state, k_last, v_last
    return out


def _has_tokenizer(directory: Path) -> bool:
    return (directory / "tokenizer.json").is_file() or (directory / "tokenizer_config.json").is_file()


def is_mamba_ssm_config(config: dict) -> bool:
    """Whether config.json is a ``mamba_ssm`` MambaConfig of a Mamba-3 model (no transformers ``model_type``)."""
    return isinstance(config.get("ssm_cfg"), dict) and config["ssm_cfg"].get("layer") == "Mamba3"


def load_config(config: dict):
    """The transformers Mamba3Config of a ``mamba_ssm`` or transformers config.json."""
    from transformers import Mamba3Config

    if not is_mamba_ssm_config(config):
        return Mamba3Config.from_dict(config)
    # Rejects MIMO checkpoints and the ones with attention layers or an output projection norm.
    from transformers.models.mamba3.convert_mamba3_ssm_checkpoint_to_pytorch import convert_config

    return convert_config(config)


def load_model(model_dir: Path, config: dict, variant: str | None = None):
    """The checkpoint as a float32 transformers Mamba3ForCausalLM (mamba_ssm weights are renamed while loading)."""
    import torch
    from transformers import Mamba3ForCausalLM

    model, info = Mamba3ForCausalLM.from_pretrained(
        model_dir, config=load_config(config), dtype=torch.float32, variant=variant, output_loading_info=True
    )
    if info["missing_keys"] or info["unexpected_keys"]:
        raise ValueError(
            f"The checkpoint does not match Mamba3ForCausalLM: missing {info['missing_keys']}, "
            f"unexpected {info['unexpected_keys']}"
        )
    return model.eval()


class _StateCache:
    """The two methods of transformers' cache that Mamba3Mixer uses, over flat state tensors."""

    def __init__(self, states, num_layers: int):
        self.states = [list(states[layer * 4 : (layer + 1) * 4]) for layer in range(num_layers)]

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
        return self.states[layer_idx][state_idx]

    def update_recurrent_state(self, recurrent_states, layer_idx: int, state_idx: int = 0, **kwargs):
        self.states[layer_idx][state_idx] = recurrent_states
        return recurrent_states

    def flat(self) -> list:
        return [state for layer in self.states for state in layer]


@contextmanager
def selective_ssm_scan():
    """Runs the Mamba-3 scans of transformers' modeling code with OpenVINO's SelectiveSSM operation."""
    from transformers.models.mamba3 import modeling_mamba3

    original = modeling_mamba3.mamba3_siso_combined
    modeling_mamba3.mamba3_siso_combined = mamba3_scan
    try:
        yield
    finally:
        modeling_mamba3.mamba3_siso_combined = original


def _build_export_module():
    import torch

    class LanguageModel(torch.nn.Module):
        """input_ids, attention_mask (past and new tokens) and the flat states of all layers -> logits, new states.

        Runs the blocks of Mamba3ForCausalLM with the states as plain tensors, which torch.export takes as inputs."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, past_states):
            backbone = self.model.backbone
            hidden_states = backbone.embeddings(input_ids)
            # The mask covers the past tokens too: the new ones are its last columns. Padded tokens are zeroed out.
            mask = attention_mask[:, -input_ids.shape[1] :].to(hidden_states.dtype)
            cache = _StateCache(past_states, len(backbone.layers))
            for block in backbone.layers:
                hidden_states = block(hidden_states, cache=cache, attention_mask=mask)
            hidden_states = backbone.norm_f(hidden_states)
            logits = self.model.lm_head(hidden_states.to(self.model.lm_head.weight.dtype)).float()
            return (logits, *cache.flat())

    return LanguageModel


def zero_states(config, batch_size: int) -> list:
    """The initial (all-zeros) states of every layer, in STATE_NAMES order."""
    import torch

    num_angles = int(config.state_size * config.rope_fraction) // 2
    shapes = (
        (config.num_heads, num_angles),
        (config.num_heads, config.head_dim, config.state_size),
        (config.num_heads, config.state_size),
        (config.num_heads, config.head_dim),
    )
    return [torch.zeros(batch_size, *shape) for _ in range(config.num_hidden_layers) for shape in shapes]


def _state_names(num_layers: int) -> list[str]:
    return [f"{layer}.{name}" for layer in range(num_layers) for name in STATE_NAMES]


def convert_language_model(model) -> ov.Model:
    """The stateful OpenVINO model of ``model``: inputs input_ids, attention_mask, beam_idx; output logits."""
    import torch
    from torch.export import Dim

    LanguageModel = _build_export_module()
    dynamic = Dim.DYNAMIC
    config = model.config
    batch, seq_len, past_len = 2, 5, 4  # attention_mask covers past + new tokens
    states = zero_states(config, batch)
    with selective_ssm_scan():
        ep = torch_export(
            LanguageModel(model),
            args=(
                torch.randint(0, config.vocab_size, (batch, seq_len)),
                torch.ones(batch, past_len + seq_len, dtype=torch.int64),
                states,
            ),
            dynamic_shapes={
                "input_ids": {0: dynamic, 1: dynamic},
                "attention_mask": {0: dynamic, 1: dynamic},
                "past_states": [{0: dynamic}] * len(states),
            },
        )
    state_names = _state_names(config.num_hidden_layers)
    ov_model = convert_exported_program(
        ep,
        ["input_ids", "attention_mask"] + [f"past_key_values.{name}" for name in state_names],
        ["logits"] + [f"present.{name}" for name in state_names],
        extensions=conversion_extensions(),
    )
    del ep
    make_stateful(ov_model)
    return ov_model


@register_exporter
class Mamba3Exporter(NativeExporter):
    MODEL_TYPE = "mamba3"
    TASKS = ("text-generation-with-past",)
    # Mamba3ForCausalLM is added by huggingface/transformers#50926 (not merged yet): the overlay installs that pull
    # request (its version is 5.24.0.dev0). Replace with the released version once it is merged.
    TRANSFORMERS_VERSION = "5.24.0.dev0"
    TRANSFORMERS_REQUIREMENT = (
        "transformers @ git+https://github.com/huggingface/transformers.git@a0612bd38907df9d9dc38795112fdc44e5c683ac"
    )
    SUPPORTS_TOKENIZER_OPTION = True

    @classmethod
    def transformers_satisfied(cls) -> bool:
        # Any transformers with the Mamba-3 implementation (the pull request, or a release that includes it).
        try:
            return importlib.util.find_spec("transformers.models.mamba3") is not None
        except ModuleNotFoundError:
            return False

    @classmethod
    def matches_config(cls, config: dict) -> bool:
        return is_mamba_ssm_config(config)

    def _resolve_tokenizer_dir(self, model_dir: Path, config: dict) -> Path:
        args = self.args
        if args.tokenizer is not None:
            return resolve_model_dir(args.tokenizer, args.cache_dir, ["*.json", "*.model", "*.txt", "*.tiktoken"])
        if _has_tokenizer(model_dir):
            return model_dir
        if config.get("vocab_size") != _DEFAULT_TOKENIZER_VOCAB_SIZE:
            raise ValueError(
                f"{args.model} has no tokenizer files and its vocabulary ({config.get('vocab_size')} tokens) does not "
                f"match the default {DEFAULT_TOKENIZER} tokenizer. Please pass the tokenizer with --tokenizer."
            )
        logger.info(
            f"{args.model} has no tokenizer, converting the {DEFAULT_TOKENIZER} tokenizer named by its model card"
        )
        from huggingface_hub.errors import GatedRepoError

        try:
            return resolve_model_dir(DEFAULT_TOKENIZER, args.cache_dir, [*_TOKENIZER_FILES])
        except GatedRepoError as error:
            raise RuntimeError(
                f"{DEFAULT_TOKENIZER} is a gated repository: accept its license on huggingface.co and log in with "
                "`hf auth login`, or pass a local copy of the tokenizer with --tokenizer."
            ) from error

    def _save_tokenizer(self, tokenizer_dir: Path, model_dir: Path, output: Path) -> None:
        from transformers import AutoTokenizer

        convert_tokenizer(tokenizer_dir, output)
        # The Hugging Face tokenizer files next to the IRs, as optimum-intel exports them (e.g. for
        # who_what_benchmark), copied as is.
        for name in _TOKENIZER_FILES:
            src, dst = tokenizer_dir / name, output / name
            if src.is_file() and not (dst.exists() and dst.samefile(src)):
                dst.unlink(missing_ok=True)  # Hub cache files are read-only: replace files of a previous export
                shutil.copyfile(src, dst)
        if (model_dir / "generation_config.json").is_file():
            return  # the checkpoint's own, copied by copy_model_files
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        # The generation config of the model: greedy by default (the sampling defaults of a tokenizer repository such
        # as meta-llama/Llama-3.1-8B belong to that model).
        generation_config = {"bos_token_id": tokenizer.bos_token_id, "eos_token_id": tokenizer.eos_token_id}
        if tokenizer.pad_token_id is not None:
            generation_config["pad_token_id"] = tokenizer.pad_token_id
        (output / "generation_config.json").write_text(json.dumps(generation_config, indent=2) + "\n", encoding="utf-8")

    def export(self) -> None:
        args = self.args
        model_dir = resolve_model_dir(args.model, args.cache_dir, _MODEL_ALLOW_PATTERNS)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        # Fail on an unsupported config and on a missing / gated tokenizer before the (long) model conversion.
        load_config(config)
        tokenizer_dir = None if args.disable_convert_tokenizer else self._resolve_tokenizer_dir(model_dir, config)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading {args.model}")
        model = load_model(model_dir, config, args.variant)
        hf_config = model.config
        logger.info("Exporting the language model")
        ov_model = convert_language_model(model)
        del model
        gc.collect()

        # As in optimum.exporters.openvino.__main__._main_quantize, the model is compressed in a second pass: the
        # converted floating-point model is saved and read back, so its weights are memory-mapped from disk instead of
        # staying in process memory next to the compressed weights. Reading it back creates the SelectiveSSM
        # operations of OpenVINO in place of their Python stand-ins.
        model_path = output / "openvino_model.xml"
        with tempfile.TemporaryDirectory(dir=output, prefix=".genai_cli_") as tmp_dir:
            tmp_path = Path(tmp_dir) / model_path.name
            ov.save_model(ov_model, tmp_path, compress_to_fp16=False)
            del ov_model
            gc.collect()
            ov_model = read_model(tmp_path)
            compression = resolve_compression(ov_model, args.weight_format, weight_compression_config_from_args(args))
            save_submodel(ov_model, model_path, args.weight_format, compression)
            del ov_model
        gc.collect()

        copy_model_files(model_dir, output)
        # The transformers config of the model (a mamba_ssm config.json is converted).
        hf_config.save_pretrained(output)
        if tokenizer_dir is not None:
            self._save_tokenizer(tokenizer_dir, model_dir, output)
        logger.info(f"Model exported to {output}")
