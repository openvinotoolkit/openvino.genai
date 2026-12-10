# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native export of Mamba-3 SISO language models saved by ``mamba_ssm`` (state-spaces/mamba3-siso-1.5b).

These checkpoints are not transformers models: their config.json is a ``mamba_ssm`` ``MambaConfig`` without
``model_type``, the reference modeling code only runs CUDA kernels, and the repositories hold no tokenizer. The
exporter

* recognizes the checkpoint by ``ssm_cfg.layer == "Mamba3"``,
* converts the pure PyTorch implementation of modeling.py to ``openvino_model.xml``, a stateful decoder with the
  ``input_ids``, ``attention_mask`` and ``beam_idx`` inputs of OpenVINO GenAI's LLMPipeline (no ``position_ids``: the
  model has no positional embeddings). The four recurrent states of every layer are the model states; OpenVINO GenAI
  recognizes them as linear attention states (``ov::genai::utils::get_cache_types``), so it re-runs the prompt
  instead of trimming them,
* converts the tokenizer named by the model card (meta-llama/Llama-3.1-8B, a gated repository) unless --tokenizer
  gives another one or the checkpoint directory holds tokenizer files.
"""

import gc
import json
import logging
import shutil
import tempfile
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
from openvino_genai._cli.exporters.mamba3.modeling import STATE_NAMES, Mamba3Config, Mamba3LMHeadModel

logger = logging.getLogger(__name__)

# The state-spaces Mamba-3 checkpoints are trained with the Llama 3.1 tokenizer (see their model cards).
DEFAULT_TOKENIZER = "meta-llama/Llama-3.1-8B"
_DEFAULT_TOKENIZER_VOCAB_SIZE = 128256

_MODEL_ALLOW_PATTERNS = ["*.json", "*.safetensors", "pytorch_model*.bin"]
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def _has_tokenizer(directory: Path) -> bool:
    return (directory / "tokenizer.json").is_file() or (directory / "tokenizer_config.json").is_file()


def _load_state_dict(model_dir: Path, variant: str | None) -> dict:
    import torch

    suffix = f".{variant}" if variant else ""
    safetensors_path = model_dir / f"model{suffix}.safetensors"
    if safetensors_path.is_file():
        from safetensors.torch import load_file

        return load_file(safetensors_path)
    bin_path = model_dir / f"pytorch_model{suffix}.bin"
    if bin_path.is_file():
        return torch.load(bin_path, map_location="cpu", weights_only=True, mmap=True)
    raise FileNotFoundError(f"No model{suffix}.safetensors or pytorch_model{suffix}.bin in {model_dir}")


def load_model(model_dir: Path, variant: str | None = None) -> Mamba3LMHeadModel:
    """The checkpoint as a float32 Mamba3LMHeadModel (the parameter names match the mamba_ssm state dict)."""
    import torch

    config = Mamba3Config.from_dict(json.loads((model_dir / "config.json").read_text(encoding="utf-8")))
    with torch.device("meta"):
        model = Mamba3LMHeadModel(config)
    state_dict = _load_state_dict(model_dir, variant)
    if config.tie_embeddings:
        # MambaLMHeadModel saves the tied head as well: load the embedding only and tie again after assign=True.
        state_dict.pop("lm_head.weight", None)
        model.load_state_dict(state_dict, strict=False, assign=True)
        model.lm_head.weight = model.backbone.embedding.weight
        missing = [name for name, p in model.named_parameters(remove_duplicate=False) if p.is_meta]
        if missing:
            raise ValueError(f"The checkpoint misses parameters: {missing}")
    else:
        model.load_state_dict(state_dict, strict=True, assign=True)
    return model.float().eval()


def _build_export_module():
    import torch

    class LanguageModel(torch.nn.Module):
        """Flat inputs / outputs for torch.export: the states of all layers come as one list."""

        def __init__(self, model: Mamba3LMHeadModel):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, past_states):
            logits, states = self.model(input_ids, attention_mask, past_states)
            return (logits, *states)

    return LanguageModel


def _state_names(num_layers: int) -> list[str]:
    return [f"{layer}.{name}" for layer in range(num_layers) for name in STATE_NAMES]


def convert_language_model(model: Mamba3LMHeadModel) -> ov.Model:
    """The stateful OpenVINO model of ``model``: inputs input_ids, attention_mask, beam_idx; output logits."""
    import torch
    from torch.export import Dim

    LanguageModel = _build_export_module()
    dynamic = Dim.DYNAMIC
    # A sequence that is not a multiple of the chunk size, after a history (attention_mask covers past + new tokens).
    batch, seq_len, past_len = 2, model.config.chunk_size + 3, 4
    states = model.zero_states(batch)
    ep = torch_export(
        LanguageModel(model),
        args=(
            torch.randint(0, model.config.vocab_size, (batch, seq_len)),
            torch.ones(batch, past_len + seq_len, dtype=torch.int64),
            states,
        ),
        dynamic_shapes={
            "input_ids": {0: dynamic, 1: dynamic},
            "attention_mask": {0: dynamic, 1: dynamic},
            "past_states": [{0: dynamic}] * len(states),
        },
    )
    state_names = _state_names(model.config.n_layer)
    ov_model = convert_exported_program(
        ep,
        ["input_ids", "attention_mask"] + [f"past_key_values.{name}" for name in state_names],
        ["logits"] + [f"present.{name}" for name in state_names],
    )
    del ep
    make_stateful(ov_model)
    return ov_model


@register_exporter
class Mamba3Exporter(NativeExporter):
    MODEL_TYPE = "mamba3"
    TASKS = ("text-generation-with-past",)
    # Only the tokenizer is loaded with transformers.
    TRANSFORMERS_VERSION = "5.5.4"
    SUPPORTS_TOKENIZER_OPTION = True

    @classmethod
    def matches_config(cls, config: dict) -> bool:
        return isinstance(config.get("ssm_cfg"), dict) and config["ssm_cfg"].get("layer") == "Mamba3"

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
        # Fail on a missing / gated tokenizer before the (long) model conversion.
        tokenizer_dir = None if args.disable_convert_tokenizer else self._resolve_tokenizer_dir(model_dir, config)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading {args.model}")
        model = load_model(model_dir, args.variant)
        logger.info("Exporting the language model")
        ov_model = convert_language_model(model)
        del model
        gc.collect()

        # As in optimum.exporters.openvino.__main__._main_quantize, the model is compressed in a second pass: the
        # converted floating-point model is saved and read back, so its weights are memory-mapped from disk instead of
        # staying in process memory next to the compressed weights.
        model_path = output / "openvino_model.xml"
        compression = resolve_compression(ov_model, args.weight_format, weight_compression_config_from_args(args))
        if compression is None:
            save_submodel(ov_model, model_path, args.weight_format, None)
            del ov_model
        else:
            with tempfile.TemporaryDirectory(dir=output, prefix=".genai_cli_") as tmp_dir:
                tmp_path = Path(tmp_dir) / model_path.name
                ov.save_model(ov_model, tmp_path, compress_to_fp16=False)
                del ov_model
                gc.collect()
                save_submodel(ov.Core().read_model(tmp_path), model_path, args.weight_format, compression)
        gc.collect()

        copy_model_files(model_dir, output)
        # The mamba_ssm config without a model_type (transformers does not know the model; genai-cli recognizes the
        # export by ssm_cfg). The transformers version is recorded as in optimum-intel exports: without it,
        # transformers suspects a Mistral tokenizer with a broken regex when it loads the tokenizer from the export.
        from transformers import __version__ as transformers_version

        config.setdefault("transformers_version", transformers_version)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if tokenizer_dir is not None:
            self._save_tokenizer(tokenizer_dir, model_dir, output)
        logger.info(f"Model exported to {output}")
