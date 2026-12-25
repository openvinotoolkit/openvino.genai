# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path
from typing import Type
import logging
import subprocess  # nosec B404
import tempfile

from optimum.modeling_base import OptimizedModel
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
)
from transformers import GenerationConfig as HFGenerationConfig

from optimum.intel import OVModelForCausalLM
from optimum.intel.openvino.modeling import OVModel

from huggingface_hub import hf_hub_download, snapshot_download

from openvino import save_model
from openvino_genai import GenerationResult, GenerationConfig, StopCriteria
from openvino_tokenizers import convert_tokenizer

from utils.constants import (
    get_default_llm_properties,
    extra_generate_kwargs,
    get_ov_cache_converted_models_dir,
    get_ov_cache_downloaded_models_dir,
)
from utils.network import retry_request
from utils.atomic_download import AtomicDownloadManager

from utils.constants import OV_MODEL_FILENAME, OV_MODEL_INDEX

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OVConvertedModelSchema:
    model_id: str
    opt_model: OptimizedModel
    hf_tokenizer: AutoTokenizer
    models_path: Path


def generation_config_to_hf(
    default_generation_config: HFGenerationConfig,
    generation_config: GenerationConfig | None,
) -> HFGenerationConfig:
    if generation_config is None:
        return

    kwargs = {}
    kwargs["return_dict_in_generate"] = True

    # generic parameters
    kwargs["max_length"] = generation_config.max_length
    # has higher priority than 'max_length'
    SIZE_MAX = 2**64 - 1
    if generation_config.max_new_tokens != SIZE_MAX:
        kwargs["max_new_tokens"] = generation_config.max_new_tokens
    kwargs["min_new_tokens"] = generation_config.min_new_tokens
    if generation_config.stop_strings:
        kwargs["stop_strings"] = generation_config.stop_strings

    # copy default parameters
    kwargs["bos_token_id"] = default_generation_config.bos_token_id
    kwargs["pad_token_id"] = default_generation_config.pad_token_id
    if hasattr(default_generation_config, "use_cache"):
        kwargs["use_cache"] = default_generation_config.use_cache

    if generation_config.ignore_eos:
        kwargs["eos_token_id"] = []
    else:
        if len(generation_config.stop_token_ids) > 0:
            kwargs["eos_token_id"] = list(generation_config.stop_token_ids)
        elif generation_config.eos_token_id != -1:
            kwargs["eos_token_id"] = generation_config.eos_token_id
        else:
            kwargs["eos_token_id"] = default_generation_config.eos_token_id

    # copy penalties
    kwargs["repetition_penalty"] = generation_config.repetition_penalty
    if generation_config.no_repeat_ngram_size != SIZE_MAX:
        kwargs["no_repeat_ngram_size"] = generation_config.no_repeat_ngram_size

    if generation_config.is_beam_search():
        # beam search case
        kwargs["num_beam_groups"] = generation_config.num_beam_groups
        kwargs["num_beams"] = generation_config.num_beams
        kwargs["length_penalty"] = generation_config.length_penalty
        kwargs["num_return_sequences"] = generation_config.num_return_sequences
        kwargs["output_scores"] = True

        if generation_config.num_beam_groups > 1:
            kwargs["diversity_penalty"] = generation_config.diversity_penalty

        # in OpenVINO GenAI this parameter is called stop_criteria,
        # while in HF it's called early_stopping.
        # HF values True, False and "never" correspond to OV GenAI values "EARLY", "HEURISTIC" and "NEVER"
        STOP_CRITERIA_MAP = {StopCriteria.NEVER: "never", StopCriteria.EARLY: True, StopCriteria.HEURISTIC: False}

        kwargs["early_stopping"] = STOP_CRITERIA_MAP[generation_config.stop_criteria]
    elif generation_config.is_multinomial():
        # mulitinomial
        kwargs["temperature"] = generation_config.temperature
        kwargs["top_k"] = generation_config.top_k
        kwargs["top_p"] = generation_config.top_p
        kwargs["do_sample"] = generation_config.do_sample
    else:
        # greedy
        kwargs["do_sample"] = generation_config.do_sample

    hf_generation_config = HFGenerationConfig(**kwargs)
    return hf_generation_config


def run_hugging_face(
    opt_model: OptimizedModel,
    hf_tokenizer: AutoTokenizer,
    prompts: list[str],
    generation_configs: list[GenerationConfig] | GenerationConfig,
) -> list[GenerationResult]:
    generation_results: list[GenerationResult] = []

    if type(generation_configs) is list:
        # process prompt by promp as we have multiple generation configs
        for prompt, generation_config in zip(prompts, generation_configs):
            hf_generation_config = generation_config_to_hf(opt_model.generation_config, generation_config)
            inputs = {}
            if hf_tokenizer.chat_template and generation_config.apply_chat_template:
                prompt = hf_tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
                )
                inputs = hf_tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            else:
                inputs = hf_tokenizer(prompt, return_tensors="pt")
            input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
            prompt_len = 0 if generation_config.echo else input_ids.numel()

            generate_outputs = opt_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=hf_generation_config,
                tokenizer=hf_tokenizer,
                **extra_generate_kwargs(hf_generation_config),
            )
            all_text_batch = hf_tokenizer.batch_decode(
                [generated_ids[prompt_len:] for generated_ids in generate_outputs.sequences], skip_special_tokens=True
            )

            generation_result = GenerationResult()
            generation_result.m_generation_ids = all_text_batch
            # sequences_scores are available only for beam search case
            if generation_config.is_beam_search():
                generation_result.m_scores = [score for score in generate_outputs.sequences_scores]
            generation_results.append(generation_result)
    else:
        inputs = {}
        if hf_tokenizer.chat_template and generation_configs.apply_chat_template:
            processed_prompts = []
            for prompt in prompts:
                processed_prompts.append(
                    hf_tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
                    )
                )
            # process all prompts as a single batch as we have a single generation config for all prompts
            inputs = hf_tokenizer(
                processed_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=False,
                padding_side="left",
            )
        else:
            inputs = hf_tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, padding_side="left")
        input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
        hf_generation_config = generation_config_to_hf(opt_model.generation_config, generation_configs)
        hf_encoded_outputs = opt_model.generate(
            input_ids,
            attention_mask=attention_mask,
            generation_config=hf_generation_config,
            tokenizer=hf_tokenizer,
            **extra_generate_kwargs(hf_generation_config),
        )

        generation_ids = []
        scores = []

        num_return_sequences = hf_generation_config.num_return_sequences or 1

        for idx, hf_encoded_out in enumerate(hf_encoded_outputs.sequences):
            prompt_idx = idx // num_return_sequences
            prompt_len = 0 if generation_configs.echo else input_ids[prompt_idx].numel()
            decoded_text = hf_tokenizer.decode(hf_encoded_out[prompt_len:], skip_special_tokens=True)
            generation_ids.append(decoded_text)
            if generation_configs.is_beam_search():
                scores.append(hf_encoded_outputs.sequences_scores[idx])

            # if we need to move to next generation result
            if (idx + 1) // num_return_sequences != prompt_idx:
                generation_result = GenerationResult()
                generation_result.m_generation_ids = generation_ids
                generation_result.m_scores = scores
                generation_results.append(generation_result)
                generation_ids = []
                scores = []

    return generation_results


# download HF model or read converted model
def get_huggingface_models(
    model_id: str | Path,
    model_class: Type[OVModel],
    local_files_only=False,
    trust_remote_code=False,
    has_tokenizer=True,
    **model_kwargs,
) -> tuple[OptimizedModel, AutoTokenizer | None]:
    if not local_files_only and isinstance(model_id, str):
        model_id = snapshot_download(model_id)  # required to avoid HF rate limits

    def auto_tokenizer_from_pretrained() -> AutoTokenizer:
        return AutoTokenizer.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )

    def auto_model_from_pretrained() -> OptimizedModel:
        params = {
            "export": isinstance(model_id, str),
            "compile": False,
            "load_in_8bit": False,
            "ov_config": get_default_llm_properties(),
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
            **model_kwargs,
        }
        return model_class.from_pretrained(model_id, **params)

    opt_model = retry_request(auto_model_from_pretrained)

    if has_tokenizer:
        hf_tokenizer = retry_request(auto_tokenizer_from_pretrained)
        return opt_model, hf_tokenizer
    else:
        return opt_model, None


def convert_and_save_tokenizer(
    hf_tokenizer: AutoTokenizer,
    models_path: Path,
    **convert_args,
):
    tokenizer, detokenizer = convert_tokenizer(hf_tokenizer, with_detokenizer=True, **convert_args)

    from utils.constants import OV_DETOKENIZER_FILENAME, OV_TOKENIZER_FILENAME

    save_model(tokenizer, models_path / OV_TOKENIZER_FILENAME)
    save_model(detokenizer, models_path / OV_DETOKENIZER_FILENAME)


def convert_models(
    opt_model: OVModelForCausalLM,
    hf_tokenizer: AutoTokenizer,
    models_path: Path,
    model_id: str | None = None,
    trust_remote_code: bool = False,
) -> None:
    opt_model.save_pretrained(str(models_path))
    # save generation config
    if opt_model.generation_config:
        opt_model.generation_config.save_pretrained(str(models_path))

    opt_model.config.save_pretrained(str(models_path))

    # to store tokenizer config jsons with special tokens
    if hf_tokenizer:
        hf_tokenizer.save_pretrained(str(models_path))
        # convert tokenizers as well
        convert_and_save_tokenizer(hf_tokenizer, models_path)

    if not model_id:
        return

    # to store preprocessor_config.json, processor_config.json etc. if they exist
    for auto_cls in (AutoProcessor, AutoImageProcessor):
        try:
            processor = auto_cls.from_pretrained(model_id, trust_remote_code=trust_remote_code)
            processor.save_pretrained(str(models_path))
        except (OSError, ValueError):
            # ignore if processor is not available for the model
            pass

def download_and_convert_model(model_id: str, **tokenizer_kwargs) -> OVConvertedModelSchema:
    return download_and_convert_model_class(model_id, OVModelForCausalLM, **tokenizer_kwargs)


def generate_and_save_gemma4_mtp_assistant_model(target_models_path: Path) -> Path:
    from transformers import Gemma4AssistantConfig, Gemma4AssistantForCausalLM
    from optimum.intel import OVAssistantForCausalLM

    assistant_models_path = target_models_path.parent / f"{target_models_path.name}_assistant"
    if (assistant_models_path / OV_MODEL_FILENAME).exists():
        return assistant_models_path

    assistant_models_path.mkdir(parents=True, exist_ok=True)
    target_config = AutoConfig.from_pretrained(target_models_path)
    assistant_text_config = target_config.text_config.to_dict()
    assistant_text_config["hidden_size_per_layer_input"] = 0
    assistant_text_config["use_double_wide_mlp"] = False
    assistant_text_config["vocab_size_per_layer_input"] = 0
    assistant_text_config["num_kv_shared_layers"] = assistant_text_config["num_hidden_layers"]
    assistant_config = Gemma4AssistantConfig(
        text_config=assistant_text_config,
        backbone_hidden_size=target_config.text_config.hidden_size,
        tie_word_embeddings=target_config.tie_word_embeddings,
        use_ordered_embeddings=True,
    )
    assistant_model = Gemma4AssistantForCausalLM(assistant_config)
    with tempfile.TemporaryDirectory() as assistant_hf_dir:
        assistant_hf_path = Path(assistant_hf_dir)
        assistant_model.save_pretrained(assistant_hf_path)
        ov_assistant_model = OVAssistantForCausalLM.from_pretrained(
            assistant_hf_path,
            export=True,
            compile=False,
            ov_config=get_default_llm_properties(),
        )
    ov_assistant_model.save_pretrained(assistant_models_path)
    return assistant_models_path


def generate_and_save_gemma4_mtp_bigram_assistant_model(
    target_models_path: Path, assistant_models_path: Path, next_tokens: dict[int, int]
) -> Path:
    """Saves a Gemma4 MTP assistant that drafts next_tokens[token] after each key token.

    The decoder layers pass the target token embedding through unchanged, and each lm_head row
    next_tokens[token] holds the normalized target embedding of token.
    """
    import numpy as np
    import openvino as ov
    import torch
    from transformers import Gemma4AssistantConfig, Gemma4AssistantForCausalLM
    from optimum.intel import OVAssistantForCausalLM

    target_config = AutoConfig.from_pretrained(target_models_path)
    assistant_text_config = target_config.text_config.to_dict()
    assistant_text_config["hidden_size_per_layer_input"] = 0
    assistant_text_config["use_double_wide_mlp"] = False
    assistant_text_config["vocab_size_per_layer_input"] = 0
    assistant_text_config["num_kv_shared_layers"] = assistant_text_config["num_hidden_layers"]
    hidden_size = target_config.text_config.hidden_size
    assistant_model = Gemma4AssistantForCausalLM(
        Gemma4AssistantConfig(
            text_config=assistant_text_config,
            backbone_hidden_size=hidden_size,
            tie_word_embeddings=target_config.tie_word_embeddings,
            use_ordered_embeddings=False,
        )
    )

    embeddings_model = ov.Core().compile_model(target_models_path / "openvino_text_embeddings_model.xml", "CPU")
    tokens = np.array([list(next_tokens)], dtype=np.int64)
    token_embeddings = torch.from_numpy(embeddings_model(tokens)[0][0].astype(np.float32))

    with torch.no_grad():
        assistant_model.pre_projection.weight.zero_()
        assistant_model.pre_projection.weight[:, :hidden_size] = torch.eye(hidden_size)
        for layer in assistant_model.model.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        assistant_model.model.norm.weight.fill_(1.0)
        lm_head = torch.zeros_like(assistant_model.lm_head.weight)
        for embedding, next_token in zip(token_embeddings, next_tokens.values()):
            lm_head[next_token] += embedding / embedding.norm()
        assistant_model.lm_head.weight.copy_(lm_head)

    with tempfile.TemporaryDirectory() as assistant_hf_dir:
        assistant_hf_path = Path(assistant_hf_dir)
        assistant_model.save_pretrained(assistant_hf_path)
        ov_assistant_model = OVAssistantForCausalLM.from_pretrained(
            assistant_hf_path,
            export=True,
            compile=False,
            ov_config=get_default_llm_properties(),
        )
    ov_assistant_model.save_pretrained(assistant_models_path)
    return assistant_models_path


def sanitize_model_id(model_id: str) -> str:
    return model_id.replace("/", "_")


TRUST_REMOTE_CODE_MODELS = (
    "AngelSlim/Qwen3-1.7B_eagle3",
    "optimum-intel-internal-testing/tiny-random-qwen3-eagle3",
    "optimum-intel-internal-testing/tiny-random-qwen3-vl-eagle3",
)

# Some models require optimum-cli export instead of the Python API path.
# This maps model_id to the --task value used during export - CVS-183496
FORCE_OPTIMUM_CLI_EXPORT_MODELS = {
    "optimum-intel-internal-testing/tiny-random-flux": "text-to-image",
    "optimum-intel-internal-testing/tiny-random-lfm2": "text-generation-with-past",
    "optimum-intel-internal-testing/tiny-random-qwen3-next": "text-generation-with-past",
}


def export_with_optimum_cli(model_id: str, model_task: str, output_dir: Path, trust_remote_code: bool) -> None:
    command = [
        "optimum-cli",
        "export",
        "openvino",
        "-m",
        model_id,
        "--task",
        model_task,
        str(output_dir),
    ]

    if trust_remote_code:
        command.append("--trust-remote-code")

    try:
        retry_request(lambda: subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8"))
    except subprocess.CalledProcessError as error:
        logger.exception(f"optimum-cli returned {error.returncode}. Stdout:\n{error.stdout}\nStderr:\n{error.stderr}")
        raise


def download_and_convert_model_class(
    model_id: str,
    model_class: Type[OVModel],
    model_kwargs: dict | None = None,
    **tokenizer_kwargs,
) -> OVConvertedModelSchema:
    trust_remote_code = model_id in TRUST_REMOTE_CODE_MODELS
    dir_name = sanitize_model_id(model_id)
    if model_class.__name__ not in ["OVModelForCausalLM"]:
        dir_name = f"{dir_name}_{model_class.__name__}"
    ov_cache_converted_dir = get_ov_cache_converted_models_dir()
    models_path = ov_cache_converted_dir / dir_name

    manager = AtomicDownloadManager(models_path)

    if model_kwargs is None:
        model_kwargs = {}

    if "has_tokenizer" not in model_kwargs and "eagle3" in str(model_id).lower():
        model_kwargs["has_tokenizer"] = False

    if manager.is_complete() or (models_path / OV_MODEL_FILENAME).exists() or (models_path / OV_MODEL_INDEX).exists():
        opt_model, hf_tokenizer = get_huggingface_models(
            models_path, model_class, local_files_only=True, trust_remote_code=trust_remote_code, **model_kwargs
        )
    else:
        if model_id in FORCE_OPTIMUM_CLI_EXPORT_MODELS:
            model_task = FORCE_OPTIMUM_CLI_EXPORT_MODELS[model_id]

            def convert_to_temp(temp_path: Path) -> None:
                export_with_optimum_cli(model_id, model_task, temp_path, trust_remote_code=trust_remote_code)

            manager.execute(convert_to_temp)
            opt_model, hf_tokenizer = get_huggingface_models(
                models_path, model_class, local_files_only=True, trust_remote_code=trust_remote_code, **model_kwargs
            )
        else:
            opt_model, hf_tokenizer = get_huggingface_models(
                model_id, model_class, local_files_only=False, trust_remote_code=trust_remote_code, **model_kwargs
            )
            if "padding_side" in tokenizer_kwargs:
                if hf_tokenizer is None:
                    raise ValueError("padding_side cannot be set when has_tokenizer=False")
                hf_tokenizer.padding_side = tokenizer_kwargs.pop("padding_side")

            def convert_to_temp(temp_path: Path) -> None:
                convert_models(opt_model, hf_tokenizer, temp_path, model_id, trust_remote_code)

            manager.execute(convert_to_temp)

    if "padding_side" in tokenizer_kwargs:
        if hf_tokenizer is None:
            raise ValueError("padding_side cannot be set when has_tokenizer=False")
        hf_tokenizer.padding_side = tokenizer_kwargs["padding_side"]

    return OVConvertedModelSchema(
        model_id,
        opt_model,
        hf_tokenizer,
        models_path,
    )


def download_gguf_model(
    gguf_model_id: str,
    gguf_filename: str,
):
    gguf_dir_name = sanitize_model_id(gguf_model_id)
    ov_cache_downloaded_dir = get_ov_cache_downloaded_models_dir()
    models_path_gguf = ov_cache_downloaded_dir / gguf_dir_name

    manager = AtomicDownloadManager(models_path_gguf)

    def download_to_temp(temp_path: Path) -> None:
        retry_request(lambda: hf_hub_download(repo_id=gguf_model_id, filename=gguf_filename, local_dir=temp_path))

    manager.execute(download_to_temp)

    gguf_path = models_path_gguf / gguf_filename
    return gguf_path


def load_hf_model_from_gguf(gguf_model_id, gguf_filename):
    model_cached = snapshot_download(gguf_model_id)  # required to avoid HF rate limits
    return retry_request(lambda: AutoModelForCausalLM.from_pretrained(model_cached, gguf_file=gguf_filename))


def load_hf_tokenizer_from_gguf(gguf_model_id, gguf_filename):
    model_cached = snapshot_download(gguf_model_id)  # required to avoid HF rate limits
    return retry_request(lambda: AutoTokenizer.from_pretrained(model_cached, gguf_file=gguf_filename))
