# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import torch
import logging
import inspect

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Protocol
from torch.nn.utils.rnn import pad_sequence

from whowhatbench.utils import patch_awq_for_inference, get_ignore_parameters_flag
from whowhatbench.artifacts_manager import GenerationResults, Metrics


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TextGenerationContext:
    """Per-prompt extra data passed to a text generation function in addition to the prompt.

    Attributes:
        reference_tokens: Prompt token ids stored by the reference model run. Used to score the target model
            on the identical input (e.g. for KL divergency). None if no reference data is available.
        generation_config: Per-request configuration for a direct ContinuousBatchingPipeline call.
    """

    reference_tokens: np.ndarray | None = None
    generation_config: Any = None


class TextGenerationFn(Protocol):
    """Signature of the `gen_answer_fn` accepted by `TextEvaluator`."""

    def __call__(  # noqa: E704
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        max_new_tokens: int,
        crop_question: bool,
        use_chat_template: bool = False,
        empty_adapters: bool = False,
        num_assistant_tokens: int = 0,
        assistant_confidence_threshold: float = 0.0,
        generation_config_extra: dict | None = None,
        context: TextGenerationContext | None = None,
    ) -> GenerationResults: ...


class BaseGenerationStrategy(ABC):
    supports_batching = False

    def __init__(self, metrics_list: list = None):
        self.metrics_list = metrics_list

    @property
    def produced_fields(self) -> frozenset:
        fields = {"answer_text"}
        if self.metrics_list and Metrics.TOKEN_SIMILARITY.value in self.metrics_list:
            fields.update({"prompt_input_ids", "generated_token_ids"})
        return frozenset(fields)

    @abstractmethod
    def run_generation(
        self,
        model,
        tokenizer,
        question: str | list[str],
        max_new_tokens,
        skip_question,
        use_chat_template=False,
        empty_adapters=False,
        num_assistant_tokens=0,
        assistant_confidence_threshold=0.0,
        generation_config_extra=None,
        context: TextGenerationContext | None = None,
    ) -> GenerationResults | list[GenerationResults]:
        pass

    @property
    def whoami(self):
        return type(self).__name__


class LlamaCPPGeneration(BaseGenerationStrategy):
    def __init__(self, metrics_list: list = None, **kwargs):
        super().__init__(metrics_list)

    def run_generation(
        self,
        model,
        tokenizer,
        question,
        max_new_tokens,
        skip_question,
        use_chat_template=False,
        empty_adapters=False,
        num_assistant_tokens=0,
        assistant_confidence_threshold=0.0,
        generation_config_extra=None,
        context: TextGenerationContext | None = None,
    ) -> GenerationResults:
        output_text = None
        if use_chat_template:
            output = model.create_chat_completion(
                messages=[{"role": "user", "content": question}], max_tokens=max_new_tokens, temperature=0.0
            )
            output_text = output["choices"][0]["message"]["content"]
        else:
            # Explicit tokens preserve the GGUF special-token policy without wrapper-added EOS.
            prompt_tokens = model.tokenize(question.encode("utf-8"), add_bos=True, special=True)
            output = model(prompt_tokens, max_tokens=max_new_tokens, echo=False, temperature=0.0)
            output_text = output["choices"][0]["text"]

        return GenerationResults(answer_text=output_text)


def _first_sequence_per_prompt(sequences, prompt_count):
    # HF/Optimum and GenAI LLMPipeline group return sequences for each prompt in consecutive rows.
    if len(sequences) <= prompt_count:
        return sequences
    return sequences[:: len(sequences) // prompt_count]


class GenAIGeneration(BaseGenerationStrategy):
    supports_batching = True

    def __init__(self, metrics_list: list = None, **kwargs):
        super().__init__(metrics_list)

    def run_generation(
        self,
        model,
        tokenizer,
        question: str | list[str],
        max_new_tokens,
        skip_question,
        use_chat_template=False,
        empty_adapters=False,
        num_assistant_tokens=0,
        assistant_confidence_threshold=0.0,
        generation_config_extra=None,
        context: TextGenerationContext | None = None,
    ) -> GenerationResults | list[GenerationResults]:
        single_prompt = isinstance(question, str)
        prompts = [question] if single_prompt else question
        if context is not None and context.generation_config is not None:
            output = model.generate(prompts, [context.generation_config] * len(prompts))
            results = [
                GenerationResults(
                    answer_text=result.m_generation_ids[0],
                    extended_perf_metrics=getattr(result, "extended_perf_metrics", None),
                )
                for result in output
            ]
        else:
            generate_kwargs = dict(
                do_sample=False,
                max_new_tokens=max_new_tokens,
                apply_chat_template=use_chat_template,
                num_assistant_tokens=num_assistant_tokens,
                assistant_confidence_threshold=assistant_confidence_threshold,
            )
            if empty_adapters:
                import openvino_genai

                generate_kwargs["adapters"] = openvino_genai.AdapterConfig()
            if generation_config_extra:
                generate_kwargs.update(generation_config_extra)

            if self.metrics_list and Metrics.TOKEN_SIMILARITY.value in self.metrics_list:
                results = self._generate_encoded(model, question, generate_kwargs)
            else:
                # A batch of one preserves DecodedResults and its per-model metrics.
                output = model.generate(prompts, **generate_kwargs)
                texts = [output] if isinstance(output, str) else output.texts
                texts = _first_sequence_per_prompt(texts, len(prompts))
                extended_perf_metrics = getattr(output, "extended_perf_metrics", None)
                results = [
                    GenerationResults(answer_text=text, extended_perf_metrics=extended_perf_metrics) for text in texts
                ]
        return results[0] if single_prompt else results

    @staticmethod
    def _generate_encoded(model, question, generate_kwargs):
        tokenizer = model.get_tokenizer()
        use_chat_template = generate_kwargs["apply_chat_template"]
        if use_chat_template:
            import openvino_genai

            def apply_template(prompt):
                return tokenizer.apply_chat_template(
                    openvino_genai.ChatHistory([{"role": "user", "content": prompt}]), add_generation_prompt=True
                )

            if isinstance(question, str):
                question = apply_template(question)
            else:
                question = [apply_template(text) for text in question]

        tokenized_input = tokenizer.encode(question, add_special_tokens=not use_chat_template, padding_side="left")
        output = model.generate(tokenized_input, **generate_kwargs)
        input_ids_data = tokenized_input.input_ids.data
        generated_tokens = _first_sequence_per_prompt(output.tokens, input_ids_data.shape[0])
        attention_masks = (
            tokenized_input.attention_mask.data if len(input_ids_data) > 1 else [None] * len(input_ids_data)
        )
        extended_perf_metrics = getattr(output, "extended_perf_metrics", None)
        return [
            GenerationResults(
                answer_text=tokenizer.decode(tokens),
                prompt_input_ids=torch.from_numpy(
                    (input_ids[attention_mask == 1] if attention_mask is not None else input_ids)[None]
                ),
                generated_token_ids=torch.Tensor(tokens),
                extended_perf_metrics=extended_perf_metrics,
            )
            for input_ids, attention_mask, tokens in zip(input_ids_data, attention_masks, generated_tokens, strict=True)
        ]


class OptimumHFGeneration(BaseGenerationStrategy):
    supports_batching = True

    def __init__(self, metrics_list: list = None, **kwargs):
        super().__init__(metrics_list)

    def run_generation(
        self,
        model,
        tokenizer,
        prompt: str | list[str],
        max_new_tokens,
        crop_question,
        use_chat_template=False,
        empty_adapters=False,
        num_assistant_tokens=0,
        assistant_confidence_threshold=0.0,
        generation_config_extra=None,
        context: TextGenerationContext | None = None,
    ) -> GenerationResults | list[GenerationResults]:
        single_prompt = isinstance(prompt, str)
        prompts = [prompt] if single_prompt else prompt
        device = getattr(model, "device", "cpu")
        encoded = []
        for text in prompts:
            if use_chat_template:
                inputs = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to(device)
            else:
                inputs = tokenizer(text, return_tensors="pt").to(device)
            encoded.append(inputs)

        if "token_type_ids" in encoded[0] and "token_type_ids" not in inspect.signature(model.forward).parameters:
            for inputs in encoded:
                inputs.pop("token_type_ids", None)

        batch_inputs = encoded[0]
        if len(encoded) > 1:
            pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            if pad_token_id is None:
                pad_token_id = model.generation_config.pad_token_id
            batch_inputs = {}
            for key in encoded[0]:
                rows = [inputs[key][0] for inputs in encoded]
                fill = pad_token_id if key == "input_ids" else 0
                batch_inputs[key] = pad_sequence(rows, batch_first=True, padding_value=fill, padding_side="left")
        padded_len = batch_inputs["input_ids"].shape[-1]

        with patch_awq_for_inference(getattr(model, "is_awq", None) is not None):
            tokens = model.generate(
                **batch_inputs, do_sample=False, max_new_tokens=max_new_tokens, **get_ignore_parameters_flag()
            )
        tokens = _first_sequence_per_prompt(tokens, len(prompts))

        eos_token_ids = None
        if len(encoded) > 1:
            eos_token_id = model.generation_config.eos_token_id
            if isinstance(eos_token_id, int):
                eos_token_id = [eos_token_id]
            if eos_token_id:
                eos_token_ids = torch.tensor(eos_token_id, device=tokens.device)

        results = []
        for row, inputs in enumerate(encoded):
            end = tokens.shape[-1]
            if eos_token_ids is not None:
                eos_positions = torch.isin(tokens[row, padded_len:], eos_token_ids).nonzero()
                if len(eos_positions):
                    end = padded_len + eos_positions[0, 0].item() + 1
            start = padded_len if crop_question else padded_len - inputs["input_ids"].shape[-1]
            row_tokens = tokens[row : row + 1, start:end]
            results.append(
                GenerationResults(
                    answer_text=tokenizer.batch_decode(row_tokens, skip_special_tokens=True)[0],
                    prompt_input_ids=inputs["input_ids"],
                    generated_token_ids=row_tokens,
                )
            )
        return results[0] if single_prompt else results


class KLDivergencyGeneration(BaseGenerationStrategy):
    def __init__(self, metrics_list: list = None, kld_ctx: int = None, kld_chunk: int = None, **kwargs):
        super().__init__(metrics_list)
        self.kld_ctx = kld_ctx
        self.kld_chunk = kld_chunk

    @property
    def produced_fields(self) -> frozenset:
        return frozenset({"prompt_input_ids", "logits"})

    def _score_kl_prompt_tokens_chunked(self, model, current_input_ids):
        tokens = current_input_ids[0]
        ctx_size = min(self.kld_ctx or tokens.numel(), tokens.numel())
        if self.kld_ctx is not None and self.kld_ctx > tokens.numel():
            logger.warning(
                "KLD context size (%s) is larger than the number of tokens (%s). Using token size.",
                self.kld_ctx,
                tokens.numel(),
            )
        chunk_size = self.kld_chunk or 1

        collected_logits = []
        # collected_eval_tokens = []
        for i, start in enumerate(range(0, tokens.numel(), ctx_size)):
            if start + ctx_size > tokens.numel() or i >= chunk_size:
                break

            end = start + ctx_size
            chunk_len = end - start

            chunk_input_ids = current_input_ids[:, start:end]

            model_inputs = {
                "input_ids": chunk_input_ids,
                "return_dict": True,
                "attention_mask": torch.ones(chunk_input_ids.shape, dtype=torch.long, device=chunk_input_ids.device),
            }
            outputs = model(**model_inputs)

            logits_start = chunk_len // 2
            step_logits = outputs.logits[:, logits_start:, :].to(dtype=torch.float32).squeeze(0)
            collected_logits.append(step_logits)
            logger.debug(
                "KL DIVERGENCY TOKEN LOGITS chunk idx %s, start idx %s, end idx %s, chunk_len %s, "
                "step_logits shape %s, logit start idx %s",
                i,
                start,
                end,
                chunk_len,
                step_logits.shape,
                logits_start,
            )

        if not collected_logits:
            logger.warning(
                "No logits were collected for the given input tokens, input token size: %s, ctx_size %s.",
                tokens.shape,
                ctx_size,
            )
            return torch.tensor([], dtype=torch.float32)
        return torch.cat(collected_logits, dim=0)

    def run_generation(
        self,
        model,
        tokenizer,
        prompt,
        max_new_tokens,
        crop_question,
        use_chat_template=False,
        empty_adapters=False,
        num_assistant_tokens=0,
        assistant_confidence_threshold=0.0,
        generation_config_extra=None,
        context: TextGenerationContext | None = None,
    ) -> GenerationResults:
        is_awq = getattr(model, "is_awq", None) is not None
        device = "cpu"
        if hasattr(model, "device"):
            device = model.device

        prompt_input_ids = None
        if context is not None and context.reference_tokens is not None:
            prompt_input_ids = torch.from_numpy(context.reference_tokens).to(dtype=torch.long)
        else:
            if use_chat_template:
                message = [{"role": "user", "content": prompt}]
                inputs = tokenizer.apply_chat_template(
                    message,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to(device)
            else:
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_input_ids = inputs["input_ids"]

        if is_awq:
            with patch_awq_for_inference(is_awq):
                logits_tensor = self._score_kl_prompt_tokens_chunked(model, prompt_input_ids)
        else:
            logits_tensor = self._score_kl_prompt_tokens_chunked(model, prompt_input_ids)

        return GenerationResults(
            answer_text="",
            prompt_input_ids=prompt_input_ids,
            generated_token_ids=None,
            logits=logits_tensor,
        )


class LlamaCPPKLDivergencyGeneration(KLDivergencyGeneration):
    def _score_kl_prompt_tokens_chunked(self, model, current_input_ids):
        tokens = current_input_ids[0].tolist() if current_input_ids.dim() > 1 else current_input_ids.tolist()
        ctx_size = min(self.kld_ctx or len(tokens), len(tokens))
        if self.kld_ctx is not None and self.kld_ctx > len(tokens):
            logger.warning(
                "KLD context size (%s) is larger than the number of tokens (%s). Using token size.",
                self.kld_ctx,
                len(tokens),
            )
        chunk_size = self.kld_chunk or 1

        collected_logits = []
        for i, start in enumerate(range(0, len(tokens), ctx_size)):
            if start + ctx_size > len(tokens) or i >= chunk_size:
                break

            end = min(start + ctx_size, len(tokens))
            chunk_tokens = tokens[start:end]
            model.reset()
            model.eval(chunk_tokens)
            chunk_len = len(chunk_tokens)
            new_scores = model.scores[model.n_tokens - chunk_len : model.n_tokens]

            logits_start = chunk_len // 2
            step_logits = torch.from_numpy(np.array(new_scores[logits_start:], dtype=np.float32))
            collected_logits.append(step_logits)
            logger.debug(
                "KL DIVERGENCY TOKEN LOGITS chunk idx %s, start idx %s, end idx %s, chunk_len %s, "
                "step_logits shape %s, logit start idx %s",
                i,
                start,
                end,
                chunk_len,
                step_logits.shape,
                logits_start,
            )

        return torch.cat(collected_logits, dim=0)

    def run_generation(
        self,
        model,
        tokenizer,
        prompt,
        max_new_tokens,
        crop_question,
        use_chat_template=False,
        empty_adapters=False,
        num_assistant_tokens=0,
        assistant_confidence_threshold=0.0,
        generation_config_extra=None,
        context: TextGenerationContext | None = None,
    ):
        prompt_input_ids = None
        if context is not None and context.reference_tokens is not None:
            prompt_input_ids = torch.from_numpy(context.reference_tokens).to(dtype=torch.long)
        else:
            prompt_ids = model.tokenize(prompt.encode("utf-8"), add_bos=True, special=False)
            prompt_input_ids = torch.tensor([prompt_ids], dtype=torch.long)

        logits_tensor = self._score_kl_prompt_tokens_chunked(model, prompt_input_ids)

        return GenerationResults(
            answer_text="",
            prompt_input_ids=prompt_input_ids,
            generated_token_ids=None,
            logits=logits_tensor,
        )


class CompositeGenerationStrategy(BaseGenerationStrategy):
    """Runs several strategies one after another and merges the fields each of them is responsible for."""

    def __init__(self, strategies: list, metrics_list: list = None, **kwargs):
        super().__init__(metrics_list)
        field_owners = {}
        for strategy in strategies:
            for field in strategy.produced_fields:
                if field not in field_owners:
                    field_owners[field] = strategy
        self.strategies = strategies

    @property
    def produced_fields(self) -> frozenset:
        return frozenset().union(*(strategy.produced_fields for strategy in self.strategies))

    def run_generation(
        self,
        model,
        tokenizer,
        question,
        max_new_tokens,
        skip_question,
        use_chat_template=False,
        empty_adapters=False,
        num_assistant_tokens=0,
        assistant_confidence_threshold=0.0,
        generation_config_extra=None,
        context: TextGenerationContext | None = None,
    ) -> GenerationResults:
        merged = GenerationResults(answer_text="")
        for strategy in self.strategies:
            output = strategy.run_generation(
                model,
                tokenizer,
                question,
                max_new_tokens,
                skip_question,
                use_chat_template=use_chat_template,
                empty_adapters=empty_adapters,
                num_assistant_tokens=num_assistant_tokens,
                assistant_confidence_threshold=assistant_confidence_threshold,
                generation_config_extra=generation_config_extra,
                context=context,
            )
            for field in strategy.produced_fields:
                setattr(merged, field, getattr(output, field))
        return merged


class GenerationStrategy:
    TEXT_ANSWER_METRICS = (Metrics.SIMILARITY.value, Metrics.DIVERGENCY.value, Metrics.TOKEN_SIMILARITY.value)

    @staticmethod
    def create(metrics_list, is_genai, is_llamacpp, kld_ctx=None, kld_chunk=None) -> BaseGenerationStrategy:
        is_kl_requested = Metrics.KL_DIVERGENCY.value in metrics_list
        is_answer_requested = any(metric in metrics_list for metric in GenerationStrategy.TEXT_ANSWER_METRICS)

        strategies = []
        if is_answer_requested:
            if is_genai:
                strategies.append(GenAIGeneration(metrics_list))
            elif is_llamacpp:
                strategies.append(LlamaCPPGeneration(metrics_list))
            else:
                strategies.append(OptimumHFGeneration(metrics_list))
        if is_kl_requested:
            strategies.append(
                GenerationStrategy._create_reference(metrics_list, is_genai, is_llamacpp, kld_ctx, kld_chunk)
            )

        if len(strategies) == 1:
            return strategies[0]
        return CompositeGenerationStrategy(strategies, metrics_list)

    @staticmethod
    def _create_reference(metrics_list, is_genai, is_llamacpp, kld_ctx, kld_chunk) -> BaseGenerationStrategy:
        if is_genai:
            raise ValueError("KL divergency is not supported for GenAI models.")
        if is_llamacpp:
            return LlamaCPPKLDivergencyGeneration(metrics_list, kld_ctx, kld_chunk)
        return KLDivergencyGeneration(metrics_list, kld_ctx, kld_chunk)
