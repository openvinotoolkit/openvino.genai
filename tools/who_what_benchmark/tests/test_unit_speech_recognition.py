# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import math
import types
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from whowhatbench.whowhat_metrics import AlignmentSimilarity, TranscriptSimilarity
from whowhatbench.forced_alignment_evaluator import ForcedAlignmentEvaluator, format_alignment
from whowhatbench.utils import to_mono_16k
from whowhatbench.speech_recognition_evaluator import SpeechRecognitionEvaluator
from whowhatbench.speech_recognition_model_wrappers.forced_aligner_wrappers import (
    _OptimumThinker as OptimumThinker,
    check_optimum_split_export,
)
from whowhatbench.speech_recognition_model_wrappers.model_wrappers import (
    ASRGenAITranscriber,
    ASRGenAIPipelineTranscriber,
    FunASROptimumTranscriber,
    Qwen3ASROptimumTranscriber,
    _transcribe_whisper,
)


def _frame(answers):
    return pd.DataFrame({"prompts": [str(i) for i in range(len(answers))], "answers": answers})


def _csv(tmp_path, name, prompts, answers):
    path = tmp_path / name
    pd.DataFrame({"prompts": prompts, "answers": answers}).to_csv(path, index=False)
    return str(path)


@pytest.mark.parametrize(
    "language, references, hypotheses, corpus, per_prompt",
    [
        # 1 insertion over 6 reference words: corpus similarity is 5/6, not the 0.75 sample mean.
        ("en", ["the quick brown fox", "hello world"], ["the quick brown fox", "hello there world"], 5 / 6, [1.0, 0.5]),
        ("en", ["hello world"], ["hello world"], 1.0, [1.0]),
        # 3 insertions over 1 reference word: 1 - WER is clamped to 0.
        ("en", ["hello"], ["hello spurious extra words"], 0.0, [0.0]),
        # 1 substitution over 8 reference characters: corpus similarity is 7/8.
        ("zh", ["今天天气很好", "你好"], ["今天天气真好", "你好"], 7 / 8, [5 / 6, 1.0]),
        ("Japanese", ["あいうえお", "かきく"], ["あいうえか", "かきく"], 7 / 8, [4 / 5, 1.0]),
    ],
)
def test_transcript_similarity(language, references, hypotheses, corpus, per_prompt):
    aggregate, per_sample = TranscriptSimilarity(language).evaluate(_frame(references), _frame(hypotheses))
    assert per_sample == {"similarity": per_prompt}
    assert math.isclose(aggregate["similarity"], corpus)


def test_score_reports_similarity(tmp_path):
    gt = _csv(tmp_path, "gt.csv", ["a", "b"], ["the quick brown fox", "hello world"])
    target = _csv(tmp_path, "target.csv", ["a", "b"], ["the quick brown fox", "hello there world"])
    evaluator = SpeechRecognitionEvaluator(gt_data=gt)

    per_prompt, aggregate = evaluator.score(target)
    assert per_prompt.columns.tolist() == ["similarity"]
    assert per_prompt["similarity"].tolist() == [1.0, 0.5]
    assert math.isclose(aggregate["similarity"].iloc[0], 5 / 6)
    assert [example["prompt"] for example in evaluator.worst_examples(top_k=1)] == ["b"]


def test_score_uses_character_similarity_for_chinese(tmp_path):
    gt = _csv(tmp_path, "gt.csv", ["a"], ["今天天气很好"])
    target = _csv(tmp_path, "target.csv", ["a"], ["今天天气真好"])
    evaluator = SpeechRecognitionEvaluator(gt_data=gt, speech_language="Chinese")

    _, aggregate = evaluator.score(target)
    assert math.isclose(aggregate["similarity"].iloc[0], 5 / 6)


@pytest.mark.parametrize(
    "columns, error",
    [
        ({"prompts": ["a", "b"]}, "missing required column"),
        ({"prompts": ["a"], "answers": ["x"]}, "differ in length"),
        ({"prompts": ["a", "c"], "answers": ["x", "y"]}, "do not match"),
    ],
)
def test_score_rejects_invalid_predictions(tmp_path, columns, error):
    evaluator = SpeechRecognitionEvaluator(gt_data=_csv(tmp_path, "gt.csv", ["a", "b"], ["x", "y"]))
    target = tmp_path / "target.csv"
    pd.DataFrame(columns).to_csv(target, index=False)

    with pytest.raises(ValueError, match=error):
        evaluator.score(str(target))


class _FakeTranscriber:
    def __init__(self, transcripts):
        self.transcripts = list(transcripts)
        self.calls = []

    def transcribe(self, audio, max_new_tokens):
        self.calls.append((len(audio), max_new_tokens))
        return self.transcripts[len(self.calls) - 1]


AUDIO_DATA = {"prompts": ["a", "b"], "audio": [np.zeros(4, dtype=np.float32), np.zeros(8, dtype=np.float32)]}


@pytest.mark.parametrize(
    "num_samples, calls, prompts, corpus",
    [
        # 1 substitution over 4 reference words.
        (None, [(4, 42), (8, 42)], ["a", "b"], 0.75),
        (1, [(4, 42)], ["a"], 1.0),
    ],
)
def test_evaluator_delegates_to_transcriber(num_samples, calls, prompts, corpus):
    base = _FakeTranscriber(["hello world", "second one"])
    evaluator = SpeechRecognitionEvaluator(
        base_model=base, test_data=AUDIO_DATA, max_new_tokens=42, num_samples=num_samples
    )
    assert base.calls == calls
    assert list(evaluator.gt_data["prompts"]) == prompts
    assert list(evaluator.gt_data["answers"]) == ["hello world", "second one"][: len(prompts)]

    target = _FakeTranscriber(["hello world", "second two"])
    _, aggregate = evaluator.score(target)
    assert target.calls == calls
    assert math.isclose(aggregate["similarity"].iloc[0], corpus)


class _FakeSpeechSeq2Seq:
    def __init__(self, generated):
        self.generated = generated
        self.preprocess_call = None
        self.generate_call = None

    def preprocess_input(self, waveform, sampling_rate, **kwargs):
        self.preprocess_call = {"sampling_rate": sampling_rate, **kwargs}
        return {"input_features": torch.zeros(1, 2, 3), "decoder_input_ids": torch.tensor([[1, 2, 3]])}

    def generate(self, **kwargs):
        self.generate_call = kwargs
        return self.generated


class _FakeTokenizer:
    def __init__(self):
        self.decoded = None

    def batch_decode(self, ids, **kwargs):
        self.decoded = ids
        return [" decoded "]


@pytest.mark.parametrize(
    "generated",
    [torch.tensor([[1, 2, 3, 7, 8]]), types.SimpleNamespace(sequences=torch.tensor([[1, 2, 3, 7, 8]]))],
)
def test_funasr_optimum_transcriber_decodes_generated_ids_only(generated, monkeypatch):
    model, tokenizer = _FakeSpeechSeq2Seq(generated), _FakeTokenizer()
    monkeypatch.setattr("optimum.intel.openvino.OVModelForSpeechSeq2Seq.from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer)

    transcriber = FunASROptimumTranscriber("model_id", "funasr", "CPU", None, "en")
    assert transcriber.transcribe(np.zeros(16, dtype=np.float32), 32) == "decoded"
    assert model.preprocess_call == {"sampling_rate": 16000, "language": "en"}
    assert model.generate_call["max_new_tokens"] == 32
    # the 3 prompt ids are dropped, only the generated ids are decoded
    assert tokenizer.decoded.tolist() == [[7, 8]]


class _FakeWhisperProcessor:
    def __call__(self, audio, **kwargs):
        return types.SimpleNamespace(input_features=torch.zeros(1, 80, 3000), attention_mask=torch.ones(1, 3000))

    def batch_decode(self, tokens, **kwargs):
        return ["decoded"]


class _FakeWhisperModel:
    def __init__(self, is_multilingual):
        self.config = types.SimpleNamespace(max_source_positions=1500)
        self.generation_config = types.SimpleNamespace(is_multilingual=is_multilingual)
        self.generate_call = None

    def generate(self, **kwargs):
        self.generate_call = kwargs
        return torch.tensor([[1, 2]])


@pytest.mark.parametrize(
    "is_multilingual, language, expected_language, expected_task",
    [
        (True, "fr", "fr", "transcribe"),
        (True, None, None, "transcribe"),
        (False, "en", None, None),
        (False, None, None, None),
    ],
)
def test_whisper_language_and_task_follow_model_type(is_multilingual, language, expected_language, expected_task):
    model = _FakeWhisperModel(is_multilingual)

    assert _transcribe_whisper(model, _FakeWhisperProcessor(), np.zeros(16), language, 32) == "decoded"
    assert model.generate_call["language"] == expected_language
    assert model.generate_call["task"] == expected_task


class _FakeGenAIPipeline:
    last_generate_kwargs = None

    def __init__(self, model_id, device, **kwargs):
        pass

    def generate(self, audio, **kwargs):
        _FakeGenAIPipeline.last_generate_kwargs = kwargs
        return types.SimpleNamespace(texts=[" decoded "])


@pytest.mark.parametrize("model_type, expected_language", [("whisper", None), ("funasr", "en")])
def test_genai_asr_language_default_depends_on_model_type(model_type, expected_language, monkeypatch):
    monkeypatch.setattr("openvino_genai.ASRPipeline", _FakeGenAIPipeline, raising=False)
    monkeypatch.setattr(
        "whowhatbench.speech_recognition_model_wrappers.model_wrappers.get_model_type", lambda model_id: model_type
    )

    transcriber = ASRGenAITranscriber.create("model_dir")

    assert transcriber.transcribe(np.zeros(16, dtype=np.float32), 32) == "decoded"
    assert _FakeGenAIPipeline.last_generate_kwargs.get("language") == expected_language


@pytest.mark.parametrize(
    "export, eos_token_id, pad_token_id, language, decoded",
    [
        ("split", [151643, 151645], 151643, "", "language English<asr_text>decoded"),
        ("legacy", None, None, "", "language English<asr_text>decoded"),
        ("legacy", [151643, 151645], 151643, "English", "decoded"),
    ],
)
def test_qwen3_asr_optimum_transcribes_with_export_settings(export, eos_token_id, pad_token_id, language, decoded):
    model = _FakeSpeechSeq2Seq(torch.tensor([[1, 2, 3, 7, 8]]))
    model.generation_config = types.SimpleNamespace(eos_token_id=eos_token_id, pad_token_id=pad_token_id)
    if export == "split":
        model.audio_encoder = object()
    else:
        model.config = types.SimpleNamespace(decoder_start_token_id=0)
    processor = Mock()
    processor.apply_chat_template.return_value = "audio prompt"
    processor.return_value = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "input_features": torch.zeros(1, 128, 100),
        "feature_attention_mask": torch.ones(1, 100),
    }
    processor.tokenizer.pad_token_id = 151643
    processor.tokenizer.eos_token_id = 151645
    processor.batch_decode.return_value = [decoded]
    transcriber = Qwen3ASROptimumTranscriber.__new__(Qwen3ASROptimumTranscriber)
    transcriber.model, transcriber.processor, transcriber.language = model, processor, language
    audio = np.zeros(160, dtype=np.float32)

    assert transcriber.transcribe(audio, 32) == "decoded"
    assert processor.call_args.kwargs == {
        "text": "audio prompt" + (f"language {language}<asr_text>" if language else ""),
        "audio": audio,
        "sampling_rate": 16000,
        "return_tensors": "pt",
    }
    assert model.generate_call["max_new_tokens"] == 32
    assert model.generate_call["do_sample"] is False
    if export == "split":
        assert model.generate_call["input_ids"] is processor.return_value["input_ids"]
        assert "eos_token_id" not in model.generate_call
        assert "pad_token_id" not in model.generate_call
    else:
        assert model.generate_call["decoder_input_ids"] is processor.return_value["input_ids"]
        assert model.generate_call["attention_mask"] is processor.return_value["feature_attention_mask"]
        assert model.generate_call["decoder_start_token_id"] == 0
        if eos_token_id is None:
            assert model.generate_call["eos_token_id"] == [151643, 151645]
            assert model.generate_call["pad_token_id"] == 151643
        else:
            assert "eos_token_id" not in model.generate_call
            assert "pad_token_id" not in model.generate_call
    assert processor.batch_decode.call_args.args[0].tolist() == [[7, 8]]
    assert processor.batch_decode.call_args.kwargs == {"skip_special_tokens": True}


@pytest.mark.parametrize(
    "model_type, language, expected_language",
    [
        ("qwen3_asr", "", None),
        ("qwen3_asr", "Chinese", "Chinese"),
        ("funasr", "", "en"),
    ],
)
def test_asr_genai_uses_asr_pipeline(monkeypatch, model_type, language, expected_language):
    import openvino_genai
    from whowhatbench.speech_recognition_model_wrappers import model_wrappers

    pipeline = Mock()
    pipeline.generate.return_value = types.SimpleNamespace(texts=[" decoded "])
    pipeline_factory = Mock(return_value=pipeline)
    monkeypatch.setattr(openvino_genai, "ASRPipeline", pipeline_factory)
    monkeypatch.setattr(model_wrappers, "_get_asr_model_type", lambda _: model_type)

    transcriber = ASRGenAITranscriber.create("model_dir", "CPU", language=language)
    assert isinstance(transcriber, ASRGenAIPipelineTranscriber)
    assert pipeline_factory.call_args.args == ("model_dir", "CPU")

    audio = np.zeros(160, dtype=np.float32)
    assert transcriber.transcribe(audio, 32) == "decoded"
    assert pipeline.generate.call_args.args == (audio.tolist(),)
    expected_kwargs = {"max_new_tokens": 32}
    if expected_language:
        expected_kwargs["language"] = expected_language
    assert pipeline.generate.call_args.kwargs == expected_kwargs


@pytest.mark.parametrize("is_multilingual, expected_language", [(False, None), (True, "en")])
def test_genai_whisper_language_follows_model_config(is_multilingual, expected_language, monkeypatch):
    import openvino_genai
    from whowhatbench.speech_recognition_model_wrappers import model_wrappers

    pipeline = Mock()
    pipeline.get_generation_config.return_value = types.SimpleNamespace(is_multilingual=is_multilingual)
    pipeline.generate.return_value = types.SimpleNamespace(texts=[" decoded "])
    monkeypatch.setattr(openvino_genai, "ASRPipeline", Mock(return_value=pipeline))
    monkeypatch.setattr(model_wrappers, "_get_asr_model_type", lambda _: "whisper")

    transcriber = ASRGenAITranscriber.create("model_dir", "CPU", language="en")

    assert transcriber.transcribe(np.zeros(160, dtype=np.float32), 32) == "decoded"
    expected_kwargs = {"max_new_tokens": 32}
    if expected_language:
        expected_kwargs["language"] = expected_language
    assert pipeline.generate.call_args.kwargs == expected_kwargs


@pytest.mark.parametrize(
    "audio, peak",
    [
        (np.stack([np.ones(4800), -np.ones(4800)], axis=1), 0.0),  # the two channels cancel out
        (np.sin(np.arange(4800, dtype=np.float64) / 100.0), 1.0),
    ],
)
def test_to_mono_16k(audio, peak):
    resampled = to_mono_16k(audio, 48000)
    assert resampled.shape == (1600,)
    assert resampled.dtype == np.float32
    assert math.isclose(np.abs(resampled).max(), peak, abs_tol=1e-3)


def _alignment_frame(alignments):
    return pd.DataFrame(
        {"prompts": [str(i) for i in range(len(alignments))], "answers": [format_alignment(a) for a in alignments]}
    )


@pytest.mark.parametrize(
    "reference, hypothesis, similarity, mean_error_ms, max_error_ms",
    [
        ([("hi", 0.0, 0.08), ("there", 0.08, 0.4)], [("hi", 0.0, 0.08), ("there", 0.08, 0.4)], 1.0, 0.0, 0.0),
        # Exactly 1 ms apart is within the tolerance although 0.081 - 0.08 exceeds 0.001 in floating point.
        ([("hi", 0.08, 0.16)], [("hi", 0.081, 0.16)], 1.0, 0.5, 1.0),
        # 2 ms apart is outside the tolerance.
        ([("hi", 0.08, 0.16)], [("hi", 0.082, 0.16)], 1 / 2, 1.0, 2.0),
        # One boundary moved by one 80 ms timestamp bin.
        ([("hi", 0.0, 0.08), ("there", 0.08, 0.4)], [("hi", 0.0, 0.16), ("there", 0.08, 0.4)], 3 / 4, 20.0, 80.0),
        # A different word contributes no boundary errors but both its boundaries are unmatched.
        ([("hi", 0.0, 0.08), ("there", 0.08, 0.4)], [("hi", 0.0, 0.08), ("here", 0.08, 0.4)], 2 / 4, 0.0, 0.0),
        # A missing word counts as two unmatched boundaries.
        ([("hi", 0.0, 0.08), ("there", 0.08, 0.4)], [("hi", 0.0, 0.08)], 2 / 4, 0.0, 0.0),
        # An extra leading word does not shift the comparison of the following words.
        ([("hi", 0.0, 0.08), ("there", 0.08, 0.4)], [("oh", 0.0, 0.0), ("hi", 0.0, 0.08), ("there", 0.08, 0.4)], 4 / 6, 0.0, 0.0),
    ],
)
def test_alignment_similarity(reference, hypothesis, similarity, mean_error_ms, max_error_ms):
    aggregate, per_sample = AlignmentSimilarity().evaluate(
        _alignment_frame([reference]), _alignment_frame([hypothesis])
    )
    assert per_sample["similarity"] == [similarity]
    assert math.isclose(aggregate["similarity"], similarity)
    assert math.isclose(aggregate["mean_boundary_error_ms"], mean_error_ms, abs_tol=1e-9)
    assert math.isclose(aggregate["max_boundary_error_ms"], max_error_ms, abs_tol=1e-9)


@pytest.mark.parametrize(
    "hypothesis, first_mismatch, longest_run",
    [
        ([("a", 0.0, 0.1), ("b", 0.1, 0.2), ("c", 0.2, 0.3), ("d", 0.3, 0.4)], -1, 4),
        # "b" is shifted and "c" is replaced, so only "a" and "d" match.
        ([("a", 0.0, 0.1), ("b", 0.1, 0.25), ("x", 0.25, 0.3), ("d", 0.3, 0.4)], 1, 1),
        ([("a", 0.0, 0.1), ("c", 0.2, 0.3), ("d", 0.3, 0.4)], 1, 2),
    ],
)
def test_alignment_similarity_mismatch_position(hypothesis, first_mismatch, longest_run):
    reference = [("a", 0.0, 0.1), ("b", 0.1, 0.2), ("c", 0.2, 0.3), ("d", 0.3, 0.4)]
    _, per_sample = AlignmentSimilarity().evaluate(_alignment_frame([reference]), _alignment_frame([hypothesis]))
    assert per_sample["first_mismatch_word"] == [first_mismatch]
    assert per_sample["longest_matched_run"] == [longest_run]


def test_forced_alignment_evaluator_passes_transcript_and_language(tmp_path):
    aligner = Mock()
    aligner.align.side_effect = [[("hello", 0.0, 0.4)], [("world", 0.4, 0.8)]]
    test_data = {"prompts": ["a", "b"], "audio": [np.zeros(16), np.ones(16)], "transcripts": ["hello", "world"]}

    evaluator = ForcedAlignmentEvaluator(base_model=aligner, test_data=test_data, speech_language="Chinese")

    assert [c.args[1:] for c in aligner.align.call_args_list] == [("hello", "Chinese"), ("world", "Chinese")]
    gt_path = tmp_path / "gt.csv"
    evaluator.dump_gt(str(gt_path))
    per_prompt, aggregate = ForcedAlignmentEvaluator(gt_data=str(gt_path)).score(str(gt_path))
    assert per_prompt["similarity"].tolist() == [1.0, 1.0]
    assert aggregate["similarity"][0] == 1.0


def test_forced_alignment_language_falls_back_to_dataset_then_ground_truth(tmp_path):
    test_data = {"prompts": ["a"], "audio": [np.zeros(16)], "transcripts": ["hello"]}
    base = Mock()
    base.align.return_value = [("hello", 0.0, 0.4)]
    ForcedAlignmentEvaluator(base_model=base, test_data={**test_data, "speech_language": ["German"]}).dump_gt(
        str(tmp_path / "gt.csv")
    )
    assert base.align.call_args.args[2] == "German"

    target = Mock()
    target.align.return_value = [("hello", 0.0, 0.4)]
    ForcedAlignmentEvaluator(gt_data=str(tmp_path / "gt.csv"), test_data=test_data).score(target)
    assert target.align.call_args.args[2] == "German"


def test_forced_alignment_language_fallback_is_per_row(tmp_path):
    alignment = format_alignment([("hello", 0.0, 0.4)])
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame(
        {"prompts": ["a", "b"], "speech_language": ["English", "German"], "answers": [alignment] * 2}
    ).to_csv(gt_path, index=False)
    test_data = {
        "prompts": ["a", "b"],
        "audio": [np.zeros(16)] * 2,
        "transcripts": ["hello"] * 2,
        "speech_language": ["English", ""],
    }
    target = Mock()
    target.align.return_value = [("hello", 0.0, 0.4)]

    ForcedAlignmentEvaluator(gt_data=str(gt_path), test_data=test_data).score(target)

    assert [c.args[2] for c in target.align.call_args_list] == ["English", "German"]


def test_forced_alignment_score_checks_language(tmp_path):
    def write(name, language):
        path = tmp_path / name
        alignment = format_alignment([("hello", 0.0, 0.4)])
        pd.DataFrame({"prompts": ["a"], "speech_language": [language], "answers": [alignment]}).to_csv(
            path, index=False
        )
        return str(path)

    evaluator = ForcedAlignmentEvaluator(gt_data=write("gt.csv", "Japanese"))
    with pytest.raises(ValueError, match=r"languages do not match for audio ids: \['a'\]"):
        evaluator.score(write("english.csv", "English"))
    per_prompt, _ = evaluator.score(write("japanese.csv", "japanese"))
    assert per_prompt["similarity"].tolist() == [1.0]


def test_forced_alignment_score_compares_common_rows(tmp_path):
    def write(name, rows):
        path = tmp_path / name
        alignment = format_alignment([("hello", 0.0, 0.4)])
        pd.DataFrame({"prompts": rows, "answers": [alignment] * len(rows)}).to_csv(path, index=False)
        return str(path)

    per_prompt, _ = ForcedAlignmentEvaluator(gt_data=write("gt.csv", ["a"])).score(write("target.csv", ["a", "b"]))
    assert per_prompt["similarity"].tolist() == [1.0]


def test_forced_alignment_score_rejects_transcript_mismatch(tmp_path):
    def write(name, transcript):
        path = tmp_path / name
        alignment = format_alignment([("hello", 0.0, 0.4)])
        pd.DataFrame({"prompts": ["a"], "transcripts": [transcript], "answers": [alignment]}).to_csv(path, index=False)
        return str(path)

    evaluator = ForcedAlignmentEvaluator(gt_data=write("gt.csv", "hello"))
    with pytest.raises(ValueError, match=r"transcripts do not match for audio ids: \['a'\]"):
        evaluator.score(write("target.csv", "hello world"))


def test_forced_alignment_score_preserves_numeric_transcripts(tmp_path):
    def write(name, transcript):
        path = tmp_path / name
        alignment = format_alignment([("007", 0.0, 0.4)])
        pd.DataFrame({"prompts": ["a"], "transcripts": [transcript], "answers": [alignment]}).to_csv(path, index=False)
        return str(path)

    evaluator = ForcedAlignmentEvaluator(gt_data=write("gt.csv", "007"))
    per_prompt, aggregate = evaluator.score(write("target.csv", "007"))

    assert per_prompt["similarity"].tolist() == [1.0]
    assert aggregate["similarity"][0] == 1.0


def _split_export_model():
    model = Mock()
    model.language_model.embed_tokens.return_value = torch.zeros(1, 3, 4)
    model._process_audio_inputs.return_value = ("audio_features", "audio_lens")
    model._merge_audio_embeddings.return_value = "merged_embeddings"
    model._get_prefill_positions.return_value = ("positions", "rope_deltas")
    model.forward.return_value = "logits_output"
    return model


def test_optimum_thinker_prefill_call_sequence():
    model = _split_export_model()
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.ones_like(input_ids)

    output = OptimumThinker(model)(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_features="features",
        feature_attention_mask="feature_mask",
        ignored_processor_output=None,
    )

    assert output == "logits_output"
    model.language_model.embed_tokens.assert_called_once_with(input_ids)
    model._process_audio_inputs.assert_called_once_with("features", "feature_mask")
    merge_args = model._merge_audio_embeddings.call_args.args
    assert merge_args[0] is input_ids
    assert merge_args[2:] == ("audio_features", "audio_lens")
    model._get_prefill_positions.assert_called_once_with(attention_mask)
    model.forward.assert_called_once_with(
        inputs_embeds="merged_embeddings", attention_mask=attention_mask, position_ids="positions"
    )


def test_check_optimum_split_export_requires_split_export_and_private_methods():
    with pytest.raises(ValueError, match=r"requires the split export.*optimum-intel>=2.3.0"):
        check_optimum_split_export(types.SimpleNamespace())

    incomplete = types.SimpleNamespace(audio_encoder=object(), _process_audio_inputs=lambda: None)
    with pytest.raises(ValueError, match=r"lacks _merge_audio_embeddings, _get_prefill_positions"):
        check_optimum_split_export(incomplete)

    check_optimum_split_export(_split_export_model())
