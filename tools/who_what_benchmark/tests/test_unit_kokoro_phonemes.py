# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import openvino as ov
import pandas as pd
import pytest

from whowhatbench import tts_similarity
from whowhatbench.kokoro_phonemes import (
    ALPHABET_SUBSTITUTIONS,
    apply_alphabet_substitutions,
    is_phoneme_language,
    normalize_language,
    phonemize,
    split_ja_pitch_trace,
)
from whowhatbench.speech_generation_evaluator import (
    CONTENT_SCORE_COL,
    KOKORO_SPEAKER_EMB_SHAPE,
    KokoroModelWrapper,
    SpeechGenerationEvaluator,
    _prompt_language_key,
)
from whowhatbench.tts_similarity import CER_LANGUAGES, TTSSimilarityEvaluator
from whowhatbench.utils import normalize_cjk_text


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", "zh"),
        ("ZH", "zh"),
        (" zh ", "zh"),
        ("zh-cn", "zh"),
        ("zh-tw", "zh"),
        ("zh-hans", "zh"),
        ("cmn", "zh"),
        ("z", "zh"),
        ("ja", "ja"),
        ("jp", "ja"),
        ("ja-jp", "ja"),
        ("en-us", "en-us"),
        ("en-gb", "en-gb"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_language(language, expected):
    assert normalize_language(language) == expected


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", True),
        ("zh-cn", True),
        ("zh-tw", True),
        ("ja", True),
        ("jp", True),
        ("en-us", False),
        ("es", False),
        ("", False),
    ],
)
def test_is_phoneme_language(language, expected):
    assert is_phoneme_language(language) is expected


def test_alphabet_substitutions_cover_misaki_ja_gaps():
    # ASCII g -> IPA script g, and the precomposed palatal-hook letters -> base consonant + palatalisation mark.
    assert apply_alphabet_substitutions("gag") == "\u0261a\u0261"
    assert apply_alphabet_substitutions("\u1d84a") == "k\u02b2a"
    assert apply_alphabet_substitutions("\u01aba") == "t\u02b2a"
    # Symbols Kokoro already has are untouched.
    assert apply_alphabet_substitutions("\u0261a\u02b2") == "\u0261a\u02b2"
    for misaki_symbol, kokoro_symbol in ALPHABET_SUBSTITUTIONS.items():
        assert apply_alphabet_substitutions(misaki_symbol) == kokoro_symbol


def test_split_ja_pitch_trace_keeps_the_phoneme_half():
    # misaki returns phonemes followed by a same-length trace, and `j` is a legitimate phoneme as well as a trace char.
    assert split_ja_pitch_trace("ko\u0274n____") == "ko\u0274n"
    assert split_ja_pitch_trace("jjjj") == "jj"


def test_split_ja_pitch_trace_rejects_output_without_a_trace():
    with pytest.raises(ValueError, match="odd length"):
        split_ja_pitch_trace("ko\u0274ni")
    with pytest.raises(ValueError, match="no pitch trace"):
        split_ja_pitch_trace("ko\u0274ni\u02a8iwaAXCVBNML")


def test_phonemize_rejects_a_language_with_a_text_front_end():
    with pytest.raises(ValueError, match="covers zh and ja only"):
        phonemize("hello", "en-us")


def test_phonemize_zh_returns_a_payload_in_the_kokoro_alphabet():
    pytest.importorskip("misaki.zh", reason="needs misaki[zh]")
    phonemes = phonemize("\u4f60\u597d\uff0c\u4e16\u754c\u3002", "zh")
    assert phonemes.strip()
    # The substitutions are applied: Kokoro's alphabet has the IPA script g (U+0261), never an ASCII g. misaki's other
    # symbols for zh (n, i, x, a, u, j, e, \u02a8, \u0268, and the tone arrows) are shared with Kokoro's vocabulary.
    assert "g" not in phonemes


def test_phonemize_ja_maps_the_ascii_g_onto_the_kokoro_symbol():
    pytest.importorskip("misaki.ja", reason="needs misaki")
    pytest.importorskip("pyopenjtalk", reason="needs pyopenjtalk-plus")
    phonemes = phonemize("\u304c\u3063\u3053\u3046", "ja")
    assert phonemes.strip()
    assert "g" not in phonemes
    assert "\u0261" in phonemes


@pytest.mark.parametrize(
    ("language", "expected_whisper_language"),
    [("zh", "zh"), ("zh-cn", "zh"), ("zh-tw", "zh"), ("ja", "ja"), ("ja-jp", "ja"), ("en-us", "")],
)
def test_content_metric_language_selection(language, expected_whisper_language):
    evaluator = TTSSimilarityEvaluator(whisper_model="base", language=language)
    assert evaluator.whisper_language == expected_whisper_language


@pytest.mark.parametrize("whisper_model", ["base.en", "small.en-q5_1", "ggml-base.en.bin"])
def test_multilingual_whisper_is_required_for_cer_languages(whisper_model):
    for language in CER_LANGUAGES:
        with pytest.raises(ValueError, match="multilingual whisper model"):
            TTSSimilarityEvaluator(whisper_model=whisper_model, language=language)


@pytest.mark.parametrize("whisper_model", ["base", "small", "ggml-base.bin"])
def test_multilingual_whisper_is_accepted_for_cer_languages(whisper_model):
    for language in CER_LANGUAGES:
        evaluator = TTSSimilarityEvaluator(whisper_model=whisper_model, language=language)
        assert evaluator.whisper_language == language


def test_content_error_rate_switches_between_cer_and_wer():
    cjk = TTSSimilarityEvaluator(whisper_model="base", language="zh")
    name, value, norm_tgt, norm_ref = cjk.content_error_rate(
        "\u4f60\u597d\uff0c\u4e16\u754c\u3002", "\u4f60\u597d\uff0c\u4e16\u754c"
    )
    assert (name, value, norm_tgt, norm_ref) == ("CER", 0.0, "\u4f60\u597d\u4e16\u754c", "\u4f60\u597d\u4e16\u754c")
    # A partial mismatch: one missing character is 1/4 CER, while WER over the same pair would count the whole
    # (unsegmented) string as one error. This is what tells CER apart from WER numerically.
    name, value, _, _ = cjk.content_error_rate("\u4f60\u597d\u4e16", "\u4f60\u597d\u4e16\u754c")
    assert (name, value) == ("CER", 0.25)

    latin = TTSSimilarityEvaluator(whisper_model="base.en", language="en-us")
    name, value, norm_tgt, _ = latin.content_error_rate("Hello, world.", "Hello world")
    assert (name, value, norm_tgt) == ("WER", 0.0, "hello world")


def test_transcribe_always_forwards_the_speech_language_of_each_row():
    class _Segment:
        def __init__(self, text):
            self.text = text

    class _Whisper:
        def __init__(self):
            self.calls = []

        def transcribe(self, audio, **kwargs):
            self.calls.append(kwargs)
            return [_Segment(" \u4f60\u597d ")]

    audio = np.zeros(16000, dtype=np.float32)
    # pywhispercpp stores per-call kwargs on `self._params`, so even a non-CER row must pass "" to clear a
    # previous row's language instead of omitting the kwarg.
    for language, expected_kwargs in (
        ("zh", {"language": "zh"}),
        ("ja", {"language": "ja"}),
        ("en-us", {"language": ""}),
    ):
        evaluator = TTSSimilarityEvaluator(whisper_model="base", language=language)
        evaluator._whisper = _Whisper()
        assert evaluator.transcribe(audio, 16000) == "\u4f60\u597d"
        assert evaluator._whisper.calls == [expected_kwargs]


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", "zh"),
        ("zh-tw", "zh"),
        ("ja", "ja"),
        ("ja-jp", "ja"),
        ("en-us", "en"),
        ("es", "en"),
        ("", "en"),
        ("Chinese", "en"),  # Qwen3 passes a language name, not a Kokoro tag
    ],
)
def test_prompt_language_key(language, expected):
    prompt_data = {"en": {}, "zh": {}, "ja": {}}
    assert _prompt_language_key(language, prompt_data) == expected


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", "z"),
        ("zh-cn", "z"),
        ("zh-tw", "z"),
        ("zh-Hant", "z"),
        ("cmn", "z"),
        ("z", "z"),
        ("ja", "j"),
        ("ja-jp", "j"),
        ("jp", "j"),
        ("j", "j"),
        ("en-us", "a"),
        ("en-gb", "b"),
        ("pt-br", "p"),
        ("", "a"),
    ],
)
def test_kokoro_lang_code_normalization(language, expected):
    # The HF/Optimum reference wrapper must accept the same tags the GenAI phoneme path accepts.
    assert KokoroModelWrapper._normalize_kokoro_lang_code(language) == expected


def test_kokoro_lang_code_normalization_rejects_an_unsupported_language():
    with pytest.raises(ValueError, match="Unsupported Kokoro language"):
        KokoroModelWrapper._normalize_kokoro_lang_code("ko")


def test_normalize_cjk_text_drops_punctuation_and_spacing():
    assert (
        normalize_cjk_text("\u4f60\u597d\uff0c\u4e16\u754c\u3002 \u5929\u6c14\u6674\u6717\uff01")
        == "\u4f60\u597d\u4e16\u754c\u5929\u6c14\u6674\u6717"
    )
    # NFKC folds full-width digits and half-width katakana onto their normal forms, so they are not substitutions.
    assert normalize_cjk_text("\uff11\uff12\uff13") == "123"
    assert normalize_cjk_text("\uff76\uff9e") == normalize_cjk_text("\u30ac")
    # Japanese long-vowel and iteration marks are letters (Lm), not punctuation, so they survive.
    assert normalize_cjk_text("\u30e9\u30fc\u3081\u3093\u3001\u6642\u3005") == "\u30e9\u30fc\u3081\u3093\u6642\u3005"


def test_normalize_cjk_text_folds_traditional_chinese_only_when_asked():
    pytest.importorskip("opencc")
    simplified = "欢迎使用这个语音质量"
    traditional = "歡迎使用這個語音質量"
    assert normalize_cjk_text(traditional, simplify_chinese=True) == simplified
    assert normalize_cjk_text(simplified, simplify_chinese=True) == simplified
    # off by default: the fold is opt-in, so Japanese kanji are never rewritten
    assert normalize_cjk_text(traditional) == traditional


def test_zh_content_score_ignores_script_but_ja_is_untouched():
    pytest.importorskip("opencc")
    evaluator = TTSSimilarityEvaluator.__new__(TTSSimilarityEvaluator)
    evaluator.language, evaluator.whisper_language = "zh", "zh"
    evaluator.whisper_model_name = "base"
    name, value, norm_tgt, norm_ref = evaluator.content_error_rate(
        "欢迎使用这个语音质量", "歡迎使用這個語音質量", language="zh"
    )
    assert (name, value) == ("CER", 0.0)
    assert norm_tgt == norm_ref
    # a genuine one-character difference still counts
    _, value, _, _ = evaluator.content_error_rate("欢迎使用这个语音质量", "歡迎使用這個語音質里", language="zh")
    assert value == pytest.approx(1 / 10)
    evaluator.language, evaluator.whisper_language = "ja", "ja"
    _, value, _, _ = evaluator.content_error_rate("国語", "國語", language="ja")
    assert value == pytest.approx(0.5)


class _FakeKokoroPipeline:
    def __init__(self, model_dir=None):
        if model_dir is not None:
            self.model_dir = model_dir
        self.calls = []

    def get_speaker_embedding_shape(self):
        return KOKORO_SPEAKER_EMB_SHAPE

    def generate(self, prompt, speaker_embedding=None, **generation_properties):
        self.calls.append((prompt, speaker_embedding, generation_properties))
        speech = type("_Speech", (), {"data": np.zeros(4, dtype=np.float32)})()
        return type("_Result", (), {"speeches": [speech]})()


def _write_model_config(model_dir, config: dict):
    """Write the model metadata a Kokoro export ships (mirrors what C++ resolve_backend reads)."""
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _write_voice_pack(model_dir, voice="x"):
    voices = model_dir / "voices"
    voices.mkdir(parents=True, exist_ok=True)
    np.zeros(int(np.prod(KOKORO_SPEAKER_EMB_SHAPE)), dtype=np.float32).tofile(voices / f"{voice}.bin")


def _wrap(pipeline):
    from whowhatbench.speech_generation_evaluator import GenAIKokoroSpeechWrapper

    return GenAIKokoroSpeechWrapper(pipeline)


@pytest.mark.parametrize(
    ("language", "expected_language", "expect_phonemes"),
    [
        ("zh", "zh", True),
        ("zh-cn", "zh", True),
        ("ja", "ja", True),
        ("en-us", "en-us", False),
        ("es", "es", False),
    ],
)
def test_genai_gen_speech_sends_phonemes_only_for_zh_and_ja(
    tmp_path, monkeypatch, language, expected_language, expect_phonemes
):
    from whowhatbench import speech_generation_evaluator as sge
    from whowhatbench import wwb

    _write_model_config(tmp_path, {"model_type": "kokoro"})
    _write_voice_pack(tmp_path)
    pipeline = _FakeKokoroPipeline(tmp_path)
    monkeypatch.setattr(sge, "phonemize", lambda text, lang: f"<{lang}>:{text}")

    # No speaker_embedding: the real voice-pack branch has to load voices/x.bin and hand the pipeline a
    # KOKORO_SPEAKER_EMB_SHAPE tensor.
    wwb.genai_gen_speech(_wrap(pipeline), "\u4f60\u597d", language=language, voice="x")

    prompt, speaker_embedding, properties = pipeline.calls[-1]
    assert tuple(speaker_embedding.shape) == KOKORO_SPEAKER_EMB_SHAPE
    assert properties["language"] == expected_language
    if expect_phonemes:
        assert properties["input_type"] == "phonemes"
        assert prompt == f"<{expected_language}>:\u4f60\u597d"
    else:
        assert "input_type" not in properties
        assert prompt == "\u4f60\u597d"


def test_genai_gen_speech_leaves_an_unwrapped_model_alone(monkeypatch):
    from whowhatbench import speech_generation_evaluator as sge
    from whowhatbench import wwb

    pipeline = _FakeKokoroPipeline()
    monkeypatch.setattr(sge, "phonemize", lambda text, lang: f"<{lang}>:{text}")

    # Only a model that the loader recognized as Kokoro is wrapped, so the phoneme path must not engage here.
    wwb.genai_gen_speech(pipeline, "\u4f60\u597d", language="zh")

    prompt, _, properties = pipeline.calls[-1]
    assert "input_type" not in properties
    assert prompt == "\u4f60\u597d"


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"model_type": "kokoro"}, True),
        ({"export_model_type": "kokoro"}, True),
        ({"architectures": ["KokoroForTextToSpeech"]}, True),
        ({"vocab": {"a": 0}}, True),
        ({"model_type": "speecht5"}, False),
        ({"architectures": ["SpeechT5ForTextToSpeech"]}, False),
    ],
)
def test_is_kokoro_genai_model_reads_config_json(tmp_path, config, expected):
    from whowhatbench.speech_generation_evaluator import is_kokoro_genai_model

    if expected and config.get("vocab") is not None:
        # The C++ backend needs both markers: a Kokoro-style vocab and the exported model graph.
        (tmp_path / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    _write_model_config(tmp_path, config)

    model = type("_Model", (), {"model_dir": str(tmp_path)})()
    assert is_kokoro_genai_model(model) is expected


def test_is_kokoro_genai_model_reads_a_config_object(tmp_path):
    from whowhatbench.speech_generation_evaluator import is_kokoro_genai_model

    class _Config:
        model_type = "kokoro"

    assert is_kokoro_genai_model(type("_Model", (), {"config": _Config()})())
    assert is_kokoro_genai_model(type("_Model", (), {"config": {"export_model_type": "Kokoro"}})())
    # A voice pack on its own is not Kokoro evidence, and neither is a missing config.
    _write_voice_pack(tmp_path)
    assert is_kokoro_genai_model(_FakeKokoroPipeline(tmp_path)) is False


def test_is_kokoro_genai_model_is_false_without_any_metadata():
    from whowhatbench.speech_generation_evaluator import is_kokoro_genai_model

    assert is_kokoro_genai_model(_FakeKokoroPipeline()) is False


@pytest.mark.parametrize(
    ("language", "expected_language"),
    [("zh", "zh"), ("ja", "ja"), ("zh-tw", "zh"), ("ja-jp", "ja")],
)
def test_genai_gen_speech_phonemizes_a_kokoro_export_without_voice_packs(
    tmp_path, monkeypatch, language, expected_language
):
    from whowhatbench import speech_generation_evaluator as sge
    from whowhatbench import wwb

    _write_model_config(tmp_path, {"model_type": "kokoro"})
    pipeline = _FakeKokoroPipeline(tmp_path)
    monkeypatch.setattr(sge, "phonemize", lambda text, lang: f"<{lang}>:{text}")

    # No voices/ directory and an explicit speaker embedding: the embedding must be forwarded as-is
    # (no voice-pack lookup) while the wrapper still sends phonemes.
    wwb.genai_gen_speech(
        _wrap(pipeline),
        "\u4f60\u597d",
        speaker_embedding=np.zeros(KOKORO_SPEAKER_EMB_SHAPE, dtype=np.float32),
        language=language,
    )

    prompt, speaker_embedding, properties = pipeline.calls[-1]
    assert isinstance(speaker_embedding, ov.Tensor)
    assert properties["language"] == expected_language
    assert properties["input_type"] == "phonemes"
    assert prompt == f"<{expected_language}>:\u4f60\u597d"


def test_loader_wraps_only_a_kokoro_export(tmp_path, monkeypatch):
    import openvino_genai

    from whowhatbench import model_loaders
    from whowhatbench.speech_generation_evaluator import GenAIKokoroSpeechWrapper

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise OSError("no HF config")

    monkeypatch.setattr(model_loaders, "AutoConfig", _FakeAutoConfig)
    monkeypatch.setattr(openvino_genai, "Text2SpeechPipeline", lambda *args, **kwargs: _FakeKokoroPipeline())

    _write_model_config(tmp_path, {"model_type": "speecht5"})
    assert not isinstance(model_loaders.load_speech_generation_genai_pipeline(str(tmp_path)), GenAIKokoroSpeechWrapper)

    _write_model_config(tmp_path, {"model_type": "kokoro"})
    wrapped = model_loaders.load_speech_generation_genai_pipeline(str(tmp_path))
    assert isinstance(wrapped, GenAIKokoroSpeechWrapper)
    assert wrapped.model_dir == str(tmp_path)


def test_default_voice_and_whisper_model_follow_the_language():
    from whowhatbench.kokoro_phonemes import default_voice
    from whowhatbench.tts_similarity import default_whisper_model

    assert [default_voice(lang) for lang in ("zh", "zh-tw", "ja", "ja-jp", "en-us", "")] == [
        "zf_xiaobei",
        "zf_xiaobei",
        "jf_alpha",
        "jf_alpha",
        "",
        "",
    ]
    assert [default_whisper_model(lang) for lang in ("zh", "zh-cn", "ja", "en-us", "")] == [
        "base",
        "base",
        "base",
        "base.en",
        "base.en",
    ]


def test_evaluator_picks_the_voice_from_the_language(tmp_path):
    """`--speech-language zh` alone selects the zh voice; an explicit `--speech-voice` wins."""
    from whowhatbench import speech_generation_evaluator as sge

    voices = []

    def generate(model, prompt, voice="", **kwargs):
        voices.append(voice)
        return np.zeros(8, dtype=np.float32), 24000, ""

    class _Model:
        @staticmethod
        def default_speech_voice(language):
            return {"zh": "zf_xiaobei"}.get(language, "")

    for language, speech_voice, expected in (
        ("zh", "", "zf_xiaobei"),
        ("en-us", "", ""),
        ("zh", "mine", "mine"),
    ):
        voices.clear()
        sge.SpeechGenerationEvaluator(
            base_model=_Model(),
            gt_data=str(tmp_path / f"{language}.csv"),
            test_data=["one prompt"],
            gen_speech_fn=generate,
            speech_language=language,
            speech_voice=speech_voice,
        )
        assert voices == [expected]


@pytest.mark.parametrize(
    ("language", "expected"),
    [("zh", "base"), ("zh-cn", "base"), ("ja", "base"), ("en-us", "base.en"), ("", "base.en")],
)
def test_unrequested_whisper_model_follows_the_language(language, expected):
    assert TTSSimilarityEvaluator(language=language).whisper_model_name == expected


def test_unrequested_whisper_model_is_chosen_afresh_for_every_run():
    evaluator = TTSSimilarityEvaluator(language="")
    evaluator.prepare(["en-us"])
    assert evaluator.whisper_model_name == "base.en"
    evaluator.prepare(["en-us", "ja"])
    assert evaluator.whisper_model_name == "base"
    # a later English-only run on the same evaluator does not stay on the multilingual model
    evaluator.prepare(["en-us", None])
    assert evaluator.whisper_model_name == "base.en"


def test_switching_the_whisper_model_drops_the_model_that_was_already_loaded():
    evaluator = TTSSimilarityEvaluator(language="")
    evaluator._whisper = object()  # stands in for a loaded base.en
    evaluator.prepare(["en-us"])
    assert evaluator._whisper is not None  # nothing changed: the loaded model is kept
    evaluator.prepare(["zh"])
    assert evaluator._whisper is None
    # the per-call fallback for callers that use evaluate() directly drops it as well
    direct = TTSSimilarityEvaluator(language="")
    direct._whisper = object()
    direct._resolve_language("ja")
    assert direct.whisper_model_name == "base"
    assert direct._whisper is None


def test_requested_english_only_whisper_model_is_still_rejected_for_a_zh_row():
    evaluator = TTSSimilarityEvaluator(whisper_model="base.en", language="")
    with pytest.raises(ValueError, match="multilingual whisper model"):
        evaluator._resolve_language("zh")


def test_csv_row_languages_select_the_multilingual_whisper_model(tmp_path, monkeypatch):
    """No global language, zh/ja only in the CSV `speech_language` column, no whisper model requested."""
    _stub_tts_audio(monkeypatch)
    gt_rows = [{"prompts": "\u4f60\u597d", "audio": "ref.wav", "speech_language": "zh"}]
    pred_rows = [{"prompts": "\u4f60\u597d", "audio": "tgt.wav", "speech_language": "zh"}]
    evaluator = SpeechGenerationEvaluator(base_model=None, gt_data=_write_evaluator_csv(tmp_path / "gt.csv", gt_rows))
    # the row languages are only applied by score()
    assert evaluator._evaluator.whisper_model_name == "base.en"

    # Model loading is replaced by a fake, so only the choice of model name is under test.
    monkeypatch.setattr(
        TTSSimilarityEvaluator,
        "whisper",
        property(lambda self: _FakeWhisper(["\u4f60\u597d", "\u4f60\u597d"])),
    )
    per_prompt, _ = evaluator.score(_write_evaluator_csv(tmp_path / "pred.csv", pred_rows))
    assert evaluator._evaluator.whisper_model_name == "base"
    assert per_prompt[CONTENT_SCORE_COL].iloc[0] == 1.0


class _FakeWhisper:
    """Records the per-call whisper kwargs and replays scripted transcripts (target first, then reference)."""

    def __init__(self, transcripts: list[str]):
        self.calls: list[dict] = []
        self._transcripts = list(transcripts)

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return [type("_Segment", (), {"text": self._transcripts.pop(0)})()]


class _StatefulWhisper:
    """Mimics pywhispercpp `Model._set_params`: a passed `language` is kept on the model for later calls, and a call
    that omits the kwarg keeps whatever the previous call left behind."""

    def __init__(self, transcripts: list[str]):
        self.calls: list[dict] = []
        self.effective: list[str | None] = []
        self._language = None
        self._transcripts = list(transcripts)

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if "language" in kwargs:
            self._language = kwargs["language"]
        self.effective.append(self._language)
        return [type("_Segment", (), {"text": self._transcripts.pop(0)})()]


def _write_evaluator_csv(path, rows: list[dict]) -> str:
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def _stub_tts_audio(monkeypatch):
    """Keep evaluate() cheap: identical synthetic audio on both sides, and a fixed speaker score."""
    monkeypatch.setattr(tts_similarity, "load_audio_mono", lambda path: (np.zeros(8000, dtype=np.float32), 16000))
    monkeypatch.setattr(
        tts_similarity.TTSSimilarityEvaluator,
        "compute_speaker_similarity",
        lambda self, target, reference, sr: 1.0,
    )


def _score_two_rows(
    tmp_path, monkeypatch, gt_rows, pred_rows, whisper_model, speech_language, transcripts, whisper_cls=_FakeWhisper
):
    evaluator = SpeechGenerationEvaluator(
        base_model=None,
        gt_data=_write_evaluator_csv(tmp_path / "gt.csv", gt_rows),
        whisper_model=whisper_model,
        speech_language=speech_language,
    )
    evaluator._evaluator._whisper = whisper_cls(transcripts)
    per_prompt, _ = evaluator.score(_write_evaluator_csv(tmp_path / "pred.csv", pred_rows))
    return evaluator, per_prompt


def test_score_uses_the_speech_language_of_each_row(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)

    gt_rows = [
        {"prompts": "hello world", "audio": "ref0.wav", "speech_language": "en-us"},
        {"prompts": "\u4f60\u597d", "audio": "ref1.wav", "speech_language": "zh"},
    ]
    pred_rows = [
        {"prompts": "hello world", "audio": "tgt0.wav", "speech_language": "en-us"},
        {"prompts": "\u4f60\u597d", "audio": "tgt1.wav", "speech_language": "zh"},
    ]
    # Transcripts differ by one word in row 0 (WER 0.5 -> content 0.0) and by one character in row 1 (CER 0.25 ->
    # content ~0.29). Scoring row 1 with WER would give 0.0, so the two rows cannot be confused.
    transcripts = ["hello world foo", "hello world", "\u4f60\u597d\u4e16", "\u4f60\u597d\u4e16\u754c"]

    evaluator, per_prompt = _score_two_rows(tmp_path, monkeypatch, gt_rows, pred_rows, "base", "", transcripts)

    assert evaluator._evaluator._whisper.calls == [
        {"language": ""},
        {"language": ""},
        {"language": "zh"},
        {"language": "zh"},
    ]
    assert per_prompt[CONTENT_SCORE_COL].iloc[0] == 0.0
    assert per_prompt[CONTENT_SCORE_COL].iloc[1] == pytest.approx(1 - 0.25 / 0.35, abs=1e-6)


def test_a_cer_row_does_not_leave_its_whisper_language_for_later_rows(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)

    # pywhispercpp keeps `self._params` between transcribe() calls, so pinning language="zh" for row 0 used to leave
    # whisper decoding Chinese for row 1 as well. Every call must carry its own row language ("" for non-CER rows,
    # which is pywhispercpp's auto-detect default), so scoring must not depend on row order.
    gt_rows = [
        {"prompts": "\u4f60\u597d", "audio": "ref0.wav", "speech_language": "zh"},
        {"prompts": "hello world", "audio": "ref1.wav", "speech_language": "en-us"},
    ]
    pred_rows = [
        {"prompts": "\u4f60\u597d", "audio": "tgt0.wav", "speech_language": "zh"},
        {"prompts": "hello world", "audio": "tgt1.wav", "speech_language": "en-us"},
    ]
    # Row 0 matches on both sides (CER 0 -> content 1.0); row 1 has one extra word on the target (WER 0.5 -> 0.0).
    transcripts = ["\u4f60\u597d", "\u4f60\u597d", "hello world foo", "hello world"]

    evaluator, per_prompt = _score_two_rows(
        tmp_path, monkeypatch, gt_rows, pred_rows, "base", "", transcripts, whisper_cls=_StatefulWhisper
    )

    # The en-us row resets the language instead of inheriting "zh" from the row before it.
    assert evaluator._evaluator._whisper.effective == ["zh", "zh", "", ""]
    assert evaluator._evaluator._whisper.calls == [
        {"language": "zh"},
        {"language": "zh"},
        {"language": ""},
        {"language": ""},
    ]
    assert per_prompt[CONTENT_SCORE_COL].iloc[0] == 1.0
    assert per_prompt[CONTENT_SCORE_COL].iloc[1] == 0.0


def test_generate_data_saves_the_effective_speech_language(tmp_path):
    evaluator = SpeechGenerationEvaluator(
        base_model=None,
        gt_data=_write_evaluator_csv(tmp_path / "gt.csv", [{"prompts": "p0", "audio": "ref0.wav"}]),
        test_data={"prompts": ["p0", "p1"], "speech_language": ["en-us", ""]},
        whisper_model="base",
        speech_language="zh",
    )
    languages = []

    def _gen(model, prompt, **kwargs):
        languages.append(kwargs["language"])
        return np.zeros(1600, dtype=np.float32), 16000, ""

    data = evaluator._generate_data(object(), gen_speech_fn=_gen, audio_dir=str(tmp_path / "reference"))

    assert languages == ["en-us", "zh"]
    assert list(data["speech_language"]) == ["en-us", "zh"]


def test_score_raises_when_a_row_language_needs_a_multilingual_whisper(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)

    gt_rows = [{"prompts": "\u4f60\u597d", "audio": "ref0.wav", "speech_language": "zh"}]
    pred_rows = [{"prompts": "\u4f60\u597d", "audio": "tgt0.wav", "speech_language": "zh"}]

    # The evaluator was built with no language, so its constructor cannot catch this: base.en cannot transcribe the
    # zh row, and failing with a clear message beats silently scoring an empty transcript.
    with pytest.raises(ValueError, match="multilingual whisper model"):
        _score_two_rows(tmp_path, monkeypatch, gt_rows, pred_rows, "base.en", "", ["\u4f60\u597d", "\u4f60\u597d"])


def test_score_falls_back_to_the_evaluator_language_for_csvs_without_one(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)

    # Saved CSVs predating the speech_language column keep working through the evaluator-level language.
    gt_rows = [{"prompts": "\u4f60\u597d", "audio": "ref0.wav"}]
    pred_rows = [{"prompts": "\u4f60\u597d", "audio": "tgt0.wav"}]
    transcripts = ["\u4f60\u597d\u4e16", "\u4f60\u597d\u4e16\u754c"]

    evaluator, per_prompt = _score_two_rows(tmp_path, monkeypatch, gt_rows, pred_rows, "base", "zh", transcripts)

    assert evaluator._evaluator._whisper.calls == [{"language": "zh"}, {"language": "zh"}]
    assert per_prompt[CONTENT_SCORE_COL].iloc[0] == pytest.approx(1 - 0.25 / 0.35, abs=1e-6)


def test_evaluate_tts_similarity_positional_call_stays_verbose(monkeypatch):
    calls = {}

    def _fake_evaluate(self, target_path, reference_path, verbose=False, language=None):
        calls["paths"] = (target_path, reference_path)
        calls["verbose"] = verbose
        calls["evaluator_language"] = self.language
        return tts_similarity.Scores(speaker=1.0, content=1.0, duration=1.0, acoustic=1.0, overall=1.0)

    monkeypatch.setattr(tts_similarity.TTSSimilarityEvaluator, "evaluate", _fake_evaluate)

    scores = tts_similarity.evaluate_tts_similarity("t.wav", "r.wav", "base", None, True)

    assert calls["paths"] == ("t.wav", "r.wav")
    assert calls["verbose"] is True
    assert calls["evaluator_language"] == ""
    assert scores.overall == 1.0


class _RecordingWhisper(_FakeWhisper):
    """Replays scripted transcripts and records which whisper model name each transcription ran under."""

    def __init__(self, transcripts, evaluator, used):
        super().__init__(transcripts)
        self._evaluator, self._used = evaluator, used

    def transcribe(self, audio, **kwargs):
        self._used.append(self._evaluator.whisper_model_name)
        return super().transcribe(audio, **kwargs)


def _mixed_rows(languages):
    text = {"en-us": "hello world", "zh": "\u4f60\u597d"}
    gt_rows = [
        {"prompts": text[lang], "audio": f"ref{i}.wav", "speech_language": lang} for i, lang in enumerate(languages)
    ]
    pred_rows = [
        {"prompts": text[lang], "audio": f"tgt{i}.wav", "speech_language": lang} for i, lang in enumerate(languages)
    ]
    return text, gt_rows, pred_rows


@pytest.mark.parametrize("languages", [["en-us", "zh"], ["zh", "en-us"]])
def test_mixed_language_csv_uses_one_whisper_model_whatever_the_row_order(tmp_path, monkeypatch, languages):
    """An English row must not get `base.en` before the first zh row and `base` after it."""
    _stub_tts_audio(monkeypatch)
    text, gt_rows, pred_rows = _mixed_rows(languages)
    evaluator = SpeechGenerationEvaluator(base_model=None, gt_data=_write_evaluator_csv(tmp_path / "gt.csv", gt_rows))

    used = []
    # One shared queue, so each row is scored with its own scripted transcripts (target first, then reference).
    shared = _RecordingWhisper([text[lang] for lang in languages for _ in range(2)], evaluator._evaluator, used)
    monkeypatch.setattr(TTSSimilarityEvaluator, "whisper", property(lambda self: shared))
    per_prompt, _ = evaluator.score(_write_evaluator_csv(tmp_path / "pred.csv", pred_rows))
    assert used == ["base"] * 4
    assert list(per_prompt[CONTENT_SCORE_COL]) == [1.0, 1.0]


def test_requested_english_only_model_fails_before_scoring_a_zh_row(tmp_path, monkeypatch):
    _stub_tts_audio(monkeypatch)
    _, gt_rows, pred_rows = _mixed_rows(["en-us", "zh"])
    evaluator = SpeechGenerationEvaluator(
        base_model=None, gt_data=_write_evaluator_csv(tmp_path / "gt.csv", gt_rows), whisper_model="base.en"
    )
    used = []
    shared = _RecordingWhisper(["x"] * 4, evaluator._evaluator, used)
    monkeypatch.setattr(TTSSimilarityEvaluator, "whisper", property(lambda self: shared))
    with pytest.raises(ValueError, match="multilingual whisper model"):
        evaluator.score(_write_evaluator_csv(tmp_path / "pred.csv", pred_rows))
    assert used == []  # raised before the English row was transcribed


def test_requested_english_only_model_ignores_an_unscored_zh_ground_truth_row(tmp_path, monkeypatch):
    """Only paired rows count: a zh ground-truth row with no prediction must not reject `base.en`."""
    _stub_tts_audio(monkeypatch)
    _, gt_rows, pred_rows = _mixed_rows(["en-us", "zh"])
    evaluator = SpeechGenerationEvaluator(
        base_model=None, gt_data=_write_evaluator_csv(tmp_path / "gt.csv", gt_rows), whisper_model="base.en"
    )
    used = []
    shared = _RecordingWhisper(["hello world"] * 2, evaluator._evaluator, used)
    monkeypatch.setattr(TTSSimilarityEvaluator, "whisper", property(lambda self: shared))
    evaluator.score(_write_evaluator_csv(tmp_path / "pred.csv", pred_rows[:1]))
    assert used == ["base.en"] * 2


def test_requested_english_only_model_is_accepted_when_every_row_overrides_the_global_language(tmp_path, monkeypatch):
    """`--speech-language zh` with `base.en` is fine if all scored rows say en-us."""
    _stub_tts_audio(monkeypatch)
    gt_rows = [{"prompts": "hello world", "audio": "ref0.wav", "speech_language": "en-us"}]
    pred_rows = [{"prompts": "hello world", "audio": "tgt0.wav", "speech_language": "en-us"}]
    evaluator = SpeechGenerationEvaluator(
        base_model=None,
        gt_data=_write_evaluator_csv(tmp_path / "gt.csv", gt_rows),
        whisper_model="base.en",
        speech_language="zh",
    )
    used = []
    shared = _RecordingWhisper(["hello world"] * 2, evaluator._evaluator, used)
    monkeypatch.setattr(TTSSimilarityEvaluator, "whisper", property(lambda self: shared))
    evaluator.score(_write_evaluator_csv(tmp_path / "pred.csv", pred_rows))
    assert used == ["base.en"] * 2


@pytest.mark.parametrize("rows", [["en-us", None], [None, "en-us"]])
def test_prepare_resolves_a_none_row_language_to_the_evaluator_language(rows):
    """For an evaluator built for zh, None means zh: both row orders choose `base`."""
    evaluator = TTSSimilarityEvaluator(language="zh")
    assert evaluator.whisper_model_name == "base"
    evaluator.prepare(rows)
    assert evaluator.whisper_model_name == "base"
    english = TTSSimilarityEvaluator(language="en-us")
    english.prepare(rows)
    assert english.whisper_model_name == "base.en"


def test_a_none_language_call_is_checked_against_the_current_model():
    """After an English-only run picked `base.en`, a call that keeps the evaluator's zh language must not use it."""
    evaluator = TTSSimilarityEvaluator(language="zh")
    evaluator.prepare(["en-us"])
    assert evaluator.whisper_model_name == "base.en"
    assert evaluator._resolve_language(None) == ("zh", "zh")
    assert evaluator.whisper_model_name == "base"


def test_row_language_precedence_and_row_bounds_decide_the_whisper_model(tmp_path, monkeypatch):
    """A zh row beyond the scored rows, or a gt zh overridden by an en-us prediction, must not pull in `base`."""
    _stub_tts_audio(monkeypatch)
    gt_rows = [
        {"prompts": "hello world", "audio": "ref0.wav", "speech_language": "zh"},
        {"prompts": "\u4f60\u597d", "audio": "ref1.wav", "speech_language": "zh"},
    ]
    pred_rows = [{"prompts": "hello world", "audio": "tgt0.wav", "speech_language": "en-us"}]
    evaluator = SpeechGenerationEvaluator(base_model=None, gt_data=_write_evaluator_csv(tmp_path / "gt.csv", gt_rows))
    used = []
    shared = _RecordingWhisper(["hello world"] * 2, evaluator._evaluator, used)
    monkeypatch.setattr(TTSSimilarityEvaluator, "whisper", property(lambda self: shared))
    evaluator.score(_write_evaluator_csv(tmp_path / "pred.csv", pred_rows))
    # one scored row (index 0) whose effective language is the prediction's en-us
    assert used == ["base.en"] * 2
