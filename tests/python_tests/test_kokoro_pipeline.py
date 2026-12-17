# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tests for Kokoro Text-to-Speech pipeline.

This test module validates both optimum and openvino_genai Kokoro pipelines
with a dynamically-generated tiny random model to minimize external dependencies.
"""

import logging
import os
from pathlib import Path

import numpy as np
import pytest

import openvino as ov
import openvino_genai as ov_genai
from optimum.intel import OVModelForTextToSpeechSeq2Seq
from utils.constants import get_ov_cache_converted_models_dir
from utils.kokoro_test_assets import prepare_tiny_g2p_model_path
from utils.kokoro_test_assets import prepare_tiny_g2p_ov_path
from utils.kokoro_test_assets import prepare_tiny_kokoro_model_path
from utils.kokoro_test_assets import prepare_tiny_kokoro_ov_path

logger = logging.getLogger(__name__)


def _configure_espeak_from_venv() -> None:
    """
    Point the C++ misaki espeak fallback at the DLL and data directory that
    come bundled with the ``espeakng_loader`` Python package (installed as a
    transitive dependency of ``misaki``).  This is necessary on CI machines
    where espeak-ng is not installed in a system location.

    Sets two environment variables **only if they are not already set**:
    * ``MISAKI_ESPEAK_LIBRARY`` – absolute path to the espeak-ng shared library
      (read by ``kokoro_tts_model.cpp`` via ``std::getenv``).
    * ``ESPEAK_DATA_PATH`` – directory containing ``espeak-ng-data/``
      (read by the espeak-ng runtime itself during ``espeak_Initialize``).
    """
    try:
        import espeakng_loader  # type: ignore[import]
    except ImportError:
        logger.debug("espeakng_loader not available; skipping espeak env setup")
        return

    lib_path = espeakng_loader.get_library_path()
    data_path = espeakng_loader.get_data_path()

    if "MISAKI_ESPEAK_LIBRARY" not in os.environ:
        os.environ["MISAKI_ESPEAK_LIBRARY"] = lib_path
        logger.debug("Set MISAKI_ESPEAK_LIBRARY=%s", lib_path)

    if "ESPEAK_DATA_PATH" not in os.environ:
        os.environ["ESPEAK_DATA_PATH"] = data_path
        logger.debug("Set ESPEAK_DATA_PATH=%s", data_path)


# Configure espeak at import time so the env vars are in place before the
# first openvino_genai.Text2SpeechPipeline is constructed.
_configure_espeak_from_venv()


SAMPLE_RATE = 24000

MULTILINGUAL_PROMPT_CASES = [
    ("Hello this is a short speech generation test.", "en-us"),
    ("Today we analyse colour and flavour.", "en-gb"),
    ("Hola esto es una prueba de voz sintetica.", "es"),
    ("Bonjour ceci est un test de synthese vocale.", "fr-fr"),
    ("नमस्ते यह वाक संश्लेषण परीक्षण है।", "hi"),
    ("Ciao questo e un test di sintesi vocale.", "it"),
    ("Ola isto e um teste de sintese de voz.", "pt-br"),
]
MULTILINGUAL_CASE_IDS = [f"multilingual-{language}" for _, language in MULTILINGUAL_PROMPT_CASES]


def _to_optimum_lang_code(language: str) -> str:
    """Map GenAI language variants to Kokoro KPipeline lang_code values."""
    mapping = {
        "en-us": "a",
        "en-gb": "b",
    }
    return mapping.get(language, language)


@pytest.fixture(scope="module")
def tiny_kokoro_model_path() -> Path:
    """
    Fixture that generates a tiny random Kokoro model for testing.

    Uses atomic download pattern for thread-safe test parallelization.
    Caches the model across test runs.
    """
    models_dir = get_ov_cache_converted_models_dir()
    return prepare_tiny_kokoro_model_path(models_dir)


@pytest.fixture(scope="module")
def tiny_kokoro_ov_path(tiny_kokoro_model_path: Path) -> Path:
    """
    Fixture that exports the tiny Kokoro model to OpenVINO format.

    Caches the exported model to avoid repeated exports in tests.
    """
    models_dir = get_ov_cache_converted_models_dir()
    return prepare_tiny_kokoro_ov_path(models_dir, tiny_kokoro_model_path)


@pytest.fixture(scope="module")
def speaker_embedding_tensor(tiny_kokoro_ov_path: Path):
    """
    Fixture that provides a speaker embedding tensor suitable for inference.

    For the tiny model, load the exported deterministic voice pack so the same
    speaker data is used by both optimum and GenAI.

    Module scope: the tensor is read-only and building a pipeline plus reading the voice pack
    for every test in the module is pure repetition (the voice pack is already cached per module).
    """
    pipe = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
    shape = tuple(pipe.get_speaker_embedding_shape())
    voice_bin = tiny_kokoro_ov_path / "voices" / "tiny_voice.bin"
    if not voice_bin.exists():
        raise FileNotFoundError(f"Expected exported Kokoro voice pack at {voice_bin}")

    embedding_array = np.fromfile(voice_bin, dtype=np.float32)
    expected_size = int(np.prod(shape))
    if embedding_array.size != expected_size:
        raise ValueError(
            f"Exported voice pack size mismatch: got {embedding_array.size}, expected {expected_size} for shape {shape}"
        )

    return ov.Tensor(embedding_array.reshape(shape))


@pytest.fixture(scope="module")
def tiny_g2p_model_path() -> Path:
    """
    Generate a tiny random BART G2P model and cache it across the test session.

    Follows the same AtomicDownloadManager pattern used for the Kokoro model
    so parallel test workers do not race on the output directory.
    """
    models_dir = get_ov_cache_converted_models_dir()
    return prepare_tiny_g2p_model_path(models_dir)


@pytest.fixture(scope="module")
def tiny_g2p_ov_path(tiny_g2p_model_path: Path) -> Path:
    """
    Export the tiny G2P BART model to OpenVINO IR and cache the result.

    Produces ``openvino_encoder_model.xml`` and ``openvino_decoder_model.xml``
    in a sibling directory to ``tiny_g2p_model_path``.
    """
    models_dir = get_ov_cache_converted_models_dir()
    return prepare_tiny_g2p_ov_path(models_dir, tiny_g2p_model_path)


@pytest.fixture(scope="module")
def phonemes_pipe(tiny_kokoro_ov_path: Path) -> ov_genai.Text2SpeechPipeline:
    """Pipeline shared by the phoneme tests that do not depend on per-pipeline G2P engine state.

    Building a Text2SpeechPipeline compiles the acoustic model, which the rejection, value-validation,
    OOV, smoke, keyword-form and chunk-count tests below do not need a private copy of: none of them changes the
    language or the input mode and then reads the result of that switch. The two tests that do read that state
    (``test_language_and_input_type_switch_on_one_pipeline``, ``test_phoneme_mode_is_honoured_for_english``)
    construct their own pipeline.
    """
    return ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")


@pytest.mark.speech_generation
class TestKokoroPipeline:
    """Test suite for Kokoro text-to-speech pipeline."""

    @pytest.mark.parametrize("prompt,language", MULTILINGUAL_PROMPT_CASES, ids=MULTILINGUAL_CASE_IDS)
    def test_genai_kokoro_prompt_language_matrix(
        self,
        tiny_kokoro_ov_path: Path,
        speaker_embedding_tensor: ov.Tensor,
        prompt: str,
        language: str,
    ):
        """
        Validate Kokoro GenAI inference across several prompt/language pairs.

        This is a smoke-coverage test: each case must produce a finite, non-empty
        1D waveform. Exact sample-by-sample parity is intentionally not required
        here; that is covered by the dedicated consistency test.
        """
        pipe = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        result = pipe.generate(prompt, speaker_embedding_tensor, language=language)

        speech = result.speeches[0]
        speech_array = np.array(speech.data, dtype=np.float32).reshape(-1)

        assert result.output_sample_rate == SAMPLE_RATE, (
            f"Expected sample rate {SAMPLE_RATE}, got {result.output_sample_rate}"
        )
        assert speech_array.ndim == 1, "Speech output should be 1D array"
        assert speech_array.size > 0, "Speech should not be empty"
        assert np.isfinite(speech_array).all(), "Speech should contain no NaN or Inf"
        assert np.std(speech_array) > 0.005, "Speech output should have non-trivial variance"

        logger.info(
            "Case language=%s prompt=%r -> shape=%s range=[%.4f, %.4f]",
            language,
            prompt,
            speech_array.shape,
            float(speech_array.min()),
            float(speech_array.max()),
        )

    @pytest.mark.parametrize("prompt,language", MULTILINGUAL_PROMPT_CASES, ids=MULTILINGUAL_CASE_IDS)
    def test_kokoro_output_consistency_prompt_language_matrix(
        self,
        tiny_kokoro_ov_path: Path,
        speaker_embedding_tensor: ov.Tensor,
        prompt: str,
        language: str,
    ):
        """
        Exact-match parity test across multiple prompt/language pairs.

        This extends the single-case consistency test to verify that optimum and
        GenAI produce identical waveforms for the same prompt, language, and
        speaker embedding.
        """
        # Optimum path with explicit language mapping for Kokoro KPipeline.
        model = OVModelForTextToSpeechSeq2Seq.from_pretrained(str(tiny_kokoro_ov_path), trust_remote_code=True)
        inputs = model.preprocess_input(
            text=prompt,
            speaker_embedding=speaker_embedding_tensor,
            lang_code=_to_optimum_lang_code(language),
        )
        speech_optimum = model.generate(**inputs).numpy()

        # GenAI path with language variant string.
        pipe = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        result = pipe.generate(prompt, speaker_embedding_tensor, language=language)
        speech_genai = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

        assert np.isfinite(speech_optimum).all(), "Optimum speech should contain no NaN/Inf"
        assert np.isfinite(speech_genai).all(), "GenAI speech should contain no NaN/Inf"
        assert speech_optimum.shape == speech_genai.shape, (
            f"Output shapes differ for language={language!r}, prompt={prompt!r}: "
            f"optimum={speech_optimum.shape}, genai={speech_genai.shape}"
        )

        if not np.array_equal(speech_optimum, speech_genai):
            diff_indices = np.flatnonzero(speech_optimum != speech_genai)
            first_diff = int(diff_indices[0]) if diff_indices.size else -1
            max_diff = float(np.max(np.abs(speech_optimum - speech_genai)))
            mean_diff = float(np.mean(np.abs(speech_optimum - speech_genai)))
            pytest.fail(
                "Outputs are not an exact match for "
                f"language={language!r}, prompt={prompt!r}: "
                f"first_diff_index={first_diff}, "
                f"optimum={speech_optimum[first_diff] if first_diff >= 0 else 'n/a'}, "
                f"genai={speech_genai[first_diff] if first_diff >= 0 else 'n/a'}, "
                f"max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
            )

    def test_generate_generation_config_matches_kwargs(
        self,
        tiny_kokoro_ov_path: Path,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """
        Verify equivalent non-default settings produce identical output when
        passed via generation_config vs kwargs.
        """
        prompt = "Generation config and kwargs should match for same settings."

        pipe0 = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        pipe1 = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")

        # Use explicit non-default values to avoid accidentally validating defaults.
        config = pipe0.get_generation_config()
        config.language = "en-gb"
        config.speed = 1.15

        result_from_config = pipe0.generate(prompt, speaker_embedding_tensor, generation_config=config)
        result_from_kwargs = pipe1.generate(
            prompt,
            speaker_embedding_tensor,
            language="en-gb",
            speed=1.15,
        )

        speech_from_config = np.array(result_from_config.speeches[0].data, dtype=np.float32).reshape(-1)
        speech_from_kwargs = np.array(result_from_kwargs.speeches[0].data, dtype=np.float32).reshape(-1)

        assert result_from_config.output_sample_rate == SAMPLE_RATE
        assert result_from_kwargs.output_sample_rate == SAMPLE_RATE
        assert speech_from_config.size > 0
        assert np.isfinite(speech_from_config).all()
        assert np.isfinite(speech_from_kwargs).all()
        assert np.array_equal(speech_from_config, speech_from_kwargs), (
            "Waveforms should be bit-exact when generation settings are identical "
            "between generation_config and kwargs paths"
        )

    def test_generate_kwargs_override_generation_config(
        self,
        tiny_kokoro_ov_path: Path,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """
        Verify kwargs are applied on top of generation_config in Python bindings.

        The binding updates a request-local config with kwargs, so passing
        generation_config plus kwargs should match passing a pre-updated config.
        """
        prompt = "Kwargs should override generation_config for this request."

        pipe0 = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        pipe1 = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")

        base_config = pipe0.get_generation_config()
        base_config.language = "en-us"
        base_config.speed = 1.0

        expected_config = pipe1.get_generation_config()
        expected_config.language = "en-gb"
        expected_config.speed = 1.15

        result_with_override = pipe0.generate(
            prompt,
            speaker_embedding_tensor,
            generation_config=base_config,
            language="en-gb",
            speed=1.15,
        )
        result_with_expected = pipe1.generate(
            prompt,
            speaker_embedding_tensor,
            generation_config=expected_config,
        )

        speech_with_override = np.array(result_with_override.speeches[0].data, dtype=np.float32).reshape(-1)
        speech_with_expected = np.array(result_with_expected.speeches[0].data, dtype=np.float32).reshape(-1)

        assert result_with_override.output_sample_rate == SAMPLE_RATE
        assert result_with_expected.output_sample_rate == SAMPLE_RATE
        assert np.array_equal(speech_with_override, speech_with_expected), (
            "Waveforms should match when kwargs produce the same effective request config "
            "as an explicitly pre-updated generation_config"
        )

    def test_set_generation_config_rejects_invalid_config(self, tiny_kokoro_ov_path: Path):
        pipe = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        config = pipe.get_generation_config()
        original_speed = config.speed
        config.speed = -1.0

        with pytest.raises(RuntimeError, match="speed must be positive"):
            pipe.set_generation_config(config)

        assert pipe.get_generation_config().speed == original_speed


@pytest.mark.speech_generation
class TestKokoroPhonemeInput:
    """Tests for ``input_type="phonemes"``, where the caller owns the G2P stage. This is how ``zh`` is
    served: the acoustic model only consumes phoneme ids, the zh front end (misaki zh) stays in Python."""

    # misaki 0.9.x ZHG2P output for "你好，世界。"; the zh front end maps CJK punctuation to ASCII itself.
    ZH_PHONEMES = "ni↓xau↓, ʂɨ↘ʨje↘."

    @staticmethod
    def _phonemes_config(language: str) -> ov_genai.SpeechGenerationConfig:
        config = ov_genai.SpeechGenerationConfig()
        config.language = language
        config.input_type = "phonemes"
        return config

    @staticmethod
    def _synthesize(pipe, speaker_embedding: ov.Tensor, text: str, config: ov_genai.SpeechGenerationConfig) -> int:
        """Run one request and return the number of synthesized samples."""
        result = pipe.generate(text, speaker_embedding, generation_config=config)
        return np.array(result.speeches[0].data, dtype=np.float32).reshape(-1).size

    @pytest.mark.parametrize(
        "language, payload",
        [
            ("zh", "ni↓xau↓, ʂɨ↘ʨje↘."),
            ("z", "ni↓xau↓, ʂɨ↘ʨje↘."),
            ("ja", "koɴniʨiwa, sekai."),
            ("j", "koɴniʨiwa, sekai."),
        ],
        ids=["zh", "zh-alias-z", "ja", "ja-alias-j"],
    )
    def test_phoneme_only_languages_produce_speech(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
        language: str,
        payload: str,
    ):
        """zh and ja (and their one-letter aliases) are served by a caller phoneme payload."""
        pipe = phonemes_pipe
        config = self._phonemes_config(language)

        result = pipe.generate(payload, speaker_embedding_tensor, generation_config=config)
        speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

        assert result.output_sample_rate == SAMPLE_RATE
        assert speech.size > 0
        assert np.isfinite(speech).all()

    @pytest.mark.parametrize("language, text", [("zh", "你好, world."), ("ja", "こんにちは、世界。")])
    def test_text_input_is_rejected_for_phoneme_only_languages(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
        language: str,
        text: str,
    ):
        """zh and ja without input_type=phonemes must fail loudly, not fall back to espeak and emit garbage."""
        pipe = phonemes_pipe

        with pytest.raises(Exception, match=f"Kokoro language '{language}' has no text front end"):
            pipe.generate(text, speaker_embedding_tensor, language=language)

    @pytest.mark.parametrize(
        "payload, expected_codepoint",
        [
            # Raw text sent as phonemes: 你 (U+4F60) and 好 (U+597D) are not in the phoneme alphabet.
            ("你好", "U+4F60"),
            # The zh front end maps 。 to ". " itself, so an unmapped full-width stop must be reported too.
            ("ni↓xau↓。", "U+3002"),
            # ja: misaki emits the palatalised k (U+1D84), which this vocabulary does not contain.
            ("toːᶄoː", "U+1D84"),
        ],
        ids=["raw-cjk-text", "unmapped-fullwidth-punctuation", "ja-palatalised-k"],
    )
    def test_phonemes_input_rejects_symbols_outside_the_vocabulary(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
        payload: str,
        expected_codepoint: str,
    ):
        """A symbol the model cannot render is reported by name and codepoint, not dropped."""
        pipe = phonemes_pipe
        config = ov_genai.SpeechGenerationConfig()
        config.language = "zh"
        config.input_type = "phonemes"

        with pytest.raises(Exception, match="outside the model phoneme vocabulary") as excinfo:
            pipe.generate(payload, speaker_embedding_tensor, generation_config=config)
        assert expected_codepoint in str(excinfo.value), (
            f"{expected_codepoint} must be named in the rejection message, got: {excinfo.value}"
        )

    @pytest.mark.parametrize(
        "payload, byte_offset",
        [
            # 0xE7 alone: decoded leniently it is U+00E7, which really is in the vocabulary, so an unchecked payload
            # would speak a phoneme nobody sent.
            (b"\xe7", 0),
            # The offset has to point at the offending byte, not at the start of the payload.
            (b"ni\xe7", 2),
            # A continuation byte with no leading byte in front of it.
            (b"ni\x80x", 2),
            # "ni↓" without its last byte: a 3-byte sequence cut off by the end of the payload.
            ("ni↓".encode()[:-1], 2),
        ],
        ids=["stray-byte", "byte-inside-payload", "lone-continuation-byte", "truncated-sequence"],
    )
    def test_phonemes_payload_must_be_valid_utf8(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
        payload: bytes,
        byte_offset: int,
    ):
        """Malformed UTF-8 is rejected in phonemes mode, with the byte offset named.

        Text mode keeps decoding stray bytes leniently; in this mode a byte becomes a phoneme id, so the payload
        is validated before any audio is produced. Passing bytes reaches the C++ payload untouched, which is how
        a caller can corrupt it by accident.
        """
        pipe = phonemes_pipe
        config = self._phonemes_config("zh")

        with pytest.raises(Exception, match="payload has invalid UTF-8") as excinfo:
            pipe.generate(payload, speaker_embedding_tensor, generation_config=config)
        assert f"at byte offset {byte_offset}" in str(excinfo.value), (
            f"the offset of the bad byte must be named, got: {excinfo.value}"
        )

    def test_input_type_validates_values(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
    ):
        pipe = phonemes_pipe
        config = ov_genai.SpeechGenerationConfig()
        config.language = "zh"
        config.input_type = "phonon"

        with pytest.raises(Exception, match="input_type must be 'text' or 'phonemes'"):
            pipe.generate(self.ZH_PHONEMES, speaker_embedding_tensor, generation_config=config)

    def test_phonemes_mode_accepts_the_keyword_form(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """The documented keyword form must behave exactly like the config form."""
        pipe = phonemes_pipe
        config = ov_genai.SpeechGenerationConfig()
        config.language = "zh"
        config.input_type = "phonemes"

        via_config = self._synthesize(pipe, speaker_embedding_tensor, self.ZH_PHONEMES, config)
        result = pipe.generate(
            self.ZH_PHONEMES,
            speaker_embedding_tensor,
            language="zh",
            input_type="phonemes",
        )
        via_keywords = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1).size
        assert via_keywords == via_config, (
            "the keyword form and the config form must produce the same audio length: "
            f"{via_keywords} samples vs {via_config}"
        )

    def test_phonemes_input_is_segmented_on_newlines(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """Documented contract: a newline always ends a chunk."""
        pipe = phonemes_pipe
        # No sentence punctuation here, so the separator is the only chunk boundary under test.
        first, second = "ni↓xau↓", "ʂɨ↘ʨje↘"

        config = ov_genai.SpeechGenerationConfig()
        config.language = "zh"
        config.input_type = "phonemes"

        # Waveforms are not compared: the vocoder source draws noise on every generate(), so two calls with
        # the same input are not bit-identical (correlation ~0.3) and only the duration is reproducible.
        # The chunk layout is observed through sample counts instead: every chunk is synthesized with its own
        # style row and its own duration, so a newline separator yields the same total as the two parts
        # synthesized separately, while a separator that does not end a chunk keeps both words in one chunk
        # and yields a different total.
        joined = self._synthesize(pipe, speaker_embedding_tensor, f"{first}\n{second}", config)
        split = self._synthesize(pipe, speaker_embedding_tensor, first, config) + self._synthesize(
            pipe, speaker_embedding_tensor, second, config
        )
        assert joined == split, (
            "a newline inside phoneme input must end a chunk: "
            f"{joined} samples joined vs {split} samples from two separate calls"
        )
        # Control: what a space-ended chunk would look like. Without it, `f"{first} {second}"` differs from
        # `joined` only because the extra space token has its own duration, which proves nothing.
        space_as_boundary = self._synthesize(pipe, speaker_embedding_tensor, f"{first} ", config) + self._synthesize(
            pipe, speaker_embedding_tensor, second, config
        )
        single_chunk = self._synthesize(pipe, speaker_embedding_tensor, f"{first} {second}", config)
        assert single_chunk != space_as_boundary, (
            f"a space must not end a chunk: one chunk of {single_chunk} samples vs {space_as_boundary} in two"
        )

    def test_phonemes_sentences_are_bundled_until_the_limit(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """A stop ends a sentence but not a chunk while both sentences fit in one bundle."""
        pipe = phonemes_pipe
        first, second = "ni↓xau↓", "ʂɨ↘ʨje↘"
        config = ov_genai.SpeechGenerationConfig()
        config.language = "zh"
        config.input_type = "phonemes"

        # Control: the layout a "a stop ends a chunk" implementation would produce. Both halves are synthesized
        # separately, so the sum is what two chunks sound like - including the stop, which is a token of its own.
        stop_ends_chunk = self._synthesize(pipe, speaker_embedding_tensor, f"{first}.", config) + self._synthesize(
            pipe, speaker_embedding_tensor, second, config
        )
        # The control is reachable: forcing the boundary with a newline reproduces it exactly.
        assert self._synthesize(pipe, speaker_embedding_tensor, f"{first}.\n{second}", config) == stop_ends_chunk

        bundled = self._synthesize(pipe, speaker_embedding_tensor, f"{first}.{second}", config)
        assert bundled != stop_ends_chunk, (
            "a stop must not end a chunk while the two sentences fit in one chunk: "
            f"{bundled} samples bundled vs {stop_ends_chunk} for two chunks"
        )

    @pytest.mark.parametrize(
        "language, max_phoneme_length, payload",
        [
            # "həlˈoʊwɜˈld" is 16 bytes / 11 codepoints, so 30 copies are 480 bytes / 330 codepoints: over the
            # 400-byte bundle budget with no space to split at.
            ("zh", None, "".join(["həlˈoʊwɜˈld"] * 30)),
            ("en-us", None, "".join(["həlˈoʊwɜˈld"] * 30)),
            ("zh", 4, "ni↓xau↓"),
        ],
        ids=["default-limit-zh", "default-limit-en-us", "caller-lowered-limit"],
    )
    def test_phonemes_mode_rejects_a_group_that_does_not_fit(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
        language: str,
        max_phoneme_length,
        payload: str,
    ):
        """A run without spaces that cannot fit is rejected; text mode truncates instead.

        The `en-us` case also guards the English token waterfall, which used to split and truncate such a payload.
        """
        pipe = phonemes_pipe
        config = ov_genai.SpeechGenerationConfig()
        config.language = language
        config.input_type = "phonemes"
        if max_phoneme_length is not None:
            config.max_phoneme_length = max_phoneme_length

        with pytest.raises(Exception, match="Insert a newline, or a space between symbols") as excinfo:
            pipe.generate(payload, speaker_embedding_tensor, generation_config=config)
        message = str(excinfo.value)
        assert "max_phoneme_length=" in message, f"the limit has to be named, got: {message}"

    @pytest.mark.parametrize(
        "max_phoneme_length, rejected",
        [(4, True), (5, False)],
        ids=["separator-counts-limit-4", "fits-with-separator-limit-5"],
    )
    def test_the_separator_that_ends_a_group_counts_against_the_limit(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
        max_phoneme_length: int,
        rejected: bool,
    ):
        """A group keeps the space that ends it, and that space is synthesized, so it must count against the limit.

        With a limit of 4 the group "aaaa " does not fit and must be rejected; if the separator were ignored the
        chunk "aaaa " would reach the model-input guard, which rejects it as well - for the wrong reason and one
        stage too late, since the contract is that the chunker never emits a chunk above the limit.
        """
        pipe = phonemes_pipe
        config = self._phonemes_config("zh")
        config.max_phoneme_length = max_phoneme_length

        if rejected:
            with pytest.raises(Exception, match="up to the next space"):
                pipe.generate("aaaa bbbb", speaker_embedding_tensor, generation_config=config)
        else:
            oneshot = self._synthesize(pipe, speaker_embedding_tensor, "aaaa bbbb", config)
            split = self._synthesize(pipe, speaker_embedding_tensor, "aaaa ", config) + self._synthesize(
                pipe, speaker_embedding_tensor, "bbbb", config
            )
            assert oneshot == split, (
                "the separator is part of the first chunk, so one call must equal the two chunks: "
                f"{oneshot} samples vs {split}"
            )

    def test_a_retained_separator_decides_the_split(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """With a limit of 5, "aa bb " does not fit but "aa bb" does: the separator decides the chunk boundary."""
        pipe = phonemes_pipe
        config = self._phonemes_config("zh")
        config.max_phoneme_length = 5

        oneshot = self._synthesize(pipe, speaker_embedding_tensor, "aa bb cc", config)
        split = self._synthesize(pipe, speaker_embedding_tensor, "aa ", config) + self._synthesize(
            pipe, speaker_embedding_tensor, "bb cc", config
        )

        assert oneshot == split, (
            "the separator that ends 'aa ' counts, so 'aa bb ' cannot be one chunk: "
            f"{oneshot} samples in one call vs {split} for the two documented chunks"
        )

        # Control: another layout must not be silently equivalent, or this test could pass on a wrong chunking.
        over_split = (
            self._synthesize(pipe, speaker_embedding_tensor, "aa ", config)
            + self._synthesize(pipe, speaker_embedding_tensor, "bb ", config)
            + self._synthesize(pipe, speaker_embedding_tensor, "cc", config)
        )
        assert oneshot != over_split, f"three chunks must not match one call: {oneshot} vs {over_split}"

    def test_long_phoneme_sentence_is_packed_at_group_boundaries(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """A long sentence is packed between spaces into the documented chunks, and the tag changes nothing.

        The one-shot count must equal the sum of the hand-built chunk list: that fails on slicing, on a different
        packing, and on truncation. The second assertion rules out the English token waterfall.
        """
        pipe = phonemes_pipe
        group = "həlˈoʊ wɜˈld"
        payload = " ".join([group] * 44)  # 44 groups: 791 bytes and 571 codepoints, more than one chunk

        # The documented rule, applied by hand: pack sentences into chunks of at most 400 bytes / 510 codepoints,
        # splitting at spaces only. Each chunk is a substring of the payload, so the pieces concatenate back.
        # Groups keep their own separator (the space belongs to the group that precedes it), so the chunks are exact
        # substrings of the payload and the separator counts against the 400-byte budget.
        words = payload.split(" ")
        groups = [word + " " for word in words[:-1]] + [words[-1]]
        expected_chunks, current = [], ""
        for group in groups:
            candidate = current + group
            if current and len(candidate.encode()) > 400:
                expected_chunks.append(current)
                current = group
            else:
                current = candidate
        expected_chunks.append(current)
        assert len(expected_chunks) > 1, expected_chunks
        assert "".join(expected_chunks) == payload

        expected = sum(
            self._synthesize(pipe, speaker_embedding_tensor, chunk, self._phonemes_config("zh"))
            for chunk in expected_chunks
        )
        counts = {}
        for language in ("zh", "en-us"):
            counts[language] = self._synthesize(
                pipe, speaker_embedding_tensor, payload, self._phonemes_config(language)
            )

        assert counts["zh"] == expected, (
            "a long phoneme sentence must be packed at spaces into the documented chunks (never truncated): "
            f"{counts['zh']} samples vs {expected} for {len(expected_chunks)} chunks"
        )
        assert counts["en-us"] == counts["zh"], (
            "the language tag must not change how a phoneme payload is chunked: "
            f"{counts['zh']} samples with zh vs {counts['en-us']} with en-us"
        )

    def test_text_mode_does_not_reject_an_oversized_chunk(
        self,
        phonemes_pipe: ov_genai.Text2SpeechPipeline,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """Text mode does not reject a chunk for its length (truncation is not observable from outside)."""
        pipe = phonemes_pipe
        config = ov_genai.SpeechGenerationConfig()
        config.language = "en-us"
        config.max_phoneme_length = 4

        assert self._synthesize(pipe, speaker_embedding_tensor, "Hello world, this is a test.", config) > 0

    def test_language_and_input_type_switch_on_one_pipeline(
        self,
        tiny_kokoro_ov_path: Path,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """One pipeline serves every request form: the G2P engine is rebuilt when the language or the mode changes.

        A stale front end would change the sample counts below.
        """
        # Deliberately a fresh pipeline (not the shared phonemes_pipe): this test is about the engine state that
        # one pipeline instance keeps for itself.
        pipe = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        text_config = ov_genai.SpeechGenerationConfig()
        text_config.language = "en-us"
        english_phonemes_config = ov_genai.SpeechGenerationConfig()
        english_phonemes_config.language = "en-us"
        english_phonemes_config.input_type = "phonemes"
        zh_phonemes_config = ov_genai.SpeechGenerationConfig()
        zh_phonemes_config.language = "zh"
        zh_phonemes_config.input_type = "phonemes"
        english_text = "Hello world, this is a test."

        # The same English request must always come back to the same length: a stale identity G2P would feed the
        # ASCII sentence to the acoustic model as phonemes and change its duration. Sample counts are
        # reproducible across calls even though the vocoder noise is not.
        english = self._synthesize(pipe, speaker_embedding_tensor, english_text, text_config)
        assert english > 0

        assert self._synthesize(pipe, speaker_embedding_tensor, self.ZH_PHONEMES, zh_phonemes_config) > 0
        # Straight after a zh phonemes request: zh *text* must still be rejected instead of being handed to the
        # identity engine left over from the previous request.
        with pytest.raises(Exception, match="Kokoro language 'zh' has no text front end"):
            pipe.generate("你好, world.", speaker_embedding_tensor, language="zh")

        # Language and mode both change back: en text must be English again.
        assert self._synthesize(pipe, speaker_embedding_tensor, english_text, text_config) == english

        # Mode-only switch under the same tag (en text -> en phonemes). The identity engine has to be built for
        # the payload, so the English tag and the zh tag must agree on it.
        payload = "həlˈoʊ wɜˈld"
        as_english_phonemes = self._synthesize(pipe, speaker_embedding_tensor, payload, english_phonemes_config)
        assert as_english_phonemes > 0

        # ... and the mode-only switch back (en phonemes -> en text) must still produce English audio.
        assert self._synthesize(pipe, speaker_embedding_tensor, english_text, text_config) == english

        # The sensitivity of this test sits here: if the phonemes flag were dropped from the engine-rebuild
        # condition, the en-us phonemes request above would keep the English G2P and phonemize the IPA payload as
        # text, so this count could not match the zh-tag count for the same payload (verified by mutation:
        # 78000 vs 42000 samples).
        assert self._synthesize(pipe, speaker_embedding_tensor, payload, zh_phonemes_config) == as_english_phonemes

    def test_phoneme_mode_is_honoured_for_english(
        self,
        tiny_kokoro_ov_path: Path,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """input_type is a caller contract, not a per-language hint.

        With an English tag the payload must reach the acoustic model unchanged, and the same payload under a zh
        tag must synthesize identically: only the speaker embedding selects the voice.
        """
        # Fresh pipeline on purpose: the text -> phonemes switch below is per-pipeline engine state.
        pipe = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        text_config = ov_genai.SpeechGenerationConfig()
        text_config.language = "en-us"
        english_phonemes_config = ov_genai.SpeechGenerationConfig()
        english_phonemes_config.language = "en-us"
        english_phonemes_config.input_type = "phonemes"
        zh_phonemes_config = ov_genai.SpeechGenerationConfig()
        zh_phonemes_config.language = "zh"
        zh_phonemes_config.input_type = "phonemes"

        payload = "həlˈoʊ wɜˈld"
        as_text = self._synthesize(pipe, speaker_embedding_tensor, payload, text_config)
        as_phonemes = self._synthesize(pipe, speaker_embedding_tensor, payload, english_phonemes_config)
        assert as_text > 0 and as_phonemes > 0, "both paths must produce audio for this comparison to mean anything"
        assert as_text != as_phonemes, (
            "en-us with input_type=phonemes must not run the English G2P: "
            f"text mode produced {as_text} samples, phonemes mode {as_phonemes}"
        )
        assert self._synthesize(pipe, speaker_embedding_tensor, payload, zh_phonemes_config) == as_phonemes, (
            "the same phoneme payload must synthesize identically under an English and a zh tag: "
            f"{as_phonemes} samples with en-us, different count with zh"
        )


@pytest.mark.speech_generation
class TestKokoroFallback:
    """
    Tests for the OpenVINO G2P fallback mechanism (``phonemize_fallback_model_dir``).

    The fallback lets callers supply a small BART-based grapheme-to-phoneme model
    that is invoked for out-of-vocabulary tokens the primary misaki G2P engine
    cannot handle.  These tests exercise that code path using a tiny random
    model whose predicted phonemes are nonsensical but whose inference must
    complete without errors.

    Because the fallback is only wired for English variants, all prompts here
    use ``language="en-us"``.
    """

    def test_fallback_produces_valid_speech(
        self,
        tiny_kokoro_ov_path: Path,
        tiny_g2p_ov_path: Path,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """
        Smoke test: configure the OV G2P fallback and verify the pipeline
        produces a finite, non-empty waveform.

        The tiny random G2P model returns garbage phonemes for any token it
        processes, but the end-to-end pipeline must complete without errors
        and the resulting audio must pass basic sanity checks.

        Note: optimum-intel currently does not support this fallback mechanism,
        so this is why we don't perform a direct optimum-vs-GenAI check here.
        """
        pipe = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        result = pipe.generate(
            # Fictional words are absent from the misaki English lexicon
            # and will therefore trigger the OV fallback.
            "Vellorin traded copperchimes for rainmint at Candlehaven.",
            speaker_embedding_tensor,
            language="en-us",
            phonemize_fallback_model_dir=str(tiny_g2p_ov_path),
        )

        speech_array = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)

        assert speech_array.ndim == 1
        assert speech_array.size > 0, "Speech output should not be empty"
        assert np.isfinite(speech_array).all(), "Speech output should contain no NaN or Inf"

    def test_fallback_does_not_change_in_vocab_output(
        self,
        tiny_kokoro_ov_path: Path,
        tiny_g2p_ov_path: Path,
        speaker_embedding_tensor: ov.Tensor,
    ):
        """
        Verify that configuring the OV fallback does not alter the output for
        text whose tokens are all handled by misaki's built-in English lexicon.

        The fallback hook is only invoked for OOV tokens.  For fully in-vocabulary
        text the phoneme sequence is identical regardless of fallback configuration,
        so the synthesised waveforms must be bit-exact.
        """
        prompt = "The quick brown fox."

        pipe_no_fb = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        result_no_fb = pipe_no_fb.generate(prompt, speaker_embedding_tensor, language="en-us")
        speech_no_fb = np.array(result_no_fb.speeches[0].data, dtype=np.float32).reshape(-1)

        pipe_fb = ov_genai.Text2SpeechPipeline(str(tiny_kokoro_ov_path), "CPU")
        result_fb = pipe_fb.generate(
            prompt,
            speaker_embedding_tensor,
            language="en-us",
            phonemize_fallback_model_dir=str(tiny_g2p_ov_path),
        )
        speech_fb = np.array(result_fb.speeches[0].data, dtype=np.float32).reshape(-1)

        assert speech_no_fb.size > 0
        assert speech_fb.size > 0
        assert np.isfinite(speech_no_fb).all()
        assert np.isfinite(speech_fb).all()
        assert np.array_equal(speech_no_fb, speech_fb), (
            "Speech output should be bit-exact for in-vocabulary text "
            "regardless of whether the OV G2P fallback is configured"
        )
