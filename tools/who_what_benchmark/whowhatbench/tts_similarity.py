# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Any, Optional

from sklearn.metrics.pairwise import cosine_similarity

import librosa
import numpy as np
import soundfile as sf

from .kokoro_phonemes import normalize_language
from .utils import normalize_text, normalize_cjk_text, patch_speechbrain_lazy_import_guard_for_windows


DEFAULT_WHISPER_MODEL = "base.en"
WHISPER_SAMPLE_RATE = 16000
LOGGER = logging.getLogger(__name__)

# Languages written without word separators: their content score is a character error rate, and their audio needs a
# multilingual whisper model with an explicit language, because the default `base.en` cannot transcribe them at all.
CER_LANGUAGES = {"zh": "zh", "ja": "ja"}

# An English-only whisper model (`base.en`, `small.en-q5_1`, `ggml-base.en.bin`) cannot transcribe zh or ja.
ENGLISH_ONLY_WHISPER_MODEL = re.compile(r"[.\-_]en($|[-_.])")


def default_whisper_model(language: str = "") -> str:
    """Whisper model for content scoring when none is requested: multilingual for zh / ja, English-only otherwise."""
    return "base" if normalize_language(language) in CER_LANGUAGES else DEFAULT_WHISPER_MODEL


@dataclass
class Scores:
    # Speaker = same voice?
    speaker: Optional[float]
    # Content = same words?
    content: Optional[float]
    # Duration = similar overall audio length / pacing?
    duration: Optional[float]
    # Acoustic = similar loudness / spectral richness / bandwidth?
    acoustic: Optional[float]
    overall: Optional[float]


@dataclass
class ScoringConfig:
    # SpeechBrain verification score -> normalized speaker score.
    # These are heuristic anchors, not universal constants.
    speaker_bad: float = 0.10
    speaker_good: float = 0.98

    # Content score uses normalized WER and is intentionally somewhat forgiving,
    # since ASR can disagree on punctuation, hyphens, split words, etc.
    # Content score compares target vs reference (base model) output only.
    content_wer_bad: float = 0.35

    # Duration = relative difference in overall clip length.
    # ~1% is very close; ~20% is a clearly noticeable drift.
    duration_diff_good: float = 0.01
    duration_diff_bad: float = 0.20

    # Acoustic = compare RMS loudness, log-mel spectral distance, and spectral rolloff.
    # RMS: loudness / energy difference. Lower is better.
    acoustic_rms_diff_good: float = 0.05
    acoustic_rms_diff_bad: float = 0.35

    # Log-mel DTW mean distance.
    # Differences in harmonic structure. Lower-is-better.
    acoustic_logmel_good: float = 18.0
    acoustic_logmel_bad: float = 70.0

    # Spectral rolloff: bandwidth / brightness / noise-floor differences.
    # Lower-is-better.
    acoustic_rolloff_diff_good: float = 0.05
    acoustic_rolloff_diff_bad: float = 0.35

    # Weighting of the 3 acoustic sub-scores. Should sum to 1.0.
    acoustic_rms_weight: float = 0.33
    acoustic_logmel_weight: float = 0.34
    acoustic_rolloff_weight: float = 0.33

    # Overall weighting: equal weight to content, speaker, and acoustic.
    # Duration is a bit less important and can vary, so weight it lower.
    overall_content_weight: float = 0.30
    overall_speaker_weight: float = 0.30
    overall_acoustic_weight: float = 0.30
    overall_duration_weight: float = 0.10


def safe_float(x: Any) -> Optional[float]:
    try:
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else x
    except Exception:
        return None


def linear_distance_score(x: Optional[float], good: float, bad: float) -> Optional[float]:
    """Lower-is-better metric -> 0..1 score."""
    if x is None:
        return None
    if x <= good:
        return 1.0
    if x >= bad:
        return 0.0
    return 1.0 - (x - good) / (bad - good)


def linear_similarity_score(x: Optional[float], bad: float, good: float) -> Optional[float]:
    """Higher-is-better metric -> 0..1 score."""
    if x is None:
        return None
    if x <= bad:
        return 0.0
    if x >= good:
        return 1.0
    return (x - bad) / (good - bad)


def weighted_mean(items: list[tuple[Optional[float], float]]) -> Optional[float]:
    vals = [(v, w) for v, w in items if v is not None and w > 0]
    if not vals:
        return None
    total_w = sum(w for _, w in vals)
    return sum(v * w for v, w in vals) / total_w


def format_float(x: Optional[float], digits: int = 3) -> str:
    return "None" if x is None else f"{x:.{digits}f}"


def _log(verbose: bool, msg: str = "") -> None:
    if verbose:
        LOGGER.debug(msg)


def load_audio_mono(path: str, sr: Optional[int] = None) -> tuple[np.ndarray, int]:
    audio, file_sr = sf.read(path, always_2d=False)
    if getattr(audio, "ndim", 1) == 2:
        audio = np.mean(audio, axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if sr is not None and file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
        file_sr = sr
    peak = np.max(np.abs(audio)) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio, file_sr


def duration_s(audio: np.ndarray, sr: int) -> float:
    return float(len(audio) / sr)


def relative_diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return abs(a - b) / max(abs(b), 1e-8)


def dtw_mean_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> Optional[float]:
    if seq_a.size == 0 or seq_b.size == 0:
        return None
    D, _ = librosa.sequence.dtw(X=seq_a, Y=seq_b, metric="euclidean")
    if D.size == 0:
        return None
    path_len = max(1, D.shape[0] + D.shape[1])
    return float(D[-1, -1] / path_len)


class TTSSimilarityEvaluator:
    # No whisper model requested: `prepare` picks `base.en`, or `base` when a run has zh/ja rows.
    _auto_whisper_model = False

    def __init__(
        self,
        whisper_model: Optional[str] = None,
        scoring_config: Optional[ScoringConfig] = None,
        language: str = "",
    ):
        self._auto_whisper_model = not whisper_model
        self.whisper_model_name = whisper_model or DEFAULT_WHISPER_MODEL
        self.cfg = scoring_config or ScoringConfig()
        # Defaults first, so `_resolve_language(None)` means "keep the language this evaluator was built with".
        self.language = ""
        self.whisper_language = ""
        self.language, self.whisper_language = self._resolve_language(language)
        self._whisper = None
        self._speaker_model = None

    def prepare(self, languages) -> None:
        """Pick the whisper model once per run from all row languages, so scores do not depend on row order.

        A requested English-only model still raises here for zh/ja, before any row is scored.
        """
        # None means "the evaluator's own language", as in `_resolve_language`.
        norm_languages = {self.language if language is None else normalize_language(language) for language in languages}
        if self._auto_whisper_model:
            wanted = DEFAULT_WHISPER_MODEL
            if any(language in CER_LANGUAGES for language in norm_languages):
                wanted = default_whisper_model("zh")
            if wanted != self.whisper_model_name:
                self.whisper_model_name = wanted
                self._whisper = None
            return
        for language in norm_languages:
            self._resolve_language(language)

    def _resolve_language(self, language: Optional[str] = None) -> tuple[str, str]:
        """Resolve the speech language of a call into `(normalized language, whisper language hint)`.

        `None` keeps the language the evaluator was created with, so a per-row/per-call override does not need
        a new evaluator. A zh or ja language always needs a multilingual whisper model, because the default
        `base.en` cannot transcribe it at all.
        """
        if language is None:
            language = self.language  # still checked below: `prepare` may have changed the model

        norm_lang = normalize_language(language)
        whisper_lang = CER_LANGUAGES.get(norm_lang, "")
        english_only = bool(ENGLISH_ONLY_WHISPER_MODEL.search(Path(self.whisper_model_name.strip()).name.lower()))
        if whisper_lang and english_only and self._auto_whisper_model:
            # Fallback for direct evaluate() callers; `prepare` normally decides this before any row is scored.
            self.whisper_model_name = default_whisper_model(norm_lang)
            self._whisper = None
        elif whisper_lang and english_only:
            raise ValueError(
                f"Content scoring for '{norm_lang}' needs a multilingual whisper model, got "
                f"'{self.whisper_model_name}' (an English-only model). Use a multilingual model such as base "
                "(or small/medium)."
            )
        return norm_lang, whisper_lang

    @property
    def whisper(self):
        if self._whisper is None:
            from pywhispercpp.model import Model

            self._whisper = Model(
                self.whisper_model_name,  # e.g. "base.en"
                print_realtime=False,
                print_progress=False,
            )
        return self._whisper

    @property
    def speaker_model(self):
        if self._speaker_model is None:
            import torchaudio

            if not hasattr(torchaudio, "list_audio_backends"):
                torchaudio.list_audio_backends = lambda: []
            if not hasattr(torchaudio, "set_audio_backend"):
                torchaudio.set_audio_backend = lambda _backend: None

            patch_speechbrain_lazy_import_guard_for_windows()

            from speechbrain.inference.speaker import SpeakerRecognition

            self._speaker_model = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
            )
            self._speaker_model.eval()
        return self._speaker_model

    def transcribe(self, audio: np.ndarray, sr: int, language: Optional[str] = None) -> str:
        audio = np.asarray(audio, dtype=np.float32)
        if sr != WHISPER_SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=WHISPER_SAMPLE_RATE)

        _, whisper_language = self._resolve_language(language)
        # pywhispercpp stores each call's kwargs on `self._params` and keeps them for every later call, so the
        # language must be passed every time: omitting it for a non-CER row would leave the previous zh/ja row's
        # language active. "" is pywhispercpp's default and puts auto-detection back.
        segments = self.whisper.transcribe(audio, language=whisper_language)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def content_error_rate(
        self,
        target_tx: str,
        reference_tx: str,
        language: Optional[str] = None,
    ) -> tuple[str, Optional[float], str, str]:
        """Score a target transcript against a reference one: CER for zh/ja, WER otherwise.

        Returns the metric name, its value, and the two normalized transcripts.
        """
        from jiwer import cer as jiwer_cer, wer as jiwer_wer

        _, whisper_language = self._resolve_language(language)
        if whisper_language:
            # No word boundaries to score: compare characters, with punctuation and whitespace removed.
            # Whisper writes Mandarin in Simplified or Traditional characters from one decode to the next, so zh
            # transcripts are folded onto Simplified before the comparison. Japanese is left as written.
            simplify = whisper_language == "zh"
            norm_tgt = normalize_cjk_text(target_tx, simplify_chinese=simplify)
            norm_ref = normalize_cjk_text(reference_tx, simplify_chinese=simplify)
            return "CER", safe_float(jiwer_cer(norm_ref, norm_tgt)), norm_tgt, norm_ref
        norm_tgt = normalize_text(target_tx)
        norm_ref = normalize_text(reference_tx)
        return "WER", safe_float(jiwer_wer(norm_ref, norm_tgt)), norm_tgt, norm_ref

    def compute_speaker_similarity(self, target_audio: np.ndarray, reference_audio: np.ndarray, sr: int) -> float:
        import torch

        ref_audio = librosa.resample(reference_audio, orig_sr=sr, target_sr=16000) if sr != 16000 else reference_audio
        tgt_audio = librosa.resample(target_audio, orig_sr=sr, target_sr=16000) if sr != 16000 else target_audio
        ref_tensor = torch.tensor(ref_audio, dtype=torch.float32).unsqueeze(0)
        tgt_tensor = torch.tensor(tgt_audio, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            emb_ref = self.speaker_model.encode_batch(ref_tensor).reshape(1, -1)
            emb_tgt = self.speaker_model.encode_batch(tgt_tensor).reshape(1, -1)
            score = float(cosine_similarity(emb_ref.detach().cpu().numpy(), emb_tgt.detach().cpu().numpy())[0][0])
        return score

    def evaluate(
        self,
        target_path: str,
        reference_path: str,
        verbose: bool = False,
        language: Optional[str] = None,
    ) -> Scores:
        # Resolve the language before any audio is read, so a bad model/language combination fails fast.
        language, _ = self._resolve_language(language)
        if verbose:
            LOGGER.setLevel(logging.DEBUG)
        else:
            # By default, pywhispercpp will log "Transcribing ...", etc. so disable it.
            logging.getLogger("pywhispercpp").setLevel(logging.ERROR)

        target_audio, sr_t = load_audio_mono(target_path)
        reference_audio, sr_r = load_audio_mono(reference_path)
        if sr_t != sr_r:
            raise ValueError(
                f"Sample-rate mismatch: target={sr_t}, reference={sr_r}. Target and reference must use the same sample rate."
            )
        sr = sr_t  # Use native sample rate for all calculations

        target_duration = duration_s(target_audio, sr)
        reference_duration = duration_s(reference_audio, sr)

        _log(verbose, "=== TTS Similarity Evaluation ===")
        _log(verbose, f"Target:    {target_path}")
        _log(verbose, f"Reference: {reference_path}")
        _log(verbose, f"Sample rate: {sr}")
        _log(
            verbose,
            f"Durations: target={format_float(target_duration)}s, reference={format_float(reference_duration)}s",
        )
        _log(verbose)

        # Speaker
        speaker_raw = self.compute_speaker_similarity(target_audio, reference_audio, sr)
        speaker_score = linear_similarity_score(speaker_raw, self.cfg.speaker_bad, self.cfg.speaker_good)
        _log(verbose, "--- Speaker ---")
        _log(verbose, f"Verification score: {speaker_raw}")
        _log(verbose)

        # Content
        target_tx = self.transcribe(target_audio, sr, language=language)
        reference_tx = self.transcribe(reference_audio, sr, language=language)
        error_rate_name, error_metric, norm_tgt, norm_ref = self.content_error_rate(
            target_tx, reference_tx, language=language
        )
        content_score = linear_distance_score(error_metric, 0.0, self.cfg.content_wer_bad)

        _log(verbose, "--- Content ---")
        _log(verbose, f"Reference transcript: {reference_tx}")
        _log(verbose, f"Target transcript:    {target_tx}")
        _log(verbose, f"Normalized {error_rate_name} (target vs reference): {error_metric}")
        _log(verbose, f"Normalized transcripts match: {norm_tgt == norm_ref}")
        _log(verbose)

        # Duration
        duration_diff = abs(target_duration - reference_duration) / max(reference_duration, 1e-8)
        duration_score = linear_distance_score(duration_diff, self.cfg.duration_diff_good, self.cfg.duration_diff_bad)

        _log(verbose, "--- Duration ---")
        _log(verbose, f"Target duration (s):    {target_duration}")
        _log(verbose, f"Reference duration (s): {reference_duration}")
        _log(verbose, f"Relative duration diff: {duration_diff}")
        _log(verbose)

        # Acoustic (RMS + log-mel + rolloff)
        rms_tgt = safe_float(np.mean(librosa.feature.rms(y=target_audio, frame_length=2048, hop_length=256)))
        rms_ref = safe_float(np.mean(librosa.feature.rms(y=reference_audio, frame_length=2048, hop_length=256)))
        rms_diff = relative_diff(rms_tgt, rms_ref)

        # STFT / spectrogram parameters:
        # n_fft=1024: ~40–50 ms window at typical speech sample rates (good time/frequency balance)
        # hop=256: ~75% overlap for smoother time resolution
        # n_mels=80: common speech setting capturing sufficient spectral detail without being too heavy
        n_fft = 1024
        hop = 256
        n_mels = 80

        tgt_mel = librosa.power_to_db(
            librosa.feature.melspectrogram(
                y=target_audio,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop,
                n_mels=n_mels,
            ),
            ref=np.max,
        )
        ref_mel = librosa.power_to_db(
            librosa.feature.melspectrogram(
                y=reference_audio,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop,
                n_mels=n_mels,
            ),
            ref=np.max,
        )
        logmel_dtw = dtw_mean_distance(tgt_mel, ref_mel)

        rolloff_tgt = safe_float(
            np.mean(librosa.feature.spectral_rolloff(y=target_audio, sr=sr, n_fft=n_fft, hop_length=hop))
        )
        rolloff_ref = safe_float(
            np.mean(librosa.feature.spectral_rolloff(y=reference_audio, sr=sr, n_fft=n_fft, hop_length=hop))
        )
        rolloff_diff = relative_diff(rolloff_tgt, rolloff_ref)

        rms_score = linear_distance_score(
            rms_diff,
            self.cfg.acoustic_rms_diff_good,
            self.cfg.acoustic_rms_diff_bad,
        )
        logmel_score = linear_distance_score(
            logmel_dtw,
            self.cfg.acoustic_logmel_good,
            self.cfg.acoustic_logmel_bad,
        )
        rolloff_score = linear_distance_score(
            rolloff_diff,
            self.cfg.acoustic_rolloff_diff_good,
            self.cfg.acoustic_rolloff_diff_bad,
        )

        acoustic_score = weighted_mean(
            [
                (rms_score, self.cfg.acoustic_rms_weight),
                (logmel_score, self.cfg.acoustic_logmel_weight),
                (rolloff_score, self.cfg.acoustic_rolloff_weight),
            ]
        )

        _log(verbose, "--- Acoustic ---")
        _log(verbose, f"Mean RMS (tgt/ref):                 {rms_tgt}, {rms_ref}")
        _log(verbose, f"Relative RMS diff:                  {rms_diff}")
        _log(verbose, f"Log-mel DTW mean distance:          {logmel_dtw}")
        _log(verbose, f"Mean spectral rolloff (tgt/ref):    {rolloff_tgt}, {rolloff_ref}")
        _log(verbose, f"Relative rolloff diff:              {rolloff_diff}")
        _log(verbose, f"RMS Score:                          {rms_score}")
        _log(verbose, f"Log-mel Score:                      {logmel_score}")
        _log(verbose, f"Rolloff Score:                      {rolloff_score}")
        _log(verbose)

        valid = [content_score, speaker_score, duration_score, acoustic_score]
        if any(v is None for v in valid):
            overall = None
        else:
            overall = (
                content_score * self.cfg.overall_content_weight
                + speaker_score * self.cfg.overall_speaker_weight
                + acoustic_score * self.cfg.overall_acoustic_weight
                + duration_score * self.cfg.overall_duration_weight
            )

        scores = Scores(
            speaker=speaker_score,
            content=content_score,
            duration=duration_score,
            acoustic=acoustic_score,
            overall=overall,
        )

        _log(verbose, "--- Scores ---")
        _log(verbose, f"Speaker:  {format_float(scores.speaker)}")
        _log(verbose, f"Content:  {format_float(scores.content)}")
        _log(verbose, f"Duration: {format_float(scores.duration)}")
        _log(verbose, f"Acoustic: {format_float(scores.acoustic)}")
        _log(verbose, f"Overall:  {format_float(scores.overall)}")

        return scores


def evaluate_tts_similarity(
    target_path: str,
    reference_path: str,
    whisper_model: Optional[str] = None,
    scoring_config: Optional[ScoringConfig] = None,
    verbose: bool = False,
    language: str = "",
) -> Scores:
    evaluator = TTSSimilarityEvaluator(
        whisper_model=whisper_model,
        scoring_config=scoring_config,
        language=language,
    )
    return evaluator.evaluate(target_path, reference_path, verbose=verbose)


def evaluate_tts_similarity_dict(**kwargs) -> dict[str, Any]:
    return asdict(evaluate_tts_similarity(**kwargs))


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate similarity between a TTS target wav and a reference wav.")
    p.add_argument("--target", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument(
        "--whisper-model",
        default=None,
        help=f"whisper model name; default `base` for zh/ja and `{DEFAULT_WHISPER_MODEL}` otherwise.",
    )
    p.add_argument(
        "--language",
        default="",
        help="Speech language of the pair (zh/ja score a character error rate and need a multilingual whisper model).",
    )
    p.add_argument("--json-out", default=None)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    scores = evaluate_tts_similarity(
        target_path=args.target,
        reference_path=args.reference,
        whisper_model=args.whisper_model,
        language=args.language,
        verbose=args.verbose,
    )

    if not args.verbose:
        print(json.dumps(asdict(scores), indent=2))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(asdict(scores), f, indent=2, ensure_ascii=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
