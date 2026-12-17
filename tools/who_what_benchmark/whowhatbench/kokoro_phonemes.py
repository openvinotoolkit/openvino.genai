# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Caller-side G2P for the Kokoro languages that OpenVINO GenAI has no text front end for.

GenAI ships a text front end for the languages Kokoro supports through espeak-ng (`en-us`, `en-gb`, `es`, `fr-fr`,
`hi`, `it`, `pt-br`). It has none for `zh` and `ja`, so those two are served with
``input_type="phonemes"``: the caller runs the G2P and passes phonemes in the model's alphabet.

This module is that G2P for WWB, built on misaki, the front end the Kokoro reference pipeline uses. For `zh` the two
agree exactly (misaki's legacy path, which Kokoro selects for Kokoro-82M). For `ja` Kokoro's `KPipeline` defaults to
misaki's cutlet backend while this module uses its pyopenjtalk backend, which needs no MeCab dictionary; both are
misaki front ends but they can read the same text differently, so a `ja` comparison carries that difference in addition
to the acoustic model.
"""

from __future__ import annotations

from functools import lru_cache

# Kokoro's phoneme alphabet differs from misaki's IPA output and GenAI rejects (rather than drops) a symbol that is not
# in the model vocabulary, so the two mismatches are mapped here:
# - misaki emits an ASCII 'g' for the voiced velar stop, Kokoro's alphabet has the IPA script g (U+0261);
# - misaki uses precomposed letters with a palatal hook (bʲ, dʲ, ɡʲ, kʲ, mʲ, pʲ, rʲ and ƫ = tʲ), which Kokoro's
#   alphabet does not contain, so they are decomposed into the base consonant and the palatalisation mark.
ALPHABET_SUBSTITUTIONS = {
    "g": "\u0261",
    "\u01ab": "t\u02b2",  # ƫ
    "\u1d80": "b\u02b2",  # ᶀ
    "\u1d81": "d\u02b2",  # ᶁ
    "\u1d83": "\u0261\u02b2",  # ᶃ
    "\u1d84": "k\u02b2",  # ᶄ
    "\u1d86": "m\u02b2",  # ᶆ
    "\u1d88": "p\u02b2",  # ᶈ
    "\u1d89": "r\u02b2",  # ᶉ
}

# Kokoro language tags that GenAI serves on the phoneme path.
PHONEME_INPUT_LANGUAGES = ("zh", "ja")

# Language aliases a caller may use for those two, folded onto the tags above.
PHONEME_LANGUAGE_ALIASES = {
    "z": "zh",
    "cmn": "zh",
    "j": "ja",
    "jp": "ja",
}


# Voice WWB uses when none is given: the first voice of the language that Kokoro-82M ships (see VOICES.md).
DEFAULT_PHONEME_VOICES = {"zh": "zf_xiaobei", "ja": "jf_alpha"}


def default_voice(language: str) -> str:
    """Default Kokoro voice for zh / ja, or an empty string when the language has no WWB default."""
    return DEFAULT_PHONEME_VOICES.get(normalize_language(language), "")


def normalize_language(language: str) -> str:
    """Fold a language tag onto ``zh`` / ``ja`` / its lowercased form.

    A regional or script subtag of a phoneme language (``zh-tw``, ``zh-hans``, ``ja-jp``) collapses onto the language
    itself, because Kokoro has a single Chinese and a single Japanese voice set. Everything else is only lowercased and
    stripped, so ``en-us`` stays ``en-us``.
    """
    tag = (language or "").strip().lower()
    tag = PHONEME_LANGUAGE_ALIASES.get(tag, tag)
    primary_subtag = tag.split("-")[0]
    return primary_subtag if primary_subtag in PHONEME_INPUT_LANGUAGES else tag


def is_phoneme_language(language: str) -> bool:
    """True when the language has no GenAI text front end and must be phonemized by the caller."""
    return normalize_language(language) in PHONEME_INPUT_LANGUAGES


def apply_alphabet_substitutions(phonemes: str) -> str:
    """Map misaki's symbols onto Kokoro's alphabet."""
    return "".join(ALPHABET_SUBSTITUTIONS.get(char, char) for char in phonemes)


def phonemize(text: str, language: str) -> str:
    """Phonemize ``text`` with misaki for a language GenAI has no text front end for.

    Raises:
        ValueError: if the language is not one of ``zh`` / ``ja``.
        ImportError: if the misaki front end for that language is not installed.
    """
    tag = normalize_language(language)
    if tag == "zh":
        phonemes = _phonemize_zh(text)
    elif tag == "ja":
        phonemes = _phonemize_ja(text)
    else:
        raise ValueError(f"phonemize() covers zh and ja only, got '{language}'.")
    return apply_alphabet_substitutions(phonemes)


def _phonemize_zh(text: str) -> str:
    # version=None is misaki's legacy zh path (jieba + pypinyin TONE3 + pinyin_to_ipa + cn2an), which is what the
    # Kokoro reference pipeline uses for lang_code='z'.
    phonemes, _ = _zh_g2p()(text)
    return phonemes


def _phonemize_ja(text: str) -> str:
    # version="pyopenjtalk" keeps the front end free of a MeCab/unidic dictionary download.
    returned, _ = _ja_g2p()(text)
    return split_ja_pitch_trace(returned)


@lru_cache(maxsize=1)
def _zh_g2p():
    try:
        from misaki import zh
    except ImportError as error:
        raise ImportError("Kokoro zh needs the Chinese front end of misaki: pip install 'misaki[zh]'") from error
    return zh.ZHG2P(version=None)


@lru_cache(maxsize=1)
def _ja_g2p():
    try:
        from misaki import ja
    except ImportError as error:
        raise ImportError(
            "Kokoro ja needs the Japanese front end of misaki and its pyopenjtalk back end: "
            "pip install misaki pyopenjtalk-plus"
        ) from error
    return ja.JAG2P(version="pyopenjtalk")


def split_ja_pitch_trace(returned: str) -> str:
    """Return the phonemes from misaki's ja output, which is the phonemes followed by a same-length pitch trace.

    The trace uses the characters ``_``, ``-``, ``^`` and ``j``; the length check matters because ``j`` is also a
    legitimate phoneme, so an odd-length string could otherwise lose one silently.
    """
    if len(returned) % 2:
        raise ValueError(f"Unexpected misaki ja output (odd length, no pitch trace): {returned!r}")
    half = len(returned) // 2
    pitch_trace = returned[half:]
    if not pitch_trace or any(char not in "_-^j" for char in pitch_trace):
        raise ValueError(f"Unexpected misaki ja output (no pitch trace): {returned!r}")
    return returned[:half]
