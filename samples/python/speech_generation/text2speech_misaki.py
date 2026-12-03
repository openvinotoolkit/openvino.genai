#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Kokoro with a caller-side G2P: misaki produces the phonemes, GenAI runs the acoustic model.

GenAI has no Chinese or Japanese text front end. With ``input_type="phonemes"`` the caller owns that stage, which is
how ``zh`` and ``ja`` are served; this sample connects misaki's G2P output, after two alphabet mappings, to the
pipeline.
"""

import argparse

import numpy as np
import openvino as ov
import openvino_genai
import soundfile as sf

# Kokoro's phoneme alphabet differs from misaki's IPA output, and GenAI rejects a symbol that is not in the model
# vocabulary instead of dropping it, so the mismatches are mapped here:
# - misaki emits an ASCII 'g' for the voiced velar stop, Kokoro's alphabet has the IPA script g (U+0261);
# - misaki uses precomposed letters with a palatal hook (bʲ, dʲ, ɡʲ, kʲ, mʲ, pʲ, rʲ, and ƫ = tʲ), which Kokoro's
#   alphabet does not contain, so they are decomposed into the base consonant followed by the palatalisation mark.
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


def load_speaker_embedding(file_path: str, shape) -> ov.Tensor:
    """Load a float32 voice pack and reshape it to the shape the pipeline expects."""
    data = np.fromfile(file_path, dtype=np.float32)
    if data.size == 0:
        raise RuntimeError(f"Speaker embedding file is empty: {file_path}")
    return ov.Tensor(data.reshape(shape))


def phonemize(text: str, language: str) -> str:
    """Run the front end GenAI does not ship for zh/ja."""
    if language == "zh":
        try:
            from misaki import zh
        except ImportError as error:
            raise SystemExit("This sample needs the zh front end of misaki: pip install 'misaki[zh]'") from error
        # version=None is misaki's legacy zh path (jieba + pypinyin TONE3 + pinyin_to_ipa + cn2an), which is what the
        # Kokoro reference pipeline uses for lang_code='z'.
        phonemes, _ = zh.ZHG2P(version=None)(text)
    elif language == "ja":
        try:
            from misaki import ja
        except ImportError as error:
            raise SystemExit(
                "This sample needs the ja front end of misaki and a dictionary back end: "
                "pip install 'misaki[ja]' pyopenjtalk-plus"
            ) from error
        # misaki returns the phonemes followed by a same-length pitch-contour trace (characters `_`, `-`, `^` and `j`),
        # so the payload is the first half. Keeping misaki's own string matters: it carries the phrase-boundary spaces
        # that the token list does not, and those are what let a long sentence be split into chunks.
        # `version="pyopenjtalk"` is used because it needs no fugashi/unidic dictionary download; misaki's default is
        # the cutlet mode, which this sample has not been verified against.
        returned, _ = ja.JAG2P(version="pyopenjtalk")(text)
        half = len(returned) // 2
        assert returned[half:] and all(char in "_-^j" for char in returned[half:]), "unexpected misaki ja output"
        phonemes = returned[:half]
    else:
        raise SystemExit(f"Unsupported language '{language}': this sample covers zh and ja")

    return "".join(ALPHABET_SUBSTITUTIONS.get(char, char) for char in phonemes)


def main():
    parser = argparse.ArgumentParser(
        description="Kokoro text-to-speech with misaki as the grapheme-to-phoneme front end (zh, ja)."
    )
    parser.add_argument("model_dir", help="Path to the Kokoro model directory exported to OpenVINO")
    parser.add_argument("text", help="Input text in Chinese or Japanese")
    parser.add_argument(
        "speaker_embedding_file_path",
        help="Voice pack (.bin) from the exported model's voices directory, e.g. zf_xiaobei.bin or jf_alpha.bin",
    )
    parser.add_argument(
        "--language", default="zh", choices=["zh", "ja"], help="Language of the input text (default: zh)"
    )
    parser.add_argument("--device", default="CPU", help="Device to run the model on (default: CPU)")
    args = parser.parse_args()

    phonemes = phonemize(args.text, args.language)
    print(f"misaki {args.language} phonemes: {phonemes}")

    pipe = openvino_genai.Text2SpeechPipeline(args.model_dir, args.device)
    speaker_embedding = load_speaker_embedding(args.speaker_embedding_file_path, pipe.get_speaker_embedding_shape())

    result = pipe.generate(phonemes, speaker_embedding, language=args.language, input_type="phonemes")

    speech = np.array(result.speeches[0].data).reshape(-1)
    # fixed output name, like the sibling text2speech.py sample
    sf.write("output_audio.wav", speech, samplerate=result.output_sample_rate, subtype="FLOAT")
    print(f"Saved {speech.size / result.output_sample_rate:.2f} s of audio to output_audio.wav")


if __name__ == "__main__":
    main()
