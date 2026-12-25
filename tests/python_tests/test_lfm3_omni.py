# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tests for LFM3-Omni in VLMPipeline and OmniPipeline.

LFM3-Omni has no separate talker: its language model emits text tokens and speech frames in one
stream, and OmniPipeline decodes the speech inside the VLM, on PA and on SDPA. The checks run on
`optimum-intel-internal-testing/tiny-random-lfm3-omni` and compare with optimum-intel on the
same export. The tiny checkpoint sets no audio sampling, so each code is the argmax, but the
MaskGIT codebook order is drawn from a random generator that differs between torch and GenAI.
Speech is therefore checked for structure (frame counts, the text slots around it, streaming,
seeds) rather than for equal codes.

Exporting the checkpoint needs transformers >= 5.20.2 and an optimum-intel with the LFM3-Omni
export (CVS-197646). `lfm3_omni_model_path` skips with that reason when the installed versions
cannot export it.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import openvino as ov
import openvino_tokenizers
import pytest
import transformers
from huggingface_hub import snapshot_download
from optimum.utils.import_utils import is_transformers_version
from PIL import Image
from transformers.video_utils import VideoMetadata as HFVideoMetadata

import openvino_genai as ov_genai
from utils.atomic_download import AtomicDownloadManager
from utils.constants import get_ov_cache_converted_models_dir
from utils.network import retry_request

pytestmark = pytest.mark.lfm3_omni

MODEL_ID = "optimum-intel-internal-testing/tiny-random-lfm3-omni"
EXPORT_SKIP_REASON = (
    "CVS-197646: exporting LFM3-Omni needs transformers >= 5.20.2 and an optimum-intel with the lfm3_omni export"
)
PROMPT = "Describe what you get."
TEXT_TOKENS = 8
INTERLEAVED_TEXT_SLOTS = 6
INTERLEAVED_AUDIO_FRAMES = 12
VIDEO_FPS = 2.0
# ARM CPUs default to f16. Pipelines and the optimum reference run in f32 so their outputs match exactly.
F32 = {"INFERENCE_PRECISION_HINT": "f32"}
SKIP_PA_ON_MACOS_ARM64 = pytest.mark.skipif(
    sys.platform == "darwin" and platform.machine() == "arm64",
    reason="CVS-194249: PagedAttention needs SVE on ARM64, which macOS arm64 lacks.",
)


def _lfm3_omni_export_supported() -> bool:
    if not is_transformers_version(">=", "5.20.2"):
        return False
    import optimum.exporters.openvino  # noqa: F401  registers the OpenVINO export configs
    from optimum.exporters.tasks import TasksManager

    return "lfm3_omni" in TasksManager._SUPPORTED_MODEL_TYPE


def _export(target_dir: Path) -> None:
    from optimum.intel import OVModelForMultimodalLM

    model_cached = retry_request(lambda: snapshot_download(MODEL_ID))
    processor = transformers.AutoProcessor.from_pretrained(model_cached, trust_remote_code=True)
    model = OVModelForMultimodalLM.from_pretrained(
        model_cached, export=True, trust_remote_code=True, compile=False, load_in_8bit=False
    )
    ov_tokenizer, ov_detokenizer = openvino_tokenizers.convert_tokenizer(processor.tokenizer, with_detokenizer=True)
    ov.save_model(ov_tokenizer, target_dir / "openvino_tokenizer.xml")
    ov.save_model(ov_detokenizer, target_dir / "openvino_detokenizer.xml")
    # Writing safetensors straight to the CI cache mount fails with EIO, so save locally and copy.
    with tempfile.TemporaryDirectory() as processor_dir:
        processor.save_pretrained(processor_dir)
        shutil.copytree(processor_dir, target_dir, dirs_exist_ok=True)
    model.save_pretrained(target_dir)


@pytest.fixture(scope="module")
def lfm3_omni_model_path() -> Path:
    if not _lfm3_omni_export_supported():
        pytest.skip(EXPORT_SKIP_REASON)
    model_dir = get_ov_cache_converted_models_dir() / MODEL_ID.replace("/", "_")
    manager = AtomicDownloadManager(model_dir)
    if not manager.is_complete() and not (model_dir / "openvino_language_model.xml").exists():
        manager.execute(_export)
    return model_dir


@pytest.fixture(scope="module")
def frame_samples(lfm3_omni_model_path: Path) -> int:
    codec = json.loads((lfm3_omni_model_path / "audio_tokenizer" / "config.json").read_text())
    return codec["stft_frame_stack"] * codec["stft_hop_length"]


@pytest.fixture(scope="module")
def omni_pipe(lfm3_omni_model_path: Path) -> ov_genai.OmniPipeline:
    return ov_genai.OmniPipeline(lfm3_omni_model_path, "CPU", **F32)


@pytest.fixture(scope="module", params=["SDPA", pytest.param("PA", marks=SKIP_PA_ON_MACOS_ARM64)])
def omni_chat_pipe(request: pytest.FixtureRequest, lfm3_omni_model_path: Path) -> ov_genai.OmniPipeline:
    # A ChatHistory call keeps the pipeline in chat mode, so prompt calls on it would continue that chat.
    return ov_genai.OmniPipeline(lfm3_omni_model_path, "CPU", ATTENTION_BACKEND=request.param)


@pytest.fixture(scope="module", params=["SDPA", pytest.param("PA", marks=SKIP_PA_ON_MACOS_ARM64)])
def speech_pipe(request: pytest.FixtureRequest, lfm3_omni_model_path: Path) -> ov_genai.OmniPipeline:
    # Both backends decode speech with the same sampler, so every speech behaviour is checked on each.
    return ov_genai.OmniPipeline(lfm3_omni_model_path, "CPU", ATTENTION_BACKEND=request.param, **F32)


@pytest.fixture(scope="module")
def omni_sdpa_pipe(lfm3_omni_model_path: Path) -> ov_genai.OmniPipeline:
    return ov_genai.OmniPipeline(lfm3_omni_model_path, "CPU", ATTENTION_BACKEND="SDPA", **F32)


@pytest.fixture(scope="module")
def omni_pa_pipe(lfm3_omni_model_path: Path) -> ov_genai.OmniPipeline:
    return ov_genai.OmniPipeline(lfm3_omni_model_path, "CPU", ATTENTION_BACKEND="PA", **F32)


@pytest.fixture(scope="module", params=["SDPA", pytest.param("PA", marks=SKIP_PA_ON_MACOS_ARM64)])
def vlm_pipe(request: pytest.FixtureRequest, lfm3_omni_model_path: Path) -> ov_genai.VLMPipeline:
    return ov_genai.VLMPipeline(lfm3_omni_model_path, "CPU", ATTENTION_BACKEND=request.param, **F32)


@pytest.fixture(scope="module")
def vlm_speech_pipe(lfm3_omni_model_path: Path) -> ov_genai.VLMPipeline:
    # Same precision as omni_pipe, so both pipelines decode the same speech.
    return ov_genai.VLMPipeline(lfm3_omni_model_path, "CPU", **F32)


@dataclass(frozen=True)
class OptimumReference:
    model: object  # OVModelForMultimodalLM; imported lazily since the pinned optimum-intel may lack it
    processor: transformers.ProcessorMixin


@pytest.fixture(scope="module")
def optimum_reference(lfm3_omni_model_path: Path) -> OptimumReference:
    from optimum.intel import OVModelForMultimodalLM

    return OptimumReference(
        model=OVModelForMultimodalLM.from_pretrained(
            lfm3_omni_model_path, device="CPU", ov_config=F32, trust_remote_code=True
        ),
        processor=transformers.AutoProcessor.from_pretrained(lfm3_omni_model_path, trust_remote_code=True),
    )


@dataclass(frozen=True)
class Media:
    image: np.ndarray  # [H, W, 3] uint8
    audio: np.ndarray  # [samples] f32, 16 kHz
    video: np.ndarray  # [frames, H, W, 3] uint8


@pytest.fixture(scope="module")
def media() -> Media:
    rng = np.random.default_rng(0)
    seconds = np.arange(16000) / 16000
    return Media(
        image=rng.integers(0, 256, (240, 320, 3), dtype=np.uint8),
        audio=(0.5 * np.sin(2 * np.pi * 440 * seconds)).astype(np.float32),
        video=rng.integers(0, 256, (8, 64, 96, 3), dtype=np.uint8),
    )


def _genai_inputs(case: str, media: Media) -> dict[str, list]:
    inputs: dict[str, list] = {}
    if "image" in case:
        inputs["images"] = [ov.Tensor(media.image[None])]
    if "audio" in case:
        inputs["audios"] = [ov.Tensor(media.audio)]
    if "video" in case:
        metadata = ov_genai.VideoMetadata()
        metadata.fps = VIDEO_FPS
        inputs["videos"] = [ov.Tensor(media.video)]
        inputs["videos_metadata"] = [metadata]
    return inputs


def _optimum_inputs(reference: OptimumReference, case: str, media: Media) -> dict:
    kwargs: dict = {}
    if "image" in case:
        kwargs["image"] = Image.fromarray(media.image)
    if "audio" in case:
        kwargs["audio"] = media.audio
    if "video" in case:
        frames = media.video.shape[0]
        metadata = HFVideoMetadata(total_num_frames=frames, fps=VIDEO_FPS, frames_indices=list(range(frames)))
        kwargs["video"] = (media.video, metadata)
    return reference.model.preprocess_inputs(text=PROMPT, processor=reference.processor, **kwargs)


class TokenCollector(ov_genai.StreamerBase):
    def __init__(self, status: ov_genai.StreamingStatus = ov_genai.StreamingStatus.RUNNING, after: int = 1) -> None:
        super().__init__()
        self.tokens: list[int] = []
        self.status = status
        self.after = after
        self.ends = 0

    def write(self, token: int | list[int]) -> ov_genai.StreamingStatus:
        self.tokens.extend(token if isinstance(token, list) else [token])
        return self.status if len(self.tokens) >= self.after else ov_genai.StreamingStatus.RUNNING

    def end(self) -> None:
        self.ends += 1


def _text_config(max_new_tokens: int) -> ov_genai.GenerationConfig:
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = max_new_tokens
    return config


def _speech_config(max_frames: int, **fields) -> ov_genai.OmniTalkerSpeechConfig:
    config = ov_genai.OmniTalkerSpeechConfig()
    config.max_new_tokens = max_frames
    for name, value in fields.items():
        setattr(config, name, value)
    return config


def _waveform(result: ov_genai.VLMDecodedResults) -> np.ndarray:
    assert len(result.speech_result.waveforms) == 1
    waveform = np.array(result.speech_result.waveforms[0].data, dtype=np.float32)
    assert waveform.shape[:2] == (1, 1)
    assert np.isfinite(waveform).all()
    return waveform.reshape(-1)


class TestSpeechConfigFields:
    def test_defaults(self) -> None:
        config = ov_genai.OmniTalkerSpeechConfig()
        assert config.output_mode == ov_genai.SpeechOutputMode.INTERLEAVED
        assert config.cp_repetition_penalty is None

    @pytest.mark.parametrize(
        "field, value",
        [("output_mode", ov_genai.SpeechOutputMode.SPEECH_ONLY), ("cp_repetition_penalty", 1.3)],
    )
    def test_round_trip(self, field: str, value: object) -> None:
        config = ov_genai.OmniTalkerSpeechConfig()
        setattr(config, field, value)
        expected = pytest.approx(value) if isinstance(value, float) else value
        assert getattr(config, field) == expected


@pytest.mark.parametrize("case", ["text", "image", "video", "audio", "image_audio", "image_video"])
def test_text_matches_optimum(
    vlm_pipe: ov_genai.VLMPipeline, optimum_reference: OptimumReference, media: Media, case: str
) -> None:
    inputs = _optimum_inputs(optimum_reference, case, media)
    expected = optimum_reference.model.generate(
        **inputs, max_new_tokens=TEXT_TOKENS, do_sample=False, generation_mode="text"
    )[0, inputs["input_ids"].shape[1] :].tolist()
    collector = TokenCollector()
    vlm_pipe.generate(
        PROMPT, generation_config=_text_config(TEXT_TOKENS), streamer=collector, **_genai_inputs(case, media)
    )
    assert collector.tokens == expected


def test_text_mode_masks_speech_tokens(vlm_pipe: ov_genai.VLMPipeline, optimum_reference: OptimumReference) -> None:
    # Unmasked, the tiny model samples the audio placeholder at the 7th token of this prompt.
    prompt = "aloud Perform"
    inputs = optimum_reference.model.preprocess_inputs(text=prompt, processor=optimum_reference.processor)
    expected = optimum_reference.model.generate(
        **inputs, max_new_tokens=TEXT_TOKENS, do_sample=False, generation_mode="text"
    )[0, inputs["input_ids"].shape[1] :].tolist()
    collector = TokenCollector()
    vlm_pipe.generate(prompt, generation_config=_text_config(TEXT_TOKENS), streamer=collector)
    assert collector.tokens == expected


@SKIP_PA_ON_MACOS_ARM64
def test_pa_text_with_adapter_config(lfm3_omni_model_path: Path) -> None:
    pipe = ov_genai.VLMPipeline(
        lfm3_omni_model_path, "CPU", ATTENTION_BACKEND="PA", adapters=ov_genai.AdapterConfig(), **F32
    )
    collector = TokenCollector()
    pipe.generate(PROMPT, generation_config=_text_config(2), streamer=collector)
    assert len(collector.tokens) == 2


def test_rejects_beam_search(vlm_pipe: ov_genai.VLMPipeline) -> None:
    config = _text_config(2)
    config.num_beams = 2
    with pytest.raises(RuntimeError, match="Beam search is not supported"):
        vlm_pipe.generate(PROMPT, generation_config=config)


def test_tagged_audio_matches_optimum(
    vlm_pipe: ov_genai.VLMPipeline, optimum_reference: OptimumReference, media: Media
) -> None:
    processor = optimum_reference.processor
    content = [{"type": "text", "text": "Listen: "}, {"type": "audio"}, {"type": "text", "text": " What is it?"}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    inputs = processor(text=[prompt], audio=[media.audio], sampling_rate=16000, return_tensors="pt")
    expected = optimum_reference.model.generate(
        **inputs, max_new_tokens=TEXT_TOKENS, do_sample=False, generation_mode="text"
    )[0, inputs["input_ids"].shape[1] :].tolist()
    collector = TokenCollector()
    vlm_pipe.generate(
        "Listen: <ov_genai_audio_0> What is it?",
        audios=[ov.Tensor(media.audio)],
        generation_config=_text_config(TEXT_TOKENS),
        streamer=collector,
    )
    assert collector.tokens == expected


def test_chat_history_matches_optimum(
    vlm_pipe: ov_genai.VLMPipeline, optimum_reference: OptimumReference, media: Media
) -> None:
    # An image turn, a fixed assistant reply and an audio turn: media from both user turns in one prompt.
    answer = "It is noise."
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "And this?"}]},
    ]
    processor = optimum_reference.processor
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        text=[prompt],
        images=[Image.fromarray(media.image)],
        audio=[media.audio],
        sampling_rate=16000,
        return_tensors="pt",
    )
    expected = optimum_reference.model.generate(
        **inputs, max_new_tokens=TEXT_TOKENS, do_sample=False, generation_mode="text"
    )[0, inputs["input_ids"].shape[1] :].tolist()

    # Media indices are conversation-absolute: each call passes the media of its newest user message.
    history = ov_genai.ChatHistory()
    history.append({"role": "user", "content": "<ov_genai_image_0>What is this?"})
    vlm_pipe.generate(history, images=[ov.Tensor(media.image[None])], generation_config=_text_config(1))
    history.append({"role": "assistant", "content": answer})
    history.append({"role": "user", "content": "<ov_genai_audio_0>And this?"})
    collector = TokenCollector()
    vlm_pipe.generate(
        history, audios=[ov.Tensor(media.audio)], generation_config=_text_config(TEXT_TOKENS), streamer=collector
    )
    assert collector.tokens == expected


@pytest.mark.parametrize("max_frames", [1, 4, INTERLEAVED_AUDIO_FRAMES + 1])
def test_interleaved_matches_optimum_layout(
    omni_pipe: ov_genai.OmniPipeline, optimum_reference: OptimumReference, frame_samples: int, max_frames: int
) -> None:
    # The first text slots come before any speech frame, so they are greedy and match exactly.
    inputs = optimum_reference.model.preprocess_inputs(text=PROMPT, processor=optimum_reference.processor)
    slots, _ = optimum_reference.model.generate(
        **inputs, max_new_tokens=INTERLEAVED_TEXT_SLOTS + max_frames, do_sample=False, return_audio=True
    )
    expected_text = slots[0, inputs["input_ids"].shape[1] + 1 :][:INTERLEAVED_TEXT_SLOTS].tolist()
    collector = TokenCollector()
    result = omni_pipe.generate(
        PROMPT,
        text_config=_text_config(1000),
        talker_speech_config=_speech_config(max_frames),
        streamer=collector,
    )
    text_blocks = 1 + (max_frames - 1) // INTERLEAVED_AUDIO_FRAMES
    assert len(collector.tokens) == text_blocks * INTERLEAVED_TEXT_SLOTS
    assert collector.tokens[:INTERLEAVED_TEXT_SLOTS] == expected_text
    assert _waveform(result).size == max_frames * frame_samples


@pytest.mark.parametrize("chunk_frames", [1, 3])
def test_streamed_chunks_form_the_waveform(
    speech_pipe: ov_genai.OmniPipeline, frame_samples: int, chunk_frames: int
) -> None:
    chunks: list[np.ndarray] = []

    def on_chunk(chunk: ov.Tensor) -> ov_genai.StreamingStatus:
        chunks.append(np.array(chunk.data, dtype=np.float32).reshape(-1))
        return ov_genai.StreamingStatus.RUNNING

    result = speech_pipe.generate(
        PROMPT,
        text_config=_text_config(1000),
        talker_speech_config=_speech_config(7, audio_chunk_frames=chunk_frames),
        speech_streamer=on_chunk,
    )
    # One chunk per full group of frames, then the flush of the held-back ISTFT overlap.
    assert len(chunks) == 7 // chunk_frames + 1
    np.testing.assert_array_equal(np.concatenate(chunks), _waveform(result))
    assert _waveform(result).size == 7 * frame_samples


def _speech(pipe: ov_genai.OmniPipeline, streamed: bool, **fields) -> np.ndarray:
    config = _speech_config(30, rng_seed=3, **fields)
    kwargs = {"speech_streamer": lambda chunk: ov_genai.StreamingStatus.RUNNING} if streamed else {}
    return _waveform(pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config, **kwargs))


@pytest.mark.parametrize("left_context_frames", [None, 0], ids=["default", "no_context"])
def test_streaming_left_context(speech_pipe: ov_genai.OmniPipeline, left_context_frames: int | None) -> None:
    # 30 frames is more than the default left context, so later chunks drop the start.
    fields = {} if left_context_frames is None else {"audio_chunk_left_context_frames": left_context_frames}
    streamed = _speech(speech_pipe, True, audio_chunk_frames=2, **fields)
    one_shot = _speech(speech_pipe, False)
    if left_context_frames is None:
        np.testing.assert_allclose(streamed, one_shot, atol=1e-5)
    else:
        assert streamed.size == one_shot.size
        assert not np.allclose(streamed, one_shot, atol=1e-5)


def test_chunk_settings_do_not_change_unstreamed_speech(speech_pipe: ov_genai.OmniPipeline) -> None:
    chunked = _speech(speech_pipe, False, audio_chunk_frames=2, audio_chunk_left_context_frames=0)
    np.testing.assert_array_equal(chunked, _speech(speech_pipe, False))


@pytest.mark.parametrize("field, value", [("cp_temperature", 0.5), ("cp_top_k", 4), ("cp_repetition_penalty", 2.0)])
def test_speech_sampling_fields_change_speech(speech_pipe: ov_genai.OmniPipeline, field: str, value: float) -> None:
    def speech(**fields) -> np.ndarray:
        config = _speech_config(8, rng_seed=0, **fields)
        return _waveform(speech_pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config))

    assert not np.array_equal(speech(**{field: value}), speech())


def test_max_new_tokens_caps_text_and_speech_slots(speech_pipe: ov_genai.OmniPipeline, frame_samples: int) -> None:
    collector = TokenCollector()
    result = speech_pipe.generate(
        PROMPT,
        text_config=_text_config(INTERLEAVED_TEXT_SLOTS + 3),
        talker_speech_config=_speech_config(100),
        streamer=collector,
    )
    assert len(collector.tokens) == INTERLEAVED_TEXT_SLOTS
    assert _waveform(result).size == 3 * frame_samples


@pytest.mark.parametrize("after", [1, INTERLEAVED_TEXT_SLOTS], ids=["first_token", "last_token_of_block"])
@pytest.mark.parametrize(
    "status",
    [ov_genai.StreamingStatus.STOP, ov_genai.StreamingStatus.CANCEL, ov_genai.StreamingStatus.TOOL_CALL_STOP],
)
def test_text_streamer_ends_speech_generation(
    omni_sdpa_pipe: ov_genai.OmniPipeline, status: ov_genai.StreamingStatus, after: int
) -> None:
    # SDPA writes the text streamer on the decoding thread, and the interleaved answer opens with a text block, so no
    # frame may follow the token on which the streamer ends the turn. PA streams text asynchronously, as CB does.
    collector = TokenCollector(status, after)
    chunks: list[ov.Tensor] = []

    def on_chunk(chunk: ov.Tensor) -> ov_genai.StreamingStatus:
        chunks.append(chunk)
        return ov_genai.StreamingStatus.RUNNING

    result = omni_sdpa_pipe.generate(
        PROMPT,
        text_config=_text_config(1000),
        talker_speech_config=_speech_config(8, audio_chunk_frames=1),
        streamer=collector,
        speech_streamer=on_chunk,
    )
    assert len(collector.tokens) == after
    assert chunks == []
    assert result.speech_result.waveforms == []


@SKIP_PA_ON_MACOS_ARM64
@pytest.mark.parametrize("chunk_frames", [1, 9], ids=["regular_chunk", "final_flush"])
@pytest.mark.parametrize("status", [ov_genai.StreamingStatus.STOP, ov_genai.StreamingStatus.CANCEL])
def test_paged_attention_slow_text_streamer_does_not_stall_speech(
    omni_pa_pipe: ov_genai.OmniPipeline, chunk_frames: int, status: ov_genai.StreamingStatus
) -> None:
    # The first write waits for a speech chunk, which only a decode that goes on without the text streamer can make.
    chunk_streamed = threading.Event()

    class BlockingStreamer(TokenCollector):
        unblocked = False

        def write(self, token: int | list[int]) -> ov_genai.StreamingStatus:
            super().write(token)
            self.unblocked = chunk_streamed.wait(timeout=5)
            return status

    def on_chunk(chunk: ov.Tensor) -> ov_genai.StreamingStatus:
        chunk_streamed.set()
        return ov_genai.StreamingStatus.RUNNING

    collector = BlockingStreamer()
    result = omni_pa_pipe.generate(
        PROMPT,
        text_config=_text_config(1000),
        talker_speech_config=_speech_config(8, audio_chunk_frames=chunk_frames),
        streamer=collector,
        speech_streamer=on_chunk,
    )
    assert collector.unblocked
    # The stop takes effect in a later step: the slots generated meanwhile stay, but no later token is streamed.
    assert len(collector.tokens) == 1
    assert result.finish_reasons == [ov_genai.GenerationFinishReason.STOP]
    assert result.speech_result.waveforms


@pytest.mark.parametrize("status", [ov_genai.StreamingStatus.STOP, ov_genai.StreamingStatus.CANCEL])
def test_speech_streamer_ends_speech_generation(
    speech_pipe: ov_genai.OmniPipeline, frame_samples: int, status: ov_genai.StreamingStatus
) -> None:
    chunks: list[np.ndarray] = []

    def on_chunk(chunk: ov.Tensor) -> ov_genai.StreamingStatus:
        chunks.append(np.array(chunk.data, dtype=np.float32).reshape(-1))
        return status

    result = speech_pipe.generate(
        PROMPT,
        text_config=_text_config(1000),
        talker_speech_config=_speech_config(10, audio_chunk_frames=2),
        speech_streamer=on_chunk,
    )
    # The streamer gets no write() after it ends the stream, so the held-back ISTFT overlap is dropped.
    assert len(chunks) == 1
    waveform = _waveform(result)
    np.testing.assert_array_equal(chunks[0], waveform)
    assert waveform.size < 2 * frame_samples


def test_seed_controls_speech(speech_pipe: ov_genai.OmniPipeline) -> None:
    def speech(seed: int) -> np.ndarray:
        config = _speech_config(4, rng_seed=seed)
        return _waveform(speech_pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config))

    np.testing.assert_array_equal(speech(0), speech(0))
    assert not np.array_equal(speech(0), speech(1))


def test_sampled_text_and_speech_follow_the_seed(speech_pipe: ov_genai.OmniPipeline) -> None:
    # Runs on every platform, including Windows, where the sampled PA_MATCHES_SDPA_CASES entry is skipped.
    def run(do_sample: bool) -> tuple[list[str], list[int], np.ndarray]:
        text_config = _text_config(1000)
        text_config.do_sample, text_config.temperature, text_config.top_p, text_config.rng_seed = do_sample, 0.7, 0.9, 5
        speech_config = _speech_config(26, cp_temperature=0.5, cp_top_k=4, cp_repetition_penalty=2.0, rng_seed=7)
        collector = TokenCollector()
        result = speech_pipe.generate(
            PROMPT, text_config=text_config, talker_speech_config=speech_config, streamer=collector
        )
        return result.texts, collector.tokens, _waveform(result)

    texts, tokens, waveform = run(True)
    again_texts, again_tokens, again_waveform = run(True)
    assert again_texts == texts
    assert again_tokens == tokens
    np.testing.assert_array_equal(again_waveform, waveform)
    assert run(False)[0] != texts


def test_speech_only_mode(speech_pipe: ov_genai.OmniPipeline, frame_samples: int) -> None:
    collector = TokenCollector()
    result = speech_pipe.generate(
        PROMPT,
        text_config=_text_config(1000),
        talker_speech_config=_speech_config(5, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY),
        streamer=collector,
    )
    # Speech starts at once: no text precedes the first frame, and the frame cap ends the turn.
    assert collector.tokens == []
    assert _waveform(result).size == 5 * frame_samples


def test_chat_history_speech(omni_chat_pipe: ov_genai.OmniPipeline, frame_samples: int) -> None:
    # The usage from the LFM3-Omni Notes in the docs: the voice is set in the system prompt.
    history = ov_genai.ChatHistory()
    history.append({"role": "system", "content": "Perform TTS in American English using a female voice."})
    history.append({"role": "user", "content": "OpenVINO GenAI runs LFM3-Omni."})
    config = _speech_config(4, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY)
    result = omni_chat_pipe.generate(history, text_config=_text_config(1000), talker_speech_config=config)
    assert _waveform(result).size == 4 * frame_samples


def _speech_with_templated_marker(model_path: Path, backend: str) -> tuple[np.ndarray, np.ndarray]:
    # A fresh pipeline, since the chat template is changed. Returns the speech of a prompt call and a ChatHistory call.
    config = json.loads((model_path / "config.json").read_text())
    pipe = ov_genai.VLMPipeline(model_path, "CPU", ATTENTION_BACKEND=backend, **F32)
    tokenizer = pipe.get_tokenizer()
    marker = tokenizer.decode([config["audio_start_token_id"]], skip_special_tokens=False)
    pipe.set_chat_template(tokenizer.chat_template + marker)
    speech_only = _speech_config(4, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY)

    def speech(prompt: str | ov_genai.ChatHistory) -> np.ndarray:
        return _waveform(pipe.generate(prompt, generation_config=_text_config(1000), talker_speech_config=speech_only))

    # A prompt call first: a ChatHistory call leaves the pipeline in chat mode.
    from_prompt = speech(PROMPT)
    history = ov_genai.ChatHistory()
    history.append({"role": "user", "content": PROMPT})
    return from_prompt, speech(history)


@pytest.mark.parametrize("backend", ["SDPA", pytest.param("PA", marks=SKIP_PA_ON_MACOS_ARM64)])
def test_chat_history_keeps_a_templated_speech_marker(lfm3_omni_model_path: Path, backend: str) -> None:
    # A template that already ends with the speech marker gets no second one, on ChatHistory as on a prompt.
    from_prompt, from_history = _speech_with_templated_marker(lfm3_omni_model_path, backend)
    np.testing.assert_allclose(from_history, from_prompt, atol=1e-5)


@SKIP_PA_ON_MACOS_ARM64
def test_templated_speech_marker_matches_between_backends(lfm3_omni_model_path: Path) -> None:
    # Both backends read the marker from the templated prompt, so neither appends a second one.
    sdpa_prompt, sdpa_history = _speech_with_templated_marker(lfm3_omni_model_path, "SDPA")
    pa_prompt, pa_history = _speech_with_templated_marker(lfm3_omni_model_path, "PA")
    np.testing.assert_array_equal(pa_prompt, sdpa_prompt)
    np.testing.assert_array_equal(pa_history, sdpa_history)


def test_chat_turn_after_speech_matches_text_turn(omni_chat_pipe: ov_genai.OmniPipeline) -> None:
    # The conv layers make every ChatHistory call decode the full history, so state left by speech must not leak.
    history = ov_genai.ChatHistory()
    history.append({"role": "user", "content": PROMPT})
    answer = omni_chat_pipe.generate(history, text_config=_text_config(1000), talker_speech_config=_speech_config(2))
    history.append({"role": "assistant", "content": answer.texts[0]})
    history.append({"role": "user", "content": "And then?"})
    text_only = _speech_config(1, return_audio=False)

    def next_turn() -> list[int]:
        collector = TokenCollector()
        omni_chat_pipe.generate(
            history, text_config=_text_config(TEXT_TOKENS), talker_speech_config=text_only, streamer=collector
        )
        return collector.tokens

    after_speech = next_turn()
    assert len(after_speech) == TEXT_TOKENS
    assert after_speech == next_turn()


def test_empty_audio_keeps_its_index(vlm_pipe: ov_genai.VLMPipeline, media: Media) -> None:
    # Both prompts expand to the same tags: the empty audio first, then the real one.
    def tokens(prompt: str, audios: list[ov.Tensor]) -> list[int]:
        history = ov_genai.ChatHistory()
        history.append({"role": "user", "content": prompt})
        collector = TokenCollector()
        vlm_pipe.generate(history, audios=audios, generation_config=_text_config(TEXT_TOKENS), streamer=collector)
        return collector.tokens

    empty = ov.Tensor(np.zeros(0, dtype=np.float32))
    audio = ov.Tensor(media.audio)
    first = tokens("<ov_genai_audio_0><ov_genai_audio_1> What is it?", [empty, audio])
    assert len(first) == TEXT_TOKENS
    assert first == tokens("<ov_genai_audio_1><ov_genai_audio_0> What is it?", [audio, empty])


@SKIP_PA_ON_MACOS_ARM64
def test_default_backend_sets_chat_template(lfm3_omni_model_path: Path) -> None:
    # PA is the default backend, so it must take a custom template as SDPA does. Fresh pipelines keep fixtures intact.
    plain_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"

    def tokens(pipe: ov_genai.VLMPipeline) -> list[int]:
        pipe.set_chat_template(plain_template)
        collector = TokenCollector()
        pipe.generate(PROMPT, generation_config=_text_config(TEXT_TOKENS), streamer=collector)
        return collector.tokens

    default_pipe = ov_genai.VLMPipeline(lfm3_omni_model_path, "CPU", **F32)
    sdpa_pipe = ov_genai.VLMPipeline(lfm3_omni_model_path, "CPU", ATTENTION_BACKEND="SDPA", **F32)
    assert tokens(default_pipe) == tokens(sdpa_pipe)
    assert default_pipe.get_tokenizer().chat_template == plain_template


def test_speech_only_first_frame_follows_the_prompt(speech_pipe: ov_genai.OmniPipeline) -> None:
    # The first frame comes from the prefill hidden state, which must be the one of the last prompt position.
    def first_frame(prompt: str) -> np.ndarray:
        config = _speech_config(1, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY)
        return _waveform(speech_pipe.generate(prompt, text_config=_text_config(1000), talker_speech_config=config))

    assert not np.array_equal(first_frame(PROMPT), first_frame("Say something else."))


def test_top_k_zero_disables_top_k(omni_pipe: ov_genai.OmniPipeline) -> None:
    def text_tokens(**fields) -> list[int]:
        config = _text_config(1000)
        config.do_sample = True
        config.rng_seed = 7
        for name, value in fields.items():
            setattr(config, name, value)
        collector = TokenCollector()
        omni_pipe.generate(PROMPT, text_config=config, talker_speech_config=_speech_config(2), streamer=collector)
        return collector.tokens

    assert text_tokens(top_k=0) == text_tokens()


@pytest.mark.parametrize("do_sample", [False, True])
def test_speech_score_follows_text_sampling(speech_pipe: ov_genai.OmniPipeline, do_sample: bool) -> None:
    # As in the text pipelines: a sampled answer scores the sum of its token log-probabilities, a greedy one 0.
    config = _text_config(8)
    config.do_sample = do_sample
    config.rng_seed = 7
    result = speech_pipe.generate(PROMPT, text_config=config, talker_speech_config=_speech_config(2))
    if do_sample:
        assert result.scores[0] < 0.0
    else:
        assert result.scores[0] == 0.0


def test_rejects_echo(omni_pipe: ov_genai.OmniPipeline) -> None:
    config = _text_config(4)
    config.echo = True
    with pytest.raises(RuntimeError, match="echo"):
        omni_pipe.generate(PROMPT, text_config=config, talker_speech_config=_speech_config(4))


def test_rejects_reasoning_budget(omni_pipe: ov_genai.OmniPipeline) -> None:
    config = _text_config(4)
    config.reasoning_config = ov_genai.ReasoningConfig(budget=1, end_token_id=1)
    with pytest.raises(RuntimeError, match="reasoning budget"):
        omni_pipe.generate(PROMPT, text_config=config, talker_speech_config=_speech_config(4))


class FailingStreamer(ov_genai.StreamerBase):
    def write(self, token: int | list[int]) -> ov_genai.StreamingStatus:
        raise ValueError("streamer failure")

    def end(self) -> None:
        pass


class EndCounter(ov_genai.OmniSpeechStreamerBase):
    def __init__(self, fail_end: bool = False) -> None:
        super().__init__()
        self.ends = 0
        self.fail_end = fail_end

    def write(self, chunk: ov.Tensor) -> ov_genai.StreamingStatus:
        return ov_genai.StreamingStatus.RUNNING

    def end(self) -> None:
        self.ends += 1
        if self.fail_end:
            raise ValueError("speech streamer end failure")


@pytest.mark.parametrize(
    "fields, streamer, error",
    [
        ({}, None, None),
        ({"speaker": "Ethan"}, None, "no speaker selection"),
        ({"cp_repetition_penalty": 0.0}, None, "cp_repetition_penalty must be > 0"),
        ({}, "failing", "streamer failure"),
        ({}, "failing_end", "speech streamer end failure"),
    ],
    ids=[
        "finished",
        "rejected_config",
        "invalid_shared_field",
        "failing_text_streamer",
        "failing_speech_streamer_end",
    ],
)
def test_speech_streamer_end_is_called_once(
    speech_pipe: ov_genai.OmniPipeline, fields: dict, streamer: str | None, error: str | None
) -> None:
    counter = EndCounter(fail_end=streamer == "failing_end")
    kwargs = {"streamer": FailingStreamer()} if streamer == "failing" else {}

    def run() -> None:
        speech_pipe.generate(
            PROMPT,
            text_config=_text_config(1000),
            talker_speech_config=_speech_config(2, **fields),
            speech_streamer=counter,
            **kwargs,
        )

    if error is None:
        run()
    else:
        with pytest.raises(Exception, match=error):
            run()
    assert counter.ends == 1


def test_speech_streamer_end_failure_leaves_chat_unchanged(vlm_pipe: ov_genai.VLMPipeline, media: Media) -> None:
    speech = _speech_config(2, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY)

    def new_history() -> ov_genai.ChatHistory:
        history = ov_genai.ChatHistory()
        history.append({"role": "user", "content": PROMPT})
        return history

    def generate(
        prompt: ov_genai.ChatHistory, speech_streamer: EndCounter, images: list[ov.Tensor]
    ) -> ov_genai.VLMDecodedResults:
        return vlm_pipe.generate(
            prompt,
            images=images,
            generation_config=_text_config(1000),
            talker_speech_config=speech,
            speech_streamer=speech_streamer,
        )

    expected = generate(new_history(), EndCounter(), [])

    failing_streamer = EndCounter(fail_end=True)
    retry_streamer = EndCounter()
    prompt = new_history()
    with pytest.raises(ValueError, match="speech streamer end failure"):
        generate(prompt, failing_streamer, [ov.Tensor(media.image[None])])
    assert failing_streamer.ends == 1
    actual = generate(prompt, retry_streamer, [])
    assert retry_streamer.ends == 1

    assert actual.perf_metrics.get_num_input_tokens() == expected.perf_metrics.get_num_input_tokens()
    np.testing.assert_array_equal(_waveform(actual), _waveform(expected))


class FailingSpeechStreamer(ov_genai.OmniSpeechStreamerBase):
    def write(self, chunk: ov.Tensor) -> ov_genai.StreamingStatus:
        raise ValueError("speech chunk failure")

    def end(self) -> None:
        pass


def test_speech_streamer_failure_ends_text_streamer(speech_pipe: ov_genai.OmniPipeline) -> None:
    collector = TokenCollector()
    with pytest.raises(Exception, match="speech chunk failure"):
        speech_pipe.generate(
            PROMPT,
            text_config=_text_config(1000),
            talker_speech_config=_speech_config(8, audio_chunk_frames=1),
            streamer=collector,
            speech_streamer=FailingSpeechStreamer(),
        )
    assert collector.tokens
    assert collector.ends == 1


def test_vlm_pipeline_ends_speech_streamer_on_rejected_config(vlm_pipe: ov_genai.VLMPipeline) -> None:
    # Called on VLMPipeline directly: both backends reject the speaker.
    counter = EndCounter()
    with pytest.raises(RuntimeError):
        vlm_pipe.generate(
            PROMPT,
            generation_config=_text_config(4),
            talker_speech_config=_speech_config(2, speaker="Ethan"),
            speech_streamer=counter,
        )
    assert counter.ends == 1


@pytest.mark.parametrize("backend", ["SDPA", pytest.param("PA", marks=SKIP_PA_ON_MACOS_ARM64)])
@pytest.mark.parametrize(
    "missing, request_kwargs",
    [
        (["depth_decoder", "audio_out_embeddings", "audio_decoder"], {"talker_speech_config": _speech_config(2)}),
        (["audio_encoder"], {"audios": [ov.Tensor(np.zeros(16000, dtype=np.float32))]}),
    ],
    ids=["speech_models", "audio_encoder"],
)
def test_text_works_without_unused_models(
    lfm3_omni_model_path: Path, tmp_path: Path, missing: list[str], request_kwargs: dict, backend: str
) -> None:
    # These models are optional: a text-only call works without their files, and a call that needs them names them.
    skipped = {f"openvino_{name}_model.{suffix}" for name in missing for suffix in ("xml", "bin")}
    for item in lfm3_omni_model_path.iterdir():
        if item.name not in skipped:
            (tmp_path / item.name).symlink_to(item)
    pipe = ov_genai.VLMPipeline(tmp_path, "CPU", ATTENTION_BACKEND=backend)
    assert pipe.generate(PROMPT, generation_config=_text_config(TEXT_TOKENS)).texts[0]
    with pytest.raises(RuntimeError, match=f"openvino_{missing[0]}_model"):
        pipe.generate(PROMPT, generation_config=_text_config(TEXT_TOKENS), **request_kwargs)


def test_vlm_pipeline_returns_omni_pipeline_speech(
    vlm_speech_pipe: ov_genai.VLMPipeline, omni_pipe: ov_genai.OmniPipeline, frame_samples: int
) -> None:
    # No speech streamer: the waveform comes back in speech_result only.
    config = _speech_config(4, rng_seed=3)
    result = vlm_speech_pipe.generate(PROMPT, generation_config=_text_config(1000), talker_speech_config=config)
    waveform = _waveform(result)
    assert waveform.size == 4 * frame_samples
    assert result.speech_result.perf_metrics.num_generated_samples == waveform.size
    omni_result = omni_pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config)
    np.testing.assert_array_equal(waveform, _waveform(omni_result))


@pytest.mark.parametrize("chat_history", [False, True], ids=["prompt", "chat_history"])
def test_vlm_pipeline_speech_with_image(
    vlm_pipe: ov_genai.VLMPipeline, media: Media, frame_samples: int, chat_history: bool
) -> None:
    # images= selects the typed Python overload, which must still pass the speech config on.
    prompt: str | ov_genai.ChatHistory = PROMPT
    if chat_history:
        prompt = ov_genai.ChatHistory()
        prompt.append({"role": "user", "content": PROMPT})
    result = vlm_pipe.generate(
        prompt,
        images=[ov.Tensor(media.image[None])],
        generation_config=_text_config(1000),
        talker_speech_config=_speech_config(2),
    )
    assert _waveform(result).size == 2 * frame_samples


def test_vlm_pipeline_text_only_does_not_end_speech_streamer(vlm_pipe: ov_genai.VLMPipeline) -> None:
    # end() marks the end of speech generation, and a text-only call has none.
    counter = EndCounter()
    vlm_pipe.generate(
        PROMPT,
        generation_config=_text_config(4),
        talker_speech_config=_speech_config(2, return_audio=False),
        speech_streamer=counter,
    )
    assert counter.ends == 0


def test_tool_call_stop_ends_the_turn(speech_pipe: ov_genai.OmniPipeline) -> None:
    collector = TokenCollector(ov_genai.StreamingStatus.TOOL_CALL_STOP)
    result = speech_pipe.generate(
        PROMPT, text_config=_text_config(1000), talker_speech_config=_speech_config(8), streamer=collector
    )
    assert len(collector.tokens) == 1
    assert result.finish_reasons == [ov_genai.GenerationFinishReason.TOOL_CALL]


@pytest.mark.parametrize(
    "status, reason",
    [
        (ov_genai.StreamingStatus.STOP, ov_genai.GenerationFinishReason.STOP),
        (ov_genai.StreamingStatus.TOOL_CALL_STOP, ov_genai.GenerationFinishReason.TOOL_CALL),
        (ov_genai.StreamingStatus.CANCEL, ov_genai.GenerationFinishReason.STOP),
    ],
)
def test_streamer_stop_on_last_allowed_token_keeps_its_reason(
    speech_pipe: ov_genai.OmniPipeline, status: ov_genai.StreamingStatus, reason: ov_genai.GenerationFinishReason
) -> None:
    # max_new_tokens ends the request on the same token, but the streamer's reason is reported, even when PA streams
    # text asynchronously and the callback replies after the sampler ended the request.
    collector = TokenCollector(status)
    result = speech_pipe.generate(
        PROMPT, text_config=_text_config(1), talker_speech_config=_speech_config(8), streamer=collector
    )
    assert len(collector.tokens) == 1
    assert result.finish_reasons == [reason]


@pytest.mark.parametrize("ending", ["cancel", "error"])
def test_text_streamer_ending_on_last_token_leaves_chat_unchanged(vlm_pipe: ov_genai.VLMPipeline, ending: str) -> None:
    # The cancel or error of the last token's callback must roll the turn back before the chat history is kept.
    # Only the failing turn decodes speech: return_audio=False runs plain VLM text generation, without the speech hook.
    text_only = _speech_config(2, return_audio=False)
    speech = _speech_config(2)

    def new_history() -> ov_genai.ChatHistory:
        return ov_genai.ChatHistory([{"role": "user", "content": PROMPT}])

    def text_turn(history: ov_genai.ChatHistory) -> str:
        return vlm_pipe.generate(
            history, generation_config=_text_config(TEXT_TOKENS), talker_speech_config=text_only
        ).texts[0]

    expected = text_turn(new_history())
    history = new_history()
    if ending == "cancel":
        streamer = TokenCollector(ov_genai.StreamingStatus.CANCEL)
        vlm_pipe.generate(history, generation_config=_text_config(1), talker_speech_config=speech, streamer=streamer)
    else:
        with pytest.raises(Exception, match="streamer failure"):
            vlm_pipe.generate(
                history, generation_config=_text_config(1), talker_speech_config=speech, streamer=FailingStreamer()
            )
    actual = text_turn(history)
    assert expected
    assert actual == expected


def test_text_streamer_cancel_reports_speech_reason(speech_pipe: ov_genai.OmniPipeline) -> None:
    # The request is cancelled long before max_new_tokens, so the sampler has not set a reason.
    result = speech_pipe.generate(
        PROMPT,
        text_config=_text_config(1000),
        talker_speech_config=_speech_config(8),
        streamer=TokenCollector(ov_genai.StreamingStatus.CANCEL, after=2),
    )
    assert result.finish_reasons == [ov_genai.GenerationFinishReason.STOP]


def test_default_stop_token_ids_end_speech_generation(speech_pipe: ov_genai.OmniPipeline) -> None:
    first = TokenCollector(ov_genai.StreamingStatus.STOP)
    speech_pipe.generate(PROMPT, text_config=_text_config(1), talker_speech_config=_speech_config(8), streamer=first)
    vlm = speech_pipe.get_vlm()
    defaults = vlm.get_generation_config()
    config = vlm.get_generation_config()
    config.stop_token_ids = set(defaults.stop_token_ids) | {first.tokens[0]}
    vlm.set_generation_config(config)
    collector = TokenCollector()
    try:
        # A request without stop ids or EOS takes both from the pipeline defaults.
        speech_pipe.generate(
            PROMPT, text_config=_text_config(1000), talker_speech_config=_speech_config(8), streamer=collector
        )
    finally:
        vlm.set_generation_config(defaults)
    assert collector.tokens == first.tokens


def test_speech_submodel_properties_are_accepted(lfm3_omni_model_path: Path, frame_samples: int) -> None:
    roles = ["depth_decoder", "audio_out_embeddings", "audio_decoder"]
    properties = {"MODEL_PROPERTIES": {role: {"INFERENCE_PRECISION_HINT": "f32"} for role in roles}}
    pipe = ov_genai.OmniPipeline(lfm3_omni_model_path, "CPU", **properties)
    result = pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=_speech_config(2))
    assert _waveform(result).size == 2 * frame_samples


def test_text_only_returns_no_speech(speech_pipe: ov_genai.OmniPipeline) -> None:
    result = speech_pipe.generate(
        PROMPT, text_config=_text_config(TEXT_TOKENS), talker_speech_config=_speech_config(4, return_audio=False)
    )
    assert result.speech_result.waveforms == []
    assert result.texts[0]


def test_has_no_talker(omni_pipe: ov_genai.OmniPipeline) -> None:
    assert omni_pipe.get_talker() is None


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"speaker": "Ethan"}, "no speaker selection"),
        ({"talker_top_k": 5}, "no separate talker"),
    ],
)
def test_rejects_talker_fields(speech_pipe: ov_genai.OmniPipeline, fields: dict, message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        speech_pipe.generate(PROMPT, text_config=_text_config(4), talker_speech_config=_speech_config(4, **fields))


def test_rejects_talker_construction(lfm3_omni_model_path: Path) -> None:
    with pytest.raises(RuntimeError, match="LFM3-Omni has no separate talker"):
        ov_genai.Talker(lfm3_omni_model_path, "CPU")


# Seed 2 with 14 frames keeps the greedy text away from near-tied logits of the tiny random model, which CPU kernels
# on Windows break differently for both backends.
STABLE_GREEDY_SPEECH = {"max_new_tokens": 14, "rng_seed": 2}
PA_MATCHES_SDPA_CASES = [
    pytest.param({}, STABLE_GREEDY_SPEECH, False, id="interleaved"),
    pytest.param({}, {"output_mode": ov_genai.SpeechOutputMode.SPEECH_ONLY}, False, id="speech_only"),
    pytest.param(
        {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "rng_seed": 5},
        {"cp_temperature": 0.5, "cp_top_k": 4, "cp_repetition_penalty": 2.0, "rng_seed": 7},
        False,
        id="sampled",
        # Since the AVX512 swish change of openvino#40787, PA and SDPA logits differ enough on Windows to flip a
        # sampled token. The greedy cases above still match.
        marks=pytest.mark.skipif(sys.platform == "win32", reason="openvino#40787 flips a sampled token on Windows"),
    ),
    pytest.param({}, {**STABLE_GREEDY_SPEECH, "audio_chunk_frames": 2}, True, id="streamed"),
]


class SpeechRun(NamedTuple):
    texts: list[str]
    finish_reasons: list[ov_genai.GenerationFinishReason]
    streamed_tokens: list[int]
    waveform: np.ndarray
    chunks: list[np.ndarray]


@SKIP_PA_ON_MACOS_ARM64
@pytest.mark.parametrize("text_fields, speech_fields, streamed", PA_MATCHES_SDPA_CASES)
def test_paged_attention_speech_matches_sdpa(
    omni_sdpa_pipe: ov_genai.OmniPipeline,
    omni_pa_pipe: ov_genai.OmniPipeline,
    text_fields: dict,
    speech_fields: dict,
    streamed: bool,
) -> None:
    # Both backends sample text with the continuous batching sampler and frames with the same frame sampler.
    def run(pipe: ov_genai.OmniPipeline) -> SpeechRun:
        text_config = _text_config(1000)
        for name, value in text_fields.items():
            setattr(text_config, name, value)
        collector = TokenCollector()
        chunks: list[np.ndarray] = []

        def on_chunk(chunk: ov.Tensor) -> ov_genai.StreamingStatus:
            chunks.append(np.array(chunk.data, dtype=np.float32).reshape(-1))
            return ov_genai.StreamingStatus.RUNNING

        kwargs = {"speech_streamer": on_chunk} if streamed else {}
        result = pipe.generate(
            PROMPT,
            text_config=text_config,
            talker_speech_config=_speech_config(26, **speech_fields),
            streamer=collector,
            **kwargs,
        )
        return SpeechRun(result.texts, result.finish_reasons, collector.tokens, _waveform(result), chunks)

    sdpa, pa = run(omni_sdpa_pipe), run(omni_pa_pipe)
    assert pa.texts == sdpa.texts
    assert pa.finish_reasons == sdpa.finish_reasons
    assert pa.streamed_tokens == sdpa.streamed_tokens
    np.testing.assert_array_equal(pa.waveform, sdpa.waveform)
    assert len(pa.chunks) == len(sdpa.chunks)
    for pa_chunk, sdpa_chunk in zip(pa.chunks, sdpa.chunks):
        np.testing.assert_array_equal(pa_chunk, sdpa_chunk)


@SKIP_PA_ON_MACOS_ARM64
@pytest.mark.parametrize("output_mode", [ov_genai.SpeechOutputMode.INTERLEAVED, ov_genai.SpeechOutputMode.SPEECH_ONLY])
def test_paged_attention_text_end_as_eos_matches_sdpa(
    omni_sdpa_pipe: ov_genai.OmniPipeline,
    omni_pa_pipe: ov_genai.OmniPipeline,
    lfm3_omni_model_path: Path,
    output_mode: ov_genai.SpeechOutputMode,
) -> None:
    # The speech decode reads <|text_end|> before the stop ids, so it may also be the EOS on both backends.
    text_end = json.loads((lfm3_omni_model_path / "config.json").read_text())["text_end_token_id"]

    def run(pipe: ov_genai.OmniPipeline) -> ov_genai.VLMDecodedResults:
        text_config = _text_config(1000)
        text_config.set_eos_token_id(text_end)
        return pipe.generate(
            PROMPT,
            text_config=text_config,
            talker_speech_config=_speech_config(14, output_mode=output_mode, rng_seed=2),
        )

    sdpa, pa = run(omni_sdpa_pipe), run(omni_pa_pipe)
    assert (pa.texts, pa.finish_reasons) == (sdpa.texts, sdpa.finish_reasons)
    np.testing.assert_array_equal(_waveform(pa), _waveform(sdpa))


@SKIP_PA_ON_MACOS_ARM64
@pytest.mark.parametrize("as_eos", [True, False], ids=["eos", "stop_token_ids"])
def test_paged_attention_audio_out_as_stop_token_matches_sdpa(
    omni_sdpa_pipe: ov_genai.OmniPipeline,
    omni_pa_pipe: ov_genai.OmniPipeline,
    lfm3_omni_model_path: Path,
    as_eos: bool,
) -> None:
    # Every frame slot is the audio output token, which the speech decode never checks against the stop ids.
    audio_out = json.loads((lfm3_omni_model_path / "config.json").read_text())["audio_out_token_id"]

    def run(pipe: ov_genai.OmniPipeline) -> ov_genai.VLMDecodedResults:
        text_config = _text_config(1000)
        if as_eos:
            text_config.set_eos_token_id(audio_out)
        else:
            text_config.stop_token_ids = {audio_out}
        return pipe.generate(PROMPT, text_config=text_config, talker_speech_config=_speech_config(14, rng_seed=2))

    sdpa, pa = run(omni_sdpa_pipe), run(omni_pa_pipe)
    assert (pa.texts, pa.finish_reasons) == (sdpa.texts, sdpa.finish_reasons)
    np.testing.assert_array_equal(_waveform(pa), _waveform(sdpa))


def test_speech_streamer_stop_on_final_flush_keeps_length(speech_pipe: ov_genai.OmniPipeline) -> None:
    # The frame limit ends the turn before a chunk is due, so the STOP comes from the final flush.
    result = speech_pipe.generate(
        PROMPT,
        text_config=_text_config(1000),
        talker_speech_config=_speech_config(1, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY, audio_chunk_frames=4),
        speech_streamer=lambda chunk: ov_genai.StreamingStatus.STOP,
    )
    assert result.finish_reasons == [ov_genai.GenerationFinishReason.LENGTH]


@SKIP_PA_ON_MACOS_ARM64
def test_paged_attention_chunked_prefill_matches_sdpa(
    lfm3_omni_model_path: Path, omni_sdpa_pipe: ov_genai.OmniPipeline
) -> None:
    # A batch of 4 tokens splits the prompt into several prefill steps; only the last one samples a slot.
    scheduler_config = ov_genai.SchedulerConfig()
    scheduler_config.max_num_batched_tokens = 4
    scheduler_config.dynamic_split_fuse = True
    pipe = ov_genai.OmniPipeline(
        lfm3_omni_model_path,
        "CPU",
        ATTENTION_BACKEND="PA",
        scheduler_config=scheduler_config,
        **F32,
    )
    config = _speech_config(14, rng_seed=2)
    expected = omni_sdpa_pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config)
    actual = pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config)
    assert actual.texts == expected.texts
    np.testing.assert_array_equal(_waveform(actual), _waveform(expected))


@SKIP_PA_ON_MACOS_ARM64
def test_paged_attention_prefix_cache_does_not_change_speech(lfm3_omni_model_path: Path) -> None:
    # Later calls reuse the cached prompt blocks of earlier ones; the speech must still follow only its own seed.
    scheduler_config = ov_genai.SchedulerConfig()
    scheduler_config.enable_prefix_caching = True
    pipe = ov_genai.OmniPipeline(
        lfm3_omni_model_path, "CPU", ATTENTION_BACKEND="PA", scheduler_config=scheduler_config, **F32
    )

    def run(seed: int) -> np.ndarray:
        config = _speech_config(
            26, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY, cp_temperature=1.0, rng_seed=seed
        )
        return _waveform(pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config))

    first, other, rerun = run(0), run(1), run(0)
    assert not np.array_equal(other, first)
    np.testing.assert_array_equal(rerun, first)


@SKIP_PA_ON_MACOS_ARM64
def test_paged_attention_failed_speech_request_leaves_no_state(
    omni_pa_pipe: ov_genai.OmniPipeline, lfm3_omni_model_path: Path
) -> None:
    # The request is rejected after the speech step hook took it, so the hook must forget it: a leaked speech state
    # would turn the next text-only answer into speech frames.
    audio_out_token_id = json.loads((lfm3_omni_model_path / "config.json").read_text())["audio_out_token_id"]
    text_config = _text_config(1000)
    text_config.max_length = 3
    with pytest.raises(RuntimeError, match="max_length"):
        omni_pa_pipe.generate(PROMPT, text_config=text_config, talker_speech_config=_speech_config(2))
    collector = TokenCollector()
    omni_pa_pipe.generate(
        PROMPT,
        text_config=_text_config(TEXT_TOKENS),
        talker_speech_config=_speech_config(2, return_audio=False),
        streamer=collector,
    )
    assert len(collector.tokens) == TEXT_TOKENS
    assert audio_out_token_id not in collector.tokens
    _waveform(omni_pa_pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=_speech_config(2)))


@SKIP_PA_ON_MACOS_ARM64
def test_paged_attention_speech_after_omni_outputs_call(omni_pa_pipe: ov_genai.OmniPipeline) -> None:
    # A call that asks for omni outputs must not switch off the hidden states the speech hook reads.
    text_config = _text_config(TEXT_TOKENS)
    text_config.return_omni_outputs = True
    omni_pa_pipe.generate(PROMPT, text_config=text_config, talker_speech_config=_speech_config(2, return_audio=False))
    _waveform(omni_pa_pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=_speech_config(2)))


def test_speech_rejects_invalid_text_config(speech_pipe: ov_genai.OmniPipeline) -> None:
    text_config = _text_config(1000)
    text_config.do_sample = True
    text_config.temperature = 0.0
    with pytest.raises(RuntimeError, match="temperature"):
        speech_pipe.generate(PROMPT, text_config=text_config, talker_speech_config=_speech_config(2))


def _link_export(source: Path, target: Path, replaced: set[str]) -> None:
    # Links every file of the export except the replaced ones, which the test writes itself.
    for item in source.iterdir():
        if item.name not in replaced:
            (target / item.name).symlink_to(item)


def _write_config(source: Path, target: Path, **fields: object) -> None:
    _link_export(source, target, {"config.json"})
    config = json.loads((source / "config.json").read_text())
    config.update(fields)
    (target / "config.json").write_text(json.dumps(config))


def test_rejects_maskgit_schedule_that_wraps(lfm3_omni_model_path: Path, tmp_path: Path) -> None:
    # The pass sizes sum to 12 only after wrapping around; each pass must fit in the codebooks still hidden.
    _write_config(lfm3_omni_model_path, tmp_path, maskgit_schedule=[2**64 - 1, 13])
    # The speech models are compiled in the constructor, which reads the schedule.
    with pytest.raises(RuntimeError, match="maskgit_schedule"):
        ov_genai.OmniPipeline(tmp_path, "CPU")


def test_rejects_speech_token_ids_outside_vocab(lfm3_omni_model_path: Path, tmp_path: Path) -> None:
    # The decode indexes the logits with these ids, so a mismatched config.json must fail at load, not mid-step.
    vocab_size = json.loads((lfm3_omni_model_path / "config.json").read_text())["text_config"]["vocab_size"]
    _write_config(lfm3_omni_model_path, tmp_path, text_end_token_id=vocab_size)
    with pytest.raises(RuntimeError, match="vocab_size"):
        ov_genai.OmniPipeline(tmp_path, "CPU")


def _write_model(source: Path, target: Path, name: str, edit: Callable[[ov.Model], ov.Model]) -> None:
    # Writes an edited copy of openvino_<name>_model and links the rest of the export.
    _link_export(source, target, {f"openvino_{name}_model.xml", f"openvino_{name}_model.bin"})
    model = edit(ov.Core().read_model(source / f"openvino_{name}_model.xml"))
    ov.save_model(model, target / f"openvino_{name}_model.xml", compress_to_fp16=False)


def _write_failing_speech_model(source: Path, target: Path, name: str, output: str, row_shape: list[int]) -> None:
    # The output is reshaped to rows one element longer: the model compiles, but every inference throws.
    def edit(model: ov.Model) -> ov.Model:
        original = model.output(output).get_node().input_value(0)
        original.get_tensor().set_names(set())
        failing = ov.opset13.reshape(original, [-1, *row_shape[:-1], row_shape[-1] + 1], special_zero=False)
        failing.output(0).get_tensor().set_names({output})
        return ov.Model([failing], model.get_parameters())

    _write_model(source, target, name, edit)


@pytest.mark.parametrize("backend", ["SDPA", pytest.param("PA", marks=SKIP_PA_ON_MACOS_ARM64)])
@pytest.mark.parametrize("failing_model", ["depth_decoder", "audio_out_embeddings"])
def test_speech_model_failure_ends_only_its_call(
    lfm3_omni_model_path: Path, tmp_path: Path, backend: str, failing_model: str
) -> None:
    # On PA the speech models run inside the batching step, so a failure there must not fail the whole pipeline.
    config = json.loads((lfm3_omni_model_path / "config.json").read_text())
    output, row_shape = {
        "depth_decoder": ("logits", [config["num_codebooks"], config["codebook_size"]]),
        "audio_out_embeddings": ("inputs_embeds", [config["text_config"]["hidden_size"]]),
    }[failing_model]
    _write_failing_speech_model(lfm3_omni_model_path, tmp_path, failing_model, output, row_shape)
    pipe = ov_genai.OmniPipeline(tmp_path, "CPU", ATTENTION_BACKEND=backend, **F32)
    speech_only = _speech_config(4, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY)
    with pytest.raises(RuntimeError):
        pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=speech_only)
    collector = TokenCollector()
    pipe.generate(
        PROMPT,
        text_config=_text_config(TEXT_TOKENS),
        talker_speech_config=_speech_config(2, return_audio=False),
        streamer=collector,
    )
    assert len(collector.tokens) == TEXT_TOKENS


@pytest.mark.parametrize("backend", ["SDPA", pytest.param("PA", marks=SKIP_PA_ON_MACOS_ARM64)])
def test_failed_speech_turn_leaves_chat_unchanged(lfm3_omni_model_path: Path, tmp_path: Path, backend: str) -> None:
    # A speech-model error must leave the chat as a cancelled turn would: no dangling user turn for the next answer.
    config = json.loads((lfm3_omni_model_path / "config.json").read_text())
    row_shape = [config["num_codebooks"], config["codebook_size"]]
    _write_failing_speech_model(lfm3_omni_model_path, tmp_path, "depth_decoder", "logits", row_shape)
    pipe = ov_genai.VLMPipeline(tmp_path, "CPU", ATTENTION_BACKEND=backend, **F32)
    speech_only = _speech_config(4, output_mode=ov_genai.SpeechOutputMode.SPEECH_ONLY)
    # No text cap: the SPEECH_ONLY turn fails on its first frame, in the depth decoder's broken Reshape.
    uncapped_text = _text_config(1000)

    def new_history() -> ov_genai.ChatHistory:
        history = ov_genai.ChatHistory()
        history.append({"role": "user", "content": PROMPT})
        return history

    def text_turn(prompt: ov_genai.ChatHistory) -> str:
        result = pipe.generate(
            prompt,
            generation_config=_text_config(TEXT_TOKENS),
            talker_speech_config=_speech_config(2, return_audio=False),
        )
        return result.texts[0]

    expected = text_turn(new_history())
    history = new_history()
    with pytest.raises(RuntimeError, match="Reshape"):
        pipe.generate(history, generation_config=uncapped_text, talker_speech_config=speech_only)
    actual = text_turn(history)
    assert expected
    assert actual == expected


def _add_scaled_last_hidden_state(model: ov.Model) -> ov.Model:
    hidden_states = model.output("hidden_states").get_node().input_value(0)
    scaled = ov.opset13.multiply(hidden_states, ov.opset13.constant(np.float32(2.0)))
    scaled.output(0).get_tensor().set_names({"last_hidden_state"})
    model.add_results([ov.opset13.result(scaled)])
    return model


@SKIP_PA_ON_MACOS_ARM64
def test_paged_attention_speech_reads_hidden_states_output(lfm3_omni_model_path: Path, tmp_path: Path) -> None:
    # SDPA drives the depth decoder with hidden_states; PA must read the same output when last_hidden_state exists too.
    _write_model(lfm3_omni_model_path, tmp_path, "language", _add_scaled_last_hidden_state)
    config = _speech_config(14, rng_seed=2)
    results = [
        ov_genai.OmniPipeline(tmp_path, "CPU", ATTENTION_BACKEND=backend, **F32).generate(
            PROMPT, text_config=_text_config(1000), talker_speech_config=config
        )
        for backend in ("SDPA", "PA")
    ]
    assert results[1].texts == results[0].texts
    np.testing.assert_array_equal(_waveform(results[1]), _waveform(results[0]))


def _remove_hidden_states(model: ov.Model) -> ov.Model:
    model.remove_result(model.output("hidden_states").get_node())
    return model


@SKIP_PA_ON_MACOS_ARM64
def test_paged_attention_needs_hidden_states_output(lfm3_omni_model_path: Path, tmp_path: Path) -> None:
    _write_model(lfm3_omni_model_path, tmp_path, "language", _remove_hidden_states)
    with pytest.raises(RuntimeError, match="neither a hidden_states nor a last_hidden_state output"):
        ov_genai.OmniPipeline(tmp_path, "CPU", ATTENTION_BACKEND="PA")
    # Without an explicit backend the pipeline falls back to SDPA, which answers in text.
    collector = TokenCollector()
    ov_genai.OmniPipeline(tmp_path, "CPU").generate(
        PROMPT,
        text_config=_text_config(TEXT_TOKENS),
        talker_speech_config=_speech_config(2, return_audio=False),
        streamer=collector,
    )
    assert len(collector.tokens) == TEXT_TOKENS


def test_speech_decode_recovers_after_failed_call(speech_pipe: ov_genai.OmniPipeline) -> None:
    # The interleaved answer opens with text slots, so the streamer fails after the prompt is tokenized.
    config = _speech_config(2)
    expected = _waveform(speech_pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config))
    with pytest.raises(Exception, match="streamer failure"):
        speech_pipe.generate(
            PROMPT, text_config=_text_config(1000), talker_speech_config=config, streamer=FailingStreamer()
        )
    actual = _waveform(speech_pipe.generate(PROMPT, text_config=_text_config(1000), talker_speech_config=config))
    np.testing.assert_array_equal(actual, expected)
