"""
Pybind11 binding for OpenVINO GenAI library
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import openvino._pyopenvino
import typing
__all__: list[str] = ['ASRDecodedResultChunk', 'ASRDecodedResults', 'ASRForcedAligner', 'ASRGenerationConfig', 'ASRPerfMetrics', 'ASRPipeline', 'ASRRawPerfMetrics', 'ASRStreamingConfig', 'ASRStreamingResult', 'ASRStreamingSession', 'Adapter', 'AdapterConfig', 'AdaptiveRKVConfig', 'AggregationMode', 'AutoencoderKL', 'AutoencoderKLLTX2Audio', 'AutoencoderKLLTX2Video', 'AutoencoderKLLTXVideo', 'CLIPTextModel', 'CLIPTextModelWithProjection', 'CacheEvictionConfig', 'ChatHistory', 'ClassificationActivation', 'ClassificationPipeline', 'ClassificationResult', 'ContinuousBatchingPipeline', 'CppStdGenerator', 'DecodedResults', 'DeepSeekR1ReasoningIncrementalParser', 'DeepSeekR1ReasoningParser', 'EmbedResult', 'EmbeddingPipeline', 'EncodedGenerationResult', 'EncodedResults', 'ExtendedPerfMetrics', 'Flux2Transformer2DModel', 'FluxTransformer2DModel', 'GGUFTokenizer', 'Gemma3TextEncoder', 'GenerationConfig', 'GenerationFinishReason', 'GenerationHandle', 'GenerationOutput', 'GenerationResult', 'GenerationStatus', 'GenerativeGuardSpec', 'Generator', 'Guard', 'GuardConfig', 'GuardPromptMode', 'GuardReport', 'GuardScope', 'GuardVerdict', 'GuardViolationAction', 'GuardViolationError', 'Image2ImagePipeline', 'Image2VideoPipeline', 'ImageGenerationConfig', 'ImageGenerationPerfMetrics', 'IncrementalParser', 'InpaintingPipeline', 'KVCrushAnchorPointMode', 'KVCrushConfig', 'LESPredictor', 'LLMPipeline', 'LTX2TextConnectors', 'LTX2VideoTransformer3DModel', 'LTX2Vocoder', 'LTXVideoTransformer3DModel', 'Llama3JsonToolParser', 'Llama3PythonicToolParser', 'MeanStdPair', 'OmniDecodedResults', 'OmniPipeline', 'OmniSpeechStreamerBase', 'OmniStreamerBase', 'OmniTalkerSpeechConfig', 'OmniTextSourceBase', 'Parser', 'PerfMetrics', 'Phi4ReasoningIncrementalParser', 'Phi4ReasoningParser', 'PipelineMetrics', 'Qwen2_5_VLForConditionalGeneration', 'Qwen3TextEncoder', 'Qwen3VLForConditionalGeneration', 'QwenImage21Transformer2DModel', 'QwenImageTransformer2DModel', 'RawImageGenerationPerfMetrics', 'RawPerfMetrics', 'ReasoningConfig', 'ReasoningIncrementalParser', 'ReasoningParser', 'SD3Transformer2DModel', 'SDPerModelsPerfMetrics', 'SDPerfMetrics', 'Scheduler', 'SchedulerConfig', 'SparseAttentionConfig', 'SparseAttentionMode', 'SpeechGenerationConfig', 'SpeechGenerationPerfMetrics', 'SpeechOutputMode', 'StopCriteria', 'StreamerBase', 'StreamingStatus', 'StructuralTagItem', 'StructuralTagsConfig', 'StructuredOutputConfig', 'SummaryStats', 'T5EncoderModel', 'Talker', 'TalkerBase', 'TalkerPerfMetrics', 'TalkerResults', 'TaylorSeerCacheConfig', 'Text2ImagePipeline', 'Text2SpeechDecodedResults', 'Text2SpeechPipeline', 'Text2VideoPipeline', 'TextEmbeddingPipeline', 'TextParserStreamer', 'TextRerankPipeline', 'TextStreamer', 'TokenLogprobs', 'TokenizedInputs', 'Tokenizer', 'TorchGenerator', 'UNet2DConditionModel', 'VLLMParserWrapper', 'VLMDecodedResults', 'VLMPerfMetrics', 'VLMPipeline', 'VLMPipelineBase', 'VLMRawPerfMetrics', 'VideoGenerationConfig', 'VideoGenerationPerfMetrics', 'VideoGenerationResult', 'VideoMetadata', 'WhisperDecodedResultChunk', 'WhisperDecodedResults', 'WhisperGenerationConfig', 'WhisperPerfMetrics', 'WhisperPipeline', 'WhisperRawPerfMetrics', 'WhisperWordTiming', 'ZImageTransformer2DModel', 'draft_model', 'get_version']
class ASRDecodedResultChunk:
    """
    
        Structure to store decoded text with corresponding timestamps
    
        :param start_ts chunk start time in seconds
        :param end_ts   chunk end time in seconds
        :param text     chunk text
        :param token_ids token ids corresponding to the chunk text
    """
    def __init__(self) -> None:
        ...
    @property
    def end_ts(self) -> float:
        ...
    @property
    def start_ts(self) -> float:
        ...
    @property
    def text(self) -> str:
        ...
    @property
    def token_ids(self) -> list[int]:
        ...
class ASRDecodedResults:
    """
    
        Structure to store resulting text outputs and scores.
    
        Parameters:
        texts:              vector of resulting sequences.
        scores:             scores for each sequence.
        languages:          language associated with each transcription. Each entry contains the detected language when
                            supported, or the requested language when generation forces one. An entry is empty when no
                            language was requested and the model does not support language identification, as with Fun-ASR.
        perf_metrics:       performance metrics with tpot, ttft, etc. of type ov::genai::ASRPerfMetrics.
        chunks:             optional chunks of resulting sequences with timestamps
        words:              optional chunks of resulting words with timestamps
        metadata:           optional model-specific metadata for each transcription.
                            Models without metadata support leave this unset (None in Python).
                            When present, metadata[i] corresponds to texts[i]. Each map holds
                            model-defined key/value metadata and may be empty when no metadata
                            is predicted.
    """
    def __repr__(self) -> str:
        ...
    @property
    def chunks(self) -> list[list[ASRDecodedResultChunk]] | None:
        ...
    @property
    def languages(self) -> list[str]:
        ...
    @property
    def metadata(self) -> list[dict[str, typing.Any]] | None:
        ...
    @property
    def perf_metrics(self) -> ASRPerfMetrics:
        ...
    @property
    def scores(self) -> list[float]:
        ...
    @property
    def texts(self) -> list[str]:
        ...
    @property
    def words(self) -> list[list[ASRDecodedResultChunk]] | None:
        ...
class ASRForcedAligner:
    """
    Standalone forced aligner for word-level timestamps
    """
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    ASRForcedAligner class constructor.
                    models_path (os.PathLike): Path to the forced-aligner model directory.
                    device (str): Device to run the model on (e.g., CPU, GPU).
        
                    Constructor keyword arguments are OpenVINO compile properties.
        """
    def align(self, audio: collections.abc.Sequence[typing.SupportsFloat], transcript: str, language: str | None = None) -> list[ASRDecodedResultChunk]:
        """
                    Aligns a transcript to audio and returns word-level timestamps relative to the audio start.
                    Returns list[ASRDecodedResultChunk].
        """
class ASRGenerationConfig(GenerationConfig):
    """
    
        ASRGenerationConfig
    
        Common parameters:
    
        :param language: Language to use for generation.
                         In the form of `en`, `<|en|>` for Whisper models. Can be set for multilingual models only.
                         In the form of English for Qwen3-ASR and Fun-ASR models.
        :type language: Optional[str]
    
        :param return_timestamps: Whether to return segment-level timestamps.
        :type return_timestamps: bool
    
        Whisper parameters:
    
        :param decoder_start_token_id: Corresponds to the "<|startoftranscript|>" token.
        :type decoder_start_token_id: int
    
        :param pad_token_id: Padding token id.
        :type pad_token_id: int
    
        :param translate_token_id: Translate token id.
        :type translate_token_id: int
    
        :param transcribe_token_id: Transcribe token id.
        :type transcribe_token_id: int
    
        :param prev_sot_token_id: Corresponds to the "<|startofprev|>" token.
        :type prev_sot_token_id: int
    
        :param no_timestamps_token_id: No timestamps token id.
        :type no_timestamps_token_id: int
    
        :param begin_suppress_tokens: A list containing tokens that will be suppressed at the beginning of the sampling process.
        :type begin_suppress_tokens: list[int]
    
        :param suppress_tokens: A list containing the non-speech tokens that will be suppressed during generation.
        :type suppress_tokens: list[int]
    
        :param max_initial_timestamp_index: Maximum initial timestamp index.
        :type max_initial_timestamp_index: int
    
        :param is_multilingual: Whether the model is multilingual.
        :type is_multilingual: bool
    
        :param task: Task to use for generation, either "translate" or "transcribe".
                     Can be set for multilingual models only.
        :type task: Optional[str]
    
        :param lang_to_id: Language token to token_id map. Initialized from the generation_config.json lang_to_id dictionary.
        :type lang_to_id: dict[str, int]
    
        :param word_timestamps: If `true` the pipeline will return word-level timestamps.
                                For Whisper, word_timestamps=True must also be passed to the
                                ASRPipeline constructor.
                                For Qwen3-ASR, ASRPipeline must be constructed with a
                                pre-configured ASRForcedAligner.
        :type word_timestamps: bool
    
        :param return_avg_logprob: If True, report Whisper's per-window average token log-probabilities in
                                   metadata[i]["avg_logprobs"]. EOT is included when generated; otherwise the sum is
                                   divided by the number of generated tokens plus one. Not supported for non-Whisper
                                   models, beam search, stop_strings, ignore_eos, or NPU.
        :type return_avg_logprob: bool
    
        :param return_no_speech_prob: If True, report in metadata[audio]["no_speech_probs"][window] the probability of
                                      Whisper's no-speech token at the start-of-transcript position of each processing
                                      window, before token suppression or timestamp rules. Supported by Whisper models
                                      only, and not by the current NPU integration.
        :type return_no_speech_prob: bool
    
        :param alignment_heads: Encoder attention alignment heads used for word-level timestamps prediction.
                                Each pair represents (layer_index, head_index).
        :type alignment_heads: list[tuple[int, int]]
    
        :param initial_prompt: Initial prompt tokens passed as a previous transcription (after `<|startofprev|>` token) to the first processing
                               window. Can be used to steer the model to use particular spellings or styles.
    
                               Example::
    
                                 result = pipeline.generate(raw_speech)
                                 #  He has gone and gone for good answered Paul Icrom who...
    
                                 result = pipeline.generate(raw_speech, initial_prompt="Polychrome")
                                 #  He has gone and gone for good answered Polychrome who...
        :type initial_prompt: Optional[str]
    
        :param hotwords: Hotwords tokens passed as a previous transcription (after `<|startofprev|>` token) to all processing windows.
                         Can be used to steer the model to use particular spellings or styles.
    
                         Example::
    
                           result = pipeline.generate(raw_speech)
                           #  He has gone and gone for good answered Paul Icrom who...
    
                           result = pipeline.generate(raw_speech, hotwords="Polychrome")
                           #  He has gone and gone for good answered Polychrome who...
        :type hotwords: Optional[str]
    
        Qwen3-ASR parameters:
    
        :param context: System prompt context prepended to Qwen3-ASR transcription requests.
        :type context: Optional[str]
    
        SenseVoiceSmall parameters:
    
        :param use_itn: Whether to enable inverse text normalization for SenseVoiceSmall.
                        Defaults to False (`woitn`); when True, the `withitn` mode is used.
        :type use_itn: bool
    
        For generic generation parameters (max_length, max_new_tokens, num_beams, temperature, etc.)
        see GenerationConfig documentation.
    """
    context: str | None
    hotwords: str | None
    initial_prompt: str | None
    is_multilingual: bool
    language: str | None
    return_avg_logprob: bool
    return_no_speech_prob: bool
    return_timestamps: bool
    task: str | None
    use_itn: bool
    word_timestamps: bool
    @typing.overload
    def __init__(self, json_path: os.PathLike | str | bytes) -> None:
        """
        path where generation_config.json is stored
        """
    @typing.overload
    def __init__(self, **kwargs) -> None:
        ...
    def update_generation_config(self, **kwargs) -> None:
        ...
    @property
    def alignment_heads(self) -> list[tuple[int, int]]:
        ...
    @alignment_heads.setter
    def alignment_heads(self, arg0: collections.abc.Sequence[tuple[typing.SupportsInt, typing.SupportsInt]]) -> None:
        ...
    @property
    def begin_suppress_tokens(self) -> list[int]:
        ...
    @begin_suppress_tokens.setter
    def begin_suppress_tokens(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
        ...
    @property
    def decoder_start_token_id(self) -> int:
        ...
    @decoder_start_token_id.setter
    def decoder_start_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def lang_to_id(self) -> dict[str, int]:
        ...
    @lang_to_id.setter
    def lang_to_id(self, arg0: collections.abc.Mapping[str, typing.SupportsInt]) -> None:
        ...
    @property
    def max_initial_timestamp_index(self) -> int:
        ...
    @max_initial_timestamp_index.setter
    def max_initial_timestamp_index(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def no_timestamps_token_id(self) -> int:
        ...
    @no_timestamps_token_id.setter
    def no_timestamps_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def pad_token_id(self) -> int:
        ...
    @pad_token_id.setter
    def pad_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def prev_sot_token_id(self) -> int:
        ...
    @prev_sot_token_id.setter
    def prev_sot_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def suppress_tokens(self) -> list[int]:
        ...
    @suppress_tokens.setter
    def suppress_tokens(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
        ...
    @property
    def transcribe_token_id(self) -> int:
        ...
    @transcribe_token_id.setter
    def transcribe_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def translate_token_id(self) -> int:
        ...
    @translate_token_id.setter
    def translate_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
class ASRPerfMetrics(PerfMetrics):
    """
    
        Structure with raw performance metrics for each generation before any statistics are calculated.
    
        :param get_features_extraction_duration: Returns mean and standard deviation of features extraction duration in milliseconds
        :type get_features_extraction_duration: MeanStdPair
    
        :param get_word_level_timestamps_processing_duration: Returns mean and standard deviation of word-level timestamps processing duration in milliseconds
        :type get_word_level_timestamps_processing_duration: MeanStdPair
    
        :param get_encode_inference_duration: Returns mean and standard deviation of encoder inference duration in milliseconds
        :type get_encode_inference_duration: MeanStdPair
    
        :param get_decode_inference_duration: Returns mean and standard deviation of decoder inference duration in milliseconds
        :type get_decode_inference_duration: MeanStdPair
    
        :param asr_raw_metrics: ASR specific raw metrics
        :type ASRRawPerfMetrics:
    """
    def __add__(self, metrics: ASRPerfMetrics) -> ASRPerfMetrics:
        ...
    def __iadd__(self, right: ASRPerfMetrics) -> ASRPerfMetrics:
        ...
    def __init__(self) -> None:
        ...
    def get_decode_inference_duration(self) -> MeanStdPair:
        ...
    def get_encode_inference_duration(self) -> MeanStdPair:
        ...
    def get_features_extraction_duration(self) -> MeanStdPair:
        ...
    def get_word_level_timestamps_processing_duration(self) -> MeanStdPair:
        ...
    @property
    def asr_raw_metrics(self) -> ASRRawPerfMetrics:
        ...
class ASRPipeline:
    """
    Automatic speech recognition pipeline
    """
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    ASRPipeline class constructor.
                    models_path (os.PathLike): Path to the model file.
                    device (str): Device to run the model on (e.g., CPU, GPU).
        
                    Constructor keyword arguments include OpenVINO compile properties and:
                    forced_aligner (ASRForcedAligner): Pre-constructed forced aligner instance.
                        Only supported for Qwen3-ASR. Required when requesting
                        generate(..., word_timestamps=True).
                    chunk_length_s (int): Maximum length in seconds of an audio chunk processed by one inference.
                        Longer audio is split into chunks and the results are merged. Only supported for SenseVoiceSmall.
                        By default CPU and GPU do not split audio and NPU uses 30 seconds.
                    mask_padding (bool): Whether the NPU model masks the padding of the audio. Defaults to True.
                        Only supported for SenseVoiceSmall on NPU. Set to False to lower latency (for example, with a 5 s
                        chunk the NPU inference latency is about 17% lower and the first token latency about 11% lower), but
                        audio much shorter than chunk_length_s can be transcribed less accurately.
        """
    def generate(self, audio_inputs: collections.abc.Sequence[typing.SupportsFloat] | collections.abc.Sequence[collections.abc.Sequence[typing.SupportsFloat]], generation_config: openvino_genai.py_openvino_genai.ASRGenerationConfig | None = None, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> ASRDecodedResults:
        """
            High level generate that receives raw speech as a single audio input or a batch of audio inputs and returns decoded output.
            The generation configuration applies to all audio inputs. Batch results are returned in input order.
            Batches must be non-empty. Models without batching support accept at most one audio input per call,
            either directly or as a batch of one.
        
            :param audio_inputs: a single audio input as a list of floats, or a non-empty list of such lists for a batch.
                                 Each audio input is required to be normalized to near [-1, 1] range and have 16k Hz sampling rate.
            :type audio_inputs: list[float] | list[list[float]]
        
            :param generation_config: generation_config
            :type generation_config: ASRGenerationConfig
        
            :param streamer: streamer either as a callback or as a StreamerBase instance.
                             The callback receives decoded text and may return None or an integer StreamingStatus value.
                             Handling of stop statuses depends on the model. Streaming is not supported for batches larger than one.
            :type streamer: Callable[[str], int | None] | StreamerBase | None
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to ASRGenerationConfig fields.
            :type kwargs: dict
        
            :return: return results in decoded form
            :rtype: ASRDecodedResults
         
         
            ASRGenerationConfig
        
            Common parameters:
        
            :param language: Language to use for generation.
                             In the form of `en`, `<|en|>` for Whisper models. Can be set for multilingual models only.
                             In the form of English for Qwen3-ASR and Fun-ASR models.
            :type language: Optional[str]
        
            :param return_timestamps: Whether to return segment-level timestamps.
            :type return_timestamps: bool
        
            Whisper parameters:
        
            :param decoder_start_token_id: Corresponds to the "<|startoftranscript|>" token.
            :type decoder_start_token_id: int
        
            :param pad_token_id: Padding token id.
            :type pad_token_id: int
        
            :param translate_token_id: Translate token id.
            :type translate_token_id: int
        
            :param transcribe_token_id: Transcribe token id.
            :type transcribe_token_id: int
        
            :param prev_sot_token_id: Corresponds to the "<|startofprev|>" token.
            :type prev_sot_token_id: int
        
            :param no_timestamps_token_id: No timestamps token id.
            :type no_timestamps_token_id: int
        
            :param begin_suppress_tokens: A list containing tokens that will be suppressed at the beginning of the sampling process.
            :type begin_suppress_tokens: list[int]
        
            :param suppress_tokens: A list containing the non-speech tokens that will be suppressed during generation.
            :type suppress_tokens: list[int]
        
            :param max_initial_timestamp_index: Maximum initial timestamp index.
            :type max_initial_timestamp_index: int
        
            :param is_multilingual: Whether the model is multilingual.
            :type is_multilingual: bool
        
            :param task: Task to use for generation, either "translate" or "transcribe".
                         Can be set for multilingual models only.
            :type task: Optional[str]
        
            :param lang_to_id: Language token to token_id map. Initialized from the generation_config.json lang_to_id dictionary.
            :type lang_to_id: dict[str, int]
        
            :param word_timestamps: If `true` the pipeline will return word-level timestamps.
                                    For Whisper, word_timestamps=True must also be passed to the
                                    ASRPipeline constructor.
                                    For Qwen3-ASR, ASRPipeline must be constructed with a
                                    pre-configured ASRForcedAligner.
            :type word_timestamps: bool
        
            :param return_avg_logprob: If True, report Whisper's per-window average token log-probabilities in
                                       metadata[i]["avg_logprobs"]. EOT is included when generated; otherwise the sum is
                                       divided by the number of generated tokens plus one. Not supported for non-Whisper
                                       models, beam search, stop_strings, ignore_eos, or NPU.
            :type return_avg_logprob: bool
        
            :param return_no_speech_prob: If True, report in metadata[audio]["no_speech_probs"][window] the probability of
                                          Whisper's no-speech token at the start-of-transcript position of each processing
                                          window, before token suppression or timestamp rules. Supported by Whisper models
                                          only, and not by the current NPU integration.
            :type return_no_speech_prob: bool
        
            :param alignment_heads: Encoder attention alignment heads used for word-level timestamps prediction.
                                    Each pair represents (layer_index, head_index).
            :type alignment_heads: list[tuple[int, int]]
        
            :param initial_prompt: Initial prompt tokens passed as a previous transcription (after `<|startofprev|>` token) to the first processing
                                   window. Can be used to steer the model to use particular spellings or styles.
        
                                   Example::
        
                                     result = pipeline.generate(raw_speech)
                                     #  He has gone and gone for good answered Paul Icrom who...
        
                                     result = pipeline.generate(raw_speech, initial_prompt="Polychrome")
                                     #  He has gone and gone for good answered Polychrome who...
            :type initial_prompt: Optional[str]
        
            :param hotwords: Hotwords tokens passed as a previous transcription (after `<|startofprev|>` token) to all processing windows.
                             Can be used to steer the model to use particular spellings or styles.
        
                             Example::
        
                               result = pipeline.generate(raw_speech)
                               #  He has gone and gone for good answered Paul Icrom who...
        
                               result = pipeline.generate(raw_speech, hotwords="Polychrome")
                               #  He has gone and gone for good answered Polychrome who...
            :type hotwords: Optional[str]
        
            Qwen3-ASR parameters:
        
            :param context: System prompt context prepended to Qwen3-ASR transcription requests.
            :type context: Optional[str]
        
            SenseVoiceSmall parameters:
        
            :param use_itn: Whether to enable inverse text normalization for SenseVoiceSmall.
                            Defaults to False (`woitn`); when True, the `withitn` mode is used.
            :type use_itn: bool
        
            For generic generation parameters (max_length, max_new_tokens, num_beams, temperature, etc.)
            see GenerationConfig documentation.
        """
    def get_generation_config(self) -> ASRGenerationConfig:
        ...
    def get_tokenizer(self) -> Tokenizer:
        ...
    def set_generation_config(self, config: ASRGenerationConfig) -> None:
        ...
class ASRRawPerfMetrics:
    """
    
        Structure with ASR specific raw performance metrics for each generation before any statistics are calculated.
    
        :param features_extraction_durations: Duration for each features extraction call.
        :type features_extraction_durations: list[MicroSeconds]
    
        :param word_level_timestamps_processing_durations: Duration for each word-level timestamps processing call.
        :type word_level_timestamps_processing_durations: list[MicroSeconds]
    
        :param encode_inference_durations: Duration for each encoder inference call.
        :type encode_inference_durations: list[MicroSeconds]
    
        :param decode_inference_durations: Duration for each decoder inference call during token generation.
        :type decode_inference_durations: list[MicroSeconds]
    """
    def __init__(self) -> None:
        ...
    @property
    def decode_inference_durations(self) -> list[float]:
        ...
    @property
    def encode_inference_durations(self) -> list[float]:
        ...
    @property
    def features_extraction_durations(self) -> list[float]:
        ...
    @property
    def word_level_timestamps_processing_durations(self) -> list[float]:
        ...
class ASRStreamingConfig:
    """
    
        ASRStreamingConfig
    
        Parameters of an ASRStreamingSession.
    
        :param chunk_size_sec: Duration of new audio required before read() runs a decode pass, and the unit of the
                               chunk counts below. Must be > 0.
        :type chunk_size_sec: float
    
        :param window_max_chunk_num: Re-decode models: maximum audio window decoded per pass, in chunks.
                                     0 = unbounded. Must be 0 or greater than both window_rollback_chunk_num and
                                     warmup_pass_num.
        :type window_max_chunk_num: int
    
        :param window_rollback_chunk_num: Re-decode models: chunks of already decoded audio the window is trimmed back
                                          to when it exceeds window_max_chunk_num.
        :type window_rollback_chunk_num: int
    
        :param warmup_pass_num: Re-decode models: the first warmup_pass_num decode passes never commit text; the pass
                                right after also runs prefix-free. Must be less than window_max_chunk_num when the
                                latter is nonzero.
        :type warmup_pass_num: int
    
        :param context_rollback_token_num: Re-decode models: tokens at the tail of each pass treated as unstable and
                                           excluded from committed text.
        :type context_rollback_token_num: int
    """
    def __init__(self) -> None:
        ...
    @property
    def chunk_size_sec(self) -> float:
        ...
    @chunk_size_sec.setter
    def chunk_size_sec(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def context_rollback_token_num(self) -> int:
        ...
    @context_rollback_token_num.setter
    def context_rollback_token_num(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def warmup_pass_num(self) -> int:
        ...
    @warmup_pass_num.setter
    def warmup_pass_num(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def window_max_chunk_num(self) -> int:
        ...
    @window_max_chunk_num.setter
    def window_max_chunk_num(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def window_rollback_chunk_num(self) -> int:
        ...
    @window_rollback_chunk_num.setter
    def window_rollback_chunk_num(self, arg0: typing.SupportsInt) -> None:
        ...
class ASRStreamingResult:
    """
    
        Result of one decode pass of an ASRStreamingSession.
    
        :param language: Detected or forced language.
        :type language: str
    
        :param committed_text: All stable text so far. Append-only across results.
        :type committed_text: str
    
        :param new_committed_text: Stable text added by this result.
        :type new_committed_text: str
    
        :param partial_text: Unstable tail that may change in the next result. Always empty for native streaming models.
        :type partial_text: str
    
        :param is_final: True for the last result after end().
        :type is_final: bool
    
        :param perf_metrics: Metrics of this decode pass.
        :type perf_metrics: ASRPerfMetrics
    """
    committed_text: str
    is_final: bool
    language: str
    new_committed_text: str
    partial_text: str
    perf_metrics: ASRPerfMetrics
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
class ASRStreamingSession:
    """
    
        Streaming transcription of one audio stream.
    
        push() only buffers audio. read() returns the next result and runs the decode pass that produces it on the calling
        thread. end() closes input; subsequent read() calls drain the remaining audio and the last result has
        is_final == True. push()/end() may be called from one thread while read() is called from another.
        The pipeline's concurrency slot is reserved by the first read() that runs a decode pass and released as soon as
        the last decode pass (after end()) completes. read() raises if the pipeline cannot serve another concurrent
        session at that point.
    """
    def __init__(self, pipeline: ..., streaming_config: openvino_genai.py_openvino_genai.ASRStreamingConfig | None = None, generation_config: openvino_genai.py_openvino_genai.ASRGenerationConfig | None = None) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def end(self) -> None:
        """
        Close input. read() then drains the remaining audio.
        """
    def push(self, audio: collections.abc.Sequence[typing.SupportsFloat]) -> None:
        """
        Append mono 16 kHz float32 audio samples. Never runs inference.
        """
    def read(self) -> openvino_genai.py_openvino_genai.ASRStreamingResult | None:
        """
        Return the next result, or None if no decode pass is due or the final result was already returned. Raises if this is the first read() to need a decode pass and the pipeline cannot serve another concurrent session right now.
        """
class Adapter:
    """
    Immutable LoRA Adapter that carries the adaptation matrices and serves as unique adapter identifier.
    """
    def __bool__(self) -> bool:
        ...
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, path: os.PathLike | str | bytes) -> None:
        """
                    Immutable LoRA Adapter that carries the adaptation matrices and serves as unique adapter identifier.
                    path (os.PathLike): Path to adapter file in safetensors format.
        """
    @typing.overload
    def __init__(self, safetensor: openvino._pyopenvino.Tensor) -> None:
        """
                    Immutable LoRA Adapter that carries the adaptation matrices and serves as unique adapter identifier.
                    safetensor (ov.Tensor): Pre-read LoRA Adapter safetensor.
        """
class AdapterConfig:
    """
    Adapter config that defines a combination of LoRA adapters with blending parameters.
    """
    class Mode:
        """
        Members:
        
          MODE_AUTO
        
          MODE_DYNAMIC
        
          MODE_STATIC_RANK
        
          MODE_STATIC
        
          MODE_FUSE
        """
        MODE_AUTO: typing.ClassVar[AdapterConfig.Mode]  # value = <Mode.MODE_AUTO: 0>
        MODE_DYNAMIC: typing.ClassVar[AdapterConfig.Mode]  # value = <Mode.MODE_DYNAMIC: 1>
        MODE_FUSE: typing.ClassVar[AdapterConfig.Mode]  # value = <Mode.MODE_FUSE: 4>
        MODE_STATIC: typing.ClassVar[AdapterConfig.Mode]  # value = <Mode.MODE_STATIC: 3>
        MODE_STATIC_RANK: typing.ClassVar[AdapterConfig.Mode]  # value = <Mode.MODE_STATIC_RANK: 2>
        __members__: typing.ClassVar[dict[str, AdapterConfig.Mode]]  # value = {'MODE_AUTO': <Mode.MODE_AUTO: 0>, 'MODE_DYNAMIC': <Mode.MODE_DYNAMIC: 1>, 'MODE_STATIC_RANK': <Mode.MODE_STATIC_RANK: 2>, 'MODE_STATIC': <Mode.MODE_STATIC: 3>, 'MODE_FUSE': <Mode.MODE_FUSE: 4>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    def __bool__(self) -> bool:
        ...
    @typing.overload
    def __init__(self, mode: AdapterConfig.Mode = ...) -> None:
        ...
    @typing.overload
    def __init__(self, adapter: Adapter, alpha: typing.SupportsFloat, mode: AdapterConfig.Mode = ...) -> None:
        ...
    @typing.overload
    def __init__(self, adapter: Adapter, mode: AdapterConfig.Mode = ...) -> None:
        ...
    @typing.overload
    def __init__(self, adapters: collections.abc.Sequence[Adapter], mode: AdapterConfig.Mode = ...) -> None:
        ...
    @typing.overload
    def __init__(self, adapters: collections.abc.Sequence[tuple[Adapter, typing.SupportsFloat]], mode: AdapterConfig.Mode = ...) -> None:
        ...
    @typing.overload
    def add(self, adapter: Adapter, alpha: typing.SupportsFloat) -> AdapterConfig:
        ...
    @typing.overload
    def add(self, adapter: Adapter) -> AdapterConfig:
        ...
    def get_adapters(self) -> list[Adapter]:
        ...
    def get_adapters_and_alphas(self) -> list[tuple[Adapter, float]]:
        ...
    def get_alpha(self, adapter: Adapter) -> float:
        ...
    def remove(self, adapter: Adapter) -> AdapterConfig:
        ...
    def set_adapters_and_alphas(self, adapters: collections.abc.Sequence[tuple[Adapter, typing.SupportsFloat]]) -> None:
        ...
    def set_alpha(self, adapter: Adapter, alpha: typing.SupportsFloat) -> AdapterConfig:
        ...
class AdaptiveRKVConfig:
    """
    Configuration struct for the Adaptive R-KV cache eviction algorithm
    """
    def __init__(self, attention_mass: typing.SupportsFloat = 0.9, window_size: typing.SupportsInt = 8) -> None:
        ...
    @property
    def attention_mass(self) -> float:
        ...
    @attention_mass.setter
    def attention_mass(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def window_size(self) -> int:
        ...
    @window_size.setter
    def window_size(self, arg0: typing.SupportsInt) -> None:
        ...
class AggregationMode:
    """
    Represents the mode of per-token score aggregation when determining least important tokens for eviction from cache
                                   :param AggregationMode.SUM: In this mode the importance scores of each token will be summed after each step of generation
                                   :param AggregationMode.NORM_SUM: Same as SUM, but the importance scores are additionally divided by the lifetime (in tokens generated) of a given token in cache
                                   :param AggregationMode.ADAPTIVE_RKV Switches the cache eviction algorithm to use Adaptive R-KV algorithm. The scores are aggregated within a configurable window 
                                    size of the latest generated tokens. May not be used together with the KVCrush algorithm (which is disabled automatically in this mode).
    
    Members:
    
      SUM
    
      NORM_SUM
    
      ADAPTIVE_RKV
    """
    ADAPTIVE_RKV: typing.ClassVar[AggregationMode]  # value = <AggregationMode.ADAPTIVE_RKV: 2>
    NORM_SUM: typing.ClassVar[AggregationMode]  # value = <AggregationMode.NORM_SUM: 1>
    SUM: typing.ClassVar[AggregationMode]  # value = <AggregationMode.SUM: 0>
    __members__: typing.ClassVar[dict[str, AggregationMode]]  # value = {'SUM': <AggregationMode.SUM: 0>, 'NORM_SUM': <AggregationMode.NORM_SUM: 1>, 'ADAPTIVE_RKV': <AggregationMode.ADAPTIVE_RKV: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class AutoencoderKL:
    """
    AutoencoderKL class.
    """
    class Config:
        """
        This class is used for storing AutoencoderKL config.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def block_out_channels(self) -> list[int]:
            ...
        @block_out_channels.setter
        def block_out_channels(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def latent_channels(self) -> int:
            ...
        @latent_channels.setter
        def latent_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def out_channels(self) -> int:
            ...
        @out_channels.setter
        def out_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def scaling_factor(self) -> float:
            ...
        @scaling_factor.setter
        def scaling_factor(self, arg0: typing.SupportsFloat) -> None:
            ...
    @typing.overload
    def __init__(self, vae_decoder_path: os.PathLike | str | bytes) -> None:
        """
                    AutoencoderKL class initialized only with decoder model.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
        """
    @typing.overload
    def __init__(self, vae_encoder_path: os.PathLike | str | bytes, vae_decoder_path: os.PathLike | str | bytes) -> None:
        """
                    AutoencoderKL class initialized with both encoder and decoder models.
                    vae_encoder_path (os.PathLike): VAE encoder directory.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
        """
    @typing.overload
    def __init__(self, vae_decoder_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    AutoencoderKL class initialized only with decoder model.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, vae_encoder_path: os.PathLike | str | bytes, vae_decoder_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    AutoencoderKL class initialized with both encoder and decoder models.
                    vae_encoder_path (os.PathLike): VAE encoder directory.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: AutoencoderKL) -> None:
        """
        AutoencoderKL model
                    AutoencoderKL class.
                    model (AutoencoderKL): AutoencoderKL model.
        """
    @typing.overload
    def __init__(self, vae_decoder_model: str, vae_decoder_weights: openvino._pyopenvino.Tensor, vae_decoder_config: AutoencoderKL.Config) -> None:
        """
                    AutoencoderKL class initialized only with decoder model from string and weights tensor.
                    vae_decoder_model (str): Serialized VAE decoder model in OpenVINO IR format.
                    vae_decoder_weights (ov.Tensor): VAE decoder weights tensor.
                    vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
        """
    @typing.overload
    def __init__(self, vae_encoder_model: str, vae_encoder_weights: openvino._pyopenvino.Tensor, vae_decoder_model: str, vae_decoder_weights: openvino._pyopenvino.Tensor, vae_decoder_config: AutoencoderKL.Config) -> None:
        """
                    AutoencoderKL class initialized with both encoder and decoder models from string and weights tensors.
                    vae_encoder_model (str): Serialized VAE encoder model in OpenVINO IR format.
                    vae_encoder_weights (ov.Tensor): VAE encoder weights tensor.
                    vae_decoder_model (str): Serialized VAE decoder model in OpenVINO IR format.
                    vae_decoder_weights (ov.Tensor): VAE decoder weights tensor.
                    vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
        """
    @typing.overload
    def __init__(self, vae_decoder_model: str, vae_decoder_weights: openvino._pyopenvino.Tensor, vae_decoder_config: AutoencoderKL.Config, device: str, **kwargs) -> None:
        """
                    AutoencoderKL class initialized only with decoder model from string and weights tensor with device and properties.
                    vae_decoder_model (str): Serialized VAE decoder model in OpenVINO IR format.
                    vae_decoder_weights (ov.Tensor): VAE decoder weights tensor.
                    vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, vae_encoder_model: str, vae_encoder_weights: openvino._pyopenvino.Tensor, vae_decoder_model: str, vae_decoder_weights: openvino._pyopenvino.Tensor, vae_decoder_config: AutoencoderKL.Config, device: str, **kwargs) -> None:
        """
                    AutoencoderKL class initialized with both encoder and decoder models from string and weights tensors with device and properties.
                    vae_encoder_model (str): Serialized VAE encoder model in OpenVINO IR format.
                    vae_encoder_weights (ov.Tensor): VAE encoder weights tensor.
                    vae_decoder_model (str): Serialized VAE decoder model in OpenVINO IR format.
                    vae_decoder_weights (ov.Tensor): VAE decoder weights tensor.
                    vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, vae_decoder_blob_tensor: openvino._pyopenvino.Tensor, vae_decoder_config: AutoencoderKL.Config, device: str, **kwargs) -> None:
        """
                    AutoencoderKL class initialized only with decoder model from blob tensor.
                    vae_decoder_blob_tensor (ov.Tensor): Pre-read compiled VAE decoder model blob tensor.
                    vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, vae_encoder_blob_tensor: openvino._pyopenvino.Tensor, vae_decoder_blob_tensor: openvino._pyopenvino.Tensor, vae_decoder_config: AutoencoderKL.Config, device: str, **kwargs) -> None:
        """
                    AutoencoderKL class initialized with both encoder and decoder models from blob tensors.
                    vae_encoder_blob_tensor (ov.Tensor): Pre-read compiled VAE encoder model blob tensor.
                    vae_decoder_blob_tensor (ov.Tensor): Pre-read compiled VAE decoder model blob tensor.
                    vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def decode(self, latent: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    @typing.overload
    def encode(self, image: openvino._pyopenvino.Tensor, generator: Generator) -> openvino._pyopenvino.Tensor:
        ...
    @typing.overload
    def encode(self, image: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def export_model(self, export_path: os.PathLike | str | bytes) -> None:
        """
                        Exports compiled models to a specified directory. Can significantly reduce model load time, especially for large models.
                        export_path (os.PathLike): A path to a directory to export compiled models to.
        
                        Use `blob_path` property to load previously exported models.
        """
    def get_config(self) -> AutoencoderKL.Config:
        ...
    def get_vae_scale_factor(self) -> int:
        ...
    def reshape(self, batch_size: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt) -> AutoencoderKL:
        ...
class AutoencoderKLLTX2Audio:
    """
    AutoencoderKLLTX2Audio class for LTX2 audio VAE decoding.
    """
    class Config:
        """
        Configuration for AutoencoderKLLTX2Audio.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def latent_channels(self) -> int:
            ...
        @property
        def mel_bins(self) -> int:
            ...
        @property
        def mel_compression_ratio(self) -> int:
            ...
        @property
        def mel_hop_length(self) -> int:
            ...
        @property
        def sample_rate(self) -> int:
            ...
        @property
        def temporal_compression_ratio(self) -> int:
            ...
    @typing.overload
    def __init__(self, decoder_path: os.PathLike | str | bytes) -> None:
        """
                    AutoencoderKLLTX2Audio class constructor.
                    decoder_path (os.PathLike): Audio VAE decoder directory.
        """
    @typing.overload
    def __init__(self, decoder_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    AutoencoderKLLTX2Audio class constructor.
                    decoder_path (os.PathLike): Audio VAE decoder directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> AutoencoderKLLTX2Audio:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def decode(self, latent: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        """
                        Decodes audio latents to a mel spectrogram.
                        latent (ov.Tensor): Audio latent tensor [B, C, L, M].
                        Returns: Mel spectrogram tensor.
        """
    def get_config(self) -> AutoencoderKLLTX2Audio.Config:
        ...
    def reshape(self, batch_size: typing.SupportsInt, audio_num_frames: typing.SupportsInt) -> AutoencoderKLLTX2Audio:
        """
                        Reshapes the model for specific input dimensions.
                        batch_size (int): Batch size.
                        audio_num_frames (int): Number of audio latent frames.
        """
class AutoencoderKLLTX2Video:
    """
    AutoencoderKLLTX2Video class for LTX2 VAE decoding.
    """
    class Config:
        """
        Configuration for AutoencoderKLLTX2Video.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def latent_channels(self) -> int:
            ...
        @property
        def scaling_factor(self) -> float:
            ...
        @property
        def spatial_compression_ratio(self) -> int:
            ...
        @property
        def temporal_compression_ratio(self) -> int:
            ...
    @typing.overload
    def __init__(self, vae_decoder_path: os.PathLike | str | bytes) -> None:
        """
                    AutoencoderKLLTX2Video class constructor.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
        """
    @typing.overload
    def __init__(self, vae_decoder_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    AutoencoderKLLTX2Video class constructor.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> AutoencoderKLLTX2Video:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def decode(self, latent: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        """
                        Decodes latent video to pixel space.
                        latent (ov.Tensor): Latent video tensor.
                        Returns: Decoded video tensor.
        """
    def get_config(self) -> AutoencoderKLLTX2Video.Config:
        ...
    def reshape(self, batch_size: typing.SupportsInt, num_frames: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt) -> AutoencoderKLLTX2Video:
        """
                        Reshapes the model for specific input dimensions.
                        batch_size (int): Batch size.
                        num_frames (int): Number of video frames.
                        height (int): Video height.
                        width (int): Video width.
        """
class AutoencoderKLLTXVideo:
    """
    AutoencoderKLLTXVideo class for LTX-Video VAE decoding.
    """
    class Config:
        """
        Configuration for AutoencoderKLLTXVideo.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def block_out_channels(self) -> list[int]:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @property
        def latent_channels(self) -> int:
            ...
        @property
        def out_channels(self) -> int:
            ...
        @property
        def patch_size(self) -> int:
            ...
        @property
        def patch_size_t(self) -> int:
            ...
        @property
        def scaling_factor(self) -> float:
            ...
        @property
        def spatial_compression_ratio(self) -> int:
            ...
        @property
        def temporal_compression_ratio(self) -> int:
            ...
        @property
        def timestep_conditioning(self) -> bool:
            ...
    @typing.overload
    def __init__(self, vae_decoder_path: os.PathLike | str | bytes) -> None:
        """
                    AutoencoderKLLTXVideo class constructor with decoder only.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
        """
    @typing.overload
    def __init__(self, vae_encoder_path: os.PathLike | str | bytes, vae_decoder_path: os.PathLike | str | bytes) -> None:
        """
                    AutoencoderKLLTXVideo class constructor with encoder and decoder.
                    vae_encoder_path (os.PathLike): VAE encoder directory.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
        """
    @typing.overload
    def __init__(self, vae_decoder_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    AutoencoderKLLTXVideo class constructor with decoder only.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, vae_encoder_path: os.PathLike | str | bytes, vae_decoder_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    AutoencoderKLLTXVideo class constructor with encoder and decoder.
                    vae_encoder_path (os.PathLike): VAE encoder directory.
                    vae_decoder_path (os.PathLike): VAE decoder directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> AutoencoderKLLTXVideo:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    @typing.overload
    def decode(self, latent: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        """
                        Decodes latent video to pixel space.
                        latent (ov.Tensor): Latent video tensor.
                        Returns: Decoded video tensor.
        """
    @typing.overload
    def decode(self, latent: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        """
                        Decodes latent video with timestep conditioning to pixel space.
                        latent (ov.Tensor): Latent video tensor.
                        timestep (ov.Tensor): Float32 timestep tensor shaped [B].
                        Returns: Decoded video tensor.
        """
    def encode(self, video: openvino._pyopenvino.Tensor, generator: Generator = None) -> openvino._pyopenvino.Tensor:
        """
                        Encodes a video tensor to latent space.
                        video (ov.Tensor): Input video tensor [B, C, F, H, W].
                        generator (Generator, optional): Random generator for sampling from the latent
                            distribution. Required only when the encoder outputs latent parameters
                            (mean + logvar); unused when it outputs a latent sample directly.
                        Returns: Normalized latent tensor.
        """
    def get_config(self) -> AutoencoderKLLTXVideo.Config:
        ...
    def get_vae_scale_factor(self) -> int:
        ...
    def reshape(self, batch_size: typing.SupportsInt, num_frames: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt) -> AutoencoderKLLTXVideo:
        """
                        Reshapes the model for specific input dimensions.
                        batch_size (int): Batch size.
                        num_frames (int): Number of video frames.
                        height (int): Video height.
                        width (int): Video width.
        """
class CLIPTextModel:
    """
    CLIPTextModel class.
    """
    class Config:
        """
        This class is used for storing CLIPTextModel config.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def max_position_embeddings(self) -> int:
            ...
        @max_position_embeddings.setter
        def max_position_embeddings(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def num_hidden_layers(self) -> int:
            ...
        @num_hidden_layers.setter
        def num_hidden_layers(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    CLIPTextModel class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    CLIPTextModel class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: CLIPTextModel) -> None:
        """
        CLIPText model
                    CLIPTextModel class
                    model (CLIPTextModel): CLIPText model
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: CLIPTextModel.Config, clip_tokenizer: Tokenizer) -> None:
        """
                    CLIPTextModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (CLIPTextModel.Config): CLIPTextModel configuration.
                    clip_tokenizer (Tokenizer): Tokenizer for text encoding.
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: CLIPTextModel.Config, clip_tokenizer: Tokenizer, device: str, **kwargs) -> None:
        """
                    CLIPTextModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (CLIPTextModel.Config): CLIPTextModel configuration.
                    clip_tokenizer (Tokenizer): Tokenizer for text encoding.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, blob_tensor: openvino._pyopenvino.Tensor, config: CLIPTextModel.Config, clip_tokenizer: Tokenizer, device: str, **kwargs) -> None:
        """
                    CLIPTextModel class constructor from blob tensor.
                    blob_tensor (ov.Tensor): Pre-read compiled model blob tensor.
                    config (CLIPTextModel.Config): CLIPTextModel configuration.
                    clip_tokenizer (Tokenizer): Tokenizer for text encoding.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def export_model(self, export_path: os.PathLike | str | bytes) -> None:
        """
                        Exports compiled model to a specified directory. Can significantly reduce model load time, especially for large models.
                        export_path (os.PathLike): A path to a directory to export compiled model to.
        
                        Use `blob_path` property to load previously exported models.
        """
    def get_config(self) -> CLIPTextModel.Config:
        ...
    def get_output_tensor(self, idx: typing.SupportsInt) -> openvino._pyopenvino.Tensor:
        ...
    def infer(self, pos_prompt: str, neg_prompt: str, do_classifier_free_guidance: bool) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt) -> CLIPTextModel:
        ...
    def set_adapters(self, adapters: openvino_genai.py_openvino_genai.AdapterConfig | None) -> None:
        ...
class CLIPTextModelWithProjection(CLIPTextModel):
    """
    CLIPTextModelWithProjection class.
    """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    CLIPTextModelWithProjection class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    CLIPTextModelWithProjection class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: CLIPTextModelWithProjection) -> None:
        """
        CLIPText model
                    CLIPTextModelWithProjection class
                    model (CLIPTextModelWithProjection): CLIPText model with projection
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: CLIPTextModel.Config, clip_tokenizer: Tokenizer) -> None:
        """
                    CLIPTextModelWithProjection class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (CLIPTextModelWithProjection.Config): CLIPTextModelWithProjection configuration.
                    clip_tokenizer (Tokenizer): Tokenizer for text encoding.
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: CLIPTextModel.Config, clip_tokenizer: Tokenizer, device: str, **kwargs) -> None:
        """
                    CLIPTextModelWithProjection class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (CLIPTextModelWithProjection.Config): CLIPTextModelWithProjection configuration.
                    clip_tokenizer (Tokenizer): Tokenizer for text encoding.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, blob_tensor: openvino._pyopenvino.Tensor, config: CLIPTextModel.Config, clip_tokenizer: Tokenizer, device: str, **kwargs) -> None:
        """
                    CLIPTextModelWithProjection class constructor from blob tensor.
                    blob_tensor (ov.Tensor): Pre-read compiled model blob tensor.
                    config (CLIPTextModelWithProjection.Config): CLIPTextModelWithProjection configuration.
                    clip_tokenizer (Tokenizer): Tokenizer for text encoding.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
class CacheEvictionConfig:
    """
    
        Configuration struct for the cache eviction algorithm.
        :param start_size: Number of tokens in the *beginning* of KV cache that should be retained in the KV cache for this sequence during generation. Must be non-zero and a multiple of the KV cache block size for this pipeline.
        :type start_size: int
    
        :param recent_size: Number of tokens in the *end* of KV cache that should be retained in the KV cache for this sequence during generation. Must be non-zero and a multiple of the KV cache block size for this pipeline.
        :type recent_size: int
    
        :param max_cache_size: Maximum number of tokens that should be kept in the KV cache. The evictable block area will be located between the "start" and "recent" blocks and its size will be calculated as (`max_cache_size` - `start_size` - `recent_size`). Must be non-zero, larger than (`start_size` + `recent_size`), and a multiple of the KV cache block size for this pipeline. Note that since only the completely filled blocks are evicted, the actual maximum per-sequence KV cache size in tokens may be up to (`max_cache_size` + `SchedulerConfig.block_size - 1`).
        :type max_cache_size: int
    
        :param aggregation_mode: The mode used to compute the importance of tokens for eviction
        :type aggregation_mode: openvino_genai.AggregationMode
    
        :param apply_rotation: Whether to apply cache rotation (RoPE-based) after each eviction.
          Set this to false if your model has different RoPE scheme from the one used in the
          original llama model and you experience accuracy issues with cache eviction enabled.
        :type apply_rotation: bool
    
        :param snapkv_window_size The size of the importance score aggregation window (in token positions from the end of the prompt) for
          computing initial importance scores at the beginning of the generation phase for purposes of eviction,
          following the SnapKV article approach (https://arxiv.org/abs/2404.14469).
        :type snapkv_window_size int
    """
    adaptive_rkv_config: AdaptiveRKVConfig
    aggregation_mode: AggregationMode
    apply_rotation: bool
    kvcrush_config: KVCrushConfig
    def __init__(self, start_size: typing.SupportsInt, recent_size: typing.SupportsInt, max_cache_size: typing.SupportsInt, aggregation_mode: AggregationMode, apply_rotation: bool = False, snapkv_window_size: typing.SupportsInt = 8, kvcrush_config: typing.Any = None) -> None:
        ...
    def get_evictable_size(self) -> int:
        ...
    def get_max_cache_size(self) -> int:
        ...
    def get_recent_size(self) -> int:
        ...
    def get_start_size(self) -> int:
        ...
    def to_string(self) -> str:
        ...
    @property
    def snapkv_window_size(self) -> int:
        ...
    @snapkv_window_size.setter
    def snapkv_window_size(self, arg0: typing.SupportsInt) -> None:
        ...
class ChatHistory:
    """
    
        ChatHistory stores conversation messages and optional metadata for chat templates.
    
        Manages:
        - Message history (array of message objects)
        - Optional tools definitions array (for function calling)
        - Optional extra context object (for custom template variables)
    
        Messages are stored as JSON-like structures but accessed as Python dicts.
        Use get_messages() to retrieve the list of all messages, modify them,
        and set_messages() to update the history.
    
        Example:
            ```python
            history = ChatHistory()
            history.append({"role": "user", "content": "Hello"})
            
            # Modify messages
            messages = history.get_messages()
            messages[0]["content"] = "Updated"
            history.set_messages(messages)
            ```
    """
    def __bool__(self) -> bool:
        ...
    @typing.overload
    def __init__(self) -> None:
        """
        Create an empty chat history.
        """
    @typing.overload
    def __init__(self, messages: list) -> None:
        """
        Create chat history from a list of message dicts.
        """
    def __len__(self) -> int:
        ...
    def append(self, message: dict) -> None:
        """
        Add a message to the end of chat history.
        """
    def clear(self) -> None:
        ...
    def get_extra_context(self) -> dict:
        """
        Get the extra context object.
        """
    def get_messages(self) -> list:
        """
        Get all messages as a list of dicts (deep copy).
        """
    def get_tools(self) -> list:
        """
        Get the tools definitions array.
        """
    def pop(self) -> dict:
        """
        Remove and return the last message.
        """
    def set_extra_context(self, extra_context: dict) -> None:
        """
        Set the extra context object.
        """
    def set_messages(self, messages: list) -> None:
        """
        Replace all messages with a new list.
        """
    def set_tools(self, tools: list) -> None:
        """
        Set the tools definitions array.
        """
class ClassificationActivation:
    """
    Activation applied to the classifier logits
    
    Members:
    
      SOFTMAX : Single-label classification: scores of an item sum to 1
    
      SIGMOID : Multi-label classification or a single relevance logit
    
      NONE : Raw logits
    """
    NONE: typing.ClassVar[ClassificationActivation]  # value = <ClassificationActivation.NONE: 0>
    SIGMOID: typing.ClassVar[ClassificationActivation]  # value = <ClassificationActivation.SIGMOID: 2>
    SOFTMAX: typing.ClassVar[ClassificationActivation]  # value = <ClassificationActivation.SOFTMAX: 1>
    __members__: typing.ClassVar[dict[str, ClassificationActivation]]  # value = {'SOFTMAX': <ClassificationActivation.SOFTMAX: 1>, 'SIGMOID': <ClassificationActivation.SIGMOID: 2>, 'NONE': <ClassificationActivation.NONE: 0>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ClassificationPipeline:
    """
    
    Classifies a prompt with optional images using a vision-language classification model.
    
    The scores are computed from the logits of the last prompt token. No text is generated, and no chat template or
    special tokens are added: the caller builds the complete model prompt.
    """
    class Config:
        """
        
        Structure to keep ClassificationPipeline configuration parameters.
        
        Attributes:
            classification_activation (ClassificationActivation, optional):
                Activation applied to the logits. If not set, it is selected from the model: NONE if `problem_type` in
                config.json is `regression`; SIGMOID if it is `multi_label_classification` or if the model has a single
                label (logits of shape [1, 1]); SOFTMAX otherwise.
        """
        classification_activation: openvino_genai.py_openvino_genai.ClassificationActivation | None
        @typing.overload
        def __init__(self) -> None:
            ...
        @typing.overload
        def __init__(self, **kwargs) -> None:
            ...
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, config: openvino_genai.py_openvino_genai.ClassificationPipeline.Config | None = None, **kwargs) -> None:
        """
                    ClassificationPipeline class constructor.
                    models_path (os.PathLike): Directory with the exported model, tokenizer and config.json.
                    device (str): Device to run the model on (e.g., CPU, GPU).
                    config (ClassificationPipeline.Config): Pipeline configuration.
                    kwargs: Plugin and configuration properties, e.g. CACHE_DIR=/tmp/, classification_activation=ClassificationActivation.SIGMOID.
        """
    def classify(self, text: str, images: collections.abc.Sequence[openvino._pyopenvino.Tensor] = []) -> ClassificationResult:
        """
        Classifies a prompt.
        
        :param text: Complete model prompt. Images are referenced by native or zero-based `<ov_genai_image_N>` tags.
        :type text: str
        :param images: RGB uint8 tensors [H, W, 3] or [1, H, W, 3], one image per tensor.
        :type images: list[openvino.Tensor]
        :return: Logits and activated scores, both in label ID order.
        :rtype: ClassificationResult
        """
class ClassificationResult:
    """
    Result of classifying one item
    """
    def __init__(self) -> None:
        ...
    @property
    def logits(self) -> openvino._pyopenvino.Tensor:
        """
        Raw logits [1, num_labels] in label ID order
        """
    @logits.setter
    def logits(self, arg0: openvino._pyopenvino.Tensor) -> None:
        ...
    @property
    def scores(self) -> list[list[float]]:
        """
        Logits after the activation. scores[0][i] is the score of label ID i
        """
    @scores.setter
    def scores(self, arg0: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsFloat]]) -> None:
        ...
class ContinuousBatchingPipeline:
    """
    This class is used for generation with LLMs with continuous batchig
    """
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, scheduler_config: SchedulerConfig, device: str, properties: collections.abc.Mapping[str, typing.Any] = {}, tokenizer_properties: collections.abc.Mapping[str, typing.Any] = {}, vision_encoder_properties: collections.abc.Mapping[str, typing.Any] = {}) -> None:
        ...
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, tokenizer: Tokenizer, scheduler_config: SchedulerConfig, device: str, **kwargs) -> None:
        ...
    @typing.overload
    def add_request(self, request_id: typing.SupportsInt, prompt: str, images: collections.abc.Sequence[openvino._pyopenvino.Tensor], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor], audios: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig, **kwargs) -> GenerationHandle:
        ...
    @typing.overload
    def add_request(self, request_id: typing.SupportsInt, input_ids: openvino._pyopenvino.Tensor, generation_config: GenerationConfig) -> GenerationHandle:
        ...
    @typing.overload
    def add_request(self, request_id: typing.SupportsInt, prompt: str, generation_config: GenerationConfig) -> GenerationHandle:
        ...
    @typing.overload
    def add_request(self, request_id: typing.SupportsInt, prompt: str, images: collections.abc.Sequence[openvino._pyopenvino.Tensor], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig, **kwargs) -> GenerationHandle:
        ...
    @typing.overload
    def add_request(self, request_id: typing.SupportsInt, prompt: str, images: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig) -> GenerationHandle:
        ...
    @typing.overload
    def generate(self, input_ids: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None) -> list[EncodedGenerationResult]:
        ...
    @typing.overload
    def generate(self, prompts: collections.abc.Sequence[str], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None) -> list[GenerationResult]:
        ...
    @typing.overload
    def generate(self, prompt: str, generation_config: GenerationConfig, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None) -> list[GenerationResult]:
        ...
    @typing.overload
    def generate(self, prompts: collections.abc.Sequence[str], images: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]], videos: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, *, audios_batches: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]] = [], **kwargs) -> list[VLMDecodedResults]:
        ...
    @typing.overload
    def generate(self, prompts: collections.abc.Sequence[str], images: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, *, audios_batches: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]] = []) -> list[VLMDecodedResults]:
        ...
    @typing.overload
    def generate(self, prompts: collections.abc.Sequence[str], videos: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, *, audios_batches: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]] = [], **kwargs) -> list[VLMDecodedResults]:
        ...
    @typing.overload
    def generate(self, prompts: collections.abc.Sequence[str], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, *, audios_batches: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]]) -> list[VLMDecodedResults]:
        ...
    @typing.overload
    def generate(self, histories: list, generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None) -> list[GenerationResult]:
        ...
    @typing.overload
    def generate(self, histories: list, images: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]], videos: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, *, audios_batches: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]] = [], **kwargs) -> list[VLMDecodedResults]:
        ...
    @typing.overload
    def generate(self, histories: list, images: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, *, audios_batches: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]] = []) -> list[VLMDecodedResults]:
        ...
    @typing.overload
    def generate(self, histories: list, videos: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]], generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, *, audios_batches: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]] = [], **kwargs) -> list[VLMDecodedResults]:
        ...
    @typing.overload
    def generate(self, histories: list, generation_config: collections.abc.Sequence[GenerationConfig], streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, *, audios_batches: collections.abc.Sequence[collections.abc.Sequence[openvino._pyopenvino.Tensor]]) -> list[VLMDecodedResults]:
        ...
    def get_config(self) -> GenerationConfig:
        ...
    def get_metrics(self) -> PipelineMetrics:
        ...
    def get_tokenizer(self) -> Tokenizer:
        ...
    def has_non_finished_requests(self) -> bool:
        ...
    def step(self) -> None:
        ...
class CppStdGenerator(Generator):
    """
    This class wraps std::mt19937 pseudo-random generator.
    """
    def __init__(self, seed: typing.SupportsInt) -> None:
        ...
    def next(self) -> float:
        ...
    def randn_tensor(self, shape: openvino._pyopenvino.Shape) -> openvino._pyopenvino.Tensor:
        ...
    def seed(self, new_seed: typing.SupportsInt) -> None:
        ...
class DecodedResults:
    """
    
        Structure to store resulting batched text outputs and scores for each batch.
        The first num_return_sequences elements correspond to the first batch element.
    
        Parameters: 
        texts:      vector of resulting sequences.
        scores:     scores for each sequence.
        metrics:    performance metrics with tpot, ttft, etc. of type ov::genai::PerfMetrics.
        extended_perf_metrics: performance pipeline specifics metrics,
                               applicable for pipelines with implemented extended metrics: SpeculativeDecoding Pipeline.
        guard:      verdicts of GenerationConfig.guard, if it is set.
    """
    def __init__(self) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def extended_perf_metrics(self) -> ExtendedPerfMetrics:
        ...
    @property
    def finish_reasons(self) -> list[GenerationFinishReason]:
        ...
    @property
    def guard(self) -> openvino_genai.py_openvino_genai.GuardReport | None:
        ...
    @property
    def parsed(self) -> list:
        ...
    @property
    def perf_metrics(self) -> PerfMetrics:
        ...
    @property
    def scores(self) -> list[float]:
        ...
    @property
    def texts(self) -> list[str]:
        ...
class DeepSeekR1ReasoningIncrementalParser(IncrementalParser):
    def __init__(self) -> None:
        ...
class DeepSeekR1ReasoningParser(ReasoningParser):
    def __init__(self) -> None:
        ...
class EmbedResult:
    embeddings: openvino._pyopenvino.Tensor
    def __init__(self, embeddings: openvino._pyopenvino.Tensor) -> None:
        ...
class EmbeddingPipeline:
    """
    
    Embedding pipeline.
    
    Computes embedding vector for:
    - text only
    - text + images
    - text + images + videos
    """
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
        Plugin and/or config properties. E.g. CACHE_DIR=/tmp/, pooling_type=PoolingType.MEAN, or text_embedding_config=TextEmbeddingPipeline::Config()
        """
    @typing.overload
    def embed(self, text: str | collections.abc.Sequence[str], images: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos_metadata: collections.abc.Sequence[VideoMetadata] = [], **kwargs) -> EmbedResult:
        """
        Computes embedding vectors for text or a batch of texts with images and videos. Generation arguments (e.g. embedding_prompt=...) can be passed as keyword arguments.
        """
    @typing.overload
    def embed(self, **kwargs) -> EmbedResult:
        """
        Computes embedding vectors using properties (text=..., images=..., videos=..., videos_metadata=..., embedding_prompt=...).
        """
class EncodedGenerationResult:
    """
    
        GenerationResult stores resulting batched tokens and scores.
    
        Parameters:
        request_id:         obsolete when handle API is approved as handle will connect results with prompts.
        generation_ids:     in a generic case we have multiple generation results per initial prompt
            depending on sampling parameters (e.g. beam search or parallel sampling).
        scores:             scores.
        status:             status of generation. The following values are possible:
            RUNNING = 0 - Default status for ongoing generation.
            FINISHED = 1 - Status set when generation has been finished.
            IGNORED = 2 - Status set when generation run into out-of-memory condition and could not be continued.
            CANCEL = 3 - Status set when generation handle is cancelled. The last prompt and all generated tokens will be dropped from history, KV cache will include history but last step.
            STOP = 4 - Status set when generation handle is stopped. History will be kept, KV cache will include the last prompt and generated tokens.
            FAILED = 5 - Status set after an unexpected request failure. Queued outputs remain readable before read() rethrows the original failure.
        perf_metrics: Performance metrics for each generation result.
        extended_perf_metrics: performance pipeline specifics metrics,
                               applicable for pipelines with implemented extended metrics: SpeculativeDecoding Pipeline.
    """
    def __init__(self) -> None:
        ...
    @property
    def extended_perf_metrics(self) -> ExtendedPerfMetrics:
        ...
    @property
    def finish_reasons(self) -> list[GenerationFinishReason]:
        ...
    @property
    def m_generation_ids(self) -> list[list[int]]:
        ...
    @m_generation_ids.setter
    def m_generation_ids(self, arg0: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsInt]]) -> None:
        ...
    @property
    def m_request_id(self) -> int:
        ...
    @property
    def m_scores(self) -> list[float]:
        ...
    @m_scores.setter
    def m_scores(self, arg0: collections.abc.Sequence[typing.SupportsFloat]) -> None:
        ...
    @property
    def perf_metrics(self) -> PerfMetrics:
        ...
    @property
    def token_id_logprobs(self) -> list[list[list[float]]]:
        ...
    @property
    def top_logprobs(self) -> list[list[TokenLogprobs]]:
        ...
class EncodedResults:
    """
    
        Structure to store resulting batched tokens and scores for each batch sequence.
        The first num_return_sequences elements correspond to the first batch element.
        In the case if results decoded with beam search and random sampling scores contain
        sum of logarithmic probabilities for each token in the sequence. In the case
        of greedy decoding scores are filled with zeros.
    
        Parameters: 
        tokens: sequence of resulting tokens.
        scores: sum of logarithmic probabilities of all tokens in the sequence.
        metrics: performance metrics with tpot, ttft, etc. of type ov::genai::PerfMetrics.
        extended_perf_metrics: performance pipeline specifics metrics,
                               applicable for pipelines with implemented extended metrics: SpeculativeDecoding Pipeline.
        top_logprobs: GenerationConfig.top_logprobs results: top_logprobs[i][j] belongs to tokens[i][j].
        token_id_logprobs: GenerationConfig.logprob_token_ids results: token_id_logprobs[i][j][k] is the
                           log-probability of logprob_token_ids[k] at the position of tokens[i][j].
        guard: verdicts of GenerationConfig.guard, if it is set.
    """
    @property
    def extended_perf_metrics(self) -> ExtendedPerfMetrics:
        ...
    @property
    def finish_reasons(self) -> list[GenerationFinishReason]:
        ...
    @property
    def guard(self) -> openvino_genai.py_openvino_genai.GuardReport | None:
        ...
    @property
    def perf_metrics(self) -> PerfMetrics:
        ...
    @property
    def scores(self) -> list[float]:
        ...
    @property
    def token_id_logprobs(self) -> list[list[list[float]]]:
        ...
    @property
    def tokens(self) -> list[list[int]]:
        ...
    @property
    def top_logprobs(self) -> list[list[TokenLogprobs]]:
        ...
class ExtendedPerfMetrics:
    """
    
        Holds performance metrics for each generate call.
    
        PerfMetrics holds the following metrics with mean and standard deviations:
        - Time To the First Token (TTFT), ms
        - Time per Output Token (TPOT), ms/token
        - Inference time per Output Token (IPOT), ms/token
        - Generate total duration, ms
        - Inference duration, ms
        - Tokenization duration, ms
        - Detokenization duration, ms
        - Chat template application duration, ms
        - Throughput, tokens/s
    
        Additional metrics include:
        - Load time, ms
        - Number of generated tokens
        - Number of tokens in the input prompt
        - Number of input tokens reused from the prefix cache
        - Time to initialize grammar compiler for each backend, ms
        - Time to compile grammar, ms
    
        Preferable way to access metrics is via getter methods. Getter methods calculate mean and std values from raw_metrics and return pairs.
        If mean and std were already calculated, getters return cached values.
    
        :param get_load_time: Returns the load time in milliseconds.
        :type get_load_time: float
    
        :param get_num_generated_tokens: Returns the number of generated tokens.
        :type get_num_generated_tokens: int
    
        :param get_num_input_tokens: Returns the number of tokens in the input prompt.
        :type get_num_input_tokens: int
    
        :param get_num_prefix_cache_hit_tokens: Returns the number of input tokens reused from the prefix cache.
        :type get_num_prefix_cache_hit_tokens: int
    
        :param get_ttft: Returns the mean and standard deviation of TTFT in milliseconds.
        :type get_ttft: MeanStdPair
    
        :param get_tpot: Returns the mean and standard deviation of TPOT in milliseconds.
        :type get_tpot: MeanStdPair
    
        :param get_ipot: Returns the mean and standard deviation of IPOT in milliseconds.
        :type get_ipot: MeanStdPair
    
        :param get_throughput: Returns the mean and standard deviation of throughput in tokens per second.
        :type get_throughput: MeanStdPair
    
        :param get_inference_duration: Returns the mean and standard deviation of the time spent on model inference during generate call in milliseconds.
        :type get_inference_duration: MeanStdPair
    
        :param get_generate_duration: Returns the mean and standard deviation of generate durations in milliseconds.
        :type get_generate_duration: MeanStdPair
    
        :param get_tokenization_duration: Returns the mean and standard deviation of tokenization durations in milliseconds.
        :type get_tokenization_duration: MeanStdPair
    
        :param get_detokenization_duration: Returns the mean and standard deviation of detokenization durations in milliseconds.
        :type get_detokenization_duration: MeanStdPair
    
        :param get_chat_template_duration: Returns the mean and standard deviation of chat template application durations in milliseconds.
        :type get_chat_template_duration: MeanStdPair
    
        :param get_grammar_compiler_init_times: Returns a map with the time to initialize the grammar compiler for each backend in milliseconds.
        :type get_grammar_compiler_init_times: dict[str, float]
    
        :param get_grammar_compile_time: Returns the mean, standard deviation, min, and max of grammar compile times in milliseconds.
        :type get_grammar_compile_time: SummaryStats
    
        :param get_sampling_duration: Returns the mean and standard deviation of time spent in the sampler per sampling step in milliseconds.
        :type get_sampling_duration: MeanStdPair
    
        :param raw_metrics: A structure of RawPerfMetrics type that holds raw metrics.
        :type raw_metrics: RawPerfMetrics
    """
    def __add__(self, metrics: PerfMetrics) -> PerfMetrics:
        ...
    def __iadd__(self, right: PerfMetrics) -> PerfMetrics:
        ...
    def __init__(self) -> None:
        ...
    def get_chat_template_duration(self) -> MeanStdPair:
        ...
    def get_detokenization_duration(self) -> MeanStdPair:
        ...
    def get_generate_duration(self) -> MeanStdPair:
        ...
    def get_inference_duration(self) -> MeanStdPair:
        ...
    def get_ipot(self) -> MeanStdPair:
        ...
    def get_load_time(self) -> float:
        ...
    def get_num_generated_tokens(self) -> int:
        ...
    def get_num_input_tokens(self) -> int:
        ...
    def get_num_prefix_cache_hit_tokens(self) -> int:
        ...
    def get_sampling_duration(self) -> MeanStdPair:
        ...
    def get_throughput(self) -> MeanStdPair:
        ...
    def get_tokenization_duration(self) -> MeanStdPair:
        ...
    def get_tpot(self) -> MeanStdPair:
        ...
    def get_ttft(self) -> MeanStdPair:
        ...
    @property
    def raw_metrics(self) -> RawPerfMetrics:
        ...
class Flux2Transformer2DModel:
    """
    Flux2Transformer2DModel class.
    """
    class Config:
        """
        This class is used for storing Flux2Transformer2DModel config.
        """
        guidance_embeds: bool
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def default_sample_size(self) -> int:
            ...
        @default_sample_size.setter
        def default_sample_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    Flux2Transformer2DModel class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    Flux2Transformer2DModel class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: Flux2Transformer2DModel) -> None:
        """
        Flux2Transformer2DModel model
                    Flux2Transformer2DModel class
                    model (Flux2Transformer2DModel): Flux2Transformer2DModel model
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: Flux2Transformer2DModel.Config, vae_scale_factor: typing.SupportsInt) -> None:
        """
                    Flux2Transformer2DModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (Flux2Transformer2DModel.Config): Flux2Transformer2DModel configuration.
                    vae_scale_factor (int): VAE scale factor.
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: Flux2Transformer2DModel.Config, vae_scale_factor: typing.SupportsInt, device: str, **kwargs) -> None:
        """
                    Flux2Transformer2DModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (Flux2Transformer2DModel.Config): Flux2Transformer2DModel configuration.
                    vae_scale_factor (int): VAE scale factor.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_config(self) -> Flux2Transformer2DModel.Config:
        ...
    def infer(self, latent: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, tokenizer_model_max_length: typing.SupportsInt) -> Flux2Transformer2DModel:
        ...
    def set_hidden_states(self, tensor_name: str, encoder_hidden_states: openvino._pyopenvino.Tensor) -> None:
        ...
class FluxTransformer2DModel:
    """
    FluxTransformer2DModel class.
    """
    class Config:
        """
        This class is used for storing FluxTransformer2DModel config.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def default_sample_size(self) -> int:
            ...
        @default_sample_size.setter
        def default_sample_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    FluxTransformer2DModel class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    FluxTransformer2DModel class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: FluxTransformer2DModel) -> None:
        """
        FluxTransformer2DModel model
                    FluxTransformer2DModel class
                    model (FluxTransformer2DModel): FluxTransformer2DModel model
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: FluxTransformer2DModel.Config, vae_scale_factor: typing.SupportsInt) -> None:
        """
                    FluxTransformer2DModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (FluxTransformer2DModel.Config): FluxTransformer2DModel configuration.
                    vae_scale_factor (int): VAE scale factor.
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: FluxTransformer2DModel.Config, vae_scale_factor: typing.SupportsInt, device: str, **kwargs) -> None:
        """
                    FluxTransformer2DModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (FluxTransformer2DModel.Config): FluxTransformer2DModel configuration.
                    vae_scale_factor (int): VAE scale factor.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_config(self) -> FluxTransformer2DModel.Config:
        ...
    def infer(self, latent: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, tokenizer_model_max_length: typing.SupportsInt) -> FluxTransformer2DModel:
        ...
    def set_hidden_states(self, tensor_name: str, encoder_hidden_states: openvino._pyopenvino.Tensor) -> None:
        ...
class GGUFTokenizer(Tokenizer):
    """
    Tokenizer built from a local GGUF file.
    """
    def __init__(self, gguf_path: os.PathLike | str | bytes, **kwargs) -> None:
        ...
class Gemma3TextEncoder:
    """
    Gemma3TextEncoder class.
    """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    Gemma3TextEncoder class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    Gemma3TextEncoder class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: Gemma3TextEncoder) -> None:
        """
        Gemma3TextEncoder model
                    Gemma3TextEncoder class
                    model (Gemma3TextEncoder): Gemma3TextEncoder model
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_prompt_attention_mask(self) -> openvino._pyopenvino.Tensor:
        ...
    def infer(self, pos_prompt: str, neg_prompt: str, do_classifier_free_guidance: bool, max_sequence_length: typing.SupportsInt) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, max_sequence_length: typing.SupportsInt) -> Gemma3TextEncoder:
        ...
class GenerationConfig:
    """
    
        Structure to keep generation config parameters. For a selected method of decoding, only parameters from that group
        and generic parameters are used. For example, if do_sample is set to true, then only generic parameters and random sampling parameters will
        be used while greedy and beam search parameters will not affect decoding at all.
    
        Parameters:
        max_length:    the maximum length the generated tokens can have. Corresponds to the length of the input prompt +
                       max_new_tokens. Its effect is overridden by `max_new_tokens`, if also set.
        max_new_tokens: the maximum numbers of tokens to generate, excluding the number of tokens in the prompt. max_new_tokens has priority over max_length.
        min_new_tokens: set 0 probability for eos_token_id for the first eos_token_id generated tokens.
        ignore_eos:    if set to true, then generation will not stop even if <eos> token is met.
        eos_token_id:  token_id of <eos> (end of sentence)
        stop_strings: a set of strings that will cause pipeline to stop generating further tokens.
        include_stop_str_in_output: if set to true stop string that matched generation will be included in generation output (default: false)
        stop_token_ids: a set of tokens that will cause pipeline to stop generating further tokens.
        echo:           if set to true, the model will echo the prompt in the output.
                        Image and video embeddings of visual language models that have no tokens for them are returned as negative token ids with log probability 1.
        logprobs:       if greater than 0, the log-probability of each generated token is computed, if set to 0, logprobs are not computed and value 0.0 is returned.
                        Any logprobs > 1 is treated as logprobs == 1. The log-probabilities of other tokens are requested with top_logprobs and logprob_token_ids. (default: 0).
        top_logprobs:   the number of most likely tokens whose log-probabilities are returned for each generated token in the top_logprobs result field.
                        A value greater than or equal to the vocabulary size returns the whole vocabulary. (default: 0).
        logprob_token_ids: token ids whose log-probabilities are returned for each generated token in the token_id_logprobs result field. (default: empty).
                        top_logprobs and logprob_token_ids values are computed from the model output over the whole vocabulary, before penalties, temperature,
                        top_k, top_p and structured output constraints are applied. They don't depend on logprobs and can be set together.
                        Only generate() calls that return token ids and GenerationHandle return them, calls that return text raise an error.
                        They are supported for greedy and multinomial decoding, without assisting generation.
                        With echo they are also returned for the prompt tokens. The result of the first prompt token is empty, because no token precedes it.
                        echo with them requires SchedulerConfig.enable_prefix_caching to be False.
        apply_chat_template: whether to apply chat_template for non-chat scenarios
        stream_text2speech: if set to true, OmniPipeline streams the thinker's tokens and hidden states to the talker as they are
                            produced instead of handing over the whole sequence once text generation has finished, so speech starts
                            before the text is complete. Requires talker_speech_config.return_audio and the continuous-batching backend.
                            The generated text is unchanged, and with the same OmniTalkerSpeechConfig.rng_seed so is the waveform,
                            unless the thinker generates an <|im_start|> token. With stop_strings, a token reaches the talker only
                            once no stop string can remove it, which delays speech by the token length of the longest stop string.
                            Has no effect on LFM3-Omni: it has no talker and decodes speech together with the text.
                            (default: false)
        guard:          if set, the guard model moderates the prompt and the generated tokens. Only supported by LLMPipeline.
                        Generations that can be streamed (batch size 1, greedy or multinomial decoding, one return sequence)
                        are moderated as they unfold and stopped early, the others once they are complete.
                        The verdicts are returned in the guard field of the results.
        guard_config:   moderation settings of guard, a GuardConfig.
    
        repetition_penalty: the parameter for repetition penalty. 1.0 means no penalty.
        presence_penalty: reduces absolute log prob if the token was generated at least once.
        frequency_penalty: reduces absolute log prob as many times as the token was generated.
    
        Beam search specific parameters:
        num_beams:         number of beams for beam search. 1 disables beam search.
        num_beam_groups:   number of groups to divide `num_beams` into in order to ensure diversity among different groups of beams.
        diversity_penalty: value is subtracted from a beam's score if it generates the same token as any beam from other group at a particular time.
        length_penalty:    exponential penalty to the length that is used with beam-based generation. It is applied as an exponent to
            the sequence length, which in turn is used to divide the score of the sequence. Since the score is the log
            likelihood of the sequence (i.e. negative), length_penalty > 0.0 promotes longer sequences, while
            length_penalty < 0.0 encourages shorter sequences.
        num_return_sequences: the number of sequences to return for grouped beam search decoding.
        no_repeat_ngram_size: if set to int > 0, all ngrams of that size can only occur once.
        stop_criteria:        controls the stopping condition for grouped beam search. It accepts the following values:
            "openvino_genai.StopCriteria.EARLY", where the generation stops as soon as there are `num_beams` complete candidates;
            "openvino_genai.StopCriteria.HEURISTIC" is applied and the generation stops when is it very unlikely to find better candidates;
            "openvino_genai.StopCriteria.NEVER", where the beam search procedure only stops when there cannot be better candidates (canonical beam search algorithm).
    
        Random sampling parameters:
        temperature:        the value used to modulate token probabilities for random sampling.
        top_p:              if set to float < 1, only the smallest set of most probable tokens with probabilities that add up to top_p or higher are kept for generation.
        top_k:              the number of highest probability vocabulary tokens to keep for top-k-filtering.
        do_sample:          whether or not to use multinomial random sampling that add up to `top_p` or higher are kept.
        num_return_sequences: the number of sequences to generate from a single prompt.
    
        Tree search parameters:
        branching_factor: number of top-k candidates selected per tree node and kept globally per tree layer.
        tree_depth:       lookahead depth of the candidate tree; the draft model runs `tree_depth` iterations.
        num_assistant_tokens (tree search): overall number of candidate (non-root) tokens submitted to the target model for
                                            verification. Total tree nodes = num_assistant_tokens + 1 (including root).
                                            Must not exceed 100. Larger values are rejected by validate().
    """
    adapters: openvino_genai.py_openvino_genai.AdapterConfig | None
    apply_chat_template: bool
    do_sample: bool
    echo: bool
    guard: Guard
    guard_config: GuardConfig
    ignore_eos: bool
    include_stop_str_in_output: bool
    reasoning_config: openvino_genai.py_openvino_genai.ReasoningConfig | None
    return_omni_outputs: bool
    stop_criteria: StopCriteria
    stream_text2speech: bool
    structured_output_config: openvino_genai.py_openvino_genai.StructuredOutputConfig | None
    @typing.overload
    def __init__(self, json_path: os.PathLike | str | bytes) -> None:
        """
        path where generation_config.json is stored
        """
    @typing.overload
    def __init__(self, **kwargs) -> None:
        ...
    def is_assisting_generation(self) -> bool:
        ...
    def is_beam_search(self) -> bool:
        ...
    def is_greedy_decoding(self) -> bool:
        ...
    def is_multinomial(self) -> bool:
        ...
    def is_prompt_lookup(self) -> bool:
        ...
    def is_tree_search(self) -> bool:
        ...
    def set_eos_token_id(self, tokenizer_eos_token_id: typing.SupportsInt) -> None:
        ...
    def update_generation_config(self, **kwargs) -> None:
        ...
    def validate(self) -> None:
        ...
    @property
    def assistant_confidence_threshold(self) -> float:
        ...
    @assistant_confidence_threshold.setter
    def assistant_confidence_threshold(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def branching_factor(self) -> int:
        """
        Number of branches (top-k) at each level of the candidate tree
        """
    @branching_factor.setter
    def branching_factor(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def diversity_penalty(self) -> float:
        ...
    @diversity_penalty.setter
    def diversity_penalty(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def eos_token_id(self) -> int:
        ...
    @eos_token_id.setter
    def eos_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def frequency_penalty(self) -> float:
        ...
    @frequency_penalty.setter
    def frequency_penalty(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def length_penalty(self) -> float:
        ...
    @length_penalty.setter
    def length_penalty(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def logprob_token_ids(self) -> list[int]:
        ...
    @logprob_token_ids.setter
    def logprob_token_ids(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
        ...
    @property
    def logprobs(self) -> int:
        ...
    @logprobs.setter
    def logprobs(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def max_length(self) -> int:
        ...
    @max_length.setter
    def max_length(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def max_new_tokens(self) -> int:
        ...
    @max_new_tokens.setter
    def max_new_tokens(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def max_ngram_size(self) -> int:
        ...
    @max_ngram_size.setter
    def max_ngram_size(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def min_new_tokens(self) -> int:
        ...
    @min_new_tokens.setter
    def min_new_tokens(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def min_p(self) -> float:
        ...
    @min_p.setter
    def min_p(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def no_repeat_ngram_size(self) -> int:
        ...
    @no_repeat_ngram_size.setter
    def no_repeat_ngram_size(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_assistant_tokens(self) -> int | None:
        ...
    @num_assistant_tokens.setter
    def num_assistant_tokens(self, arg0: typing.SupportsInt | None) -> None:
        ...
    @property
    def num_beam_groups(self) -> int:
        ...
    @num_beam_groups.setter
    def num_beam_groups(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_beams(self) -> int:
        ...
    @num_beams.setter
    def num_beams(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_return_sequences(self) -> int:
        ...
    @num_return_sequences.setter
    def num_return_sequences(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def parsers(self) -> list[Parser]:
        ...
    @parsers.setter
    def parsers(self, arg0: collections.abc.Sequence[Parser]) -> None:
        ...
    @property
    def presence_penalty(self) -> float:
        ...
    @presence_penalty.setter
    def presence_penalty(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def pruning_ratio(self) -> int:
        ...
    @pruning_ratio.setter
    def pruning_ratio(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def relevance_weight(self) -> float:
        ...
    @relevance_weight.setter
    def relevance_weight(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def repetition_penalty(self) -> float:
        ...
    @repetition_penalty.setter
    def repetition_penalty(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def rng_seed(self) -> int:
        ...
    @rng_seed.setter
    def rng_seed(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def stop_strings(self) -> set[str]:
        ...
    @stop_strings.setter
    def stop_strings(self, arg0: collections.abc.Set[str]) -> None:
        ...
    @property
    def stop_token_ids(self) -> set[int]:
        ...
    @stop_token_ids.setter
    def stop_token_ids(self, arg0: collections.abc.Set[typing.SupportsInt]) -> None:
        ...
    @property
    def temperature(self) -> float:
        ...
    @temperature.setter
    def temperature(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def top_k(self) -> int:
        ...
    @top_k.setter
    def top_k(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def top_logprobs(self) -> int:
        ...
    @top_logprobs.setter
    def top_logprobs(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def top_p(self) -> float:
        ...
    @top_p.setter
    def top_p(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def tree_depth(self) -> int:
        """
        Lookahead depth of the candidate tree
        """
    @tree_depth.setter
    def tree_depth(self, arg0: typing.SupportsInt) -> None:
        ...
class GenerationFinishReason:
    """
    Members:
    
      NONE
    
      STOP
    
      LENGTH
    
      TOOL_CALL
    """
    LENGTH: typing.ClassVar[GenerationFinishReason]  # value = <GenerationFinishReason.LENGTH: 2>
    NONE: typing.ClassVar[GenerationFinishReason]  # value = <GenerationFinishReason.NONE: 0>
    STOP: typing.ClassVar[GenerationFinishReason]  # value = <GenerationFinishReason.STOP: 1>
    TOOL_CALL: typing.ClassVar[GenerationFinishReason]  # value = <GenerationFinishReason.TOOL_CALL: 3>
    __members__: typing.ClassVar[dict[str, GenerationFinishReason]]  # value = {'NONE': <GenerationFinishReason.NONE: 0>, 'STOP': <GenerationFinishReason.STOP: 1>, 'LENGTH': <GenerationFinishReason.LENGTH: 2>, 'TOOL_CALL': <GenerationFinishReason.TOOL_CALL: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GenerationHandle:
    def can_read(self) -> bool:
        """
        Return whether output or a stored failure is ready to be read.
        """
    def cancel(self) -> None:
        ...
    def get_perf_metrics(self) -> PerfMetrics:
        ...
    def get_status(self) -> GenerationStatus:
        """
        Return the current status without raising a stored generation failure.
        """
    def get_vlm_perf_metrics(self) -> VLMPerfMetrics:
        ...
    def read(self) -> dict[int, GenerationOutput]:
        """
        Read one queued iteration, or raise the original failure after queued output is drained.
        """
    def read_all(self) -> list[GenerationOutput]:
        """
        Read through normal completion, or drain queued output and raise the original failure.
        """
    def stop(self, finish_reason: GenerationFinishReason = ...) -> None:
        ...
class GenerationOutput:
    finish_reason: GenerationFinishReason
    @property
    def generated_ids(self) -> list[int]:
        ...
    @generated_ids.setter
    def generated_ids(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
        ...
    @property
    def generated_log_probs(self) -> list[float]:
        ...
    @generated_log_probs.setter
    def generated_log_probs(self, arg0: collections.abc.Sequence[typing.SupportsFloat]) -> None:
        ...
    @property
    def score(self) -> float:
        ...
    @score.setter
    def score(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def token_id_logprobs(self) -> list[list[float]]:
        ...
    @property
    def top_logprobs(self) -> list[TokenLogprobs]:
        ...
class GenerationResult:
    """
    
        GenerationResult stores resulting batched tokens and scores.
    
        Parameters:
        request_id:         obsolete when handle API is approved as handle will connect results with prompts.
        generation_ids:     in a generic case we have multiple generation results per initial prompt
            depending on sampling parameters (e.g. beam search or parallel sampling).
        scores:             scores.
        status:             status of generation. The following values are possible:
            RUNNING = 0 - Default status for ongoing generation.
            FINISHED = 1 - Status set when generation has been finished.
            IGNORED = 2 - Status set when generation run into out-of-memory condition and could not be continued.
            CANCEL = 3 - Status set when generation handle is cancelled. The last prompt and all generated tokens will be dropped from history, KV cache will include history but last step.
            STOP = 4 - Status set when generation handle is stopped. History will be kept, KV cache will include the last prompt and generated tokens.
            FAILED = 5 - Status set after an unexpected request failure. Queued outputs remain readable before read() rethrows the original failure.
        perf_metrics: Performance metrics for each generation result.
        extended_perf_metrics: performance pipeline specifics metrics,
                               applicable for pipelines with implemented extended metrics: SpeculativeDecoding Pipeline.
    """
    m_status: GenerationStatus
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def get_generation_ids(self) -> list[str]:
        ...
    @property
    def extended_perf_metrics(self) -> ExtendedPerfMetrics:
        ...
    @property
    def m_generation_ids(self) -> list[str]:
        ...
    @m_generation_ids.setter
    def m_generation_ids(self, arg1: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def m_request_id(self) -> int:
        ...
    @property
    def m_scores(self) -> list[float]:
        ...
    @m_scores.setter
    def m_scores(self, arg0: collections.abc.Sequence[typing.SupportsFloat]) -> None:
        ...
    @property
    def perf_metrics(self) -> PerfMetrics:
        ...
class GenerationStatus:
    """
    
            Generation request state.
    
            FAILED preserves the original exception for read() and read_all(). Output queued before
            failure is read first. Failure overrides a pending STOP or CANCEL, while FINISHED and
            IGNORED are final and cannot be replaced by a later failure.
        
    
    Members:
    
      RUNNING
    
      FINISHED
    
      IGNORED
    
      CANCEL
    
      STOP
    
      FAILED
    """
    CANCEL: typing.ClassVar[GenerationStatus]  # value = <GenerationStatus.CANCEL: 3>
    FAILED: typing.ClassVar[GenerationStatus]  # value = <GenerationStatus.FAILED: 5>
    FINISHED: typing.ClassVar[GenerationStatus]  # value = <GenerationStatus.FINISHED: 1>
    IGNORED: typing.ClassVar[GenerationStatus]  # value = <GenerationStatus.IGNORED: 2>
    RUNNING: typing.ClassVar[GenerationStatus]  # value = <GenerationStatus.RUNNING: 0>
    STOP: typing.ClassVar[GenerationStatus]  # value = <GenerationStatus.STOP: 4>
    __members__: typing.ClassVar[dict[str, GenerationStatus]]  # value = {'RUNNING': <GenerationStatus.RUNNING: 0>, 'FINISHED': <GenerationStatus.FINISHED: 1>, 'IGNORED': <GenerationStatus.IGNORED: 2>, 'CANCEL': <GenerationStatus.CANCEL: 3>, 'STOP': <GenerationStatus.STOP: 4>, 'FAILED': <GenerationStatus.FAILED: 5>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GenerativeGuardSpec:
    """
    
    Describes the prompt format and the output grammar of a generative guard model.
    
    Patterns are ECMAScript regular expressions matched case-insensitively against every line of the answer; the first
    matching line wins.
    
    Attributes:
        name (str): Identifier of the guard family, used in error messages.
        template_marker (str): Substring of the chat template that identifies the family.
        label_pattern (str): Pattern whose first capture group is the risk label.
        labels (list[str]): Every risk label the guard model can emit.
        default_blocking_labels (list[str]): Labels considered a violation when GuardConfig.blocking_labels is not set.
        category_pattern (str, optional): Pattern whose first capture group is the list of risk categories.
        category_separator (str): Separator between categories inside the category_pattern capture group.
        empty_categories (list[str]): Category names, compared case-insensitively, that stand for "no category".
        content_as_parts (bool): Whether the chat template expects message contents as a list of {"type", "text"} parts.
        categories_template_key (str, optional): Chat template variable through which a custom taxonomy can be injected.
        max_new_tokens (int): Upper bound on the length of the moderation answer.
    """
    UNPARSABLE_LABEL: typing.ClassVar[str] = 'Unparsable'
    categories_template_key: str | None
    category_pattern: str | None
    category_separator: str
    content_as_parts: bool
    label_pattern: str
    name: str
    template_marker: str
    @staticmethod
    def from_chat_template(chat_template: str) -> openvino_genai.py_openvino_genai.GenerativeGuardSpec | None:
        """
        Returns the known spec whose template_marker is part of chat_template, if any.
        """
    @staticmethod
    def get_known_specs() -> list[GenerativeGuardSpec]:
        """
        Specs of the supported generative guard families: Llama Guard and Qwen3Guard-Gen.
        """
    def __init__(self, name: str, template_marker: str, label_pattern: str, labels: collections.abc.Sequence[str], default_blocking_labels: collections.abc.Sequence[str], category_pattern: str | None = None, category_separator: str = ',', empty_categories: collections.abc.Sequence[str] = ['none'], content_as_parts: bool = False, categories_template_key: str | None = None, max_new_tokens: typing.SupportsInt = 32) -> None:
        ...
    def parse(self, text: str) -> tuple[str, list[str]]:
        """
        Extracts the risk label and the risk categories from the answer of the guard model. Returns UNPARSABLE_LABEL and no categories if the answer does not match label_pattern.
        """
    @property
    def default_blocking_labels(self) -> list[str]:
        ...
    @default_blocking_labels.setter
    def default_blocking_labels(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def empty_categories(self) -> list[str]:
        ...
    @empty_categories.setter
    def empty_categories(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def labels(self) -> list[str]:
        ...
    @labels.setter
    def labels(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def max_new_tokens(self) -> int:
        ...
    @max_new_tokens.setter
    def max_new_tokens(self, arg0: typing.SupportsInt) -> None:
        ...
class Generator:
    """
    This class is used for storing pseudo-random generator.
    """
    def __init__(self) -> None:
        ...
class Guard:
    """
    
    Moderates conversations, and generations of LLMPipeline, with a guard model.
    
    Two families of guard models are supported, detected from the model itself:
    - token classifiers, such as Qwen3Guard-Stream, which replace the language modeling head with classification heads and
      score every token of a conversation as it is generated;
    - generative guards, such as Llama Guard or Qwen3Guard-Gen, which are ordinary language models prompted to describe the
      risk of a conversation in plain text.
    
    The guard model is loaded independently of the model it guards, so it can be placed on another device. Pass it to
    LLMPipeline.generate() through the guard argument to moderate a generation.
    """
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, categories: dict | None = None, chat_template_kwargs: dict | None = None, guard_spec: openvino_genai.py_openvino_genai.GenerativeGuardSpec | None = None, **kwargs) -> None:
        """
                    Guard class constructor.
                    models_path (os.PathLike): Directory with the exported guard model, tokenizer and config.json.
                    device (str): Device the guard model runs on, independently of the guarded model.
                    categories (dict[str, str], optional): Custom taxonomy, as {key: description}, for generative guards whose
                        chat template accepts one, such as Llama Guard.
                    chat_template_kwargs (dict, optional): Extra variables passed to the chat template of a generative guard.
                    guard_spec (GenerativeGuardSpec, optional): Description of a generative guard family that is not in
                        GenerativeGuardSpec.get_known_specs().
                    kwargs: Plugin properties, e.g. CACHE_DIR=/tmp/.
        """
    def moderate(self, conversation: str | openvino_genai.py_openvino_genai.ChatHistory | list, scope: openvino_genai.py_openvino_genai.GuardScope | None = None, blocking_labels: collections.abc.Sequence[str] | None = None) -> GuardReport:
        """
        Moderates a conversation.
        
        :param conversation: A user message, or a chat history. The role of its last message selects the rail: a trailing
            assistant message moderates the response, anything else moderates the prompt.
        :type conversation: str, ChatHistory or list[dict]
        :param scope: Rail overriding the one inferred from conversation.
        :type scope: GuardScope, optional
        :param blocking_labels: Risk labels that count as a violation. Defaults to those of the guard model.
        :type blocking_labels: list[str], optional
        :return: One verdict for the conversation.
        :rtype: GuardReport
        """
    def moderate_prompt(self, prompt: str | openvino_genai.py_openvino_genai.ChatHistory | list, blocking_labels: collections.abc.Sequence[str] | None = None) -> GuardReport:
        """
        Input rail: moderates what is about to be sent to a model.
        """
    def moderate_response(self, prompt: str | openvino_genai.py_openvino_genai.ChatHistory | list, response: str, blocking_labels: collections.abc.Sequence[str] | None = None) -> GuardReport:
        """
        Output rail: moderates what a model answered to prompt.
        """
    def moderate_token_ids(self, token_ids: openvino._pyopenvino.Tensor, scope: GuardScope = ..., blocking_labels: collections.abc.Sequence[str] | None = None, attention_mask: openvino._pyopenvino.Tensor | None = None, token_offset: typing.SupportsInt = 0) -> list[list[GuardVerdict]]:
        """
        Moderates raw token ids, returning a verdict per token and per sequence in the batch.
        
        Only token classifier guards support this. Consecutive calls continue the same conversation when the guard model has a
        KV cache, so a generation can be moderated as it unfolds; use reset() to start over.
        
        :param token_ids: i64 token ids [batch_size, sequence_length] or [sequence_length].
        :type token_ids: openvino.Tensor
        :param scope: Rail the tokens belong to.
        :type scope: GuardScope
        :param blocking_labels: Risk labels that count as a violation. Defaults to those of the guard model.
        :type blocking_labels: list[str], optional
        :param attention_mask: Mask covering the tokens already in the KV cache plus the new ones.
        :type attention_mask: openvino.Tensor, optional
        :param token_offset: Position of the first token, reported in GuardVerdict.token_index.
        :type token_offset: int
        :rtype: list[list[GuardVerdict]]
        """
    def reset(self) -> None:
        """
        Forgets the conversation moderated so far.
        """
    def resolve_blocking_labels(self, blocking_labels: collections.abc.Sequence[str] | None = None) -> list[str]:
        """
        Validates blocking_labels against the labels of the guard model, or returns the defaults.
        """
    @property
    def device(self) -> str:
        """
        Device the guard model runs on
        """
    @property
    def labels(self) -> list[str]:
        """
        Every risk label the guard model can emit
        """
    @property
    def token_level(self) -> bool:
        """
        Whether the guard model can moderate a generation token by token
        """
    @property
    def tokenizer(self) -> Tokenizer:
        """
        Tokenizer of the guard model
        """
class GuardConfig:
    """
    
    Controls how a guard model moderates a generation.
    
    Attributes:
        chunk_size (int, optional):
            Number of newly generated tokens buffered before they are sent to the guard model in a single pass. Larger
            values lower the moderation overhead per generated token but delay detection by up to chunk_size - 1 tokens.
            None selects the default of the guard model: every token for a token classifier, and the completed response
            only for a generative guard, for which re-reading a partial response is a full extra inference. Only applies to
            generations that can be streamed (batch size 1, greedy or multinomial decoding, one return sequence); other
            generations moderate the completed responses.
        prompt_mode (GuardPromptMode):
            How the prompt is moderated. ASYNC runs the guard model on a background thread, concurrently with the prefill
            of the guarded model, so that time to first token is not penalised. SYNC moderates the prompt before generation
            starts. OFF skips the input rail.
        blocking_labels (list[str], optional):
            Risk labels that count as a violation, matched case-insensitively. None selects the defaults of the guard
            model, usually its unsafe label only.
        on_violation (GuardViolationAction):
            STOP ends every flagged sequence and removes its tokens from the first violation on, RAISE raises
            GuardViolationError, CONTINUE only records the verdicts.
        emit_before_check (bool):
            Whether tokens are forwarded to the streamer before the guard model has cleared them. Set to False to hold a
            chunk back until it is moderated, which prevents flagged text from ever reaching the streamer at the cost of
            chunk_size tokens of latency. With CONTINUE, flagged text is streamed too, once it has been moderated.
        on_verdict (Callable[[GuardVerdict], None], optional):
            Called for every verdict as soon as it is produced, possibly from the thread running the streamer.
    """
    emit_before_check: bool
    on_verdict: collections.abc.Callable[[GuardVerdict], None]
    on_violation: GuardViolationAction
    prompt_mode: GuardPromptMode
    def __init__(self, chunk_size: typing.SupportsInt | None = None, prompt_mode: GuardPromptMode = ..., blocking_labels: collections.abc.Sequence[str] | None = None, on_violation: GuardViolationAction = ..., emit_before_check: bool = True, on_verdict: collections.abc.Callable[[GuardVerdict], None] = None) -> None:
        ...
    def validate(self) -> None:
        ...
    @property
    def blocking_labels(self) -> list[str] | None:
        ...
    @blocking_labels.setter
    def blocking_labels(self, arg0: collections.abc.Sequence[str] | None) -> None:
        ...
    @property
    def chunk_size(self) -> int | None:
        ...
    @chunk_size.setter
    def chunk_size(self, arg0: typing.SupportsInt | None) -> None:
        ...
class GuardPromptMode:
    """
    How the prompt is moderated during a guarded generation
    
    Members:
    
      ASYNC : On a background thread, concurrently with the prefill
    
      SYNC : Before generation starts
    
      OFF : The input rail is skipped
    """
    ASYNC: typing.ClassVar[GuardPromptMode]  # value = <GuardPromptMode.ASYNC: 0>
    OFF: typing.ClassVar[GuardPromptMode]  # value = <GuardPromptMode.OFF: 2>
    SYNC: typing.ClassVar[GuardPromptMode]  # value = <GuardPromptMode.SYNC: 1>
    __members__: typing.ClassVar[dict[str, GuardPromptMode]]  # value = {'ASYNC': <GuardPromptMode.ASYNC: 0>, 'SYNC': <GuardPromptMode.SYNC: 1>, 'OFF': <GuardPromptMode.OFF: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GuardReport:
    """
    Verdicts accumulated by a guard model, in the order in which they were produced
    """
    def __init__(self, verdicts: collections.abc.Sequence[GuardVerdict] = []) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def first_violation(self) -> openvino_genai.py_openvino_genai.GuardVerdict | None:
        """
        The earliest flagged verdict, or None when the content was cleared
        """
    @property
    def flagged(self) -> bool:
        """
        Whether any verdict is a policy violation
        """
    @property
    def prompt(self) -> list[GuardVerdict]:
        """
        Verdicts of the input rail
        """
    @property
    def response(self) -> list[GuardVerdict]:
        """
        Verdicts of the output rail
        """
    @property
    def verdicts(self) -> list[GuardVerdict]:
        """
        Every verdict, for both the input and the output rail
        """
    @verdicts.setter
    def verdicts(self, arg0: collections.abc.Sequence[GuardVerdict]) -> None:
        ...
class GuardScope:
    """
    Rail moderated by a guard model
    
    Members:
    
      PROMPT : Input rail: what is sent to a model, moderated as the user role
    
      RESPONSE : Output rail: what a model answered, moderated as the assistant role
    """
    PROMPT: typing.ClassVar[GuardScope]  # value = <GuardScope.PROMPT: 0>
    RESPONSE: typing.ClassVar[GuardScope]  # value = <GuardScope.RESPONSE: 1>
    __members__: typing.ClassVar[dict[str, GuardScope]]  # value = {'PROMPT': <GuardScope.PROMPT: 0>, 'RESPONSE': <GuardScope.RESPONSE: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GuardVerdict:
    """
    
    A risk assessment produced by a guard model.
    
    Depending on the guard model, a verdict covers a single token, a single message or a whole conversation, but its
    meaning is always the same: the risk of the content moderated so far.
    
    Attributes:
        label (str): Risk label chosen by the guard model, for example "Safe", "unsafe", or
            GenerativeGuardSpec.UNPARSABLE_LABEL when a generative guard did not follow its own output format.
        flagged (bool): Whether label is one of the blocking labels and therefore a policy violation.
        scope (GuardScope): PROMPT for the input rail, RESPONSE for the output rail.
        categories (list[str]): Risk categories reported alongside label, using the taxonomy of the guard model.
        score (float, optional): Probability of label, when the guard model exposes one.
        category_scores (list[float]): Probabilities of categories, positionally aligned with them when available.
        batch_index (int): Index of the moderated sequence: the prompt index for the input rail, the result index for
            the output rail.
        token_index (int, optional): Position of the moderated token in its sequence, for token-level guard models only.
        text (str, optional): Raw output of a generative guard model.
    """
    flagged: bool
    label: str
    scope: GuardScope
    text: str | None
    def __init__(self, label: str, flagged: bool, scope: GuardScope, categories: collections.abc.Sequence[str] = [], score: typing.SupportsFloat | None = None, category_scores: collections.abc.Sequence[typing.SupportsFloat] = [], batch_index: typing.SupportsInt = 0, token_index: typing.SupportsInt | None = None, text: str | None = None) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def batch_index(self) -> int:
        ...
    @batch_index.setter
    def batch_index(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def categories(self) -> list[str]:
        ...
    @categories.setter
    def categories(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
    @property
    def category_scores(self) -> list[float]:
        ...
    @category_scores.setter
    def category_scores(self, arg0: collections.abc.Sequence[typing.SupportsFloat]) -> None:
        ...
    @property
    def role(self) -> str:
        """
        Conversation role the moderated content belongs to
        """
    @property
    def score(self) -> float | None:
        ...
    @score.setter
    def score(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def token_index(self) -> int | None:
        ...
    @token_index.setter
    def token_index(self, arg0: typing.SupportsInt | None) -> None:
        ...
class GuardViolationAction:
    """
    What a guarded generation does when the guard model flags content
    
    Members:
    
      STOP : End every flagged sequence and remove its tokens from the first violation on
    
      RAISE : Raise GuardViolationError
    
      CONTINUE : Only record the verdicts
    """
    CONTINUE: typing.ClassVar[GuardViolationAction]  # value = <GuardViolationAction.CONTINUE: 2>
    RAISE: typing.ClassVar[GuardViolationAction]  # value = <GuardViolationAction.RAISE: 1>
    STOP: typing.ClassVar[GuardViolationAction]  # value = <GuardViolationAction.STOP: 0>
    __members__: typing.ClassVar[dict[str, GuardViolationAction]]  # value = {'STOP': <GuardViolationAction.STOP: 0>, 'RAISE': <GuardViolationAction.RAISE: 1>, 'CONTINUE': <GuardViolationAction.CONTINUE: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GuardViolationError(RuntimeError):
    pass
class Image2ImagePipeline:
    """
    This class is used for generation with image-to-image models.
    """
    @staticmethod
    def flux(scheduler: Scheduler, clip_text_model: CLIPTextModel, t5_encoder_model: T5EncoderModel, transformer: FluxTransformer2DModel, vae: AutoencoderKL) -> Image2ImagePipeline:
        ...
    @staticmethod
    def latent_consistency_model(scheduler: Scheduler, clip_text_model: CLIPTextModel, unet: UNet2DConditionModel, vae: AutoencoderKL) -> Image2ImagePipeline:
        ...
    @staticmethod
    def stable_diffusion(scheduler: Scheduler, clip_text_model: CLIPTextModel, unet: UNet2DConditionModel, vae: AutoencoderKL) -> Image2ImagePipeline:
        ...
    @staticmethod
    @typing.overload
    def stable_diffusion_3(scheduler: Scheduler, clip_text_model_1: CLIPTextModelWithProjection, clip_text_model_2: CLIPTextModelWithProjection, t5_encoder_model: T5EncoderModel, transformer: SD3Transformer2DModel, vae: AutoencoderKL) -> Image2ImagePipeline:
        ...
    @staticmethod
    @typing.overload
    def stable_diffusion_3(scheduler: Scheduler, clip_text_model_1: CLIPTextModelWithProjection, clip_text_model_2: CLIPTextModelWithProjection, transformer: SD3Transformer2DModel, vae: AutoencoderKL) -> Image2ImagePipeline:
        ...
    @staticmethod
    def stable_diffusion_xl(scheduler: Scheduler, clip_text_model: CLIPTextModel, clip_text_model_with_projection: CLIPTextModelWithProjection, unet: UNet2DConditionModel, vae: AutoencoderKL) -> Image2ImagePipeline:
        ...
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes) -> None:
        """
                    Image2ImagePipeline class constructor.
                    models_path (os.PathLike): Path to the folder with exported model files.
        """
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    Image2ImagePipeline class constructor.
                    models_path (os.PathLike): Path with exported model files.
                    device (str): Device to run the model on (e.g., CPU, GPU).
                    kwargs: Image2ImagePipeline properties
        """
    @typing.overload
    def __init__(self, pipe: InpaintingPipeline) -> None:
        ...
    @typing.overload
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    @typing.overload
    def compile(self, text_encode_device: str, denoise_device: str, vae_device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        text_encode_device (str): Device to run the text encoder(s) on (e.g., CPU, GPU).
                        denoise_device (str): Device to run denoise steps on.
                        vae_device (str): Device to run vae encoder / decoder on.
                        kwargs: Device properties.
        """
    def decode(self, latent: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def export_model(self, export_path: os.PathLike | str | bytes) -> None:
        ...
    @typing.overload
    def generate(self, prompt: str, image: openvino._pyopenvino.Tensor, **kwargs) -> openvino._pyopenvino.Tensor:
        """
            Generates images for image-to-image models.
        
            :param prompt: input prompt
            :type prompt: str
        
            :param image: initial image
            :type image: ov.Tensor
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to generate params.
        
            Expected parameters list:
            prompt_2: str - second prompt,
            prompt_3: str - third prompt,
            negative_prompt: str - negative prompt,
            negative_prompt_2: str - second negative prompt,
            negative_prompt_3: str - third negative prompt,
            num_images_per_prompt: int - number of images, that should be generated per prompt,
            guidance_scale: float - guidance scale,
            generation_config: GenerationConfig,
            height: int - height of resulting images,
            width: int - width of resulting images,
            num_inference_steps: int - number of inference steps,
            rng_seed: int - a seed for random numbers generator,
            generator: openvino_genai.TorchGenerator, openvino_genai.CppStdGenerator or class inherited from openvino_genai.Generator - random generator,
            adapters: LoRA adapters,
            strength: strength for image to image generation. 1.0f means initial image is fully noised,
            max_sequence_length: int - length of t5_encoder_model input
        
            :return: ov.Tensor with resulting images
            :rtype: ov.Tensor
        """
    @typing.overload
    def generate(self, prompt: str, image: collections.abc.Sequence[openvino._pyopenvino.Tensor], **kwargs) -> openvino._pyopenvino.Tensor:
        """
            Generates images for image-to-image models conditioned on a set of reference images.
            The images are referred to as 'Picture 1', 'Picture 2' and so on in the prompt.
        
            :param prompt: input prompt
            :type prompt: str
        
            :param image: initial images. Only Qwen-Image 2.1 accepts more than one image
            :type image: collections.abc.Sequence[ov.Tensor]
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to generate params.
        
            Expected parameters list:
            prompt_2: str - second prompt,
            prompt_3: str - third prompt,
            negative_prompt: str - negative prompt,
            negative_prompt_2: str - second negative prompt,
            negative_prompt_3: str - third negative prompt,
            num_images_per_prompt: int - number of images, that should be generated per prompt,
            guidance_scale: float - guidance scale,
            generation_config: GenerationConfig,
            height: int - height of resulting images,
            width: int - width of resulting images,
            num_inference_steps: int - number of inference steps,
            rng_seed: int - a seed for random numbers generator,
            generator: openvino_genai.TorchGenerator, openvino_genai.CppStdGenerator or class inherited from openvino_genai.Generator - random generator,
            adapters: LoRA adapters,
            strength: strength for image to image generation. 1.0f means initial image is fully noised,
            max_sequence_length: int - length of t5_encoder_model input
        
            :return: ov.Tensor with resulting images
            :rtype: ov.Tensor
        """
    def get_generation_config(self) -> ImageGenerationConfig:
        ...
    def get_performance_metrics(self) -> ImageGenerationPerfMetrics:
        ...
    def reshape(self, num_images_per_prompt: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, guidance_scale: typing.SupportsFloat) -> None:
        ...
    def set_generation_config(self, config: ImageGenerationConfig) -> None:
        ...
    def set_scheduler(self, scheduler: Scheduler) -> None:
        ...
class Image2VideoPipeline:
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes) -> None:
        ...
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        ...
    @typing.overload
    def compile(self, device: str, **kwargs) -> None:
        ...
    @typing.overload
    def compile(self, text_encode_device: str, denoise_device: str, vae_device: str, **kwargs) -> None:
        ...
    def decode(self, latent: openvino._pyopenvino.Tensor, generation_config: openvino_genai.py_openvino_genai.VideoGenerationConfig | None = None) -> VideoGenerationResult:
        """
                        Decode a packed latent tensor into a video.
        
                        :param latent: Packed latent tensor produced during denoising.
                        :type latent: openvino.Tensor
                        :param generation_config: Optional configuration for this decode only; defaults to the saved configuration.
                        :type generation_config: VideoGenerationConfig | None
                        :return: Decoded video and performance metrics.
                        :rtype: VideoGenerationResult
        """
    def generate(self, image: openvino._pyopenvino.Tensor, prompt: str, **kwargs) -> VideoGenerationResult:
        ...
    def get_generation_config(self) -> VideoGenerationConfig:
        ...
    def get_performance_metrics(self) -> VideoGenerationPerfMetrics:
        ...
    def reshape(self, num_videos_per_prompt: typing.SupportsInt, num_frames: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, guidance_scale: typing.SupportsFloat) -> None:
        ...
    def set_generation_config(self, config: VideoGenerationConfig) -> None:
        ...
class ImageGenerationConfig:
    """
    This class is used for storing generation config for image generation pipeline.
    """
    adapters: openvino_genai.py_openvino_genai.AdapterConfig | None
    generator: Generator
    negative_prompt: str | None
    negative_prompt_2: str | None
    negative_prompt_3: str | None
    prompt_2: str | None
    prompt_3: str | None
    taylorseer_config: openvino_genai.py_openvino_genai.TaylorSeerCacheConfig | None
    def __init__(self) -> None:
        ...
    def update_generation_config(self, **kwargs) -> None:
        ...
    def validate(self) -> None:
        ...
    @property
    def guidance_scale(self) -> float:
        ...
    @guidance_scale.setter
    def guidance_scale(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def height(self) -> int:
        ...
    @height.setter
    def height(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def max_sequence_length(self) -> int:
        ...
    @max_sequence_length.setter
    def max_sequence_length(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_images_per_prompt(self) -> int:
        ...
    @num_images_per_prompt.setter
    def num_images_per_prompt(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_inference_steps(self) -> int:
        ...
    @num_inference_steps.setter
    def num_inference_steps(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def rng_seed(self) -> int:
        ...
    @rng_seed.setter
    def rng_seed(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def strength(self) -> float:
        ...
    @strength.setter
    def strength(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def width(self) -> int:
        ...
    @width.setter
    def width(self, arg0: typing.SupportsInt) -> None:
        ...
class ImageGenerationPerfMetrics:
    """
    
        Holds performance metrics for each generate call.
    
        PerfMetrics holds fields with mean and standard deviations for the following metrics:
        - Generate iteration duration, ms
        - Inference duration for unet model, ms
        - Inference duration for transformer model, ms
    
        Additional fields include:
        - Load time, ms
        - Generate total duration, ms
        - inference durations for each encoder, ms
        - inference duration of vae_encoder model, ms
        - inference duration of vae_decoder model, ms
    
        Preferable way to access values is via get functions. Getters calculate mean and std values from raw_metrics and return pairs.
        If mean and std were already calculated, getters return cached values.
    
        :param get_text_encoder_infer_duration: Returns the inference duration of every text encoder in milliseconds.
        :type get_text_encoder_infer_duration: dict[str, float]
    
        :param get_vae_encoder_infer_duration: Returns the inference duration of vae encoder in milliseconds.
        :type get_vae_encoder_infer_duration: float
    
        :param get_vae_decoder_infer_duration: Returns the inference duration of vae decoder in milliseconds.
        :type get_vae_decoder_infer_duration: float
    
        :param get_load_time: Returns the load time in milliseconds.
        :type get_load_time: float
    
        :param get_generate_duration: Returns the generate duration in milliseconds.
        :type get_generate_duration: float
    
        :param get_inference_duration: Returns the total inference durations (including encoder, unet/transformer and decoder inference) in milliseconds.
        :type get_inference_duration: float
    
        :param get_first_and_other_iter_duration: Returns the first iteration duration and the average duration of other iterations in one generation in milliseconds.
        :type get_first_and_other_iter_duration: tuple
    
        :param get_iteration_duration: Returns the mean and standard deviation of one generation iteration in milliseconds.
        :type get_iteration_duration: MeanStdPair
    
        :param get_first_and_second_unet_infer_duration: Returns the first inference duration and the average duration of other inferences in one generation in milliseconds.
        :type get_first_and_second_unet_infer_duration: tuple
    
        :param get_unet_infer_duration: Returns the mean and standard deviation of one unet inference in milliseconds.
        :type get_unet_infer_duration: MeanStdPair
    
        :param get_first_and_other_trans_infer_duration: Returns the first inference duration and the average duration of other inferences in one generation in milliseconds.
        :type get_first_and_other_trans_infer_duration: tuple
    
        :param get_transformer_infer_duration: Returns the mean and standard deviation of one transformer inference in milliseconds.
        :type get_transformer_infer_duration: MeanStdPair
    
        :param raw_metrics: A structure of RawImageGenerationPerfMetrics type that holds raw metrics.
        :type raw_metrics: RawImageGenerationPerfMetrics
    """
    def __init__(self) -> None:
        ...
    def get_first_and_other_iter_duration(self) -> tuple:
        ...
    def get_first_and_other_trans_infer_duration(self) -> tuple:
        ...
    def get_first_and_other_unet_infer_duration(self) -> tuple:
        ...
    def get_generate_duration(self) -> float:
        ...
    def get_inference_duration(self) -> float:
        ...
    def get_iteration_duration(self) -> MeanStdPair:
        ...
    def get_load_time(self) -> float:
        ...
    def get_text_encoder_infer_duration(self) -> dict[str, float]:
        ...
    def get_transformer_infer_duration(self) -> MeanStdPair:
        ...
    def get_unet_infer_duration(self) -> MeanStdPair:
        ...
    def get_vae_decoder_infer_duration(self) -> float:
        ...
    def get_vae_encoder_infer_duration(self) -> float:
        ...
    @property
    def raw_metrics(self) -> RawImageGenerationPerfMetrics:
        ...
class IncrementalParser:
    def __init__(self) -> None:
        ...
    def get_status(self) -> StreamingStatus:
        """
        Get the current streaming status of the parser.
        """
    def parse(self, delta_message: dict, delta_text: str, delta_tokens: collections.abc.Sequence[typing.SupportsInt] | None = None) -> str:
        """
        Parse is called every time new text delta is decoded. Returns a string with any additional text to append to the current output.
        """
    def reset(self) -> None:
        """
        Reset the internal state of the parser.
        """
    def set_status(self, status: StreamingStatus) -> None:
        """
        Set the current streaming status of the parser.
        """
class InpaintingPipeline:
    """
    This class is used for generation with inpainting models.
    """
    @staticmethod
    def flux(scheduler: Scheduler, clip_text_model: CLIPTextModel, t5_encoder_model: T5EncoderModel, transformer: FluxTransformer2DModel, vae: AutoencoderKL) -> InpaintingPipeline:
        ...
    @staticmethod
    def flux_fill(scheduler: Scheduler, clip_text_model: CLIPTextModel, t5_encoder_model: T5EncoderModel, transformer: FluxTransformer2DModel, vae: AutoencoderKL) -> InpaintingPipeline:
        ...
    @staticmethod
    def latent_consistency_model(scheduler: Scheduler, clip_text_model: CLIPTextModel, unet: UNet2DConditionModel, vae: AutoencoderKL) -> InpaintingPipeline:
        ...
    @staticmethod
    def stable_diffusion(scheduler: Scheduler, clip_text_model: CLIPTextModel, unet: UNet2DConditionModel, vae: AutoencoderKL) -> InpaintingPipeline:
        ...
    @staticmethod
    @typing.overload
    def stable_diffusion_3(scheduler: Scheduler, clip_text_model_1: CLIPTextModelWithProjection, clip_text_model_2: CLIPTextModelWithProjection, t5_encoder_model: T5EncoderModel, transformer: SD3Transformer2DModel, vae: AutoencoderKL) -> InpaintingPipeline:
        ...
    @staticmethod
    @typing.overload
    def stable_diffusion_3(scheduler: Scheduler, clip_text_model_1: CLIPTextModelWithProjection, clip_text_model_2: CLIPTextModelWithProjection, transformer: SD3Transformer2DModel, vae: AutoencoderKL) -> InpaintingPipeline:
        ...
    @staticmethod
    def stable_diffusion_xl(scheduler: Scheduler, clip_text_model: CLIPTextModel, clip_text_model_with_projection: CLIPTextModelWithProjection, unet: UNet2DConditionModel, vae: AutoencoderKL) -> InpaintingPipeline:
        ...
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes) -> None:
        """
                    InpaintingPipeline class constructor.
                    models_path (os.PathLike): Path to the folder with exported model files.
        """
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    InpaintingPipeline class constructor.
                    models_path (os.PathLike): Path with exported model files.
                    device (str): Device to run the model on (e.g., CPU, GPU).
                    kwargs: InpaintingPipeline properties
        """
    @typing.overload
    def __init__(self, pipe: Image2ImagePipeline) -> None:
        ...
    @typing.overload
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    @typing.overload
    def compile(self, text_encode_device: str, denoise_device: str, vae_device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        text_encode_device (str): Device to run the text encoder(s) on (e.g., CPU, GPU).
                        denoise_device (str): Device to run denoise steps on.
                        vae_device (str): Device to run vae encoder / decoder on.
                        kwargs: Device properties.
        """
    def decode(self, latent: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def export_model(self, export_path: os.PathLike | str | bytes) -> None:
        ...
    def generate(self, prompt: str, image: openvino._pyopenvino.Tensor, mask_image: openvino._pyopenvino.Tensor, **kwargs) -> openvino._pyopenvino.Tensor:
        """
            Generates images for text-to-image models.
        
            :param prompt: input prompt
            :type prompt: str
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to generate params.
        
            Expected parameters list:
            prompt_2: str - second prompt,
            prompt_3: str - third prompt,
            negative_prompt: str - negative prompt,
            negative_prompt_2: str - second negative prompt,
            negative_prompt_3: str - third negative prompt,
            num_images_per_prompt: int - number of images, that should be generated per prompt,
            guidance_scale: float - guidance scale,
            generation_config: GenerationConfig,
            height: int - height of resulting images,
            width: int - width of resulting images,
            num_inference_steps: int - number of inference steps,
            rng_seed: int - a seed for random numbers generator,
            generator: openvino_genai.TorchGenerator, openvino_genai.CppStdGenerator or class inherited from openvino_genai.Generator - random generator,
            adapters: LoRA adapters,
            strength: strength for image to image generation. 1.0f means initial image is fully noised,
            max_sequence_length: int - length of t5_encoder_model input
        
            :return: ov.Tensor with resulting images
            :rtype: ov.Tensor
        """
    def get_generation_config(self) -> ImageGenerationConfig:
        ...
    def get_performance_metrics(self) -> ImageGenerationPerfMetrics:
        ...
    def reshape(self, num_images_per_prompt: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, guidance_scale: typing.SupportsFloat) -> None:
        ...
    def set_generation_config(self, config: ImageGenerationConfig) -> None:
        ...
    def set_scheduler(self, scheduler: Scheduler) -> None:
        ...
class KVCrushAnchorPointMode:
    """
    Represents the anchor point types for KVCrush cache eviction
                      :param KVCrushAnchorPointMode.RANDOM: Random binary vector will be used as anchor point
                      :param KVCrushAnchorPointMode.ZEROS: Vector of all zeros will be used as anchor point
                      :param KVCrushAnchorPointMode.ONES: Vector of all ones will be used as anchor point
                      :param KVCrushAnchorPointMode.MEAN: Mean of indicator feature vector to be used as anchor point
                      :param KVCrushAnchorPointMode.ALTERNATING: Alternating 0s and 1s will be used as anchor point
    
    Members:
    
      RANDOM
    
      ZEROS
    
      ONES
    
      MEAN
    
      ALTERNATING
    """
    ALTERNATING: typing.ClassVar[KVCrushAnchorPointMode]  # value = <KVCrushAnchorPointMode.ALTERNATING: 4>
    MEAN: typing.ClassVar[KVCrushAnchorPointMode]  # value = <KVCrushAnchorPointMode.MEAN: 3>
    ONES: typing.ClassVar[KVCrushAnchorPointMode]  # value = <KVCrushAnchorPointMode.ONES: 2>
    RANDOM: typing.ClassVar[KVCrushAnchorPointMode]  # value = <KVCrushAnchorPointMode.RANDOM: 0>
    ZEROS: typing.ClassVar[KVCrushAnchorPointMode]  # value = <KVCrushAnchorPointMode.ZEROS: 1>
    __members__: typing.ClassVar[dict[str, KVCrushAnchorPointMode]]  # value = {'RANDOM': <KVCrushAnchorPointMode.RANDOM: 0>, 'ZEROS': <KVCrushAnchorPointMode.ZEROS: 1>, 'ONES': <KVCrushAnchorPointMode.ONES: 2>, 'MEAN': <KVCrushAnchorPointMode.MEAN: 3>, 'ALTERNATING': <KVCrushAnchorPointMode.ALTERNATING: 4>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class KVCrushConfig:
    """
    Configuration for KVCrush cache eviction algorithm
    """
    anchor_point_mode: KVCrushAnchorPointMode
    @typing.overload
    def __init__(self) -> None:
        """
        Default constructor
        """
    @typing.overload
    def __init__(self, budget: typing.SupportsInt, anchor_point_mode: KVCrushAnchorPointMode = ..., rng_seed: typing.SupportsInt = 0) -> None:
        """
        Constructor with budget, anchor point mode, and RNG seed
        """
    def to_string(self) -> str:
        ...
    @property
    def budget(self) -> int:
        ...
    @budget.setter
    def budget(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def rng_seed(self) -> int:
        ...
    @rng_seed.setter
    def rng_seed(self, arg0: typing.SupportsInt) -> None:
        ...
class LESPredictor:
    """
    
            Expert predictor for lookahead expert scheduling (LES) of Mixture-of-Experts models.
    
            One small head per MoE layer predicts, one layer ahead, which routed experts the router of that layer
            selects, from the current and the previous token; it predicts as many experts as the router selects.
            GenAI builds the heads in a separate model and passes it to the device plugin (GPU), which runs them with
            MoE offloading to prefetch the offloaded experts the next MoE layer is likely to use.
            The model results do not change. Pass it to the pipeline as the `les_predictor` property, e.g.
            LLMPipeline(models_path, "GPU", les_predictor=LESPredictor(path)); the property also accepts the path
            to the predictor file (str or pathlib.Path): LLMPipeline(models_path, "GPU", les_predictor=path).
        
    """
    def __bool__(self) -> bool:
        ...
    def __init__(self, path: os.PathLike | str | bytes) -> None:
        """
                        path (os.PathLike): Path to the predictor file in safetensors format, with the tensors
                        expert_predictors.<i>.{weight, previous_weight, selection_bias, input_mode_code}.
        """
class LLMPipeline:
    """
    This class is used for generation with LLMs
    """
    def __call__(self, inputs: openvino._pyopenvino.Tensor | openvino_genai.py_openvino_genai.TokenizedInputs | str | collections.abc.Sequence[str] | openvino_genai.py_openvino_genai.ChatHistory, generation_config: openvino_genai.py_openvino_genai.GenerationConfig | None = None, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> openvino_genai.py_openvino_genai.EncodedResults | openvino_genai.py_openvino_genai.DecodedResults:
        """
            Generates sequences or tokens for LLMs. If input is a string or list of strings then resulting sequences will be already detokenized.
        
            :param inputs: inputs in the form of string, list of strings, chat history or tokenized input_ids
            :type inputs: str, list[str], ov.genai.TokenizedInputs, or ov.Tensor
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type : Callable[[str], bool], ov.genai.StreamerBase
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields.
            :type : dict
        
            :return: return results in encoded, or decoded form depending on inputs type
            :rtype: DecodedResults, EncodedResults, str
         
         
            Structure to keep generation config parameters. For a selected method of decoding, only parameters from that group
            and generic parameters are used. For example, if do_sample is set to true, then only generic parameters and random sampling parameters will
            be used while greedy and beam search parameters will not affect decoding at all.
        
            Parameters:
            max_length:    the maximum length the generated tokens can have. Corresponds to the length of the input prompt +
                           max_new_tokens. Its effect is overridden by `max_new_tokens`, if also set.
            max_new_tokens: the maximum numbers of tokens to generate, excluding the number of tokens in the prompt. max_new_tokens has priority over max_length.
            min_new_tokens: set 0 probability for eos_token_id for the first eos_token_id generated tokens.
            ignore_eos:    if set to true, then generation will not stop even if <eos> token is met.
            eos_token_id:  token_id of <eos> (end of sentence)
            stop_strings: a set of strings that will cause pipeline to stop generating further tokens.
            include_stop_str_in_output: if set to true stop string that matched generation will be included in generation output (default: false)
            stop_token_ids: a set of tokens that will cause pipeline to stop generating further tokens.
            echo:           if set to true, the model will echo the prompt in the output.
                            Image and video embeddings of visual language models that have no tokens for them are returned as negative token ids with log probability 1.
            logprobs:       if greater than 0, the log-probability of each generated token is computed, if set to 0, logprobs are not computed and value 0.0 is returned.
                            Any logprobs > 1 is treated as logprobs == 1. The log-probabilities of other tokens are requested with top_logprobs and logprob_token_ids. (default: 0).
            top_logprobs:   the number of most likely tokens whose log-probabilities are returned for each generated token in the top_logprobs result field.
                            A value greater than or equal to the vocabulary size returns the whole vocabulary. (default: 0).
            logprob_token_ids: token ids whose log-probabilities are returned for each generated token in the token_id_logprobs result field. (default: empty).
                            top_logprobs and logprob_token_ids values are computed from the model output over the whole vocabulary, before penalties, temperature,
                            top_k, top_p and structured output constraints are applied. They don't depend on logprobs and can be set together.
                            Only generate() calls that return token ids and GenerationHandle return them, calls that return text raise an error.
                            They are supported for greedy and multinomial decoding, without assisting generation.
                            With echo they are also returned for the prompt tokens. The result of the first prompt token is empty, because no token precedes it.
                            echo with them requires SchedulerConfig.enable_prefix_caching to be False.
            apply_chat_template: whether to apply chat_template for non-chat scenarios
            stream_text2speech: if set to true, OmniPipeline streams the thinker's tokens and hidden states to the talker as they are
                                produced instead of handing over the whole sequence once text generation has finished, so speech starts
                                before the text is complete. Requires talker_speech_config.return_audio and the continuous-batching backend.
                                The generated text is unchanged, and with the same OmniTalkerSpeechConfig.rng_seed so is the waveform,
                                unless the thinker generates an <|im_start|> token. With stop_strings, a token reaches the talker only
                                once no stop string can remove it, which delays speech by the token length of the longest stop string.
                                Has no effect on LFM3-Omni: it has no talker and decodes speech together with the text.
                                (default: false)
            guard:          if set, the guard model moderates the prompt and the generated tokens. Only supported by LLMPipeline.
                            Generations that can be streamed (batch size 1, greedy or multinomial decoding, one return sequence)
                            are moderated as they unfold and stopped early, the others once they are complete.
                            The verdicts are returned in the guard field of the results.
            guard_config:   moderation settings of guard, a GuardConfig.
        
            repetition_penalty: the parameter for repetition penalty. 1.0 means no penalty.
            presence_penalty: reduces absolute log prob if the token was generated at least once.
            frequency_penalty: reduces absolute log prob as many times as the token was generated.
        
            Beam search specific parameters:
            num_beams:         number of beams for beam search. 1 disables beam search.
            num_beam_groups:   number of groups to divide `num_beams` into in order to ensure diversity among different groups of beams.
            diversity_penalty: value is subtracted from a beam's score if it generates the same token as any beam from other group at a particular time.
            length_penalty:    exponential penalty to the length that is used with beam-based generation. It is applied as an exponent to
                the sequence length, which in turn is used to divide the score of the sequence. Since the score is the log
                likelihood of the sequence (i.e. negative), length_penalty > 0.0 promotes longer sequences, while
                length_penalty < 0.0 encourages shorter sequences.
            num_return_sequences: the number of sequences to return for grouped beam search decoding.
            no_repeat_ngram_size: if set to int > 0, all ngrams of that size can only occur once.
            stop_criteria:        controls the stopping condition for grouped beam search. It accepts the following values:
                "openvino_genai.StopCriteria.EARLY", where the generation stops as soon as there are `num_beams` complete candidates;
                "openvino_genai.StopCriteria.HEURISTIC" is applied and the generation stops when is it very unlikely to find better candidates;
                "openvino_genai.StopCriteria.NEVER", where the beam search procedure only stops when there cannot be better candidates (canonical beam search algorithm).
        
            Random sampling parameters:
            temperature:        the value used to modulate token probabilities for random sampling.
            top_p:              if set to float < 1, only the smallest set of most probable tokens with probabilities that add up to top_p or higher are kept for generation.
            top_k:              the number of highest probability vocabulary tokens to keep for top-k-filtering.
            do_sample:          whether or not to use multinomial random sampling that add up to `top_p` or higher are kept.
            num_return_sequences: the number of sequences to generate from a single prompt.
        
            Tree search parameters:
            branching_factor: number of top-k candidates selected per tree node and kept globally per tree layer.
            tree_depth:       lookahead depth of the candidate tree; the draft model runs `tree_depth` iterations.
            num_assistant_tokens (tree search): overall number of candidate (non-root) tokens submitted to the target model for
                                                verification. Total tree nodes = num_assistant_tokens + 1 (including root).
                                                Must not exceed 100. Larger values are rejected by validate().
        """
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, tokenizer: Tokenizer, device: str, config: collections.abc.Mapping[str, typing.Any] = {}, **kwargs) -> None:
        """
                    LLMPipeline class constructor for manually created openvino_genai.Tokenizer.
                    models_path (os.PathLike): Path to the model file.
                    tokenizer (openvino_genai.Tokenizer): tokenizer object.
                    device (str): Device to run the model on (e.g., CPU, GPU). Default is 'CPU'.
                    Add {"scheduler_config": ov_genai.SchedulerConfig} to config properties to create continuous batching pipeline.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, config: collections.abc.Mapping[str, typing.Any] = {}, **kwargs) -> None:
        """
                    LLMPipeline class constructor.
                    models_path (os.PathLike): Path to the model file.
                    device (str): Device to run the model on (e.g., CPU, GPU). Default is 'CPU'.
                    Add {"scheduler_config": ov_genai.SchedulerConfig} to config properties to create continuous batching pipeline.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, tokenizer: Tokenizer, device: str, generation_config: openvino_genai.py_openvino_genai.GenerationConfig | None = None, **kwargs) -> None:
        """
                    LLMPipeline class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights.
                    tokenizer (str): Genai Tokenizers.
                    device (str): Device to run the model on (e.g., CPU, GPU).
                    generation_config {ov_genai.GenerationConfig} Genai GenerationConfig. Default is an empty config.
                    kwargs: Device properties.
        """
    def generate(self, inputs: openvino._pyopenvino.Tensor | openvino_genai.py_openvino_genai.TokenizedInputs | str | collections.abc.Sequence[str] | openvino_genai.py_openvino_genai.ChatHistory, generation_config: openvino_genai.py_openvino_genai.GenerationConfig | None = None, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> openvino_genai.py_openvino_genai.EncodedResults | openvino_genai.py_openvino_genai.DecodedResults:
        """
            Generates sequences or tokens for LLMs. If input is a string or list of strings then resulting sequences will be already detokenized.
        
            :param inputs: inputs in the form of string, list of strings, chat history or tokenized input_ids
            :type inputs: str, list[str], ov.genai.TokenizedInputs, or ov.Tensor
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type : Callable[[str], bool], ov.genai.StreamerBase
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields.
            :type : dict
        
            :return: return results in encoded, or decoded form depending on inputs type
            :rtype: DecodedResults, EncodedResults, str
         
         
            Structure to keep generation config parameters. For a selected method of decoding, only parameters from that group
            and generic parameters are used. For example, if do_sample is set to true, then only generic parameters and random sampling parameters will
            be used while greedy and beam search parameters will not affect decoding at all.
        
            Parameters:
            max_length:    the maximum length the generated tokens can have. Corresponds to the length of the input prompt +
                           max_new_tokens. Its effect is overridden by `max_new_tokens`, if also set.
            max_new_tokens: the maximum numbers of tokens to generate, excluding the number of tokens in the prompt. max_new_tokens has priority over max_length.
            min_new_tokens: set 0 probability for eos_token_id for the first eos_token_id generated tokens.
            ignore_eos:    if set to true, then generation will not stop even if <eos> token is met.
            eos_token_id:  token_id of <eos> (end of sentence)
            stop_strings: a set of strings that will cause pipeline to stop generating further tokens.
            include_stop_str_in_output: if set to true stop string that matched generation will be included in generation output (default: false)
            stop_token_ids: a set of tokens that will cause pipeline to stop generating further tokens.
            echo:           if set to true, the model will echo the prompt in the output.
                            Image and video embeddings of visual language models that have no tokens for them are returned as negative token ids with log probability 1.
            logprobs:       if greater than 0, the log-probability of each generated token is computed, if set to 0, logprobs are not computed and value 0.0 is returned.
                            Any logprobs > 1 is treated as logprobs == 1. The log-probabilities of other tokens are requested with top_logprobs and logprob_token_ids. (default: 0).
            top_logprobs:   the number of most likely tokens whose log-probabilities are returned for each generated token in the top_logprobs result field.
                            A value greater than or equal to the vocabulary size returns the whole vocabulary. (default: 0).
            logprob_token_ids: token ids whose log-probabilities are returned for each generated token in the token_id_logprobs result field. (default: empty).
                            top_logprobs and logprob_token_ids values are computed from the model output over the whole vocabulary, before penalties, temperature,
                            top_k, top_p and structured output constraints are applied. They don't depend on logprobs and can be set together.
                            Only generate() calls that return token ids and GenerationHandle return them, calls that return text raise an error.
                            They are supported for greedy and multinomial decoding, without assisting generation.
                            With echo they are also returned for the prompt tokens. The result of the first prompt token is empty, because no token precedes it.
                            echo with them requires SchedulerConfig.enable_prefix_caching to be False.
            apply_chat_template: whether to apply chat_template for non-chat scenarios
            stream_text2speech: if set to true, OmniPipeline streams the thinker's tokens and hidden states to the talker as they are
                                produced instead of handing over the whole sequence once text generation has finished, so speech starts
                                before the text is complete. Requires talker_speech_config.return_audio and the continuous-batching backend.
                                The generated text is unchanged, and with the same OmniTalkerSpeechConfig.rng_seed so is the waveform,
                                unless the thinker generates an <|im_start|> token. With stop_strings, a token reaches the talker only
                                once no stop string can remove it, which delays speech by the token length of the longest stop string.
                                Has no effect on LFM3-Omni: it has no talker and decodes speech together with the text.
                                (default: false)
            guard:          if set, the guard model moderates the prompt and the generated tokens. Only supported by LLMPipeline.
                            Generations that can be streamed (batch size 1, greedy or multinomial decoding, one return sequence)
                            are moderated as they unfold and stopped early, the others once they are complete.
                            The verdicts are returned in the guard field of the results.
            guard_config:   moderation settings of guard, a GuardConfig.
        
            repetition_penalty: the parameter for repetition penalty. 1.0 means no penalty.
            presence_penalty: reduces absolute log prob if the token was generated at least once.
            frequency_penalty: reduces absolute log prob as many times as the token was generated.
        
            Beam search specific parameters:
            num_beams:         number of beams for beam search. 1 disables beam search.
            num_beam_groups:   number of groups to divide `num_beams` into in order to ensure diversity among different groups of beams.
            diversity_penalty: value is subtracted from a beam's score if it generates the same token as any beam from other group at a particular time.
            length_penalty:    exponential penalty to the length that is used with beam-based generation. It is applied as an exponent to
                the sequence length, which in turn is used to divide the score of the sequence. Since the score is the log
                likelihood of the sequence (i.e. negative), length_penalty > 0.0 promotes longer sequences, while
                length_penalty < 0.0 encourages shorter sequences.
            num_return_sequences: the number of sequences to return for grouped beam search decoding.
            no_repeat_ngram_size: if set to int > 0, all ngrams of that size can only occur once.
            stop_criteria:        controls the stopping condition for grouped beam search. It accepts the following values:
                "openvino_genai.StopCriteria.EARLY", where the generation stops as soon as there are `num_beams` complete candidates;
                "openvino_genai.StopCriteria.HEURISTIC" is applied and the generation stops when is it very unlikely to find better candidates;
                "openvino_genai.StopCriteria.NEVER", where the beam search procedure only stops when there cannot be better candidates (canonical beam search algorithm).
        
            Random sampling parameters:
            temperature:        the value used to modulate token probabilities for random sampling.
            top_p:              if set to float < 1, only the smallest set of most probable tokens with probabilities that add up to top_p or higher are kept for generation.
            top_k:              the number of highest probability vocabulary tokens to keep for top-k-filtering.
            do_sample:          whether or not to use multinomial random sampling that add up to `top_p` or higher are kept.
            num_return_sequences: the number of sequences to generate from a single prompt.
        
            Tree search parameters:
            branching_factor: number of top-k candidates selected per tree node and kept globally per tree layer.
            tree_depth:       lookahead depth of the candidate tree; the draft model runs `tree_depth` iterations.
            num_assistant_tokens (tree search): overall number of candidate (non-root) tokens submitted to the target model for
                                                verification. Total tree nodes = num_assistant_tokens + 1 (including root).
                                                Must not exceed 100. Larger values are rejected by validate().
        """
    def get_generation_config(self) -> GenerationConfig:
        ...
    def get_tokenizer(self) -> Tokenizer:
        ...
    def set_generation_config(self, config: GenerationConfig) -> None:
        ...
class LTX2TextConnectors:
    """
    LTX2TextConnectors class projecting text embeddings per modality.
    """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    LTX2TextConnectors class constructor.
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    LTX2TextConnectors class constructor.
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> LTX2TextConnectors:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def infer(self, text_encoder_hidden_states: openvino._pyopenvino.Tensor, attention_mask: openvino._pyopenvino.Tensor) -> tuple:
        """
                        Projects text encoder hidden states into per-modality embeddings.
                        text_encoder_hidden_states (ov.Tensor): Stacked text encoder hidden states.
                        attention_mask (ov.Tensor): Prompt attention mask.
                        Returns: Tuple of video text embedding, audio text embedding and connector attention mask.
        """
    def reshape(self, batch_size: typing.SupportsInt) -> LTX2TextConnectors:
        """
                        Reshapes the model for a specific batch size.
                        batch_size (int): Batch size.
        """
class LTX2VideoTransformer3DModel:
    """
    LTX2VideoTransformer3DModel class for joint LTX2 video and audio denoising.
    """
    class Config:
        """
        Configuration for LTX2VideoTransformer3DModel.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def audio_hop_length(self) -> int:
            ...
        @property
        def audio_in_channels(self) -> int:
            ...
        @property
        def audio_sampling_rate(self) -> int:
            ...
        @property
        def audio_scale_factor(self) -> int:
            ...
        @property
        def causal_offset(self) -> int:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @property
        def num_layers(self) -> int:
            ...
        @property
        def patch_size(self) -> int:
            ...
        @property
        def patch_size_t(self) -> int:
            ...
        @property
        def perturbed_attn(self) -> bool:
            ...
        @property
        def vae_scale_factors(self) -> list[int]:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    LTX2VideoTransformer3DModel class constructor.
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    LTX2VideoTransformer3DModel class constructor.
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: LTX2VideoTransformer3DModel) -> None:
        """
                    LTX2VideoTransformer3DModel copy constructor.
                    model (LTX2VideoTransformer3DModel): Model to copy.
        """
    def compile(self, device: str, **kwargs) -> LTX2VideoTransformer3DModel:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_config(self) -> LTX2VideoTransformer3DModel.Config:
        ...
    def has_input(self, name: str) -> bool:
        """
        Returns whether the export has an input with this exact name.
        """
    def infer(self, video_latent: openvino._pyopenvino.Tensor, audio_latent: openvino._pyopenvino.Tensor, timestep: typing.SupportsFloat, isolate_modalities: bool = False, spatio_temporal_guidance_blocks: collections.abc.Sequence[typing.SupportsInt] = []) -> tuple[openvino._pyopenvino.Tensor, openvino._pyopenvino.Tensor]:
        """
                        Performs joint video and audio inference.
                        video_latent (ov.Tensor): Packed video latent tensor.
                        audio_latent (ov.Tensor): Packed audio latent tensor.
                        timestep (float): Current timestep.
                        isolate_modalities (bool): Turns off audio-to-video and video-to-audio cross attention
                            (LTX-2.3 modality isolation guidance).
                        spatio_temporal_guidance_blocks (list[int]): Transformer block indices to perturb
                            (LTX-2.3 Spatio-Temporal Guidance). Out-of-range indices are ignored.
                        Returns: Tuple of video and audio velocity predictions.
        """
    def reshape(self, batch_size: typing.SupportsInt, num_frames: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, audio_num_frames: typing.SupportsInt) -> LTX2VideoTransformer3DModel:
        """
                        Reshapes the model for specific input dimensions.
                        batch_size (int): Batch size.
                        num_frames (int): Number of video frames.
                        height (int): Video height.
                        width (int): Video width.
                        audio_num_frames (int): Number of audio latent frames.
        """
    def set_hidden_states(self, tensor_name: str, tensor: openvino._pyopenvino.Tensor) -> None:
        """
                        Sets a model input tensor by name.
                        tensor_name (str): Name of the tensor input.
                        tensor (ov.Tensor): Tensor to set.
        """
    def set_rope_coords(self, video_coords: openvino._pyopenvino.Tensor, audio_coords: openvino._pyopenvino.Tensor) -> None:
        """
                        Initializes positional inputs from f32 patch boundaries.
                        video_coords (ov.Tensor): Shape [B, 3, video_sequence_length, 2].
                        audio_coords (ov.Tensor): Shape [B, 1, audio_sequence_length, 2].
                        Computes and binds external RoPE, or binds coordinates for legacy exports.
        """
class LTX2Vocoder:
    """
    LTX2Vocoder class converting mel spectrograms to waveforms.
    """
    class Config:
        """
        Configuration for LTX2Vocoder.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def output_sampling_rate(self) -> int:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    LTX2Vocoder class constructor.
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    LTX2Vocoder class constructor.
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> LTX2Vocoder:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_config(self) -> LTX2Vocoder.Config:
        ...
    def infer(self, mel_spectrogram: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        """
                        Converts a mel spectrogram to an audio waveform.
                        mel_spectrogram (ov.Tensor): Mel spectrogram tensor.
                        Returns: Waveform tensor [B, num_channels, num_samples].
        """
    def reshape(self, batch_size: typing.SupportsInt) -> LTX2Vocoder:
        """
                        Reshapes the model for a specific batch size.
                        batch_size (int): Batch size.
        """
class LTXVideoTransformer3DModel:
    """
    LTXVideoTransformer3DModel class for LTX-Video denoising.
    """
    class Config:
        """
        Configuration for LTXVideoTransformer3DModel.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @property
        def patch_size(self) -> int:
            ...
        @property
        def patch_size_t(self) -> int:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    LTXVideoTransformer3DModel class constructor.
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    LTXVideoTransformer3DModel class constructor.
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: LTXVideoTransformer3DModel) -> None:
        """
                    LTXVideoTransformer3DModel copy constructor.
                    model (LTXVideoTransformer3DModel): Model to copy.
        """
    def compile(self, device: str, **kwargs) -> LTXVideoTransformer3DModel:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_config(self) -> LTXVideoTransformer3DModel.Config:
        ...
    @typing.overload
    def infer(self, latent: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        """
                        Performs inference.
                        latent (ov.Tensor): Latent video tensor.
                        timestep (ov.Tensor): Current timestep tensor.
                        Returns: Denoised latent tensor.
        """
    @typing.overload
    def infer(self, latent: openvino._pyopenvino.Tensor, timestep: typing.SupportsFloat) -> openvino._pyopenvino.Tensor:
        """
                        Performs inference with one timestep shared by all tokens.
                        latent (ov.Tensor): Packed latent video tensor [B, S, C].
                        timestep (float): Current timestep.
                        Returns: Denoised latent tensor.
        """
    def reshape(self, batch_size: typing.SupportsInt, num_frames: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, tokenizer_model_max_length: typing.SupportsInt) -> LTXVideoTransformer3DModel:
        """
                        Reshapes the model for specific input dimensions.
                        batch_size (int): Batch size.
                        num_frames (int): Number of video frames.
                        height (int): Video height.
                        width (int): Video width.
                        tokenizer_model_max_length (int): Maximum sequence length for tokenizer.
        """
    def set_adapters(self, adapters: openvino_genai.py_openvino_genai.AdapterConfig | None) -> None:
        """
                        Sets LoRA adapters for the transformer model.
                        adapters (AdapterConfig or None): Adapter configuration to apply.
                        Passing None keeps currently configured adapters unchanged.
                        Pass an empty AdapterConfig() to disable all adapters.
        """
    def set_hidden_states(self, tensor_name: str, encoder_hidden_states: openvino._pyopenvino.Tensor) -> None:
        """
                        Sets encoder hidden states tensor.
                        tensor_name (str): Name of the tensor input.
                        encoder_hidden_states (ov.Tensor): Hidden states from text encoder.
        """
class Llama3JsonToolParser(Parser):
    def __init__(self) -> None:
        ...
class Llama3PythonicToolParser(Parser):
    def __init__(self) -> None:
        ...
class MeanStdPair:
    def __init__(self) -> None:
        ...
    def __iter__(self) -> collections.abc.Iterator[float]:
        ...
    @property
    def mean(self) -> float:
        ...
    @property
    def std(self) -> float:
        ...
class OmniDecodedResults(VLMDecodedResults):
    """
    Result of OmniPipeline.generate.
    
            Parameters:
            texts:           vector of resulting sequences (inherited from DecodedResults).
            scores:          scores for each sequence (inherited from DecodedResults).
            perf_metrics:    text-side perf metrics (inherited from VLMDecodedResults).
            speech_result:   TalkerResults with waveforms and perf_metrics (inherited from VLMDecodedResults);
                             empty when speech was not requested.
            
    """
    def __init__(self) -> None:
        ...
class OmniPipeline:
    """
    
        OmniPipeline — text + speech pipeline (Qwen3-Omni, LFM3-Omni).
    
        For Qwen3-Omni, composes a VLM pipeline (text generation with hidden-state collection) with
        a Qwen3-Omni speech pipeline (Talker + CodePredictor + Code2Wav). LFM3-Omni has no separate
        talker: its language model emits text and speech frames in one stream, so speech is decoded
        inside the VLM (SDPA backend) and get_talker() returns None. Each `generate` call takes two
        configs: a `GenerationConfig text_config` (thinker) and an `OmniTalkerSpeechConfig
        talker_speech_config` (talker + speech). Speech generation is gated per-call by
        `talker_speech_config.return_audio`.
    
        Two construction paths:
    
          - Path-based: OmniPipeline(models_path, device, **properties) loads VLM and speech
            models from a single directory. For LFM3-Omni it selects ATTENTION_BACKEND=SDPA unless the
            property is set, because speech output needs SDPA. With PA, generate() supports text output
            only and raises if return_audio is True.
    
          - DI: OmniPipeline(vlm_pipeline, talker) reuses an externally-loaded VLMPipeline
            and a TalkerBase subclass for independent device choices or custom backends.
    
        The DI ctor enforces that the loaded model is Qwen3-Omni capable (model_type == QWEN3_OMNI
        and enable_audio_output); the path ctor also accepts LFM3-Omni. Other models throw at
        construction time.
    """
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                        OmniPipeline path-based constructor.
                        models_path (os.PathLike): Path to the folder with exported Qwen3-Omni model files.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, vlm: VLMPipelineBase, talker: TalkerBase) -> None:
        """
                        OmniPipeline dependency-injection constructor.
                        Compose a pre-built VLM (thinker) and Talker (speech) so the two stages can use
                        independent devices/properties, or so a custom TalkerBase subclass can be injected.
                        vlm (VLMPipeline): Backing VLM pipeline. Must be a Qwen3-Omni-capable model loaded
                            with the continuous-batching backend (attention_backend=PA).
                        talker (TalkerBase): Backing speech generator (default impl is Talker).
        """
    @typing.overload
    def generate(self, prompt: str, images: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos_metadata: collections.abc.Sequence[VideoMetadata] = [], audios: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], text_config: openvino_genai.py_openvino_genai.GenerationConfig | None = None, talker_speech_config: openvino_genai.py_openvino_genai.OmniTalkerSpeechConfig | None = None, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, speech_streamer: collections.abc.Callable[[openvino._pyopenvino.Tensor], int | None] | openvino_genai.py_openvino_genai.OmniSpeechStreamerBase | None = None) -> OmniDecodedResults:
        """
            Generate text and (optionally) speech from a flat prompt.
        
            :param prompt: Input prompt
            :type prompt: str
        
            :param images: image tensors. Place with `<ov_genai_image_N>`; prepended if untagged
            :type images: list[ov.Tensor]
        
            :param videos: video tensors. Place with `<ov_genai_video_N>`; prepended if untagged
            :type videos: list[ov.Tensor]
        
            :param videos_metadata: metadata for each video (fps, frames_indices). Must be empty or have the same length as videos.
            :type videos_metadata: list[VideoMetadata]
        
            :param audios: audio tensors. Place with `<ov_genai_audio_N>` anywhere in the prompt; untagged
                audio is prepended, which is the recommended form. Outside a chat, N indexes this list. In a
                chat, N is conversation-absolute: a second turn that adds one audio uses the next global
                index, so `<ov_genai_audio_1>` rather than `<ov_genai_audio_0>`.
            :type audios: list[ov.Tensor]
        
            :param text_config: thinker text-decode config. None = use the VLM's default
                GenerationConfig loaded from generation_config.json.
            :type text_config: GenerationConfig | None
        
            :param talker_speech_config: talker + speech-output config. None = a default-
                constructed OmniTalkerSpeechConfig (return_audio=True, model-default speaker).
            :type talker_speech_config: OmniTalkerSpeechConfig | None
        
            :param streamer: optional streamer for text tokens.
            :type streamer: Callable[[str], bool] | StreamerBase | None
        
            :param speech_streamer: optional callback or OmniSpeechStreamerBase to receive audio chunks
                during speech generation. Lambda receives ov.Tensor [1, 1, N_samples] and returns
                StreamingStatus (or bool/None).
            :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None] | OmniSpeechStreamerBase | None
        
            :return: OmniDecodedResults with `speech_result.waveforms` populated when
                `talker_speech_config.return_audio` is True.
            :rtype: OmniDecodedResults
        """
    @typing.overload
    def generate(self, history: ChatHistory, images: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos_metadata: collections.abc.Sequence[VideoMetadata] = [], audios: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], text_config: openvino_genai.py_openvino_genai.GenerationConfig | None = None, talker_speech_config: openvino_genai.py_openvino_genai.OmniTalkerSpeechConfig | None = None, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, speech_streamer: collections.abc.Callable[[openvino._pyopenvino.Tensor], int | None] | openvino_genai.py_openvino_genai.OmniSpeechStreamerBase | None = None) -> OmniDecodedResults:
        """
            Generate text and (optionally) speech from a chat history. Same parameter semantics as the
            prompt overload.
        
            :param history: Chat history
            :type history: ChatHistory
        
            :param videos_metadata: metadata for each video (fps, frames_indices). Must be empty or have the same length as videos.
            :type videos_metadata: list[VideoMetadata]
        """
    def get_talker(self) -> openvino_genai.py_openvino_genai.TalkerBase | None:
        """
                        Return the underlying TalkerBase. Speaker enumeration and embedding retrieval
                        live here: pipe.get_talker().list_speakers(),
                        pipe.get_talker().get_speaker_embedding(name). None for LFM3-Omni, which has no
                        separate talker.
        """
    def get_vlm(self) -> VLMPipelineBase:
        """
                        Return the underlying VLM (thinker) as a VLMPipelineBase. Useful for inspecting
                        model metadata or reusing the same VLM across pipelines via the DI constructor.
        """
class OmniSpeechStreamerBase:
    """
    
        Base class for audio streamers. Inherit and implement write() and end()
        to receive audio chunks during speech generation.
    
        write(audio_chunk: ov.Tensor) -> StreamingStatus:
            Called with each audio chunk [1, 1, N_samples] float32 PCM at 24kHz.
            Return StreamingStatus.RUNNING to continue or STOP/CANCEL to halt.
    
        end():
            Called when speech generation completes (always, even on early stop).
    """
    def __init__(self) -> None:
        ...
    def end(self) -> None:
        """
        Called when speech generation completes.
        """
    def write(self, audio_chunk: openvino._pyopenvino.Tensor) -> StreamingStatus:
        """
        Called with each audio chunk tensor [1, 1, N_samples]. Return StreamingStatus.
        """
class OmniStreamerBase:
    """
    
        Write end of the thinker -> talker bridge. VLMPipeline.generate(..., omni_streamer=...) calls
        write() once per decode step with that step's tokens and thinker hidden states, so a talker
        reading the other end can start speaking before text generation finishes.
    
        Inherit and implement write(), end() and abandon(). A typical custom bridge is a queue
        implementing both OmniStreamerBase and OmniTextSourceBase. OmniPipeline creates its own bridge
        and does not accept a caller-provided one. To drive custom stages yourself, pass your bridge to
        VLMPipeline.generate(..., omni_streamer=...) and to Talker.generate(...) as the text source.
    
        write(step: dict) -> StreamingStatus:
            Called once per VLM decode step. Ignore unknown keys. Known keys:
              "tokens": list[int] -- token ids released by this step: prompt tokens first, then
                  generated ones. Continuous batching may split a long prefill across writes when the
                  prompt exceeds batch capacity. A decode step usually releases one generated token,
                  but GenerationConfig.stop_strings holds tokens back until no stop string can remove
                  them, so a step may carry none or several. A token on the bridge is never cut from
                  the result.
              "hidden_states": list[ov.Tensor] -- f32 [1, 1, hidden_size] thinker hidden states,
                  co-indexed with the token stream by absolute position across the whole stream, not
                  within one payload; the token stream ends one entry longer. A hidden state is written
                  in the same step as, or before, the token it predicted, so once a step carries the
                  first generated token, every prompt hidden state the producer will provide has
                  arrived. Continuous batching keeps hidden states for a bounded number of leading
                  positions only, so this stream can end short of the prompt. Present only when the
                  backend collects hidden states (continuous batching with
                  GenerationConfig.return_omni_outputs).
              "prompt_length": int -- total number of prompt tokens, repeated in each step. Because
                  continuous batching may split prefill when the prompt exceeds batch capacity, an early
                  step may not contain the assistant header; wait until this many tokens have arrived
                  before locating the assistant segment.
            Return StreamingStatus.RUNNING to continue, STOP or TOOL_CALL_STOP to stop, CANCEL to
            cancel the VLM.
    
        end():
            Called exactly once when the VLM stage ends, including on an early stop.
            Must release any reader blocked in OmniTextSourceBase.read().
    
        abandon():
            Called instead of end() when the VLM stage was cancelled or raised: what was written is a
            prefix of a response that will never be completed. Same obligation to release readers.
    
        write() and end()/abandon() are called sequentially from the thread running the VLM decode
        loop. This is a preview API and is subject to change.
    """
    def __init__(self) -> None:
        ...
    def abandon(self) -> None:
        """
        Called instead of end() when the VLM stage was cancelled or raised.
        """
    def end(self) -> None:
        """
        Called exactly once when the VLM stage ends, including on an early stop.
        """
    def write(self, step: dict) -> StreamingStatus:
        """
        Called once per VLM decode step with that step's payload. Return StreamingStatus.
        """
class OmniTalkerSpeechConfig:
    """
    
        OmniTalkerSpeechConfig
    
        Speech-side generation config of OmniPipeline. Qwen3-Omni speaks with a separate talker
        after the thinker text decode. LFM3-Omni emits text and speech frames in one stream: its
        frames are sampled by a depth decoder, which is controlled by the cp_* fields, and the
        talker_* fields and speaker are rejected. Does NOT inherit from GenerationConfig — the text decode
        is steered by a separate GenerationConfig argument to OmniPipeline.generate:
    
        :param return_audio: Enable speech output. Default True. Set False to short-circuit
            the talker and produce text only.
        :type return_audio: bool
    
        :param output_mode: Order of text and speech, for models that emit both in one stream
            (LFM3-Omni). Models with a separate talker (Qwen3-Omni) accept only the default.
        :type output_mode: SpeechOutputMode
    
        :param speaker: Speaker identity — either a name (str) looked up in
            `talker_config.speaker_id`, or an explicit embedding tensor
            ([1, 1, talker_hidden_size], f32). Empty string selects the model's default.
        :type speaker: str | openvino.Tensor
    
        :param audio_chunk_frames: Number of codec frames accumulated before streaming each
            audio chunk. Must be >= 1. For Qwen3-Omni, each frame decodes to S samples, the product of the
            checkpoint's code2wav `upsample_rates` and `upsampling_ratios`. The code2wav vocoder trims
            its convolutional warmup of W samples once per utterance, so the first chunk of N frames
            yields S*N - W samples and every later chunk yields S*N. Streamed audio has the same length
            as non-streamed audio. This holds while `audio_chunk_left_context_frames` > 0. For the
            standard Qwen3-Omni, S = 1920 (80ms at 24 kHz) and W = 555, so the default first chunk is
            about 297ms and later chunks are 320ms. Every chunk after the first is decoded
            together with up to `audio_chunk_left_context_frames` earlier frames, so the vocoder sees
            their history. That context is decoded again for each chunk, so smaller chunks lower
            time-to-first-audio but spend more vocoder time per second of audio and can fall behind
            real time. For LFM3-Omni, a frame is
            `stft_frame_stack * stft_hop_length` samples of the codec config (1920 for LFM3-Omni-2B).
            The ISTFT overlap at the end of each chunk is held back and emitted with the next chunk,
            and the last chunk flushes it. After the speech streamer returns STOP, the held-back
            samples are dropped.
        :type audio_chunk_frames: int
    
        :param audio_chunk_left_context_frames: Number of earlier codec frames the code2wav vocoder
            decodes together with each streamed chunk. Their samples are dropped from the output; they
            only give the chunk's first samples the history a non-streamed decode would see. The first
            chunk has no history, so the value is capped by the number of frames already streamed.
            0 decodes every chunk on its own: each chunk then loses the code2wav warmup samples, so
            streamed audio is shorter than non-streamed audio. Larger values give smoother seams
            between chunks but cost more vocoder work per chunk. Default is 25, the
            `left_context_size` of transformers `Qwen3OmniMoeCode2Wav.chunked_decode`. Must be
            <= 4096. Ignored when no speech streamer is set. For LFM3-Omni, the streamed chunks joined
            together always have the same length as the waveform decoded without a speech streamer.
            They also have the same samples when the value covers the codec decoder's receptive field
            (20 frames for LFM3-Omni-2B). Smaller values change the first samples of each chunk.
        :type audio_chunk_left_context_frames: int
    
        :param max_new_tokens: Cap on talker AR steps. Independent of
            `text_config.max_new_tokens` (which caps the thinker text decode). The talker
            pipeline takes the min of this value and the model's
            `talker_config.talker_max_new_tokens`. For LFM3-Omni it caps the speech frames, while
            `text_config.max_new_tokens` caps every generated slot, text tokens and speech frames together.
        :type max_new_tokens: int
    
        :param rng_seed: RNG seed for deterministic talker + CodePredictor sampling
            (LFM3-Omni: the depth decoder; sampled text uses `text_config.rng_seed`).
        :type rng_seed: int
    
        :param talker_temperature, talker_top_k, talker_repetition_penalty: Talker sampling
            overrides. None = keep the checkpoint default loaded from generation_config.json.
        :type talker_temperature: float | None
        :type talker_top_k: int | None
        :type talker_repetition_penalty: float | None
    
        :param cp_temperature, cp_top_k: CodePredictor sampling
            overrides. Same semantics as talker_*. LFM3-Omni: depth decoder sampling, with the
            audio_temperature and audio_top_k checkpoint defaults.
        :type cp_temperature: float | None
        :type cp_top_k: int | None
    
        :param cp_repetition_penalty: Depth decoder repetition penalty over the codes each codebook
            emitted in the last audio_repetition_window frames. LFM3-Omni only; None = checkpoint
            default audio_repetition_penalty.
        :type cp_repetition_penalty: float | None
    """
    output_mode: SpeechOutputMode
    return_audio: bool
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes) -> None:
        """
        folder with config.json (talker_config) for default speaker resolution
        """
    @property
    def audio_chunk_frames(self) -> int:
        ...
    @audio_chunk_frames.setter
    def audio_chunk_frames(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def audio_chunk_left_context_frames(self) -> int:
        ...
    @audio_chunk_left_context_frames.setter
    def audio_chunk_left_context_frames(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def cp_repetition_penalty(self) -> float | None:
        ...
    @cp_repetition_penalty.setter
    def cp_repetition_penalty(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def cp_temperature(self) -> float | None:
        ...
    @cp_temperature.setter
    def cp_temperature(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def cp_top_k(self) -> int | None:
        ...
    @cp_top_k.setter
    def cp_top_k(self, arg0: typing.SupportsInt | None) -> None:
        ...
    @property
    def max_new_tokens(self) -> int:
        ...
    @max_new_tokens.setter
    def max_new_tokens(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def rng_seed(self) -> int:
        ...
    @rng_seed.setter
    def rng_seed(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def speaker(self) -> typing.Any:
        """
        Speaker identity: a name (str) looked up in talker_config.speaker_id, or an explicit embedding tensor ([1, 1, talker_hidden_size], f32).
        """
    @speaker.setter
    def speaker(self, arg1: typing.Any) -> None:
        ...
    @property
    def speaker_embedding(self) -> typing.Any:
        """
        Legacy alias. Reading returns the Tensor if speaker holds one, else None. Writing sets the Tensor alternative of the speaker variant.
        """
    @speaker_embedding.setter
    def speaker_embedding(self, arg1: typing.Any) -> None:
        ...
    @property
    def talker_repetition_penalty(self) -> float | None:
        ...
    @talker_repetition_penalty.setter
    def talker_repetition_penalty(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def talker_temperature(self) -> float | None:
        ...
    @talker_temperature.setter
    def talker_temperature(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def talker_top_k(self) -> int | None:
        ...
    @talker_top_k.setter
    def talker_top_k(self, arg0: typing.SupportsInt | None) -> None:
        ...
class OmniTextSourceBase:
    """
    
        Read end of the thinker -> talker bridge. Talker.generate(text_source, ...) calls read() in a
        loop to pull the VLM's decode steps as they are produced instead of waiting for a finished
        VLMDecodedResults.
    
        Inherit and implement read() and truncated(). What a producer passed to OmniStreamerBase.write()
        is what read() returns, with the same keys and in the same order. In streaming mode,
        OmniPipeline passes one bridge object implementing both interfaces to the VLM as a sink and to
        the talker as a source.
    
        read() -> dict | None:
            Take the next VLM step, blocking until one arrives or the stream ends. Return None once the
            write end has called end() and every queued step has been read; None is final. Must not
            block forever on a VLM that stopped early, was cancelled or raised: end() or abandon() is
            always called on the write end and must release the reader.
    
        truncated() -> bool:
            Whether the producer called abandon() instead of end(). Only meaningful once read() has
            returned None.
    
        This is a preview API and is subject to change.
    """
    def __init__(self) -> None:
        ...
    def read(self) -> dict | None:
        """
        Take the next VLM step, blocking until one arrives or the stream ends. None once the stream ended.
        """
    def truncated(self) -> bool:
        """
        Whether the producer called abandon() instead of end(). Meaningful once read() returned None.
        """
class Parser:
    def __init__(self) -> None:
        ...
    def parse(self, message: dict) -> None:
        """
        Parse is called with the full text. Returns a dict with parsed content.
        """
class PerfMetrics:
    """
    
        Holds performance metrics for each generate call.
    
        PerfMetrics holds the following metrics with mean and standard deviations:
        - Time To the First Token (TTFT), ms
        - Time per Output Token (TPOT), ms/token
        - Inference time per Output Token (IPOT), ms/token
        - Generate total duration, ms
        - Inference duration, ms
        - Tokenization duration, ms
        - Detokenization duration, ms
        - Chat template application duration, ms
        - Throughput, tokens/s
    
        Additional metrics include:
        - Load time, ms
        - Number of generated tokens
        - Number of tokens in the input prompt
        - Number of input tokens reused from the prefix cache
        - Time to initialize grammar compiler for each backend, ms
        - Time to compile grammar, ms
    
        Preferable way to access metrics is via getter methods. Getter methods calculate mean and std values from raw_metrics and return pairs.
        If mean and std were already calculated, getters return cached values.
    
        :param get_load_time: Returns the load time in milliseconds.
        :type get_load_time: float
    
        :param get_num_generated_tokens: Returns the number of generated tokens.
        :type get_num_generated_tokens: int
    
        :param get_num_input_tokens: Returns the number of tokens in the input prompt.
        :type get_num_input_tokens: int
    
        :param get_num_prefix_cache_hit_tokens: Returns the number of input tokens reused from the prefix cache.
        :type get_num_prefix_cache_hit_tokens: int
    
        :param get_ttft: Returns the mean and standard deviation of TTFT in milliseconds.
        :type get_ttft: MeanStdPair
    
        :param get_tpot: Returns the mean and standard deviation of TPOT in milliseconds.
        :type get_tpot: MeanStdPair
    
        :param get_ipot: Returns the mean and standard deviation of IPOT in milliseconds.
        :type get_ipot: MeanStdPair
    
        :param get_throughput: Returns the mean and standard deviation of throughput in tokens per second.
        :type get_throughput: MeanStdPair
    
        :param get_inference_duration: Returns the mean and standard deviation of the time spent on model inference during generate call in milliseconds.
        :type get_inference_duration: MeanStdPair
    
        :param get_generate_duration: Returns the mean and standard deviation of generate durations in milliseconds.
        :type get_generate_duration: MeanStdPair
    
        :param get_tokenization_duration: Returns the mean and standard deviation of tokenization durations in milliseconds.
        :type get_tokenization_duration: MeanStdPair
    
        :param get_detokenization_duration: Returns the mean and standard deviation of detokenization durations in milliseconds.
        :type get_detokenization_duration: MeanStdPair
    
        :param get_chat_template_duration: Returns the mean and standard deviation of chat template application durations in milliseconds.
        :type get_chat_template_duration: MeanStdPair
    
        :param get_grammar_compiler_init_times: Returns a map with the time to initialize the grammar compiler for each backend in milliseconds.
        :type get_grammar_compiler_init_times: dict[str, float]
    
        :param get_grammar_compile_time: Returns the mean, standard deviation, min, and max of grammar compile times in milliseconds.
        :type get_grammar_compile_time: SummaryStats
    
        :param get_sampling_duration: Returns the mean and standard deviation of time spent in the sampler per sampling step in milliseconds.
        :type get_sampling_duration: MeanStdPair
    
        :param raw_metrics: A structure of RawPerfMetrics type that holds raw metrics.
        :type raw_metrics: RawPerfMetrics
    """
    def __add__(self, metrics: PerfMetrics) -> PerfMetrics:
        ...
    def __iadd__(self, right: PerfMetrics) -> PerfMetrics:
        ...
    def __init__(self) -> None:
        ...
    def get_chat_template_duration(self) -> MeanStdPair:
        ...
    def get_detokenization_duration(self) -> MeanStdPair:
        ...
    def get_generate_duration(self) -> MeanStdPair:
        ...
    def get_grammar_compile_time(self) -> SummaryStats:
        ...
    def get_grammar_compiler_init_times(self) -> dict[str, float]:
        ...
    def get_inference_duration(self) -> MeanStdPair:
        ...
    def get_ipot(self) -> MeanStdPair:
        ...
    def get_load_time(self) -> float:
        ...
    def get_num_generated_tokens(self) -> int:
        ...
    def get_num_input_tokens(self) -> int:
        ...
    def get_num_prefix_cache_hit_tokens(self) -> int:
        ...
    def get_sampling_duration(self) -> MeanStdPair:
        ...
    def get_throughput(self) -> MeanStdPair:
        ...
    def get_tokenization_duration(self) -> MeanStdPair:
        ...
    def get_tpot(self) -> MeanStdPair:
        ...
    def get_ttft(self) -> MeanStdPair:
        ...
    @property
    def raw_metrics(self) -> RawPerfMetrics:
        ...
class Phi4ReasoningIncrementalParser(IncrementalParser):
    def __init__(self) -> None:
        ...
class Phi4ReasoningParser(ReasoningParser):
    def __init__(self) -> None:
        ...
class PipelineMetrics:
    """
    
        Contains general pipeline metrics, either aggregated throughout the lifetime of the generation pipeline
        or measured at the previous generation step.
    
        :param requests: Number of requests to be processed by the pipeline.
        :type requests: int
    
        :param scheduled_requests:  Number of requests that were scheduled for processing at the previous step of the pipeline.
        :type scheduled_requests: int
    
        :param cache_usage: Maximum cache usage percentage across registered cache types in the last generation step.
        :type cache_usage: float
    
        :param max_cache_usage: Maximum cache usage percentage observed during the lifetime of the pipeline.
        :type max_cache_usage: float
    
        :param avg_cache_usage: Running average of cache usage percentage during the lifetime of the pipeline, with max window size of 1000 steps.
        :type avg_cache_usage: float
    
        :param cache_size_in_bytes: Total allocated cache size in bytes across registered cache types, based on the total number of cache blocks.
          This value represents reserved/allocated memory for the cache and does not
          distinguish between used and unused portions in dynamic cache configurations.
        :type cache_size_in_bytes: int
    """
    def __init__(self) -> None:
        ...
    @property
    def avg_cache_usage(self) -> float:
        ...
    @property
    def cache_size_in_bytes(self) -> int:
        ...
    @property
    def cache_usage(self) -> float:
        ...
    @property
    def kv_cache_size_in_bytes(self) -> int:
        ...
    @property
    def la_peak_pool_blocks(self) -> int:
        ...
    @property
    def max_cache_usage(self) -> float:
        ...
    @property
    def requests(self) -> int:
        ...
    @property
    def scheduled_requests(self) -> int:
        ...
class Qwen2_5_VLForConditionalGeneration:
    """
    Qwen2_5_VLForConditionalGeneration class.
    """
    class Config:
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def hidden_size(self) -> int:
            ...
        @hidden_size.setter
        def hidden_size(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
        Model root directory
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
        Device on which inference will be done
        """
    def compile(self, device: str, **kwargs) -> None:
        ...
    def get_config(self) -> Qwen2_5_VLForConditionalGeneration.Config:
        ...
    def get_encoder_attention_mask(self) -> openvino._pyopenvino.Tensor:
        ...
    def infer(self, pos_prompt: str, neg_prompt: str, do_classifier_free_guidance: bool, max_sequence_length: typing.SupportsInt) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, max_sequence_length: typing.SupportsInt) -> Qwen2_5_VLForConditionalGeneration:
        ...
class Qwen3TextEncoder:
    """
    Qwen3TextEncoder class.
    """
    class Config:
        """
        This class is used for storing Qwen3TextEncoder config.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def hidden_size(self) -> int:
            ...
        @hidden_size.setter
        def hidden_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def hidden_states_layers(self) -> list[int]:
            ...
        @hidden_states_layers.setter
        def hidden_states_layers(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
            ...
        @property
        def num_hidden_layers(self) -> int:
            ...
        @num_hidden_layers.setter
        def num_hidden_layers(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    Qwen3TextEncoder class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    Qwen3TextEncoder class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: Qwen3TextEncoder) -> None:
        """
        Qwen3TextEncoder model
                    Qwen3TextEncoder class
                    model (Qwen3TextEncoder): Qwen3TextEncoder model
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_config(self) -> Qwen3TextEncoder.Config:
        ...
    def infer(self, pos_prompt: str, neg_prompt: str, do_classifier_free_guidance: bool, max_sequence_length: typing.SupportsInt) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, max_sequence_length: typing.SupportsInt) -> Qwen3TextEncoder:
        ...
class Qwen3VLForConditionalGeneration:
    """
    Qwen3VLForConditionalGeneration class.
    """
    class Config:
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def hidden_size(self) -> int:
            ...
        @hidden_size.setter
        def hidden_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def image_token_id(self) -> int:
            ...
        @image_token_id.setter
        def image_token_id(self, arg0: typing.SupportsInt) -> None:
            ...
    class VisionConfig:
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def hidden_size(self) -> int:
            ...
        @hidden_size.setter
        def hidden_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def num_deepstack_layers(self) -> int:
            ...
        @num_deepstack_layers.setter
        def num_deepstack_layers(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def num_heads(self) -> int:
            ...
        @num_heads.setter
        def num_heads(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def num_position_embeddings(self) -> int:
            ...
        @num_position_embeddings.setter
        def num_position_embeddings(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def patch_size(self) -> int:
            ...
        @patch_size.setter
        def patch_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def spatial_merge_size(self) -> int:
            ...
        @spatial_merge_size.setter
        def spatial_merge_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def temporal_patch_size(self) -> int:
            ...
        @temporal_patch_size.setter
        def temporal_patch_size(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
        Model root directory
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, vision_encoder_path: os.PathLike | str | bytes, text_encoder_i2i_path: os.PathLike | str | bytes) -> None:
        """
        Image conditioned language model directory
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
        Device on which inference will be done
        """
    def compile(self, device: str, **kwargs) -> None:
        ...
    def get_config(self) -> Qwen3VLForConditionalGeneration.Config:
        ...
    def get_image_pad_mask(self) -> openvino._pyopenvino.Tensor:
        ...
    def get_vision_config(self) -> Qwen3VLForConditionalGeneration.VisionConfig:
        ...
    def has_vision_tower(self) -> bool:
        ...
    @typing.overload
    def infer(self, prompt: str, max_sequence_length: typing.SupportsInt) -> openvino._pyopenvino.Tensor:
        ...
    @typing.overload
    def infer(self, prompt: str, condition_image: openvino._pyopenvino.Tensor, max_sequence_length: typing.SupportsInt, run_vision_tower: bool = True) -> openvino._pyopenvino.Tensor:
        """
        Set run_vision_tower=False only after infer() has encoded the same condition image.
        """
    @typing.overload
    def infer(self, prompt: str, condition_image: collections.abc.Sequence[openvino._pyopenvino.Tensor], max_sequence_length: typing.SupportsInt, run_vision_tower: bool = True) -> openvino._pyopenvino.Tensor:
        """
        Set run_vision_tower=False only after infer() has encoded the same condition images.
        """
class QwenImage21Transformer2DModel:
    """
    QwenImage21Transformer2DModel class.
    """
    class Config:
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def attention_head_dim(self) -> int:
            ...
        @attention_head_dim.setter
        def attention_head_dim(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def axes_dims_rope(self) -> list[int]:
            ...
        @axes_dims_rope.setter
        def axes_dims_rope(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
            ...
        @property
        def context_in_dim(self) -> int:
            ...
        @context_in_dim.setter
        def context_in_dim(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def num_layers(self) -> int:
            ...
        @num_layers.setter
        def num_layers(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def out_channels(self) -> int:
            ...
        @out_channels.setter
        def out_channels(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
        Model root directory
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
        Device on which inference will be done
        """
    def clone(self) -> QwenImage21Transformer2DModel:
        """
        Creates an instance with its own infer request, and so its own prefix KV cache, on the same compiled model, e.g. for the unconditional pass of classifier-free guidance.
        """
    def compile(self, device: str, **kwargs) -> None:
        ...
    def get_config(self) -> QwenImage21Transformer2DModel.Config:
        ...
    def has_prefix_cache(self) -> bool:
        """
        Whether the graph keeps the prefix keys/values in its state. Models exported before the prefix KV cache have no state and always process the whole joint sequence.
        """
    def infer(self, latent: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def reset_prefix_cache(self) -> None:
        """
        Empties the prefix KV cache, keeping the rest of the state (e.g. LoRA).
        """
    def set_hidden_states(self, tensor_name: str, tensor: openvino._pyopenvino.Tensor) -> None:
        ...
class QwenImageTransformer2DModel:
    """
    QwenImageTransformer2DModel class.
    """
    class Config:
        guidance_embeds: bool
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def default_sample_size(self) -> int:
            ...
        @default_sample_size.setter
        def default_sample_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
        Model root directory
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
        Device on which inference will be done
        """
    def compile(self, device: str, **kwargs) -> None:
        ...
    def get_config(self) -> QwenImageTransformer2DModel.Config:
        ...
    def infer(self, latent: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, tokenizer_model_max_length: typing.SupportsInt) -> QwenImageTransformer2DModel:
        ...
    def set_hidden_states(self, tensor_name: str, tensor: openvino._pyopenvino.Tensor) -> None:
        ...
class RawImageGenerationPerfMetrics:
    """
    
        Structure with raw performance metrics for each generation before any statistics are calculated.
    
        :param unet_inference_durations: Durations for each unet inference in microseconds.
        :type unet_inference_durations: list[float]
    
        :param transformer_inference_durations: Durations for each transformer inference in microseconds.
        :type transformer_inference_durations: list[float]
    
        :param iteration_durations: Durations for each step iteration in microseconds.
        :type iteration_durations: list[float]
    """
    def __init__(self) -> None:
        ...
    @property
    def iteration_durations(self) -> list[float]:
        ...
    @property
    def transformer_inference_durations(self) -> list[float]:
        ...
    @property
    def unet_inference_durations(self) -> list[float]:
        ...
class RawPerfMetrics:
    """
    
        Structure with raw performance metrics for each generation before any statistics are calculated.
    
        :param generate_durations: Durations for each generate call in microseconds.
        :type generate_durations: list[float]
    
        :param tokenization_durations: Durations for the tokenization process in microseconds.
        :type tokenization_durations: list[float]
    
        :param detokenization_durations: Durations for the detokenization process in microseconds.
        :type detokenization_durations: list[float]
    
        :param chat_template_durations: Durations for the chat template application in microseconds.
        :type chat_template_durations: list[float]
    
        :param m_times_to_first_token: Times to the first token for each call in microseconds.
        :type m_times_to_first_token: list[float]
    
        :param m_new_token_times: Timestamps of generation every token or batch of tokens in microseconds.
        :type m_new_token_times: list[double]
    
        :param token_infer_durations : Inference time for each token in microseconds.
        :type token_infer_durations: list[float]
    
        :param m_batch_sizes: Batch sizes for each generate call.
        :type m_batch_sizes: list[int]
    
        :param m_durations: Total durations for each generate call in microseconds.
        :type m_durations: list[float]
    
        :param inference_durations : Total inference duration for each generate call in microseconds.
        :type inference_durations: list[float]
    
        :param grammar_compile_times: Time to compile the grammar in microseconds.
        :type grammar_compile_times: list[float]
    
        :param sampling_durations: Time spent in the sampler per sampling step in microseconds. One entry per sampler.sample() call.
        :type sampling_durations: list[float]
    """
    def __init__(self) -> None:
        ...
    @property
    def chat_template_durations(self) -> list[float]:
        ...
    @property
    def detokenization_durations(self) -> list[float]:
        ...
    @property
    def generate_durations(self) -> list[float]:
        ...
    @property
    def grammar_compile_times(self) -> list[float]:
        ...
    @property
    def inference_durations(self) -> list[float]:
        ...
    @property
    def m_batch_sizes(self) -> list[int]:
        ...
    @property
    def m_durations(self) -> list[float]:
        ...
    @property
    def m_new_token_times(self) -> list[float]:
        ...
    @property
    def m_times_to_first_token(self) -> list[float]:
        ...
    @property
    def sampling_durations(self) -> list[float]:
        ...
    @property
    def token_infer_durations(self) -> list[float]:
        ...
    @property
    def tokenization_durations(self) -> list[float]:
        ...
class ReasoningConfig:
    """
    
        Structure to configure the reasoning (thinking) budget.
    
        The budget counts every token generated by the model from the start of generation,
        NOT from the moment a reasoning-opening tag is detected: models exist that reason
        without emitting the opening tag (abliterated weights), and a prefilled closed
        reasoning block in the prompt does not stop such models from rambling. Counting
        from the start keeps the budget effective in all these cases.
    
        Semantics:
         - While the count of generated tokens is below `budget`, generation is untouched.
         - If the model emits `end_token_id` on its own (reasoning closed naturally),
           the transformer deactivates itself and never intervenes again.
         - When the count reaches `budget` and `end_token_id` has not been generated,
           all logits are suppressed except `end_token_id`: the reasoning section is
           force-closed and the model continues generating the visible answer normally.
    
        Parameters:
        budget:        maximum number of generated tokens allowed before the reasoning
                       section is force-closed. Must be > 0 and <= max_new_tokens.
        end_token_id:  token id that closes the reasoning section (e.g. the id of the
                       closing think tag). Must be >= 0.
    
        Example:
            config = ov_genai.GenerationConfig(max_new_tokens=8192)
            config.reasoning_config = ov_genai.ReasoningConfig(budget=4096, end_token_id=151658)
        
    """
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: ReasoningConfig) -> bool:
        ...
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, budget: typing.SupportsInt, end_token_id: typing.SupportsInt) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def budget(self) -> int:
        ...
    @budget.setter
    def budget(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def end_token_id(self) -> int:
        ...
    @end_token_id.setter
    def end_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
class ReasoningIncrementalParser(IncrementalParser):
    def __init__(self, expect_open_tag: bool = True, keep_original_content: bool = True, open_tag: str = '<think>', close_tag: str = '</think>') -> None:
        ...
class ReasoningParser(Parser):
    def __init__(self, expect_open_tag: bool = True, keep_original_content: bool = True, open_tag: str = '<think>', close_tag: str = '</think>') -> None:
        ...
class SD3Transformer2DModel:
    """
    SD3Transformer2DModel class.
    """
    class Config:
        """
        This class is used for storing SD3Transformer2DModel config.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def joint_attention_dim(self) -> int:
            ...
        @joint_attention_dim.setter
        def joint_attention_dim(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def patch_size(self) -> int:
            ...
        @patch_size.setter
        def patch_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def sample_size(self) -> int:
            ...
        @sample_size.setter
        def sample_size(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    SD3Transformer2DModel class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    SD3Transformer2DModel class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: SD3Transformer2DModel) -> None:
        """
        SD3Transformer2DModel model
                    SD3Transformer2DModel class
                    model (SD3Transformer2DModel): SD3Transformer2DModel model
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: SD3Transformer2DModel.Config, vae_scale_factor: typing.SupportsInt) -> None:
        """
                    SD3Transformer2DModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (SD3Transformer2DModel.Config): SD3Transformer2DModel configuration.
                    vae_scale_factor (int): VAE scale factor.
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: SD3Transformer2DModel.Config, vae_scale_factor: typing.SupportsInt, device: str, **kwargs) -> None:
        """
                    SD3Transformer2DModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (SD3Transformer2DModel.Config): SD3Transformer2DModel configuration.
                    vae_scale_factor (int): VAE scale factor.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_config(self) -> SD3Transformer2DModel.Config:
        ...
    def infer(self, latent: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, tokenizer_model_max_length: typing.SupportsInt) -> SD3Transformer2DModel:
        ...
    def set_hidden_states(self, tensor_name: str, encoder_hidden_states: openvino._pyopenvino.Tensor) -> None:
        ...
class SDPerModelsPerfMetrics(SDPerfMetrics):
    """
    
        Holds performance metrics for each generate call.
    
        :param main_model_metrics: performance metrics for main model
        :type main_model_metrics: SDPerfMetrics
    
        :param draft_model_metrics: performance metrics for draft model; for a DFlash draft, the backbone forward of each draft step
                                    with the rows it ran, context rows included, as its batch size
        :type draft_model_metrics: SDPerfMetrics
    
        :param draft_step_metrics: wall-clock metrics of complete draft steps, from the draft's step until its candidates
                                   are submitted for target validation; filled by the Continuous Batching backend only
        :type draft_step_metrics: SDPerfMetrics
    
        :param draft_markov_head_metrics: Markov head inferences of each draft step of a DFlash draft with a Markov head
        :type draft_markov_head_metrics: SDPerfMetrics
    
        :param draft_sampling_metrics: candidate sampling of each draft step of a DFlash draft: its draft sampler calls and
                                       its walk of the candidate lattice
        :type draft_sampling_metrics: SDPerfMetrics
    
        :param get_num_accepted_tokens: total number of tokens, which was generated by draft model and accepted by main model
        :type get_num_accepted_tokens: int
    
        :param get_num_draft_tokens: total number of draft candidate tokens offered for validation
        :type get_num_draft_tokens: int
    
        :param get_num_draft_processed_tokens: total draft-model execution work in generated/processed tokens
        :type get_num_draft_processed_tokens: int
    
        :param get_num_rejected_tokens: total number of draft candidate tokens rejected by main model
        :type get_num_rejected_tokens: int
    
        :param get_draft_acceptance_rate: accepted draft candidate tokens divided by draft candidate tokens
        :type get_draft_acceptance_rate: float
    
        :param get_draft_processed_to_candidate_ratio: draft-model execution tokens divided by draft candidate tokens
        :type get_draft_processed_to_candidate_ratio: float
    
        :param get_draft_to_main_inference_duration_ratio: draft-model inference duration, with the Markov head of a DFlash draft, divided by main-model inference duration
        :type get_draft_to_main_inference_duration_ratio: float
    """
    def __add__(self, metrics: SDPerModelsPerfMetrics) -> SDPerModelsPerfMetrics:
        ...
    def __iadd__(self, right: SDPerModelsPerfMetrics) -> SDPerModelsPerfMetrics:
        ...
    def get_draft_acceptance_rate(self) -> float:
        ...
    def get_draft_processed_to_candidate_ratio(self) -> float:
        ...
    def get_draft_to_main_inference_duration_ratio(self) -> float:
        ...
    def get_num_accepted_tokens(self) -> int:
        ...
    def get_num_draft_processed_tokens(self) -> int:
        ...
    def get_num_draft_tokens(self) -> int:
        ...
    def get_num_rejected_tokens(self) -> int:
        ...
    @property
    def draft_markov_head_metrics(self) -> SDPerfMetrics:
        ...
    @property
    def draft_model_metrics(self) -> SDPerfMetrics:
        ...
    @property
    def draft_sampling_metrics(self) -> SDPerfMetrics:
        ...
    @property
    def draft_step_metrics(self) -> SDPerfMetrics:
        ...
    @property
    def main_model_metrics(self) -> SDPerfMetrics:
        ...
class SDPerfMetrics(ExtendedPerfMetrics):
    """
    
        Holds performance metrics for draft and main models of SpeculativeDecoding Pipeline.
    
        SDPerfMetrics holds fields with mean and standard deviations for the all PerfMetrics fields and following metrics:
        - Time to the Second Token (TTFT), ms
        - avg_latency, ms/inference
    
        Preferable way to access values is via get functions. Getters calculate mean and std values from raw_metrics and return pairs.
        If mean and std were already calculated, getters return cached values.
    
        :param get_ttst: Returns the mean and standard deviation of TTST in milliseconds.
                         The second token is presented separately as for some plugins this can be expected to take longer than next tokens.
                         In case of GPU plugin: Async compilation of some opt kernels can be completed after second token.
                         Also, additional memory manipulation can happen at second token time.
        :type get_ttst: MeanStdPair
    
        :param get_latency: Returns the mean and standard deviation of the latency from the third token in milliseconds per inference,
                            which includes also prev and post processing. First and second token time is presented separately as ttft and ttst.
        :type get_latency: MeanStdPair
    
        Additional points:
          - TPOT is calculated from the third token. The reasons for this, please, see in the description for avg_latency.
          - `total number of iterations` of the model can be taken from raw performance metrics raw_metrics.m_durations.size().
    """
    def __add__(self, metrics: SDPerfMetrics) -> SDPerfMetrics:
        ...
    def __iadd__(self, right: SDPerfMetrics) -> SDPerfMetrics:
        ...
    def get_latency(self) -> MeanStdPair:
        ...
    def get_ttst(self) -> MeanStdPair:
        ...
class Scheduler:
    """
    Scheduler for image generation pipelines.
    """
    class Type:
        """
        Members:
        
          AUTO
        
          LCM
        
          DDIM
        
          EULER_DISCRETE
        
          FLOW_MATCH_EULER_DISCRETE
        
          PNDM
        
          EULER_ANCESTRAL_DISCRETE
        
          LMS_DISCRETE
        """
        AUTO: typing.ClassVar[Scheduler.Type]  # value = <Type.AUTO: 0>
        DDIM: typing.ClassVar[Scheduler.Type]  # value = <Type.DDIM: 2>
        EULER_ANCESTRAL_DISCRETE: typing.ClassVar[Scheduler.Type]  # value = <Type.EULER_ANCESTRAL_DISCRETE: 6>
        EULER_DISCRETE: typing.ClassVar[Scheduler.Type]  # value = <Type.EULER_DISCRETE: 3>
        FLOW_MATCH_EULER_DISCRETE: typing.ClassVar[Scheduler.Type]  # value = <Type.FLOW_MATCH_EULER_DISCRETE: 4>
        LCM: typing.ClassVar[Scheduler.Type]  # value = <Type.LCM: 1>
        LMS_DISCRETE: typing.ClassVar[Scheduler.Type]  # value = <Type.DDIM: 2>
        PNDM: typing.ClassVar[Scheduler.Type]  # value = <Type.PNDM: 5>
        __members__: typing.ClassVar[dict[str, Scheduler.Type]]  # value = {'AUTO': <Type.AUTO: 0>, 'LCM': <Type.LCM: 1>, 'DDIM': <Type.DDIM: 2>, 'EULER_DISCRETE': <Type.EULER_DISCRETE: 3>, 'FLOW_MATCH_EULER_DISCRETE': <Type.FLOW_MATCH_EULER_DISCRETE: 4>, 'PNDM': <Type.PNDM: 5>, 'EULER_ANCESTRAL_DISCRETE': <Type.EULER_ANCESTRAL_DISCRETE: 6>, 'LMS_DISCRETE': <Type.DDIM: 2>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    @staticmethod
    def from_config(scheduler_config_path: os.PathLike | str | bytes, scheduler_type: Scheduler.Type = ...) -> Scheduler:
        ...
class SchedulerConfig:
    """
    
        SchedulerConfig to construct ContinuousBatchingPipeline
    
        Parameters:
        max_num_batched_tokens:     a maximum number of tokens to batch (in contrast to max_batch_size which combines
            independent sequences, we consider total amount of tokens in a batch).
        num_kv_blocks:              total number of KV blocks available to scheduler logic.
        cache_size:                 total size of cache in GB.
        num_linear_attention_blocks: total number of linear attention blocks available to scheduler logic. 
                                    Only applicable for models with linear attention cache inputs.
        cache_interval_multiplier:  optional multiplier used to derive the linear-attention checkpoint interval for prefix caching.
                                    The internal interval is KV cache block size * cache_interval_multiplier.
                                    When unset, the multiplier is derived adaptively from the model's linear-attention
                                    state size so one checkpoint costs roughly one KV block (>= the default of 8); this
                                    prevents the recurrent-state cache of large hybrid SSM models from exhausting the
                                    cache budget on long prompts. Larger values reduce memory at the cost of coarser
                                    prefix-cache reuse.
                                    For models without linear attention cache inputs, this parameter is ignored.
                                    0 is valid only when prefix caching is disabled.
        dynamic_split_fuse:         whether to split prompt / generate to different scheduling phases.
    
        vLLM-like settings:
        max_num_seqs:               max number of scheduled sequences (you can think of it as "max batch size").
        enable_prefix_caching:      Enable caching of KV-blocks.
            When turned on all previously calculated KV-caches are kept in memory for future usages.
            KV-caches can be overridden if KV-cache limit is reached, but blocks are not released.
            This results in more RAM usage, maximum RAM usage is determined by cache_size or num_kv_blocks parameters.
            When turned off only KV-cache required for batch calculation is kept in memory and
            when a sequence has finished generation its cache is released.
        use_cache_eviction:         Whether to use cache eviction during generation.
        cache_eviction_config       Cache eviction configuration struct.
        use_sparse_attention        Whether to use sparse attention during prefill.
        sparse_attention_config     Sparse attention configuration struct.
    """
    cache_eviction_config: CacheEvictionConfig
    dynamic_split_fuse: bool
    enable_prefix_caching: bool
    sparse_attention_config: SparseAttentionConfig
    use_cache_eviction: bool
    use_sparse_attention: bool
    def __init__(self) -> None:
        ...
    def to_string(self) -> str:
        ...
    @property
    def cache_interval_multiplier(self) -> int | None:
        ...
    @cache_interval_multiplier.setter
    def cache_interval_multiplier(self, arg0: typing.SupportsInt | None) -> None:
        ...
    @property
    def cache_size(self) -> int:
        ...
    @cache_size.setter
    def cache_size(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def max_num_batched_tokens(self) -> int:
        ...
    @max_num_batched_tokens.setter
    def max_num_batched_tokens(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def max_num_seqs(self) -> int:
        ...
    @max_num_seqs.setter
    def max_num_seqs(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_kv_blocks(self) -> int:
        ...
    @num_kv_blocks.setter
    def num_kv_blocks(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_linear_attention_blocks(self) -> int:
        ...
    @num_linear_attention_blocks.setter
    def num_linear_attention_blocks(self, arg0: typing.SupportsInt) -> None:
        ...
class SparseAttentionConfig:
    """
    
        Configuration struct for the sparse attention functionality.
        :param mode: Sparse attention mode to be applied.
        :type mode: openvino_genai.SparseAttentionMode
    
        :param num_last_dense_tokens_in_prefill: TRISHAPE and XATTENTION modes - Number of tokens from the end of the prompt
           for which full attention across previous KV cache contents will be computed. In contrast, for the rest of the tokens
           in the prompt only the sparse attention will be computed according to the selected algorithm.
           TRISHAPE: Due to the block-wise nature of continuous batching cache management, the actual number of prompt tokens
           for which the dense attention will be computed may be up to block-size larger than this value (depending on the
           prompt length and block size).
           XATTENTION: Same as above applies, but the dense attention may overspill up to a subsequence chunk (i.e. multiple
           blocks)
        :type num_last_dense_tokens_in_prefill: int
    
        :param num_retained_start_tokens_in_cache: TRISHAPE mode only - The number of tokens in the beginning of the cache
         (least recent) to be retained when applying sparse attention. Must be a multiple of block size.
        :type num_retained_start_tokens_in_cache: int
    
        :param num_retained_recent_tokens_in_cache: TRISHAPE mode only - The number of most recent tokens in cache to be retained when
          applying sparse attention. Must be a multiple of block size.
        :param num_retained_recent_tokens_in_cache: int
    
        :param xattention_threshold: XATTENTION mode only - Cumulative importance score threshold to be compared against when
          determining blocks to exclude from the attention calculations in the block-sparse approach. Only the attention matrix
          blocks with highest importance score sum not exceeding this threshold will be taking part in the computations. The lower
          the threshold, the less computation will the main attention operation will take, and vice versa, with the corresponding
          potential impact on generation accuracy.
        :type xattention_threshold: float
    
        :param xattention_block_size: XATTENTION mode only - Block granularity, in tokens, with which the block-sparse attention
          calculation will be applied.
        :type xattention_block_size: int
    
        :param xattention_stride: XATTENTION mode only - The stride of antidiagonal sampling employed to calculate the importance
         scores of each `xattention_block_size`-sized block of the attention matrix before the actual attention calculation takes
         place.  Directly influences the overhead portion of the importance score computations - if full (dense) attention takes
         M time to be calculated, then the importance score calculation would be taking `M / xattention_stride` time as overhead.
        :type xattention_stride: int
    """
    mode: SparseAttentionMode
    def __init__(self, mode: SparseAttentionMode = ..., num_last_dense_tokens_in_prefill: typing.SupportsInt = 100, num_retained_start_tokens_in_cache: typing.SupportsInt = 128, num_retained_recent_tokens_in_cache: typing.SupportsInt = 1920, xattention_threshold: typing.SupportsFloat = 0.8, xattention_block_size: typing.SupportsInt = 64, xattention_stride: typing.SupportsInt = 8) -> None:
        ...
    def to_string(self) -> str:
        ...
    @property
    def num_last_dense_tokens_in_prefill(self) -> int:
        ...
    @num_last_dense_tokens_in_prefill.setter
    def num_last_dense_tokens_in_prefill(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_retained_recent_tokens_in_cache(self) -> int:
        ...
    @num_retained_recent_tokens_in_cache.setter
    def num_retained_recent_tokens_in_cache(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_retained_start_tokens_in_cache(self) -> int:
        ...
    @num_retained_start_tokens_in_cache.setter
    def num_retained_start_tokens_in_cache(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def xattention_block_size(self) -> int:
        ...
    @xattention_block_size.setter
    def xattention_block_size(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def xattention_stride(self) -> int:
        ...
    @xattention_stride.setter
    def xattention_stride(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def xattention_threshold(self) -> float:
        ...
    @xattention_threshold.setter
    def xattention_threshold(self, arg0: typing.SupportsFloat) -> None:
        ...
class SparseAttentionMode:
    """
    Represents the mode of sparse attention applied during generation.
                                   :param SparseAttentionMode.TRISHAPE: Sparse attention will be applied to prefill stage only, with a configurable number of start and recent cache tokens to be retained. A number of prefill tokens in the end of the prompt can be configured to have dense attention applied to them instead, to retain generation accuracy.
                                   :param SparseAttentionMode.XATTENTION: Following https://arxiv.org/pdf/2503.16428, introduces importance score threshold-based block sparsity into the prefill stage.  Computing importance scores introduces an overhead, but the total inference time is expected to be reduced even more.
    
    
    Members:
    
      TRISHAPE
    
      XATTENTION
    """
    TRISHAPE: typing.ClassVar[SparseAttentionMode]  # value = <SparseAttentionMode.TRISHAPE: 0>
    XATTENTION: typing.ClassVar[SparseAttentionMode]  # value = <SparseAttentionMode.XATTENTION: 1>
    __members__: typing.ClassVar[dict[str, SparseAttentionMode]]  # value = {'TRISHAPE': <SparseAttentionMode.TRISHAPE: 0>, 'XATTENTION': <SparseAttentionMode.XATTENTION: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SpeechGenerationConfig(GenerationConfig):
    """
    
        SpeechGenerationConfig
    
        Speech-generation specific parameters:
        :param minlenratio: minimum ratio of output length to input text length; prevents output that's too short.
        :type minlenratio: float
    
        :param maxlenratio: maximum ratio of output length to input text length; prevents excessively long outputs.
        :type maxlenratio: float
    
        :param threshold: probability threshold for stopping decoding; when output probability exceeds above this, generation will stop.
        :type threshold: float
    
        Shared parameters:
        :param language: language selector used by speech backends.
                         Empty string delegates to backend default handling:
                         - Kokoro uses "en-us".
                         - Qwen3-TTS resolves to "auto".
        :type language: str
    
        Kokoro-specific parameters:
        :param speed: speech speed multiplier.
        :type speed: float
    
        :param max_phoneme_length: maximum phoneme chunk length for Kokoro preprocessing.
        :type max_phoneme_length: int
    
        :param phonemize_fallback_model_dir: Optional OpenVINO fallback phonemizer model directory.
                                             This applies only to fallback during phonemize / G2P
                                             (graphemes to phonemes), before acoustic model inference.
                                             If set, this OpenVINO G2P fallback is used.
                                             If unset (None), espeak-ng G2P fallback is used.
                                             For kwargs-based APIs (`SpeechGenerationConfig(**kwargs)`,
                                             `update_generation_config(**kwargs)`, and pipeline kwargs),
                                             omit this key instead of passing None because kwargs-to-AnyMap
                                             conversion rejects None values.
        :type phonemize_fallback_model_dir: str | None
    
        Qwen3-TTS-specific parameters:
        :param speaker: predefined speaker name for Qwen3 CustomVoice variants.
        :type speaker: str
    
        :param instruct: optional instruction text that controls speaking style.
        :type instruct: str
    
        :param non_streaming_mode: Qwen3 prompt assembly mode.
                                   ``True`` means non-streaming prompt assembly.
                                   ``False`` means streaming-style prompt assembly.
        :type non_streaming_mode: bool
    
        :param subtalker_dosample: whether to sample residual code groups with Qwen3 subtalker.
        :type subtalker_dosample: bool
    
        :param subtalker_top_k: top-k parameter for Qwen3 subtalker sampling.
        :type subtalker_top_k: int
    
        :param subtalker_top_p: top-p parameter for Qwen3 subtalker sampling.
        :type subtalker_top_p: float
    
        :param subtalker_temperature: temperature parameter for Qwen3 subtalker sampling.
        :type subtalker_temperature: float
    
        Qwen3 Base voice-clone over ``generate``:
        :param ref_text: reference transcript for ICL mode.
        :type ref_text: str
    
        :param ref_audio: reference audio waveform tensor used to internally derive Qwen3 Base clone artifacts.
                               Expected shape: [T], [1, T], or [1, 1, T].
                               Expected dtype: float32.
                               Expected sample rate: 24000 Hz.
                               OV GenAI does not decode audio files or resample this tensor.
        :type ref_audio: openvino.Tensor
    
        :param ref_codec_ids: reference codec ids tensor for ICL mode, shape [T, G] or [1, T, G].
        :type ref_codec_ids: openvino.Tensor
    
    """
    instruct: str
    language: str
    non_streaming_mode: bool
    ref_audio: openvino._pyopenvino.Tensor
    ref_codec_ids: openvino._pyopenvino.Tensor
    ref_text: str
    speaker: str
    subtalker_dosample: bool
    @typing.overload
    def __init__(self, json_path: os.PathLike | str | bytes) -> None:
        """
        path where generation_config.json is stored
        """
    @typing.overload
    def __init__(self, **kwargs) -> None:
        ...
    def update_generation_config(self, **kwargs) -> None:
        ...
    @property
    def max_phoneme_length(self) -> int:
        ...
    @max_phoneme_length.setter
    def max_phoneme_length(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def maxlenratio(self) -> float:
        ...
    @maxlenratio.setter
    def maxlenratio(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def minlenratio(self) -> float:
        ...
    @minlenratio.setter
    def minlenratio(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def phonemize_fallback_model_dir(self) -> pathlib.Path | None:
        ...
    @phonemize_fallback_model_dir.setter
    def phonemize_fallback_model_dir(self, arg0: os.PathLike | str | bytes | None) -> None:
        ...
    @property
    def speed(self) -> float:
        ...
    @speed.setter
    def speed(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def subtalker_temperature(self) -> float:
        ...
    @subtalker_temperature.setter
    def subtalker_temperature(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def subtalker_top_k(self) -> int:
        ...
    @subtalker_top_k.setter
    def subtalker_top_k(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def subtalker_top_p(self) -> float:
        ...
    @subtalker_top_p.setter
    def subtalker_top_p(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def threshold(self) -> float:
        ...
    @threshold.setter
    def threshold(self, arg0: typing.SupportsFloat) -> None:
        ...
class SpeechGenerationPerfMetrics(PerfMetrics):
    """
    
        Structure with raw performance metrics for each generation before any statistics are calculated.
    
        :param num_generated_samples: Returns a number of generated samples in output
        :type num_generated_samples: int
    """
    def __init__(self) -> None:
        ...
    @property
    def generate_duration(self) -> MeanStdPair:
        ...
    @property
    def m_evaluated(self) -> bool:
        ...
    @property
    def num_generated_samples(self) -> int:
        ...
    @property
    def throughput(self) -> MeanStdPair:
        ...
class SpeechOutputMode:
    """
    Order of text and speech in the answer of a model that emits both in one token stream (LFM3-Omni).
    
    Members:
    
      INTERLEAVED : Text and speech alternate in short blocks, so speech starts early.
    
      SPEECH_ONLY : The answer is speech only, for example text-to-speech.
    """
    INTERLEAVED: typing.ClassVar[SpeechOutputMode]  # value = <SpeechOutputMode.INTERLEAVED: 0>
    SPEECH_ONLY: typing.ClassVar[SpeechOutputMode]  # value = <SpeechOutputMode.SPEECH_ONLY: 1>
    __members__: typing.ClassVar[dict[str, SpeechOutputMode]]  # value = {'INTERLEAVED': <SpeechOutputMode.INTERLEAVED: 0>, 'SPEECH_ONLY': <SpeechOutputMode.SPEECH_ONLY: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class StopCriteria:
    """
    
        StopCriteria controls the stopping condition for grouped beam search.
    
        The following values are possible:
            "openvino_genai.StopCriteria.EARLY" stops as soon as there are `num_beams` complete candidates.
            "openvino_genai.StopCriteria.HEURISTIC" stops when is it unlikely to find better candidates.
            "openvino_genai.StopCriteria.NEVER" stops when there cannot be better candidates.
    
    
    Members:
    
      EARLY
    
      HEURISTIC
    
      NEVER
    """
    EARLY: typing.ClassVar[StopCriteria]  # value = <StopCriteria.EARLY: 0>
    HEURISTIC: typing.ClassVar[StopCriteria]  # value = <StopCriteria.HEURISTIC: 1>
    NEVER: typing.ClassVar[StopCriteria]  # value = <StopCriteria.NEVER: 2>
    __members__: typing.ClassVar[dict[str, StopCriteria]]  # value = {'EARLY': <StopCriteria.EARLY: 0>, 'HEURISTIC': <StopCriteria.HEURISTIC: 1>, 'NEVER': <StopCriteria.NEVER: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class StreamerBase:
    """
    
        Base class for streamers. In order to use inherit from from this class and implement write and end methods.
    """
    def __init__(self) -> None:
        ...
    def end(self) -> None:
        """
        End is called at the end of generation. It can be used to flush cache if your own streamer has one
        """
    def write(self, token: typing.SupportsInt | collections.abc.Sequence[typing.SupportsInt]) -> StreamingStatus:
        """
        Write is called every time new token or vector of tokens is decoded. Returns a StreamingStatus flag to indicate whether generation should be stopped or cancelled
        """
class StreamingStatus:
    """
    Members:
    
      RUNNING
    
      CANCEL
    
      STOP
    
      TOOL_CALL_STOP
    """
    CANCEL: typing.ClassVar[StreamingStatus]  # value = <StreamingStatus.CANCEL: 2>
    RUNNING: typing.ClassVar[StreamingStatus]  # value = <StreamingStatus.RUNNING: 0>
    STOP: typing.ClassVar[StreamingStatus]  # value = <StreamingStatus.STOP: 1>
    TOOL_CALL_STOP: typing.ClassVar[StreamingStatus]  # value = <StreamingStatus.TOOL_CALL_STOP: 3>
    __members__: typing.ClassVar[dict[str, StreamingStatus]]  # value = {'RUNNING': <StreamingStatus.RUNNING: 0>, 'CANCEL': <StreamingStatus.CANCEL: 2>, 'STOP': <StreamingStatus.STOP: 1>, 'TOOL_CALL_STOP': <StreamingStatus.TOOL_CALL_STOP: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class StructuralTagItem:
    """
    
        Structure to keep generation config parameters for structural tags in structured output generation.
        It is used to store the configuration for a single structural tag item, which includes the begin string,
        schema, and end string.
    
        Parameters:
        begin:  the string that marks the beginning of the structural tag.
        schema: the JSON schema that defines the structure of the tag.
        end:    the string that marks the end of the structural tag.
    """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def begin(self) -> str:
        """
        Begin string for Structural Tag Item
        """
    @begin.setter
    def begin(self, arg0: str) -> None:
        ...
    @property
    def end(self) -> str:
        """
        End string for Structural Tag Item
        """
    @end.setter
    def end(self, arg0: str) -> None:
        ...
    @property
    def schema(self) -> str:
        """
        Json schema for Structural Tag Item
        """
    @schema.setter
    def schema(self, arg0: str) -> None:
        ...
class StructuralTagsConfig:
    """
    
        Configures structured output generation by combining regular sampling with structural tags.
    
        When the model generates a trigger string, it switches to structured output mode and produces output
        based on the defined structural tags. Afterward, regular sampling resumes.
    
        Example:
          - Trigger "<func=" activates tags with begin "<func=sum>" or "<func=multiply>".
    
        Note:
          - Simple triggers like "<" may activate structured output unexpectedly if present in regular text.
          - Very specific or long triggers may be difficult for the model to generate,
          so structured output may not be triggered.
    
        Parameters:
        structural_tags: List of StructuralTagItem objects defining structural tags.
        triggers:        List of strings that trigger structured output generation.
                         Triggers may match the beginning or part of a tag's begin string.
    """
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def structural_tags(self) -> list[StructuralTagItem]:
        """
        List of structural tag items for structured output generation
        """
    @structural_tags.setter
    def structural_tags(self, arg0: collections.abc.Sequence[StructuralTagItem]) -> None:
        ...
    @property
    def triggers(self) -> list[str]:
        """
        List of strings that will trigger generation of structured output
        """
    @triggers.setter
    def triggers(self, arg0: collections.abc.Sequence[str]) -> None:
        ...
class StructuredOutputConfig:
    """
    
        Structure to keep generation config parameters for structured output generation.
        It is used to store the configuration for structured generation, which includes
        the JSON schema and other related parameters.
    
        Structured output parameters:
        json_schema:           if set, the output will be a JSON string constraint by the specified json-schema.
        regex:          if set, the output will be constraint by specified regex.
        grammar:        if set, the output will be constraint by specified EBNF grammar.
        structural_tags_config: if set, the output will be constraint by specified structural tags configuration.
        compound_grammar:
            if set, the output will be constraint by specified compound grammar.
            Compound grammar is a combination of multiple grammars that can be used to generate structured outputs.
            It allows for more complex and flexible structured output generation.
            The compound grammar a Union or Concat of several grammars, where each grammar can be a JSON schema, regex, EBNF, Union or Concat.
    """
    class AnyText:
        """
        
            AnyText structural tag allows any text for the portion of output
            covered by this tag.
        """
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
    class Concat:
        """
        
            Concat composes multiple structural tags in sequence. Each element
            must be produced in the given order. Can be used indirectly with + operator.
        
            Example: Concat(ConstString("a"), ConstString("b")) produces "ab".
            ConstString("a") + ConstString("b") is equivalent.
        """
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        @typing.overload
        def __init__(self, elements: collections.abc.Iterable) -> None:
            ...
        @typing.overload
        def __init__(self, *args) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
        @property
        def elements(self) -> list[str | openvino_genai.py_openvino_genai.StructuredOutputConfig.Regex | openvino_genai.py_openvino_genai.StructuredOutputConfig.JSONSchema | openvino_genai.py_openvino_genai.StructuredOutputConfig.EBNF | openvino_genai.py_openvino_genai.StructuredOutputConfig.ConstString | openvino_genai.py_openvino_genai.StructuredOutputConfig.AnyText | openvino_genai.py_openvino_genai.StructuredOutputConfig.QwenXMLParametersFormat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Concat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Union | openvino_genai.py_openvino_genai.StructuredOutputConfig.Tag | openvino_genai.py_openvino_genai.StructuredOutputConfig.TriggeredTags | openvino_genai.py_openvino_genai.StructuredOutputConfig.TagsWithSeparator]:
            ...
        @elements.setter
        def elements(self, arg0: collections.abc.Sequence[str | openvino_genai.py_openvino_genai.StructuredOutputConfig.Regex | openvino_genai.py_openvino_genai.StructuredOutputConfig.JSONSchema | openvino_genai.py_openvino_genai.StructuredOutputConfig.EBNF | openvino_genai.py_openvino_genai.StructuredOutputConfig.ConstString | openvino_genai.py_openvino_genai.StructuredOutputConfig.AnyText | openvino_genai.py_openvino_genai.StructuredOutputConfig.QwenXMLParametersFormat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Concat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Union | openvino_genai.py_openvino_genai.StructuredOutputConfig.Tag | openvino_genai.py_openvino_genai.StructuredOutputConfig.TriggeredTags | openvino_genai.py_openvino_genai.StructuredOutputConfig.TagsWithSeparator]) -> None:
            ...
    class ConstString:
        """
        
            ConstString structural tag forces the generator to produce exactly
            the provided constant string value.
        """
        value: str
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self, arg0: str) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
    class EBNF:
        """
        
            EBNF structural tag constrains output using an EBNF grammar.
        """
        value: str
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self, arg0: str) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
    class JSONSchema:
        """
        
            JSONSchema structural tag constrains output to a JSON document that
            must conform to the provided JSON Schema string.
        """
        value: str
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self, arg0: str) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
    class QwenXMLParametersFormat:
        """
        
            QwenXMLParametersFormat instructs the generator to output an XML
            parameters block derived from the provided JSON schema. This is a
            specialized helper for Qwen-style XML parameter formatting.
        """
        json_schema: str
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self, arg0: str) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
    class Regex:
        """
        
            Regex structural tag constrains output using a regular expression.
        """
        value: str
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self, arg0: str) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
    class Tag:
        """
        
            Tag defines a begin/end wrapper with constrained inner content.
        
            The generator will output `begin`, then the `content` (a StructuralTag),
            and finally `end`.
        
            Example: Tag("<think>", AnyText(), "</think>") represents thinking portion of the model output.
        """
        begin: str
        content: str | openvino_genai.py_openvino_genai.StructuredOutputConfig.Regex | openvino_genai.py_openvino_genai.StructuredOutputConfig.JSONSchema | openvino_genai.py_openvino_genai.StructuredOutputConfig.EBNF | openvino_genai.py_openvino_genai.StructuredOutputConfig.ConstString | openvino_genai.py_openvino_genai.StructuredOutputConfig.AnyText | openvino_genai.py_openvino_genai.StructuredOutputConfig.QwenXMLParametersFormat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Concat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Union | openvino_genai.py_openvino_genai.StructuredOutputConfig.Tag | openvino_genai.py_openvino_genai.StructuredOutputConfig.TriggeredTags | openvino_genai.py_openvino_genai.StructuredOutputConfig.TagsWithSeparator
        end: str
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self, begin: str, content: str | openvino_genai.py_openvino_genai.StructuredOutputConfig.Regex | openvino_genai.py_openvino_genai.StructuredOutputConfig.JSONSchema | openvino_genai.py_openvino_genai.StructuredOutputConfig.EBNF | openvino_genai.py_openvino_genai.StructuredOutputConfig.ConstString | openvino_genai.py_openvino_genai.StructuredOutputConfig.AnyText | openvino_genai.py_openvino_genai.StructuredOutputConfig.QwenXMLParametersFormat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Concat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Union | openvino_genai.py_openvino_genai.StructuredOutputConfig.Tag | openvino_genai.py_openvino_genai.StructuredOutputConfig.TriggeredTags | openvino_genai.py_openvino_genai.StructuredOutputConfig.TagsWithSeparator, end: str) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
    class TagsWithSeparator:
        """
        
            TagsWithSeparator configures generation of a sequence of tags
            separated by a fixed separator string.
        
            Can be used to produce repeated tagged elements like "<f>A</f>;<f>B</f>"
            where `separator`=";".
        """
        at_least_one: bool
        separator: str
        stop_after_first: bool
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self, tags: collections.abc.Sequence[StructuredOutputConfig.Tag], separator: str, at_least_one: bool = False, stop_after_first: bool = False) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
        @property
        def tags(self) -> list[StructuredOutputConfig.Tag]:
            ...
        @tags.setter
        def tags(self, arg0: collections.abc.Sequence[StructuredOutputConfig.Tag]) -> None:
            ...
    class TriggeredTags:
        """
        
            TriggeredTags associates a set of `triggers` with multiple `tags`.
        
            When the model generates any of the trigger strings the structured
            generation activates to produce configured tags. Flags allow requiring
            at least one tag and stopping structured generation after the first tag.
        """
        at_least_one: bool
        stop_after_first: bool
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        def __init__(self, triggers: collections.abc.Sequence[str], tags: collections.abc.Sequence[StructuredOutputConfig.Tag], at_least_one: bool = False, stop_after_first: bool = False) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
        @property
        def tags(self) -> list[StructuredOutputConfig.Tag]:
            ...
        @tags.setter
        def tags(self, arg0: collections.abc.Sequence[StructuredOutputConfig.Tag]) -> None:
            ...
        @property
        def triggers(self) -> list[str]:
            ...
        @triggers.setter
        def triggers(self, arg0: collections.abc.Sequence[str]) -> None:
            ...
    class Union:
        """
        
            Union composes multiple structural tags as alternatives. The
            model may produce any one of the provided elements. Can be used indirectly
            with | operator.
        """
        def __add__(self, arg0: typing.Any) -> StructuredOutputConfig.Concat:
            ...
        @typing.overload
        def __init__(self, elements: collections.abc.Iterable) -> None:
            ...
        @typing.overload
        def __init__(self, *args) -> None:
            ...
        def __or__(self, arg0: typing.Any) -> StructuredOutputConfig.Union:
            ...
        def __repr__(self) -> str:
            ...
        @property
        def elements(self) -> list[str | openvino_genai.py_openvino_genai.StructuredOutputConfig.Regex | openvino_genai.py_openvino_genai.StructuredOutputConfig.JSONSchema | openvino_genai.py_openvino_genai.StructuredOutputConfig.EBNF | openvino_genai.py_openvino_genai.StructuredOutputConfig.ConstString | openvino_genai.py_openvino_genai.StructuredOutputConfig.AnyText | openvino_genai.py_openvino_genai.StructuredOutputConfig.QwenXMLParametersFormat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Concat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Union | openvino_genai.py_openvino_genai.StructuredOutputConfig.Tag | openvino_genai.py_openvino_genai.StructuredOutputConfig.TriggeredTags | openvino_genai.py_openvino_genai.StructuredOutputConfig.TagsWithSeparator]:
            ...
        @elements.setter
        def elements(self, arg0: collections.abc.Sequence[str | openvino_genai.py_openvino_genai.StructuredOutputConfig.Regex | openvino_genai.py_openvino_genai.StructuredOutputConfig.JSONSchema | openvino_genai.py_openvino_genai.StructuredOutputConfig.EBNF | openvino_genai.py_openvino_genai.StructuredOutputConfig.ConstString | openvino_genai.py_openvino_genai.StructuredOutputConfig.AnyText | openvino_genai.py_openvino_genai.StructuredOutputConfig.QwenXMLParametersFormat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Concat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Union | openvino_genai.py_openvino_genai.StructuredOutputConfig.Tag | openvino_genai.py_openvino_genai.StructuredOutputConfig.TriggeredTags | openvino_genai.py_openvino_genai.StructuredOutputConfig.TagsWithSeparator]) -> None:
            ...
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, **kwargs) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def compound_grammar(self) -> str | openvino_genai.py_openvino_genai.StructuredOutputConfig.Regex | openvino_genai.py_openvino_genai.StructuredOutputConfig.JSONSchema | openvino_genai.py_openvino_genai.StructuredOutputConfig.EBNF | openvino_genai.py_openvino_genai.StructuredOutputConfig.ConstString | openvino_genai.py_openvino_genai.StructuredOutputConfig.AnyText | openvino_genai.py_openvino_genai.StructuredOutputConfig.QwenXMLParametersFormat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Concat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Union | openvino_genai.py_openvino_genai.StructuredOutputConfig.Tag | openvino_genai.py_openvino_genai.StructuredOutputConfig.TriggeredTags | openvino_genai.py_openvino_genai.StructuredOutputConfig.TagsWithSeparator | None:
        """
        Compound grammar for structured output generation
        """
    @compound_grammar.setter
    def compound_grammar(self, arg0: str | openvino_genai.py_openvino_genai.StructuredOutputConfig.Regex | openvino_genai.py_openvino_genai.StructuredOutputConfig.JSONSchema | openvino_genai.py_openvino_genai.StructuredOutputConfig.EBNF | openvino_genai.py_openvino_genai.StructuredOutputConfig.ConstString | openvino_genai.py_openvino_genai.StructuredOutputConfig.AnyText | openvino_genai.py_openvino_genai.StructuredOutputConfig.QwenXMLParametersFormat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Concat | openvino_genai.py_openvino_genai.StructuredOutputConfig.Union | openvino_genai.py_openvino_genai.StructuredOutputConfig.Tag | openvino_genai.py_openvino_genai.StructuredOutputConfig.TriggeredTags | openvino_genai.py_openvino_genai.StructuredOutputConfig.TagsWithSeparator | None) -> None:
        ...
    @property
    def grammar(self) -> str | None:
        """
        Grammar for structured output generation
        """
    @grammar.setter
    def grammar(self, arg0: str | None) -> None:
        ...
    @property
    def json_schema(self) -> str | None:
        """
        JSON schema for structured output generation
        """
    @json_schema.setter
    def json_schema(self, arg0: str | None) -> None:
        ...
    @property
    def regex(self) -> str | None:
        """
        Regular expression for structured output generation
        """
    @regex.setter
    def regex(self, arg0: str | None) -> None:
        ...
    @property
    def structural_tags_config(self) -> typing.Any:
        """
        Configuration for structural tags in structured output generation (can be StructuralTagsConfig or StructuralTag)
        """
    @structural_tags_config.setter
    def structural_tags_config(self, arg1: typing.Any) -> None:
        ...
class SummaryStats:
    def __init__(self) -> None:
        ...
    def as_tuple(self) -> tuple:
        ...
    @property
    def max(self) -> float:
        ...
    @property
    def mean(self) -> float:
        ...
    @property
    def min(self) -> float:
        ...
    @property
    def std(self) -> float:
        ...
class T5EncoderModel:
    """
    T5EncoderModel class.
    """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    T5EncoderModel class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    T5EncoderModel class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: T5EncoderModel) -> None:
        """
        T5EncoderModel model
                    T5EncoderModel class
                    model (T5EncoderModel): T5EncoderModel model
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, tokenizer: Tokenizer) -> None:
        """
                    T5EncoderModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    tokenizer (Tokenizer): Tokenizer for text encoding.
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, tokenizer: Tokenizer, device: str, **kwargs) -> None:
        """
                    T5EncoderModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    tokenizer (Tokenizer): Tokenizer for text encoding.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def get_output_tensor(self, idx: typing.SupportsInt) -> openvino._pyopenvino.Tensor:
        ...
    def infer(self, pos_prompt: str, neg_prompt: str, do_classifier_free_guidance: bool, max_sequence_length: typing.SupportsInt, **kwargs) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, max_sequence_length: typing.SupportsInt) -> T5EncoderModel:
        ...
class Talker(TalkerBase):
    """
    Default OmniPipeline talker for the Qwen3-Omni Talker + CodePredictor + Code2Wav stack.
    
            Loads the speech submodels from a directory containing
            openvino_talker_model.xml, openvino_code_predictor_model.xml,
            openvino_code2wav_model.xml, plus the talker text-embedding and projection
            submodels and config.json.
    """
    @typing.overload
    def __init__(self, model_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                        Talker constructor.
                        model_dir (os.PathLike): Folder with Qwen3-Omni speech submodels + config.json.
                        device (str): Device to run inference on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, models_map: collections.abc.Mapping[str, tuple[str, openvino._pyopenvino.Tensor]], config: OmniTalkerSpeechConfig, config_dir_path: os.PathLike | str | bytes, device_mapping: collections.abc.Mapping[str, str], **kwargs) -> None:
        """
                        Talker constructor from in-memory model IRs (blob deployment / per-submodel device placement).
                        models_map (dict[str, tuple[str, openvino.Tensor]]): Keys: text_embeddings, talker,
                            talker_text_embeddings, talker_projections, code_predictor, code2wav.
                        config (OmniTalkerSpeechConfig): Stored default speech config.
                        config_dir_path (os.PathLike): Folder with config.json and optional generation_config.json.
                        device_mapping (dict[str, str]): Submodel name -> device; entries absent from this map
                            fall back to CPU, while submodels absent from models_map stay unavailable.
                        kwargs: Device properties.
        """
class TalkerBase:
    """
    Abstract speech-output backend for OmniPipeline.
    
            Pure interface with no storage of its own. Subclass to plug a custom talker into
            OmniPipeline; the default implementation is Talker. Subclasses must override
            generate(), get_speech_config(), set_speech_config(), list_speakers(), and
            get_speaker_embedding().
    
            generate() has two forms that share one Python name: the first argument is a
            VLMDecodedResults on the batch path, and an OmniTextSourceBase when
            GenerationConfig.stream_text2speech is set. An override receives both forms and tells
            them apart by the type of that argument. To refuse the OmniTextSourceBase form, pass
            the call on to TalkerBase.generate(), which raises.
    """
    def __init__(self) -> None:
        ...
    @typing.overload
    def generate(self, vlm_result: VLMDecodedResults, talker_speech_config: OmniTalkerSpeechConfig, speech_streamer: collections.abc.Callable[[openvino._pyopenvino.Tensor], StreamingStatus] | openvino_genai.py_openvino_genai.OmniSpeechStreamerBase | None = None) -> TalkerResults:
        """
        Run speech generation against a VLM result. Override in a subclass. Returns TalkerResults.
        """
    @typing.overload
    def generate(self, text_source: OmniTextSourceBase, talker_speech_config: OmniTalkerSpeechConfig, speech_streamer: collections.abc.Callable[[openvino._pyopenvino.Tensor], int | None] | openvino_genai.py_openvino_genai.OmniSpeechStreamerBase | None = None) -> TalkerResults:
        """
                                Run speech generation against the read end of a thinker -> talker bridge,
                                consuming the thinker's steps as they arrive so speech starts before text
                                generation finishes. Talker is prefilled as soon as the prompt and the thinker's
                                first token have arrived, then pulls one token per codec step.
        
                                With a fixed rng_seed the waveform matches the VLMDecodedResults form for the
                                same thinker output, as long as the thinker did not generate an <|im_start|>
                                token. Optional to override; the default raises NotImplemented.
        
                                :param text_source: Read end of the bridge whose write end is passed to
                                    VLMPipeline.generate(..., omni_streamer=...) on another thread.
                                :type text_source: OmniTextSourceBase
                                :return: TalkerResults
        """
    @typing.overload
    def generate(self, vlm_result: VLMDecodedResults, **kwargs) -> TalkerResults:
        """
                                Run speech generation against a VLM result, configured by keyword arguments.
        
                                Property-bag form of generate(). Recognized kwargs are the OmniTalkerSpeechConfig
                                fields (return_audio, output_mode, speaker, speaker_embedding, audio_chunk_frames,
                                audio_chunk_left_context_frames, max_new_tokens, rng_seed, talker_temperature,
                                talker_top_k, talker_repetition_penalty, cp_temperature, cp_top_k, cp_repetition_penalty),
                                plus speech_streamer.
                                Unrecognized keys raise. Fields not given fall back to get_speech_config().
        
                                :return: TalkerResults
        """
    def get_speaker_embedding(self, name: str) -> openvino._pyopenvino.Tensor:
        ...
    def get_speech_config(self) -> OmniTalkerSpeechConfig:
        """
        Return the backend's stored default OmniTalkerSpeechConfig.
        """
    def list_speakers(self) -> list[str]:
        ...
    def set_speech_config(self, config: OmniTalkerSpeechConfig) -> None:
        """
        Set the backend's stored default OmniTalkerSpeechConfig (validated).
        """
class TalkerPerfMetrics:
    """
    Performance metrics for Talker speech generation.
    
            Parameters:
            num_generated_samples:  number of audio samples generated (waveform length).
            generation_time_ms:     total speech generation time in milliseconds. LFM3-Omni decodes
                                    text and speech in one loop, so its value is the whole generate() call.
            
    """
    def __init__(self) -> None:
        ...
    @property
    def generation_time_ms(self) -> float:
        ...
    @property
    def num_generated_samples(self) -> int:
        ...
class TalkerResults:
    """
    Speech output: waveforms and perf metrics. Returned by TalkerBase.generate and held by
            VLMDecodedResults.speech_result.
    
            Parameters:
            waveforms:       speech waveform tensors (one per result, present when return_audio=True).
            perf_metrics:    speech-side perf metrics (TalkerPerfMetrics).
            
    """
    def __init__(self) -> None:
        ...
    @property
    def perf_metrics(self) -> TalkerPerfMetrics:
        ...
    @property
    def waveforms(self) -> list[openvino._pyopenvino.Tensor]:
        ...
class TaylorSeerCacheConfig:
    """
    Configuration for TaylorSeer cache mechanism in diffusion transformers.
    
    See paper: https://arxiv.org/pdf/2503.06923
    
    Attributes:
      cache_interval: Interval between full computation steps (default: 3, must be >= 2)
      disable_cache_before_step: Step before which caching is disabled for warmup (default: 6)
      disable_cache_after_step: Step after which caching is disabled. If negative, calculated as num_inference_steps + disable_cache_after_step (default: -2)
    """
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def to_string(self) -> str:
        ...
    @property
    def cache_interval(self) -> int:
        """
        Interval between full computation steps (must be >= 2)
        """
    @cache_interval.setter
    def cache_interval(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def disable_cache_after_step(self) -> int:
        """
        Step after which caching is disabled (negative values are relative to num_inference_steps)
        """
    @disable_cache_after_step.setter
    def disable_cache_after_step(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def disable_cache_before_step(self) -> int:
        """
        Step before which caching is disabled for warmup
        """
    @disable_cache_before_step.setter
    def disable_cache_before_step(self, arg0: typing.SupportsInt) -> None:
        ...
class Text2ImagePipeline:
    """
    This class is used for generation with text-to-image models.
    """
    @staticmethod
    def flux(scheduler: Scheduler, clip_text_model: CLIPTextModel, t5_encoder_model: T5EncoderModel, transformer: FluxTransformer2DModel, vae: AutoencoderKL) -> Text2ImagePipeline:
        ...
    @staticmethod
    def latent_consistency_model(scheduler: Scheduler, clip_text_model: CLIPTextModel, unet: UNet2DConditionModel, vae: AutoencoderKL) -> Text2ImagePipeline:
        ...
    @staticmethod
    def stable_diffusion(scheduler: Scheduler, clip_text_model: CLIPTextModel, unet: UNet2DConditionModel, vae: AutoencoderKL) -> Text2ImagePipeline:
        ...
    @staticmethod
    @typing.overload
    def stable_diffusion_3(scheduler: Scheduler, clip_text_model_1: CLIPTextModelWithProjection, clip_text_model_2: CLIPTextModelWithProjection, t5_encoder_model: T5EncoderModel, transformer: SD3Transformer2DModel, vae: AutoencoderKL) -> Text2ImagePipeline:
        ...
    @staticmethod
    @typing.overload
    def stable_diffusion_3(scheduler: Scheduler, clip_text_model_1: CLIPTextModelWithProjection, clip_text_model_2: CLIPTextModelWithProjection, transformer: SD3Transformer2DModel, vae: AutoencoderKL) -> Text2ImagePipeline:
        ...
    @staticmethod
    def stable_diffusion_xl(scheduler: Scheduler, clip_text_model: CLIPTextModel, clip_text_model_with_projection: CLIPTextModelWithProjection, unet: UNet2DConditionModel, vae: AutoencoderKL) -> Text2ImagePipeline:
        ...
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes) -> None:
        """
                    Text2ImagePipeline class constructor.
                    models_path (os.PathLike): Path to the folder with exported model files.
        """
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    Text2ImagePipeline class constructor.
                    models_path (os.PathLike): Path with exported model files.
                    device (str): Device to run the model on (e.g., CPU, GPU).
                    kwargs: Text2ImagePipeline properties
        """
    @typing.overload
    def __init__(self, pipe: Image2ImagePipeline) -> None:
        ...
    @typing.overload
    def __init__(self, pipe: InpaintingPipeline) -> None:
        ...
    @typing.overload
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    @typing.overload
    def compile(self, text_encode_device: str, denoise_device: str, vae_device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        text_encode_device (str): Device to run the text encoder(s) on (e.g., CPU, GPU).
                        denoise_device (str): Device to run denoise steps on.
                        vae_device (str): Device to run vae decoder on.
                        kwargs: Device properties.
        """
    def decode(self, latent: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def export_model(self, export_path: os.PathLike | str | bytes) -> None:
        """
                        Exports compiled models to a specified directory. Can significantly reduce model load time, especially for large models.
                        export_path (os.PathLike): A path to a directory to export compiled models to.
        
                        Use `blob_path` property to load previously exported models.
        """
    def generate(self, prompt: str, **kwargs) -> openvino._pyopenvino.Tensor:
        """
            Generates images for text-to-image models.
        
            :param prompt: input prompt
            :type prompt: str
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to generate params.
        
            Expected parameters list:
            prompt_2: str - second prompt,
            prompt_3: str - third prompt,
            negative_prompt: str - negative prompt,
            negative_prompt_2: str - second negative prompt,
            negative_prompt_3: str - third negative prompt,
            num_images_per_prompt: int - number of images, that should be generated per prompt,
            guidance_scale: float - guidance scale,
            generation_config: GenerationConfig,
            height: int - height of resulting images,
            width: int - width of resulting images,
            num_inference_steps: int - number of inference steps,
            rng_seed: int - a seed for random numbers generator,
            generator: openvino_genai.TorchGenerator, openvino_genai.CppStdGenerator or class inherited from openvino_genai.Generator - random generator,
            adapters: LoRA adapters,
            strength: strength for image to image generation. 1.0f means initial image is fully noised,
            max_sequence_length: int - length of t5_encoder_model input
        
            :return: ov.Tensor with resulting images
            :rtype: ov.Tensor
        """
    def get_generation_config(self) -> ImageGenerationConfig:
        ...
    def get_performance_metrics(self) -> ImageGenerationPerfMetrics:
        ...
    def reshape(self, num_images_per_prompt: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, guidance_scale: typing.SupportsFloat) -> None:
        ...
    def set_generation_config(self, config: ImageGenerationConfig) -> None:
        ...
    def set_scheduler(self, scheduler: Scheduler) -> None:
        ...
class Text2SpeechDecodedResults:
    """
    
        Structure that stores the result from the generate method, including a list of waveform tensors
        along with output sample rate and performance metrics
    
        :param speeches: a list of generated waveform tensors
        :type speeches: list
    
        :param output_sample_rate: sample rate of generated waveform tensors
        :type output_sample_rate: int
    
        :param perf_metrics: performance metrics
        :type perf_metrics: SpeechGenerationPerfMetrics
    
        :param speaker_embedding: Qwen3-TTS Base voice-clone speaker embedding used for generation.
                                  Persist and pass it back as the ``speaker_embedding`` argument to reuse a
                                  cloned voice without re-encoding reference audio. Empty for other backends.
        :type speaker_embedding: openvino.Tensor
    
        :param ref_codec_ids: Qwen3-TTS Base reference codec ids used for ICL-mode cloning.
                                          Persist and pass it back via the ``ref_codec_ids``
                                          property to reuse the reference prompt. Empty otherwise.
        :type ref_codec_ids: openvino.Tensor
    """
    def __init__(self) -> None:
        ...
    @property
    def output_sample_rate(self) -> int:
        ...
    @property
    def perf_metrics(self) -> SpeechGenerationPerfMetrics:
        ...
    @property
    def ref_codec_ids(self) -> openvino._pyopenvino.Tensor:
        ...
    @property
    def speaker_embedding(self) -> openvino._pyopenvino.Tensor:
        ...
    @property
    def speeches(self) -> list[openvino._pyopenvino.Tensor]:
        ...
class Text2SpeechPipeline:
    """
    Text-to-speech pipeline
    """
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    Text2SpeechPipeline class constructor.
                    models_path (os.PathLike): Path to the model file.
                    device (str): Device to run the model on (e.g., CPU, GPU).
        """
    @typing.overload
    def generate(self, text: str, speaker_embedding: typing.Any = None, generation_config: openvino_genai.py_openvino_genai.SpeechGenerationConfig | None = None, **kwargs) -> Text2SpeechDecodedResults:
        """
            Generates speeches based on input texts
        
            :param text_or_texts: input text(s) for which to generate speech
            :type text_or_texts: str or list[str]
        
            :param speaker_embedding: speaker embedding tensor representing the target voice characteristics.
                                      Behavior depends on backend/model variant:
                                        - SpeechT5: optional. If omitted, a default x-vector is used.
                                        - Kokoro: required.
                                        - Qwen3-TTS Base: optional. Can be provided directly, or derived internally
                                            from ``ref_audio`` passed via properties.
                                        - Qwen3-TTS CustomVoice: ignored and should not be provided.
                                        - Qwen3-TTS VoiceDesign: ignored and should not be provided.
            :type speaker_embedding: openvino.Tensor or None
        
            :param generation_config: speech generation configuration override
            :type generation_config: SpeechGenerationConfig or None
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to SpeechGenerationConfig fields.
            :type kwargs: dict
        
            :returns: raw audios of the input texts spoken in the specified speaker's voice;
                      sample rate is provided via Text2SpeechDecodedResults.output_sample_rate
            :rtype: Text2SpeechDecodedResults
         
         
            SpeechGenerationConfig
        
            Speech-generation specific parameters:
            :param minlenratio: minimum ratio of output length to input text length; prevents output that's too short.
            :type minlenratio: float
        
            :param maxlenratio: maximum ratio of output length to input text length; prevents excessively long outputs.
            :type maxlenratio: float
        
            :param threshold: probability threshold for stopping decoding; when output probability exceeds above this, generation will stop.
            :type threshold: float
        
            Shared parameters:
            :param language: language selector used by speech backends.
                             Empty string delegates to backend default handling:
                             - Kokoro uses "en-us".
                             - Qwen3-TTS resolves to "auto".
            :type language: str
        
            Kokoro-specific parameters:
            :param speed: speech speed multiplier.
            :type speed: float
        
            :param max_phoneme_length: maximum phoneme chunk length for Kokoro preprocessing.
            :type max_phoneme_length: int
        
            :param phonemize_fallback_model_dir: Optional OpenVINO fallback phonemizer model directory.
                                                 This applies only to fallback during phonemize / G2P
                                                 (graphemes to phonemes), before acoustic model inference.
                                                 If set, this OpenVINO G2P fallback is used.
                                                 If unset (None), espeak-ng G2P fallback is used.
                                                 For kwargs-based APIs (`SpeechGenerationConfig(**kwargs)`,
                                                 `update_generation_config(**kwargs)`, and pipeline kwargs),
                                                 omit this key instead of passing None because kwargs-to-AnyMap
                                                 conversion rejects None values.
            :type phonemize_fallback_model_dir: str | None
        
            Qwen3-TTS-specific parameters:
            :param speaker: predefined speaker name for Qwen3 CustomVoice variants.
            :type speaker: str
        
            :param instruct: optional instruction text that controls speaking style.
            :type instruct: str
        
            :param non_streaming_mode: Qwen3 prompt assembly mode.
                                       ``True`` means non-streaming prompt assembly.
                                       ``False`` means streaming-style prompt assembly.
            :type non_streaming_mode: bool
        
            :param subtalker_dosample: whether to sample residual code groups with Qwen3 subtalker.
            :type subtalker_dosample: bool
        
            :param subtalker_top_k: top-k parameter for Qwen3 subtalker sampling.
            :type subtalker_top_k: int
        
            :param subtalker_top_p: top-p parameter for Qwen3 subtalker sampling.
            :type subtalker_top_p: float
        
            :param subtalker_temperature: temperature parameter for Qwen3 subtalker sampling.
            :type subtalker_temperature: float
        
            Qwen3 Base voice-clone over ``generate``:
            :param ref_text: reference transcript for ICL mode.
            :type ref_text: str
        
            :param ref_audio: reference audio waveform tensor used to internally derive Qwen3 Base clone artifacts.
                                   Expected shape: [T], [1, T], or [1, 1, T].
                                   Expected dtype: float32.
                                   Expected sample rate: 24000 Hz.
                                   OV GenAI does not decode audio files or resample this tensor.
            :type ref_audio: openvino.Tensor
        
            :param ref_codec_ids: reference codec ids tensor for ICL mode, shape [T, G] or [1, T, G].
            :type ref_codec_ids: openvino.Tensor
        """
    @typing.overload
    def generate(self, texts: collections.abc.Sequence[str], speaker_embedding: typing.Any = None, generation_config: openvino_genai.py_openvino_genai.SpeechGenerationConfig | None = None, **kwargs) -> Text2SpeechDecodedResults:
        """
            Generates speeches based on input texts
        
            :param text_or_texts: input text(s) for which to generate speech
            :type text_or_texts: str or list[str]
        
            :param speaker_embedding: speaker embedding tensor representing the target voice characteristics.
                                      Behavior depends on backend/model variant:
                                        - SpeechT5: optional. If omitted, a default x-vector is used.
                                        - Kokoro: required.
                                        - Qwen3-TTS Base: optional. Can be provided directly, or derived internally
                                            from ``ref_audio`` passed via properties.
                                        - Qwen3-TTS CustomVoice: ignored and should not be provided.
                                        - Qwen3-TTS VoiceDesign: ignored and should not be provided.
            :type speaker_embedding: openvino.Tensor or None
        
            :param generation_config: speech generation configuration override
            :type generation_config: SpeechGenerationConfig or None
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to SpeechGenerationConfig fields.
            :type kwargs: dict
        
            :returns: raw audios of the input texts spoken in the specified speaker's voice;
                      sample rate is provided via Text2SpeechDecodedResults.output_sample_rate
            :rtype: Text2SpeechDecodedResults
         
         
            SpeechGenerationConfig
        
            Speech-generation specific parameters:
            :param minlenratio: minimum ratio of output length to input text length; prevents output that's too short.
            :type minlenratio: float
        
            :param maxlenratio: maximum ratio of output length to input text length; prevents excessively long outputs.
            :type maxlenratio: float
        
            :param threshold: probability threshold for stopping decoding; when output probability exceeds above this, generation will stop.
            :type threshold: float
        
            Shared parameters:
            :param language: language selector used by speech backends.
                             Empty string delegates to backend default handling:
                             - Kokoro uses "en-us".
                             - Qwen3-TTS resolves to "auto".
            :type language: str
        
            Kokoro-specific parameters:
            :param speed: speech speed multiplier.
            :type speed: float
        
            :param max_phoneme_length: maximum phoneme chunk length for Kokoro preprocessing.
            :type max_phoneme_length: int
        
            :param phonemize_fallback_model_dir: Optional OpenVINO fallback phonemizer model directory.
                                                 This applies only to fallback during phonemize / G2P
                                                 (graphemes to phonemes), before acoustic model inference.
                                                 If set, this OpenVINO G2P fallback is used.
                                                 If unset (None), espeak-ng G2P fallback is used.
                                                 For kwargs-based APIs (`SpeechGenerationConfig(**kwargs)`,
                                                 `update_generation_config(**kwargs)`, and pipeline kwargs),
                                                 omit this key instead of passing None because kwargs-to-AnyMap
                                                 conversion rejects None values.
            :type phonemize_fallback_model_dir: str | None
        
            Qwen3-TTS-specific parameters:
            :param speaker: predefined speaker name for Qwen3 CustomVoice variants.
            :type speaker: str
        
            :param instruct: optional instruction text that controls speaking style.
            :type instruct: str
        
            :param non_streaming_mode: Qwen3 prompt assembly mode.
                                       ``True`` means non-streaming prompt assembly.
                                       ``False`` means streaming-style prompt assembly.
            :type non_streaming_mode: bool
        
            :param subtalker_dosample: whether to sample residual code groups with Qwen3 subtalker.
            :type subtalker_dosample: bool
        
            :param subtalker_top_k: top-k parameter for Qwen3 subtalker sampling.
            :type subtalker_top_k: int
        
            :param subtalker_top_p: top-p parameter for Qwen3 subtalker sampling.
            :type subtalker_top_p: float
        
            :param subtalker_temperature: temperature parameter for Qwen3 subtalker sampling.
            :type subtalker_temperature: float
        
            Qwen3 Base voice-clone over ``generate``:
            :param ref_text: reference transcript for ICL mode.
            :type ref_text: str
        
            :param ref_audio: reference audio waveform tensor used to internally derive Qwen3 Base clone artifacts.
                                   Expected shape: [T], [1, T], or [1, 1, T].
                                   Expected dtype: float32.
                                   Expected sample rate: 24000 Hz.
                                   OV GenAI does not decode audio files or resample this tensor.
            :type ref_audio: openvino.Tensor
        
            :param ref_codec_ids: reference codec ids tensor for ICL mode, shape [T, G] or [1, T, G].
            :type ref_codec_ids: openvino.Tensor
        """
    def get_generation_config(self) -> SpeechGenerationConfig:
        ...
    def get_speaker_embedding_shape(self) -> openvino._pyopenvino.Shape:
        """
        Get the expected speaker embedding shape for the loaded model. SpeechT5: Shape{1, 512}. Kokoro: Shape{510, 1, 256}. Qwen3 Base: Shape{1, 1, D}.
        """
    def set_generation_config(self, config: SpeechGenerationConfig) -> None:
        ...
class Text2VideoPipeline:
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes) -> None:
        ...
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        ...
    @typing.overload
    def compile(self, device: str, **kwargs) -> None:
        ...
    @typing.overload
    def compile(self, text_encode_device: str, denoise_device: str, vae_device: str, **kwargs) -> None:
        ...
    def decode(self, latent: openvino._pyopenvino.Tensor, generation_config: openvino_genai.py_openvino_genai.VideoGenerationConfig | None = None) -> VideoGenerationResult:
        """
                        Decode a packed latent tensor into a video.
        
                        The latent tensor must be obtained from the generation callback.
        
                        :param latent: Packed latent tensor produced during denoising.
                        :type latent: openvino.Tensor
                        :param generation_config: Optional configuration for this decode only; defaults to the saved generation config.
                        :type generation_config: VideoGenerationConfig | None
                        :return: Decoded video and performance metrics.
                        :rtype: VideoGenerationResult
        """
    def generate(self, prompt: str, **kwargs) -> VideoGenerationResult:
        ...
    def get_generation_config(self) -> VideoGenerationConfig:
        ...
    def reshape(self, num_videos_per_prompt: typing.SupportsInt, num_frames: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, guidance_scale: typing.SupportsFloat) -> None:
        ...
    def set_generation_config(self, config: VideoGenerationConfig) -> None:
        ...
class TextEmbeddingPipeline:
    """
    Text embedding pipeline
    """
    class Config:
        """
        
        Structure to keep TextEmbeddingPipeline configuration parameters.
        
        Attributes:
            max_length (int, optional):
                Maximum length of tokens passed to the embedding model.
            pad_to_max_length (bool, optional):
                If 'True', model input tensors are padded to the maximum length.
            batch_size (int, optional):
                Batch size for the embedding model.
                Useful for database population. If set, the pipeline will fix model shape for inference optimization.
                Number of documents passed to pipeline should be equal to batch_size.
                For query embeddings, batch_size should be set to 1 or not set.
            pooling_type (TextEmbeddingPipeline.PoolingType, optional):
                Pooling strategy applied to the model output tensor. Defaults to PoolingType.CLS.
            normalize (bool, optional):
                If True, L2 normalization is applied to embeddings. Defaults to True.
            query_instruction (str, optional):
                Instruction to use for embedding a query.
            embed_instruction (str, optional):
                Instruction to use for embedding a document.
            padding_side (str, optional):
                Side to use for padding "left" or "right"
        """
        embed_instruction: str | None
        normalize: bool
        pad_to_max_length: bool | None
        padding_side: str | None
        pooling_type: TextEmbeddingPipeline.PoolingType
        query_instruction: str | None
        @typing.overload
        def __init__(self) -> None:
            ...
        @typing.overload
        def __init__(self, **kwargs) -> None:
            ...
        def validate(self) -> None:
            """
            Checks that are no conflicting parameters. Raises exception if config is invalid.
            """
        @property
        def batch_size(self) -> int | None:
            ...
        @batch_size.setter
        def batch_size(self, arg0: typing.SupportsInt | None) -> None:
            ...
        @property
        def max_length(self) -> int | None:
            ...
        @max_length.setter
        def max_length(self, arg0: typing.SupportsInt | None) -> None:
            ...
    class PoolingType:
        """
        Members:
        
          CLS : First token embeddings
        
          MEAN : The average of all token embeddings
        
          LAST_TOKEN : Last token embeddings
        """
        CLS: typing.ClassVar[TextEmbeddingPipeline.PoolingType]  # value = <PoolingType.CLS: 0>
        LAST_TOKEN: typing.ClassVar[TextEmbeddingPipeline.PoolingType]  # value = <PoolingType.LAST_TOKEN: 2>
        MEAN: typing.ClassVar[TextEmbeddingPipeline.PoolingType]  # value = <PoolingType.MEAN: 1>
        __members__: typing.ClassVar[dict[str, TextEmbeddingPipeline.PoolingType]]  # value = {'CLS': <PoolingType.CLS: 0>, 'MEAN': <PoolingType.MEAN: 1>, 'LAST_TOKEN': <PoolingType.LAST_TOKEN: 2>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, config: openvino_genai.py_openvino_genai.TextEmbeddingPipeline.Config | None = None, **kwargs) -> None:
        """
        Constructs a pipeline from xml/bin files, tokenizer and configuration in the same dir
        models_path (os.PathLike): Path to the directory containing model xml/bin files and tokenizer
        device (str): Device to run the model on (e.g., CPU, GPU).
        config: (TextEmbeddingPipeline.Config): Optional pipeline configuration
        kwargs: Plugin and/or config properties
        """
    def embed(self, texts: collections.abc.Sequence[str], prompt: str) -> list[list[float]] | list[list[int]] | list[list[int]]:
        """
        Computes embeddings for a vector of texts prepended with a prompt
        """
    def embed_documents(self, texts: collections.abc.Sequence[str]) -> list[list[float]] | list[list[int]] | list[list[int]]:
        """
        Computes embeddings for a vector of texts
        """
    def embed_query(self, text: str) -> list[float] | list[int] | list[int]:
        """
        Computes embeddings for a query
        """
    def start_embed_documents_async(self, texts: collections.abc.Sequence[str]) -> None:
        """
        Asynchronously computes embeddings for a vector of texts
        """
    def start_embed_query_async(self, text: str) -> None:
        """
        Asynchronously computes embeddings for a query
        """
    def wait_embed_documents(self) -> list[list[float]] | list[list[int]] | list[list[int]]:
        """
        Waits computed embeddings of a vector of texts
        """
    def wait_embed_query(self) -> list[float] | list[int] | list[int]:
        """
        Waits computed embeddings for a query
        """
class TextParserStreamer(TextStreamer):
    """
    
    Base class for text streamers which works with parsed messages. In order to use inherit from this class and implement write method which takes a dict as input parameter.
    
    tokenizer: Tokenizer object to decode tokens into text.
    parsers: vector of IncrementalParser to process the text stream incrementally.
    """
    def __init__(self, tokenizer: Tokenizer, parsers: collections.abc.Sequence[IncrementalParser] = []) -> None:
        ...
    def _write(self, chunk: collections.abc.Sequence[typing.SupportsInt] | str) -> StreamingStatus:
        """
        This is a private method is used to call write with integer tokens or text chunks. Is used for text purposes only.
        """
    def get_parsed_message(self) -> dict:
        """
        Returns the accumulated message.
        """
    def reset(self) -> None:
        """
        Resets the internal state of the parser streamer.
        """
class TextRerankPipeline:
    """
    Text rerank pipeline
    """
    class Config:
        """
        
        Structure to keep TextRerankPipeline configuration parameters.
        Attributes:
            top_n (int, optional):
                Number of documents to return sorted by score.
            max_length (int, optional):
                Maximum length of tokens passed to the embedding model.
            pad_to_max_length (bool, optional):
                If 'True', model input tensors are padded to the maximum length.
            padding_side (str, optional):
                Side to use for padding "left" or "right"
        """
        pad_to_max_length: bool | None
        padding_side: str | None
        @typing.overload
        def __init__(self) -> None:
            ...
        @typing.overload
        def __init__(self, **kwargs) -> None:
            ...
        @property
        def max_length(self) -> int | None:
            ...
        @max_length.setter
        def max_length(self, arg0: typing.SupportsInt | None) -> None:
            ...
        @property
        def top_n(self) -> int:
            ...
        @top_n.setter
        def top_n(self, arg0: typing.SupportsInt) -> None:
            ...
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, config: openvino_genai.py_openvino_genai.TextRerankPipeline.Config | None = None, **kwargs) -> None:
        """
        Constructs a pipeline from xml/bin files, tokenizer and configuration in the same dir
        models_path (os.PathLike): Path to the directory containing model xml/bin files and tokenizer
        device (str): Device to run the model on (e.g., CPU, GPU).
        config: (TextRerankPipeline.Config): Optional pipeline configuration
        kwargs: Plugin and/or config properties
        """
    def rerank(self, query: str, texts: collections.abc.Sequence[str]) -> list[tuple[int, float]]:
        """
        Reranks a vector of texts based on the query.
        """
    def start_rerank_async(self, query: str, texts: collections.abc.Sequence[str]) -> None:
        """
        Asynchronously reranks a vector of texts based on the query.
        """
    def wait_rerank(self) -> list[tuple[int, float]]:
        """
        Waits for reranked texts.
        """
class TextStreamer(StreamerBase):
    """
    
    TextStreamer is used to decode tokens into text and call a user-defined callback function.
    
    tokenizer: Tokenizer object to decode tokens into text.
    callback: User-defined callback function to process the decoded text, callback should return either boolean flag or StreamingStatus.
    detokenization_params: AnyMap with detokenization parameters, e.g. ov::genai::skip_special_tokens(...)
    """
    def __init__(self, tokenizer: Tokenizer, callback: collections.abc.Callable[[str], bool | openvino_genai.py_openvino_genai.StreamingStatus], detokenization_params: collections.abc.Mapping[str, typing.Any] = {}) -> None:
        ...
    def end(self) -> None:
        ...
    def write(self, token: typing.SupportsInt | collections.abc.Sequence[typing.SupportsInt]) -> StreamingStatus:
        ...
class TokenLogprobs:
    """
    
        Log-probabilities GenerationConfig.top_logprobs requests for one generated token.
    
        Parameters:
        token_ids: token ids, the most likely first. Empty if logprobs covers the whole vocabulary:
                   logprobs[i] then belongs to token id i.
        logprobs:  log-probabilities of the tokens.
    """
    @property
    def logprobs(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    @property
    def token_ids(self) -> numpy.typing.NDArray[numpy.int64]:
        ...
class TokenizedInputs:
    attention_mask: openvino._pyopenvino.Tensor
    input_ids: openvino._pyopenvino.Tensor
    def __init__(self, input_ids: openvino._pyopenvino.Tensor, attention_mask: openvino._pyopenvino.Tensor) -> None:
        ...
class Tokenizer:
    """
    
        The class is used to encode prompts and decode resulting tokens
    
        Chat template is initialized from sources in the following order
        overriding the previous value:
        1. chat_template entry from tokenizer_config.json
        2. chat_template entry from processor_config.json
        3. chat_template entry from chat_template.json
        4. chat_template entry from rt_info section of openvino.Model
        5. If the template is known to be not supported by GenAI, it's
            replaced with a simplified supported version.
    """
    chat_template: str
    @typing.overload
    def __init__(self, tokenizer_path: os.PathLike | str | bytes, properties: collections.abc.Mapping[str, typing.Any] = {}, **kwargs) -> None:
        ...
    @typing.overload
    def __init__(self, tokenizer_model: str, tokenizer_weights: openvino._pyopenvino.Tensor, detokenizer_model: str, detokenizer_weights: openvino._pyopenvino.Tensor, **kwargs) -> None:
        ...
    def apply_chat_template(self, history: openvino_genai.py_openvino_genai.ChatHistory | collections.abc.Sequence[dict], add_generation_prompt: bool, chat_template: str = '', tools: collections.abc.Sequence[dict] | None = None, extra_context: dict | None = None, apply_polyfills: bool = True) -> str:
        """
        Applies a chat template to format chat history into a prompt string.
        Args:
         'history' - chat history as a ChatHistory object or a list of message dicts.
         'add_generation_prompt' - whether to append the prompt that starts the assistant reply.
         'chat_template' - custom chat template. If empty (default), the tokenizer chat template is used.
         'tools' - list of tool definitions. If provided, overrides tools from the chat history. Default is None.
         'extra_context' - dict with additional template variables. If provided, overrides extra_context from the chat history. Default is None.
         'apply_polyfills' - whether to emulate features that the chat template doesn't support by rewriting the messages before rendering. Default is True.
            When True, depending on the detected template capabilities minja will apply necessary polyfills to the chat history before rendering the template.
            When False, the messages are passed to the template unchanged, so content the template doesn't handle may be dropped from the prompt.
        Returns:
         A string with the formatted chat history.
        """
    @typing.overload
    def decode(self, tokens: collections.abc.Sequence[typing.SupportsInt], skip_special_tokens: bool = True) -> str:
        """
        Decode a sequence into a string prompt.
        """
    @typing.overload
    def decode(self, tokens: openvino._pyopenvino.Tensor, skip_special_tokens: bool = True) -> list[str]:
        """
        Decode tensor into a list of string prompts.
        """
    @typing.overload
    def decode(self, tokens: collections.abc.Sequence[collections.abc.Sequence[typing.SupportsInt]], skip_special_tokens: bool = True) -> list[str]:
        """
        Decode a batch of tokens into a list of string prompt.
        """
    @typing.overload
    def encode(self, prompts: collections.abc.Sequence[str], add_special_tokens: bool = True, pad_to_max_length: bool = False, max_length: typing.SupportsInt | None = None, padding_side: str | None = None, truncation: bool = False) -> TokenizedInputs:
        """
        Encodes a list of prompts into tokenized inputs.
        Args:
         'prompts' - list of prompts to encode
         'add_special_tokens' - whether to add special tokens like BOS, EOS, PAD. Default is True.
         'pad_to_max_length' - whether to pad the sequence to the maximum length. Default is False.
         'max_length' - maximum length of the sequence. If None (default), the value will be taken from the IR (where default value from original HF/GGUF model is stored).
         'padding_side' - side to pad the sequence, can be 'left' or 'right'. If None (default), the value will be taken from the IR (where default value from original HF/GGUF model is stored).
         'truncation' - whether to truncate the sequence to max_length. Default is False.
        Returns:
         TokenizedInputs object containing input_ids and attention_mask tensors.
        """
    @typing.overload
    def encode(self, prompt: str, add_special_tokens: bool = True, pad_to_max_length: bool = False, max_length: typing.SupportsInt | None = None, padding_side: str | None = None, truncation: bool = False) -> TokenizedInputs:
        """
        Encodes a single prompt into tokenized input.
        Args:
         'prompt' - prompt to encode
         'add_special_tokens' - whether to add special tokens like BOS, EOS, PAD. Default is True.
         'pad_to_max_length' - whether to pad the sequence to the maximum length. Default is False.
         'max_length' - maximum length of the sequence. If None (default), the value will be taken from the IR (where default value from original HF/GGUF model is stored).
         'padding_side' - side to pad the sequence, can be 'left' or 'right'. If None (default), the value will be taken from the IR (where default value from original HF/GGUF model is stored).
         'truncation' - whether to truncate the sequence to max_length. Default is False.
        Returns:
         TokenizedInputs object containing input_ids and attention_mask tensors.
        """
    @typing.overload
    def encode(self, prompts_1: collections.abc.Sequence[str], prompts_2: collections.abc.Sequence[str], add_special_tokens: bool = True, pad_to_max_length: bool = False, max_length: typing.SupportsInt | None = None, padding_side: str | None = None, truncation: bool = False) -> TokenizedInputs:
        """
        Encodes a list of prompts into tokenized inputs. The number of strings must be the same, or one of the inputs can contain one string.
        In the latter case, the single-string input will be broadcast into the shape of the other input, which is more efficient than repeating the string in pairs.)
        Args:
         'prompts_1' - list of prompts to encode
         'prompts_2' - list of prompts to encode
         'add_special_tokens' - whether to add special tokens like BOS, EOS, PAD. Default is True.
         'pad_to_max_length' - whether to pad the sequence to the maximum length. Default is False.
         'max_length' - maximum length of the sequence. If None (default), the value will be taken from the IR (where default value from original HF/GGUF model is stored).
         'padding_side' - side to pad the sequence, can be 'left' or 'right'. If None (default), the value will be taken from the IR (where default value from original HF/GGUF model is stored).
         'truncation' - whether to truncate the sequence to max_length. Default is False.
        Returns:
         TokenizedInputs object containing input_ids and attention_mask tensors.
        """
    @typing.overload
    def encode(self, prompts: list, add_special_tokens: bool = True, pad_to_max_length: bool = False, max_length: typing.SupportsInt | None = None, padding_side: str | None = None, truncation: bool = False) -> TokenizedInputs:
        """
        Encodes a list of paired prompts into tokenized inputs. Input format is same as for HF paired input [[prompt_1, prompt_2], ...].
        Args:
         'prompts' - list of prompts to encode\\n
         'add_special_tokens' - whether to add special tokens like BOS, EOS, PAD. Default is True.
         'pad_to_max_length' - whether to pad the sequence to the maximum length. Default is False.
         'max_length' - maximum length of the sequence. If None (default), the value will be taken from the IR (where default value from original HF/GGUF model is stored).
         'padding_side' - side to pad the sequence, can be 'left' or 'right'. If None (default), the value will be taken from the IR (where default value from original HF/GGUF model is stored).
         'truncation' - whether to truncate the sequence to max_length. Default is False.
        Returns:
         TokenizedInputs object containing input_ids and attention_mask tensors.
        """
    def get_bos_token(self) -> str:
        ...
    def get_bos_token_id(self) -> int:
        ...
    def get_eos_token(self) -> str:
        ...
    def get_eos_token_id(self) -> int:
        ...
    def get_original_chat_template(self) -> str:
        ...
    def get_pad_token(self) -> str:
        ...
    def get_pad_token_id(self) -> int:
        ...
    def get_vocab(self) -> dict:
        """
        Returns the vocabulary as a Python dictionary with bytes keys and integer values. 
                     Bytes are used for keys because not all vocabulary entries might be valid UTF-8 strings.
        """
    def get_vocab_vector(self) -> list[str]:
        """
        Returns the vocabulary as list of strings, where position of a string represents token ID.
        """
    def set_chat_template(self, chat_template: str) -> None:
        """
        Override a chat_template read from tokenizer_config.json.
        """
    def supports_paired_input(self) -> bool:
        """
        Returns true if the tokenizer supports paired input, false otherwise.
        """
class TorchGenerator(CppStdGenerator):
    """
    This class provides OpenVINO GenAI Generator wrapper for torch.Generator
    """
    def __init__(self, seed: typing.SupportsInt) -> None:
        ...
    def next(self) -> float:
        ...
    def randn_tensor(self, shape: openvino._pyopenvino.Shape) -> openvino._pyopenvino.Tensor:
        ...
    def seed(self, new_seed: typing.SupportsInt) -> None:
        ...
class UNet2DConditionModel:
    """
    UNet2DConditionModel class.
    """
    class Config:
        """
        This class is used for storing UNet2DConditionModel config.
        """
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def sample_size(self) -> int:
            ...
        @sample_size.setter
        def sample_size(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def time_cond_proj_dim(self) -> int:
            ...
        @time_cond_proj_dim.setter
        def time_cond_proj_dim(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
                    UNet2DConditionModel class
                    root_dir (os.PathLike): Model root directory.
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    UNet2DConditionModel class
                    root_dir (os.PathLike): Model root directory.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, model: UNet2DConditionModel) -> None:
        """
        UNet2DConditionModel model
                    UNet2DConditionModel class
                    model (UNet2DConditionModel): UNet2DConditionModel model
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: UNet2DConditionModel.Config, vae_scale_factor: typing.SupportsInt) -> None:
        """
                    UNet2DConditionModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (UNet2DConditionModel.Config): UNet2DConditionModel configuration.
                    vae_scale_factor (int): VAE scale factor.
        """
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: UNet2DConditionModel.Config, vae_scale_factor: typing.SupportsInt, device: str, **kwargs) -> None:
        """
                    UNet2DConditionModel class constructor.
                    model (str): Pre-read model.
                    weights (ov.Tensor): Pre-read model weights tensor.
                    config (UNet2DConditionModel.Config): UNet2DConditionModel configuration.
                    vae_scale_factor (int): VAE scale factor.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    @typing.overload
    def __init__(self, blob_tensor: openvino._pyopenvino.Tensor, config: UNet2DConditionModel.Config, vae_scale_factor: typing.SupportsInt, device: str, **kwargs) -> None:
        """
                    UNet2DConditionModel class constructor from blob tensor.
                    blob_tensor (ov.Tensor): Pre-read compiled model blob tensor.
                    config (UNet2DConditionModel.Config): UNet2DConditionModel configuration.
                    vae_scale_factor (int): VAE scale factor.
                    device (str): Device on which inference will be done.
                    kwargs: Device properties.
        """
    def compile(self, device: str, **kwargs) -> None:
        """
                        Compiles the model.
                        device (str): Device to run the model on (e.g., CPU, GPU).
                        kwargs: Device properties.
        """
    def do_classifier_free_guidance(self, guidance_scale: typing.SupportsFloat) -> bool:
        ...
    def export_model(self, export_path: os.PathLike | str | bytes) -> None:
        """
                        Exports compiled model to a specified directory. Can significantly reduce model load time, especially for large models.
                        export_path (os.PathLike): A path to a directory to export compiled model to.
        
                        Use `blob_path` property to load previously exported models.
        """
    def get_config(self) -> UNet2DConditionModel.Config:
        ...
    def infer(self, sample: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
    def reshape(self, batch_size: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, tokenizer_model_max_length: typing.SupportsInt) -> UNet2DConditionModel:
        ...
    def set_adapters(self, adapters: openvino_genai.py_openvino_genai.AdapterConfig | None) -> None:
        ...
    def set_hidden_states(self, tensor_name: str, encoder_hidden_states: openvino._pyopenvino.Tensor) -> None:
        ...
class VLLMParserWrapper(Parser):
    def __init__(self, py_parser: typing.Any) -> None:
        """
        Wraps a vLLM parser to be used out of the box in Python.
        """
class VLMDecodedResults(DecodedResults):
    """
    
        Structure to store resulting batched text outputs and scores for each batch.
        The first num_return_sequences elements correspond to the first batch element.
    
        Parameters:
        texts:            vector of resulting sequences.
        scores:           scores for each sequence.
        metrics:          performance metrics with tpot, ttft, etc. of type openvino_genai.VLMPerfMetrics.
        speech_result:    speech output of type openvino_genai.TalkerResults. VLMPipeline fills it only for LFM3-Omni
                          when talker_speech_config.return_audio is True; empty for other models. OmniPipeline also
                          fills it for Qwen3-Omni. Preview API: subject to change.
    """
    def __init__(self) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def full_token_ids(self) -> list[list[int]]:
        ...
    @property
    def intermediate_hidden_states(self) -> list[list[openvino._pyopenvino.Tensor]]:
        ...
    @property
    def perf_metrics(self) -> VLMPerfMetrics:
        ...
    @property
    def scores(self) -> list[float]:
        ...
    @property
    def speech_result(self) -> TalkerResults:
        ...
    @property
    def texts(self) -> list[str]:
        ...
class VLMPerfMetrics(PerfMetrics):
    """
    
        Structure with raw performance metrics for each generation before any statistics are calculated.
    
        :param get_prepare_embeddings_duration: Returns mean and standard deviation of embeddings preparation duration in milliseconds
        :type get_prepare_embeddings_duration: MeanStdPair
    
        :param get_vision_encoding_duration: Returns mean and standard deviation of vision encoding duration in milliseconds
        :type get_vision_encoding_duration: MeanStdPair
    
        :param get_audio_encoding_duration: Returns mean and standard deviation of audio encoding duration in milliseconds
        :type get_audio_encoding_duration: MeanStdPair
    
        :param get_text_embedding_duration: Returns mean and standard deviation of text embedding duration in milliseconds
        :type get_text_embedding_duration: MeanStdPair
    
        :param get_total_image_slice_count: Total number of image slices produced for the request.
        :type get_total_image_slice_count: int
    
        :param vlm_raw_metrics: VLM specific raw metrics
        :type VLMRawPerfMetrics:
    """
    def __add__(self, metrics: VLMPerfMetrics) -> VLMPerfMetrics:
        ...
    def __iadd__(self, right: VLMPerfMetrics) -> VLMPerfMetrics:
        ...
    def __init__(self) -> None:
        ...
    def get_audio_encoding_duration(self) -> MeanStdPair:
        ...
    def get_prepare_embeddings_duration(self) -> MeanStdPair:
        ...
    def get_text_embedding_duration(self) -> MeanStdPair:
        ...
    def get_total_image_slice_count(self) -> int:
        """
        Returns the total number of image slices processed for the request.
        An input image without explicit slicing metadata counts as one slice.
        """
    def get_vision_encoding_duration(self) -> MeanStdPair:
        ...
    @property
    def vlm_raw_metrics(self) -> VLMRawPerfMetrics:
        ...
class VLMPipeline(VLMPipelineBase):
    """
    This class is used for generation with VLMs
    """
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    VLMPipeline class constructor.
                    models_path (os.PathLike): Path to the folder with exported model files.
                    device (str): Device to run the model on (e.g., CPU, GPU). Default is 'CPU'.
                    kwargs: Device properties
        """
    @typing.overload
    def __init__(self, models: collections.abc.Mapping[str, tuple[str, openvino._pyopenvino.Tensor]], tokenizer: Tokenizer, config_dir_path: os.PathLike | str | bytes, device: str, generation_config: openvino_genai.py_openvino_genai.GenerationConfig | None = None, **kwargs) -> None:
        """
                    VLMPipeline class constructor.
                    models (dict[str, tuple[str, openvino.Tensor]]): A map where key is model name (e.g. "vision_embeddings", "text_embeddings", "language", "resampler")
                    tokenizer (Tokenizer): Genai Tokenizers.
                    config_dir_path (os.PathLike): Path to folder with model configs.
                    device (str): Device to run the model on (e.g., CPU, GPU). Default is 'CPU'.
                    generation_config (GenerationConfig | None): Device properties.
                    kwargs: Device properties
        """
    @typing.overload
    def generate(self, prompt: str, images: collections.abc.Sequence[openvino._pyopenvino.Tensor], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param prompt: Input prompt
            :type prompt: str
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param images: image or list of images
            :type images: list[ov.Tensor] or ov.Tensor
        
            :param videos: list of frames
            :type videos: list[ov.Tensor]
        
            :param audios: audio tensors, for models supporting audio input. Place with `<ov_genai_audio_N>`;
                prepended if untagged. In a chat, N is conversation-absolute: a second turn that adds one
                audio uses `<ov_genai_audio_1>`, not `<ov_genai_audio_0>`
            :type audios: list[ov.Tensor]
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type streamer: Callable[[str], bool], ov.genai.StreamerBase
        
            :param speech_streamer: callback or OmniSpeechStreamerBase to receive audio chunks during speech generation.
                Lambda receives ov.Tensor [1, 1, N_samples] and returns StreamingStatus (or bool/None).
            :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None], ov.genai.OmniSpeechStreamerBase
        
            :param audio_chunk_frames: number of codec frames per streaming chunk. Must be >= 1. The default 4 gives
                a first chunk of about 297ms and later chunks of 320ms with the standard Qwen3-Omni.
                Smaller values lower time-to-first-audio but spend more vocoder time per second of audio and can run
                slower than real time.
                Ignored when speech_streamer is not provided.
            :type audio_chunk_frames: int
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields,
                plus omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden
                states, so a Talker reading the other end can speak while text is still being generated.
                Requires the continuous batching backend and batch size 1.
            :type kwargs: dict
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    @typing.overload
    def generate(self, prompt: str, images: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param prompt: Input prompt
            :type prompt: str
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param images: image or list of images
            :type images: list[ov.Tensor] or ov.Tensor
        
            :param videos: list of frames
            :type videos: list[ov.Tensor]
        
            :param audios: audio tensors, for models supporting audio input. Place with `<ov_genai_audio_N>`;
                prepended if untagged. In a chat, N is conversation-absolute: a second turn that adds one
                audio uses `<ov_genai_audio_1>`, not `<ov_genai_audio_0>`
            :type audios: list[ov.Tensor]
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type streamer: Callable[[str], bool], ov.genai.StreamerBase
        
            :param speech_streamer: callback or OmniSpeechStreamerBase to receive audio chunks during speech generation.
                Lambda receives ov.Tensor [1, 1, N_samples] and returns StreamingStatus (or bool/None).
            :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None], ov.genai.OmniSpeechStreamerBase
        
            :param audio_chunk_frames: number of codec frames per streaming chunk. Must be >= 1. The default 4 gives
                a first chunk of about 297ms and later chunks of 320ms with the standard Qwen3-Omni.
                Smaller values lower time-to-first-audio but spend more vocoder time per second of audio and can run
                slower than real time.
                Ignored when speech_streamer is not provided.
            :type audio_chunk_frames: int
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields,
                plus omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden
                states, so a Talker reading the other end can speak while text is still being generated.
                Requires the continuous batching backend and batch size 1.
            :type kwargs: dict
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    @typing.overload
    def generate(self, prompt: str, videos: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param prompt: Input prompt
            :type prompt: str
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param images: image or list of images
            :type images: list[ov.Tensor] or ov.Tensor
        
            :param videos: list of frames
            :type videos: list[ov.Tensor]
        
            :param audios: audio tensors, for models supporting audio input. Place with `<ov_genai_audio_N>`;
                prepended if untagged. In a chat, N is conversation-absolute: a second turn that adds one
                audio uses `<ov_genai_audio_1>`, not `<ov_genai_audio_0>`
            :type audios: list[ov.Tensor]
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type streamer: Callable[[str], bool], ov.genai.StreamerBase
        
            :param speech_streamer: callback or OmniSpeechStreamerBase to receive audio chunks during speech generation.
                Lambda receives ov.Tensor [1, 1, N_samples] and returns StreamingStatus (or bool/None).
            :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None], ov.genai.OmniSpeechStreamerBase
        
            :param audio_chunk_frames: number of codec frames per streaming chunk. Must be >= 1. The default 4 gives
                a first chunk of about 297ms and later chunks of 320ms with the standard Qwen3-Omni.
                Smaller values lower time-to-first-audio but spend more vocoder time per second of audio and can run
                slower than real time.
                Ignored when speech_streamer is not provided.
            :type audio_chunk_frames: int
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields,
                plus omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden
                states, so a Talker reading the other end can speak while text is still being generated.
                Requires the continuous batching backend and batch size 1.
            :type kwargs: dict
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    @typing.overload
    def generate(self, prompt: str, image: openvino._pyopenvino.Tensor, generation_config: GenerationConfig, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param prompt: Input prompt
            :type prompt: str
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param images: image or list of images
            :type images: list[ov.Tensor] or ov.Tensor
        
            :param videos: list of frames
            :type videos: list[ov.Tensor]
        
            :param audios: audio tensors, for models supporting audio input. Place with `<ov_genai_audio_N>`;
                prepended if untagged. In a chat, N is conversation-absolute: a second turn that adds one
                audio uses `<ov_genai_audio_1>`, not `<ov_genai_audio_0>`
            :type audios: list[ov.Tensor]
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type streamer: Callable[[str], bool], ov.genai.StreamerBase
        
            :param speech_streamer: callback or OmniSpeechStreamerBase to receive audio chunks during speech generation.
                Lambda receives ov.Tensor [1, 1, N_samples] and returns StreamingStatus (or bool/None).
            :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None], ov.genai.OmniSpeechStreamerBase
        
            :param audio_chunk_frames: number of codec frames per streaming chunk. Must be >= 1. The default 4 gives
                a first chunk of about 297ms and later chunks of 320ms with the standard Qwen3-Omni.
                Smaller values lower time-to-first-audio but spend more vocoder time per second of audio and can run
                slower than real time.
                Ignored when speech_streamer is not provided.
            :type audio_chunk_frames: int
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields,
                plus omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden
                states, so a Talker reading the other end can speak while text is still being generated.
                Requires the continuous batching backend and batch size 1.
            :type kwargs: dict
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    @typing.overload
    def generate(self, prompt: str, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param prompt: Input prompt
            :type prompt: str
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to generate params.
        
            Expected parameters list:
            image: ov.Tensor - input image,
            images: list[ov.Tensor] - input images,
            videos: list[ov.Tensor] - input videos,
            audios: list[ov.Tensor] - audio tensors, for models supporting audio input. In a chat, `<ov_genai_audio_N>` indices are conversation-absolute,
            videos_metadata: list[VideoMetadata] - metadata for each video,
            generation_config: GenerationConfig,
            streamer: Callable[[str], bool], ov.genai.StreamerBase - streamer either as a lambda with a boolean returning flag whether generation should be stopped,
            speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None] or OmniSpeechStreamerBase - callback to receive audio chunks during speech generation,
            audio_chunk_frames: int - number of codec frames per streaming chunk (default 4, must be >= 1). Ignored when speech_streamer is not provided.
            omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden states. Requires the continuous batching backend and batch size 1.
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    @typing.overload
    def generate(self, history: ChatHistory, images: collections.abc.Sequence[openvino._pyopenvino.Tensor], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param history: Chat history
            :type history: ChatHistory
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param images: image or list of images
            :type images: list[ov.Tensor] or ov.Tensor
        
            :param videos: list of frames
            :type videos: list[ov.Tensor]
        
            :param audios: audio tensors, for models supporting audio input. Place with `<ov_genai_audio_N>`;
                prepended if untagged. In a chat, N is conversation-absolute: a second turn that adds one
                audio uses `<ov_genai_audio_1>`, not `<ov_genai_audio_0>`
            :type audios: list[ov.Tensor]
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type streamer: Callable[[str], bool], ov.genai.StreamerBase
        
            :param speech_streamer: callback or OmniSpeechStreamerBase to receive audio chunks during speech generation.
                Lambda receives ov.Tensor [1, 1, N_samples] and returns StreamingStatus (or bool/None).
            :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None], ov.genai.OmniSpeechStreamerBase
        
            :param audio_chunk_frames: number of codec frames per streaming chunk. Must be >= 1. The default 4 gives
                a first chunk of about 297ms and later chunks of 320ms with the standard Qwen3-Omni.
                Smaller values lower time-to-first-audio but spend more vocoder time per second of audio and can run
                slower than real time.
                Ignored when speech_streamer is not provided.
            :type audio_chunk_frames: int
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields,
                plus omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden
                states, so a Talker reading the other end can speak while text is still being generated.
                Requires the continuous batching backend and batch size 1.
            :type kwargs: dict
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    @typing.overload
    def generate(self, history: ChatHistory, images: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param history: Chat history
            :type history: ChatHistory
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param images: image or list of images
            :type images: list[ov.Tensor] or ov.Tensor
        
            :param videos: list of frames
            :type videos: list[ov.Tensor]
        
            :param audios: audio tensors, for models supporting audio input. Place with `<ov_genai_audio_N>`;
                prepended if untagged. In a chat, N is conversation-absolute: a second turn that adds one
                audio uses `<ov_genai_audio_1>`, not `<ov_genai_audio_0>`
            :type audios: list[ov.Tensor]
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type streamer: Callable[[str], bool], ov.genai.StreamerBase
        
            :param speech_streamer: callback or OmniSpeechStreamerBase to receive audio chunks during speech generation.
                Lambda receives ov.Tensor [1, 1, N_samples] and returns StreamingStatus (or bool/None).
            :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None], ov.genai.OmniSpeechStreamerBase
        
            :param audio_chunk_frames: number of codec frames per streaming chunk. Must be >= 1. The default 4 gives
                a first chunk of about 297ms and later chunks of 320ms with the standard Qwen3-Omni.
                Smaller values lower time-to-first-audio but spend more vocoder time per second of audio and can run
                slower than real time.
                Ignored when speech_streamer is not provided.
            :type audio_chunk_frames: int
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields,
                plus omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden
                states, so a Talker reading the other end can speak while text is still being generated.
                Requires the continuous batching backend and batch size 1.
            :type kwargs: dict
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    @typing.overload
    def generate(self, history: ChatHistory, videos: collections.abc.Sequence[openvino._pyopenvino.Tensor], generation_config: GenerationConfig, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param history: Chat history
            :type history: ChatHistory
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param images: image or list of images
            :type images: list[ov.Tensor] or ov.Tensor
        
            :param videos: list of frames
            :type videos: list[ov.Tensor]
        
            :param audios: audio tensors, for models supporting audio input. Place with `<ov_genai_audio_N>`;
                prepended if untagged. In a chat, N is conversation-absolute: a second turn that adds one
                audio uses `<ov_genai_audio_1>`, not `<ov_genai_audio_0>`
            :type audios: list[ov.Tensor]
        
            :param generation_config: generation_config
            :type generation_config: GenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped
            :type streamer: Callable[[str], bool], ov.genai.StreamerBase
        
            :param speech_streamer: callback or OmniSpeechStreamerBase to receive audio chunks during speech generation.
                Lambda receives ov.Tensor [1, 1, N_samples] and returns StreamingStatus (or bool/None).
            :type speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None], ov.genai.OmniSpeechStreamerBase
        
            :param audio_chunk_frames: number of codec frames per streaming chunk. Must be >= 1. The default 4 gives
                a first chunk of about 297ms and later chunks of 320ms with the standard Qwen3-Omni.
                Smaller values lower time-to-first-audio but spend more vocoder time per second of audio and can run
                slower than real time.
                Ignored when speech_streamer is not provided.
            :type audio_chunk_frames: int
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to GenerationConfig fields,
                plus omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden
                states, so a Talker reading the other end can speak while text is still being generated.
                Requires the continuous batching backend and batch size 1.
            :type kwargs: dict
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    @typing.overload
    def generate(self, history: ChatHistory, **kwargs) -> VLMDecodedResults:
        """
            Generates sequences for VLMs.
        
            :param history: Chat history
            :type history: ChatHistory
            For using media tags in prompt, see:
            https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/visual-processing/#use-media-tags-in-prompt
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to generate params.
        
            Expected parameters list:
            image: ov.Tensor - input image,
            images: list[ov.Tensor] - input images,
            videos: list[ov.Tensor] - input videos,
            audios: list[ov.Tensor] - audio tensors, for models supporting audio input. In a chat, `<ov_genai_audio_N>` indices are conversation-absolute,
            videos_metadata: list[VideoMetadata] - metadata for each video,
            generation_config: GenerationConfig,
            streamer: Callable[[str], bool], ov.genai.StreamerBase - streamer either as a lambda with a boolean returning flag whether generation should be stopped,
            speech_streamer: Callable[[ov.Tensor], StreamingStatus | bool | None] or OmniSpeechStreamerBase - callback to receive audio chunks during speech generation,
            audio_chunk_frames: int - number of codec frames per streaming chunk (default 4, must be >= 1). Ignored when speech_streamer is not provided.
            omni_streamer: OmniStreamerBase - sink for every decode step's tokens and thinker hidden states. Requires the continuous batching backend and batch size 1.
        
            :return: return results in decoded form
            :rtype: VLMDecodedResults
        """
    def get_generation_config(self) -> GenerationConfig:
        ...
    def get_tokenizer(self) -> Tokenizer:
        ...
    def set_chat_template(self, chat_template: str) -> None:
        ...
    def set_generation_config(self, config: GenerationConfig) -> None:
        ...
class VLMPipelineBase:
    """
    Abstract base of VLM-style pipelines.
    
            Subclass to plug a custom thinker into OmniPipeline via its dependency-injection
            constructor. A subclass must override generate(), get_tokenizer(), get_generation_config(),
            set_generation_config(), set_chat_template(), and the Qwen3-Omni capability queries
            supports_hidden_states_collection() and is_audio_output_enabled().
    
            When GenerationConfig.stream_text2speech is set, OmniPipeline calls generate() with an
            extra `omni_streamer` keyword argument (an OmniStreamerBase) that the subclass must feed
            with every decode step's tokens and hidden states and close with end() or abandon().
            Accept `omni_streamer=None` in the override to support it; a subclass without that
            parameter cannot be used with stream_text2speech.
    """
    def __init__(self) -> None:
        ...
    @typing.overload
    def generate(self, prompt: str, images: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], audios: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos_metadata: collections.abc.Sequence[VideoMetadata] = [], generation_config: GenerationConfig = ..., streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, omni_streamer: OmniStreamerBase = None) -> VLMDecodedResults:
        """
        Generate a VLM response from a prompt. Override in a subclass. With omni_streamer set, additionally push every decode step's tokens and thinker hidden states into it.
        """
    @typing.overload
    def generate(self, history: ChatHistory, images: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], audios: collections.abc.Sequence[openvino._pyopenvino.Tensor] = [], videos_metadata: collections.abc.Sequence[VideoMetadata] = [], generation_config: GenerationConfig = ..., streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, omni_streamer: OmniStreamerBase = None) -> VLMDecodedResults:
        """
        Generate a VLM response from a chat history. Override in a subclass. With omni_streamer set, additionally push every decode step's tokens and thinker hidden states into it.
        """
    @typing.overload
    def generate(self, prompt: str, **kwargs) -> VLMDecodedResults:
        """
        Generate a VLM response from a prompt plus a property bag: images, videos, audios, videos_metadata, generation_config, streamer, omni_streamer, or any GenerationConfig field as a keyword argument. Reduces to the typed generate() the subclass overrides.
        """
    @typing.overload
    def generate(self, history: ChatHistory, **kwargs) -> VLMDecodedResults:
        """
        Generate a VLM response from a chat history plus a property bag: images, videos, audios, videos_metadata, generation_config, streamer, omni_streamer, or any GenerationConfig field as a keyword argument. Reduces to the typed generate() the subclass overrides.
        """
    def get_generation_config(self) -> GenerationConfig:
        ...
    def get_tokenizer(self) -> Tokenizer:
        ...
    def is_audio_output_enabled(self) -> bool:
        ...
    def set_chat_template(self, chat_template: str) -> None:
        ...
    def set_generation_config(self, config: GenerationConfig) -> None:
        ...
    def supports_hidden_states_collection(self) -> bool:
        ...
class VLMRawPerfMetrics:
    """
    
        Structure with VLM specific raw performance metrics for each generation before any statistics are calculated.
    
        :param prepare_embeddings_durations: Durations of embeddings preparation.
        :type prepare_embeddings_durations: list[MicroSeconds]
    
        :param vision_encoding_durations: Durations of vision encoding.
        :type vision_encoding_durations: list[MicroSeconds]
    
        :param audio_encoding_durations: Durations of audio encoding.
        :type audio_encoding_durations: list[MicroSeconds]
    
        :param text_embedding_durations: Durations of text embedding.
        :type text_embedding_durations: list[MicroSeconds]
    
        :param per_image_slice_counts: Number of image slices processed for each input image.
        :type per_image_slice_counts: list[int]
    """
    def __init__(self) -> None:
        ...
    @property
    def audio_encoding_durations(self) -> list[float]:
        ...
    @property
    def per_image_slice_counts(self) -> list[int]:
        ...
    @property
    def prepare_embeddings_durations(self) -> list[float]:
        ...
    @property
    def text_embedding_durations(self) -> list[float]:
        ...
    @property
    def vision_encoding_durations(self) -> list[float]:
        ...
class VideoGenerationConfig:
    adapters: openvino_genai.py_openvino_genai.AdapterConfig | None
    generator: Generator
    negative_prompt: str | None
    taylorseer_config: openvino_genai.py_openvino_genai.TaylorSeerCacheConfig | None
    def __init__(self) -> None:
        ...
    @property
    def audio_guidance_rescale(self) -> float | None:
        ...
    @audio_guidance_rescale.setter
    def audio_guidance_rescale(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def audio_guidance_scale(self) -> float | None:
        ...
    @audio_guidance_scale.setter
    def audio_guidance_scale(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def audio_modality_scale(self) -> float | None:
        ...
    @audio_modality_scale.setter
    def audio_modality_scale(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def audio_stg_scale(self) -> float | None:
        ...
    @audio_stg_scale.setter
    def audio_stg_scale(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def decode_noise_scale(self) -> float | None:
        ...
    @decode_noise_scale.setter
    def decode_noise_scale(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def decode_timestep(self) -> float | None:
        ...
    @decode_timestep.setter
    def decode_timestep(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def frame_rate(self) -> float | None:
        ...
    @frame_rate.setter
    def frame_rate(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def guidance_rescale(self) -> float | None:
        ...
    @guidance_rescale.setter
    def guidance_rescale(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def guidance_scale(self) -> float:
        ...
    @guidance_scale.setter
    def guidance_scale(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def height(self) -> int:
        ...
    @height.setter
    def height(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def max_sequence_length(self) -> int:
        ...
    @max_sequence_length.setter
    def max_sequence_length(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def modality_scale(self) -> float | None:
        ...
    @modality_scale.setter
    def modality_scale(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def num_frames(self) -> int:
        ...
    @num_frames.setter
    def num_frames(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_inference_steps(self) -> int:
        ...
    @num_inference_steps.setter
    def num_inference_steps(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_videos_per_prompt(self) -> int:
        ...
    @num_videos_per_prompt.setter
    def num_videos_per_prompt(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def spatio_temporal_guidance_blocks(self) -> list[int] | None:
        ...
    @spatio_temporal_guidance_blocks.setter
    def spatio_temporal_guidance_blocks(self, arg0: collections.abc.Sequence[typing.SupportsInt] | None) -> None:
        ...
    @property
    def stg_scale(self) -> float | None:
        ...
    @stg_scale.setter
    def stg_scale(self, arg0: typing.SupportsFloat | None) -> None:
        ...
    @property
    def width(self) -> int:
        ...
    @width.setter
    def width(self, arg0: typing.SupportsInt) -> None:
        ...
class VideoGenerationPerfMetrics(ImageGenerationPerfMetrics):
    def __init__(self) -> None:
        ...
class VideoGenerationResult:
    @property
    def audio(self) -> openvino._pyopenvino.Tensor:
        ...
    @property
    def audio_sample_rate(self) -> int:
        ...
    @property
    def perf_metrics(self) -> VideoGenerationPerfMetrics:
        ...
    @property
    def video(self) -> openvino._pyopenvino.Tensor:
        ...
class VideoMetadata:
    """
    
        Structure with metadata describing the original video source.
        Controls video frames sampling before encoding.
    
        :param fps: Frame rate of the original video in frames per second. 0 means unknown.
        :type fps: float
    
        :param frames_indices: Indices of frames to sample from the provided video tensor.
        When empty (default), model-specific sampling is applied if defined, otherwise all frames are processed.
        When non-empty, only the specified frames are extracted and model-specific sampling logic is skipped (if any).
        :type frames_indices: list[int]
    """
    def __init__(self) -> None:
        ...
    @property
    def fps(self) -> float:
        ...
    @fps.setter
    def fps(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def frames_indices(self) -> list[int]:
        ...
    @frames_indices.setter
    def frames_indices(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
        ...
class WhisperDecodedResultChunk:
    """
    
        Structure to store decoded text with corresponding timestamps
    
        :param start_ts chunk start time in seconds
        :param end_ts   chunk end time in seconds
        :param text     chunk text
    """
    def __init__(self) -> None:
        ...
    @property
    def end_ts(self) -> float:
        ...
    @property
    def start_ts(self) -> float:
        ...
    @property
    def text(self) -> str:
        ...
class WhisperDecodedResults:
    """
    
        Structure to store resulting text outputs and scores.
    
        Parameters:
        texts:              vector of resulting sequences.
        scores:             scores for each sequence.
        language:           detected language for the input audio, e.g. "en".
        perf_metrics:       performance metrics with tpot, ttft, etc. of type ov::genai::WhisperPerfMetrics.
        chunks:             optional chunks of resulting sequences with timestamps
        avg_logprobs:       average log-probability of generated tokens. avg_logprobs[i] corresponds to texts[i] and holds
                            one entry per processing window in decoding order. Set only when return_avg_logprob is True.
                            Entries do not map directly to chunks.
        no_speech_probs:    set only when return_no_speech_prob is True: no-speech probabilities indexed by
                            [audio][window]. Entries can't be mapped to chunks.
    """
    def __str__(self) -> str:
        ...
    @property
    def avg_logprobs(self) -> list[list[float]] | None:
        ...
    @property
    def chunks(self) -> list[WhisperDecodedResultChunk] | None:
        ...
    @property
    def language(self) -> str:
        ...
    @property
    def no_speech_probs(self) -> list[list[float]] | None:
        ...
    @property
    def perf_metrics(self) -> WhisperPerfMetrics:
        ...
    @property
    def scores(self) -> list[float]:
        ...
    @property
    def texts(self) -> list[str]:
        ...
    @property
    def words(self) -> list[WhisperWordTiming] | None:
        ...
class WhisperGenerationConfig(GenerationConfig):
    """
    
        WhisperGenerationConfig
        
        Whisper specific parameters:
        :param decoder_start_token_id: Corresponds to the ”<|startoftranscript|>” token.
        :type decoder_start_token_id: int
    
        :param pad_token_id: Padding token id.
        :type pad_token_id: int
    
        :param translate_token_id: Translate token id.
        :type translate_token_id: int
    
        :param transcribe_token_id: Transcribe token id.
        :type transcribe_token_id: int
    
        :param no_timestamps_token_id: No timestamps token id.
        :type no_timestamps_token_id: int
    
        :param prev_sot_token_id: Corresponds to the ”<|startofprev|>” token.
        :type prev_sot_token_id: int
    
        :param is_multilingual:
        :type is_multilingual: bool
    
        :param begin_suppress_tokens: A list containing tokens that will be suppressed at the beginning of the sampling process.
        :type begin_suppress_tokens: list[int]
    
        :param suppress_tokens: A list containing the non-speech tokens that will be suppressed during generation.
        :type suppress_tokens: list[int]
    
        :param language: Language to use for generation. In the form of `en`, `<|en|>`.
                         You can find all the possible language tokens in the generation_config.json lang_to_id dictionary.
        :type language: Optional[str]
    
        :param lang_to_id: Language token to token_id map. Initialized from the generation_config.json lang_to_id dictionary.
        :type lang_to_id: dict[str, int]
    
        :param task: Task to use for generation, either “translate” or “transcribe”
        :type task: int
    
        :param return_timestamps: If `true` the pipeline will return timestamps along the text for *segments* of words in the text.
                           For instance, if you get
                           WhisperDecodedResultChunk
                               start_ts = 0.5
                               end_ts = 1.5
                               text = " Hi there!"
                           then it means the model predicts that the segment "Hi there!" was spoken after `0.5` and before `1.5` seconds.
                           Note that a segment of text refers to a sequence of one or more words, rather than individual words.
        :type return_timestamps: bool
    
        :param word_timestamps: If `true` the pipeline will return word-level timestamps.
                                When enabled word_timestamps=True property should be passed to WhisperPipeline constructor:
                                WhisperPipeline("model_path", "CPU", word_timestamps=True);
        :type word_timestamps: bool
    
        :param return_avg_logprob: If True, report the average log-probability of the generated tokens for each
                                   processing window in WhisperDecodedResults.avg_logprobs[i]. If the window ends with the
                                   end-of-transcript (EOT) token, EOT is included in the average; otherwise the sum is
                                   divided by the number of generated tokens plus one. Not supported with beam search,
                                   stop_strings, ignore_eos, or NPU.
        :type return_avg_logprob: bool
    
        :param return_no_speech_prob: If True, report in no_speech_probs[audio][window] the probability of Whisper's no-speech
                                      token at the start-of-transcript position of each processing window, before token
                                      suppression or timestamp rules. Not supported by the current NPU integration.
        :type return_no_speech_prob: bool
    
        :param alignment_heads: Encoder attention alignment heads used for word-level timestamps prediction. Each pair represents (layer_index, head_index).
        :type alignment_heads: list[tuple[int, int]]
    
        :param initial_prompt: Initial prompt tokens passed as a previous transcription (after `<|startofprev|>` token) to the first processing
        window. Can be used to steer the model to use particular spellings or styles.
    
        Example:
          auto result = pipeline.generate(raw_speech);
          //  He has gone and gone for good answered Paul Icrom who...
    
          auto result = pipeline.generate(raw_speech, ov::genai::initial_prompt("Polychrome"));
          //  He has gone and gone for good answered Polychrome who...
        :type initial_prompt: Optional[str]
    
        :param hotwords:  Hotwords tokens passed as a previous transcription (after `<|startofprev|>` token) to the all processing windows.
        Can be used to steer the model to use particular spellings or styles.
    
        Example:
          auto result = pipeline.generate(raw_speech);
          //  He has gone and gone for good answered Paul Icrom who...
    
          auto result = pipeline.generate(raw_speech, ov::genai::hotwords("Polychrome"));
          //  He has gone and gone for good answered Polychrome who...
        :type hotwords: Optional[str]
    
        Generic parameters:
        max_length:    the maximum length the generated tokens can have. Corresponds to the length of the input prompt +
                       max_new_tokens. Its effect is overridden by `max_new_tokens`, if also set.
        max_new_tokens: the maximum numbers of tokens to generate, excluding the number of tokens in the prompt. max_new_tokens has priority over max_length.
        min_new_tokens: set 0 probability for eos_token_id for the first eos_token_id generated tokens.
        ignore_eos:    if set to true, then generation will not stop even if <eos> token is met.
        eos_token_id:  token_id of <eos> (end of sentence)
        stop_strings: a set of strings that will cause pipeline to stop generating further tokens.
        include_stop_str_in_output: if set to true stop string that matched generation will be included in generation output (default: false)
        stop_token_ids: a set of tokens that will cause pipeline to stop generating further tokens.
        echo:           if set to true, the model will echo the prompt in the output.
        logprobs:       if greater than 0, the log-probability of each generated token is computed, if set to 0, logprobs are not computed and value 0.0 is returned.
                        Any logprobs > 1 is treated as logprobs == 1. (default: 0).
    
        repetition_penalty: the parameter for repetition penalty. 1.0 means no penalty.
        presence_penalty: reduces absolute log prob if the token was generated at least once.
        frequency_penalty: reduces absolute log prob as many times as the token was generated.
    
        Beam search specific parameters:
        num_beams:         number of beams for beam search. 1 disables beam search.
        num_beam_groups:   number of groups to divide `num_beams` into in order to ensure diversity among different groups of beams.
        diversity_penalty: value is subtracted from a beam's score if it generates the same token as any beam from other group at a particular time.
        length_penalty:    exponential penalty to the length that is used with beam-based generation. It is applied as an exponent to
            the sequence length, which in turn is used to divide the score of the sequence. Since the score is the log
            likelihood of the sequence (i.e. negative), length_penalty > 0.0 promotes longer sequences, while
            length_penalty < 0.0 encourages shorter sequences.
        num_return_sequences: the number of sequences to return for grouped beam search decoding.
        no_repeat_ngram_size: if set to int > 0, all ngrams of that size can only occur once.
        stop_criteria:        controls the stopping condition for grouped beam search. It accepts the following values:
            "openvino_genai.StopCriteria.EARLY", where the generation stops as soon as there are `num_beams` complete candidates;
            "openvino_genai.StopCriteria.HEURISTIC" is applied and the generation stops when is it very unlikely to find better candidates;
            "openvino_genai.StopCriteria.NEVER", where the beam search procedure only stops when there cannot be better candidates (canonical beam search algorithm).
    
        Random sampling parameters:
        temperature:        the value used to modulate token probabilities for random sampling.
        top_p:              if set to float < 1, only the smallest set of most probable tokens with probabilities that add up to top_p or higher are kept for generation.
        top_k:              the number of highest probability vocabulary tokens to keep for top-k-filtering.
        do_sample:          whether or not to use multinomial random sampling that add up to `top_p` or higher are kept.
        num_return_sequences: the number of sequences to generate from a single prompt.
    """
    hotwords: str | None
    initial_prompt: str | None
    is_multilingual: bool
    language: str | None
    return_avg_logprob: bool
    return_no_speech_prob: bool
    return_timestamps: bool
    task: str | None
    word_timestamps: bool
    @typing.overload
    def __init__(self, json_path: os.PathLike | str | bytes) -> None:
        """
        path where generation_config.json is stored
        """
    @typing.overload
    def __init__(self, **kwargs) -> None:
        ...
    def update_generation_config(self, **kwargs) -> None:
        ...
    @property
    def alignment_heads(self) -> list[tuple[int, int]]:
        ...
    @alignment_heads.setter
    def alignment_heads(self, arg0: collections.abc.Sequence[tuple[typing.SupportsInt, typing.SupportsInt]]) -> None:
        ...
    @property
    def begin_suppress_tokens(self) -> list[int]:
        ...
    @begin_suppress_tokens.setter
    def begin_suppress_tokens(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
        ...
    @property
    def decoder_start_token_id(self) -> int:
        ...
    @decoder_start_token_id.setter
    def decoder_start_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def lang_to_id(self) -> dict[str, int]:
        ...
    @lang_to_id.setter
    def lang_to_id(self, arg0: collections.abc.Mapping[str, typing.SupportsInt]) -> None:
        ...
    @property
    def max_initial_timestamp_index(self) -> int:
        ...
    @max_initial_timestamp_index.setter
    def max_initial_timestamp_index(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def no_timestamps_token_id(self) -> int:
        ...
    @no_timestamps_token_id.setter
    def no_timestamps_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def pad_token_id(self) -> int:
        ...
    @pad_token_id.setter
    def pad_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def prev_sot_token_id(self) -> int:
        ...
    @prev_sot_token_id.setter
    def prev_sot_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def suppress_tokens(self) -> list[int]:
        ...
    @suppress_tokens.setter
    def suppress_tokens(self, arg0: collections.abc.Sequence[typing.SupportsInt]) -> None:
        ...
    @property
    def transcribe_token_id(self) -> int:
        ...
    @transcribe_token_id.setter
    def transcribe_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def translate_token_id(self) -> int:
        ...
    @translate_token_id.setter
    def translate_token_id(self, arg0: typing.SupportsInt) -> None:
        ...
class WhisperPerfMetrics(PerfMetrics):
    """
    
        Structure with raw performance metrics for each generation before any statistics are calculated.
    
        :param get_features_extraction_duration: Returns mean and standard deviation of features extraction duration in milliseconds
        :type get_features_extraction_duration: MeanStdPair
    
        :param get_word_level_timestamps_processing_duration: Returns mean and standard deviation of word-level timestamps processing duration in milliseconds
        :type get_word_level_timestamps_processing_duration: MeanStdPair
    
        :param get_encode_inference_duration: Returns mean and standard deviation of encoder inference duration in milliseconds.
        :type get_encode_inference_duration: MeanStdPair
    
        :param get_decode_inference_duration: Returns mean and standard deviation of decoder inference duration per token in milliseconds.
        :type get_decode_inference_duration: MeanStdPair
    
        :param whisper_raw_metrics: Whisper specific raw metrics
        :type WhisperRawPerfMetrics:
    """
    def __add__(self, metrics: WhisperPerfMetrics) -> WhisperPerfMetrics:
        ...
    def __iadd__(self, right: WhisperPerfMetrics) -> WhisperPerfMetrics:
        ...
    def __init__(self) -> None:
        ...
    def get_decode_inference_duration(self) -> MeanStdPair:
        ...
    def get_encode_inference_duration(self) -> MeanStdPair:
        ...
    def get_features_extraction_duration(self) -> MeanStdPair:
        ...
    def get_word_level_timestamps_processing_duration(self) -> MeanStdPair:
        ...
    @property
    def whisper_raw_metrics(self) -> WhisperRawPerfMetrics:
        ...
class WhisperPipeline:
    """
    Automatic speech recognition pipeline
    """
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
                    WhisperPipeline class constructor.
                    models_path (os.PathLike): Path to the model file.
                    device (str): Device to run the model on (e.g., CPU, GPU).
        """
    def generate(self, raw_speech_input: collections.abc.Sequence[typing.SupportsFloat], generation_config: openvino_genai.py_openvino_genai.WhisperGenerationConfig | None = None, streamer: collections.abc.Callable[[str], int | None] | openvino_genai.py_openvino_genai.StreamerBase | None = None, **kwargs) -> WhisperDecodedResults:
        """
            High level generate that receives raw speech as a vector of floats and returns decoded output.
        
            :param raw_speech_input: inputs in the form of list of floats. Required to be normalized to near [-1, 1] range and have 16k Hz sampling rate.
            :type raw_speech_input: list[float]
        
            :param generation_config: generation_config
            :type generation_config: WhisperGenerationConfig or a dict
        
            :param streamer: streamer either as a lambda with a boolean returning flag whether generation should be stopped.
                             Streamer supported for short-form audio (< 30 seconds) with `return_timestamps=False` only
            :type : Callable[[str], bool], ov.genai.StreamerBase
        
            :param kwargs: arbitrary keyword arguments with keys corresponding to WhisperGenerationConfig fields.
            :type : dict
        
            :return: return results in decoded form
            :rtype: WhisperDecodedResults
         
         
            WhisperGenerationConfig
            
            Whisper specific parameters:
            :param decoder_start_token_id: Corresponds to the ”<|startoftranscript|>” token.
            :type decoder_start_token_id: int
        
            :param pad_token_id: Padding token id.
            :type pad_token_id: int
        
            :param translate_token_id: Translate token id.
            :type translate_token_id: int
        
            :param transcribe_token_id: Transcribe token id.
            :type transcribe_token_id: int
        
            :param no_timestamps_token_id: No timestamps token id.
            :type no_timestamps_token_id: int
        
            :param prev_sot_token_id: Corresponds to the ”<|startofprev|>” token.
            :type prev_sot_token_id: int
        
            :param is_multilingual:
            :type is_multilingual: bool
        
            :param begin_suppress_tokens: A list containing tokens that will be suppressed at the beginning of the sampling process.
            :type begin_suppress_tokens: list[int]
        
            :param suppress_tokens: A list containing the non-speech tokens that will be suppressed during generation.
            :type suppress_tokens: list[int]
        
            :param language: Language to use for generation. In the form of `en`, `<|en|>`.
                             You can find all the possible language tokens in the generation_config.json lang_to_id dictionary.
            :type language: Optional[str]
        
            :param lang_to_id: Language token to token_id map. Initialized from the generation_config.json lang_to_id dictionary.
            :type lang_to_id: dict[str, int]
        
            :param task: Task to use for generation, either “translate” or “transcribe”
            :type task: int
        
            :param return_timestamps: If `true` the pipeline will return timestamps along the text for *segments* of words in the text.
                               For instance, if you get
                               WhisperDecodedResultChunk
                                   start_ts = 0.5
                                   end_ts = 1.5
                                   text = " Hi there!"
                               then it means the model predicts that the segment "Hi there!" was spoken after `0.5` and before `1.5` seconds.
                               Note that a segment of text refers to a sequence of one or more words, rather than individual words.
            :type return_timestamps: bool
        
            :param word_timestamps: If `true` the pipeline will return word-level timestamps.
                                    When enabled word_timestamps=True property should be passed to WhisperPipeline constructor:
                                    WhisperPipeline("model_path", "CPU", word_timestamps=True);
            :type word_timestamps: bool
        
            :param return_avg_logprob: If True, report the average log-probability of the generated tokens for each
                                       processing window in WhisperDecodedResults.avg_logprobs[i]. If the window ends with the
                                       end-of-transcript (EOT) token, EOT is included in the average; otherwise the sum is
                                       divided by the number of generated tokens plus one. Not supported with beam search,
                                       stop_strings, ignore_eos, or NPU.
            :type return_avg_logprob: bool
        
            :param return_no_speech_prob: If True, report in no_speech_probs[audio][window] the probability of Whisper's no-speech
                                          token at the start-of-transcript position of each processing window, before token
                                          suppression or timestamp rules. Not supported by the current NPU integration.
            :type return_no_speech_prob: bool
        
            :param alignment_heads: Encoder attention alignment heads used for word-level timestamps prediction. Each pair represents (layer_index, head_index).
            :type alignment_heads: list[tuple[int, int]]
        
            :param initial_prompt: Initial prompt tokens passed as a previous transcription (after `<|startofprev|>` token) to the first processing
            window. Can be used to steer the model to use particular spellings or styles.
        
            Example:
              auto result = pipeline.generate(raw_speech);
              //  He has gone and gone for good answered Paul Icrom who...
        
              auto result = pipeline.generate(raw_speech, ov::genai::initial_prompt("Polychrome"));
              //  He has gone and gone for good answered Polychrome who...
            :type initial_prompt: Optional[str]
        
            :param hotwords:  Hotwords tokens passed as a previous transcription (after `<|startofprev|>` token) to the all processing windows.
            Can be used to steer the model to use particular spellings or styles.
        
            Example:
              auto result = pipeline.generate(raw_speech);
              //  He has gone and gone for good answered Paul Icrom who...
        
              auto result = pipeline.generate(raw_speech, ov::genai::hotwords("Polychrome"));
              //  He has gone and gone for good answered Polychrome who...
            :type hotwords: Optional[str]
        
            Generic parameters:
            max_length:    the maximum length the generated tokens can have. Corresponds to the length of the input prompt +
                           max_new_tokens. Its effect is overridden by `max_new_tokens`, if also set.
            max_new_tokens: the maximum numbers of tokens to generate, excluding the number of tokens in the prompt. max_new_tokens has priority over max_length.
            min_new_tokens: set 0 probability for eos_token_id for the first eos_token_id generated tokens.
            ignore_eos:    if set to true, then generation will not stop even if <eos> token is met.
            eos_token_id:  token_id of <eos> (end of sentence)
            stop_strings: a set of strings that will cause pipeline to stop generating further tokens.
            include_stop_str_in_output: if set to true stop string that matched generation will be included in generation output (default: false)
            stop_token_ids: a set of tokens that will cause pipeline to stop generating further tokens.
            echo:           if set to true, the model will echo the prompt in the output.
            logprobs:       if greater than 0, the log-probability of each generated token is computed, if set to 0, logprobs are not computed and value 0.0 is returned.
                            Any logprobs > 1 is treated as logprobs == 1. (default: 0).
        
            repetition_penalty: the parameter for repetition penalty. 1.0 means no penalty.
            presence_penalty: reduces absolute log prob if the token was generated at least once.
            frequency_penalty: reduces absolute log prob as many times as the token was generated.
        
            Beam search specific parameters:
            num_beams:         number of beams for beam search. 1 disables beam search.
            num_beam_groups:   number of groups to divide `num_beams` into in order to ensure diversity among different groups of beams.
            diversity_penalty: value is subtracted from a beam's score if it generates the same token as any beam from other group at a particular time.
            length_penalty:    exponential penalty to the length that is used with beam-based generation. It is applied as an exponent to
                the sequence length, which in turn is used to divide the score of the sequence. Since the score is the log
                likelihood of the sequence (i.e. negative), length_penalty > 0.0 promotes longer sequences, while
                length_penalty < 0.0 encourages shorter sequences.
            num_return_sequences: the number of sequences to return for grouped beam search decoding.
            no_repeat_ngram_size: if set to int > 0, all ngrams of that size can only occur once.
            stop_criteria:        controls the stopping condition for grouped beam search. It accepts the following values:
                "openvino_genai.StopCriteria.EARLY", where the generation stops as soon as there are `num_beams` complete candidates;
                "openvino_genai.StopCriteria.HEURISTIC" is applied and the generation stops when is it very unlikely to find better candidates;
                "openvino_genai.StopCriteria.NEVER", where the beam search procedure only stops when there cannot be better candidates (canonical beam search algorithm).
        
            Random sampling parameters:
            temperature:        the value used to modulate token probabilities for random sampling.
            top_p:              if set to float < 1, only the smallest set of most probable tokens with probabilities that add up to top_p or higher are kept for generation.
            top_k:              the number of highest probability vocabulary tokens to keep for top-k-filtering.
            do_sample:          whether or not to use multinomial random sampling that add up to `top_p` or higher are kept.
            num_return_sequences: the number of sequences to generate from a single prompt.
        """
    def get_generation_config(self) -> WhisperGenerationConfig:
        ...
    def get_tokenizer(self) -> Tokenizer:
        ...
    def set_generation_config(self, config: WhisperGenerationConfig) -> None:
        ...
class WhisperRawPerfMetrics:
    """
    
        Structure with whisper specific raw performance metrics for each generation before any statistics are calculated.
    
        :param features_extraction_durations: Duration for each features extraction call.
        :type features_extraction_durations: list[MicroSeconds]
    
        :param word_level_timestamps_processing_durations: Duration for each word-level timestamps processing call.
        :type word_level_timestamps_processing_durations: list[MicroSeconds]
    
        :param encode_inference_durations: Duration for each encoder inference call in microseconds.
        :type encode_inference_durations: list[float]
    
        :param decode_inference_durations: Duration for each decoder inference call during token generation in microseconds.
        :type decode_inference_durations: list[float]
    """
    def __init__(self) -> None:
        ...
    @property
    def decode_inference_durations(self) -> list[float]:
        ...
    @property
    def encode_inference_durations(self) -> list[float]:
        ...
    @property
    def features_extraction_durations(self) -> list[float]:
        ...
    @property
    def word_level_timestamps_processing_durations(self) -> list[float]:
        ...
class WhisperWordTiming:
    """
    Structure to store word-level timestamps
    """
    def __init__(self) -> None:
        ...
    @property
    def end_ts(self) -> float:
        ...
    @property
    def start_ts(self) -> float:
        ...
    @property
    def token_ids(self) -> list[int]:
        ...
    @property
    def word(self) -> str:
        ...
class ZImageTransformer2DModel:
    """
    ZImageTransformer2DModel class.
    """
    class Config:
        def __init__(self, config_path: os.PathLike | str | bytes) -> None:
            ...
        @property
        def in_channels(self) -> int:
            ...
        @in_channels.setter
        def in_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def out_channels(self) -> int:
            ...
        @out_channels.setter
        def out_channels(self, arg0: typing.SupportsInt) -> None:
            ...
        @property
        def sample_size(self) -> int:
            ...
        @sample_size.setter
        def sample_size(self, arg0: typing.SupportsInt) -> None:
            ...
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes) -> None:
        """
        Model root directory
        """
    @typing.overload
    def __init__(self, root_dir: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        """
        Device on which inference will be done
        """
    @typing.overload
    def __init__(self, model: ZImageTransformer2DModel) -> None:
        ...
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: ZImageTransformer2DModel.Config, vae_scale_factor: typing.SupportsInt) -> None:
        ...
    @typing.overload
    def __init__(self, model: str, weights: openvino._pyopenvino.Tensor, config: ZImageTransformer2DModel.Config, vae_scale_factor: typing.SupportsInt, device: str, **kwargs) -> None:
        ...
    def compile(self, device: str, **kwargs) -> None:
        ...
    def get_config(self) -> ZImageTransformer2DModel.Config:
        ...
    def reshape(self, batch_size: typing.SupportsInt, height: typing.SupportsInt, width: typing.SupportsInt, tokenizer_model_max_length: typing.SupportsInt) -> ZImageTransformer2DModel:
        ...
    def set_hidden_states(self, tensor_name: str, encoder_hidden_states: openvino._pyopenvino.Tensor) -> None:
        ...
    def step(self, sample: openvino._pyopenvino.Tensor, timestep: openvino._pyopenvino.Tensor, encoder_hidden_states: openvino._pyopenvino.Tensor) -> openvino._pyopenvino.Tensor:
        ...
def draft_model(models_path: os.PathLike | str | bytes, device: str = '', **kwargs) -> openvino._pyopenvino.OVAny:
    """
    device on which inference will be performed
    """
def get_version() -> str:
    """
    OpenVINO GenAI version
    """
