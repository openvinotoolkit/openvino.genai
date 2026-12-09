// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/functional.h>

#include "openvino/genai/cache_eviction.hpp"
#include "openvino/genai/cache_offload.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/sparse_attention.hpp"
#include "tokenizer/tokenizers_path.hpp"

#include "py_utils.hpp"

namespace py = pybind11;
namespace pyutils = ov::genai::pybind::utils;

using ov::genai::AggregationMode;
using ov::genai::SparseAttentionMode;
using ov::genai::CacheEvictionConfig;
using ov::genai::CacheOffloadConfig;
using ov::genai::CacheOffloadWritePolicy;
using ov::genai::CacheStorePluginConfig;
using ov::genai::SparseAttentionConfig;
using ov::genai::ContinuousBatchingPipeline;
using ov::genai::GenerationResult;
using ov::genai::EncodedGenerationResult;
using ov::genai::GenerationHandleImpl;
using ov::genai::GenerationOutput;
using ov::genai::GenerationFinishReason;
using ov::genai::GenerationStatus;
using ov::genai::SchedulerConfig;
using ov::genai::LinearAttentionCheckpointMode;
using ov::genai::PipelineMetrics;
using ov::genai::KVCrushAnchorPointMode;
using ov::genai::KVCrushConfig;
using ov::genai::ChatHistory;
using ov::genai::AdaptiveRKVConfig;
using ov::genai::VideoMetadata;

namespace {

auto cache_eviction_config_docstring = R"(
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
)";

auto sparse_attention_config_docstring = R"(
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
)";
auto cache_offload_config_docstring = R"(
    Configuration of the tiered KV / linear attention cache offload. Setting SchedulerConfig.cache_offload enables it.

    Offloaded blocks are rediscovered through the prefix-cache block hash, so offload requires
    SchedulerConfig.enable_prefix_caching and is currently not supported together with
    SchedulerConfig.use_cache_eviction, SchedulerConfig.use_sparse_attention, or models whose
    sparse attention keeps index caches per block (QSA). A model with linear attention layers offloads those too,
    out of the same budget.

    The built-in host DRAM tier is not implemented yet: dram_cache_capacity_gb is only honored by a plugin that
    advertises OV_KVCACHE_CAP_DRAM_TIER, and is otherwise ignored with a warning when an SSD tier is configured.

    The properties plugin and SchedulerConfig.cache_offload return a copy: assign the edited copy back to change them.

    Parameters:
    :param write_policy: when blocks are written to the store: ON_EVICT (default) writes the blocks that are about to be
        overwritten in device memory, WRITE_THROUGH also writes every block right after the forward pass that completed it.
    :type write_policy: openvino_genai.CacheOffloadWritePolicy

    :param dram_cache_capacity_gb: upper bound of the DRAM tier in GiB (fractions allowed). 0 disables the tier.
    :type dram_cache_capacity_gb: float

    :param ssd_cache_capacity_gb: upper bound of the SSD tier in GiB (fractions allowed). 0 disables the tier.
    :type ssd_cache_capacity_gb: float

    :param kv_cache_dir: existing, writable directory of the SSD tier. Required when ssd_cache_capacity_gb is greater than
        0 and must be empty otherwise.
    :type kv_cache_dir: str

    :param reuse_ssd_cache: whether the cache an earlier run left in kv_cache_dir for the same model is loaded (True,
        default) or purged when the store is opened (False).
    :type reuse_ssd_cache: bool

    :param plugin: a third-party store plugin; None uses the in-tree store.
    :type plugin: openvino_genai.CacheStorePluginConfig | None
)";

auto cache_store_plugin_config_docstring = R"(
    A third-party KV cache store plugin. Setting CacheOffloadConfig.plugin with a non-empty library_path is the explicit
    opt-in to load that library. A failure to load, handshake, open or purge it raises when the pipeline is created.

    Parameters:
    :param library_path: path to the plugin shared library. Must not be empty.
    :type library_path: str

    :param provider_name: provider to select from the plugin module. Empty uses the module's first provider.
    :type provider_name: str

    :param debug_log_path: directory for the debug logs of the plugin. Empty: none.
    :type debug_log_path: str

    :param timeout_ms: longest wait for one asynchronous batch of the plugin, in milliseconds. A batch that is not done
        by then is cancelled and counted as a cache miss. Must be greater than 0.
    :type timeout_ms: int

    :param properties: plugin-specific settings handed to the plugin when it opens a store.
    :type properties: dict[str, str]
)";
auto scheduler_config_docstring = R"(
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
                                With linear_attention_checkpoint_mode MESSAGE_BOUNDARY the interval sets the memory
                                for saved states instead of their positions: one saved state per interval of KV cache capacity.
    linear_attention_checkpoint_mode: where hybrid (linear-attention) models save their linear-attention state for
                                prefix caching, LinearAttentionCheckpointMode.INTERVAL (default) or MESSAGE_BOUNDARY.
                                MESSAGE_BOUNDARY requires enable_prefix_caching.
    dynamic_split_fuse:         whether to split prompt / generate to different scheduling phases.

    vLLM-like settings:
    max_num_seqs:               max number of scheduled sequences (you can think of it as "max batch size").
    enable_prefix_caching:      Enable caching of KV-blocks.
        When turned on all previously calculated KV-caches are kept in memory for future usages.
        KV-caches can be overridden if KV-cache limit is reached, but blocks are not released.
        This results in more RAM usage, maximum RAM usage is determined by cache_size or num_kv_blocks parameters.
        When turned off only KV-cache required for batch calculation is kept in memory and
        when a sequence has finished generation its cache is released.
    share_in_flight_prefix:     Compute a shared prompt prefix once for requests that run at the same time.
        A new request whose next prompt blocks are being computed by another running request waits, without
        taking token budget or KV blocks, and reuses those blocks from the prefix cache as they are computed.
        Requires enable_prefix_caching.
    use_cache_eviction:         Whether to use cache eviction during generation.
    cache_eviction_config       Cache eviction configuration struct.
    use_sparse_attention        Whether to use sparse attention during prefill.
    sparse_attention_config     Sparse attention configuration struct.
)";

auto generation_result_docstring = R"(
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
)";

auto pipeline_metrics_docstring = R"(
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

    :param la_peak_pool_blocks: High-water mark of the linear-attention pool size, including free blocks.
    :type la_peak_pool_blocks: int

    :param offload_kv_blocks_stored: KV cache offload: KV blocks written to the store since the pipeline started.
    :type offload_kv_blocks_stored: int

    :param offload_kv_blocks_loaded: KV cache offload: KV blocks read back from the store into device memory.
    :type offload_kv_blocks_loaded: int

    :param offload_la_blocks_stored: KV cache offload: linear-attention states written to the store.
    :type offload_la_blocks_stored: int

    :param offload_la_blocks_loaded: KV cache offload: linear-attention states read back from the store.
    :type offload_la_blocks_loaded: int

    :param offload_blocks_dropped: KV cache offload: blocks and states not written because the staging buffer was full.
    :type offload_blocks_dropped: int
)";

std::ostream& operator << (std::ostream& stream, const GenerationResult& generation_result) {
    stream << generation_result.m_request_id << std::endl;
    const bool has_scores = !generation_result.m_scores.empty();
    for (size_t i = 0; i < generation_result.m_generation_ids.size(); ++i) {
        stream << "{ ";
        if (has_scores)
            stream << generation_result.m_scores[i] << ", ";
        stream << generation_result.m_generation_ids[i] << " }" << std::endl;
    }
    return stream << std::endl;
}

py::object _call_cb_generate(
    ContinuousBatchingPipeline& pipe,
    const std::variant<std::vector<ov::Tensor>, std::vector<std::string>>& inputs,
    const std::vector<ov::genai::GenerationConfig>& sampling_params,
    const pyutils::PyBindStreamerVariant& py_streamer
) {
    ov::genai::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);
    py::object results;

    std::visit(pyutils::overloaded {
    [&](const std::vector<ov::Tensor>& input_ids) {
        std::vector<ov::genai::EncodedGenerationResult> encoded_results;
        {
            py::gil_scoped_release rel;
            encoded_results = pipe.generate(input_ids, sampling_params, streamer);
        }  
        results = py::cast(encoded_results);
    },
    [&](const std::vector<std::string>& prompts) {
        std::vector<ov::genai::GenerationResult> generated_results;
        {
            py::gil_scoped_release rel;
            generated_results = pipe.generate(prompts, sampling_params, streamer);
        }  
        results = py::cast(generated_results);
    }},
    inputs);

    return results;
}

using MediaBatches = std::vector<std::vector<ov::Tensor>>;

struct CBMediaInputs {
    MediaBatches images;
    MediaBatches videos;
    MediaBatches audios;
    std::vector<std::vector<ov::genai::VideoMetadata>> videos_metadata;
};

// Inputs is either prompts or ChatHistory objects; both map onto the same C++ generate() overload set.
template <typename Inputs>
py::object _call_cb_vlm_generate(
    ContinuousBatchingPipeline& pipe,
    const Inputs& inputs,
    const CBMediaInputs& media,
    const std::vector<ov::genai::GenerationConfig>& generation_configs,
    const pyutils::PyBindStreamerVariant& py_streamer
) {
    ov::genai::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);

    std::vector<ov::genai::VLMDecodedResults> generated_results;
    {
        py::gil_scoped_release rel;
        generated_results = pipe.generate(inputs,
                                          ov::genai::images_batches(media.images),
                                          ov::genai::videos_batches(media.videos),
                                          ov::genai::videos_metadata_batches(media.videos_metadata),
                                          ov::genai::audios_batches(media.audios),
                                          ov::genai::generation_config_batches(generation_configs),
                                          ov::genai::streamer(streamer));
    }
    return py::cast(generated_results);
}

} // namespace

void init_continuous_batching_pipeline(py::module_& m) {
    py::enum_<ov::genai::GenerationStatus>(m, "GenerationStatus", R"(
        Generation request state.

        FAILED preserves the original exception for read() and read_all(). Output queued before
        failure is read first. Failure overrides a pending STOP or CANCEL, while FINISHED and
        IGNORED are final and cannot be replaced by a later failure.
    )")
        .value("RUNNING", ov::genai::GenerationStatus::RUNNING)
        .value("FINISHED", ov::genai::GenerationStatus::FINISHED)
        .value("IGNORED", ov::genai::GenerationStatus::IGNORED)
        .value("CANCEL", ov::genai::GenerationStatus::CANCEL)
        .value("STOP", ov::genai::GenerationStatus::STOP)
        .value("FAILED", ov::genai::GenerationStatus::FAILED);

    py::class_<GenerationResult>(m, "GenerationResult", generation_result_docstring)
        .def(py::init<>())
        .def_readonly("m_request_id", &GenerationResult::m_request_id)
        .def_property("m_generation_ids",
            [](GenerationResult &r) -> py::typing::List<py::str> {
                return pyutils::handle_utf8(r.m_generation_ids);
            },
            [](GenerationResult &r, std::vector<std::string> &generation_ids) {
                r.m_generation_ids = generation_ids;
            })
        .def_readwrite("m_scores", &GenerationResult::m_scores)
        .def_readwrite("m_status", &GenerationResult::m_status)
        .def_readonly("perf_metrics", &GenerationResult::perf_metrics)
        .def_readonly("extended_perf_metrics", &GenerationResult::extended_perf_metrics)
        .def("__repr__",
            [](const GenerationResult &r) -> py::str {
                std::stringstream stream;
                stream << "<py_continuous_batching.GenerationResult " << r << ">";
                return pyutils::handle_utf8(stream.str());
            }
        )
        .def("get_generation_ids",
        [](GenerationResult &r) -> py::typing::List<py::str> {
            return pyutils::handle_utf8(r.m_generation_ids);
        });

    py::class_<EncodedGenerationResult>(m, "EncodedGenerationResult", generation_result_docstring)
        .def(py::init<>())
        .def_readonly("m_request_id", &EncodedGenerationResult::m_request_id)
        .def_readwrite("m_generation_ids", &EncodedGenerationResult::m_generation_ids)
        .def_readwrite("m_scores", &EncodedGenerationResult::m_scores)
        .def_readonly("finish_reasons", &EncodedGenerationResult::m_finish_reasons)
        .def_readonly("perf_metrics", &EncodedGenerationResult::perf_metrics)
        .def_readonly("extended_perf_metrics", &EncodedGenerationResult::extended_perf_metrics);

    py::class_<GenerationOutput, std::shared_ptr<GenerationOutput>>(m, "GenerationOutput")
        .def_readwrite("generated_ids", &GenerationOutput::generated_ids)
        .def_readwrite("generated_log_probs", &GenerationOutput::generated_log_probs)
        .def_readwrite("score", &GenerationOutput::score)
        .def_readwrite("finish_reason", &GenerationOutput::finish_reason);

    auto generation_handle = py::class_<GenerationHandleImpl, std::shared_ptr<GenerationHandleImpl>>(m, "GenerationHandle")
           .def("get_status", &GenerationHandleImpl::get_status,
               "Return the current status without raising a stored generation failure.")
           .def("can_read", &GenerationHandleImpl::can_read,
               "Return whether output or a stored failure is ready to be read.")
        .def("stop", &GenerationHandleImpl::stop, py::arg_v("finish_reason", GenerationFinishReason::STOP, "GenerationFinishReason.STOP"))
        .def("cancel", &GenerationHandleImpl::cancel)
           .def("read", &GenerationHandleImpl::read,
               "Read one queued iteration, or raise the original failure after queued output is drained.",
               py::call_guard<py::gil_scoped_release>())
           .def("read_all", &GenerationHandleImpl::read_all,
               "Read through normal completion, or drain queued output and raise the original failure.",
               py::call_guard<py::gil_scoped_release>())
        .def("get_perf_metrics", &GenerationHandleImpl::get_perf_metrics)
        .def("get_vlm_perf_metrics", &GenerationHandleImpl::get_vlm_perf_metrics);

    py::enum_<AggregationMode>(m, "AggregationMode",
                            R"(Represents the mode of per-token score aggregation when determining least important tokens for eviction from cache
                               :param AggregationMode.SUM: In this mode the importance scores of each token will be summed after each step of generation
                               :param AggregationMode.NORM_SUM: Same as SUM, but the importance scores are additionally divided by the lifetime (in tokens generated) of a given token in cache
                               :param AggregationMode.ADAPTIVE_RKV Switches the cache eviction algorithm to use Adaptive R-KV algorithm. The scores are aggregated within a configurable window 
                                size of the latest generated tokens. May not be used together with the KVCrush algorithm (which is disabled automatically in this mode).)")
            .value("SUM", AggregationMode::SUM)
            .value("NORM_SUM", AggregationMode::NORM_SUM)
            .value("ADAPTIVE_RKV", AggregationMode::ADAPTIVE_RKV);
    py::enum_<KVCrushAnchorPointMode>(m,
                                      "KVCrushAnchorPointMode",
                                      R"(Represents the anchor point types for KVCrush cache eviction
                  :param KVCrushAnchorPointMode.RANDOM: Random binary vector will be used as anchor point
                  :param KVCrushAnchorPointMode.ZEROS: Vector of all zeros will be used as anchor point
                  :param KVCrushAnchorPointMode.ONES: Vector of all ones will be used as anchor point
                  :param KVCrushAnchorPointMode.MEAN: Mean of indicator feature vector to be used as anchor point
                  :param KVCrushAnchorPointMode.ALTERNATING: Alternating 0s and 1s will be used as anchor point)")
        .value("RANDOM", KVCrushAnchorPointMode::RANDOM)
        .value("ZEROS", KVCrushAnchorPointMode::ZEROS)
        .value("ONES", KVCrushAnchorPointMode::ONES)
        .value("MEAN", KVCrushAnchorPointMode::MEAN)
        .value("ALTERNATING", KVCrushAnchorPointMode::ALTERNATING);

    py::class_<KVCrushConfig>(m, "KVCrushConfig", "Configuration for KVCrush cache eviction algorithm")
        .def(py::init<>(), "Default constructor")
        .def(py::init<size_t, KVCrushAnchorPointMode, size_t>(),
             "Constructor with budget, anchor point mode, and RNG seed",
             py::arg("budget"),
             py::arg_v("anchor_point_mode", KVCrushAnchorPointMode::RANDOM, "KVCrushAnchorPointMode.RANDOM"),
             py::arg("rng_seed") = 0)
        .def_readwrite("budget", &KVCrushConfig::budget)
        .def_readwrite("anchor_point_mode", &KVCrushConfig::anchor_point_mode)
        .def_readwrite("rng_seed", &KVCrushConfig::rng_seed)
        .def("to_string", &KVCrushConfig::to_string);

    py::class_<AdaptiveRKVConfig>(m, "AdaptiveRKVConfig", "Configuration struct for the Adaptive R-KV cache eviction algorithm")
        .def(py::init<>([](double attention_mass, size_t window_size) { return AdaptiveRKVConfig(attention_mass, window_size); }),
             py::arg("attention_mass") = 0.9,
             py::arg("window_size") = 8)
        .def_readwrite("attention_mass", &AdaptiveRKVConfig::attention_mass)
        .def_readwrite("window_size", &AdaptiveRKVConfig::window_size);

    py::class_<CacheEvictionConfig>(m, "CacheEvictionConfig", cache_eviction_config_docstring)
            .def(py::init<>([](const size_t start_size, size_t recent_size, size_t max_cache_size, AggregationMode aggregation_mode, bool apply_rotation,
                            size_t snapkv_window_size, py::object kvcrush_config) {
                if (kvcrush_config.is_none()) {
                     return CacheEvictionConfig{start_size, recent_size, max_cache_size, aggregation_mode, apply_rotation, snapkv_window_size};
                 } else {
                     const auto& config_ref = kvcrush_config.cast<const KVCrushConfig&>();
                     return CacheEvictionConfig{start_size,
                                                recent_size,
                                                max_cache_size,
                                                aggregation_mode,
                                                apply_rotation,
                                                snapkv_window_size,
                                                config_ref};
                 } }),
                 py::arg("start_size"), py::arg("recent_size"), py::arg("max_cache_size"), py::arg("aggregation_mode"), py::arg("apply_rotation") = false,
                 py::arg("snapkv_window_size") = 8, py::arg("kvcrush_config") = py::none())
            .def_readwrite("aggregation_mode", &CacheEvictionConfig::aggregation_mode)
            .def_readwrite("apply_rotation", &CacheEvictionConfig::apply_rotation)
            .def_readwrite("snapkv_window_size", &CacheEvictionConfig::snapkv_window_size)
            .def_readwrite("kvcrush_config", &CacheEvictionConfig::kvcrush_config)
            .def("get_start_size", &CacheEvictionConfig::get_start_size)
            .def("get_recent_size", &CacheEvictionConfig::get_recent_size)
            .def("get_max_cache_size", &CacheEvictionConfig::get_max_cache_size)
            .def("get_evictable_size", &CacheEvictionConfig::get_evictable_size)
            .def("to_string", &CacheEvictionConfig::to_string)
            .def_readwrite("adaptive_rkv_config", &CacheEvictionConfig::adaptive_rkv_config);

    py::enum_<SparseAttentionMode>(m, "SparseAttentionMode",
                            R"(Represents the mode of sparse attention applied during generation.
                               :param SparseAttentionMode.TRISHAPE: Sparse attention will be applied to prefill stage only, with a configurable number of start and recent cache tokens to be retained. A number of prefill tokens in the end of the prompt can be configured to have dense attention applied to them instead, to retain generation accuracy.
                               :param SparseAttentionMode.XATTENTION: Following https://arxiv.org/pdf/2503.16428, introduces importance score threshold-based block sparsity into the prefill stage.  Computing importance scores introduces an overhead, but the total inference time is expected to be reduced even more.
)")
            .value("TRISHAPE", SparseAttentionMode::TRISHAPE)
			.value("XATTENTION", SparseAttentionMode::XATTENTION);

    py::class_<SparseAttentionConfig>(m, "SparseAttentionConfig", sparse_attention_config_docstring)
            .def(py::init<>([](SparseAttentionMode mode, size_t num_last_dense_tokens_in_prefill, size_t num_retained_start_tokens_in_cache, size_t num_retained_recent_tokens_in_cache, float xattention_threshold, size_t xattention_block_size, size_t xattention_stride) {
                 // somehow pybind cannot associate enum arg with a default value with its python counterpart,
                 // hence need to use arg_v instead of arg like everywhere else
                return SparseAttentionConfig{mode, num_last_dense_tokens_in_prefill, num_retained_start_tokens_in_cache, num_retained_recent_tokens_in_cache, xattention_threshold, xattention_block_size, xattention_stride}; }),
                 py::arg_v("mode", SparseAttentionMode::TRISHAPE, "SparseAttentionMode.TRISHAPE"),
                 py::arg("num_last_dense_tokens_in_prefill") = 100,
                 py::arg("num_retained_start_tokens_in_cache") = 128,
                 py::arg("num_retained_recent_tokens_in_cache") = 1920,
                 py::arg("xattention_threshold") = 0.8,
                 py::arg("xattention_block_size") = 64,
                 py::arg("xattention_stride") = 8)
            .def_readwrite("mode", &SparseAttentionConfig::mode)
            .def_readwrite("num_last_dense_tokens_in_prefill", &SparseAttentionConfig::num_last_dense_tokens_in_prefill)
            .def_readwrite("num_retained_start_tokens_in_cache", &SparseAttentionConfig::num_retained_start_tokens_in_cache)
            .def_readwrite("num_retained_recent_tokens_in_cache", &SparseAttentionConfig::num_retained_recent_tokens_in_cache)
            .def_readwrite("xattention_threshold", &SparseAttentionConfig::xattention_threshold)
            .def_readwrite("xattention_block_size", &SparseAttentionConfig::xattention_block_size)
            .def_readwrite("xattention_stride", &SparseAttentionConfig::xattention_stride)
            .def("to_string", &SparseAttentionConfig::to_string);

    py::enum_<LinearAttentionCheckpointMode>(m, "LinearAttentionCheckpointMode",
                            R"(Defines where a hybrid (linear-attention) model saves its linear-attention state for prefix caching.
                               A request can continue a cached prefix only from a position where this state was saved.
                               :param LinearAttentionCheckpointMode.INTERVAL: Save the state every KV cache block size * cache_interval_multiplier tokens.
                               :param LinearAttentionCheckpointMode.MESSAGE_BOUNDARY: Save the state at message boundaries: where the prompt's generation prompt starts, at the end of each request and, for requests sharing a prefix, where a request's KV prefix cache hit ends. Positions are rounded down to a KV cache block. Fits multi-turn chats and agents, which resend the conversation with a new message appended.
)")
            .value("INTERVAL", LinearAttentionCheckpointMode::INTERVAL)
            .value("MESSAGE_BOUNDARY", LinearAttentionCheckpointMode::MESSAGE_BOUNDARY);
    py::enum_<CacheOffloadWritePolicy>(m, "CacheOffloadWritePolicy", "Controls when blocks are written to the offload store.")
            .value("ON_EVICT", CacheOffloadWritePolicy::ON_EVICT)
            .value("WRITE_THROUGH", CacheOffloadWritePolicy::WRITE_THROUGH);

    py::class_<CacheStorePluginConfig>(m, "CacheStorePluginConfig", cache_store_plugin_config_docstring)
            .def(py::init([](const std::string& library_path, const std::string& provider_name,
                             const std::string& debug_log_path, std::uint32_t timeout_ms,
                             const std::map<std::string, std::string>& properties) {
                CacheStorePluginConfig config;
                config.library_path = library_path;
                config.provider_name = provider_name;
                config.debug_log_path = debug_log_path;
                config.timeout_ms = timeout_ms;
                config.properties = properties;
                return config; }),
                 py::arg("library_path") = std::string{},
                 py::arg("provider_name") = std::string{},
                 py::arg("debug_log_path") = std::string{},
                 py::arg("timeout_ms") = CacheStorePluginConfig::DEFAULT_TIMEOUT_MS,
                 py::arg("properties") = std::map<std::string, std::string>{})
            .def_readwrite("library_path", &CacheStorePluginConfig::library_path)
            .def_readwrite("provider_name", &CacheStorePluginConfig::provider_name)
            .def_readwrite("debug_log_path", &CacheStorePluginConfig::debug_log_path)
            .def_readwrite("timeout_ms", &CacheStorePluginConfig::timeout_ms)
            .def_readwrite("properties", &CacheStorePluginConfig::properties);

    py::class_<CacheOffloadConfig>(m, "CacheOffloadConfig", cache_offload_config_docstring)
            .def(py::init([](CacheOffloadWritePolicy write_policy, double dram_cache_capacity_gb,
                             double ssd_cache_capacity_gb, const std::string& kv_cache_dir, bool reuse_ssd_cache,
                             const std::optional<CacheStorePluginConfig>& plugin) {
                CacheOffloadConfig config;
                config.write_policy = write_policy;
                config.dram_cache_capacity_gb = dram_cache_capacity_gb;
                config.ssd_cache_capacity_gb = ssd_cache_capacity_gb;
                config.kv_cache_dir = kv_cache_dir;
                config.reuse_ssd_cache = reuse_ssd_cache;
                config.plugin = plugin;
                return config; }),
                 py::arg("write_policy") = CacheOffloadWritePolicy::ON_EVICT,
                 py::arg("dram_cache_capacity_gb") = 0.0,
                 py::arg("ssd_cache_capacity_gb") = 0.0,
                 py::arg("kv_cache_dir") = std::string{},
                 py::arg("reuse_ssd_cache") = true,
                 py::arg("plugin") = py::none())
            .def_readwrite("write_policy", &CacheOffloadConfig::write_policy)
            .def_readwrite("dram_cache_capacity_gb", &CacheOffloadConfig::dram_cache_capacity_gb)
            .def_readwrite("ssd_cache_capacity_gb", &CacheOffloadConfig::ssd_cache_capacity_gb)
            .def_readwrite("kv_cache_dir", &CacheOffloadConfig::kv_cache_dir)
            .def_readwrite("reuse_ssd_cache", &CacheOffloadConfig::reuse_ssd_cache)
            // A copy, not a reference into the optional: a reference would dangle once the member is reset. Edit the
            // copy and assign it back, `config.plugin = edited`.
            .def_property("plugin",
                          [](const CacheOffloadConfig& self) { return self.plugin; },
                          [](CacheOffloadConfig& self, const std::optional<CacheStorePluginConfig>& plugin) {
                              self.plugin = plugin;
                          })
            .def("validate", &CacheOffloadConfig::validate)
            .def("to_string", &CacheOffloadConfig::to_string);

    py::class_<SchedulerConfig>(m, "SchedulerConfig", scheduler_config_docstring)
        .def(py::init<>())
        .def_readwrite("max_num_batched_tokens", &SchedulerConfig::max_num_batched_tokens)
        .def_readwrite("num_kv_blocks", &SchedulerConfig::num_kv_blocks)
        .def_readwrite("cache_size", &SchedulerConfig::cache_size)
        .def_readwrite("num_linear_attention_blocks", &SchedulerConfig::num_linear_attention_blocks)
        .def_readwrite("cache_interval_multiplier", &SchedulerConfig::cache_interval_multiplier)
        .def_readwrite("linear_attention_checkpoint_mode", &SchedulerConfig::linear_attention_checkpoint_mode)
        .def_readwrite("dynamic_split_fuse", &SchedulerConfig::dynamic_split_fuse)
        .def_readwrite("max_num_seqs", &SchedulerConfig::max_num_seqs)
        .def_readwrite("enable_prefix_caching", &SchedulerConfig::enable_prefix_caching)
        .def_readwrite("share_in_flight_prefix", &SchedulerConfig::share_in_flight_prefix)
        .def_readwrite("use_cache_eviction", &SchedulerConfig::use_cache_eviction)
        .def_readwrite("cache_eviction_config", &SchedulerConfig::cache_eviction_config)
        .def_readwrite("use_sparse_attention", &SchedulerConfig::use_sparse_attention)
        .def_readwrite("sparse_attention_config", &SchedulerConfig::sparse_attention_config)
        // A copy, not a reference into the optional: a reference would dangle once the member is reset. Edit the
        // copy and assign it back, `scheduler_config.cache_offload = edited`.
        .def_property("cache_offload",
                      [](const SchedulerConfig& self) { return self.cache_offload; },
                      [](SchedulerConfig& self, const std::optional<CacheOffloadConfig>& cache_offload) {
                          self.cache_offload = cache_offload;
                      })
        .def("to_string", &SchedulerConfig::to_string);

    py::class_<PipelineMetrics>(m, "PipelineMetrics", pipeline_metrics_docstring)
            .def(py::init<>())
            .def_readonly("requests", &PipelineMetrics::requests)
            .def_readonly("scheduled_requests", &PipelineMetrics::scheduled_requests)
            .def_readonly("cache_usage", &PipelineMetrics::cache_usage)
            .def_readonly("avg_cache_usage", &PipelineMetrics::avg_cache_usage)
            .def_readonly("cache_size_in_bytes", &PipelineMetrics::cache_size_in_bytes)
            .def_property_readonly("kv_cache_size_in_bytes", [](const PipelineMetrics& self) { return self.kv_cache_size_in_bytes; })
            .def_readonly("max_cache_usage", &PipelineMetrics::max_cache_usage)
            .def_readonly("la_peak_pool_blocks", &PipelineMetrics::la_peak_pool_blocks)
            .def_readonly("offload_kv_blocks_stored", &PipelineMetrics::offload_kv_blocks_stored)
            .def_readonly("offload_kv_blocks_loaded", &PipelineMetrics::offload_kv_blocks_loaded)
            .def_readonly("offload_la_blocks_stored", &PipelineMetrics::offload_la_blocks_stored)
            .def_readonly("offload_la_blocks_loaded", &PipelineMetrics::offload_la_blocks_loaded)
            .def_readonly("offload_blocks_dropped", &PipelineMetrics::offload_blocks_dropped);

    py::class_<ContinuousBatchingPipeline>(m, "ContinuousBatchingPipeline", "This class is used for generation with LLMs with continuous batchig")
        .def(py::init([](const std::filesystem::path& models_path, const SchedulerConfig& scheduler_config, const std::string& device, const std::map<std::string, py::object>& llm_plugin_config,
                         const std::map<std::string, py::object>& tokenizer_plugin_config, const std::map<std::string, py::object>& inputs_embedder_plugin_config) {
                 ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                 ov::AnyMap llm_properties = pyutils::properties_to_any_map(llm_plugin_config);
                 ov::AnyMap tokenizer_properties = pyutils::properties_to_any_map(tokenizer_plugin_config);
                 ov::AnyMap inputs_embedder_properties = pyutils::properties_to_any_map(inputs_embedder_plugin_config);
                 py::gil_scoped_release rel;
                 return std::make_unique<ContinuousBatchingPipeline>(models_path, scheduler_config, device, llm_properties,
                     tokenizer_properties, inputs_embedder_properties);
             }),
             py::arg("models_path"),
             py::arg("scheduler_config"),
             py::arg("device"),
             py::arg("properties") = ov::AnyMap({}),
             py::arg("tokenizer_properties") = ov::AnyMap({}),
             py::arg("vision_encoder_properties") = ov::AnyMap({}))

        .def(py::init([](const std::filesystem::path& models_path, const ov::genai::Tokenizer& tokenizer, const SchedulerConfig& scheduler_config, const std::string& device, const py::kwargs& kwargs) {
                 ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                 ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
                 py::gil_scoped_release rel;
                 return std::make_unique<ContinuousBatchingPipeline>(models_path, tokenizer, scheduler_config, device, properties);
             }),
             py::arg("models_path"),
             py::arg("tokenizer"),
             py::arg("scheduler_config"),
             py::arg("device"))

        .def("get_tokenizer", &ContinuousBatchingPipeline::get_tokenizer)
        .def("get_config", &ContinuousBatchingPipeline::get_config)
        .def("get_metrics", &ContinuousBatchingPipeline::get_metrics)

        .def(
            "add_request",
            [](ContinuousBatchingPipeline& pipe,
               uint64_t request_id,
               const std::string& prompt,
               const std::vector<ov::Tensor>& images,
               const std::vector<ov::Tensor>& videos,
               const std::vector<ov::Tensor>& audios,
               const ov::genai::GenerationConfig& generation_config,
               const py::kwargs& kwargs
            ) -> std::shared_ptr<GenerationHandleImpl> {
                const auto videos_metadata = pyutils::get_videos_metadata_from_kwargs(kwargs);
                py::gil_scoped_release rel;
                return pipe.add_request(
                    request_id,
                    prompt,
                    ov::genai::images(images),
                    ov::genai::videos(videos),
                    ov::genai::videos_metadata(videos_metadata),
                    ov::genai::audios(audios),
                    ov::genai::generation_config(generation_config)
                );
            },
            py::arg("request_id"),
            py::arg("prompt"),
            py::arg("images"),
            py::arg("videos"),
            py::arg("audios"),
            py::arg("generation_config")
        )
        .def(
            "add_request",
            [](ContinuousBatchingPipeline& pipe,
               uint64_t request_id,
               const ov::Tensor& input_ids,
               const ov::genai::GenerationConfig& generation_config
            ) -> std::shared_ptr<GenerationHandleImpl> {
                py::gil_scoped_release rel;
                return pipe.add_request(request_id, input_ids, generation_config);
            },
            py::arg("request_id"),
            py::arg("input_ids"),
            py::arg("generation_config")
        )
        .def(
            "add_request",
            [](ContinuousBatchingPipeline& pipe,
               uint64_t request_id,
               const std::string& prompt,
               const ov::genai::GenerationConfig& generation_config
            ) -> std::shared_ptr<GenerationHandleImpl> {
                py::gil_scoped_release rel;
                return pipe.add_request(request_id, prompt, generation_config);
            },
            py::arg("request_id"),
            py::arg("prompt"),
            py::arg("generation_config")
        )
        .def(
            "add_request",
            [](ContinuousBatchingPipeline& pipe,
               uint64_t request_id,
               const std::string& prompt,
               const std::vector<ov::Tensor>& images,
               const std::vector<ov::Tensor>& videos,
               const ov::genai::GenerationConfig& generation_config,
               const py::kwargs& kwargs
            ) -> std::shared_ptr<GenerationHandleImpl> {
                const auto videos_metadata = pyutils::get_videos_metadata_from_kwargs(kwargs);
                py::gil_scoped_release rel;
                return pipe.add_request(
                    request_id,
                    prompt,
                    ov::genai::images(images),
                    ov::genai::videos(videos),
                    ov::genai::videos_metadata(videos_metadata),
                    ov::genai::generation_config(generation_config)
                );
            },
            py::arg("request_id"),
            py::arg("prompt"),
            py::arg("images"),
            py::arg("videos"),
            py::arg("generation_config")
        )
        .def(
            "add_request",
            [](ContinuousBatchingPipeline& pipe,
               uint64_t request_id,
               const std::string& prompt,
               const std::vector<ov::Tensor>& images,
               const ov::genai::GenerationConfig& generation_config
            ) -> std::shared_ptr<GenerationHandleImpl> {
                py::gil_scoped_release rel;
                return pipe.add_request(request_id, prompt, images, generation_config);
            },
            py::arg("request_id"),
            py::arg("prompt"),
            py::arg("images"),
            py::arg("generation_config")
        )
        
        .def("step", &ContinuousBatchingPipeline::step)
        .def("has_non_finished_requests", &ContinuousBatchingPipeline::has_non_finished_requests)

        .def("start_chat", [](ContinuousBatchingPipeline& pipe, const std::string& system_message) {
            PyErr_WarnEx(PyExc_DeprecationWarning,
                         "start_chat() / finish_chat() API is deprecated and will be removed in the next major release. "
                         "Please use generate() with ChatHistory argument.",
                         1);
            pipe.start_chat(system_message);
        }, py::arg("system_message") = "")
        .def("finish_chat", [](ContinuousBatchingPipeline& pipe) {
            PyErr_WarnEx(PyExc_DeprecationWarning,
                         "start_chat() / finish_chat() API is deprecated and will be removed in the next major release. "
                         "Please use generate() with ChatHistory argument.",
                         1);
            pipe.finish_chat();
        })

        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               const std::vector<ov::Tensor>& input_ids,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& streamer
            ) -> py::typing::List<ov::genai::EncodedGenerationResult> {
                return _call_cb_generate(pipe, input_ids, generation_config, streamer);
            },
            py::arg("input_ids"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{}
        )

        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               const std::vector<std::string>& prompts,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& streamer
            ) -> py::typing::List<ov::genai::GenerationResult> {
                return _call_cb_generate(pipe, prompts, generation_config, streamer);
            },
            py::arg("prompts"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{}
        )

        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               const std::string& prompt,
               const ov::genai::GenerationConfig& generation_config,
               const pyutils::PyBindStreamerVariant& streamer
            ) -> py::typing::List<ov::genai::GenerationResult> {
                std::vector<std::string> prompts = { prompt };
                std::vector<ov::genai::GenerationConfig> generation_configs = { generation_config };
                return _call_cb_generate(pipe, prompts, generation_configs, streamer);
            },
            py::arg("prompt"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{}
        )

        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               const std::vector<std::string>& prompts,
               const MediaBatches& images,
               const MediaBatches& videos,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer,
               const MediaBatches& audios_batches,
               const py::kwargs& kwargs
            ) -> py::typing::List<ov::genai::VLMDecodedResults> {
                const CBMediaInputs media{images, videos, audios_batches,
                                          pyutils::get_videos_metadata_batches_from_kwargs(kwargs)};
                return _call_cb_vlm_generate(pipe, prompts, media, generation_config, py_streamer);
            },
            py::arg("prompts"),
            py::arg("images"),
            py::arg("videos"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{},
            py::kw_only(),
            py::arg("audios_batches") = MediaBatches{}
        )
        // No **kwargs here on purpose: a positional second argument is ambiguous between images and
        // videos, and it is kwargs such as videos_metadata_batches that route it to the videos overload.
        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               const std::vector<std::string>& prompts,
               const MediaBatches& images,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer,
               const MediaBatches& audios_batches
            ) -> py::typing::List<ov::genai::VLMDecodedResults> {
                return _call_cb_vlm_generate(pipe, prompts, CBMediaInputs{images, {}, audios_batches, {}},
                                             generation_config, py_streamer);
            },
            py::arg("prompts"),
            py::arg("images"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{},
            py::kw_only(),
            py::arg("audios_batches") = MediaBatches{}
        )
        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               const std::vector<std::string>& prompts,
               const MediaBatches& videos,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer,
               const MediaBatches& audios_batches,
               const py::kwargs& kwargs
            ) -> py::typing::List<ov::genai::VLMDecodedResults> {
                const CBMediaInputs media{{}, videos, audios_batches,
                                          pyutils::get_videos_metadata_batches_from_kwargs(kwargs)};
                return _call_cb_vlm_generate(pipe, prompts, media, generation_config, py_streamer);
            },
            py::arg("prompts"),
            py::arg("videos"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{},
            py::kw_only(),
            py::arg("audios_batches") = MediaBatches{}
        )
        // Must stay after the text-only overload: without audios_batches the call is plain text generation.
        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               const std::vector<std::string>& prompts,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer,
               const MediaBatches& audios_batches
            ) -> py::typing::List<ov::genai::VLMDecodedResults> {
                return _call_cb_vlm_generate(pipe, prompts, CBMediaInputs{{}, {}, audios_batches, {}},
                                             generation_config, py_streamer);
            },
            py::arg("prompts"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{},
            py::kw_only(),
            py::arg("audios_batches")
        )

        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               py::list py_histories,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer
            ) -> py::typing::List<ov::genai::GenerationResult> {
                return pyutils::call_and_sync_py_chat_histories(
                    py_histories,
                    [&](std::vector<ov::genai::ChatHistory>& histories) {
                        ov::genai::StreamerVariant streamer = pyutils::pystreamer_to_streamer(py_streamer);
                        std::vector<ov::genai::GenerationResult> generated_results;
                        {
                            py::gil_scoped_release rel;
                            generated_results = pipe.generate(histories, generation_config, streamer);
                        }  
                        return py::cast(generated_results);
                    });
            },
            py::arg("histories"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{}
        )

        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               py::list py_histories,
               const MediaBatches& images,
               const MediaBatches& videos,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer,
               const MediaBatches& audios_batches,
               const py::kwargs& kwargs
            ) -> py::typing::List<ov::genai::VLMDecodedResults> {
                const CBMediaInputs media{images, videos, audios_batches,
                                          pyutils::get_videos_metadata_batches_from_kwargs(kwargs)};
                return pyutils::call_and_sync_py_chat_histories(
                    py_histories,
                    [&](std::vector<ov::genai::ChatHistory>& histories) {
                        return _call_cb_vlm_generate(pipe, histories, media, generation_config, py_streamer);
                    });
            },
            py::arg("histories"),
            py::arg("images"),
            py::arg("videos"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{},
            py::kw_only(),
            py::arg("audios_batches") = MediaBatches{}
        )
        // No **kwargs, same reason as the prompts overload with images only.
        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               py::list py_histories,
               const MediaBatches& images,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer,
               const MediaBatches& audios_batches
            ) -> py::typing::List<ov::genai::VLMDecodedResults> {
                const CBMediaInputs media{images, {}, audios_batches, {}};
                return pyutils::call_and_sync_py_chat_histories(
                    py_histories,
                    [&](std::vector<ov::genai::ChatHistory>& histories) {
                        return _call_cb_vlm_generate(pipe, histories, media, generation_config, py_streamer);
                    });
            },
            py::arg("histories"),
            py::arg("images"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{},
            py::kw_only(),
            py::arg("audios_batches") = MediaBatches{}
        )
        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               py::list py_histories,
               const MediaBatches& videos,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer,
               const MediaBatches& audios_batches,
               const py::kwargs& kwargs
            ) -> py::typing::List<ov::genai::VLMDecodedResults> {
                const CBMediaInputs media{{}, videos, audios_batches,
                                          pyutils::get_videos_metadata_batches_from_kwargs(kwargs)};
                return pyutils::call_and_sync_py_chat_histories(
                    py_histories,
                    [&](std::vector<ov::genai::ChatHistory>& histories) {
                        return _call_cb_vlm_generate(pipe, histories, media, generation_config, py_streamer);
                    });
            },
            py::arg("histories"),
            py::arg("videos"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{},
            py::kw_only(),
            py::arg("audios_batches") = MediaBatches{}
        )
        // Must stay after the text-only ChatHistory overload.
        .def(
            "generate",
            [](ContinuousBatchingPipeline& pipe,
               py::list py_histories,
               const std::vector<ov::genai::GenerationConfig>& generation_config,
               const pyutils::PyBindStreamerVariant& py_streamer,
               const MediaBatches& audios_batches
            ) -> py::typing::List<ov::genai::VLMDecodedResults> {
                const CBMediaInputs media{{}, {}, audios_batches, {}};
                return pyutils::call_and_sync_py_chat_histories(
                    py_histories,
                    [&](std::vector<ov::genai::ChatHistory>& histories) {
                        return _call_cb_vlm_generate(pipe, histories, media, generation_config, py_streamer);
                    });
            },
            py::arg("histories"),
            py::arg("generation_config"),
            py::arg("streamer") = std::monostate{},
            py::kw_only(),
            py::arg("audios_batches")
        );
}
