// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "continuous_batching/scheduler.hpp"
#include "sequence_group.hpp"

namespace ov::genai {

/**
 * Writes one JSON line per pipeline step with the scheduling state of every request: priority, phase,
 * processed/scheduled/generated tokens, prompt tokens reused from the prefix cache ("cached"), the retention hint
 * (GenerationConfig::cache_retention) and KV blocks, split into blocks private to the request and blocks shared
 * with other requests (prefix caching). Each step also counts the cached KV blocks that no request uses by
 * retention priority ("cached_kv_blocks"), which is the order eviction takes them in. With KV cache offload
 * (SchedulerConfig::cache_offload), each step also counts the blocks each offload tier wrote to its store, read back
 * from it, found already stored, dropped for lack of a staging buffer or failed to write since the previous step
 * ("offload"), and each request reports the prompt tokens its restore read from the store ("offload_hit"). Enabled by
 * the OV_GENAI_SCHEDULER_TRACE environment variable, whose value is a file prefix; each pipeline writes
 * <prefix>.<index>.jsonl.
 * tools/continuous_batching/priority_trace/visualize_scheduler_trace.py renders the file.
 */
class SchedulerTrace {
public:
    static std::unique_ptr<SchedulerTrace> create_from_env() {
        const char* prefix = std::getenv("OV_GENAI_SCHEDULER_TRACE");
        if (prefix == nullptr || prefix[0] == '\0') {
            return nullptr;
        }
        static std::atomic<size_t> pipeline_index{0};
        const std::string path = std::string(prefix) + "." + std::to_string(pipeline_index++) + ".jsonl";
        return std::unique_ptr<SchedulerTrace>(new SchedulerTrace(path));
    }

    void record(const std::vector<SequenceGroup::Ptr>& requests,
                const ContinuousBatchingScheduler::Output& scheduler_output,
                ContinuousBatchingScheduler& scheduler) {
        // A step that scheduled nothing returns before complete_step().
        _write_pending();
        m_step_start = std::chrono::steady_clock::now();
        const auto elapsed = m_step_start - m_start;
        nlohmann::json step;
        step["step"] = m_step++;
        step["time_ms"] = std::chrono::duration<double, std::milli>(elapsed).count();
        step["highest_priority"] = scheduler_output.m_first_class.priority
                                       ? nlohmann::json(*scheduler_output.m_first_class.priority)
                                       : nlohmann::json(nullptr);
        step["num_scheduled_tokens"] = scheduler_output.m_total_num_scheduled_tokens;
        step["cache_usage"] = scheduler_output.m_cache_usage;
        step["total_kv_blocks"] = scheduler.get_total_kv_blocks();
        step["used_kv_blocks"] = scheduler.get_num_used_kv_blocks();
        nlohmann::json cached_kv_blocks = nlohmann::json::object();
        for (const auto& [retention_priority, count] : scheduler.get_cached_kv_blocks_by_retention_priority()) {
            cached_kv_blocks[std::to_string(retention_priority)] = count;
        }
        step["cached_kv_blocks"] = std::move(cached_kv_blocks);
        if (const auto offload = scheduler.get_offload_statistics()) {
            step["offload"] = {{"kv", _offload_delta(offload->kv, m_offload.kv)},
                               {"la", _offload_delta(offload->la, m_offload.la)}};
            m_offload = *offload;
        }

        // Count how many requests reference each physical block to separate shared prefix blocks.
        std::vector<std::set<size_t>> block_indices;
        std::map<size_t, size_t> block_owners;
        for (const SequenceGroup::Ptr& request : requests) {
            block_indices.push_back(scheduler.get_kv_block_indices(request));
            for (size_t block_index : block_indices.back()) {
                ++block_owners[block_index];
            }
        }
        step["shared_kv_blocks"] = std::count_if(block_owners.begin(), block_owners.end(), [](const auto& owner) {
            return owner.second > 1;
        });

        nlohmann::json request_records = nlohmann::json::array();
        for (size_t request_idx = 0; request_idx < requests.size(); ++request_idx) {
            const SequenceGroup::Ptr& request = requests[request_idx];
            const int64_t priority = request->get_sampling_parameters().priority;
            const size_t generated = request->get_sequences().front()->get_generated_len();
            const size_t private_blocks = std::count_if(block_indices[request_idx].begin(),
                                                        block_indices[request_idx].end(),
                                                        [&](size_t block_index) {
                                                            return block_owners[block_index] == 1;
                                                        });
            const size_t processed = request->get_num_processed_tokens();
            size_t& max_processed = m_max_processed[request->get_request_id()];
            nlohmann::json retention = nullptr;
            if (const auto& hint = request->get_sampling_parameters().cache_retention) {
                retention = {{"priority", hint->priority},
                             {"ttl_ms", hint->ttl ? nlohmann::json(hint->ttl->count()) : nlohmann::json(nullptr)}};
            }
            request_records.push_back({
                {"id", request->get_request_id()},
                {"priority", priority},
                {"state", _get_state(request, priority, processed, max_processed, scheduler_output, scheduler)},
                {"prompt_len", request->get_prompt_len()},
                {"processed", processed},
                {"scheduled", request->is_scheduled() ? request->get_num_scheduled_tokens() : 0},
                {"generated", generated},
                {"cached", request->get_num_prefix_cache_hit_tokens()},
                {"offload_hit", request->get_num_offload_hit_tokens()},
                {"retention", std::move(retention)},
                {"kv_blocks", block_indices[request_idx].size()},
                {"kv_private_blocks", private_blocks},
            });
            max_processed = std::max(max_processed, processed);
        }
        step["requests"] = std::move(request_records);
        m_pending = std::move(step);
    }

    // Adds the model forward and sampling durations of the step started by the last record() call.
    void complete_step(float inference_us, float sampling_us) {
        if (m_pending.is_null()) {
            return;
        }
        const auto step_duration = std::chrono::steady_clock::now() - m_step_start;
        m_pending["forward_ms"] = inference_us / 1000.0;
        m_pending["sampling_ms"] = sampling_us / 1000.0;
        m_pending["step_ms"] = std::chrono::duration<double, std::milli>(step_duration).count();
        _write_pending();
    }

    ~SchedulerTrace() {
        _write_pending();
    }

private:
    void _write_pending() {
        if (m_pending.is_null()) {
            return;
        }
        m_file << m_pending.dump() << '\n';
        m_file.flush();
        m_pending = nullptr;
    }

    explicit SchedulerTrace(const std::string& path) : m_file{path}, m_start{std::chrono::steady_clock::now()} {
        OPENVINO_ASSERT(m_file.is_open(), "Cannot open scheduler trace file ", path);
    }

    template <typename Statistics>
    static nlohmann::json _offload_delta(const Statistics& now, const Statistics& before) {
        return {{"stored", now.num_stored - before.num_stored},
                {"loaded", now.num_loaded - before.num_loaded},
                {"already_present", now.num_already_present - before.num_already_present},
                {"dropped", now.num_dropped_no_buffer - before.num_dropped_no_buffer},
                {"failed", now.num_failed - before.num_failed}};
    }

    // A request whose processed tokens dropped below the most it ever had lost KV to preemption: it is
    // "preempted" until scheduled again and "recompute" while it rebuilds the lost context; while its prefix is read
    // back from the KV cache offload store before it resumes, it is "store_read_wait". An unscheduled
    // request below the highest active priority class is "throttled": its state is kept. A request that waits
    // for another request to compute their shared prompt prefix (SchedulerConfig::share_in_flight_prefix) is
    // "in_flight_prefix_wait".
    static const char* _get_state(const SequenceGroup::Ptr& request,
                                  int64_t priority,
                                  size_t processed,
                                  size_t max_processed,
                                  const ContinuousBatchingScheduler::Output& scheduler_output,
                                  const ContinuousBatchingScheduler& scheduler) {
        if (request->has_finished() || request->handle_stopped() || request->handle_cancelled()) {
            return "finished";
        }
        const bool lost_state = processed < max_processed;
        if (request->is_scheduled()) {
            if (lost_state) {
                return "recompute";
            }
            return processed < request->get_prompt_len() ? "prefill" : "decode";
        }
        if (scheduler.waits_for_store_read(request)) {
            return "store_read_wait";
        }
        if (lost_state) {
            return "preempted";
        }
        if (scheduler.waits_for_in_flight_prefix(request)) {
            return "in_flight_prefix_wait";
        }
        if (scheduler_output.m_first_class.priority && priority < *scheduler_output.m_first_class.priority) {
            return "throttled";
        }
        return "waiting";
    }

    std::ofstream m_file;
    std::chrono::steady_clock::time_point m_start;
    std::chrono::steady_clock::time_point m_step_start;
    nlohmann::json m_pending;
    std::map<uint64_t, size_t> m_max_processed;
    // Offload tier counters at the previous step.
    CacheOffloadCoordinator::Statistics m_offload;
    size_t m_step = 0;
};

}  // namespace ov::genai
