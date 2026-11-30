// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <set>

#include "openvino/genai/scheduler_config.hpp"
#include "continuous_batching/scheduling_policy.hpp"

namespace ov::genai {

/**
 * Serves requests by GenerationConfig::priority, larger values first, as configured by PrioritySchedulingConfig.
 * - Classes: one per priority of the nonterminal requests, highest first.
 * - Budget: classes after the highest share at most max_lower_priority_tokens_per_step tokens.
 * - Victims: the lowest priority first, the most recently added request on ties. A lower-priority request is
 *   a victim only if preemption_mode allows it and the priority gap is at least preemption_threshold.
 * - Priority inheritance: a request that computes a prompt prefix that higher-priority requests wait for
 *   (InFlightPrefixWait) runs at the highest priority among them, so its priority doesn't delay them.
 */
class PrioritySchedulingPolicy : public SchedulingPolicy {
public:
    explicit PrioritySchedulingPolicy(const PrioritySchedulingConfig& config) : m_config(config) {
        OPENVINO_ASSERT(m_config.preemption_threshold >= 1,
                        "PrioritySchedulingConfig::preemption_threshold must be at least 1");
    }

    void set_in_flight_prefix_waits(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                    const std::vector<InFlightPrefixWait>& prefix_waits) override {
        std::map<uint64_t, int64_t> own_priorities;
        for (const SequenceGroup::Ptr& sequence_group : sequence_groups) {
            own_priorities.emplace(sequence_group->get_request_id(),
                                   sequence_group->get_sampling_parameters().priority);
        }
        auto inherited_priorities = std::make_shared<std::map<uint64_t, int64_t>>();
        for (const InFlightPrefixWait& wait : prefix_waits) {
            const auto writer_it = own_priorities.find(wait.writer_request_id);
            const auto waiter_it = own_priorities.find(wait.waiter_request_id);
            if (writer_it == own_priorities.end() || waiter_it == own_priorities.end() ||
                waiter_it->second <= writer_it->second) {
                continue;
            }
            int64_t& inherited = inherited_priorities->try_emplace(writer_it->first, writer_it->second).first->second;
            inherited = std::max(inherited, waiter_it->second);
        }
        m_inherited_priorities = std::move(inherited_priorities);
    }

    std::vector<RequestClass> get_classes(const std::vector<SequenceGroup::Ptr>& sequence_groups) const override {
        std::set<int64_t, std::greater<int64_t>> priorities;
        for (const SequenceGroup::Ptr& sequence_group : sequence_groups) {
            // Out-of-memory requests are freed in the step that marks them, so they need no check here.
            if (!sequence_group->has_finished() && !sequence_group->handle_stopped() &&
                !sequence_group->handle_cancelled()) {
                priorities.insert(get_priority(sequence_group));
            }
        }
        if (priorities.empty()) {
            return {RequestClass{}};
        }
        std::vector<RequestClass> classes;
        for (int64_t priority : priorities) {
            classes.push_back(RequestClass{priority, m_inherited_priorities});
        }
        return classes;
    }

    size_t get_step_token_budget(size_t num_tokens_of_first_class, size_t max_num_batched_tokens) const override {
        if (!m_config.max_lower_priority_tokens_per_step) {
            return max_num_batched_tokens;
        }
        return std::min(max_num_batched_tokens, num_tokens_of_first_class + *m_config.max_lower_priority_tokens_per_step);
    }

    std::optional<size_t> select_victim(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                        size_t target_id,
                                        VictimSearch search,
                                        const std::function<bool(size_t)>& is_releasable) const override {
        const int64_t target_priority = get_priority(sequence_groups[target_id]);
        std::optional<size_t> victim_id;
        for (size_t group_idx = 0; group_idx < sequence_groups.size(); ++group_idx) {
            if (group_idx == target_id) {
                continue;
            }
            const int64_t priority = get_priority(sequence_groups[group_idx]);
            const bool is_candidate = priority == target_priority
                                          ? search == VictimSearch::SAME_OR_LOWER_CLASS && group_idx > target_id
                                          : may_preempt_lower_priority(target_priority, priority);
            if (!is_candidate || !is_releasable(group_idx)) {
                continue;
            }
            if (!victim_id || priority <= get_priority(sequence_groups[*victim_id])) {
                victim_id = group_idx;
            }
        }
        return victim_id;
    }

private:
    int64_t get_priority(const SequenceGroup::CPtr& sequence_group) const {
        return RequestClass{std::nullopt, m_inherited_priorities}.get_priority(sequence_group);
    }

    bool may_preempt_lower_priority(int64_t target_priority, int64_t priority) const {
        return priority < target_priority && m_config.preemption_mode != PriorityPreemptionMode::KEEP &&
               target_priority - priority >= m_config.preemption_threshold;
    }

    PrioritySchedulingConfig m_config;
    // Request id -> inherited priority for the current step; see set_in_flight_prefix_waits().
    std::shared_ptr<const std::map<uint64_t, int64_t>> m_inherited_priorities;
};

/// Factory of the scheduling policy selected by the scheduler configuration.
inline std::unique_ptr<SchedulingPolicy> create_scheduling_policy(const SchedulerConfig& config) {
    if (config.priority_scheduling_config) {
        return std::make_unique<PrioritySchedulingPolicy>(*config.priority_scheduling_config);
    }
    return std::make_unique<FcfsSchedulingPolicy>();
}

}  // namespace ov::genai
