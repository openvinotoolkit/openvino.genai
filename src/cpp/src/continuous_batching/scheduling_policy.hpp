// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "sequence_group.hpp"

namespace ov::genai {

/// A request that waits in this step for another running request to compute their shared prompt prefix
/// (SchedulerConfig::share_in_flight_prefix).
struct InFlightPrefixWait {
    uint64_t waiter_request_id;
    uint64_t writer_request_id;
};

/// Requests that ContinuousBatchingScheduler schedules together in one part of a schedule() call.
struct RequestClass {
    /// Unset: the class contains every request.
    std::optional<int64_t> priority;
    /// Request id -> priority a request runs at in this step when it is higher than its own (priority inheritance).
    std::shared_ptr<const std::map<uint64_t, int64_t>> inherited_priorities;

    /// @return The priority @p sequence_group runs at in this step.
    int64_t get_priority(const SequenceGroup::CPtr& sequence_group) const {
        if (inherited_priorities) {
            const auto it = inherited_priorities->find(sequence_group->get_request_id());
            if (it != inherited_priorities->end()) {
                return it->second;
            }
        }
        return sequence_group->get_sampling_parameters().priority;
    }

    bool contains(const SequenceGroup::CPtr& sequence_group) const {
        return !priority || get_priority(sequence_group) == *priority;
    }
};

/// Which requests may lose their KV cache to the target request.
enum class VictimSearch {
    /// Decode needs a slot: requests of the target's class placed after it, and lower classes.
    SAME_OR_LOWER_CLASS,
    /// A prompt chunk needs slots: lower classes only.
    LOWER_CLASS_ONLY,
};

/**
 * Decides the order in which ContinuousBatchingScheduler serves requests (Strategy pattern).
 * The scheduler keeps the mechanism: token budget accounting, KV allocation, preemption and restore.
 * The policy only answers questions about requests and never changes scheduler or cache state.
 */
class SchedulingPolicy {
public:
    virtual ~SchedulingPolicy() = default;

    /// Sets the requests that wait for another request's in-flight prefix in the coming schedule() call.
    /// A policy may let the writer run ahead for its waiters.
    virtual void set_in_flight_prefix_waits(const std::vector<SequenceGroup::Ptr>& /* sequence_groups */,
                                            const std::vector<InFlightPrefixWait>& /* prefix_waits */) {}

    /// Classes of one schedule() call in scheduling order. The scheduler runs its decode and prompt phases once
    /// per class, so earlier classes take the token budget first.
    virtual std::vector<RequestClass> get_classes(const std::vector<SequenceGroup::Ptr>& sequence_groups) const = 0;

    /// Token budget that the first class and all later classes share in one step, given the tokens that the
    /// first class scheduled.
    virtual size_t get_step_token_budget(size_t num_tokens_of_first_class, size_t max_num_batched_tokens) const = 0;

    /// Selects the request whose KV cache is released next for the request at @p target_id.
    /// @param is_releasable tells whether releasing a request's cache can free any block now.
    virtual std::optional<size_t> select_victim(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                                size_t target_id,
                                                VictimSearch search,
                                                const std::function<bool(size_t)>& is_releasable) const = 0;
};

/// Default policy: one class, the whole budget, and the most recently added request after the target as victim.
class FcfsSchedulingPolicy : public SchedulingPolicy {
public:
    std::vector<RequestClass> get_classes(const std::vector<SequenceGroup::Ptr>&) const override {
        return {RequestClass{}};
    }

    size_t get_step_token_budget(size_t, size_t max_num_batched_tokens) const override {
        return max_num_batched_tokens;
    }

    std::optional<size_t> select_victim(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                        size_t target_id,
                                        VictimSearch search,
                                        const std::function<bool(size_t)>& is_releasable) const override {
        if (search == VictimSearch::LOWER_CLASS_ONLY) {
            return std::nullopt;
        }
        for (size_t group_idx = sequence_groups.size(); group_idx > target_id + 1;) {
            --group_idx;
            if (is_releasable(group_idx)) {
                return group_idx;
            }
        }
        return std::nullopt;
    }
};

}  // namespace ov::genai
