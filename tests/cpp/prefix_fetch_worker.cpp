// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <vector>

#include "continuous_batching/prefix_fetch_worker.hpp"

using ov::genai::PrefixFetchWorker;

TEST(PrefixFetchWorker, runs_higher_priority_jobs_first_and_equal_priorities_in_submission_order) {
    PrefixFetchWorker worker;
    std::promise<void> release_blocker;
    std::shared_future<void> blocker_released = release_blocker.get_future().share();
    std::promise<void> blocker_started;
    std::mutex order_mutex;
    std::vector<int> order;
    const auto record = [&](int id) {
        return [&, id] {
            std::lock_guard<std::mutex> lock{order_mutex};
            order.push_back(id);
        };
    };

    // Holds the worker, so the jobs below are queued together.
    worker.submit(0, [&] {
        blocker_started.set_value();
        blocker_released.wait();
    });
    blocker_started.get_future().wait();
    worker.submit(0, record(1));
    worker.submit(1, record(2));
    worker.submit(0, record(3));
    worker.submit(1, record(4));
    EXPECT_EQ(worker.num_pending(), 5);
    release_blocker.set_value();

    while (worker.num_pending() > 0) {
        worker.wait_for_progress(std::chrono::milliseconds(100));
    }
    EXPECT_EQ(order, (std::vector<int>{2, 4, 1, 3}));
}

TEST(PrefixFetchWorker, destruction_drops_queued_jobs_and_waits_for_the_running_one) {
    std::promise<void> release_blocker;
    std::shared_future<void> blocker_released = release_blocker.get_future().share();
    std::promise<void> blocker_started;
    bool blocker_finished = false;
    bool queued_job_ran = false;
    std::future<void> destroyed;
    {
        auto worker = std::make_unique<PrefixFetchWorker>();
        worker->submit(0, [&] {
            blocker_started.set_value();
            blocker_released.wait();
            blocker_finished = true;
        });
        blocker_started.get_future().wait();
        worker->submit(0, [&] {
            queued_job_ran = true;
        });
        destroyed = std::async(std::launch::async, [worker = std::move(worker)]() mutable {
            worker.reset();
        });
        // Destruction sets the stop flag at once and then waits for the running job.
        EXPECT_EQ(destroyed.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
        release_blocker.set_value();
    }
    destroyed.wait();
    EXPECT_TRUE(blocker_finished);
    EXPECT_FALSE(queued_job_ran);
}
