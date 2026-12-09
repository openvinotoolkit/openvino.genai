// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace ov::genai {

/**
 * Runs the prefix restores that read the KV cache offload store (SchedulerConfig::cache_offload) on a thread of its
 * own, so neither the thread that adds a request nor a pipeline step waits for the store. Jobs run one at a time,
 * highest request priority first and in submission order within a priority; a prefix that several queued requests
 * share is therefore read once, and the later jobs find it in device memory.
 *
 * A job must not throw: it reports its failure to the pipeline itself.
 */
class PrefixFetchWorker {
public:
    PrefixFetchWorker() : m_thread{[this] {
        run();
    }} {}

    PrefixFetchWorker(const PrefixFetchWorker&) = delete;
    PrefixFetchWorker& operator=(const PrefixFetchWorker&) = delete;

    /// Drops the jobs that haven't started and waits for the running one.
    ~PrefixFetchWorker() {
        {
            std::lock_guard<std::mutex> lock{m_mutex};
            m_stop = true;
        }
        m_job_added.notify_all();
        m_thread.join();
    }

    void submit(int64_t priority, std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lock{m_mutex};
            m_jobs.push(Job{priority, m_next_order++, std::move(job)});
            ++m_num_pending;
        }
        m_job_added.notify_one();
    }

    /// @return Jobs that are queued or running.
    size_t num_pending() const {
        std::lock_guard<std::mutex> lock{m_mutex};
        return m_num_pending;
    }

    /// Waits until a job finishes or @p timeout passes; returns at once when no job is pending.
    void wait_for_progress(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock{m_mutex};
        if (m_num_pending == 0) {
            return;
        }
        const uint64_t finished = m_num_finished;
        m_job_finished.wait_for(lock, timeout, [&] {
            return m_num_finished != finished;
        });
    }

private:
    struct Job {
        int64_t priority;
        uint64_t order;
        std::function<void()> run;
    };

    struct RunsLater {
        bool operator()(const Job& lhs, const Job& rhs) const {
            return lhs.priority != rhs.priority ? lhs.priority < rhs.priority : lhs.order > rhs.order;
        }
    };

    void run() {
        std::unique_lock<std::mutex> lock{m_mutex};
        while (true) {
            m_job_added.wait(lock, [this] {
                return m_stop || !m_jobs.empty();
            });
            if (m_stop) {
                return;
            }
            Job job = m_jobs.top();
            m_jobs.pop();
            lock.unlock();
            job.run();
            lock.lock();
            --m_num_pending;
            ++m_num_finished;
            m_job_finished.notify_all();
        }
    }

    mutable std::mutex m_mutex;
    std::condition_variable m_job_added;
    std::condition_variable m_job_finished;
    std::priority_queue<Job, std::vector<Job>, RunsLater> m_jobs;
    uint64_t m_next_order = 0;
    size_t m_num_pending = 0;
    uint64_t m_num_finished = 0;
    bool m_stop = false;
    // Last member: started once the members above exist.
    std::thread m_thread;
};

}  // namespace ov::genai
