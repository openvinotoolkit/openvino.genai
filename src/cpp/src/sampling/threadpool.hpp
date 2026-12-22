// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <iostream>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

class ThreadPool {

private:
    std::vector<std::thread> threads;
    std::queue<std::function<void()>> tasks;
    std::mutex queue_mutex;
    std::atomic_flag parallel_region = ATOMIC_FLAG_INIT;
    std::condition_variable cv;
    bool stop{false};

public:
    ThreadPool(const ThreadPool& rhs) = delete;
    ThreadPool(ThreadPool&& rhs) = delete;
    ThreadPool(size_t num_threads = std::thread::hardware_concurrency())
    {
        for (size_t i = 0; i < num_threads; ++i) {
            threads.emplace_back([this] {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lock(queue_mutex);
                        cv.wait(lock, [this] {
                            return !tasks.empty() || stop;
                        });
                        if (stop && tasks.empty()) {
                            return;
                        }
                        task = std::move(tasks.front());
                        tasks.pop();
                    }
                    task();
                }
            });
        }
    }

    ~ThreadPool()
    {
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            stop = true;
        }
        cv.notify_all();
        for (auto& thread : threads) {
            thread.join();
        }
    }

    size_t size() const {
        return threads.size();
    }

    template <typename F>
    void parallel_for(size_t count, F&& fn) {
        if (!try_parallel_for(count, fn)) {
            for (size_t i = 0; i < count; ++i)
                fn(i);
        }
    }

    // Request tasks also run on this pool. Only one may wait for nested tasks. On contention
    // run nothing: optional work (validation lookahead) need not be performed serially.
    template <typename F>
    bool try_parallel_for(size_t count, F&& fn) {
        const size_t lanes = std::min(count, size());
        if (lanes <= 1 || parallel_region.test_and_set())
            return false;
        struct Reset {
            std::atomic_flag& flag;
            ~Reset() {
                flag.clear();
            }
        } reset{parallel_region};
        // The caller participates. Join even on submission failure: fn may reference local buffers.
        const auto run = [&](size_t lane) {
            for (size_t i = lane; i < count; i += lanes)
                fn(i);
        };
        std::vector<std::future<void>> workers;
        workers.reserve(lanes - 1);
        try {
            for (size_t lane = 1; lane < lanes; ++lane)
                workers.emplace_back(submit(run, lane));
            run(0);
            for (auto& worker : workers)
                worker.get();
        } catch (...) {
            for (auto& worker : workers)
                if (worker.valid())
                    worker.wait();
            throw;
        }
        return true;
    }

    template <typename F, typename... Args>
    auto submit(F&& f, Args&&... args) -> std::future<std::invoke_result_t<F, Args...>>
    {
        using return_type = std::invoke_result_t<F, Args...>;
        auto task = std::make_shared<std::packaged_task<return_type()>>(
            std::bind(std::forward<F>(f), std::forward<Args>(args)...)
        );
        std::future<return_type> result = task->get_future();
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            tasks.emplace([task]() { (*task)(); });
        }
        cv.notify_one();
        return result;
    }
};
