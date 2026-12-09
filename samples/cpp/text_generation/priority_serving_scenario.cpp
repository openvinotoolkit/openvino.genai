// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Serving scenario: one pipeline runs background batch jobs (long incident reports to summarize) while
// interactive users hold multi-turn support conversations. Every request shares the deployment's system
// prompt, prefix caching and chunked prefill are on, users arrive at random (seeded) times and answers stop
// at the end-of-sequence token. The workload is generated in priority_serving_workload.hpp. It runs with the
// default scheduler and with priority scheduling, where interactive requests have priority 1 and batch jobs
// have priority 0. The sample prints the latency that users and batch jobs observe in each run.
//
// Pass "quick" as the third argument to run a small workload for fast implementation iterations,
// "pressure" to run it with a KV cache too small for its peak demand, so KV reclaim paths run, or
// "showcase" to compare latencies under sustained prefill contention, or "demo" for the showcase pattern
// with few enough requests to read every request on a timeline chart. "fanout" replaces the chat users with
// groups of sub-agents that arrive together and share a long document, and adds runs with
// SchedulerConfig::share_in_flight_prefix, which computes each group's shared prefix once: with priority
// scheduling and without it. "retention" runs tool agents that pause for tool calls while batch jobs fill a small
// KV cache, without and with GenerationConfig::cache_retention: a call that ends with a tool call keeps its
// context, and an agent's last call and batch jobs are evicted first.
//
// Set OV_GENAI_SCHEDULER_TRACE=<prefix> to dump per-step scheduler state to <prefix>.<run>.jsonl (0: default,
// 1: priority, 2: priority with prefix sharing, 3: prefix sharing only; for "retention" 0: default, 1: retention
// hints) and the generated tokens to <prefix>.results.json, with the run names in <prefix>.runs.json. Check the runs
// with tools/continuous_batching/priority_trace/check_priority_run.py and render them with
// tools/continuous_batching/priority_trace/visualize_scheduler_trace.py.
//
// Set PRIORITY_SERVING_OFFLOAD_DIR=<dir> to run each run again with KV cache offload (SchedulerConfig::cache_offload)
// into an empty 1 GB store under <dir>, named "<run>+offload" and traced after the runs above. Runs with prefix
// sharing have no offload variant. Every run then starts after a pause, so the paired runs see the same CPU state.
// Set PRIORITY_SERVING_NUM_KV_BLOCKS=<n> to size the KV cache in blocks instead of the workload's default.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "priority_serving_workload.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct TurnResult {
    std::string session;
    size_t turn;
    bool interactive;
    uint64_t request_id;
    size_t prompt_tokens;
    double submit_ms;
    std::optional<double> first_token_ms;
    double finish_ms = 0;
    size_t num_tokens = 0;
    ov::genai::GenerationStatus status = ov::genai::GenerationStatus::RUNNING;
    std::string text;
    std::vector<int64_t> generated_ids;

    double ttft() const {
        return first_token_ms.value_or(finish_ms) - submit_ms;
    }
    double e2e() const {
        return finish_ms - submit_ms;
    }
};

struct SessionState {
    const priority_serving::Session* session;
    ov::genai::ChatHistory history;
    size_t next_turn = 0;
    double next_arrival_ms;
    ov::genai::GenerationHandle handle;
    std::vector<int64_t> generated_ids;
    size_t result_index = 0;
};

struct Stats {
    std::vector<TurnResult> turns;
    double makespan = 0;
};

double mean(const std::vector<double>& values) {
    return values.empty() ? 0.0 : std::accumulate(values.begin(), values.end(), 0.0) / values.size();
}

double percentile(std::vector<double> values, double fraction) {
    if (values.empty())
        return 0.0;
    std::sort(values.begin(), values.end());
    return values[std::min(values.size() - 1, static_cast<size_t>(fraction * values.size()))];
}

Stats run(const std::string& models_path,
          const std::string& device,
          const std::vector<priority_serving::Session>& sessions,
          const std::optional<ov::genai::PrioritySchedulingConfig>& priority_config,
          bool share_in_flight_prefix,
          bool cache_retention,
          std::optional<size_t> num_kv_blocks,
          const std::optional<std::filesystem::path>& offload_dir) {
    ov::genai::SchedulerConfig scheduler_config;
    scheduler_config.cache_size = 8;
    if (num_kv_blocks) {
        scheduler_config.num_kv_blocks = *num_kv_blocks;
    }
    scheduler_config.enable_prefix_caching = true;  // reuse the system prompt and earlier turns across requests
    scheduler_config.dynamic_split_fuse = true;     // chunked prefill
    scheduler_config.max_num_batched_tokens = 256;  // prefill chunk / step token budget
    scheduler_config.priority_scheduling_config = priority_config;
    scheduler_config.share_in_flight_prefix = share_in_flight_prefix;
    if (offload_dir) {
        // An empty store per run, so a run never reads the blocks that an earlier run of the same model stored.
        std::filesystem::remove_all(*offload_dir);
        std::filesystem::create_directories(*offload_dir);
        ov::genai::CacheOffloadConfig offload_config;
        offload_config.ssd_cache_capacity_gb = 1;
        offload_config.kv_cache_dir = offload_dir->string();
        scheduler_config.cache_offload = offload_config;
    }
    ov::genai::ContinuousBatchingPipeline pipe(models_path, scheduler_config, device);
    ov::genai::Tokenizer tokenizer = pipe.get_tokenizer();
    // Answer directly instead of emitting a reasoning block; ignored by templates without this switch.
    const ov::genai::JsonContainer template_context{{"enable_thinking", false}};

    std::vector<SessionState> states;
    for (const priority_serving::Session& session : sessions) {
        ov::genai::ChatHistory history;
        history.push_back({{"role", "system"}, {"content", priority_serving::system_prompt()}});
        states.push_back({&session, std::move(history), 0, session.arrival_ms, {}, {}, 0});
    }
    // The first template rendering and tokenization are slow; keep them out of the measured timeline.
    ov::genai::ChatHistory warm_up = states.front().history;
    warm_up.push_back({{"role", "user"}, {"content", "warm-up"}});
    tokenizer.encode(tokenizer.apply_chat_template(warm_up, true, {}, std::nullopt, template_context));

    Stats stats;
    const Clock::time_point start = Clock::now();
    auto now_ms = [&] {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    auto is_done = [](const SessionState& state) {
        return !state.handle && state.next_turn == state.session->turns.size();
    };

    uint64_t next_request_id = 0;
    while (!std::all_of(states.begin(), states.end(), is_done)) {
        for (SessionState& state : states) {
            if (state.handle || is_done(state) || state.next_arrival_ms > now_ms())
                continue;
            const priority_serving::Turn& turn = state.session->turns[state.next_turn];
            state.history.push_back({{"role", "user"}, {"content", turn.user_message}});
            const std::string prompt = tokenizer.apply_chat_template(state.history, true, {}, std::nullopt, template_context);

            ov::genai::GenerationConfig config = pipe.get_config();
            config.max_new_tokens = turn.max_new_tokens;
            // Greedy decoding keeps both runs comparable; serving deployments usually sample.
            config.do_sample = false;
            // Chat templates end a turn with the tokenizer's EOS, which generation_config.json may not list.
            config.stop_token_ids.insert(tokenizer.get_eos_token_id());
            config.priority = state.session->interactive ? 1 : 0;
            config.apply_chat_template = false;
            if (cache_retention) {
                // What an agent framework knows when it sends the call: a call that ends with a tool call is
                // resumed after the tool's latency; a last call or a batch job won't be resumed.
                if (turn.after == priority_serving::AfterTurn::TOOL_WAIT) {
                    const double tool_latency_ms = state.session->think_times_ms[state.next_turn];
                    config.cache_retention = ov::genai::CacheRetentionConfig{
                        10, std::chrono::milliseconds(static_cast<int64_t>(2 * tool_latency_ms))};
                } else {
                    config.cache_retention = ov::genai::CacheRetentionConfig{-1};
                }
            }

            state.result_index = stats.turns.size();
            stats.turns.push_back({state.session->name, state.next_turn, state.session->interactive, next_request_id,
                                   tokenizer.encode(prompt).input_ids.get_size(), now_ms()});
            state.generated_ids.clear();
            state.handle = pipe.add_request(next_request_id++, prompt, config);
        }

        if (!pipe.has_non_finished_requests()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }
        pipe.step();
        const double step_end_ms = now_ms();

        for (SessionState& state : states) {
            if (!state.handle)
                continue;
            TurnResult& result = stats.turns[state.result_index];
            while (state.handle->can_read()) {
                for (const auto& [sequence_id, output] : state.handle->read()) {
                    if (!output.generated_ids.empty() && !result.first_token_ms)
                        result.first_token_ms = step_end_ms;
                    state.generated_ids.insert(state.generated_ids.end(),
                                               output.generated_ids.begin(),
                                               output.generated_ids.end());
                }
            }
            if (state.handle->get_status() == ov::genai::GenerationStatus::RUNNING)
                continue;
            result.finish_ms = step_end_ms;
            result.num_tokens = state.generated_ids.size();
            result.status = state.handle->get_status();
            result.generated_ids = state.generated_ids;
            result.text = tokenizer.decode(state.generated_ids);
            state.history.push_back({{"role", "assistant"}, {"content", result.text}});
            state.handle.reset();
            if (++state.next_turn < state.session->turns.size())
                state.next_arrival_ms = step_end_ms + state.session->think_times_ms[state.next_turn - 1];
            stats.makespan = std::max(stats.makespan, step_end_ms);
        }
    }
    return stats;
}

void print_turns(const std::string& title, const Stats& stats) {
    std::cout << "\n" << title << "\n"
              << std::setw(8) << "request" << std::setw(10) << "session" << std::setw(6) << "turn" << std::setw(15)
              << "prompt tokens" << std::setw(13) << "sent at, ms" << std::setw(24) << "first token after, ms"
              << std::setw(24) << "full answer after, ms" << std::setw(15) << "answer tokens" << '\n';
    for (const TurnResult& turn : stats.turns) {
        std::cout << std::setw(8) << turn.request_id << std::setw(10) << turn.session << std::setw(6) << turn.turn
                  << std::setw(15) << turn.prompt_tokens << std::setw(13) << turn.submit_ms << std::setw(24)
                  << turn.ttft() << std::setw(24) << turn.e2e() << std::setw(15) << turn.num_tokens << '\n';
    }
}

struct Summary {
    double chat_ttft_avg, chat_ttft_p50, chat_ttft_p90, chat_ttft_max, chat_itl, chat_e2e, resumed_ttft, batch_ttft,
        batch_e2e, makespan, throughput;
};

Summary summarize(const Stats& stats) {
    std::vector<double> chat_ttft, chat_itl, chat_e2e, resumed_ttft, batch_ttft, batch_e2e;
    size_t total_tokens = 0;
    for (const TurnResult& turn : stats.turns) {
        total_tokens += turn.num_tokens;
        if (turn.interactive) {
            if (turn.turn > 0)
                resumed_ttft.push_back(turn.ttft());
            chat_ttft.push_back(turn.ttft());
            chat_e2e.push_back(turn.e2e());
            if (turn.num_tokens > 1)
                chat_itl.push_back((turn.e2e() - turn.ttft()) / (turn.num_tokens - 1));
        } else {
            batch_ttft.push_back(turn.ttft());
            batch_e2e.push_back(turn.e2e());
        }
    }
    return {mean(chat_ttft),
            percentile(chat_ttft, 0.5),
            percentile(chat_ttft, 0.9),
            chat_ttft.empty() ? 0.0 : *std::max_element(chat_ttft.begin(), chat_ttft.end()),
            mean(chat_itl),
            mean(chat_e2e),
            mean(resumed_ttft),
            mean(batch_ttft),
            mean(batch_e2e),
            stats.makespan,
            total_tokens / (stats.makespan / 1000.0)};
}

ov::genai::PriorityPreemptionMode parse_mode(const std::string& mode) {
    if (mode == "KEEP")
        return ov::genai::PriorityPreemptionMode::KEEP;
    if (mode == "KEEP_IF_POSSIBLE")
        return ov::genai::PriorityPreemptionMode::KEEP_IF_POSSIBLE;
    throw std::runtime_error("Unknown preemption mode " + mode + ", expected KEEP or KEEP_IF_POSSIBLE");
}

}  // namespace

constexpr int kPauseBetweenRunsS = 60;

struct RunSpec {
    std::string name;
    std::optional<ov::genai::PrioritySchedulingConfig> priority_config;
    bool share_in_flight_prefix;
    bool cache_retention = false;
    bool cache_offload = false;
};

int main(int argc, char* argv[]) try {
    const std::vector<std::string> sizes{"quick", "pressure", "showcase", "demo", "fanout", "retention"};
    if (argc < 2 || argc > 6 || (argc >= 4 && std::find(sizes.begin(), sizes.end(), argv[3]) == sizes.end()))
        throw std::runtime_error(std::string{"Usage: "} + argv[0] +
                                 " <MODEL_DIR> [KEEP|KEEP_IF_POSSIBLE] [quick|pressure|showcase|demo|fanout|retention]"
                                 " [PREEMPTION_THRESHOLD] [MAX_LOWER_PRIORITY_TOKENS_PER_STEP|unlimited]");
    const std::string models_path = argv[1];
    const std::string device = "CPU";  // GPU can be used as well

    ov::genai::PrioritySchedulingConfig priority_config;
    priority_config.preemption_mode = parse_mode(argc >= 3 ? argv[2] : "KEEP");
    if (argc >= 5)
        priority_config.preemption_threshold = std::stoll(argv[4]);
    if (argc == 6 && std::string{argv[5]} != "unlimited")
        priority_config.max_lower_priority_tokens_per_step = std::stoul(argv[5]);
    // "quick" runs a small workload with the same structure for fast implementation iterations;
    // "pressure" runs it with a KV cache too small for the peak demand.
    const std::string size = argc >= 4 ? argv[3] : "full";
    // "pressure": below the quick workload's peak usage with TinyLlama (about 60 blocks), so KV reclaim paths run in
    // the priority run while the default run, which cannot preempt during prefill, still fits. "retention": room for
    // the tool agents' contexts or for a few batch jobs, not for both.
    std::optional<size_t> num_kv_blocks;
    if (size == "pressure")
        num_kv_blocks = 56;
    if (size == "retention")
        num_kv_blocks = 112;
    // How much a workload's cache is short of its peak depends on how fast the device runs it; this sets the size.
    if (const char* blocks = std::getenv("PRIORITY_SERVING_NUM_KV_BLOCKS"); blocks && blocks[0] != '\0')
        num_kv_blocks = std::stoul(blocks);
    const priority_serving::WorkloadProfile profile = size == "full"        ? priority_serving::WorkloadProfile::full()
                                                      : size == "showcase"  ? priority_serving::WorkloadProfile::showcase()
                                                      : size == "demo"      ? priority_serving::WorkloadProfile::demo()
                                                      : size == "fanout"    ? priority_serving::WorkloadProfile::fanout()
                                                      : size == "retention" ? priority_serving::WorkloadProfile::retention()
                                                                            : priority_serving::WorkloadProfile::quick();
    const std::vector<priority_serving::Session> sessions = priority_serving::WorkloadGenerator{42, profile}.generate();

    std::cout << "Workload (" << size
              << "): shared system prompt; prefix caching and chunked prefill (256 tokens per step) on.\n"
              << "  " << profile.num_batch_jobs << " batch incident summaries (priority 0, up to "
              << profile.batch_max_new_tokens << " tokens) "
              << (profile.batch_inter_arrival_ms > 0 ? "arrive every " + std::to_string(int(profile.batch_inter_arrival_ms)) + " ms"
                                                     : std::string{"start at 0 ms"})
              << ";\n"
              << "  " << profile.num_chat_users << " chat users (priority 1, 2-" << profile.max_chat_turns
              << " turns, up to " << profile.first_turn_max_new_tokens
              << " tokens) start conversations as a Poisson process from " << profile.first_chat_arrival_ms
              << " ms (mean gap " << profile.mean_chat_inter_arrival_ms << " ms) and think "
              << profile.min_think_time_ms << "-" << profile.max_think_time_ms << " ms between turns";
    if (profile.num_agent_groups > 0) {
        std::cout << ";\n  " << profile.num_agent_groups << " agent groups of " << profile.agents_per_group
                  << " sub-agents (priority 1, up to " << profile.agent_max_new_tokens
                  << " tokens) with a shared document arrive every " << profile.agent_group_inter_arrival_ms
                  << " ms from " << profile.first_agent_group_arrival_ms << " ms";
    }
    if (profile.num_tool_agents > 0) {
        std::cout << ";\n  " << profile.num_tool_agents << " tool agents (" << profile.tool_agent_turns
                  << " turns, the first ones end with a tool call that takes " << profile.tool_latency_ms
                  << " ms) start every " << profile.tool_agent_inter_arrival_ms << " ms";
    }
    std::cout << ".\n";

    std::vector<RunSpec> runs{{"default", std::nullopt, false}, {"priority", priority_config, false}};
    if (size == "retention") {
        runs = {{"default", std::nullopt, false}, {"retention", std::nullopt, false, true}};
    }
    if (size == "fanout") {
        runs.push_back({"priority+share", priority_config, true});
        runs.push_back({"share", std::nullopt, true});
    }
    // Each run again with KV cache offload, into a store under this directory. Prefix sharing is not supported
    // together with offload yet, so its runs have no offload variant.
    std::optional<std::filesystem::path> offload_root;
    if (const char* offload_dir = std::getenv("PRIORITY_SERVING_OFFLOAD_DIR"); offload_dir && offload_dir[0] != '\0') {
        offload_root = offload_dir;
        const size_t num_base_runs = runs.size();
        for (size_t i = 0; i < num_base_runs; ++i) {
            if (!runs[i].share_in_flight_prefix) {
                RunSpec offload_run = runs[i];
                offload_run.name += "+offload";
                offload_run.cache_offload = true;
                runs.push_back(offload_run);
            }
        }
    }
    std::cout << std::fixed << std::setprecision(1);
    std::vector<Stats> stats;
    for (const RunSpec& spec : runs) {
        // CPUs boost above their sustained clock for a limited time after idling, so a run that starts right
        // after another one is slower. For latency comparisons, start every run from the same idle state.
        if (!stats.empty() &&
            (size == "showcase" || size == "demo" || size == "fanout" || size == "retention" || offload_root)) {
            std::cout << "Pausing " << kPauseBetweenRunsS << " s so every run starts from an idle CPU..." << std::endl;
            std::this_thread::sleep_for(std::chrono::seconds(kPauseBetweenRunsS));
        }
        std::cout << "\nRunning " << spec.name;
        if (spec.priority_config) {
            std::cout << " (" << spec.priority_config->to_string() << ")";
        }
        std::cout << "..." << std::endl;
        std::optional<std::filesystem::path> offload_dir;
        if (spec.cache_offload) {
            offload_dir = *offload_root / ("run_" + std::to_string(stats.size()));
        }
        stats.push_back(run(models_path, device, sessions, spec.priority_config, spec.share_in_flight_prefix,
                            spec.cache_retention, num_kv_blocks, offload_dir));
    }

    for (size_t i = 0; i < runs.size(); ++i) {
        print_turns(runs[i].name + ", per request:", stats[i]);
    }

    std::vector<Summary> summaries;
    for (const Stats& run_stats : stats) {
        summaries.push_back(summarize(run_stats));
    }
    std::cout << "\n" << std::setw(40) << std::left << "metric" << std::right;
    for (const RunSpec& spec : runs) {
        std::cout << std::setw(16) << spec.name;
    }
    std::cout << "  (change from " << runs.front().name << ")\n";
    auto row = [&](const std::string& name, double Summary::*field, const std::string& unit) {
        std::cout << std::setw(40) << std::left << name << std::right;
        const double reference = summaries.front().*field;
        for (const Summary& summary : summaries) {
            std::ostringstream cell;
            cell << std::fixed << std::setprecision(1) << summary.*field;
            if (&summary != &summaries.front() && reference != 0.0) {
                cell << " (" << std::showpos << std::setprecision(0) << (summary.*field - reference) / reference * 100.0
                     << "%)";
            }
            std::cout << std::setw(16) << cell.str();
        }
        std::cout << "  " << unit << '\n';
    };
    row("interactive: time to first token, mean", &Summary::chat_ttft_avg, "ms");
    row("interactive: time to first token, median", &Summary::chat_ttft_p50, "ms");
    row("interactive: time to first token, 90th pct", &Summary::chat_ttft_p90, "ms");
    row("interactive: time to first token, worst", &Summary::chat_ttft_max, "ms");
    row("interactive: time between tokens, mean", &Summary::chat_itl, "ms");
    row("interactive: time to full answer, mean", &Summary::chat_e2e, "ms");
    row("interactive: resumed turn first token, mean", &Summary::resumed_ttft, "ms");
    row("batch: time to first token, mean", &Summary::batch_ttft, "ms");
    row("batch: time to full answer, mean", &Summary::batch_e2e, "ms");
    row("all: workload duration", &Summary::makespan, "ms");
    row("all: generated tokens per second", &Summary::throughput, "tokens/s");

    // The check script compares the runs using these results and the scheduler traces.
    if (const char* trace_prefix = std::getenv("OV_GENAI_SCHEDULER_TRACE")) {
        const std::string results_path = std::string(trace_prefix) + ".results.json";
        std::ofstream results{results_path};
        results << "[";
        for (size_t run_index = 0; run_index < stats.size(); ++run_index) {
            results << (run_index ? ",[" : "[");
            for (size_t i = 0; i < stats[run_index].turns.size(); ++i) {
                const TurnResult& turn = stats[run_index].turns[i];
                results << (i ? "," : "") << "{\"request_id\":" << turn.request_id << ",\"session\":\""
                        << turn.session << "\",\"turn\":" << turn.turn << ",\"finished\":"
                        << (turn.status == ov::genai::GenerationStatus::FINISHED ? "true" : "false")
                        << ",\"generated_ids\":[";
                for (size_t t = 0; t < turn.generated_ids.size(); ++t) {
                    results << (t ? "," : "") << turn.generated_ids[t];
                }
                results << "]}";
            }
            results << "]";
        }
        results << "]\n";
        std::ofstream run_names{std::string(trace_prefix) + ".runs.json"};
        run_names << "[";
        for (size_t run_index = 0; run_index < runs.size(); ++run_index) {
            run_names << (run_index ? "," : "") << '"' << runs[run_index].name << '"';
        }
        run_names << "]\n";
        std::cout << "\nResults written to " << results_path << "; check them with\n"
                  << "  python tools/continuous_batching/priority_trace/check_priority_run.py " << trace_prefix << '\n';
    }
} catch (const std::exception& error) {
    try {
        std::cerr << error.what() << '\n';
    } catch (const std::ios_base::failure&) {}
    return EXIT_FAILURE;
} catch (...) {
    try {
        std::cerr << "Non-exception object thrown\n";
    } catch (const std::ios_base::failure&) {}
    return EXIT_FAILURE;
}
