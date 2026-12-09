// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Synthetic serving workload for priority_serving_scenario: an assistant deployment where every request
// shares the same system prompt. Background jobs summarize long incident reports in a single turn.
// Interactive users hold multi-turn conversations: the first message pastes a customer email with log lines,
// follow-ups react to the answer after a think time, and every turn resends the whole conversation, so
// prefix caching can reuse the system prompt and the earlier turns. Text is generated from a fixed seed, so
// both scheduler runs receive identical sessions. Agent groups model a fan-out: an orchestrator starts several
// sub-agents at the same time, each with the same reference document and its own task, so their prompts share
// a long prefix that SchedulerConfig::share_in_flight_prefix can compute once. Tool agents call a tool at the end of
// every turn but the last and continue after the tool's latency, so their context has to survive in the prefix
// cache while other requests run (GenerationConfig::cache_retention).

#pragma once

#include <algorithm>
#include <random>
#include <string>
#include <vector>

namespace priority_serving {

// What follows a turn: the session ends, or it continues after a tool call returns.
enum class AfterTurn { DONE, TOOL_WAIT };

struct Turn {
    std::string user_message;
    // Upper bound; generation normally stops earlier at the end-of-sequence token.
    size_t max_new_tokens;
    AfterTurn after = AfterTurn::DONE;
};

struct Session {
    std::string name;
    bool interactive;
    double arrival_ms;
    // Delay between receiving an answer and sending the next turn.
    std::vector<double> think_times_ms;
    std::vector<Turn> turns;
};

// Shared by every request, so prefix caching can reuse its KV blocks across requests.
inline const std::string& system_prompt() {
    static const std::string prompt =
        "You are the operations assistant of Northwind Cloud, a hosting provider for small and medium businesses. "
        "Follow these rules in every answer. Be concise and factual; do not invent account data, prices or "
        "dates that are not present in the conversation. When a customer reports a problem, first restate the "
        "problem in one sentence, then list the most likely causes ordered by probability, then give concrete "
        "next steps the customer can perform without contacting support. Never ask for passwords, API keys or "
        "payment card numbers. If the request concerns billing, refunds or contract changes, explain that a "
        "human agent will follow up within one business day and summarize what the agent will need. For "
        "incident reports, produce a summary with the sections Impact, Timeline, Root cause, Mitigation and "
        "Follow-up actions, and keep each section under five sentences. Use metric units and UTC timestamps. "
        "Service tiers are Basic, Standard and Premium; Premium customers have a 99.95 percent availability "
        "commitment and a dedicated escalation path. Regions are eu-west, eu-central, us-east and ap-south. "
        "Maintenance windows are announced at least 72 hours in advance on the status page. If you are not "
        "sure about an answer, say so and propose how the customer can verify it.";
    return prompt;
}

// Workload size. FULL approximates a serving load; QUICK keeps the same structure (shared system prompt,
// multi-turn chats arriving during batch prefill and decode) at a size suitable for fast iterations.
struct WorkloadProfile {
    size_t num_batch_jobs;
    size_t report_timeline_entries;
    size_t batch_max_new_tokens;
    size_t num_chat_users;
    size_t max_chat_turns;
    size_t first_turn_max_new_tokens;
    size_t follow_up_max_new_tokens;
    double first_chat_arrival_ms;
    double mean_chat_inter_arrival_ms;
    double min_think_time_ms;
    double max_think_time_ms;
    int max_chat_log_lines;
    // 0 submits all batch jobs at start-up; otherwise one job arrives every this many ms.
    double batch_inter_arrival_ms;
    // Agent groups: every group's sub-agents arrive together and share the group's reference document.
    size_t num_agent_groups = 0;
    size_t agents_per_group = 0;
    size_t agent_document_entries = 0;
    size_t agent_max_new_tokens = 0;
    double first_agent_group_arrival_ms = 0.0;
    double agent_group_inter_arrival_ms = 0.0;
    // Tool agents: every turn but the last ends with a tool call, and the next turn sends the tool result.
    size_t num_tool_agents = 0;
    size_t tool_agent_turns = 0;
    size_t tool_agent_log_entries = 0;
    size_t tool_agent_max_new_tokens = 0;
    double tool_latency_ms = 0.0;
    double tool_agent_inter_arrival_ms = 0.0;

    static WorkloadProfile full() {
        return {6, 24, 192, 6, 3, 128, 96, 3000.0, 5000.0, 2000.0, 6000.0, 10, 0.0};
    }

    static WorkloadProfile quick() {
        return {2, 4, 32, 2, 2, 24, 16, 1000.0, 1500.0, 500.0, 1000.0, 2, 0.0};
    }

    // Sustained prefill contention for latency comparisons: a new long batch job arrives faster than one
    // is prefilled, so chat prompts keep arriving behind queued batch prefill; enough chat turns for
    // stable percentiles.
    static WorkloadProfile showcase() {
        return {16, 8, 32, 12, 2, 24, 16, 1000.0, 700.0, 500.0, 1000.0, 2, 500.0};
    }

    // The showcase pattern at a size where every request stays readable on one timeline chart.
    static WorkloadProfile demo() {
        return {8, 8, 32, 5, 2, 24, 16, 1500.0, 600.0, 500.0, 1000.0, 2, 300.0};
    }

    // Background batch jobs plus agent fan-outs: groups of sub-agents arrive together with a shared document.
    static WorkloadProfile fanout() {
        WorkloadProfile profile{6, 8, 32, 0, 2, 24, 16, 1000.0, 600.0, 500.0, 1000.0, 2, 400.0};
        profile.num_agent_groups = 3;
        profile.agents_per_group = 4;
        profile.agent_document_entries = 16;
        profile.agent_max_new_tokens = 24;
        profile.first_agent_group_arrival_ms = 800.0;
        profile.agent_group_inter_arrival_ms = 1500.0;
        return profile;
    }

    // Tool agents with long contexts plus a stream of batch jobs that fills the KV cache while the agents wait
    // for their tools, so the agents' contexts have to compete with batch jobs for the prefix cache.
    static WorkloadProfile retention() {
        WorkloadProfile profile{12, 8, 8, 0, 2, 24, 16, 1000.0, 600.0, 500.0, 1000.0, 2, 2500.0};
        profile.num_tool_agents = 3;
        profile.tool_agent_turns = 3;
        profile.tool_agent_log_entries = 10;
        profile.tool_agent_max_new_tokens = 16;
        profile.tool_latency_ms = 8000.0;
        profile.tool_agent_inter_arrival_ms = 300.0;
        return profile;
    }
};

class WorkloadGenerator {
public:
    WorkloadGenerator(unsigned seed, const WorkloadProfile& profile) : m_rng{seed}, m_profile{profile} {}

    std::vector<Session> generate() {
        std::vector<Session> sessions;
        // Background jobs are submitted together at start-up, as a nightly batch would be, or as a steady stream.
        for (size_t job = 0; job < m_profile.num_batch_jobs; ++job) {
            sessions.push_back({"batch-" + std::to_string(job), false, job * m_profile.batch_inter_arrival_ms, {},
                                {{incident_summary_task(), m_profile.batch_max_new_tokens}}});
        }
        // Interactive users start conversations as a Poisson process.
        std::exponential_distribution<double> inter_arrival_ms{1.0 / m_profile.mean_chat_inter_arrival_ms};
        std::uniform_real_distribution<double> think_time_ms{m_profile.min_think_time_ms, m_profile.max_think_time_ms};
        std::uniform_int_distribution<size_t> num_turns{2, m_profile.max_chat_turns};
        double arrival_ms = m_profile.first_chat_arrival_ms;
        for (size_t user = 0; user < m_profile.num_chat_users; ++user) {
            Session session{"chat-" + std::to_string(user), true, arrival_ms, {},
                            {{first_chat_message(), m_profile.first_turn_max_new_tokens}}};
            for (size_t turn = 1, count = num_turns(m_rng); turn < count; ++turn) {
                session.think_times_ms.push_back(think_time_ms(m_rng));
                session.turns.push_back({follow_up_message(), m_profile.follow_up_max_new_tokens});
            }
            sessions.push_back(std::move(session));
            arrival_ms += inter_arrival_ms(m_rng);
        }
        for (size_t group = 0; group < m_profile.num_agent_groups; ++group) {
            const std::string document = agent_document();
            const double group_arrival_ms =
                m_profile.first_agent_group_arrival_ms + group * m_profile.agent_group_inter_arrival_ms;
            for (size_t agent = 0; agent < m_profile.agents_per_group; ++agent) {
                sessions.push_back({"agent-" + std::to_string(group) + "." + std::to_string(agent), true,
                                    group_arrival_ms, {},
                                    {{document + agent_task(agent), m_profile.agent_max_new_tokens}}});
            }
        }
        for (size_t agent = 0; agent < m_profile.num_tool_agents; ++agent) {
            Session session{"agent-" + std::to_string(agent), true, agent * m_profile.tool_agent_inter_arrival_ms,
                            {}, {}};
            for (size_t turn = 0; turn < m_profile.tool_agent_turns; ++turn) {
                const bool last = turn + 1 == m_profile.tool_agent_turns;
                std::string message = turn == 0 ? tool_agent_task() : tool_result();
                message += last ? "\nGive the final answer now." : "\nName the next tool to call and its arguments.";
                session.turns.push_back({message, m_profile.tool_agent_max_new_tokens,
                                         last ? AfterTurn::DONE : AfterTurn::TOOL_WAIT});
                if (!last) {
                    session.think_times_ms.push_back(m_profile.tool_latency_ms);
                }
            }
            sessions.push_back(std::move(session));
        }
        return sessions;
    }

private:
    const std::string& pick(const std::vector<std::string>& values) {
        return values[std::uniform_int_distribution<size_t>{0, values.size() - 1}(m_rng)];
    }

    int number(int low, int high) {
        return std::uniform_int_distribution<int>{low, high}(m_rng);
    }

    std::string timestamp() {
        const int day = number(10, 28);
        const int hour = number(10, 23);
        const int minute = number(10, 59);
        return "2026-11-" + std::to_string(day) + " " + std::to_string(hour) + ":" + std::to_string(minute) + " UTC";
    }

    std::string log_line() {
        static const std::vector<std::string> statuses{"504", "503", "403", "200"};
        const std::string time = timestamp();
        const int client = number(1000, 9999);
        const std::string& status = pick(statuses);
        return time + " WARN client " + std::to_string(client) + " status " + status + " latency " +
               std::to_string(number(80, 31000)) + " ms\n";
    }

    std::string incident_summary_task() {
        static const std::vector<std::string> services{"object storage", "managed PostgreSQL", "load balancer",
                                                       "DNS resolver", "container registry", "message queue"};
        static const std::vector<std::string> regions{"eu-west", "eu-central", "us-east", "ap-south"};
        static const std::vector<std::string> causes{
            "an expired TLS certificate on an internal endpoint",
            "a configuration push that lowered the connection limit",
            "disk saturation on two storage nodes after a rebalance",
            "a memory leak introduced in the latest agent release",
            "a network partition between two availability zones"};
        static const std::vector<std::string> events{
            "alert fired for elevated 5xx error rate", "on-call engineer acknowledged the page",
            "customer tickets started to arrive", "traffic was shifted to the secondary zone",
            "rollback of the latest deployment started", "error rate returned to baseline",
            "status page was updated", "affected nodes were drained", "latency p99 exceeded 2 seconds",
            "capacity was added to the cluster", "replication lag exceeded 30 seconds"};

        const std::string service = pick(services);
        std::string report = "Summarize the following incident report for the weekly operations review.\n\n";
        report += "Incident INC-" + std::to_string(number(10000, 99999)) + ": degraded " + service + " in " +
                  pick(regions) + ".\nDetected: " + timestamp() + ". Severity: SEV-" + std::to_string(number(1, 3)) +
                  ".\nAffected customers: " + std::to_string(number(40, 2500)) + ", of which " +
                  std::to_string(number(3, 120)) + " on the Premium tier.\n\nTimeline:\n";
        for (size_t entry = 0; entry < m_profile.report_timeline_entries; ++entry) {
            const std::string time = timestamp();
            const std::string& event = pick(events);
            const int node = number(1, 64);
            report += "- " + time + ": " + event + " (" + service + ", node " + std::to_string(node) +
                      ", error rate " + std::to_string(number(1, 40)) + "%).\n";
        }
        report += "\nInvestigation notes: engineers found " + pick(causes) + ". A secondary contributing factor was " +
                  pick(causes) + ". Monitoring did not alert on the early symptoms because the threshold was set to " +
                  std::to_string(number(50, 95)) + " percent. " + std::to_string(number(2, 9)) +
                  " follow-up tickets were opened.\n";
        return report;
    }

    // The document every sub-agent of a group receives first, so the group's prompts share it as a prefix.
    std::string agent_document() {
        std::string document = "You are a sub-agent of an incident investigation. Read the service log below; the "
                               "orchestrator gives each sub-agent its own task after it.\n\nService log:\n";
        for (size_t entry = 0; entry < m_profile.agent_document_entries; ++entry) {
            document += log_line();
        }
        return document;
    }

    std::string tool_agent_task() {
        std::string task = "You are an investigation agent with the tools query_metrics, read_logs and open_ticket. "
                           "Find the cause of the latency regression in the service log below.\n\nService log:\n";
        for (size_t entry = 0; entry < m_profile.tool_agent_log_entries; ++entry) {
            task += log_line();
        }
        return task;
    }

    std::string tool_result() {
        std::string result = "Tool result:\n";
        for (int line = 0; line < 2; ++line) {
            result += log_line();
        }
        return result;
    }

    static std::string agent_task(size_t agent) {
        static const std::vector<std::string> tasks{
            "List the clients with repeated 5xx responses.",
            "Estimate when the latency started to grow.",
            "Say whether the 403 responses are related to the timeouts.",
            "Propose one next step for the on-call engineer."};
        return "\nYour task: " + tasks[agent % tasks.size()];
    }

    std::string first_chat_message() {
        static const std::vector<std::string> names{"Alice", "Bogdan", "Chen", "Dana", "Emeka", "Farah", "Goran",
                                                    "Hana"};
        static const std::vector<std::string> tiers{"Basic", "Standard", "Premium"};
        static const std::vector<std::string> products{"Standard VPS", "managed PostgreSQL", "object storage bucket",
                                                       "Kubernetes cluster", "load balancer"};
        static const std::vector<std::string> regions{"eu-west", "us-east", "ap-south"};
        static const std::vector<std::string> symptoms{
            "requests time out after about 30 seconds",
            "the dashboard shows the instance as stopped although it still answers ping",
            "backups have not completed for the last three nights",
            "the invoice lists two charges for the same month",
            "deployments fail with a permission denied error on the registry",
            "write latency doubled after the maintenance window"};
        static const std::vector<std::string> questions{
            "What should I check first, and is this related to the recent maintenance?",
            "Can you tell me the most likely cause and what I can do right now?",
            "Is there a workaround until the issue is fixed?",
            "Do I need to contact billing, and what information should I prepare?"};

        const std::string& name = pick(names);
        const std::string& tier = pick(tiers);
        const std::string since = timestamp();
        const std::string& product = pick(products);
        const std::string& region = pick(regions);
        const std::string& symptom = pick(symptoms);
        std::string message = "Hi, this is " + name + " from a " + tier + " account. Since " + since + " our " +
                              product + " in " + region + " misbehaves: " + symptom +
                              ". Here is what we see in our logs:\n";
        for (int line = 0, count = number(std::min(4, m_profile.max_chat_log_lines), m_profile.max_chat_log_lines);
             line < count;
             ++line) {
            message += log_line();
        }
        message += "We did not change our configuration. " + pick(questions);
        return message;
    }

    std::string follow_up_message() {
        static const std::vector<std::string> reactions{
            "Thanks. I restarted the service as you suggested, but the problem is still there.",
            "I checked the status page and there is no announced maintenance for our region.",
            "The connection limit looks fine to me, it is set to 500.",
            "We rolled back our last deployment and the errors became less frequent but did not disappear."};
        static const std::vector<std::string> questions{
            "What else can I check?", "Should I open a ticket with the escalation team?",
            "Could this be a problem on your side?", "How do I collect more diagnostic data?"};
        std::string message = pick(reactions) + " New log lines:\n";
        for (int line = 0, count = number(1, std::min(3, m_profile.max_chat_log_lines)); line < count; ++line) {
            message += log_line();
        }
        return message + pick(questions);
    }

    std::mt19937 m_rng;
    WorkloadProfile m_profile;
};

}  // namespace priority_serving
