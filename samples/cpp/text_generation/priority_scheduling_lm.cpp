// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "openvino/genai/continuous_batching_pipeline.hpp"

namespace {

ov::genai::PriorityPreemptionMode parse_mode(const std::string& mode) {
    if (mode == "KEEP")
        return ov::genai::PriorityPreemptionMode::KEEP;
    if (mode == "KEEP_IF_POSSIBLE")
        return ov::genai::PriorityPreemptionMode::KEEP_IF_POSSIBLE;
    throw std::runtime_error("Unknown preemption mode " + mode + ", expected KEEP or KEEP_IF_POSSIBLE");
}

struct Request {
    std::string name;
    std::string prompt;
    int64_t priority;
    ov::genai::GenerationHandle handle;
    std::vector<int64_t> generated_ids;
};

}  // namespace

int main(int argc, char* argv[]) try {
    if (argc < 2 || argc > 3)
        throw std::runtime_error(std::string{"Usage: "} + argv[0] + " <MODEL_DIR> [KEEP|KEEP_IF_POSSIBLE]");

    const std::string models_path = argv[1];
    const std::string device = "CPU";  // GPU can be used as well

    ov::genai::SchedulerConfig scheduler_config;
    scheduler_config.cache_size = 1;
    ov::genai::PrioritySchedulingConfig priority_config;
    priority_config.preemption_mode = parse_mode(argc == 3 ? argv[2] : "KEEP");
    scheduler_config.priority_scheduling_config = priority_config;

    ov::genai::ContinuousBatchingPipeline pipe(models_path, scheduler_config, device);
    ov::genai::Tokenizer tokenizer = pipe.get_tokenizer();

    ov::genai::GenerationConfig config;
    config.max_new_tokens = 30;

    std::vector<Request> requests{
        {"normal-0", "What is OpenVINO?", 0, {}, {}},
        {"normal-1", "Why is the sky blue?", 0, {}, {}},
        {"urgent", "Name three primary colors.", 1, {}, {}},
    };
    // The urgent request is submitted after the normal requests have started decoding.
    const size_t urgent_arrival_step = 5;

    auto submit = [&](size_t request_id) {
        ov::genai::GenerationConfig request_config = config;
        request_config.priority = requests[request_id].priority;
        // add_request() does not apply the chat template for every model type, so apply it here once.
        request_config.apply_chat_template = false;
        const ov::genai::ChatHistory history({{{"role", "user"}, {"content", requests[request_id].prompt}}});
        const std::string templated_prompt = tokenizer.apply_chat_template(history, true);
        requests[request_id].handle = pipe.add_request(request_id, templated_prompt, request_config);
    };
    submit(0);
    submit(1);

    for (size_t step = 0; pipe.has_non_finished_requests() || step < urgent_arrival_step; ++step) {
        if (step == urgent_arrival_step) {
            std::cout << "--- urgent request (priority 1) arrives ---\n";
            submit(2);
        }
        pipe.step();

        std::cout << "step " << step << ":";
        for (Request& request : requests) {
            if (!request.handle || !request.handle->can_read())
                continue;
            size_t num_new_tokens = 0;
            for (const auto& [sequence_id, output] : request.handle->read()) {
                request.generated_ids.insert(request.generated_ids.end(),
                                             output.generated_ids.begin(),
                                             output.generated_ids.end());
                num_new_tokens += output.generated_ids.size();
            }
            std::cout << ' ' << request.name << "(+" << num_new_tokens << ')';
        }
        std::cout << '\n';
    }

    for (const Request& request : requests) {
        std::cout << "\n[" << request.name << ", priority " << request.priority << "] " << request.prompt << '\n'
                  << tokenizer.decode(request.generated_ids) << '\n';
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
