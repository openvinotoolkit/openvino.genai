// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "dflash_npu.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <unordered_set>

#include "logger.hpp"
#include "openvino/openvino.hpp"
#include "openvino/opsets/opset13.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"
#include "speculative_decoding/eagle3_model_transforms.hpp"

namespace ov {
namespace genai {
namespace {

namespace op = ov::opset13;

constexpr size_t MIN_RESPONSE_LEN = 256;

std::shared_ptr<op::Constant> i64_constant(const std::vector<int64_t>& values, bool scalar = false) {
    return op::Constant::create(ov::element::i64, scalar ? ov::Shape{} : ov::Shape{values.size()}, values);
}

template <typename Node>
std::shared_ptr<Node> named(std::shared_ptr<Node> node, const std::string& name) {
    // NPUW finds the ports of cached partitions by name, so the new nodes must not get automatic ones.
    node->set_friendly_name(name);
    node->output(0).set_names({name});
    return node;
}

void set_default(ov::AnyMap& properties, const std::string& key, const ov::Any& value) {
    properties.insert({key, value});
}

nlohmann::json read_text_config(const std::filesystem::path& models_dir) {
    std::ifstream file(models_dir / "config.json");
    OPENVINO_ASSERT(file.is_open(), "DFlash on NPU needs config.json of the target model");
    const auto config = nlohmann::json::parse(file);
    return config.contains("text_config") ? config.at("text_config") : config;
}

// The repetition period of the decoder layer types: NPUW folds repeated layer groups into one function, so the hidden
// states have to be taken from the same position of every group.
size_t layer_pattern_period(const std::vector<std::string>& types) {
    for (size_t period = 1; period < types.size(); ++period) {
        bool repeats = true;
        for (size_t i = period; i < types.size() && repeats; ++i) {
            repeats = types[i] == types[i % period];
        }
        if (repeats) {
            return period;
        }
    }
    return types.size();
}

// Adds the "last_hidden_state" result holding the draft's target layers, concatenated in their order.
void expose_hidden_states(std::shared_ptr<ov::Model>& target,
                          const std::vector<int32_t>& layer_ids,
                          const std::filesystem::path& models_dir) {
    const auto config = read_text_config(models_dir);
    const auto period = static_cast<int32_t>(
        layer_pattern_period(config.at("layer_types").get<std::vector<std::string>>()));
    const auto residue = layer_ids.front() % period;
    for (const auto layer : layer_ids) {
        OPENVINO_ASSERT(layer % period == residue,
                        "DFlash target layers must share their position in the repeated layer group of ", period);
    }
    const auto num_layers = config.at("num_hidden_layers").get<int32_t>();
    std::vector<int32_t> tapped;
    for (int32_t layer = residue; layer < num_layers; layer += period) {
        tapped.push_back(layer);
    }

    const auto locators = utils::dflash::resolve_target_hidden_state_locators(target, tapped);
    OPENVINO_ASSERT(locators, "DFlash on NPU needs hidden_states_decoder_layers rt_info in the target model");
    ov::OutputVector hidden;
    for (const auto& locator : *locators) {
        hidden.push_back(locator.output);
    }
    const auto width = static_cast<int64_t>(locators->front().hidden_size);
    std::vector<int64_t> columns;
    for (const auto layer : layer_ids) {
        const auto index = std::find(tapped.begin(), tapped.end(), layer) - tapped.begin();
        OPENVINO_ASSERT(index < static_cast<ptrdiff_t>(tapped.size()), "DFlash target layer ", layer, " not found");
        for (int64_t column = 0; column < width; ++column) {
            columns.push_back(index * width + column);
        }
    }
    auto concat = named(std::make_shared<op::Concat>(hidden, -1), "dflash/tapped_hidden_states");
    auto selected = named(std::make_shared<op::Gather>(concat, i64_constant(columns), i64_constant({2}, true)),
                          "dflash/target_hidden_states");
    auto result = std::make_shared<op::Result>(selected);
    result->set_friendly_name("last_hidden_state");
    result->output(0).set_names({"last_hidden_state"});
    result->get_rt_info()["manually_added_output"] = true;
    target->add_results({result});
}

// The target's lm_head as a model of its own, for the draft's hidden states.
std::shared_ptr<ov::Model> make_lm_head(const std::shared_ptr<ov::Model>& target, size_t rows) {
    auto node = target->output("logits").get_node()->input_value(0).get_node_shared_ptr();
    while (!ov::is_type<ov::op::v0::MatMul>(node)) {
        node = node->input_value(0).get_node_shared_ptr();
    }
    const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(node);
    std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>> cloned;
    const auto weight = utils::eagle3::clone_node_recursive(matmul->get_input_node_shared_ptr(1), cloned);
    const auto width = matmul->get_input_partial_shape(0)[2].get_length();
    auto hidden = std::make_shared<op::Parameter>(ov::element::f32,
                                                  ov::Shape{rows, static_cast<size_t>(width)});
    hidden->output(0).set_names({"hidden"});
    ov::Output<ov::Node> data = hidden;
    const auto weight_type = weight->get_output_element_type(0);
    if (weight_type != ov::element::f32) {
        data = std::make_shared<op::Convert>(hidden, weight_type);
    }
    auto product = std::make_shared<op::MatMul>(data,
                                                weight->output(matmul->input_value(1).get_index()),
                                                matmul->get_transpose_a(),
                                                matmul->get_transpose_b());
    auto result = std::make_shared<op::Result>(std::make_shared<op::Convert>(product, ov::element::f32));
    result->output(0).set_names({"logits"});
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{hidden}, "dflash_lm_head");
}

bool uses_values_of(const ov::Node* node, const ov::Node* source, std::unordered_set<const ov::Node*>& visited) {
    if (node == source) {
        return true;
    }
    if (!visited.insert(node).second || node->get_type_info() == ov::op::v3::ShapeOf::get_type_info_static()) {
        return false;
    }
    for (const auto& input : node->input_values()) {
        if (uses_values_of(input.get_node(), source, visited)) {
            return true;
        }
    }
    return false;
}

// Makes the draft static: the block rows come from token_type_ids instead of NonZero, rows of a prefill call (no block)
// keep the projected context, and a "logits" output is added for NPUW LLM.
void make_static_draft(std::shared_ptr<ov::Model>& draft, size_t block) {
    std::shared_ptr<ov::Node> nonzero;
    for (const auto& node : draft->get_ordered_ops()) {
        if (node->get_type_info() == ov::op::v3::NonZero::get_type_info_static()) {
            OPENVINO_ASSERT(!nonzero, "DFlash draft is expected to have one NonZero node");
            nonzero = node;
        }
    }
    OPENVINO_ASSERT(nonzero, "DFlash draft is expected to select its block rows with NonZero");

    const auto token_type_ids = draft->input("token_type_ids").get_node_shared_ptr();
    auto is_block = named(std::make_shared<op::Equal>(token_type_ids, i64_constant({1}, true)), "dflash/is_block");
    auto block_count = std::make_shared<op::CumSum>(std::make_shared<op::Convert>(is_block, ov::element::i64),
                                                    i64_constant({1}, true));
    auto before_block = std::make_shared<op::Convert>(
        std::make_shared<op::Equal>(block_count, i64_constant({0}, true)),
        ov::element::i64);
    auto first = named(std::make_shared<op::ReduceSum>(before_block, i64_constant({1}), false), "dflash/first");
    auto length = std::make_shared<op::Gather>(std::make_shared<op::ShapeOf>(token_type_ids, ov::element::i64),
                                               i64_constant({1}),
                                               i64_constant({0}, true));
    // A prefill call has no block row; it computes block updates for its last rows, which the Select below drops.
    auto start = std::make_shared<op::Minimum>(first,
                                               std::make_shared<op::Subtract>(length, i64_constant({static_cast<int64_t>(block)}, true)));
    std::vector<int64_t> offsets(block);
    std::iota(offsets.begin(), offsets.end(), 0);
    auto indices = named(
        std::make_shared<op::Unsqueeze>(std::make_shared<op::Add>(i64_constant(offsets), start), i64_constant({0})),
        "dflash/block_rows");
    nonzero->output(0).replace(indices->output(0));

    const auto hidden_states = draft->input("hidden_states").get_node_shared_ptr();
    auto condition = named(std::make_shared<op::Reshape>(is_block, i64_constant({-1, 1}), false), "dflash/condition");
    size_t patched = 0;
    for (const auto& node : draft->get_ordered_ops()) {
        if (node->get_type_info() != ov::op::v3::ScatterNDUpdate::get_type_info_static()) {
            continue;
        }
        // Only the updates of the projected target states matter; the others write into zeros.
        std::unordered_set<const ov::Node*> visited;
        if (!uses_values_of(node->input_value(0).get_node(), hidden_states.get(), visited)) {
            continue;
        }
        const auto consumers = node->output(0).get_target_inputs();
        auto select = named(std::make_shared<op::Select>(condition, node, node->input_value(0)),
                            "dflash/select_" + std::to_string(patched++));
        for (auto consumer : consumers) {
            consumer.replace_source_output(select->output(0));
        }
    }
    OPENVINO_ASSERT(patched > 0, "DFlash draft has no block update of the target states");

    const auto hidden = draft->output("last_hidden_state").get_node()->input_value(0);
    auto one = op::Constant::create(hidden.get_element_type(), {}, {1.0f});
    auto logits = std::make_shared<op::Result>(named(std::make_shared<op::Multiply>(hidden, one), "logits"));
    logits->set_friendly_name("logits/result");
    draft->add_results({logits});
    draft->validate_nodes_and_infer_types();
}

// The last `rows` rows of a [1, length, width] tensor as f32; NPUW pads multi-token outputs on the left.
ov::Tensor last_rows_f32(const ov::Tensor& tensor, size_t rows) {
    const auto shape = tensor.get_shape();
    OPENVINO_ASSERT(shape.size() == 3 && shape[0] == 1 && shape[1] >= rows, "Unexpected output shape ", shape);
    const size_t width = shape[2];
    const size_t offset = (shape[1] - rows) * width;
    ov::Tensor result(ov::element::f32, {1, rows, width});
    float* dst = result.data<float>();
    const size_t count = rows * width;
    if (tensor.get_element_type() == ov::element::f32) {
        std::copy_n(tensor.data<const float>() + offset, count, dst);
    } else {
        OPENVINO_ASSERT(tensor.get_element_type() == ov::element::f16, "Unexpected output type");
        const auto* src = tensor.data<const ov::float16>() + offset;
        std::transform(src, src + count, dst, [](ov::float16 value) {
            return static_cast<float>(value);
        });
    }
    return result;
}

ov::Tensor int64_row(size_t length, int64_t first, int64_t step = 1) {
    ov::Tensor tensor(ov::element::i64, {1, length});
    for (size_t i = 0; i < length; ++i) {
        tensor.data<int64_t>()[i] = first + step * static_cast<int64_t>(i);
    }
    return tensor;
}

void set_beam_idx(ov::InferRequest& request, const ov::CompiledModel& model) {
    for (const auto& input : model.inputs()) {
        if (input.get_names().count("beam_idx")) {
            ov::Tensor beam_idx(ov::element::i32, {1});
            beam_idx.data<int32_t>()[0] = 0;
            request.set_tensor("beam_idx", beam_idx);
        }
    }
}

}  // namespace

DFlashNPU::DFlashNPU(const std::shared_ptr<ov::Model>& target,
                     ov::AnyMap target_properties,
                     const std::filesystem::path& models_dir,
                     const utils::KVAxesPosition& kv_pos,
                     ModelDesc draft,
                     EmbeddingsModel::Ptr embedding)
    : m_embedding(std::move(embedding)) {
    OPENVINO_ASSERT(m_embedding, "DFlash on NPU needs the text embeddings model");
    OPENVINO_ASSERT(draft.device.find("NPU") != std::string::npos, "The DFlash draft must run on NPU as well");
    auto draft_properties = draft.properties;
    auto info = utils::dflash::extract_dflash_info_from_config(draft_properties);
    OPENVINO_ASSERT(info.dflash_mode, "Only DFlash draft models are supported by VLMPipeline on NPU");
    OPENVINO_ASSERT(info.markov_head_computation, "DFlash on NPU supports drafts with a Markov head only");
    m_mask_token_id = info.mask_token_id;
    auto core = utils::singleton_core();

    // Target: the draft's layers as an extra output, a tree mask input, and multi-token verification in NPUW.
    auto target_model = target;
    auto lm_head = make_lm_head(target_model, BLOCK - 1);
    expose_hidden_states(target_model, info.target_layer_ids, models_dir);
    utils::eagle3::apply_eagle3_attention_mask_transform(target_model);
    // Both graphs are edited before the long target compile, so that graph errors show early.
    auto draft_model = draft.model;
    utils::dflash::scale_draft_inputs_embeds(draft_model, info.input_embedding_scale);
    make_static_draft(draft_model, BLOCK);
    set_default(target_properties, "MIN_RESPONSE_LEN", static_cast<int64_t>(MIN_RESPONSE_LEN));
    set_default(target_properties, "NPUW_EAGLE", std::string{"TRUE"});
    set_default(target_properties, "NPUW_LLM_MAX_GENERATION_TOKEN_LEN", static_cast<uint32_t>(BLOCK));
    set_default(target_properties, "NPUW_SLICE_OUT", std::string{"NO"});
    utils::KVDesc kv_desc;
    std::tie(m_compiled_target, kv_desc) = utils::compile_decoder_for_npu(target_model, target_properties, kv_pos);
    m_max_prompt_len = kv_desc.max_prompt_len;
    m_capacity = kv_desc.max_prompt_len + kv_desc.min_response_len - BLOCK;
    m_target = m_compiled_target.create_infer_request();

    // Draft: same KV capacity, a window of 16 context rows and the block in generate.
    set_default(draft_properties, "NPU_USE_NPUW", std::string{"YES"});
    set_default(draft_properties, "NPUW_LLM", std::string{"YES"});
    set_default(draft_properties, "NPUW_EAGLE", std::string{"TRUE"});
    set_default(draft_properties, "NPUW_LLM_BATCH_DIM", static_cast<uint32_t>(kv_pos.batch));
    set_default(draft_properties, "NPUW_LLM_SEQ_LEN_DIM", static_cast<uint32_t>(kv_pos.seq_len));
    set_default(draft_properties, "NPUW_LLM_MAX_PROMPT_LEN", kv_desc.max_prompt_len);
    set_default(draft_properties, "NPUW_LLM_MIN_RESPONSE_LEN", kv_desc.min_response_len);
    set_default(draft_properties, "NPUW_LLM_MAX_GENERATION_TOKEN_LEN", static_cast<uint32_t>(2 * BLOCK));
    set_default(draft_properties, "NPUW_LLM_PREFILL_CHUNK_SIZE", kv_desc.max_prompt_len);
    set_default(draft_properties, "NPUW_SLICE_OUT", std::string{"NO"});
    if (const auto turbo = target_properties.find("NPU_TURBO"); turbo != target_properties.end()) {
        set_default(draft_properties, "NPU_TURBO", turbo->second);
    }
    // With FUNCALL_FOR_ALL the generate step of this draft is several times slower.
    set_default(draft_properties, "NPUW_LLM_GENERATE_CONFIG", ov::AnyMap{{"NPUW_FUNCALL_FOR_ALL", "NO"}});
    m_draft = core.compile_model(draft_model, "NPU", draft_properties).create_infer_request();

    ov::AnyMap lm_head_properties;
    if (const auto cache = draft_properties.find("NPUW_CACHE_DIR"); cache != draft_properties.end()) {
        lm_head_properties["CACHE_DIR"] = cache->second;
    }
    m_lm_head = core.compile_model(lm_head, "NPU", lm_head_properties).create_infer_request();
    // The Markov head hangs the NPU, so it runs on CPU.
    m_markov = core.compile_model(info.markov_head_computation, "CPU").create_infer_request();
}

ov::Tensor DFlashNPU::embed(const std::vector<int64_t>& token_ids) {
    ov::Tensor ids(ov::element::i64, {1, token_ids.size()}, const_cast<int64_t*>(token_ids.data()));
    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(m_embedding->get_request_queue().get());
    const ov::Tensor embeds = m_embedding->infer(guard.get(), ids);
    ov::Tensor copy(embeds.get_element_type(), embeds.get_shape());
    embeds.copy_to(copy);
    return copy;
}

DFlashNPU::TargetOutput DFlashNPU::run_target(const ov::Tensor& embeds, size_t start) {
    const size_t rows = embeds.get_shape().at(1);
    const bool tree = rows > 1 && start > 0;
    const auto mask_port = m_compiled_target.input("eagle_tree_mask");
    ov::Tensor tree_mask(mask_port.get_element_type(), tree ? ov::Shape{1, 1, rows, rows} : ov::Shape{1, 1, 1, 1});
    // The tree of a speculative step is a chain: each candidate sees itself and the ones before it.
    for (size_t i = 0; i < tree_mask.get_size(); ++i) {
        const float value = tree && i % rows > i / rows ? -std::numeric_limits<float>::infinity() : 0.0f;
        if (tree_mask.get_element_type() == ov::element::f16) {
            tree_mask.data<ov::float16>()[i] = ov::float16(value);
        } else {
            tree_mask.data<float>()[i] = value;
        }
    }
    ov::Tensor attention_mask = int64_row(start + rows, 1, 0);
    m_target.set_tensor("inputs_embeds", embeds);
    m_target.set_tensor("attention_mask", attention_mask);
    m_target.set_tensor("position_ids", int64_row(rows, static_cast<int64_t>(start)));
    m_target.set_tensor("eagle_tree_mask", tree_mask);
    set_beam_idx(m_target, m_compiled_target);
    m_target.infer();

    // A prefill returns logits for its last rows only, but hidden states for the whole prompt.
    const ov::Tensor all_logits = m_target.get_tensor("logits");
    const size_t logit_rows = std::min<size_t>(rows, all_logits.get_shape().at(1));
    const ov::Tensor logits = last_rows_f32(all_logits, logit_rows);
    const size_t vocab = logits.get_shape()[2];
    TargetOutput output;
    for (size_t i = 0; i < logit_rows; ++i) {
        const float* row = logits.data<const float>() + i * vocab;
        output.predicted.push_back(std::max_element(row, row + vocab) - row);
    }
    output.hidden = last_rows_f32(m_target.get_tensor("last_hidden_state"), rows);
    return output;
}

ov::Tensor DFlashNPU::run_draft(const ov::Tensor& context, const ov::Tensor& block_embeds) {
    const size_t context_rows = context ? context.get_shape()[1] : 0;
    const size_t block_rows = block_embeds ? block_embeds.get_shape()[1] : 0;
    const size_t rows = context_rows + block_rows;
    const auto draft_hidden_shape = m_draft.get_compiled_model().input("hidden_states").get_partial_shape();
    const size_t hidden_width = draft_hidden_shape[2].get_length();
    const size_t embed_width = m_draft.get_compiled_model().input("inputs_embeds").get_partial_shape()[2].get_length();

    ov::Tensor embeds(ov::element::f32, {1, rows, embed_width});
    ov::Tensor hidden(ov::element::f32, {1, rows, hidden_width});
    std::fill_n(embeds.data<float>(), embeds.get_size(), 0.0f);
    std::fill_n(hidden.data<float>(), hidden.get_size(), 0.0f);
    if (context_rows) {
        std::copy_n(context.data<const float>(), context.get_size(), hidden.data<float>());
    }
    if (block_rows) {
        const ov::Tensor block = last_rows_f32(block_embeds, block_rows);
        std::copy_n(block.data<const float>(), block.get_size(), embeds.data<float>() + context_rows * embed_width);
    }
    ov::Tensor token_type_ids = int64_row(rows, 0, 0);
    std::fill_n(token_type_ids.data<int64_t>() + context_rows, block_rows, 1);

    m_draft.set_tensor("inputs_embeds", embeds);
    m_draft.set_tensor("hidden_states", hidden);
    m_draft.set_tensor("attention_mask", int64_row(m_draft_filled + rows, 1, 0));
    // NPUW drops the block rows of the previous call, since these positions start before them.
    m_draft.set_tensor("position_ids", int64_row(rows, static_cast<int64_t>(m_draft_filled)));
    m_draft.set_tensor("token_type_ids", token_type_ids);
    set_beam_idx(m_draft, m_draft.get_compiled_model());
    m_draft.infer();
    m_draft_filled += context_rows;
    return block_rows ? last_rows_f32(m_draft.get_tensor("last_hidden_state"), block_rows) : ov::Tensor{};
}

std::vector<int64_t> DFlashNPU::draft_candidates(const ov::Tensor& context, int64_t anchor) {
    std::vector<int64_t> block(BLOCK, m_mask_token_id);
    block[0] = anchor;
    const ov::Tensor block_embeds = embed(block);
    ov::Tensor pending = context;
    if (m_draft_filled == 0) {
        // The first call of a sequence is the prefill; the block goes to generate, which sees it bidirectionally.
        run_draft(pending, {});
        pending = ov::Tensor{};
    }
    const ov::Tensor states = run_draft(pending, block_embeds);

    // Rows 1..15 predict the tokens after the anchor.
    const size_t width = states.get_shape()[2];
    ov::Tensor hidden(ov::element::f32, {BLOCK - 1, width});
    std::copy_n(states.data<const float>() + width, hidden.get_size(), hidden.data<float>());
    m_lm_head.set_tensor("hidden", hidden);
    m_lm_head.infer();

    m_markov.set_tensor("draft_logits", m_lm_head.get_tensor("logits"));
    for (const auto& input : m_markov.get_compiled_model().inputs()) {
        if (input.get_names().count("draft_hidden_states")) {
            m_markov.set_tensor("draft_hidden_states", hidden);
        }
    }
    ov::Tensor anchor_ids(ov::element::i64, {1});
    anchor_ids.data<int64_t>()[0] = anchor;
    ov::Tensor begins(ov::element::i64, {2});
    begins.data<int64_t>()[0] = 0;
    begins.data<int64_t>()[1] = BLOCK - 1;
    m_markov.set_tensor("anchor_token_ids", anchor_ids);
    m_markov.set_tensor("subsequence_begins", begins);
    m_markov.infer();

    // Greedy walk: each row picks the best candidate given the one picked in the row before.
    const ov::Tensor scores = m_markov.get_tensor("edge_scores");
    const ov::Tensor candidate_ids = m_markov.get_tensor("candidate_ids");
    const size_t top_k = candidate_ids.get_shape()[1];
    const float* score = scores.data<const float>();
    const int64_t* ids = candidate_ids.data<const int64_t>();
    std::vector<int64_t> path;
    size_t previous = 0;
    for (size_t row = 0; row < BLOCK - 1; ++row) {
        const float* row_scores = score + (row * top_k + previous) * top_k;
        size_t best = 0;
        for (size_t j = 1; j < top_k; ++j) {
            if (row_scores[j] > row_scores[best] ||
                (row_scores[j] == row_scores[best] && ids[row * top_k + j] < ids[row * top_k + best])) {
                best = j;
            }
        }
        previous = best;
        path.push_back(ids[row * top_k + best]);
    }
    return path;
}

utils::GenerationFinishInfo DFlashNPU::generate(const ov::Tensor& inputs_embeds,
                                                const GenerationConfig& generation_config,
                                                const std::shared_ptr<StreamerBase>& streamer) {
    OPENVINO_ASSERT(generation_config.is_greedy_decoding(), "DFlash on NPU supports greedy decoding only");
    OPENVINO_ASSERT(inputs_embeds.get_shape().at(0) == 1, "DFlash on NPU supports batch size 1 only");
    const size_t prompt_len = inputs_embeds.get_shape().at(1);
    const size_t max_new_tokens = generation_config.get_max_new_tokens(prompt_len);
    const size_t max_drafted = std::min<size_t>(generation_config.num_assistant_tokens.value_or(BLOCK - 1), BLOCK - 1);
    auto stop_ids = generation_config.stop_token_ids;
    if (!generation_config.ignore_eos) {
        stop_ids.insert(generation_config.eos_token_id);
    }

    utils::GenerationFinishInfo finish_info;
    auto& metrics = finish_info.results.perf_metrics.raw_metrics;
    metrics.m_inference_durations = {{MicroSeconds(0.0f)}};
    std::vector<int64_t> generated;
    bool stopped = false;
    auto status = GenerationStatus::FINISHED;
    // Appends tokens up to the first stop token or the token limit, and streams them.
    const auto append = [&](const std::vector<int64_t>& tokens) {
        std::vector<int64_t> added;
        for (const auto token : tokens) {
            if (stopped || generated.size() >= max_new_tokens) {
                break;
            }
            generated.push_back(token);
            added.push_back(token);
            stopped = stop_ids.count(token) > 0;
        }
        metrics.m_new_token_times.emplace_back(std::chrono::steady_clock::now());
        metrics.m_batch_sizes.emplace_back(added.size());
        if (streamer && !added.empty()) {
            const auto streaming_status = streamer->write(added);
            if (streaming_status == StreamingStatus::CANCEL) {
                status = GenerationStatus::CANCEL;
                stopped = true;
            } else if (streaming_status != StreamingStatus::RUNNING) {
                status = GenerationStatus::STOP;
                stopped = true;
            }
        }
    };
    const auto timed_target = [&](const ov::Tensor& embeds, size_t start) {
        const auto begin = std::chrono::steady_clock::now();
        auto output = run_target(embeds, start);
        const auto microseconds = PerfMetrics::get_microsec(std::chrono::steady_clock::now() - begin);
        metrics.m_inference_durations[0] += MicroSeconds(microseconds);
        metrics.m_token_infer_durations.emplace_back(microseconds);
        return output;
    };

    m_draft_filled = 0;
    auto first = timed_target(inputs_embeds, 0);
    ov::Tensor pending = first.hidden;
    append({first.predicted.back()});

    size_t steps = 0, drafted = 0, accepted_total = 0;
    while (!stopped && generated.size() < max_new_tokens) {
        const int64_t anchor = generated.back();
        const size_t position = prompt_len + generated.size() - 1;
        if (position >= m_capacity) {
            break;
        }
        std::vector<int64_t> candidates;
        // NPUW writes all rows of a call into its KV cache. The draft's generate window is BLOCK rows wider than
        // the target's, so its cache ends BLOCK rows earlier; the target finishes the last tokens alone.
        if (max_drafted > 0 && position + 2 * BLOCK <= m_capacity) {
            candidates = draft_candidates(pending, anchor);
            candidates.resize(max_drafted);
        }
        std::vector<int64_t> verify{anchor};
        verify.insert(verify.end(), candidates.begin(), candidates.end());
        const auto output = timed_target(embed(verify), position);

        size_t accepted = 0;
        while (accepted < candidates.size() && candidates[accepted] == output.predicted[accepted]) {
            ++accepted;
        }
        std::vector<int64_t> new_tokens(candidates.begin(), candidates.begin() + accepted);
        new_tokens.push_back(output.predicted[accepted]);
        append(new_tokens);

        // Only the rows of the anchor and the accepted tokens stay; NPUW drops the rest on the next call.
        const size_t width = output.hidden.get_shape()[2];
        pending = ov::Tensor(ov::element::f32, {1, accepted + 1, width});
        std::copy_n(output.hidden.data<const float>(), pending.get_size(), pending.data<float>());
        ++steps;
        drafted += candidates.size();
        accepted_total += accepted;
    }
    if (streamer) {
        streamer->end();
    }
    GENAI_INFO("DFlash NPU: %zu tokens in %zu target steps, %zu of %zu drafted tokens accepted",
               generated.size(), steps, accepted_total, drafted);

    finish_info.results.tokens = {generated};
    finish_info.results.scores = {0.0f};
    const bool ended_on_stop = !generated.empty() && stop_ids.count(generated.back()) > 0;
    finish_info.results.finish_reasons = {ended_on_stop || status != GenerationStatus::FINISHED
                                              ? GenerationFinishReason::STOP
                                              : GenerationFinishReason::LENGTH};
    finish_info.streaming_finish_status = status;
    return finish_info;
}

}  // namespace genai
}  // namespace ov
