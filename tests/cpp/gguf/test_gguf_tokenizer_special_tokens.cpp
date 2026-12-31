// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "openvino/genai/gguf.hpp"
#include "openvino/opsets/opset15.hpp"
#include "visual_language/gemma4/classes.hpp"
#include "visual_language/gemma3/classes.hpp"
#include "gguf_utils/gguf_multimodal.hpp"
#include "gguf_utils/gguf_tokenizer.hpp"
#include "sampling/sampler.hpp"
#include "sampling/structured_output/structured_output_controller.hpp"
#include "utils.hpp"
#include "visual_language/clip.hpp"
#include "visual_language/llava/classes.hpp"

namespace {
ov::genai::GGUFTokenizerParameters sentencepiece_config(size_t extra_control_tokens = 0) {
    std::vector<std::string> vocab{"<unk>",
                                   "<bos>",
                                   "<eos>",
                                   "<pad>",
                                   "<start_of_turn>",
                                   "<end_of_turn>",
                                   "<start_of_image>",
                                   "<end_of_image>",
                                   "▁",
                                   "a",
                                   "b"};
    std::vector<int32_t> types{2, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1};
    for (int i = 0; i < 256; ++i) {
        char byte[7];
        std::snprintf(byte, sizeof(byte), "<0x%02X>", i);
        vocab.emplace_back(byte);
        types.push_back(6);
    }
    vocab.emplace_back("<é>");
    types.push_back(4);
    if (extra_control_tokens > 0) {
        for (size_t i = 0; i < extra_control_tokens; ++i) {
            vocab.emplace_back("<unused" + std::to_string(i) + ">");
            types.push_back(3);
        }
        // A special token that starts with whitespace makes the split regex try every alternative at each newline.
        vocab.emplace_back("\n\n");
        types.push_back(4);
    }
    ov::Tensor type_tensor(ov::element::i32, {types.size()});
    std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
    ov::Tensor scores(ov::element::f32, {types.size()});
    std::fill_n(scores.data<float>(), scores.get_size(), -1.f);
    const auto id = [](uint32_t value) {
        ov::Tensor tensor(ov::element::u32, {});
        tensor.data<uint32_t>()[0] = value;
        return tensor;
    };
    ov::Tensor no_prefix(ov::element::boolean, {}), add_bos(ov::element::boolean, {});
    no_prefix.data<bool>()[0] = false;
    add_bos.data<bool>()[0] = true;
    return ov::genai::GGUFTokenizerParameters(
        {{"model", std::string("llama")},
         {"tokens", vocab},
         {"token_type", type_tensor},
         {"scores", scores},
         {"unknown_token_id", id(0)},
         {"bos_token_id", id(1)},
         {"eos_token_id", id(2)},
         {"padding_token_id", id(3)},
         {"add_space_prefix", no_prefix},
         {"add_bos_token", add_bos},
         {"chat_template", std::string("{{ bos_token }}<start_of_turn>{{ messages[0]['content'] }}<end_of_turn>")}});
}
ov::genai::GGUFTokenizerParameters combining_marks_config(const std::string& pre) {
    ov::Tensor types(ov::element::i32, {9});
    std::fill_n(types.data<int32_t>(), 6, 1);
    types.data<int32_t>()[6] = 2;
    types.data<int32_t>()[7] = types.data<int32_t>()[8] = 3;
    ov::Tensor unknown_id(ov::element::u32, {});
    unknown_id.data<uint32_t>()[0] = 6;
    ov::Tensor bos_id(ov::element::u32, {}), eos_id(ov::element::u32, {});
    bos_id.data<uint32_t>()[0] = 7;
    eos_id.data<uint32_t>()[0] = 8;
    ov::Tensor add_bos(ov::element::boolean, {});
    add_bos.data<bool>()[0] = false;
    return ov::genai::GGUFTokenizerParameters(
        {{"model", std::string("gpt2")},
         {"pre", pre},
         {"tokens",
          std::vector<std::string>{"a",
                                   "\xC3\x8C",
                                   "\xC4\xA3",
                                   "\xC3\x8C\xC4\xA3",
                                   "a\xC3\x8C",
                                   "a\xC3\x8C\xC4\xA3",
                                   "<unk>",
                                   "<bos>",
                                   "<eos>"}},
         {"merges", std::vector<std::string>{"\xC3\x8C \xC4\xA3", "a \xC3\x8C", "a\xC3\x8C \xC4\xA3", "a \xC3\x8C\xC4\xA3"}},
         {"token_type", types},
         {"unknown_token_id", unknown_id},
         {"bos_token_id", bos_id},
         {"eos_token_id", eos_id},
         {"add_bos_token", add_bos}});
}

struct TestVLMModels {
    ov::genai::OVModelPtrMap models;
    ov::genai::VLMConfig config;

    std::shared_ptr<ov::Model> find(const std::string& name) const {
        const auto it = models.find(name);
        return it == models.end() ? nullptr : it->second;
    }

    const std::shared_ptr<ov::Model>& at(const std::string& name) const {
        return models.at(name);
    }
};

TestVLMModels gemma4_models() {
    TestVLMModels models;
    models.config.model_type = ov::genai::VLMModelType::GEMMA4;
    models.config.hidden_size = 4;
    models.config.video_token = "<|video|>";
    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    ids->output(0).set_names({"input_ids"});
    auto table = ov::op::v0::Constant::create(ov::element::f32, {267, 4}, {0.25f});
    auto lookup =
        std::make_shared<ov::op::v8::Gather>(table, ids, ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
    models.models["text_embeddings"] = std::make_shared<ov::Model>(ov::OutputVector{lookup}, ov::ParameterVector{ids});
    auto pixels = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 12});
    pixels->output(0).set_names({"pixel_values"});
    models.models["vision_embeddings"] = std::make_shared<ov::Model>(ov::OutputVector{pixels}, ov::ParameterVector{pixels});
    return models;
}

std::unique_ptr<ov::genai::VLMModelPtrMapSource> make_vlm_source(const TestVLMModels& models) {
    auto config_dir = ov::genai::TemporaryDirectory("openvino_genai_vlm_test_");
    auto source = std::make_unique<ov::genai::VLMModelPtrMapSource>(models.models, std::move(config_dir));
    for (const char* name :
         {"config.json", "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json"})
        std::ofstream(source->get_config_dir() / name) << "{}";
    return source;
}

constexpr char qwen35_chat_template[] =
    "{%- if enable_thinking is undefined or enable_thinking is true %}think{%- else %}direct{%- endif %}"
    ":{{ messages[0]['content'] }}";

ov::genai::GGUFTokenizerParameters byte_level_bpe_config(const std::string& pre) {
    std::vector<std::string> vocab{"<|endoftext|>", "a", "b"};
    std::vector<int32_t> types{3, 1, 1};
    ov::Tensor type_tensor(ov::element::i32, {types.size()});
    std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
    ov::Tensor eos(ov::element::u32, {});
    eos.data<uint32_t>()[0] = 0;
    return ov::genai::GGUFTokenizerParameters({{"model", std::string("gpt2")},
                                               {"pre", pre},
                                               {"tokens", vocab},
                                               {"token_type", type_tensor},
                                               {"merges", std::vector<std::string>{}},
                                               {"eos_token_id", eos},
                                               {"chat_template", std::string(qwen35_chat_template)}});
}

// Unigram vocab: <unk>=0, <s>=1, </s>=2, byte pieces 3..258, then @p pieces from id 259.
ov::genai::GGUFTokenizerParameters unigram_config(const std::string& model,
                                                  const std::vector<std::string>& pieces,
                                                  const std::vector<float>& piece_scores) {
    std::vector<std::string> vocab{"<unk>", "<s>", "</s>"};
    std::vector<int32_t> types{2, 3, 3};
    std::vector<float> scores{0.f, 0.f, 0.f};
    for (int i = 0; i < 256; ++i) {
        char byte[7];
        std::snprintf(byte, sizeof(byte), "<0x%02X>", i);
        vocab.emplace_back(byte);
        types.push_back(6);
        scores.push_back(0.f);
    }
    vocab.insert(vocab.end(), pieces.begin(), pieces.end());
    types.insert(types.end(), pieces.size(), 1);
    scores.insert(scores.end(), piece_scores.begin(), piece_scores.end());
    ov::Tensor type_tensor(ov::element::i32, {types.size()});
    std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
    ov::Tensor score_tensor(ov::element::f32, {scores.size()});
    std::memcpy(score_tensor.data(), scores.data(), score_tensor.get_byte_size());
    const auto id = [](uint32_t value) {
        ov::Tensor tensor(ov::element::u32, {});
        tensor.data<uint32_t>()[0] = value;
        return tensor;
    };
    return ov::genai::GGUFTokenizerParameters({{"model", model},
                                               {"tokens", vocab},
                                               {"token_type", type_tensor},
                                               {"scores", score_tensor},
                                               {"unknown_token_id", id(0)},
                                               {"bos_token_id", id(1)},
                                               {"eos_token_id", id(2)}});
}

ov::Tensor flag(bool value) {
    ov::Tensor tensor(ov::element::boolean, {});
    tensor.data<bool>()[0] = value;
    return tensor;
}

std::vector<int64_t> encode_ids(ov::genai::Tokenizer& tokenizer, const std::string& text, bool add_special = false) {
    const auto ids = tokenizer.encode(text, ov::genai::add_special_tokens(add_special)).input_ids;
    return {ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size()};
}
}  // namespace

TEST(GGUFTokenizer, FimEndOfGenerationAliasesMatchLlamaCPU) {
    for (const std::string token : {"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]",
                                   "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>",
                                   "<|file_sep|>"}) {
        SCOPED_TRACE(token);
        const ov::AnyMap metadata{{"tokens", std::vector<std::string>{"<eos>", token}}};
        EXPECT_EQ(ov::genai::gguf_stop_token_ids(metadata), (std::set<int64_t>{0, 1}));
    }
    const ov::AnyMap metadata{
        {"tokens", std::vector<std::string>{"<eos>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"}}};
    EXPECT_EQ(ov::genai::gguf_stop_token_ids(metadata), (std::set<int64_t>{0}));
}

TEST(GGUFTokenizer, FimMetadataOverridesVocabularyAliases) {
    ov::AnyMap metadata{{"tokens", std::vector<std::string>{"<eos>", "<|fim_pad|>", "<|repo_name|>",
                                                           "<|file_sep|>", "custom-pad", "custom-repo", "custom-sep"}}};
    for (const auto& [key, id] : std::vector<std::pair<std::string, uint32_t>>{
             {"fim_pad_token_id", 4}, {"fim_rep_token_id", 5}, {"fim_sep_token_id", 6}}) {
        ov::Tensor value(ov::element::u32, {});
        value.data<uint32_t>()[0] = id;
        metadata[key] = value;
    }
    EXPECT_EQ(ov::genai::gguf_stop_token_ids(metadata), (std::set<int64_t>{0, 4, 5, 6}));
    metadata["fim_pad_token_id"] = 99;
    metadata["fim_rep_token_id"] = -1;
    EXPECT_EQ(ov::genai::gguf_stop_token_ids(metadata), (std::set<int64_t>{0, 1, 2, 6}));
}

TEST(GGUFTokenizer, FimStopsTerminateGenerationUnlessEosIsIgnored) {
    const std::vector<std::string> tokens{"<eos>", "x", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
                                           "<|fim_prefix|>", "custom-pad", "custom-repo", "custom-sep"};
    for (const bool use_metadata : {false, true}) {
        ov::AnyMap metadata{{"tokens", tokens}};
        if (use_metadata) {
            metadata["fim_pad_token_id"] = 6;
            metadata["fim_rep_token_id"] = 7;
            metadata["fim_sep_token_id"] = 8;
        }
        for (const int64_t token : use_metadata ? std::vector<int64_t>{6, 7, 8, 5}
                                                : std::vector<int64_t>{2, 3, 4, 5}) {
            for (const bool ignore_eos : {false, true}) {
                SCOPED_TRACE(::testing::Message() << use_metadata << " " << token << " " << ignore_eos);
                ov::genai::GenerationConfig config;
                config.max_new_tokens = 3;
                config.eos_token_id = 0;
                config.stop_token_ids = ov::genai::gguf_stop_token_ids(metadata);
                config.ignore_eos = ignore_eos;
                const std::vector<int64_t> prompt{1};
                ov::Tensor input(ov::element::i64, {1, prompt.size()}, prompt.data());
                auto group = std::make_shared<ov::genai::SequenceGroup>(0, input, config);
                const auto sequence = group->get_sequences().front();
                group->schedule_tokens(group->get_num_available_tokens_for_batching());
                ov::Tensor logits(ov::element::f32, {1, 1, tokens.size()});
                std::fill_n(logits.data<float>(), logits.get_size(), -10.0f);
                logits.data<float>()[token] = 10.0f;
                ov::genai::Sampler sampler;
                sampler.sample({group}, logits, false);
                EXPECT_EQ(sequence->has_finished(), !ignore_eos && token != 5);
                if (sequence->has_finished())
                    EXPECT_EQ(sequence->get_finish_reason(), ov::genai::GenerationFinishReason::STOP);
            }
        }
    }
}

TEST(GGUFTokenizer, SentencePieceControlTokensUseTheirVocabularyIds) {
    ov::genai::GGUFTokenizer tokenizer(sentencepiece_config());
    auto encoded = tokenizer.encode("<start_of_turn>a<end_of_turn><start_of_image><pad><end_of_image><é>",
                                    ov::genai::add_special_tokens(false));
    const std::vector<int64_t> expected{4, 9, 5, 6, 3, 7, 267};
    ASSERT_EQ(encoded.input_ids.get_size(), expected.size());
    EXPECT_EQ(std::vector<int64_t>(encoded.input_ids.data<int64_t>(),
                                   encoded.input_ids.data<int64_t>() + encoded.input_ids.get_size()),
              expected);
    auto with_bos = tokenizer.encode("a", ov::genai::add_special_tokens(true));
    ASSERT_EQ(with_bos.input_ids.get_size(), 2);
    EXPECT_EQ(with_bos.input_ids.data<int64_t>()[0], 1);
    EXPECT_EQ(tokenizer.get_bos_token(), "<bos>");
    EXPECT_EQ(tokenizer.get_eos_token(), "<eos>");
    EXPECT_EQ(tokenizer.apply_chat_template({{{"role", "user"}, {"content", "a"}}}, false),
              "<bos><start_of_turn>a<end_of_turn>");
}

TEST(GGUFTokenizer, ManyControlTokensDoNotSlowDownEncoding) {
    constexpr size_t n_extra = 6000;
    const auto first_extra_id =
        static_cast<int64_t>(sentencepiece_config().config.at("tokens").as<std::vector<std::string>>().size());
    ov::genai::GGUFTokenizer tokenizer(sentencepiece_config(n_extra));
    std::string text = "<unused5999>";
    for (int i = 0; i < 200; ++i) {
        text += "ab\n";
    }
    text += "<end_of_turn><unused0>";
    const auto start = std::chrono::steady_clock::now();
    auto encoded = tokenizer.encode(text, ov::genai::add_special_tokens(false));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const int64_t* ids = encoded.input_ids.data<int64_t>();
    const size_t n = encoded.input_ids.get_size();
    ASSERT_GT(n, 3);
    EXPECT_EQ(ids[0], first_extra_id + 5999);
    EXPECT_EQ(ids[n - 2], 5);
    EXPECT_EQ(ids[n - 1], first_extra_id);
    // One capture group per special token made this take about 10 s.
    EXPECT_LT(std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count(), 2000);
}

// llama.cpp "t5" (UGM): unigram segmentation with byte fallback; no BOS and an EOS by default.
TEST(GGUFTokenizer, T5UsesUnigramSegmentation) {
    // ids 259..264
    auto config = unigram_config("t5", {"▁", "a", "b", "▁a", "ab", "▁ab"}, {-3.f, -3.f, -3.f, -1.f, -1.2f, -2.5f});
    config.config["add_space_prefix"] = flag(true);
    ov::genai::GGUFTokenizer tokenizer(config);
    // ▁ab (-2.5) beats ▁a+b (-4) and ▁+ab (-4.2); '\n' falls back to byte <0x0A>.
    EXPECT_EQ(encode_ids(tokenizer, "ab ab\n"), (std::vector<int64_t>{264, 264, 3 + 0x0A}));
    // remove_extra_whitespaces is false unless the GGUF sets it.
    EXPECT_EQ(encode_ids(tokenizer, "a  b"), (std::vector<int64_t>{262, 259, 259, 261}));
    EXPECT_EQ(encode_ids(tokenizer, "a", true), (std::vector<int64_t>{262, 2}));
    EXPECT_EQ(tokenizer.decode(std::vector<int64_t>{264, 264, 3 + 0x0A}), "ab ab\n");

    config.config["remove_extra_whitespaces"] = flag(true);
    ov::genai::GGUFTokenizer collapsing(config);
    EXPECT_EQ(encode_ids(collapsing, "a  b"), (std::vector<int64_t>{262, 259, 261}));
}

// PLaMo pieces spell spaces literally: whitespace is neither escaped to U+2581 nor collapsed.
TEST(GGUFTokenizer, Plamo2KeepsLiteralSpaces) {
    // ids 259..263
    ov::genai::GGUFTokenizer tokenizer(
        unigram_config("plamo2", {"a", "b", " ", "ab", " ab"}, {-3.f, -3.f, -3.f, -1.f, -1.f}));
    EXPECT_EQ(encode_ids(tokenizer, "ab ab"), (std::vector<int64_t>{262, 263}));
    EXPECT_EQ(encode_ids(tokenizer, "ab", true), (std::vector<int64_t>{262}));
    EXPECT_EQ(tokenizer.decode(std::vector<int64_t>{262, 263, 261, 261}), "ab ab  ");
}

// PLaMo-3 isolates runs of 2+ spaces and 4+ repeated characters before the unigram search.
TEST(GGUFTokenizer, Plamo3PreSegmentsWhitespaceRuns) {
    // ids 259..263; without pre-segmentation "a    b" would end in " b" (-0.1).
    const std::vector<std::string> pieces{"a", "b", " ", "  ", " b"};
    const std::vector<float> scores{-1.f, -3.f, -2.5f, -2.f, -0.1f};
    ov::genai::GGUFTokenizer plamo3(unigram_config("plamo3", pieces, scores));
    EXPECT_EQ(encode_ids(plamo3, "a    b"), (std::vector<int64_t>{259, 262, 262, 260}));
    EXPECT_EQ(encode_ids(plamo3, "a b"), (std::vector<int64_t>{259, 263}));
    ov::genai::GGUFTokenizer plamo2(unigram_config("plamo2", pieces, scores));
    const auto unsegmented = encode_ids(plamo2, "a    b");
    ASSERT_FALSE(unsegmented.empty());
    EXPECT_EQ(unsegmented.back(), 263);
}

TEST(GGUFTokenizer, MetadataRejectsModelsWithoutTokenizerInfo) {
    EXPECT_THROW(ov::genai::GGUFTokenizerParameters::from_model(nullptr), ov::Exception);
}

TEST(GGUFTokenizer, ChatTemplateSupportsUndefinedAndAdjacentStringLiterals) {
    GTEST_SKIP() << "Chat-template rendering does not handle 'is undefined' tests or adjacent multiline string literals.";
    auto config = sentencepiece_config();
    config.config["chat_template"] =
        std::string("{% if enable_thinking is undefined %}{{ \"first\"\n  \"second\" }}{% endif %}"
                    "{{ messages[0]['content'] }}");
    ov::genai::GGUFTokenizer tokenizer(config);
    EXPECT_EQ(tokenizer.apply_chat_template({{{"role", "user"}, {"content", "a"}}}, false), "firstseconda");
}

TEST(GGUFTokenizer, GPT4OSplitsCombiningMarksLikeLlamaCPU) {
    // Pinned llama.cpp 03fa73cb: "a\u0301" splits into "a" and the acute accent.
    const std::vector<int64_t> expected{0, 3};
    for (const auto& pre : {"gpt-4o", "llama4"}) {
        ov::genai::GGUFTokenizer tokenizer(combining_marks_config(pre));
        const auto ids = tokenizer.encode("a\xCC\x81", ov::genai::add_special_tokens(false)).input_ids;
        ASSERT_EQ(ids.get_size(), expected.size()) << pre;
        EXPECT_EQ(std::vector<int64_t>(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size()), expected) << pre;
    }
}

TEST(GGUFTokenizer, JoyaiLlmSplitsLikeLlamaCPU) {
    // GPT-2 byte-level alphabet after two special tokens, then the merged pieces.
    std::vector<std::string> vocab{"<bos>", "<eos>"};
    std::vector<int> printable;
    for (int b = '!'; b <= '~'; ++b)
        printable.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b)
        printable.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b)
        printable.push_back(b);
    int shifted = 0;
    for (int b = 0; b < 256; ++b) {
        const int code = std::find(printable.begin(), printable.end(), b) != printable.end() ? b : 256 + shifted++;
        std::string utf8;
        if (code < 0x80) {
            utf8 = std::string(1, static_cast<char>(code));
        } else {
            utf8 = {static_cast<char>(0xC0 | (code >> 6)), static_cast<char>(0x80 | (code & 0x3F))};
        }
        vocab.push_back(utf8);
    }
    const std::vector<std::pair<std::string, std::string>> pairs{
        {"!", "a"}, {"!a", "b"}, {"!ab", "c"}, {"a", "b"}, {"ab", "c"}, {"1", "2"}, {"12", "3"}, {"4", "5"},
        {"\xC4\xA0", "a"}};
    std::vector<std::string> merges;
    for (const auto& [left, right] : pairs) {
        merges.push_back(left + " " + right);
        vocab.push_back(left + right);
    }
    std::vector<int32_t> types(vocab.size(), 1);
    types[0] = types[1] = 3;
    ov::Tensor type_tensor(ov::element::i32, {types.size()});
    std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
    ov::Tensor bos(ov::element::u32, {}), eos(ov::element::u32, {}), add_bos(ov::element::boolean, {});
    bos.data<uint32_t>()[0] = 0;
    eos.data<uint32_t>()[0] = 1;
    add_bos.data<bool>()[0] = false;
    ov::genai::GGUFTokenizer tokenizer(ov::genai::GGUFTokenizerParameters({{"model", std::string("gpt2")},
                                                                           {"pre", std::string("joyai-llm")},
                                                                           {"tokens", vocab},
                                                                           {"token_type", type_tensor},
                                                                           {"merges", merges},
                                                                           {"bos_token_id", bos},
                                                                           {"eos_token_id", eos},
                                                                           {"add_bos_token", add_bos}}));
    // Token ids from llama.cpp 9835ebd03 on the same vocabulary.
    const std::vector<std::pair<std::string, std::vector<int64_t>>> cases{
        {"!abc", {260}},
        {"x!abc", {122, 260}},
        {"12345", {264, 265}},
        {"\xE4\xB8\xAD\xE6\x96\x87" "abc", {230, 186, 175, 232, 152, 137, 262}},
        {" a!b", {266, 35, 100}},
    };
    for (const auto& [text, expected] : cases) {
        const auto ids = tokenizer.encode(text, ov::genai::add_special_tokens(false)).input_ids;
        EXPECT_EQ(std::vector<int64_t>(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size()), expected) << text;
    }
}

TEST(GGUFTokenizer, Gemma4UsesMergesForOrdinaryVocabularyEntries) {
    auto config = combining_marks_config("gemma4");
    config.config["model"] = std::string("gemma4");
    config.config["tokens"] =
        std::vector<std::string>{"<unk>", "<bos>", "<eos>", "a", "b", "ab", "c", "abc", "\n", "\n\n"};
    config.config["merges"] = std::vector<std::string>{"a b"};
    ov::Tensor types(ov::element::i32, {10});
    std::fill_n(types.data<int32_t>(), 10, 1);
    types.data<int32_t>()[0] = 2;
    types.data<int32_t>()[1] = types.data<int32_t>()[2] = 3;
    config.config["token_type"] = types;
    for (const auto& [key, id] : std::vector<std::pair<std::string, uint32_t>>{{"unknown_token_id", 0},
                                                                               {"bos_token_id", 1},
                                                                               {"eos_token_id", 2}}) {
        ov::Tensor value(ov::element::u32, {});
        value.data<uint32_t>()[0] = id;
        config.config[key] = value;
    }
    ov::genai::GGUFTokenizer tokenizer(config);
    const auto ids = tokenizer.encode("abc\n\n", ov::genai::add_special_tokens(false)).input_ids;
    // Pinned llama.cpp 03fa73cb: "abc" needs a merge; repeated newlines use their vocabulary entry.
    const std::vector<int64_t> expected{5, 6, 9};
    ASSERT_EQ(ids.get_size(), expected.size());
    EXPECT_EQ(std::vector<int64_t>(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size()), expected);
}

TEST(GGUFTokenizer, Gemma4ByteTokenSpellingUsesOrdinaryCharacters) {
    auto config = combining_marks_config("gemma4");
    config.config["model"] = std::string("gemma4");
    config.config["tokens"] =
        std::vector<std::string>{"<unk>", "<bos>", "<eos>", "<", "0", "x", "8", "5", ">", "<0x85>", "\n", "<0x0A>"};
    config.config["merges"] = std::vector<std::string>{};
    ov::Tensor types(ov::element::i32, {12});
    std::fill_n(types.data<int32_t>(), 12, 1);
    types.data<int32_t>()[0] = 2;
    types.data<int32_t>()[1] = types.data<int32_t>()[2] = 3;
    types.data<int32_t>()[9] = 6;
    types.data<int32_t>()[11] = 6;
    config.config["token_type"] = types;
    for (const auto& [key, id] : std::vector<std::pair<std::string, uint32_t>>{{"unknown_token_id", 0},
                                                                               {"bos_token_id", 1},
                                                                               {"eos_token_id", 2}}) {
        ov::Tensor value(ov::element::u32, {});
        value.data<uint32_t>()[0] = id;
        config.config[key] = value;
    }
    ov::genai::GGUFTokenizer tokenizer(config);
    const auto ids = tokenizer.encode("<0x85>", ov::genai::add_special_tokens(false)).input_ids;
    const std::vector<int64_t> expected{3, 4, 5, 6, 7, 8};
    ASSERT_EQ(ids.get_size(), expected.size());
    EXPECT_EQ(std::vector<int64_t>(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size()), expected);
    const auto byte_ids = tokenizer.encode(std::string(1, char(0x85)), ov::genai::add_special_tokens(false)).input_ids;
    ASSERT_EQ(byte_ids.get_size(), 1);
    EXPECT_EQ(byte_ids.data<int64_t>()[0], 9);
    const auto newline_ids = tokenizer.encode("\n", ov::genai::add_special_tokens(false)).input_ids;
    ASSERT_EQ(newline_ids.get_size(), 1);
    EXPECT_EQ(newline_ids.data<int64_t>()[0], 10);
    EXPECT_EQ(tokenizer.decode(std::vector<int64_t>{11}), "\n");
}

TEST(GGUFTokenizer, MalformedByteTokensAreRejected) {
    for (const std::string spelling : {"<0x1G>", "<0x100>", "<0x1>", "<0x+1>"}) {
        SCOPED_TRACE(spelling);
        auto parameters = sentencepiece_config();
        auto& tokens = parameters.config.at("tokens").as<std::vector<std::string>>();
        // Entry 12 is the BYTE token <0x01> in sentencepiece_config().
        tokens.at(12) = spelling;
        EXPECT_THROW(ov::genai::GGUFTokenizer{parameters}, ov::Exception);
    }
}

TEST(GGUFMultimodal, PreformattedChatDoesNotDuplicateSpecialTokens) {
    using namespace ov::genai;
    GGUFTokenizer tokenizer(sentencepiece_config());
    struct TestEmbedder : InputsEmbedderGemma4 {
        using InputsEmbedderGemma4::InputsEmbedderGemma4;
        using IInputsEmbedder::get_encoded_input_ids;
    };
    const auto models = gemma4_models();
    TestEmbedder embedder(models.config, *make_vlm_source(models), tokenizer, "CPU", {});
    const auto encode = [&](const std::string& prompt) {
        VLMPerfMetrics metrics;
        auto ids = embedder.get_encoded_input_ids(prompt, metrics);
        return std::vector<int64_t>(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size());
    };
    const std::vector<int64_t> expected{1, 4, 9, 5};
    EXPECT_EQ(encode("a"), expected);
    embedder.finish_chat();
    embedder.set_prompt_formatting(PromptFormatting::AlreadyTemplated);
    EXPECT_EQ(encode(tokenizer.apply_chat_template({{{"role", "user"}, {"content", "a"}}}, true)), expected);
    embedder.finish_chat();
    embedder.set_prompt_formatting(PromptFormatting::Raw);
    EXPECT_EQ(encode("a"), (std::vector<int64_t>{1, 9}));
    embedder.finish_chat();
    embedder.set_prompt_formatting(PromptFormatting::NeedsTemplate);
    EXPECT_EQ(encode("a"), expected);
}

TEST(GGUFMultimodal, LlavaUnknownTextTokensRemainTextEmbeddings) {
    using namespace ov::genai;
    auto parameters = combining_marks_config("gpt2");
    const auto image_token = add_gguf_image_token(parameters.config, "<image>");
    auto tokenizer = GGUFTokenizer(parameters);
    auto models = gemma4_models();
    models.config.model_type = VLMModelType::LLAVA;
    map_gguf_image_token_for_embeddings(models.at("text_embeddings"), image_token);
    InputsEmbedderLLaVA embedder(models.config, *make_vlm_source(models), tokenizer, "CPU", {});
    embedder.set_prompt_formatting(PromptFormatting::Raw);
    ov::Tensor pixels(ov::element::f32, {1, 2, 4});
    std::fill_n(pixels.data<float>(), pixels.get_size(), 9.f);
    const std::vector<EncodedImage> images{{pixels, {1, 2}}};
    const auto normalized = embedder.normalize_prompt("x<image>x", 0, images);
    VLMPerfMetrics metrics;
    const auto merged =
        embedder.get_inputs_embeds(normalized.unified_prompt, images, metrics, true, normalized.images_sequence);
    const auto prefix = tokenizer.encode("x", add_special_tokens(true)).input_ids;
    const auto suffix = tokenizer.encode("\nx", add_special_tokens(false)).input_ids;
    ASSERT_EQ(prefix.data<const int64_t>()[prefix.get_size() - 1], 6);
    ASSERT_EQ(suffix.data<const int64_t>()[suffix.get_size() - 1], 6);
    ASSERT_EQ(merged.get_shape(), (ov::Shape{1, prefix.get_size() + 2 + suffix.get_size(), 4}));
    for (size_t token = 0; token < merged.get_shape()[1]; ++token) {
        const float expected = token >= prefix.get_size() && token < prefix.get_size() + 2 ? 9.f : .25f;
        for (size_t component = 0; component < 4; ++component)
            EXPECT_FLOAT_EQ(merged.data<const float>()[token * 4 + component], expected);
    }
}

TEST(GGUFMultimodal, Gemma3LiteralPadsRemainTextAfterCacheClipping) {
    using namespace ov::genai;
    auto parameters = sentencepiece_config();
    const auto image_token = add_gguf_image_token(parameters.config, "<image_soft_token>");
    GGUFTokenizer tokenizer(parameters);
    auto models = gemma4_models();
    models.config.model_type = VLMModelType::GEMMA3;
    map_gguf_image_token_for_embeddings(models.at("text_embeddings"), image_token);
    ov::Tensor pixels(ov::element::f32, {1, 2, 4});
    for (size_t i = 0; i < pixels.get_size(); ++i)
        pixels.data<float>()[i] = float(10 + i);
    const std::vector<EncodedImage> images{{pixels}};
    InputsEmbedderGemma3 normalizer(models.config, *make_vlm_source(models), tokenizer, "CPU", {});
    const auto normalized = normalizer.normalize_prompt("<pad>a<start_of_image>a<pad>", 0, images);
    const auto ids = tokenizer.encode(normalized.unified_prompt, add_special_tokens(false)).input_ids;
    const auto* data = ids.data<const int64_t>();
    const auto begin = std::find(data, data + ids.get_size(), 6) - data + 1;
    ASSERT_LT(begin + 2, ids.get_size());
    ASSERT_EQ(data[begin], image_token);
    ASSERT_EQ(data[begin + 1], image_token);
    ASSERT_EQ(data[begin + 2], 7);
    for (size_t skip : {size_t(0), size_t(begin), size_t(begin + 1), size_t(begin + 2)}) {
        SCOPED_TRACE(skip);
        InputsEmbedderGemma3 embedder(models.config, *make_vlm_source(models), tokenizer, "CPU", {});
        embedder.set_prompt_formatting(PromptFormatting::Raw);
        embedder.set_add_special_tokens(false);
        if (skip) {
            embedder.start_chat();
            embedder.get_cache_state().get_state().assign(data, data + skip);
        }
        VLMPerfMetrics metrics;
        const auto merged =
            embedder.get_inputs_embeds(normalized.unified_prompt, images, metrics, true, normalized.images_sequence);
        const auto& types = embedder.get_lm_extra_inputs().at("token_type_ids");
        ASSERT_EQ(merged.get_shape(), (ov::Shape{1, ids.get_size() - skip, 4}));
        ASSERT_EQ(types.get_shape(), (ov::Shape{1, ids.get_size() - skip}));
        for (size_t token = skip; token < ids.get_size(); ++token) {
            const bool vision = token >= size_t(begin) && token < size_t(begin + 2);
            EXPECT_EQ(types.data<const int64_t>()[token - skip], int64_t(vision));
            for (size_t component = 0; component < 4; ++component) {
                const float expected = vision ? pixels.data<const float>()[(token - begin) * 4 + component] : .25f;
                EXPECT_FLOAT_EQ(merged.data<const float>()[(token - skip) * 4 + component], expected);
            }
        }
    }
}

TEST(GGUFTokenizer, TruncationIsOptInWithoutBosOrEos) {
    using namespace ov::genai;
    auto parameters = sentencepiece_config();
    parameters.config.at("add_bos_token").as<ov::Tensor>().data<bool>()[0] = false;
    GGUFTokenizer tokenizer(parameters);
    const std::string text(9000, 'a');
    EXPECT_EQ(tokenizer.encode(text).input_ids.get_size(), 9000);
    EXPECT_EQ(tokenizer.encode(text, add_special_tokens(false)).input_ids.get_size(), 9000);
    EXPECT_EQ(tokenizer.encode(text, truncation(true), max_length(16)).input_ids.get_size(), 16);
}

TEST(GGUFMultimodal, LlavaLongSpansAreNotTruncated) {
    using namespace ov::genai;
    struct TestEmbedder : InputsEmbedderLLaVA {
        using InputsEmbedderLLaVA::apply_chat_template_tokenize;
        using InputsEmbedderLLaVA::InputsEmbedderLLaVA;
    };
    auto parameters = sentencepiece_config();
    parameters.config.at("add_bos_token").as<ov::Tensor>().data<bool>()[0] = false;
    const auto image_token = add_gguf_image_token(parameters.config, "<image>");
    GGUFTokenizer tokenizer(parameters);
    auto models = gemma4_models();
    models.config.model_type = VLMModelType::LLAVA;
    map_gguf_image_token_for_embeddings(models.at("text_embeddings"), image_token);
    TestEmbedder embedder(models.config, *make_vlm_source(models), tokenizer, "CPU", {});
    embedder.set_prompt_formatting(PromptFormatting::Raw);
    VLMPerfMetrics metrics;
    const auto ids =
        embedder.apply_chat_template_tokenize(std::string(9000, 'a') + "<image>" + std::string(9000, 'a'), metrics);
    ASSERT_EQ(ids.get_size(), 18001);
    EXPECT_EQ(ids.data<const int64_t>()[9000], image_token);
}

TEST(GGUFMultimodal, LlavaAutomaticEosFollowsAllImageSlots) {
    using namespace ov::genai;
    struct TestEmbedder : InputsEmbedderLLaVA {
        using InputsEmbedderLLaVA::apply_chat_template_tokenize;
        using InputsEmbedderLLaVA::InputsEmbedderLLaVA;
    };
    for (bool add_eos : {false, true}) {
        for (bool alias_bos_eos : {false, true}) {
            auto parameters = sentencepiece_config();
            const auto image_token = add_gguf_image_token(parameters.config, "<image>");
            ov::Tensor flag(ov::element::boolean, {});
            flag.data<bool>()[0] = add_eos;
            parameters.config["add_eos_token"] = flag;
            if (alias_bos_eos)
                parameters.config["eos_token_id"] = parameters.config.at("bos_token_id");
            GGUFTokenizer tokenizer(parameters);
            for (const std::string prefix : {"a", "a<eos>"}) {
                for (int mode : {0, 1, 2}) {
                    SCOPED_TRACE(::testing::Message()
                                 << add_eos << ',' << alias_bos_eos << ',' << prefix << ',' << mode);
                    auto models = gemma4_models();
                    models.config.model_type = VLMModelType::LLAVA;
                    map_gguf_image_token_for_embeddings(models.at("text_embeddings"), image_token);
                    TestEmbedder embedder(models.config, *make_vlm_source(models), tokenizer, "CPU", {});
                    embedder.set_prompt_formatting(mode == 2 ? PromptFormatting::AlreadyTemplated
                                                             : PromptFormatting::Raw);
                    if (mode == 1)
                        embedder.set_add_special_tokens(false);
                    VLMPerfMetrics metrics;
                    const auto actual = embedder.apply_chat_template_tokenize(prefix + "<image>a", metrics);
                    std::vector<int64_t> expected;
                    if (mode == 0)
                        expected.push_back(1);
                    expected.push_back(9);
                    if (prefix == "a<eos>")
                        expected.push_back(2);
                    expected.insert(expected.end(), {static_cast<int64_t>(image_token), 9});
                    if (mode == 0 && add_eos)
                        expected.push_back(alias_bos_eos ? 1 : 2);
                    EXPECT_EQ(std::vector<int64_t>(actual.data<const int64_t>(),
                                                   actual.data<const int64_t>() + actual.get_size()),
                              expected);
                }
            }
        }
    }
}

TEST(GGUFMultimodal, StructuredOutputKeepsSyntheticImageTokenUnselectable) {
    using namespace ov::genai;
    if (!StructuredOutputController::get_backend_registry().count("xgrammar"))
        GTEST_SKIP() << "CVS-195111: xgrammar is not enabled in this build";
    Tokenizer::TokenizerImpl tokenizer;
    tokenizer.m_eos_token_id = 0;
    tokenizer.m_vocab = {"<eos>", "a"};
    for (size_t i = 2; i < 32; ++i)
        tokenizer.m_vocab.push_back("token" + std::to_string(i));
    tokenizer.m_vocab.push_back("<image>");

    StructuredOutputController controller(tokenizer, 33);
    GenerationConfig config;
    StructuredOutputConfig structured;
    structured.grammar = "root ::= \"a\" | \"<image>\"";
    config.structured_output_config = structured;
    config.stop_token_ids = {0};
    auto transformer = controller.get_logits_transformer(config);
    std::vector<float> scores(33, 0.f);
    scores.back() = -std::numeric_limits<float>::infinity();
    Logits logits(scores.data(), scores.size());
    transformer->apply(logits);
    EXPECT_EQ(scores[1], 0.f);
    EXPECT_TRUE(std::isinf(scores[2]) && scores[2] < 0.f);
    EXPECT_TRUE(std::isinf(scores.back()) && scores.back() < 0.f);
}

TEST(GGUFMultimodal, SyntheticImageTokenGetsUnselectableLanguageLogit) {
    using namespace ov::genai;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 32});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{input}, ov::ParameterVector{input});
    extend_gguf_language_logits_for_token(model, 32);

    ASSERT_EQ(model->output(0).get_partial_shape(), (ov::PartialShape{-1, -1, 33}));
    auto compiled = ov::Core().compile_model(model, "CPU");
    auto request = compiled.create_infer_request();
    ov::Tensor input_logits(ov::element::f32, {1, 2, 32});
    std::fill_n(input_logits.data<float>(), input_logits.get_size(), 1.f);
    request.set_input_tensor(input_logits);
    request.infer();
    const auto logits = request.get_output_tensor();
    ASSERT_EQ(logits.get_shape(), (ov::Shape{1, 2, 33}));
    for (size_t sequence = 0; sequence < 2; ++sequence) {
        const size_t row_start = sequence * 33;
        for (size_t token = 0; token < 32; ++token)
            EXPECT_FLOAT_EQ(logits.data<const float>()[row_start + token], 1.f);
        const float synthetic_token_logit = logits.data<const float>()[row_start + 32];
        EXPECT_TRUE(std::isinf(synthetic_token_logit) && synthetic_token_logit < 0.f);
    }

    EXPECT_NO_THROW(extend_gguf_language_logits_for_token(model, 32));
    EXPECT_THROW(extend_gguf_language_logits_for_token(model, 34), ov::Exception);
}

TEST(GGUFMultimodal, SyntheticImageLogitsPreserveHeadRowSelection) {
    using namespace ov::genai;
    using namespace ov::opset15;

    for (bool softcap : {false, true}) {
        for (bool gather : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "softcap=" << softcap << ", gather=" << gather);
            auto input = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape{1, -1, 2});
            input->output(0).set_names({"input"});
            auto weights = Constant::create(ov::element::f32, {2, 4}, {1.f, 2.f, 3.f, 4.f, 2.f, 3.f, 4.f, 5.f});
            auto head = std::make_shared<MatMul>(input, weights);
            std::shared_ptr<ov::Node> logits = head;
            if (softcap) {
                auto scale = Constant::create(ov::element::f32, {}, {2.f});
                logits = std::make_shared<Multiply>(std::make_shared<Tanh>(std::make_shared<Divide>(head, scale)), scale);
            }
            auto model = std::make_shared<ov::Model>(ov::OutputVector{logits}, ov::ParameterVector{input});
            extend_gguf_language_logits_for_token(model, 4);
            auto transformed = model->clone();

            ov::Core core;
            auto reference = core.compile_model(model, "CPU").create_infer_request();
            ov::Tensor input_data(ov::element::f32, {1, 3, 2});
            const std::vector<float> values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
            std::copy(values.begin(), values.end(), input_data.data<float>());
            reference.set_tensor("input", input_data);
            reference.infer();
            const auto reference_logits = reference.get_output_tensor();
            ASSERT_EQ(reference_logits.get_shape(), (ov::Shape{1, 3, 5}));

            if (gather)
                utils::apply_gather_before_matmul_transformation(transformed);
            else
                utils::apply_slice_before_matmul_transformation(transformed);
            const auto selected_head = std::get<0>(utils::find_llm_matmul(transformed));
            ASSERT_TRUE(selected_head);
            const auto head_input = selected_head->input_value(0).get_node_shared_ptr();
            if (gather)
                ASSERT_TRUE(ov::as_type_ptr<Gather>(head_input));
            else
                ASSERT_TRUE(ov::as_type_ptr<Slice>(head_input));

            auto request = core.compile_model(transformed, "CPU").create_infer_request();
            request.set_tensor("input", input_data);
            const std::vector<int64_t> rows = gather ? std::vector<int64_t>{0, 2} : std::vector<int64_t>{2};
            if (gather) {
                ov::Tensor indices(ov::element::i64, {rows.size()});
                std::copy(rows.begin(), rows.end(), indices.data<int64_t>());
                request.set_tensor("sampled_tokens_indices", indices);
            }
            request.infer();
            const auto selected_logits = request.get_output_tensor();
            ASSERT_EQ(selected_logits.get_shape(), (ov::Shape{1, rows.size(), 5}));
            for (size_t row = 0; row < rows.size(); ++row) {
                for (size_t token = 0; token < 4; ++token)
                    EXPECT_NEAR(selected_logits.data<const float>()[row * 5 + token],
                                reference_logits.data<const float>()[rows[row] * 5 + token],
                                1e-5f);
                const float image_logit = selected_logits.data<const float>()[row * 5 + 4];
                EXPECT_TRUE(std::isinf(image_logit) && image_logit < 0.f);
            }
        }
    }
}

TEST(GGUFMultimodal, ClipRequiresCompatibleLanguageInputs) {
    using namespace ov::opset15;
    using ov::genai::validate_gguf_clip_language;
    auto embeds = std::make_shared<Parameter>(ov::element::f32, ov::PartialShape{1, -1, 4});
    embeds->output(0).set_names({"inputs_embeds"});
    auto positions = std::make_shared<Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    positions->output(0).set_names({"position_ids"});
    auto language = std::make_shared<ov::Model>(ov::OutputVector{embeds}, ov::ParameterVector{embeds, positions});
    EXPECT_NO_THROW(validate_gguf_clip_language(language));
    for (const auto& shape : {ov::PartialShape{4, 1, -1}, ov::PartialShape{1, 1, 1, -1}, ov::PartialShape::dynamic()}) {
        positions->set_partial_shape(shape);
        positions->validate_and_infer_types();
        EXPECT_THROW(validate_gguf_clip_language(language), ov::Exception);
    }
    positions->set_partial_shape({1, -1});
    positions->set_element_type(ov::element::f32);
    positions->validate_and_infer_types();
    EXPECT_THROW(validate_gguf_clip_language(language), ov::Exception);
    positions->set_element_type(ov::element::i64);
    positions->validate_and_infer_types();
    for (const std::string name : {"token_type_ids", "per_layer_inputs"}) {
        auto extra = std::make_shared<Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        extra->output(0).set_names({name});
        language->add_parameters({extra});
        EXPECT_THROW(validate_gguf_clip_language(language), ov::Exception);
        language->remove_parameter(extra);
    }
    EXPECT_NO_THROW(validate_gguf_clip_language(language));
}

TEST(GGUFMultimodal, AudioProjectorsAreOnlySupportedWithGemma4) {
    using ov::genai::is_supported_gguf_language_projector;
    const std::vector<std::pair<std::string, std::string>> non_gemma4_pairs{
        {"gemma3", "gemma3"},
        {"qwen35", "qwen3vl_merger"},
        {"qwen35moe", "qwen3vl_merger"},
        {"qwen3vl", "qwen3vl_merger"},
        {"qwen3vlmoe", "qwen3vl_merger"},
        {"lfm3", "lfm3vl"},
        {"muse-glimmer", "muse-glimmer"},
        {"llava", "mlp"},
        {"internvl", "internvl"},
    };
    for (const auto& [architecture, projector] : non_gemma4_pairs) {
        EXPECT_FALSE(is_supported_gguf_language_projector(architecture, projector, true))
            << architecture << " / " << projector;
    }

    EXPECT_TRUE(is_supported_gguf_language_projector("gemma4", "gemma4v", true));
    EXPECT_TRUE(is_supported_gguf_language_projector("gemma4", "gemma4uv", true));
    EXPECT_TRUE(is_supported_gguf_language_projector("llava", "mlp", false));
}

TEST(GGUFMultimodal, ProjectorWidthsMustMatchLanguage) {
    using namespace ov::genai;
    const auto embedding = [](int64_t width) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, width});
        return std::make_shared<ov::Model>(ov::OutputVector{input}, ov::ParameterVector{input});
    };
    auto language = embedding(4);
    language->get_parameters()[0]->output(0).set_names({"inputs_embeds"});
    OVModelPtrMap models;
    models["text_embeddings"] = embedding(4);
    models["vision_embeddings"] = embedding(4);
    EXPECT_NO_THROW(validate_gguf_multimodal_dimensions(language, models));
    for (int64_t width : {2, 8, -1}) {
        models["vision_embeddings"] = embedding(width);
        EXPECT_THROW(validate_gguf_multimodal_dimensions(language, models), ov::Exception);
    }
    models["vision_embeddings_merger"] = embedding(4);
    EXPECT_NO_THROW(validate_gguf_multimodal_dimensions(language, models));
    models["vision_embeddings_merger"] = embedding(2);
    EXPECT_THROW(validate_gguf_multimodal_dimensions(language, models), ov::Exception);
    models["vision_embeddings_merger"] = embedding(4);
    models["audio_embeddings"] = embedding(2);
    EXPECT_THROW(validate_gguf_multimodal_dimensions(language, models), ov::Exception);
    models["audio_embeddings"] = embedding(4);
    EXPECT_NO_THROW(validate_gguf_multimodal_dimensions(language, models));
}

TEST(VLMModelSource, ModelPtrMapSourceOwnsConfigDirectory) {
    using namespace ov::genai;
    std::filesystem::path config_dir;
    {
        TemporaryDirectory temporary_config_dir("openvino_genai_vlm_test_");
        config_dir = temporary_config_dir.path();
        VLMModelPtrMapSource source({}, std::move(temporary_config_dir));
        ASSERT_TRUE(std::filesystem::is_directory(config_dir));
        std::ofstream(config_dir / "config.json") << R"({"model_type": "gemma4", "hidden_size": 4})";
        EXPECT_EQ(utils::from_config_json_if_exists<VLMConfig>(config_dir, "config.json").hidden_size, 4);
    }
    EXPECT_FALSE(std::filesystem::exists(config_dir));
}

class GGUFBpeTokenizer : public ::testing::TestWithParam<std::string> {};

TEST_P(GGUFBpeTokenizer, UserDefinedTokensRemainVisibleWhenSkippingControlTokens) {
    auto config = byte_level_bpe_config("qwen35");
    config.config["model"] = GetParam();
    config.config["tokens"] =
        std::vector<std::string>{"<|endoftext|>", "a", "b", "<think>", "</think>", "<|tool_call|>", "<é>"};
    const std::vector<int32_t> types{3, 1, 1, 4, 4, 3, 4};
    ov::Tensor type_tensor(ov::element::i32, {types.size()});
    std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
    config.config["token_type"] = type_tensor;

    ov::genai::GGUFTokenizer tokenizer(config);
    auto encoded = tokenizer.encode("a<think></think><é><|tool_call|>b", ov::genai::add_special_tokens(false));
    const std::vector<int64_t> ids{1, 3, 4, 6, 5, 2};
    ASSERT_EQ(encoded.input_ids.get_size(), ids.size());
    EXPECT_EQ(std::vector<int64_t>(encoded.input_ids.data<int64_t>(),
                                   encoded.input_ids.data<int64_t>() + encoded.input_ids.get_size()),
              ids);
    EXPECT_EQ(tokenizer.decode(ids), "a<think></think><é>b");
    EXPECT_EQ(tokenizer.decode(ids, ov::genai::skip_special_tokens(true)), "a<think></think><é>b");
    EXPECT_EQ(tokenizer.decode(ids, ov::genai::skip_special_tokens(false)), "a<think></think><é><|tool_call|>b");
}

TEST_P(GGUFBpeTokenizer, RejectsTokenTypeSizeMismatch) {
    auto config = byte_level_bpe_config("qwen35");
    config.config["model"] = GetParam();
    ov::Tensor type_tensor(ov::element::i32, {2});
    std::fill_n(type_tensor.data<int32_t>(), 2, 1);
    config.config["token_type"] = type_tensor;
    EXPECT_THROW(ov::genai::GGUFTokenizer{config}, ov::Exception);
}

INSTANTIATE_TEST_SUITE_P(GGUFTokenizer, GGUFBpeTokenizer, ::testing::Values("gpt2", "gemma4"));

TEST(GGUFTokenizer, FlintPreTokenizerSplitsCaseRunsAndKeepsContractions) {
    // Each word is built from left-to-right prefix merges, so it becomes one token only when the
    // pre-tokenizer leaves it unsplit.
    std::vector<std::string> vocab{"<|endoftext|>"};
    std::vector<std::string> merges;
    const auto add_token = [&](const std::string& token) {
        if (std::find(vocab.begin(), vocab.end(), token) == vocab.end())
            vocab.push_back(token);
    };
    const auto add_word = [&](const std::string& word) {
        for (size_t i = 1; i <= word.size(); ++i) {
            add_token(word.substr(i - 1, 1));
            add_token(word.substr(0, i));
            if (i > 1)
                merges.push_back(word.substr(0, i - 1) + " " + word.substr(i - 1, 1));
        }
    };
    for (const auto* word : {"HelloWorld", "World", "it's", "'s"})
        add_word(word);
    const auto id = [&](const std::string& token) {
        return static_cast<int64_t>(std::find(vocab.begin(), vocab.end(), token) - vocab.begin());
    };
    const auto encode = [&](const std::string& pre, const std::string& text) {
        auto config = byte_level_bpe_config(pre);
        config.config["tokens"] = vocab;
        config.config["merges"] = merges;
        ov::Tensor types(ov::element::i32, {vocab.size()});
        std::fill_n(types.data<int32_t>(), vocab.size(), 1);
        types.data<int32_t>()[0] = 3;
        config.config["token_type"] = types;
        auto ids = ov::genai::GGUFTokenizer(config).encode(text, ov::genai::add_special_tokens(false)).input_ids;
        return std::vector<int64_t>(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size());
    };

    EXPECT_EQ(encode("flint", "HelloWorld"), (std::vector<int64_t>{id("Hello"), id("World")}));
    EXPECT_EQ(encode("flint", "it's"), (std::vector<int64_t>{id("it's")}));
    EXPECT_EQ(encode("gpt2", "HelloWorld"), (std::vector<int64_t>{id("HelloWorld")}));
    EXPECT_NE(encode("gpt2", "it's"), (std::vector<int64_t>{id("it's")}));
}

TEST(GGUFTokenizer, Gemma4PreservesMetaspaceInAtomicTokens) {
    auto config = byte_level_bpe_config("qwen35");
    config.config["model"] = std::string("gemma4");
    config.config["tokens"] =
        std::vector<std::string>{"<|endoftext|>", "a", "b", "▁", "▁▁", "<▁>", "<ctl▁>", "▁a"};
    const std::vector<int32_t> types{3, 1, 1, 1, 1, 4, 3, 1};
    ov::Tensor type_tensor(ov::element::i32, {types.size()});
    std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
    config.config["token_type"] = type_tensor;

    ov::genai::GGUFTokenizer tokenizer(config);
    auto encoded = tokenizer.encode("a<▁>b", ov::genai::add_special_tokens(false));
    const std::vector<int64_t> expected_ids{1, 5, 2};
    ASSERT_EQ(encoded.input_ids.get_size(), expected_ids.size());
    EXPECT_EQ(std::vector<int64_t>(encoded.input_ids.data<int64_t>(),
                                   encoded.input_ids.data<int64_t>() + encoded.input_ids.get_size()),
              expected_ids);

    const std::vector<int64_t> ids{7, 5, 3, 6, 4, 2};
    EXPECT_EQ(tokenizer.decode(ids), " a<▁>   b");
    EXPECT_EQ(tokenizer.decode(ids, ov::genai::skip_special_tokens(true)), " a<▁>   b");
    EXPECT_EQ(tokenizer.decode(ids, ov::genai::skip_special_tokens(false)), " a<▁> <ctl▁>  b");
}

TEST(GGUFTokenizer, Qwen35ChatTemplateUndefinedTestsArePatched) {
    ov::genai::GGUFTokenizer tokenizer(byte_level_bpe_config("qwen35"));
    ov::genai::ChatHistory history({{{"role", "user"}, {"content", "a"}}});
    EXPECT_EQ(tokenizer.get_original_chat_template(), qwen35_chat_template);
    EXPECT_EQ(tokenizer.apply_chat_template(history, false), "think:a");
    history.set_extra_context(ov::genai::JsonContainer({{"enable_thinking", false}}));
    EXPECT_EQ(tokenizer.apply_chat_template(history, false), "direct:a");

    tokenizer.set_chat_template("{% if custom is undefined %}set{% endif %}");
    EXPECT_EQ(tokenizer.apply_chat_template(history, false), "set");
    EXPECT_EQ(tokenizer.apply_chat_template(history, false, "{% if other is undefined %}call{% endif %}"), "call");
}

TEST(GGUFTokenizer, NonQwen35ChatTemplateIsNotPatched) {
    ov::genai::GGUFTokenizer tokenizer(byte_level_bpe_config("qwen2"));
    EXPECT_EQ(tokenizer.get_chat_template(), qwen35_chat_template);
}
