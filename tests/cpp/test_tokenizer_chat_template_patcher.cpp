// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <string>

#include "gtest/gtest.h"
#include "pipeline_test_utils.hpp"
#include "tokenizer/tokenizer_impl.hpp"
#include "utils.hpp"

namespace {

using ov::genai::ChatHistory;
using ov::genai::test_utils::ScopedTempDir;
using TokenizerImpl = ov::genai::Tokenizer::TokenizerImpl;

std::string replace_all(std::string text, const std::string& from, const std::string& to) {
    for (size_t pos = text.find(from); pos != std::string::npos; pos = text.find(from, pos + to.size())) {
        text.replace(pos, from.size(), to);
    }
    return text;
}

std::string patch_raw(const std::string& chat_template) {
    return replace_all(chat_template, "RAW", "{{ messages[0]['content'] }}");
}

std::string append_marker(const std::string& chat_template) {
    return chat_template + "|patched";
}

constexpr const char* kGemma4MultilineTemplate = "{{ \"first \"\n    \"second\" }}";
constexpr const char* kQwen35UndefinedTemplate =
    "{% if enable_thinking is undefined %}default{% else %}explicit{% endif %}";
constexpr const char* kQwen4CombinedTemplate = R"(
{%- set mode = 'default' if enable_thinking is undefined else 'explicit' -%}
{%- set order = namespace(call_ids=['a', 'b'], pending=[
    {'position': 1, 'message': 'B1'},
    {'position': 0, 'message': messages[0]['content']},
    {'position': 1, 'message': 'B2'}
]) -%}
{%- set order.pending = order.pending | sort(attribute='position') -%}
{{- mode ~ ':' -}}
{%- for item in order.pending -%}
    {{- item.message -}}
{%- endfor -%}
)";

struct ModelTypeLookupCase {
    const char* model_type;
    ov::genai::utils::ChatTemplatePatcher expected_patcher;
};

class ModelTypePatcherTableTest : public ::testing::TestWithParam<ModelTypeLookupCase> {};

struct DirectoryPatcherCase {
    const char* name;
    const char* config_json;
    const char* chat_template;
    const char* expected_rendered;
    bool apply_post_construction;
};

class DirectoryTokenizerPatcherTest : public ::testing::TestWithParam<DirectoryPatcherCase> {};

}  // namespace

TEST(TokenizerChatTemplatePatcher, SetChatTemplateIsPatchedAndOriginalIsKept) {
    TokenizerImpl impl;
    impl.set_chat_template_patcher(patch_raw);
    impl.set_chat_template("RAW");

    EXPECT_EQ(impl.get_original_chat_template(), "RAW");
    EXPECT_EQ(impl.get_chat_template(), "{{ messages[0]['content'] }}");
}

TEST(TokenizerChatTemplatePatcher, RegistrationPatchesExistingTemplateAndKeepsOriginal) {
    TokenizerImpl impl;
    impl.set_chat_template("RAW");
    ASSERT_EQ(impl.get_chat_template(), "RAW");

    impl.set_chat_template_patcher(patch_raw);

    EXPECT_EQ(impl.get_original_chat_template(), "RAW");
    EXPECT_EQ(impl.get_chat_template(), "{{ messages[0]['content'] }}");
}

TEST(TokenizerChatTemplatePatcher, RemapIsAppliedBeforePatch) {
    const auto& [known, fallback] = chat_template_fallback_map[0];
    TokenizerImpl impl;
    impl.set_chat_template_patcher(append_marker);

    impl.set_chat_template(known);
    EXPECT_EQ(impl.get_original_chat_template(), known);
    EXPECT_EQ(impl.get_chat_template(), fallback + "|patched");

    TokenizerImpl late_impl;
    late_impl.set_chat_template(known);
    late_impl.set_chat_template_patcher(append_marker);
    EXPECT_EQ(late_impl.get_chat_template(), fallback + "|patched");
}

TEST(TokenizerChatTemplatePatcher, ApplyChatTemplateUsesPatchedTemplate) {
    TokenizerImpl impl;
    impl.set_chat_template_patcher(patch_raw);
    impl.set_chat_template("RAW");
    const ChatHistory history({{{"role", "user"}, {"content", "hi"}}});

    EXPECT_EQ(impl.apply_chat_template(history, false, {}, std::nullopt, std::nullopt, {}), "hi");
    impl.set_chat_template("unused {{ messages[0]['content'] }}");
    EXPECT_EQ(impl.apply_chat_template(history, false, "RAW", std::nullopt, std::nullopt, {}), "hi");
    EXPECT_EQ(impl.get_chat_template(), "unused {{ messages[0]['content'] }}");
}

TEST(TokenizerChatTemplatePatcher, NoPatcherKeepsTemplateUnchanged) {
    TokenizerImpl impl;
    impl.set_chat_template("RAW");

    EXPECT_EQ(impl.get_original_chat_template(), "RAW");
    EXPECT_EQ(impl.get_chat_template(), "RAW");
}

TEST(TokenizerChatTemplatePatcher, QwenPreservesRenderedUndefinedLiterals) {
    const ChatHistory history({{{"role", "user"}, {"content", "hi"}}});
    for (const auto* model_type : {"qwen3_5", "qwen4"}) {
        SCOPED_TRACE(model_type);
        TokenizerImpl impl;
        impl.set_chat_template_patcher(ov::genai::utils::get_chat_template_patcher_for_model_type(model_type));
        impl.set_chat_template(R"(value is undefined|{{ "value is undefined" }}|)"
                               R"({% if value is undefined %}{{ 'value is undefined' }}{% endif %})");

        EXPECT_EQ(impl.apply_chat_template(history, false, {}, std::nullopt, std::nullopt, {}),
                  "value is undefined|value is undefined|value is undefined");
    }
}

TEST(TokenizerChatTemplatePatcher, QwenSkipsCommentsRawBlocksAndEscapedStrings) {
    const std::string literals = R"({# {{ value is undefined }} #}{%- raw -%}{{ value is undefined }}{% endraw %})";
    const std::string input = R"({%- set x = 'it\'s %} value is undefined' if item.value is undefined else '\\' -%}
{{- "quoted \" }} value is undefined" if a is undefined or b is undefined else x -}})";
    const std::string expected = R"({%- set x = 'it\'s %} value is undefined' if not item.value is defined else '\\' -%}
{{- "quoted \" }} value is undefined" if not a is defined or not b is defined else x -}})";

    EXPECT_EQ(ov::genai::utils::patch_chat_template_undefined_tests(literals + input), literals + expected);
}

TEST_P(ModelTypePatcherTableTest, ResolvesExpectedPatcher) {
    const auto& tc = GetParam();
    EXPECT_EQ(ov::genai::utils::get_chat_template_patcher_for_model_type(tc.model_type), tc.expected_patcher);
}

INSTANTIATE_TEST_SUITE_P(
    AllModelTypes,
    ModelTypePatcherTableTest,
    ::testing::Values(
        ModelTypeLookupCase{"gemma4", ov::genai::utils::patch_chat_template_multiline_strings},
        ModelTypeLookupCase{"gemma4_text", ov::genai::utils::patch_chat_template_multiline_strings},
        ModelTypeLookupCase{"gemma4_unified", ov::genai::utils::patch_chat_template_multiline_strings},
        ModelTypeLookupCase{"gemma4_unified_text", ov::genai::utils::patch_chat_template_multiline_strings},
        ModelTypeLookupCase{"qwen3_5", ov::genai::utils::patch_chat_template_undefined_tests},
        ModelTypeLookupCase{"qwen3_5_text", ov::genai::utils::patch_chat_template_undefined_tests},
        ModelTypeLookupCase{"qwen3_5_moe", ov::genai::utils::patch_chat_template_undefined_tests},
        ModelTypeLookupCase{"qwen3_5_moe_text", ov::genai::utils::patch_chat_template_undefined_tests},
        ModelTypeLookupCase{"qwen4", ov::genai::utils::patch_qwen4_chat_template},
        ModelTypeLookupCase{"qwen4_text", ov::genai::utils::patch_qwen4_chat_template},
        ModelTypeLookupCase{"qwen4_exp", ov::genai::utils::patch_qwen4_chat_template},
        ModelTypeLookupCase{"qwen4_exp_text", ov::genai::utils::patch_qwen4_chat_template},
        ModelTypeLookupCase{"qwen4_moe", ov::genai::utils::patch_qwen4_chat_template},
        ModelTypeLookupCase{"qwen4_moe_text", ov::genai::utils::patch_qwen4_chat_template},
        // Gemma 3 `| trim` removal is VLM-only (#3867) and must not be registered for LLM/general model_type lookup.
        ModelTypeLookupCase{"gemma3", nullptr},
        ModelTypeLookupCase{"gemma3_text", nullptr},
        ModelTypeLookupCase{"qwen3", nullptr},
        ModelTypeLookupCase{"llama", nullptr},
        ModelTypeLookupCase{"", nullptr}),
    [](const ::testing::TestParamInfo<ModelTypeLookupCase>& info) {
        return info.param.model_type[0] != '\0' ? std::string(info.param.model_type) : std::string("empty");
    });

TEST_P(DirectoryTokenizerPatcherTest, AppliesPatcherFromConfigJson) {
    const auto& tc = GetParam();
    const ChatHistory history({{{"role", "user"}, {"content", "A"}}});

    ScopedTempDir tok_dir;
    tok_dir.write_file("chat_template.jinja", tc.chat_template);
    if (!tc.apply_post_construction) {
        tok_dir.write_file("config.json", tc.config_json);
    }

    ov::genai::Tokenizer tok(tok_dir.path());
    if (tc.apply_post_construction) {
        ScopedTempDir cfg_dir;
        cfg_dir.write_file("config.json", tc.config_json);
        ov::genai::utils::apply_chat_template_patcher_from_config_dir(tok, cfg_dir.path());
    }

    EXPECT_EQ(tok.apply_chat_template(history, false), tc.expected_rendered);
    EXPECT_EQ(tok.get_original_chat_template(), tc.chat_template);
}

INSTANTIATE_TEST_SUITE_P(
    AllConfigVariants,
    DirectoryTokenizerPatcherTest,
    ::testing::Values(
        DirectoryPatcherCase{"Gemma4TopLevel", R"({"model_type": "gemma4_text"})", kGemma4MultilineTemplate, "first second", false},
        DirectoryPatcherCase{"Qwen35TopLevel", R"({"model_type": "qwen3_5_text"})", kQwen35UndefinedTemplate, "default", false},
        DirectoryPatcherCase{"Qwen4TopLevel", R"({"model_type": "qwen4_exp_text"})", kQwen4CombinedTemplate, "default:AB1B2", false},
        DirectoryPatcherCase{"NestedTextConfigPostConstruction",
                             R"({"text_config": {"model_type": "gemma4_text"}})",
                             kGemma4MultilineTemplate,
                             "first second",
                             true}),
    [](const ::testing::TestParamInfo<DirectoryPatcherCase>& info) { return info.param.name; });
