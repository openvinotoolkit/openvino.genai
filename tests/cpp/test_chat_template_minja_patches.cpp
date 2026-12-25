// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <string>

#include "gtest/gtest.h"
#include "utils.hpp"

using ov::genai::utils::patch_chat_template_replace_filters;
using ov::genai::utils::patch_chat_template_sameas_tests;

TEST(ChatTemplateSameasTests, RewritesBooleanArguments) {
    EXPECT_EQ(patch_chat_template_sameas_tests("{% if a.b is sameas false %}"), "{% if (a.b == false) %}");
    EXPECT_EQ(patch_chat_template_sameas_tests("{% if d is not sameas true %}"), "{% if (d != true) %}");
    // A following filter applies to the test result, as in Jinja.
    EXPECT_EQ(patch_chat_template_sameas_tests("{{ x is sameas false | string }}"), "{{ (x == false) | string }}");
}

TEST(ChatTemplateSameasTests, KeepsNoneArgument) {
    // minja "is none" is also true for an undefined variable, Jinja "sameas none" is not.
    const std::string chat_template = "{{ 'y' if d is sameas none }}";
    EXPECT_EQ(patch_chat_template_sameas_tests(chat_template), chat_template);
}

TEST(ChatTemplateSameasTests, KeepsTextOutsideCodeAndOtherTests) {
    const std::string chat_template =
        "d is sameas false {{ 'd is sameas false' }}{# d is sameas false #}{% if d is defined %}";
    EXPECT_EQ(patch_chat_template_sameas_tests(chat_template), chat_template);
}

TEST(ChatTemplateSameasTests, NestedDictDoesNotEndTag) {
    EXPECT_EQ(patch_chat_template_sameas_tests("{{ {'a': {'b': 1}} if d is sameas false else 'fallback' }}"),
              "{{ {'a': {'b': 1}} if (d == false) else 'fallback' }}");
}

TEST(ChatTemplateReplaceFilters, RewritesFilterChainToMethodCalls) {
    EXPECT_EQ(patch_chat_template_replace_filters("{{ v | string | replace('a', 'b') }}"),
              "{{ (v | string).replace('a', 'b') }}");
    EXPECT_EQ(patch_chat_template_replace_filters(
                  "{{- value | string\n    | replace('<|', '< |')\n    | replace('\\n', ' ') -}}"),
              "{{- (value | string).replace('<|', '< |').replace('\\n', ' ') -}}");
    EXPECT_EQ(patch_chat_template_replace_filters("{%- set x = f(m['c']) | replace('a', 'b') | upper -%}"),
              "{%- set x = (f(m['c']) | string).replace('a', 'b') | upper -%}");
}

TEST(ChatTemplateReplaceFilters, ConvertsOperandToString) {
    EXPECT_EQ(patch_chat_template_replace_filters("{{ 123 | replace('2', 'x') }}"),
              "{{ (123 | string).replace('2', 'x') }}");
}

TEST(ChatTemplateReplaceFilters, WrapsSubscriptedOperand) {
    EXPECT_EQ(patch_chat_template_replace_filters("{{ messages[0]['content'] | string | replace('a', 'b') }}"),
              "{{ (messages[0]['content'] | string).replace('a', 'b') }}");
}

TEST(ChatTemplateReplaceFilters, KeepsPartialChain) {
    // "f(y)" is a filter with arguments, so the operand of "replace" is "x | f(y)", which is not rewritten.
    const std::string chat_template = "{{ x | f(y) | replace('a', 'b') }}";
    EXPECT_EQ(patch_chat_template_replace_filters(chat_template), chat_template);
}

TEST(ChatTemplateReplaceFilters, KeepsStringLiteralsAndTextOutsideCode) {
    EXPECT_EQ(patch_chat_template_replace_filters(
                  "v | replace('a', 'b') {{ 'v | replace(1, 2)' ~ v | replace(\"}}\", '|') }}"),
              "v | replace('a', 'b') {{ 'v | replace(1, 2)' ~ (v | string).replace(\"}}\", '|') }}");
    const std::string chat_template = "{# v | replace('a', 'b') #}{{ v | trim }}";
    EXPECT_EQ(patch_chat_template_replace_filters(chat_template), chat_template);
}
