// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <string>

#include "gtest/gtest.h"
#include "utils.hpp"

using ov::genai::utils::patch_chat_template_replace_filters;
using ov::genai::utils::patch_chat_template_sameas_tests;

TEST(ChatTemplateSameasTests, RewritesBooleanAndNoneArguments) {
    EXPECT_EQ(patch_chat_template_sameas_tests("{% if a.b is sameas false %}"), "{% if a.b == false %}");
    EXPECT_EQ(patch_chat_template_sameas_tests("{% if d is not sameas true %}"), "{% if d != true %}");
    EXPECT_EQ(patch_chat_template_sameas_tests("{{ 'y' if d is sameas none }}"), "{{ 'y' if d is none }}");
    EXPECT_EQ(patch_chat_template_sameas_tests("{{ 'y' if d is not sameas None }}"), "{{ 'y' if d is not none }}");
}

TEST(ChatTemplateSameasTests, KeepsTextOutsideCodeAndOtherTests) {
    const std::string chat_template =
        "d is sameas false {{ 'd is sameas false' }}{# d is sameas false #}{% if d is defined %}";
    EXPECT_EQ(patch_chat_template_sameas_tests(chat_template), chat_template);
}

TEST(ChatTemplateReplaceFilters, RewritesFilterChainToMethodCalls) {
    EXPECT_EQ(patch_chat_template_replace_filters("{{ v | string | replace('a', 'b') }}"),
              "{{ (v | string).replace('a', 'b') }}");
    EXPECT_EQ(patch_chat_template_replace_filters(
                  "{{- value | string\n    | replace('<|', '< |')\n    | replace('\\n', ' ') -}}"),
              "{{- (value | string).replace('<|', '< |').replace('\\n', ' ') -}}");
    EXPECT_EQ(patch_chat_template_replace_filters("{%- set x = f(m['c']) | replace('a', 'b') | upper -%}"),
              "{%- set x = (f(m['c'])).replace('a', 'b') | upper -%}");
}

TEST(ChatTemplateReplaceFilters, KeepsStringLiteralsAndTextOutsideCode) {
    EXPECT_EQ(patch_chat_template_replace_filters(
                  "v | replace('a', 'b') {{ 'v | replace(1, 2)' ~ v | replace(\"}}\", '|') }}"),
              "v | replace('a', 'b') {{ 'v | replace(1, 2)' ~ (v).replace(\"}}\", '|') }}");
    const std::string chat_template = "{# v | replace('a', 'b') #}{{ v | trim }}";
    EXPECT_EQ(patch_chat_template_replace_filters(chat_template), chat_template);
}
