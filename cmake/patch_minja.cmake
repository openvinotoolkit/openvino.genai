# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Replaces ORIGINAL with PATCHED in FILE_PATH. Does nothing if the file is already patched, because
# FetchContent keeps the sources between configurations.
function(ov_genai_patch_minja_file FILE_PATH ORIGINAL PATCHED)
    file(READ "${FILE_PATH}" content)
    string(FIND "${content}" "${PATCHED}" patched_pos)
    if(NOT patched_pos EQUAL -1)
        return()
    endif()
    string(FIND "${content}" "${ORIGINAL}" original_pos)
    if(original_pos EQUAL -1)
        message(FATAL_ERROR "Can't patch ${FILE_PATH}. Update cmake/patch_minja.cmake for the new minja version.")
    endif()
    string(REPLACE "${ORIGINAL}" "${PATCHED}" content "${content}")
    file(WRITE "${FILE_PATH}" "${content}")
endfunction()

# LFM2 chat templates need both changes. Without them minja decides that the template doesn't support
# tool calls and renders tool calls and tool responses as generic JSON.
function(ov_genai_patch_minja MINJA_SOURCE_DIR)
    # Add the replace filter. minja only has the str.replace() method.
    set(trim_filter [=[  globals.set("trim", simple_function("trim", { "text" }]=])
    set(replace_filter [=[  globals.set("replace", simple_function("replace", { "value", "old", "new", "count" }, [](const std::shared_ptr<Context> &, Value & args) {
    auto text = args.at("value").to_str();
    const auto before = args.at("old").to_str();
    const auto after = args.at("new").to_str();
    const bool has_count = args.contains("count") && !args.at("count").is_null();
    auto count = has_count ? args.at("count").get<int64_t>() : -1;
    if (before.empty()) throw std::runtime_error("replace filter: empty substring is not supported");
    for (size_t pos = 0; count != 0 && (pos = text.find(before, pos)) != std::string::npos; --count) {
      text.replace(pos, before.length(), after);
      pos += after.length();
    }
    return Value(text);
  }));
]=])
    ov_genai_patch_minja_file("${MINJA_SOURCE_DIR}/include/minja/minja.hpp"
                              "${trim_filter}" "${replace_filter}${trim_filter}")

    # Recognize tool calls with Python-style arguments: get_weather(city='Paris').
    set(json_arguments [=[contains(out, "'argument_needle':");]=])
    set(python_arguments [=[contains(out, "'argument_needle':") || contains(out, "argument_needle=");]=])
    ov_genai_patch_minja_file("${MINJA_SOURCE_DIR}/include/minja/chat-template.hpp"
                              "${json_arguments}" "${python_arguments}")
endfunction()
