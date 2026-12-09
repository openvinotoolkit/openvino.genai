// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <string_view>
#include "sequence_group.hpp"

namespace ov {
namespace genai {

std::mutex Sequence::m_counter_mutex;

size_t Sequence::_make_hash(size_t content_length, size_t block_size) {
    OPENVINO_ASSERT(content_length > 0, "Hash computation requires positive content length");
    OPENVINO_ASSERT(block_size > 0, "Hash computation requires positive block size");
    auto& prefix_hashes = m_prefix_hashes.at(block_size);
    auto sequence_group = get_sequence_group_ptr();
    size_t block_start_idx = content_length - (content_length % block_size);
    if (block_start_idx == content_length) {
        block_start_idx -= block_size;
    }

    // hash of current block depends on prefix hashes
    std::vector<int64_t> content;
    size_t filled_blocks_count = block_start_idx / block_size;
    OPENVINO_ASSERT(filled_blocks_count <= prefix_hashes.size());
    if (filled_blocks_count > 0) {
        content.emplace_back(prefix_hashes[filled_blocks_count - 1]);
    }

    // get tokens corresponding to current block
    if (sequence_group->get_sequence_group_type() == SequenceGroupType::TOKENS) {
        const auto& prompt_ids = sequence_group->get_prompt_ids();
        OPENVINO_ASSERT(content_length <= prompt_ids.size() + m_generated_ids.size());
        if (block_start_idx < prompt_ids.size()) {
            content.insert(content.end(), prompt_ids.begin() + block_start_idx, prompt_ids.begin() + std::min(prompt_ids.size(), content_length));
        }
        if (content_length > prompt_ids.size()) {
            size_t start = block_start_idx < prompt_ids.size() ? 0 : block_start_idx - prompt_ids.size();
            // Use parentheses around (content_length - prompt_ids.size()) to suppress MSVC debug assert: "cannot seek vector iterator after end"
            content.insert(content.end(), m_generated_ids.begin() + start, m_generated_ids.begin() + (content_length - prompt_ids.size()));
        }
    }
    else if (sequence_group->get_sequence_group_type() == SequenceGroupType::EMBEDDINGS) {
        const size_t prompt_len = sequence_group->get_prompt_len();
        const size_t hidden_size = sequence_group->get_hidden_size();
        if (content_length > prompt_len) {
            const size_t required_gen_embeds = content_length - prompt_len;
            if (m_generated_ids_embeds.size() < required_gen_embeds && sequence_group->has_lazy_embedder()) {
                OPENVINO_ASSERT(required_gen_embeds <= m_generated_ids.size(),
                                "Cannot hash beyond generated token count");
                sequence_group->materialize_generated_embeds(m_generated_ids,
                                                             m_generated_ids_embeds,
                                                             required_gen_embeds);
            }
        }
        const auto& generated_embeds = m_generated_ids_embeds;
        OPENVINO_ASSERT(content_length <= prompt_len + generated_embeds.size());

        // get inputs embeddings
        if (block_start_idx < prompt_len) {
            const bool has_full_prompt = sequence_group->has_input_embeds_data();
            const float* prompt_data = has_full_prompt ? sequence_group->get_input_embeds_data() : nullptr;
            for (size_t idx = block_start_idx; idx < std::min(prompt_len, content_length); idx++) {
                if (m_prefix_publication_limit != std::numeric_limits<size_t>::max()) {
                    const auto& prompt_ids = sequence_group->get_prompt_ids();
                    OPENVINO_ASSERT(prompt_ids.size() == prompt_len,
                                    "Prompt-only embedding prefix caching requires one token ID per embedding");
                    content.push_back(prompt_ids[idx]);
                }
                if (has_full_prompt) {
                    auto embed = _reduce_embedding(prompt_data + idx * hidden_size, hidden_size);
                    content.insert(content.end(), embed.begin(), embed.end());
                } else {
                    const auto& digest = sequence_group->get_tail_prompt_embed_digest(idx);
                    content.insert(content.end(), digest.begin(), digest.end());
                }
            }
        }

        // get generated ids embeddings
        if (content_length > prompt_len) {
            size_t start = block_start_idx < prompt_len ? 0 : block_start_idx - prompt_len;
            for (size_t idx = start; idx < content_length - prompt_len; idx++) {
                auto embed = _reduce_embedding(generated_embeds[idx]);
                content.insert(content.end(), embed.begin(), embed.end());
            }
        }
    }
    else {
        OPENVINO_THROW("Hash calculation is not supported for this sequence type.");
    }
    const char* data = reinterpret_cast<const char*>(content.data());
    std::size_t size = content.size() * sizeof(content[0]);
    return std::hash<std::string_view>{}(std::string_view(data, size));
}

std::vector<int64_t> Sequence::_reduce_embedding(const float* embedding, size_t embedding_size) {
    size_t res_size = std::min(static_cast<size_t>(std::ceil(float(embedding_size) / m_embeddings_hash_calculation_stride)),
                               m_embeddings_hash_max_num_values);
    std::vector<int64_t> res(res_size, 0);
    for (size_t i = 0, idx = 0; idx < res_size; i += m_embeddings_hash_calculation_stride, idx++) {
        std::memcpy(&(res[idx]), &(embedding[i]), sizeof(embedding[i]));
    }
    return res;
}

std::vector<int64_t> Sequence::_reduce_embedding(const std::vector<float>& embedding) {
    return _reduce_embedding(embedding.data(), embedding.size());
}

size_t Sequence::get_prefix_identity_length() const {
    const auto sequence_group = get_sequence_group_ptr();
    if (sequence_group->get_sequence_group_type() == SequenceGroupType::EMBEDDINGS &&
        sequence_group->has_lazy_embedder()) {
        return sequence_group->get_prompt_len() + m_generated_ids.size();
    }
    return sequence_group->get_prompt_len() + (sequence_group->get_sequence_group_type() == SequenceGroupType::TOKENS
                                                   ? m_generated_ids.size()
                                                   : m_generated_ids_embeds.size());
}

void Sequence::truncate_prefix_hashes() {
    if (m_prefix_hashes.empty()) {
        return;
    }
    const size_t identity_length = get_prefix_identity_length();
    for (auto& [block_size, prefix_hashes] : m_prefix_hashes) {
        prefix_hashes.resize(std::min(prefix_hashes.size(), identity_length / block_size));
    }
}

// Each KV block can be uniquely identified by 
// the tokens within the block and the tokens in the prefix before the block.
// hash(prefix tokens + block tokens) <--> KV Block
size_t Sequence::get_hash(size_t content_length, size_t block_size) {

    if (m_prefix_hash_provider) {
        OPENVINO_ASSERT(content_length > 0 && block_size > 0 && content_length <= m_prefix_publication_limit,
                        "Prefix identity is outside the configured publication range");
        return m_prefix_hash_provider(content_length, block_size);
    }
    auto sequence_group = get_sequence_group_ptr();
    OPENVINO_ASSERT(sequence_group, "Hash computation requires setting of sequence_group ptr.");
    OPENVINO_ASSERT(content_length > 0, "Hash computation requires positive content length");
    OPENVINO_ASSERT(block_size > 0, "Hash computation requires positive block size");
    auto& prefix_hashes = m_prefix_hashes[block_size];
    size_t cur_content = block_size * (prefix_hashes.size() + 1);
    while (cur_content <= content_length)
    {
        prefix_hashes.push_back(_make_hash(cur_content, block_size));
        cur_content += block_size;
    }
    if (content_length % block_size == 0) {
        return prefix_hashes[content_length / block_size - 1];
    }
    
    return _make_hash(content_length, block_size);
}

size_t Sequence::get_hash(size_t block_size) {
    auto sequence_group = get_sequence_group_ptr();
    OPENVINO_ASSERT(sequence_group, "Hash computation requires setting of sequence_group ptr.");
    return get_hash(sequence_group->get_context_len(), block_size);
}
}  // namespace genai
}  // namespace ov
