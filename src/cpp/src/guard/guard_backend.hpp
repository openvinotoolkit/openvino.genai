// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openvino/genai/chat_history.hpp"
#include "openvino/genai/guard/guard.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai {

inline bool labels_equal(const std::string& a, const std::string& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](unsigned char x, unsigned char y) {
        return std::tolower(x) == std::tolower(y);
    });
}

inline bool contains_label(const std::vector<std::string>& labels, const std::string& label) {
    return std::any_of(labels.begin(), labels.end(), [&label](const std::string& other) {
        return labels_equal(other, label);
    });
}

/// Moderation strategy behind a Guard, one per guard model family.
class GuardBackend {
public:
    GuardBackend(const std::string& device, const Tokenizer& tokenizer = {})
        : m_device(device),
          m_tokenizer(tokenizer) {}

    virtual ~GuardBackend() = default;

    /// Whether the backend classifies the token ids of the guarded model as they are generated.
    virtual bool is_token_level() const = 0;

    /// Whether the backend can be fed only the tokens added since the previous call.
    virtual bool is_incremental() const {
        return false;
    }

    virtual std::vector<std::string> get_labels() const = 0;

    virtual std::vector<std::string> get_default_blocking_labels() const = 0;

    /// Moderates one conversation per batch entry, returning one verdict each.
    virtual std::vector<GuardVerdict> moderate_conversations(const std::vector<ChatHistory>& conversations,
                                                             GuardScope scope,
                                                             const std::vector<std::string>& blocking_labels) = 0;

    /// Forgets the conversation moderated so far.
    virtual void reset() {}

    /// Checks that this guard model can moderate the generations of a model using target_tokenizer.
    virtual void validate_target(const Tokenizer& target_tokenizer) const {}

    /// Moderates raw token ids of the guarded model, returning per-token verdicts.
    virtual std::vector<std::vector<GuardVerdict>> moderate_token_ids(const ov::Tensor& token_ids,
                                                                      GuardScope scope,
                                                                      const std::vector<std::string>& blocking_labels,
                                                                      const std::optional<ov::Tensor>& attention_mask,
                                                                      size_t token_offset) {
        OPENVINO_THROW("This guard model moderates text and cannot classify the token ids of another model.");
    }

    /// Turns a conversation into the token ids a token-level backend reads.
    virtual std::vector<int64_t> encode_conversation(const ChatHistory& conversation, GuardScope scope) {
        OPENVINO_THROW("This guard model moderates text and cannot classify the token ids of another model.");
    }

    const std::string& get_device() const {
        return m_device;
    }

    const Tokenizer& get_tokenizer() const {
        return m_tokenizer;
    }

    // The guard model keeps the moderated conversation in its state, so it serves one moderation at a time.
    class Busy {
    public:
        explicit Busy(GuardBackend& backend) : m_flag(backend.m_busy) {
            OPENVINO_ASSERT(!m_flag.exchange(true),
                            "This Guard is already moderating another generation. Use one Guard per concurrent "
                            "generation.");
        }
        ~Busy() {
            m_flag = false;
        }
        Busy(const Busy&) = delete;
        Busy& operator=(const Busy&) = delete;

    private:
        std::atomic<bool>& m_flag;
    };

protected:
    std::string m_device;
    Tokenizer m_tokenizer;

private:
    std::atomic<bool> m_busy{false};
};

/// Returns nullptr if models_path does not hold a known token classifier guard architecture.
std::shared_ptr<GuardBackend> make_token_classifier_guard(const std::filesystem::path& models_path,
                                                          const std::string& device,
                                                          const ov::AnyMap& properties);

std::shared_ptr<GuardBackend> make_generative_guard(const std::filesystem::path& models_path,
                                                    const std::string& device,
                                                    const Guard::Config& config,
                                                    const ov::AnyMap& properties);

template <typename Results>
using GuardedGenerate = std::function<Results(const GenerationConfig&, const StreamerVariant&)>;

/**
 * Runs generate under the moderation of config.guard. generate receives config without the guard and the streamer
 * the generation has to use. Generations that can be streamed (batch size 1, greedy or multinomial decoding, one
 * return sequence) are moderated as they unfold, the others once they are complete.
 */
DecodedResults generate_with_guard(const StringInputs& inputs,
                                   const GenerationConfig& config,
                                   const StreamerVariant& streamer,
                                   Tokenizer tokenizer,
                                   const GuardedGenerate<DecodedResults>& generate);

DecodedResults generate_with_guard(const ChatHistory& history,
                                   const GenerationConfig& config,
                                   const StreamerVariant& streamer,
                                   Tokenizer tokenizer,
                                   const GuardedGenerate<DecodedResults>& generate);

EncodedResults generate_with_guard(const EncodedInputs& inputs,
                                   const GenerationConfig& config,
                                   const StreamerVariant& streamer,
                                   Tokenizer tokenizer,
                                   const GuardedGenerate<EncodedResults>& generate);

}  // namespace ov::genai
