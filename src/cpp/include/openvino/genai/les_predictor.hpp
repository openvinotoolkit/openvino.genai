// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <utility>

#include "openvino/runtime/properties.hpp"
#include "openvino/genai/visibility.hpp"

namespace ov {
namespace genai {

class LESPredictorImpl;

/**
 * @brief Expert predictor for lookahead expert scheduling (LES) of Mixture-of-Experts models with MoE offloading.
 *
 * For each MoE layer, a small head predicts which routed experts the layer will use for the current token before the
 * layer runs, so the GPU plugin can start uploading offloaded experts (OFFLOAD_RATIO > 0) early. A head scores every
 * expert as
 *
 *     sigmoid(weight * cur + previous_weight * prev) + selection_bias
 *
 * where cur is the router input of the previous MoE layer for the current token and prev is the router input of this
 * layer for the previous token, and picks as many top-scoring experts as the model router selects. The predictions
 * only guide the prefetch: the model still selects experts with its own router, so the results do not change.
 *
 * The predictor is read from a safetensors file with the tensors
 * `expert_predictors.<N>.{weight, previous_weight, selection_bias, input_mode_code}`, N is the 1-based decoder layer.
 */
class OPENVINO_GENAI_EXPORTS LESPredictor {
public:
    LESPredictor() = default;

    /**
     * @param path Path to the predictor file in safetensors format.
     */
    explicit LESPredictor(const std::filesystem::path& path);

    explicit operator bool() const {
        return static_cast<bool>(m_pimpl);
    }

    const std::shared_ptr<LESPredictorImpl>& get_impl() const {
        return m_pimpl;
    }

private:
    std::shared_ptr<LESPredictorImpl> m_pimpl;
};

/**
 * @brief Pipeline property that attaches a LES predictor to the language model, given as a LESPredictor or as the
 * path to the predictor file:
 *     ov::genai::LLMPipeline pipe(models_path, "GPU", ov::genai::les_predictor(ov::genai::LESPredictor(path)));
 *     ov::genai::LLMPipeline pipe(models_path, "GPU", ov::genai::les_predictor(path));
 * In an ov::AnyMap (e.g. from Python or a JSON config), the value can also be a std::string or std::filesystem::path.
 * Supported by LLMPipeline with the stateful (SDPA) and the continuous batching (PA) backends. The predictor does not
 * change the results, so devices without LES support (e.g. CPU, NPU) ignore it and log a warning.
 */
class LESPredictorProperty : public ov::Property<LESPredictor> {
public:
    inline constexpr static const char* name() {
        return "les_predictor";
    }

    constexpr LESPredictorProperty() : ov::Property<LESPredictor>(name()) {}

    inline std::pair<std::string, ov::Any> operator()(const LESPredictor& predictor) const {
        return ov::Property<LESPredictor>::operator()(predictor);
    }

    // Reads the predictor file.
    inline std::pair<std::string, ov::Any> operator()(const std::filesystem::path& path) const {
        return operator()(LESPredictor(path));
    }
};

static constexpr LESPredictorProperty les_predictor;

}  // namespace genai
}  // namespace ov
