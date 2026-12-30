// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "image_generation/schedulers/types.hpp"
#include "image_generation/schedulers/ischeduler.hpp"

namespace ov {
namespace genai {

/// @brief Port of diffusers' UniPCMultistepScheduler (https://arxiv.org/abs/2302.04867) for flow-matching models
/// such as Wan. Only the flow sigmas schedule (`use_flow_sigmas=true`) is supported.
class UniPCMultistepScheduler : public IScheduler {
public:
    struct Config {
        int32_t num_train_timesteps = 1000;
        size_t solver_order = 2;
        std::string prediction_type = "epsilon";
        bool predict_x0 = true;
        std::string solver_type = "bh2";
        bool lower_order_final = true;
        std::vector<int64_t> disable_corrector;
        bool use_flow_sigmas = false;
        float flow_shift = 1.0f;
        FinalSigmaType final_sigmas_type = FinalSigmaType::ZERO;
        bool thresholding = false;
        bool use_dynamic_shifting = false;
        bool use_karras_sigmas = false;
        bool use_exponential_sigmas = false;
        bool use_beta_sigmas = false;
        std::optional<float> shift_terminal;

        Config() = default;
        explicit Config(const std::filesystem::path& scheduler_config_path);
    };

    explicit UniPCMultistepScheduler(const std::filesystem::path& scheduler_config_path);
    explicit UniPCMultistepScheduler(const Config& scheduler_config);

    void set_timesteps(size_t num_inference_steps, float strength) override;

    std::vector<std::int64_t> get_timesteps() const override;

    std::vector<float> get_float_timesteps() override;

    float get_init_noise_sigma() const override;

    void scale_model_input(ov::Tensor sample, size_t inference_step) override;

    std::map<std::string, ov::Tensor> step(ov::Tensor noise_pred,
                                           ov::Tensor latents,
                                           size_t inference_step,
                                           std::shared_ptr<Generator> generator) override;

    void add_noise(ov::Tensor init_latent, ov::Tensor noise, int64_t latent_timestep) const override;

    void set_begin_index(size_t begin_index) override;

private:
    Config m_config;

    std::vector<float> m_sigmas;
    std::vector<int64_t> m_timesteps;

    // The last `solver_order` converted model outputs (data predictions), oldest first
    std::vector<std::vector<float>> m_model_outputs;
    std::vector<float> m_last_sample;
    size_t m_lower_order_nums = 0;
    size_t m_this_order = 0;
    size_t m_step_index = 0;
    size_t m_begin_index = 0;

    // (alpha_t, sigma_t) for a flow sigma
    static std::pair<float, float> sigma_to_alpha_sigma_t(float sigma);
    float lambda(size_t sigma_index) const;
    std::vector<float> convert_model_output(const float* model_output, const float* sample, size_t size) const;
    // Coefficients (h_phi_1, B_h, b) of the UniPC update for the given order and step size
    void compute_coefficients(float h, size_t order, float& h_phi_1, float& B_h, std::vector<float>& b) const;
    void multistep_uni_p_bh_update(const float* sample, float* prev_sample, size_t size, size_t order) const;
    void multistep_uni_c_bh_update(const std::vector<float>& this_model_output,
                                   float* sample,
                                   size_t size,
                                   size_t order) const;
};

}  // namespace genai
}  // namespace ov
