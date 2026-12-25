// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "image_generation/schedulers/unipc_multistep.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#include "image_generation/numpy_utils.hpp"
#include "utils.hpp"

namespace {

// Solves A x = b for a small dense system with Gaussian elimination and partial pivoting
std::vector<float> solve(std::vector<std::vector<float>> A, std::vector<float> b) {
    const size_t n = b.size();
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        for (size_t row = col + 1; row < n; ++row) {
            if (std::fabs(A[row][col]) > std::fabs(A[pivot][col]))
                pivot = row;
        }
        std::swap(A[col], A[pivot]);
        std::swap(b[col], b[pivot]);
        OPENVINO_ASSERT(A[col][col] != 0.0f, "UniPCMultistepScheduler: singular coefficient matrix");
        for (size_t row = col + 1; row < n; ++row) {
            const float factor = A[row][col] / A[col][col];
            for (size_t k = col; k < n; ++k)
                A[row][k] -= factor * A[col][k];
            b[row] -= factor * b[col];
        }
    }
    std::vector<float> x(n);
    for (size_t i = n; i-- > 0;) {
        float acc = b[i];
        for (size_t k = i + 1; k < n; ++k)
            acc -= A[i][k] * x[k];
        x[i] = acc / A[i][i];
    }
    return x;
}

}  // namespace

namespace ov {
namespace genai {

UniPCMultistepScheduler::Config::Config(const std::filesystem::path& scheduler_config_path) {
    std::ifstream file(scheduler_config_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", scheduler_config_path);

    nlohmann::json data = nlohmann::json::parse(file);
    using utils::read_json_param;

    read_json_param(data, "num_train_timesteps", num_train_timesteps);
    read_json_param(data, "solver_order", solver_order);
    read_json_param(data, "prediction_type", prediction_type);
    read_json_param(data, "predict_x0", predict_x0);
    read_json_param(data, "solver_type", solver_type);
    read_json_param(data, "lower_order_final", lower_order_final);
    read_json_param(data, "disable_corrector", disable_corrector);
    read_json_param(data, "use_flow_sigmas", use_flow_sigmas);
    read_json_param(data, "flow_shift", flow_shift);
    read_json_param(data, "final_sigmas_type", final_sigmas_type);
    read_json_param(data, "thresholding", thresholding);
    read_json_param(data, "use_dynamic_shifting", use_dynamic_shifting);
    read_json_param(data, "use_karras_sigmas", use_karras_sigmas);
    read_json_param(data, "use_exponential_sigmas", use_exponential_sigmas);
    read_json_param(data, "use_beta_sigmas", use_beta_sigmas);
    read_json_param(data, "shift_terminal", shift_terminal);

    // diffusers maps the DPM-Solver solver types to "bh2"
    if (solver_type == "midpoint" || solver_type == "heun" || solver_type == "logrho") {
        solver_type = "bh2";
    }
}

UniPCMultistepScheduler::UniPCMultistepScheduler(const std::filesystem::path& scheduler_config_path)
    : UniPCMultistepScheduler(Config(scheduler_config_path)) {}

UniPCMultistepScheduler::UniPCMultistepScheduler(const Config& scheduler_config) : m_config(scheduler_config) {
    OPENVINO_ASSERT(m_config.use_flow_sigmas,
                    "UniPCMultistepScheduler supports only the flow sigmas schedule ('use_flow_sigmas': true)");
    OPENVINO_ASSERT(!m_config.use_karras_sigmas && !m_config.use_exponential_sigmas && !m_config.use_beta_sigmas,
                    "UniPCMultistepScheduler does not support Karras, exponential or beta sigmas");
    OPENVINO_ASSERT(!m_config.use_dynamic_shifting, "UniPCMultistepScheduler does not support 'use_dynamic_shifting'");
    OPENVINO_ASSERT(!m_config.shift_terminal.has_value(), "UniPCMultistepScheduler does not support 'shift_terminal'");
    OPENVINO_ASSERT(!m_config.thresholding, "UniPCMultistepScheduler does not support 'thresholding'");
    OPENVINO_ASSERT(m_config.solver_type == "bh1" || m_config.solver_type == "bh2",
                    "UniPCMultistepScheduler: unsupported solver_type '", m_config.solver_type, "'");
    OPENVINO_ASSERT(m_config.prediction_type == "flow_prediction" || m_config.prediction_type == "epsilon" ||
                        m_config.prediction_type == "sample" || m_config.prediction_type == "v_prediction",
                    "UniPCMultistepScheduler: unsupported prediction_type '", m_config.prediction_type, "'");
    OPENVINO_ASSERT(m_config.predict_x0 || m_config.prediction_type != "flow_prediction",
                    "UniPCMultistepScheduler: 'flow_prediction' requires 'predict_x0'");
    OPENVINO_ASSERT(m_config.solver_order > 0, "UniPCMultistepScheduler: 'solver_order' must be positive");
    OPENVINO_ASSERT(m_config.num_train_timesteps > 1,
                    "UniPCMultistepScheduler: 'num_train_timesteps' must be greater than 1, got ",
                    m_config.num_train_timesteps);
    OPENVINO_ASSERT(std::isfinite(m_config.flow_shift) && m_config.flow_shift > 0.0f,
                    "UniPCMultistepScheduler: 'flow_shift' must be a positive finite number, got ",
                    m_config.flow_shift);
    OPENVINO_ASSERT(
        m_config.final_sigmas_type != FinalSigmaType::ZERO || m_config.lower_order_final || m_config.solver_order == 1,
        "UniPCMultistepScheduler: 'lower_order_final' is false with 'solver_order' = ",
        m_config.solver_order,
        "; a zero final sigma requires 'lower_order_final': true or 'solver_order': 1");
}

void UniPCMultistepScheduler::set_timesteps(size_t num_inference_steps, float strength) {
    OPENVINO_ASSERT(num_inference_steps > 0, "UniPCMultistepScheduler: 'num_inference_steps' must be positive");
    OPENVINO_ASSERT(strength == 1.0f, "UniPCMultistepScheduler does not support 'strength' != 1");

    // sigmas = np.linspace(1, 1 / num_train_timesteps, num_inference_steps + 1)[:-1], in float64
    const double num_train_timesteps = static_cast<double>(m_config.num_train_timesteps);
    std::vector<double> sigmas = numpy_utils::linspace<double>(1.0, 1.0 / num_train_timesteps, num_inference_steps + 1, true);
    sigmas.pop_back();

    const double shift = static_cast<double>(m_config.flow_shift);
    for (double& sigma : sigmas) {
        sigma = shift * sigma / (1.0 + (shift - 1.0) * sigma);
    }
    constexpr double eps = 1e-6;
    if (std::fabs(sigmas[0] - 1.0) < eps) {
        sigmas[0] -= eps;
    }

    m_timesteps.clear();
    m_sigmas.clear();
    for (double sigma : sigmas) {
        // torch.from_numpy(sigmas * num_train_timesteps).to(torch.int64) truncates toward zero
        m_timesteps.push_back(static_cast<int64_t>(sigma * num_train_timesteps));
        m_sigmas.push_back(static_cast<float>(sigma));
    }
    m_sigmas.push_back(m_config.final_sigmas_type == FinalSigmaType::SIGMA_MIN ? static_cast<float>(sigmas.back())
                                                                                : 0.0f);

    m_model_outputs.assign(m_config.solver_order, {});
    m_last_sample.clear();
    m_lower_order_nums = 0;
    m_this_order = 0;
    m_step_index = 0;
    m_begin_index = 0;
}

std::vector<std::int64_t> UniPCMultistepScheduler::get_timesteps() const {
    return m_timesteps;
}

std::vector<float> UniPCMultistepScheduler::get_float_timesteps() {
    return std::vector<float>(m_timesteps.begin(), m_timesteps.end());
}

float UniPCMultistepScheduler::get_init_noise_sigma() const {
    return 1.0f;
}

void UniPCMultistepScheduler::scale_model_input(ov::Tensor sample, size_t inference_step) {
    return;
}

std::pair<float, float> UniPCMultistepScheduler::sigma_to_alpha_sigma_t(float sigma) {
    return {1.0f - sigma, sigma};
}

float UniPCMultistepScheduler::lambda(size_t sigma_index) const {
    const auto [alpha, sigma] = sigma_to_alpha_sigma_t(m_sigmas[sigma_index]);
    return std::log(alpha) - std::log(sigma);
}

std::vector<float> UniPCMultistepScheduler::convert_model_output(const float* model_output,
                                                                 const float* sample,
                                                                 size_t size) const {
    const float sigma = m_sigmas[m_step_index];
    const auto [alpha_t, sigma_t] = sigma_to_alpha_sigma_t(sigma);
    std::vector<float> converted(size);
    const std::string& type = m_config.prediction_type;
    if (m_config.predict_x0) {
        for (size_t i = 0; i < size; ++i) {
            if (type == "flow_prediction") {
                converted[i] = sample[i] - sigma * model_output[i];
            } else if (type == "epsilon") {
                converted[i] = (sample[i] - sigma_t * model_output[i]) / alpha_t;
            } else if (type == "sample") {
                converted[i] = model_output[i];
            } else {  // v_prediction
                converted[i] = alpha_t * sample[i] - sigma_t * model_output[i];
            }
        }
    } else {
        for (size_t i = 0; i < size; ++i) {
            if (type == "epsilon") {
                converted[i] = model_output[i];
            } else if (type == "sample") {
                converted[i] = (sample[i] - alpha_t * model_output[i]) / sigma_t;
            } else {  // v_prediction
                converted[i] = alpha_t * model_output[i] + sigma_t * sample[i];
            }
        }
    }
    return converted;
}

void UniPCMultistepScheduler::compute_coefficients(float h,
                                                   size_t order,
                                                   float& h_phi_1,
                                                   float& B_h,
                                                   std::vector<float>& b) const {
    const float hh = m_config.predict_x0 ? -h : h;
    h_phi_1 = std::expm1(hh);  // h * phi_1(h) = e^h - 1
    float h_phi_k = h_phi_1 / hh - 1.0f;
    B_h = m_config.solver_type == "bh1" ? hh : std::expm1(hh);

    b.clear();
    float factorial_i = 1.0f;
    for (size_t i = 1; i <= order; ++i) {
        b.push_back(h_phi_k * factorial_i / B_h);
        factorial_i *= static_cast<float>(i + 1);
        h_phi_k = h_phi_k / hh - 1.0f / factorial_i;
    }
}

void UniPCMultistepScheduler::multistep_uni_p_bh_update(const float* x,
                                                        float* x_t,
                                                        size_t size,
                                                        size_t order) const {
    const std::vector<float>& m0 = m_model_outputs.back();

    const auto [alpha_t, sigma_t] = sigma_to_alpha_sigma_t(m_sigmas[m_step_index + 1]);
    const auto [alpha_s0, sigma_s0] = sigma_to_alpha_sigma_t(m_sigmas[m_step_index]);
    const float lambda_s0 = lambda(m_step_index);
    const float h = (std::log(alpha_t) - std::log(sigma_t)) - lambda_s0;

    std::vector<float> rks;
    for (size_t i = 1; i < order; ++i) {
        rks.push_back((lambda(m_step_index - i) - lambda_s0) / h);
    }

    float h_phi_1, B_h;
    std::vector<float> b;
    compute_coefficients(h, order, h_phi_1, B_h, b);

    std::vector<float> rhos_p;
    if (order == 2) {
        rhos_p = {0.5f};
    } else if (order > 2) {
        // R[:-1, :-1] with R[i][k] = rks[k] ^ i
        std::vector<std::vector<float>> R(order - 1, std::vector<float>(order - 1));
        for (size_t i = 0; i < order - 1; ++i)
            for (size_t k = 0; k < order - 1; ++k)
                R[i][k] = std::pow(rks[k], static_cast<float>(i));
        rhos_p = solve(R, std::vector<float>(b.begin(), b.end() - 1));
    }

    const bool predict_x0 = m_config.predict_x0;
    const float x_coef = predict_x0 ? sigma_t / sigma_s0 : alpha_t / alpha_s0;
    const float m0_coef = predict_x0 ? alpha_t * h_phi_1 : alpha_t * sigma_s0 / alpha_s0 - sigma_t;
    const float res_coef = predict_x0 ? alpha_t * B_h : sigma_t * B_h;
    const size_t num_history = rhos_p.size();
    for (size_t j = 0; j < size; ++j) {
        const float x_t_ = x_coef * x[j] - m0_coef * m0[j];
        if (num_history == 0) {
            // diffusers adds a zero residual; skipping it avoids 0 * inf when the final sigma is zero
            x_t[j] = x_t_;
            continue;
        }
        float pred_res = 0.0f;
        for (size_t k = 0; k < num_history; ++k) {
            const std::vector<float>& mk = m_model_outputs[m_model_outputs.size() - 2 - k];
            pred_res += rhos_p[k] * ((mk[j] - m0[j]) / rks[k]);
        }
        x_t[j] = x_t_ - res_coef * pred_res;
    }
}

void UniPCMultistepScheduler::multistep_uni_c_bh_update(const std::vector<float>& model_t,
                                                        float* x_t,
                                                        size_t size,
                                                        size_t order) const {
    const std::vector<float>& m0 = m_model_outputs.back();
    const std::vector<float>& x = m_last_sample;

    const auto [alpha_t, sigma_t] = sigma_to_alpha_sigma_t(m_sigmas[m_step_index]);
    const auto [alpha_s0, sigma_s0] = sigma_to_alpha_sigma_t(m_sigmas[m_step_index - 1]);
    const float lambda_s0 = lambda(m_step_index - 1);
    const float h = lambda(m_step_index) - lambda_s0;

    std::vector<float> rks;
    for (size_t i = 1; i < order; ++i) {
        rks.push_back((lambda(m_step_index - (i + 1)) - lambda_s0) / h);
    }

    float h_phi_1, B_h;
    std::vector<float> b;
    compute_coefficients(h, order, h_phi_1, B_h, b);

    std::vector<float> rhos_c;
    if (order == 1) {
        rhos_c = {0.5f};
    } else {
        // R[i][k] = rks_full[k] ^ i, rks_full = rks + [1]
        std::vector<float> rks_full = rks;
        rks_full.push_back(1.0f);
        std::vector<std::vector<float>> R(order, std::vector<float>(order));
        for (size_t i = 0; i < order; ++i)
            for (size_t k = 0; k < order; ++k)
                R[i][k] = std::pow(rks_full[k], static_cast<float>(i));
        rhos_c = solve(R, b);
    }

    const bool predict_x0 = m_config.predict_x0;
    const float x_coef = predict_x0 ? sigma_t / sigma_s0 : alpha_t / alpha_s0;
    const float m0_coef = predict_x0 ? alpha_t * h_phi_1 : alpha_t * sigma_s0 / alpha_s0 - sigma_t;
    const float res_coef = predict_x0 ? alpha_t * B_h : sigma_t * B_h;
    const float rho_t = rhos_c.back();
    const size_t num_history = rks.size();
    for (size_t j = 0; j < size; ++j) {
        const float x_t_ = x_coef * x[j] - m0_coef * m0[j];
        float corr_res = 0.0f;
        for (size_t k = 0; k < num_history; ++k) {
            const std::vector<float>& mk = m_model_outputs[m_model_outputs.size() - 2 - k];
            corr_res += rhos_c[k] * ((mk[j] - m0[j]) / rks[k]);
        }
        const float D1_t = model_t[j] - m0[j];
        x_t[j] = x_t_ - res_coef * (corr_res + rho_t * D1_t);
    }
}

std::map<std::string, ov::Tensor> UniPCMultistepScheduler::step(ov::Tensor noise_pred,
                                                                ov::Tensor latents,
                                                                size_t inference_step,
                                                                std::shared_ptr<Generator> generator) {
    OPENVINO_ASSERT(!m_timesteps.empty(), "UniPCMultistepScheduler: call 'set_timesteps' before 'step'");
    OPENVINO_ASSERT(noise_pred.get_size() == latents.get_size(),
                    "UniPCMultistepScheduler: model output and sample sizes differ");
    m_step_index = m_begin_index + inference_step;
    OPENVINO_ASSERT(m_step_index < m_timesteps.size(), "UniPCMultistepScheduler: step index out of range");

    const size_t size = latents.get_size();
    const float* model_output = noise_pred.data<const float>();

    // The corrector updates the current sample in place on a copy
    ov::Tensor sample(ov::element::f32, latents.get_shape());
    std::memcpy(sample.data<float>(), latents.data<const float>(), size * sizeof(float));
    float* sample_data = sample.data<float>();

    std::vector<float> model_output_convert = convert_model_output(model_output, sample_data, size);

    const bool corrector_disabled = std::find(m_config.disable_corrector.begin(),
                                              m_config.disable_corrector.end(),
                                              static_cast<int64_t>(m_step_index) - 1) !=
                                    m_config.disable_corrector.end();
    const bool use_corrector = m_step_index > 0 && !corrector_disabled && !m_last_sample.empty();
    if (use_corrector) {
        multistep_uni_c_bh_update(model_output_convert, sample_data, size, m_this_order);
    }

    // Shift the history of model outputs
    std::rotate(m_model_outputs.begin(), m_model_outputs.begin() + 1, m_model_outputs.end());
    m_model_outputs.back() = std::move(model_output_convert);

    size_t this_order = m_config.solver_order;
    if (m_config.lower_order_final) {
        this_order = std::min(m_config.solver_order, m_timesteps.size() - m_step_index);
    }
    m_this_order = std::min(this_order, m_lower_order_nums + 1);  // warmup for multistep
    OPENVINO_ASSERT(m_this_order > 0, "UniPCMultistepScheduler: invalid solver order");

    m_last_sample.assign(sample_data, sample_data + size);

    ov::Tensor prev_sample(ov::element::f32, latents.get_shape());
    multistep_uni_p_bh_update(sample_data, prev_sample.data<float>(), size, m_this_order);

    if (m_lower_order_nums < m_config.solver_order) {
        ++m_lower_order_nums;
    }

    return {{"latent", prev_sample}};
}

void UniPCMultistepScheduler::add_noise(ov::Tensor init_latent, ov::Tensor noise, int64_t latent_timestep) const {
    OPENVINO_THROW("UniPCMultistepScheduler doesn't support 'add_noise'");
}

void UniPCMultistepScheduler::set_begin_index(size_t begin_index) {
    m_begin_index = begin_index;
}

}  // namespace genai
}  // namespace ov
