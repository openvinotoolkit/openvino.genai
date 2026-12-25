// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "openvino/genai/image_generation/image_generation_perf_metrics.hpp"
#include "image_generation/flux2_klein_pipeline.hpp"
#include "image_generation/schedulers/ddim.hpp"
#include "image_generation/schedulers/euler_ancestral_discrete.hpp"
#include "image_generation/schedulers/euler_discrete.hpp"
#include "image_generation/schedulers/flow_match_euler_discrete.hpp"
#include "image_generation/schedulers/lcm.hpp"
#include "image_generation/schedulers/pndm.hpp"

using namespace ov::genai;

template <typename SchedulerT>
std::shared_ptr<IScheduler> make_scheduler() {
    return std::make_shared<SchedulerT>(typename SchedulerT::Config{});
}

class ImageGenerationSchedulerZeroStepsTest
    : public ::testing::TestWithParam<std::shared_ptr<IScheduler> (*)()> {};

TEST_P(ImageGenerationSchedulerZeroStepsTest, SetTimestepsRejectsZeroInferenceSteps) {
    auto scheduler = GetParam()();
    EXPECT_THROW(scheduler->set_timesteps(0, 1.0f), ov::Exception);
}

INSTANTIATE_TEST_SUITE_P(AllSchedulers,
                         ImageGenerationSchedulerZeroStepsTest,
                         ::testing::Values(&make_scheduler<DDIMScheduler>,
                                           &make_scheduler<EulerAncestralDiscreteScheduler>,
                                           &make_scheduler<EulerDiscreteScheduler>,
                                           &make_scheduler<FlowMatchEulerDiscreteScheduler>,
                                           &make_scheduler<LCMScheduler>,
                                           &make_scheduler<PNDMScheduler>));

TEST(ImageGenerationSchedulerValidation, FlowMatchSetTimestepsOverloadsRejectZeroInferenceSteps) {
    FlowMatchEulerDiscreteScheduler scheduler{FlowMatchEulerDiscreteScheduler::Config{}};
    EXPECT_THROW(scheduler.set_timesteps(4096, 0, 1.0f), ov::Exception);
    EXPECT_THROW(scheduler.set_timesteps_with_mu(0.0, 0, 1.0f), ov::Exception);
}

TEST(ImageGenerationSchedulerValidation, LCMStepRejectsZeroImagesPerPrompt) {
    LCMScheduler scheduler{LCMScheduler::Config{}};
    scheduler.set_timesteps(4, 1.0f);

    ov::Tensor latents(ov::element::f32, ov::Shape{0, 4, 8, 8});
    ov::Tensor noise_pred(ov::element::f32, ov::Shape{0, 4, 8, 8});
    EXPECT_THROW(scheduler.step(noise_pred, latents, 0, nullptr), ov::Exception);
}

// Reference values are from diffusers v0.39.0 FlowMatchEulerDiscreteScheduler with mu from FluxPipeline's calculate_shift()
TEST(ImageGenerationSchedulerValidation, FlowMatchTimeShiftTypeDoesNotChangeMu) {
    const std::vector<float> exponential_timesteps{1000.0f, 904.53076f, 759.51093f, 512.84412f};
    const std::vector<float> linear_timesteps{1000.0f, 775.28088f, 534.88367f, 277.10843f};

    FlowMatchEulerDiscreteScheduler::Config config;
    config.use_dynamic_shifting = true;

    auto check_timesteps = [&config](const std::vector<float>& expected) {
        FlowMatchEulerDiscreteScheduler scheduler{config};
        scheduler.set_timesteps(4096, 4, 1.0f);
        const std::vector<float> timesteps = scheduler.get_float_timesteps();
        ASSERT_EQ(timesteps.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(timesteps[i], expected[i], 1e-3f) << config.time_shift_type << ", step " << i;
        }
    };

    check_timesteps(exponential_timesteps);
    config.time_shift_type = "exponential";
    check_timesteps(exponential_timesteps);
    config.time_shift_type = "linear";
    check_timesteps(linear_timesteps);
}

TEST(ImageGenerationSchedulerValidation, FlowMatchRejectsUnknownTimeShiftType) {
    FlowMatchEulerDiscreteScheduler::Config config;
    config.time_shift_type = "unknown";
    FlowMatchEulerDiscreteScheduler scheduler{config};
    EXPECT_THROW(scheduler.set_timesteps(4096, 4, 1.0f), ov::Exception);
    EXPECT_THROW(scheduler.set_timesteps_with_mu(1.15, 4, 1.0f), ov::Exception);
}

// Reference values are from diffusers v0.39.0 compute_empirical_mu()
TEST(ImageGenerationSchedulerValidation, Flux2ComputeEmpiricalMu) {
    EXPECT_NEAR(flux2_compute_empirical_mu(4096, 4), 2.291179894115571, 1e-9);
    EXPECT_NEAR(flux2_compute_empirical_mu(8192, 4), 1.8433265, 1e-9);
}
