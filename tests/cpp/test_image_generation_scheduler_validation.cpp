// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <memory>
#include <vector>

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

template <typename SchedulerT>
std::vector<int64_t> trailing_timesteps(typename SchedulerT::Config config, size_t num_inference_steps) {
    config.timestep_spacing = TimestepSpacing::TRAILING;
    SchedulerT scheduler{config};
    scheduler.set_timesteps(num_inference_steps, 1.0f);
    return scheduler.get_timesteps();
}

// 1000 / 9 is not exact in float, which must not add an extra step at timestep -1.
TEST(ImageGenerationSchedulerValidation, TrailingSpacingReturnsRequestedNumberOfTimesteps) {
    const std::vector<int64_t> expected{999, 888, 777, 666, 555, 443, 332, 221, 110};
    EXPECT_EQ(trailing_timesteps<DDIMScheduler>({}, 9), expected);
    EXPECT_EQ(trailing_timesteps<EulerAncestralDiscreteScheduler>({}, 9), expected);
    EXPECT_EQ(trailing_timesteps<EulerDiscreteScheduler>({}, 9), expected);

    // PNDM with skip_prk_steps repeats the second timestep for its PLMS warm-up.
    PNDMScheduler::Config pndm_config{};
    pndm_config.skip_prk_steps = true;
    const std::vector<int64_t> expected_pndm{999, 888, 888, 777, 666, 555, 443, 332, 221, 110};
    EXPECT_EQ(trailing_timesteps<PNDMScheduler>(pndm_config, 9), expected_pndm);
}
