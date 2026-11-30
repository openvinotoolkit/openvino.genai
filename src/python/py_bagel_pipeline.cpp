// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "openvino/genai/bagel/pipeline.hpp"
#include "py_utils.hpp"
#include "tokenizer/tokenizers_path.hpp"

namespace py = pybind11;
namespace pyutils = ov::genai::pybind::utils;

using ov::genai::BagelImageGenerationConfig;
using ov::genai::BagelPerfMetrics;
using ov::genai::BagelPipeline;

void init_bagel_pipeline(py::module_& m) {
    py::class_<BagelImageGenerationConfig>(m,
                                           "BagelImageGenerationConfig",
                                           "BAGEL text-to-image / image editing config.")
        .def(py::init<>())
        .def_readwrite("size",
                       &BagelImageGenerationConfig::size,
                       "Text-to-image output side; 0 selects 512 capped to the largest side the model supports.")
        .def_readwrite("num_inference_steps",
                       &BagelImageGenerationConfig::num_inference_steps,
                       "Denoising steps of the flow-matching sampler.")
        .def_readwrite("timestep_shift",
                       &BagelImageGenerationConfig::timestep_shift,
                       "Shifts the timestep schedule toward noise; 1 is the uniform schedule.")
        .def_readwrite("cfg_text_scale",
                       &BagelImageGenerationConfig::cfg_text_scale,
                       "Text guidance scale, 1 disables text guidance.")
        .def_readwrite("cfg_img_scale",
                       &BagelImageGenerationConfig::cfg_img_scale,
                       "Image editing and frames only; applied on top of text guidance, so it needs "
                       "cfg_text_scale > 1.")
        .def_readwrite("cfg_interval",
                       &BagelImageGenerationConfig::cfg_interval,
                       "Guidance is applied for timesteps t with low < t <= high; defaults to (0.4, 1.0] for "
                       "text-to-image and (0.0, 1.0] for image editing and frames.")
        .def_readwrite("cfg_renorm_min",
                       &BagelImageGenerationConfig::cfg_renorm_min,
                       "Lower bound of the renormalization below, see cfg_renorm_type.")
        .def_readwrite("cfg_renorm_type",
                       &BagelImageGenerationConfig::cfg_renorm_type,
                       "global (all latent tokens), channel (per token) or text_channel (per token, on the "
                       "text-guided velocity before image guidance). None selects global for text-to-image and "
                       "text_channel for image editing and frames, as BAGEL.")
        .def_readwrite("seed", &BagelImageGenerationConfig::seed, "Matches numpy.random.RandomState(seed).randn.")
        .def_readwrite("frame_labels",
                       &BagelImageGenerationConfig::frame_labels,
                       "generate_frames only: one text per input frame, prefilled before the frame of that window "
                       "slot. None selects the labels of the original OpenVINO BAGEL world model demo, ['Frame 1 "
                       "(t-2):', 'Frame 2 (t-1):', 'Frame 3 (t, current):'] for 3 frames; [] prefills no labels.");

    py::class_<BagelPerfMetrics>(m, "BagelPerfMetrics", "BAGEL compile and per-stage inference times.")
        .def_readonly("compile_ms",
                      &BagelPerfMetrics::compile_ms,
                      "(name, ms) per compile_model and per NPUW_BAGEL static variant compiled on first use.")
        .def_readonly("infer_ms", &BagelPerfMetrics::infer_ms, "(stage, ms) per call, variant compile excluded.")
        .def_readonly("first_call_ms",
                      &BagelPerfMetrics::first_call_ms,
                      "Sum of first calls of new variants (compile + one inference).");

    py::class_<BagelPipeline>(m, "BagelPipeline", "BAGEL-7B-MoT pipeline: VQA, text-to-image and image editing.")
        .def(py::init([](const std::filesystem::path& models_path,
                         const std::string& device,
                         const std::optional<std::filesystem::path>& tokenizer_path,
                         const py::kwargs& kwargs) {
                 ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
                 const auto properties = pyutils::kwargs_to_any_map(kwargs);
                 py::gil_scoped_release rel;
                 return std::make_unique<BagelPipeline>(models_path,
                                                        device,
                                                        tokenizer_path.value_or(models_path),
                                                        properties);
             }),
             py::arg("models_path"),
             py::arg("device"),
             py::arg("tokenizer_path") = py::none(),
             R"(
            BagelPipeline class constructor.
            models_path (os.PathLike): Directory with the BAGEL IRs and bagel_ov_config.json, or an optimum-intel export.
            device (str): Inference device.
            tokenizer_path (os.PathLike | None): Directory with openvino_tokenizer.xml / openvino_detokenizer.xml;
                models_path if None.
            kwargs: Properties applied on top of the default per-model configuration.
        )")
        .def(
            "generate_text",
            [](BagelPipeline& pipe,
               const std::string& prompt,
               const std::optional<ov::Tensor>& image,
               size_t max_new_tokens,
               const std::string& system_prompt) {
                std::string text;
                {
                    py::gil_scoped_release rel;
                    text = pipe.generate_text(prompt, image, max_new_tokens, system_prompt);
                }
                return pyutils::handle_utf8(text);
            },
            py::arg("prompt"),
            py::arg("image") = py::none(),
            py::arg("max_new_tokens") = 256,
            py::arg("system_prompt") = "",
            "Answers the prompt, optionally about a u8 RGB image with [1, H, W, 3] or [H, W, 3] layout.")
        .def(
            "generate_text",
            [](BagelPipeline& pipe,
               const std::string& prompt,
               const std::vector<ov::Tensor>& images,
               size_t max_new_tokens,
               const std::string& system_prompt) {
                std::string text;
                {
                    py::gil_scoped_release rel;
                    text = pipe.generate_text(prompt, images, max_new_tokens, system_prompt);
                }
                return pyutils::handle_utf8(text);
            },
            py::arg("prompt"),
            py::arg("images"),
            py::arg("max_new_tokens") = 256,
            py::arg("system_prompt") = "",
            "Answers the prompt about several u8 RGB images, prefilled in order before the prompt.")
        .def("generate_image",
             &BagelPipeline::generate_image,
             py::call_guard<py::gil_scoped_release>(),
             py::arg("prompt"),
             py::arg("config") = py::none(),
             "Text-to-image; returns a u8 [1, H, W, 3] RGB tensor. Default config if None.")
        .def("edit_image",
             py::overload_cast<const ov::Tensor&, const std::string&, const std::optional<BagelImageGenerationConfig>&>(
                 &BagelPipeline::edit_image),
             py::call_guard<py::gil_scoped_release>(),
             py::arg("image"),
             py::arg("prompt"),
             py::arg("config") = py::none(),
             "Edits a u8 RGB image; returns a u8 [1, H, W, 3] RGB tensor. Default config if None.")
        .def("edit_image",
             py::overload_cast<const std::vector<ov::Tensor>&,
                               const std::string&,
                               const std::optional<BagelImageGenerationConfig>&>(&BagelPipeline::edit_image),
             py::call_guard<py::gil_scoped_release>(),
             py::arg("images"),
             py::arg("prompt"),
             py::arg("config") = py::none(),
             "Edits or composes several u8 RGB images; the output has the VAE resolution of the last one.")
        .def("generate_frames",
             &BagelPipeline::generate_frames,
             py::call_guard<py::gil_scoped_release>(),
             py::arg("frames"),
             py::arg("prompt"),
             py::arg("num_frames"),
             py::arg("config") = py::none(),
             "Predicts the next num_frames frames of u8 RGB frames (oldest first) as a world model; returns a u8 "
             "[num_frames, H, W, 3] RGB tensor at the VAE resolution of the last frame, decoded in one call (one "
             "call per frame on NPU, unless the export has the N-frame VAE decoder: one call per N frames). Each "
             "generated frame replaces the oldest one of the window; frame k uses seed + k. Default config if None.")
        .def("get_perf_metrics", &BagelPipeline::get_perf_metrics, "Snapshot of the timings; safe during generation.")
        .def("reset_perf_metrics", &BagelPipeline::reset_perf_metrics);
}
