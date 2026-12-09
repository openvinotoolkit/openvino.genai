// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/stl/filesystem.h>
#include <pybind11/functional.h>

#include "openvino/genai/image_generation/autoencoder_kl.hpp"
#include "openvino/genai/image_generation/autoencoder_kl_qwen_image.hpp"
#include "openvino/genai/image_generation/clip_text_model.hpp"
#include "openvino/genai/image_generation/clip_text_model_with_projection.hpp"
#include "openvino/genai/image_generation/t5_encoder_model.hpp"
#include "openvino/genai/image_generation/unet2d_condition_model.hpp"
#include "openvino/genai/image_generation/sd3_transformer_2d_model.hpp"
#include "openvino/genai/image_generation/flux_transformer_2d_model.hpp"
#include "openvino/genai/image_generation/flux2_transformer_2d_model.hpp"
#include "openvino/genai/image_generation/gemma3_text_encoder.hpp"
#include "openvino/genai/image_generation/qwen3_text_encoder.hpp"
#include "openvino/genai/image_generation/qwen3_vl_for_conditional_generation.hpp"
#include "openvino/genai/image_generation/qwen2_5_vl_for_conditional_generation.hpp"
#include "openvino/genai/image_generation/qwen_image_transformer_2d_model.hpp"
#include "openvino/genai/image_generation/qwen_image21_transformer_2d_model.hpp"
#include "openvino/genai/image_generation/zimage_transformer_2d_model.hpp"

#include "tokenizer/tokenizers_path.hpp"
#include "py_utils.hpp"

namespace py = pybind11;
namespace pyutils = ov::genai::pybind::utils;

void init_clip_text_model(py::module_& m) {
    auto clip_text_model = py::class_<ov::genai::CLIPTextModel>(m, "CLIPTextModel", "CLIPTextModel class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModel>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            CLIPTextModel class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModel>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            CLIPTextModel class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::CLIPTextModel& model) {
            return std::make_unique<ov::genai::CLIPTextModel>(model);
        }),
        py::arg("model"), "CLIPText model"
        R"(
            CLIPTextModel class
            model (CLIPTextModel): CLIPText model
        )");

    py::class_<ov::genai::CLIPTextModel::Config>(clip_text_model, "Config", "This class is used for storing CLIPTextModel config.")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::CLIPTextModel::Config>(config_path);
        }),
        py::arg("config_path"))
        .def_readwrite("max_position_embeddings", &ov::genai::CLIPTextModel::Config::max_position_embeddings)
        .def_readwrite("num_hidden_layers", &ov::genai::CLIPTextModel::Config::num_hidden_layers);

    clip_text_model.def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::CLIPTextModel::Config& config,
            const ov::genai::Tokenizer& clip_tokenizer
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModel>(model, weights, config, clip_tokenizer);
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "CLIPTextModel config",
        py::arg("clip_tokenizer"), "Tokenizer for text encoding",
        R"(
            CLIPTextModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (CLIPTextModel.Config): CLIPTextModel configuration.
            clip_tokenizer (Tokenizer): Tokenizer for text encoding.
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::CLIPTextModel::Config& config,
            const ov::genai::Tokenizer& clip_tokenizer,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModel>(model, weights, config, clip_tokenizer, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "CLIPTextModel config",
        py::arg("clip_tokenizer"), "Tokenizer for text encoding",
        py::arg("device"), "Device on which inference will be done",
        R"(
            CLIPTextModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (CLIPTextModel.Config): CLIPTextModel configuration.
            clip_tokenizer (Tokenizer): Tokenizer for text encoding.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](
            const ov::Tensor& blob_tensor,
            const ov::genai::CLIPTextModel::Config& config,
            const ov::genai::Tokenizer& clip_tokenizer,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModel>(blob_tensor, config, clip_tokenizer, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("blob_tensor"), "Pre-read compiled model blob tensor",
        py::arg("config"), "CLIPTextModel config",
        py::arg("clip_tokenizer"), "Tokenizer for text encoding",
        py::arg("device"), "Device on which inference will be done",
        R"(
            CLIPTextModel class constructor from blob tensor.
            blob_tensor (ov.Tensor): Pre-read compiled model blob tensor.
            config (CLIPTextModel.Config): CLIPTextModel configuration.
            clip_tokenizer (Tokenizer): Tokenizer for text encoding.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def("get_config", &ov::genai::CLIPTextModel::get_config)
        .def("reshape", &ov::genai::CLIPTextModel::reshape, py::arg("batch_size"))
        .def("set_adapters", &ov::genai::CLIPTextModel::set_adapters, py::arg("adapters"))
        .def("infer", 
            &ov::genai::CLIPTextModel::infer, 
            py::call_guard<py::gil_scoped_release>(), 
            py::arg("pos_prompt"), 
            py::arg("neg_prompt"), 
            py::arg("do_classifier_free_guidance"))
        .def("get_output_tensor", &ov::genai::CLIPTextModel::get_output_tensor, py::arg("idx"))
        .def(
            "compile",
            [](ov::genai::CLIPTextModel& self,
                const std::string& device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device,  map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )")
        .def(
            "export_model",
             &ov::genai::CLIPTextModel::export_model,
             py::arg("export_path"),
             R"(
                Exports compiled model to a specified directory. Can significantly reduce model load time, especially for large models.
                export_path (os.PathLike): A path to a directory to export compiled model to.

                Use `blob_path` property to load previously exported models.
            )");
}

void init_clip_text_model_with_projection(py::module_& m) {
    py::class_<ov::genai::CLIPTextModelWithProjection, ov::genai::CLIPTextModel>(m, "CLIPTextModelWithProjection", "CLIPTextModelWithProjection class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModelWithProjection>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            CLIPTextModelWithProjection class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModelWithProjection>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            CLIPTextModelWithProjection class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::CLIPTextModelWithProjection& model) {
            return std::make_unique<ov::genai::CLIPTextModelWithProjection>(model);
        }),
        py::arg("model"), "CLIPText model"
        R"(
            CLIPTextModelWithProjection class
            model (CLIPTextModelWithProjection): CLIPText model with projection
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::CLIPTextModelWithProjection::Config& config,
            const ov::genai::Tokenizer& clip_tokenizer
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModelWithProjection>(model, weights, config, clip_tokenizer);
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "CLIPTextModelWithProjection config",
        py::arg("clip_tokenizer"), "Tokenizer for text encoding",
        R"(
            CLIPTextModelWithProjection class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (CLIPTextModelWithProjection.Config): CLIPTextModelWithProjection configuration.
            clip_tokenizer (Tokenizer): Tokenizer for text encoding.
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::CLIPTextModelWithProjection::Config& config,
            const ov::genai::Tokenizer& clip_tokenizer,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModelWithProjection>(model, weights, config, clip_tokenizer, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "CLIPTextModelWithProjection config",
        py::arg("clip_tokenizer"), "Tokenizer for text encoding",
        py::arg("device"), "Device on which inference will be done",
        R"(
            CLIPTextModelWithProjection class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (CLIPTextModelWithProjection.Config): CLIPTextModelWithProjection configuration.
            clip_tokenizer (Tokenizer): Tokenizer for text encoding.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](
            const ov::Tensor& blob_tensor,
            const ov::genai::CLIPTextModelWithProjection::Config& config,
            const ov::genai::Tokenizer& clip_tokenizer,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::CLIPTextModelWithProjection>(blob_tensor, config, clip_tokenizer, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("blob_tensor"), "Pre-read compiled model blob tensor",
        py::arg("config"), "CLIPTextModelWithProjection config",
        py::arg("clip_tokenizer"), "Tokenizer for text encoding",
        py::arg("device"), "Device on which inference will be done",
        R"(
            CLIPTextModelWithProjection class constructor from blob tensor.
            blob_tensor (ov.Tensor): Pre-read compiled model blob tensor.
            config (CLIPTextModelWithProjection.Config): CLIPTextModelWithProjection configuration.
            clip_tokenizer (Tokenizer): Tokenizer for text encoding.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )");
}

void init_t5_encoder_model(py::module_& m) {
    auto t5_encoder_model = py::class_<ov::genai::T5EncoderModel>(m, "T5EncoderModel", "T5EncoderModel class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::T5EncoderModel>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            T5EncoderModel class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::T5EncoderModel>(root_dir, device,  pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            T5EncoderModel class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::T5EncoderModel& model) {
            return std::make_unique<ov::genai::T5EncoderModel>(model);
        }),
        py::arg("model"), "T5EncoderModel model"
        R"(
            T5EncoderModel class
            model (T5EncoderModel): T5EncoderModel model
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::Tokenizer& tokenizer
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::T5EncoderModel>(model, weights, tokenizer);
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("tokenizer"), "Tokenizer for text encoding",
        R"(
            T5EncoderModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            tokenizer (Tokenizer): Tokenizer for text encoding.
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::Tokenizer& tokenizer,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::T5EncoderModel>(model, weights, tokenizer, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("tokenizer"), "Tokenizer for text encoding",
        py::arg("device"), "Device on which inference will be done",
        R"(
            T5EncoderModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            tokenizer (Tokenizer): Tokenizer for text encoding.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def("reshape", &ov::genai::T5EncoderModel::reshape, py::arg("batch_size"), py::arg("max_sequence_length"))
        .def("infer",
            [](
                ov::genai::T5EncoderModel& self,
                const std::string& pos_prompt,
                const std::string& neg_prompt,
                bool do_classifier_free_guidance,
                int max_sequence_length,
                const py::kwargs& kwargs
            ) {
                ov::AnyMap tokenization_params = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                return self.infer(
                    pos_prompt,
                    neg_prompt,
                    do_classifier_free_guidance,
                    max_sequence_length,
                    tokenization_params
                );
            },
            py::arg("pos_prompt"), 
            py::arg("neg_prompt"), 
            py::arg("do_classifier_free_guidance"), 
            py::arg("max_sequence_length"))
        .def("get_output_tensor", &ov::genai::T5EncoderModel::get_output_tensor, py::arg("idx"))
        .def(
            "compile",
            [](ov::genai::T5EncoderModel& self,
                const std::string& device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device, map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )");
}

void init_unet2d_condition_model(py::module_& m) {
    auto unet2d_condition_model = py::class_<ov::genai::UNet2DConditionModel>(m, "UNet2DConditionModel", "UNet2DConditionModel class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            return std::make_unique<ov::genai::UNet2DConditionModel>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            UNet2DConditionModel class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::UNet2DConditionModel>(root_dir, device,  pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            UNet2DConditionModel class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::UNet2DConditionModel& model) {
            return std::make_unique<ov::genai::UNet2DConditionModel>(model);
        }),
        py::arg("model"), "UNet2DConditionModel model"
        R"(
            UNet2DConditionModel class
            model (UNet2DConditionModel): UNet2DConditionModel model
        )");

    py::class_<ov::genai::UNet2DConditionModel::Config>(unet2d_condition_model, "Config", "This class is used for storing UNet2DConditionModel config.")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::UNet2DConditionModel::Config>(config_path);
        }),
        py::arg("config_path"))
        .def_readwrite("in_channels", &ov::genai::UNet2DConditionModel::Config::in_channels)
        .def_readwrite("sample_size", &ov::genai::UNet2DConditionModel::Config::sample_size)
        .def_readwrite("time_cond_proj_dim", &ov::genai::UNet2DConditionModel::Config::time_cond_proj_dim);

    unet2d_condition_model.def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::UNet2DConditionModel::Config& config,
            const size_t vae_scale_factor
        ) {
            return std::make_unique<ov::genai::UNet2DConditionModel>(model, weights, config, vae_scale_factor);
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "UNet2DConditionModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        R"(
            UNet2DConditionModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (UNet2DConditionModel.Config): UNet2DConditionModel configuration.
            vae_scale_factor (int): VAE scale factor.
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::UNet2DConditionModel::Config& config,
            const size_t vae_scale_factor,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::UNet2DConditionModel>(model, weights, config, vae_scale_factor, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "UNet2DConditionModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        py::arg("device"), "Device on which inference will be done",
        R"(
            UNet2DConditionModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (UNet2DConditionModel.Config): UNet2DConditionModel configuration.
            vae_scale_factor (int): VAE scale factor.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](
            const ov::Tensor& blob_tensor,
            const ov::genai::UNet2DConditionModel::Config& config,
            const size_t vae_scale_factor,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::UNet2DConditionModel>(blob_tensor, config, vae_scale_factor, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("blob_tensor"), "Pre-read compiled model blob tensor",
        py::arg("config"), "UNet2DConditionModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        py::arg("device"), "Device on which inference will be done",
        R"(
            UNet2DConditionModel class constructor from blob tensor.
            blob_tensor (ov.Tensor): Pre-read compiled model blob tensor.
            config (UNet2DConditionModel.Config): UNet2DConditionModel configuration.
            vae_scale_factor (int): VAE scale factor.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def("get_config", &ov::genai::UNet2DConditionModel::get_config)
        .def("reshape", &ov::genai::UNet2DConditionModel::reshape, py::arg("batch_size"), py::arg("height"), py::arg("width"), py::arg("tokenizer_model_max_length"))
        .def("set_adapters", &ov::genai::UNet2DConditionModel::set_adapters, py::arg("adapters"))
        .def("infer", 
            &ov::genai::UNet2DConditionModel::infer, 
            py::call_guard<py::gil_scoped_release>(),
            py::arg("sample"), 
            py::arg("timestep"))
        .def("set_hidden_states", &ov::genai::UNet2DConditionModel::set_hidden_states, py::arg("tensor_name"), py::arg("encoder_hidden_states"))
        .def("do_classifier_free_guidance", &ov::genai::UNet2DConditionModel::do_classifier_free_guidance, py::arg("guidance_scale"))
        .def(
            "compile",
            [](ov::genai::UNet2DConditionModel& self,
                const std::string& device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device,  map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )")
        .def("export_model", &ov::genai::UNet2DConditionModel::export_model, py::arg("export_path"), R"(
                Exports compiled model to a specified directory. Can significantly reduce model load time, especially for large models.
                export_path (os.PathLike): A path to a directory to export compiled model to.

                Use `blob_path` property to load previously exported models.
            )");
}

void init_sd3_transformer_2d_model(py::module_& m) {
    auto sd3_transformer_2d_model = py::class_<ov::genai::SD3Transformer2DModel>(m, "SD3Transformer2DModel", "SD3Transformer2DModel class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            return std::make_unique<ov::genai::SD3Transformer2DModel>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            SD3Transformer2DModel class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::SD3Transformer2DModel>(root_dir, device,  pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            SD3Transformer2DModel class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::SD3Transformer2DModel& model) {
            return std::make_unique<ov::genai::SD3Transformer2DModel>(model);
        }),
        py::arg("model"), "SD3Transformer2DModel model"
        R"(
            SD3Transformer2DModel class
            model (SD3Transformer2DModel): SD3Transformer2DModel model
        )");

    py::class_<ov::genai::SD3Transformer2DModel::Config>(sd3_transformer_2d_model, "Config", "This class is used for storing SD3Transformer2DModel config.")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::SD3Transformer2DModel::Config>(config_path);
        }),
        py::arg("config_path"))
        .def_readwrite("in_channels", &ov::genai::SD3Transformer2DModel::Config::in_channels)
        .def_readwrite("sample_size", &ov::genai::SD3Transformer2DModel::Config::sample_size)
        .def_readwrite("patch_size", &ov::genai::SD3Transformer2DModel::Config::patch_size)
        .def_readwrite("joint_attention_dim", &ov::genai::SD3Transformer2DModel::Config::joint_attention_dim);

    sd3_transformer_2d_model.def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::SD3Transformer2DModel::Config& config,
            const size_t vae_scale_factor
        ) {
            return std::make_unique<ov::genai::SD3Transformer2DModel>(model, weights, config, vae_scale_factor);
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "SD3Transformer2DModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        R"(
            SD3Transformer2DModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (SD3Transformer2DModel.Config): SD3Transformer2DModel configuration.
            vae_scale_factor (int): VAE scale factor.
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::SD3Transformer2DModel::Config& config,
            const size_t vae_scale_factor,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::SD3Transformer2DModel>(model, weights, config, vae_scale_factor, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "SD3Transformer2DModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        py::arg("device"), "Device on which inference will be done",
        R"(
            SD3Transformer2DModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (SD3Transformer2DModel.Config): SD3Transformer2DModel configuration.
            vae_scale_factor (int): VAE scale factor.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def("get_config", &ov::genai::SD3Transformer2DModel::get_config)
        .def("reshape", &ov::genai::SD3Transformer2DModel::reshape, py::arg("batch_size"), py::arg("height"), py::arg("width"), py::arg("tokenizer_model_max_length"))
        .def("infer", 
            &ov::genai::SD3Transformer2DModel::infer, 
            py::call_guard<py::gil_scoped_release>(),
            py::arg("latent"), 
            py::arg("timestep"))
        .def("set_hidden_states", &ov::genai::SD3Transformer2DModel::set_hidden_states, py::arg("tensor_name"), py::arg("encoder_hidden_states"))
        .def(
            "compile",
            [](ov::genai::SD3Transformer2DModel& self,
                const std::string& device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device,  map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )");
}

void init_flux_transformer_2d_model(py::module_& m) {
    auto flux_transformer_2d_model = py::class_<ov::genai::FluxTransformer2DModel>(m, "FluxTransformer2DModel", "FluxTransformer2DModel class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            return std::make_unique<ov::genai::FluxTransformer2DModel>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            FluxTransformer2DModel class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::FluxTransformer2DModel>(root_dir, device,  pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            FluxTransformer2DModel class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::FluxTransformer2DModel& model) {
            return std::make_unique<ov::genai::FluxTransformer2DModel>(model);
        }),
        py::arg("model"), "FluxTransformer2DModel model"
        R"(
            FluxTransformer2DModel class
            model (FluxTransformer2DModel): FluxTransformer2DModel model
        )");

    py::class_<ov::genai::FluxTransformer2DModel::Config>(flux_transformer_2d_model, "Config", "This class is used for storing FluxTransformer2DModel config.")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::FluxTransformer2DModel::Config>(config_path);
        }),
        py::arg("config_path"))
        .def_readwrite("in_channels", &ov::genai::FluxTransformer2DModel::Config::in_channels)
        .def_readwrite("default_sample_size", &ov::genai::FluxTransformer2DModel::Config::m_default_sample_size);

    flux_transformer_2d_model.def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::FluxTransformer2DModel::Config& config,
            const size_t vae_scale_factor
        ) {
            return std::make_unique<ov::genai::FluxTransformer2DModel>(model, weights, config, vae_scale_factor);
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "FluxTransformer2DModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        R"(
            FluxTransformer2DModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (FluxTransformer2DModel.Config): FluxTransformer2DModel configuration.
            vae_scale_factor (int): VAE scale factor.
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::FluxTransformer2DModel::Config& config,
            const size_t vae_scale_factor,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::FluxTransformer2DModel>(model, weights, config, vae_scale_factor, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "FluxTransformer2DModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        py::arg("device"), "Device on which inference will be done",
        R"(
            FluxTransformer2DModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (FluxTransformer2DModel.Config): FluxTransformer2DModel configuration.
            vae_scale_factor (int): VAE scale factor.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def("get_config", &ov::genai::FluxTransformer2DModel::get_config)
        .def("reshape", &ov::genai::FluxTransformer2DModel::reshape, py::arg("batch_size"), py::arg("height"), py::arg("width"), py::arg("tokenizer_model_max_length"))
        .def("infer", 
            &ov::genai::FluxTransformer2DModel::infer, 
            py::call_guard<py::gil_scoped_release>(), 
            py::arg("latent"), 
            py::arg("timestep"))
        .def("set_hidden_states", &ov::genai::FluxTransformer2DModel::set_hidden_states, py::arg("tensor_name"), py::arg("encoder_hidden_states"))
        .def(
            "compile",
            [](ov::genai::FluxTransformer2DModel& self,
               const std::string& device,
               const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device,  map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )");
}

void init_flux2_transformer_2d_model(py::module_& m) {
    auto flux2_transformer_2d_model = py::class_<ov::genai::Flux2Transformer2DModel>(m, "Flux2Transformer2DModel", "Flux2Transformer2DModel class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            return std::make_unique<ov::genai::Flux2Transformer2DModel>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            Flux2Transformer2DModel class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::Flux2Transformer2DModel>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            Flux2Transformer2DModel class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::Flux2Transformer2DModel& model) {
            return std::make_unique<ov::genai::Flux2Transformer2DModel>(model);
        }),
        py::arg("model"), "Flux2Transformer2DModel model"
        R"(
            Flux2Transformer2DModel class
            model (Flux2Transformer2DModel): Flux2Transformer2DModel model
        )");

    py::class_<ov::genai::Flux2Transformer2DModel::Config>(flux2_transformer_2d_model, "Config", "This class is used for storing Flux2Transformer2DModel config.")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::Flux2Transformer2DModel::Config>(config_path);
        }),
        py::arg("config_path"))
        .def_readwrite("in_channels", &ov::genai::Flux2Transformer2DModel::Config::in_channels)
        .def_readwrite("guidance_embeds", &ov::genai::Flux2Transformer2DModel::Config::guidance_embeds)
        .def_readwrite("default_sample_size", &ov::genai::Flux2Transformer2DModel::Config::default_sample_size);

    flux2_transformer_2d_model.def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::Flux2Transformer2DModel::Config& config,
            const size_t vae_scale_factor
        ) {
            return std::make_unique<ov::genai::Flux2Transformer2DModel>(model, weights, config, vae_scale_factor);
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "Flux2Transformer2DModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        R"(
            Flux2Transformer2DModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (Flux2Transformer2DModel.Config): Flux2Transformer2DModel configuration.
            vae_scale_factor (int): VAE scale factor.
        )")
        .def(py::init([](
            const std::string& model,
            const ov::Tensor& weights,
            const ov::genai::Flux2Transformer2DModel::Config& config,
            const size_t vae_scale_factor,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::Flux2Transformer2DModel>(model, weights, config, vae_scale_factor, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("model"), "string with pre-read model",
        py::arg("weights"), "ov::Tensor with pre-read model weights",
        py::arg("config"), "Flux2Transformer2DModel config",
        py::arg("vae_scale_factor"), "VAE scale factor",
        py::arg("device"), "Device on which inference will be done",
        R"(
            Flux2Transformer2DModel class constructor.
            model (str): Pre-read model.
            weights (ov.Tensor): Pre-read model weights tensor.
            config (Flux2Transformer2DModel.Config): Flux2Transformer2DModel configuration.
            vae_scale_factor (int): VAE scale factor.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def("get_config", &ov::genai::Flux2Transformer2DModel::get_config)
        .def("reshape", &ov::genai::Flux2Transformer2DModel::reshape, py::arg("batch_size"), py::arg("height"), py::arg("width"), py::arg("tokenizer_model_max_length"))
        .def("infer",
            &ov::genai::Flux2Transformer2DModel::infer,
            py::call_guard<py::gil_scoped_release>(),
            py::arg("latent"),
            py::arg("timestep"))
        .def("set_hidden_states", &ov::genai::Flux2Transformer2DModel::set_hidden_states, py::arg("tensor_name"), py::arg("encoder_hidden_states"))
        .def(
            "compile",
            [](ov::genai::Flux2Transformer2DModel& self,
               const std::string& device,
               const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device, map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )");
}

void init_zimage_transformer_2d_model(py::module_& m) {
    auto cls = py::class_<ov::genai::ZImageTransformer2DModel>(m, "ZImageTransformer2DModel", "ZImageTransformer2DModel class.")
        .def(py::init<const std::filesystem::path&>(), py::arg("root_dir"), "Model root directory")
        .def(py::init([](const std::filesystem::path& root_dir,
                         const std::string& device,
                         const py::kwargs& kwargs) {
            return std::make_unique<ov::genai::ZImageTransformer2DModel>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }), py::arg("root_dir"), py::arg("device"), "Device on which inference will be done")
        .def(py::init<const ov::genai::ZImageTransformer2DModel&>(), py::arg("model"));

    py::class_<ov::genai::ZImageTransformer2DModel::Config>(cls, "Config")
        .def(py::init<const std::filesystem::path&>(), py::arg("config_path"))
        .def_readwrite("in_channels", &ov::genai::ZImageTransformer2DModel::Config::in_channels)
        .def_readwrite("out_channels", &ov::genai::ZImageTransformer2DModel::Config::out_channels)
        .def_readwrite("sample_size", &ov::genai::ZImageTransformer2DModel::Config::sample_size);

    cls.def(py::init<const std::string&,
                     const ov::Tensor&,
                     const ov::genai::ZImageTransformer2DModel::Config&,
                     size_t>(),
            py::arg("model"), py::arg("weights"), py::arg("config"), py::arg("vae_scale_factor"))
        .def(py::init([](const std::string& model,
                         const ov::Tensor& weights,
                         const ov::genai::ZImageTransformer2DModel::Config& config,
                         size_t vae_scale_factor,
                         const std::string& device,
                         const py::kwargs& kwargs) {
            return std::make_unique<ov::genai::ZImageTransformer2DModel>(
                model, weights, config, vae_scale_factor, device, pyutils::kwargs_to_any_map(kwargs));
        }), py::arg("model"), py::arg("weights"), py::arg("config"), py::arg("vae_scale_factor"), py::arg("device"))
        .def("get_config", &ov::genai::ZImageTransformer2DModel::get_config)
        .def("reshape", &ov::genai::ZImageTransformer2DModel::reshape,
             py::arg("batch_size"), py::arg("height"), py::arg("width"), py::arg("tokenizer_model_max_length"))
        .def("step", &ov::genai::ZImageTransformer2DModel::step,
             py::call_guard<py::gil_scoped_release>(),
             py::arg("sample"), py::arg("timestep"), py::arg("encoder_hidden_states"))
        .def("set_hidden_states", &ov::genai::ZImageTransformer2DModel::set_hidden_states,
             py::arg("tensor_name"), py::arg("encoder_hidden_states"))
        .def("compile", [](ov::genai::ZImageTransformer2DModel& self,
                            const std::string& device,
                            const py::kwargs& kwargs) {
            const ov::AnyMap properties = pyutils::kwargs_to_any_map(kwargs);
            py::gil_scoped_release release;
            self.compile(device, properties);
        }, py::arg("device"));
}

void init_qwen3_text_encoder(py::module_& m) {
    auto qwen3_text_encoder = py::class_<ov::genai::Qwen3TextEncoder>(m, "Qwen3TextEncoder", "Qwen3TextEncoder class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Qwen3TextEncoder>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            Qwen3TextEncoder class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Qwen3TextEncoder>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            Qwen3TextEncoder class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::Qwen3TextEncoder& model) {
            return std::make_unique<ov::genai::Qwen3TextEncoder>(model);
        }),
        py::arg("model"), "Qwen3TextEncoder model"
        R"(
            Qwen3TextEncoder class
            model (Qwen3TextEncoder): Qwen3TextEncoder model
        )");

    py::class_<ov::genai::Qwen3TextEncoder::Config>(qwen3_text_encoder, "Config", "This class is used for storing Qwen3TextEncoder config.")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::Qwen3TextEncoder::Config>(config_path);
        }),
        py::arg("config_path"))
        .def_readwrite("hidden_size", &ov::genai::Qwen3TextEncoder::Config::hidden_size)
        .def_readwrite("num_hidden_layers", &ov::genai::Qwen3TextEncoder::Config::num_hidden_layers)
        .def_readwrite("hidden_states_layers", &ov::genai::Qwen3TextEncoder::Config::hidden_states_layers);

    qwen3_text_encoder
        .def("reshape", &ov::genai::Qwen3TextEncoder::reshape, py::arg("batch_size"), py::arg("max_sequence_length"))
        .def("infer",
            [](ov::genai::Qwen3TextEncoder& self,
               const std::string& pos_prompt,
               const std::string& neg_prompt,
               bool do_classifier_free_guidance,
               int max_sequence_length
            ) {
                py::gil_scoped_release rel;
                return self.infer(pos_prompt, neg_prompt, do_classifier_free_guidance, max_sequence_length);
            },
            py::arg("pos_prompt"),
            py::arg("neg_prompt"),
            py::arg("do_classifier_free_guidance"),
            py::arg("max_sequence_length"))
        .def("get_config", &ov::genai::Qwen3TextEncoder::get_config)
        .def(
            "compile",
            [](ov::genai::Qwen3TextEncoder& self,
               const std::string& device,
               const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device, map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )");
}

void init_gemma3_text_encoder(py::module_& m) {
    py::class_<ov::genai::Gemma3TextEncoder>(m, "Gemma3TextEncoder", "Gemma3TextEncoder class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Gemma3TextEncoder>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory",
        R"(
            Gemma3TextEncoder class
            root_dir (os.PathLike): Model root directory.
        )")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Gemma3TextEncoder>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            Gemma3TextEncoder class
            root_dir (os.PathLike): Model root directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::Gemma3TextEncoder& model) {
            return std::make_unique<ov::genai::Gemma3TextEncoder>(model);
        }),
        py::arg("model"), "Gemma3TextEncoder model"
        R"(
            Gemma3TextEncoder class
            model (Gemma3TextEncoder): Gemma3TextEncoder model
        )")
        .def("reshape", &ov::genai::Gemma3TextEncoder::reshape, py::arg("batch_size"), py::arg("max_sequence_length"))
        .def("infer",
            [](ov::genai::Gemma3TextEncoder& self,
               const std::string& pos_prompt,
               const std::string& neg_prompt,
               bool do_classifier_free_guidance,
               int max_sequence_length
            ) {
                py::gil_scoped_release rel;
                return self.infer(pos_prompt, neg_prompt, do_classifier_free_guidance, max_sequence_length);
            },
            py::arg("pos_prompt"),
            py::arg("neg_prompt"),
            py::arg("do_classifier_free_guidance"),
            py::arg("max_sequence_length"))
        .def("get_prompt_attention_mask", &ov::genai::Gemma3TextEncoder::get_prompt_attention_mask)
        .def(
            "compile",
            [](ov::genai::Gemma3TextEncoder& self,
               const std::string& device,
               const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device, map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )");
}

void init_autoencoder_kl(py::module_& m) {
    auto autoencoder_kl = py::class_<ov::genai::AutoencoderKL>(m, "AutoencoderKL", "AutoencoderKL class.")
        .def(py::init([](const std::filesystem::path& vae_decoder_path) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_decoder_path);
        }),
        py::arg("vae_decoder_path"), "VAE decoder directory",
        R"(
            AutoencoderKL class initialized only with decoder model.
            vae_decoder_path (os.PathLike): VAE decoder directory.
        )")
        .def(py::init([](
            const std::filesystem::path& vae_encoder_path,
            const std::filesystem::path& vae_decoder_path
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_encoder_path, vae_decoder_path);
        }),
        py::arg("vae_encoder_path"), "VAE encoder directory",
        py::arg("vae_decoder_path"), "VAE decoder directory",
        R"(
            AutoencoderKL class initialized with both encoder and decoder models.
            vae_encoder_path (os.PathLike): VAE encoder directory.
            vae_decoder_path (os.PathLike): VAE decoder directory.
        )")
        .def(py::init([](
            const std::filesystem::path& vae_decoder_path,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_decoder_path, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("vae_decoder_path"), "Root directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            AutoencoderKL class initialized only with decoder model.
            vae_decoder_path (os.PathLike): VAE decoder directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](
            const std::filesystem::path& vae_encoder_path,
            const std::filesystem::path& vae_decoder_path,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_encoder_path, vae_decoder_path, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("vae_encoder_path"), "VAE encoder directory",
        py::arg("vae_decoder_path"), "VAE decoder directory",
        py::arg("device"), "Device on which inference will be done",
        R"(
            AutoencoderKL class initialized with both encoder and decoder models.
            vae_encoder_path (os.PathLike): VAE encoder directory.
            vae_decoder_path (os.PathLike): VAE decoder directory.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](const ov::genai::AutoencoderKL& model) {
            return std::make_unique<ov::genai::AutoencoderKL>(model);
        }),
        py::arg("model"), "AutoencoderKL model"
        R"(
            AutoencoderKL class.
            model (AutoencoderKL): AutoencoderKL model.
        )");

    py::class_<ov::genai::AutoencoderKL::Config>(autoencoder_kl, "Config", "This class is used for storing AutoencoderKL config.")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::AutoencoderKL::Config>(config_path);
        }),
        py::arg("config_path"))
        .def_readwrite("in_channels", &ov::genai::AutoencoderKL::Config::in_channels)
        .def_readwrite("latent_channels", &ov::genai::AutoencoderKL::Config::latent_channels)
        .def_readwrite("out_channels", &ov::genai::AutoencoderKL::Config::out_channels)
        .def_readwrite("scaling_factor", &ov::genai::AutoencoderKL::Config::scaling_factor)
        .def_readwrite("block_out_channels", &ov::genai::AutoencoderKL::Config::block_out_channels);

    autoencoder_kl.def(py::init([](
            const std::string& vae_decoder_model,
            const ov::Tensor& vae_decoder_weights,
            const ov::genai::AutoencoderKL::Config& vae_decoder_config
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_decoder_model, vae_decoder_weights, vae_decoder_config);
        }),
        py::arg("vae_decoder_model"), "Serialized VAE decoder model in OpenVINO IR format",
        py::arg("vae_decoder_weights"), "VAE decoder weights tensor",
        py::arg("vae_decoder_config"), "VAE decoder config",
        R"(
            AutoencoderKL class initialized only with decoder model from string and weights tensor.
            vae_decoder_model (str): Serialized VAE decoder model in OpenVINO IR format.
            vae_decoder_weights (ov.Tensor): VAE decoder weights tensor.
            vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
        )")
        .def(py::init([](
            const std::string& vae_encoder_model,
            const ov::Tensor& vae_encoder_weights,
            const std::string& vae_decoder_model,
            const ov::Tensor& vae_decoder_weights,
            const ov::genai::AutoencoderKL::Config& vae_decoder_config
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_encoder_model, vae_encoder_weights, vae_decoder_model, vae_decoder_weights, vae_decoder_config);
        }),
        py::arg("vae_encoder_model"), "Serialized VAE encoder model in OpenVINO IR format",
        py::arg("vae_encoder_weights"), "VAE encoder weights tensor",
        py::arg("vae_decoder_model"), "Serialized VAE decoder model in OpenVINO IR format",
        py::arg("vae_decoder_weights"), "VAE decoder weights tensor",
        py::arg("vae_decoder_config"), "VAE decoder config",
        R"(
            AutoencoderKL class initialized with both encoder and decoder models from string and weights tensors.
            vae_encoder_model (str): Serialized VAE encoder model in OpenVINO IR format.
            vae_encoder_weights (ov.Tensor): VAE encoder weights tensor.
            vae_decoder_model (str): Serialized VAE decoder model in OpenVINO IR format.
            vae_decoder_weights (ov.Tensor): VAE decoder weights tensor.
            vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
        )")
        .def(py::init([](
            const std::string& vae_decoder_model,
            const ov::Tensor& vae_decoder_weights,
            const ov::genai::AutoencoderKL::Config& vae_decoder_config,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_decoder_model, vae_decoder_weights, vae_decoder_config, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("vae_decoder_model"), "Serialized VAE decoder model in OpenVINO IR format",
        py::arg("vae_decoder_weights"), "VAE decoder weights tensor",
        py::arg("vae_decoder_config"), "VAE decoder config",
        py::arg("device"), "Device on which inference will be done",
        R"(
            AutoencoderKL class initialized only with decoder model from string and weights tensor with device and properties.
            vae_decoder_model (str): Serialized VAE decoder model in OpenVINO IR format.
            vae_decoder_weights (ov.Tensor): VAE decoder weights tensor.
            vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](
            const std::string& vae_encoder_model,
            const ov::Tensor& vae_encoder_weights,
            const std::string& vae_decoder_model,
            const ov::Tensor& vae_decoder_weights,
            const ov::genai::AutoencoderKL::Config& vae_decoder_config,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_encoder_model, vae_encoder_weights, vae_decoder_model, vae_decoder_weights, vae_decoder_config, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("vae_encoder_model"), "Serialized VAE encoder model in OpenVINO IR format",
        py::arg("vae_encoder_weights"), "VAE encoder weights tensor",
        py::arg("vae_decoder_model"), "Serialized VAE decoder model in OpenVINO IR format",
        py::arg("vae_decoder_weights"), "VAE decoder weights tensor",
        py::arg("vae_decoder_config"), "VAE decoder config",
        py::arg("device"), "Device on which inference will be done",
        R"(
            AutoencoderKL class initialized with both encoder and decoder models from string and weights tensors with device and properties.
            vae_encoder_model (str): Serialized VAE encoder model in OpenVINO IR format.
            vae_encoder_weights (ov.Tensor): VAE encoder weights tensor.
            vae_decoder_model (str): Serialized VAE decoder model in OpenVINO IR format.
            vae_decoder_weights (ov.Tensor): VAE decoder weights tensor.
            vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](
            const ov::Tensor& vae_decoder_blob_tensor,
            const ov::genai::AutoencoderKL::Config& vae_decoder_config,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_decoder_blob_tensor, vae_decoder_config, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("vae_decoder_blob_tensor"), "Pre-read compiled VAE decoder model blob tensor",
        py::arg("vae_decoder_config"), "VAE decoder config",
        py::arg("device"), "Device on which inference will be done",
        R"(
            AutoencoderKL class initialized only with decoder model from blob tensor.
            vae_decoder_blob_tensor (ov.Tensor): Pre-read compiled VAE decoder model blob tensor.
            vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def(py::init([](
            const ov::Tensor& vae_encoder_blob_tensor,
            const ov::Tensor& vae_decoder_blob_tensor,
            const ov::genai::AutoencoderKL::Config& vae_decoder_config,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::AutoencoderKL>(vae_encoder_blob_tensor, vae_decoder_blob_tensor, vae_decoder_config, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("vae_encoder_blob_tensor"), "Pre-read compiled VAE encoder model blob tensor",
        py::arg("vae_decoder_blob_tensor"), "Pre-read compiled VAE decoder model blob tensor",
        py::arg("vae_decoder_config"), "VAE decoder config",
        py::arg("device"), "Device on which inference will be done",
        R"(
            AutoencoderKL class initialized with both encoder and decoder models from blob tensors.
            vae_encoder_blob_tensor (ov.Tensor): Pre-read compiled VAE encoder model blob tensor.
            vae_decoder_blob_tensor (ov.Tensor): Pre-read compiled VAE decoder model blob tensor.
            vae_decoder_config (AutoencoderKL.Config): VAE decoder configuration.
            device (str): Device on which inference will be done.
            kwargs: Device properties.
        )")
        .def("reshape", &ov::genai::AutoencoderKL::reshape, py::arg("batch_size"), py::arg("height"), py::arg("width"))
        .def(
            "compile",
            [](ov::genai::AutoencoderKL& self,
                const std::string& device,
                const py::kwargs& kwargs
            ) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                {
                    py::gil_scoped_release rel;
                    self.compile(device,  map);
                }
            },
            py::arg("device"), "device on which inference will be done",
            R"(
                Compiles the model.
                device (str): Device to run the model on (e.g., CPU, GPU).
                kwargs: Device properties.
            )")
        .def("decode", &ov::genai::AutoencoderKL::decode, py::call_guard<py::gil_scoped_release>(), py::arg("latent"))
        .def("encode", static_cast<ov::Tensor (ov::genai::AutoencoderKL::*)(ov::Tensor, std::shared_ptr<ov::genai::Generator>)>(&ov::genai::AutoencoderKL::encode), py::call_guard<py::gil_scoped_release>(), py::arg("image"), py::arg("generator"))
        .def("encode", static_cast<ov::Tensor (ov::genai::AutoencoderKL::*)(ov::Tensor)>(&ov::genai::AutoencoderKL::encode), py::call_guard<py::gil_scoped_release>(), py::arg("image"))
        .def("get_config", &ov::genai::AutoencoderKL::get_config)
        .def("get_vae_scale_factor", &ov::genai::AutoencoderKL::get_vae_scale_factor)
        .def("export_model",
            &ov::genai::AutoencoderKL::export_model,
            py::arg("export_path"),
            R"(
                Exports compiled models to a specified directory. Can significantly reduce model load time, especially for large models.
                export_path (os.PathLike): A path to a directory to export compiled models to.

                Use `blob_path` property to load previously exported models.
            )"
        );
}

void init_qwen2_5_vl(py::module_& m) {
    auto cls = py::class_<ov::genai::Qwen2_5_VLForConditionalGeneration>(m, "Qwen2_5_VLForConditionalGeneration", "Qwen2_5_VLForConditionalGeneration class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Qwen2_5_VLForConditionalGeneration>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Qwen2_5_VLForConditionalGeneration>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done");

    py::class_<ov::genai::Qwen2_5_VLForConditionalGeneration::Config>(cls, "Config")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::Qwen2_5_VLForConditionalGeneration::Config>(config_path);
        }), py::arg("config_path"))
        .def_readwrite("hidden_size", &ov::genai::Qwen2_5_VLForConditionalGeneration::Config::hidden_size);

    cls.def("reshape", &ov::genai::Qwen2_5_VLForConditionalGeneration::reshape, py::arg("batch_size"), py::arg("max_sequence_length"))
        .def("infer",
            [](ov::genai::Qwen2_5_VLForConditionalGeneration& self, const std::string& pos_prompt, const std::string& neg_prompt, bool do_classifier_free_guidance, int max_sequence_length) {
                py::gil_scoped_release rel;
                return self.infer(pos_prompt, neg_prompt, do_classifier_free_guidance, max_sequence_length);
            },
            py::arg("pos_prompt"), py::arg("neg_prompt"), py::arg("do_classifier_free_guidance"), py::arg("max_sequence_length"))
        .def("get_encoder_attention_mask", &ov::genai::Qwen2_5_VLForConditionalGeneration::get_encoder_attention_mask)
        .def("get_config", &ov::genai::Qwen2_5_VLForConditionalGeneration::get_config)
        .def("compile",
            [](ov::genai::Qwen2_5_VLForConditionalGeneration& self, const std::string& device, const py::kwargs& kwargs) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                self.compile(device, map);
            },
            py::arg("device"));
}

void init_qwen_image_transformer_2d_model(py::module_& m) {
    auto cls = py::class_<ov::genai::QwenImageTransformer2DModel>(m, "QwenImageTransformer2DModel", "QwenImageTransformer2DModel class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            return std::make_unique<ov::genai::QwenImageTransformer2DModel>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::QwenImageTransformer2DModel>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done");

    py::class_<ov::genai::QwenImageTransformer2DModel::Config>(cls, "Config")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::QwenImageTransformer2DModel::Config>(config_path);
        }), py::arg("config_path"))
        .def_readwrite("in_channels", &ov::genai::QwenImageTransformer2DModel::Config::in_channels)
        .def_readwrite("guidance_embeds", &ov::genai::QwenImageTransformer2DModel::Config::guidance_embeds)
        .def_readwrite("default_sample_size", &ov::genai::QwenImageTransformer2DModel::Config::default_sample_size);

    cls.def("get_config", &ov::genai::QwenImageTransformer2DModel::get_config)
        .def("reshape", &ov::genai::QwenImageTransformer2DModel::reshape, py::arg("batch_size"), py::arg("height"), py::arg("width"), py::arg("tokenizer_model_max_length"))
        .def("infer", &ov::genai::QwenImageTransformer2DModel::infer, py::call_guard<py::gil_scoped_release>(), py::arg("latent"), py::arg("timestep"))
        .def("set_hidden_states", &ov::genai::QwenImageTransformer2DModel::set_hidden_states, py::arg("tensor_name"), py::arg("tensor"))
        .def("compile",
            [](ov::genai::QwenImageTransformer2DModel& self, const std::string& device, const py::kwargs& kwargs) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                self.compile(device, map);
            },
            py::arg("device"));
}

void init_qwen3_vl(py::module_& m) {
    auto cls = py::class_<ov::genai::Qwen3VLForConditionalGeneration>(m, "Qwen3VLForConditionalGeneration", "Qwen3VLForConditionalGeneration class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Qwen3VLForConditionalGeneration>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::filesystem::path& vision_encoder_path,
            const std::filesystem::path& text_encoder_i2i_path
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Qwen3VLForConditionalGeneration>(root_dir, vision_encoder_path, text_encoder_i2i_path);
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("vision_encoder_path"), "Vision encoder directory",
        py::arg("text_encoder_i2i_path"), "Image conditioned language model directory")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            ScopedVar env_manager(pyutils::ov_tokenizers_module_path());
            return std::make_unique<ov::genai::Qwen3VLForConditionalGeneration>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done");

    py::class_<ov::genai::Qwen3VLForConditionalGeneration::Config>(cls, "Config")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::Qwen3VLForConditionalGeneration::Config>(config_path);
        }), py::arg("config_path"))
        .def_readwrite("hidden_size", &ov::genai::Qwen3VLForConditionalGeneration::Config::hidden_size)
        .def_readwrite("image_token_id", &ov::genai::Qwen3VLForConditionalGeneration::Config::image_token_id);

    py::class_<ov::genai::Qwen3VLForConditionalGeneration::VisionConfig>(cls, "VisionConfig")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::Qwen3VLForConditionalGeneration::VisionConfig>(config_path);
        }), py::arg("config_path"))
        .def_readwrite("hidden_size", &ov::genai::Qwen3VLForConditionalGeneration::VisionConfig::hidden_size)
        .def_readwrite("num_heads", &ov::genai::Qwen3VLForConditionalGeneration::VisionConfig::num_heads)
        .def_readwrite("in_channels", &ov::genai::Qwen3VLForConditionalGeneration::VisionConfig::in_channels)
        .def_readwrite("patch_size", &ov::genai::Qwen3VLForConditionalGeneration::VisionConfig::patch_size)
        .def_readwrite("temporal_patch_size", &ov::genai::Qwen3VLForConditionalGeneration::VisionConfig::temporal_patch_size)
        .def_readwrite("spatial_merge_size", &ov::genai::Qwen3VLForConditionalGeneration::VisionConfig::spatial_merge_size)
        .def_readwrite("num_position_embeddings", &ov::genai::Qwen3VLForConditionalGeneration::VisionConfig::num_position_embeddings)
        .def_readwrite("num_deepstack_layers", &ov::genai::Qwen3VLForConditionalGeneration::VisionConfig::num_deepstack_layers);

    cls.def("infer",
            [](ov::genai::Qwen3VLForConditionalGeneration& self, const std::string& prompt, int max_sequence_length) {
                py::gil_scoped_release rel;
                return self.infer(prompt, max_sequence_length);
            },
            py::arg("prompt"), py::arg("max_sequence_length"))
        .def("infer",
            [](ov::genai::Qwen3VLForConditionalGeneration& self, const std::string& prompt, const ov::Tensor& condition_image, int max_sequence_length, bool run_vision_tower) {
                py::gil_scoped_release rel;
                return self.infer(prompt, condition_image, max_sequence_length, run_vision_tower);
            },
            py::arg("prompt"), py::arg("condition_image"), py::arg("max_sequence_length"), py::arg("run_vision_tower") = true,
            "Set run_vision_tower=False only after infer() has encoded the same condition image.")
        .def("infer",
            [](ov::genai::Qwen3VLForConditionalGeneration& self, const std::string& prompt, const std::vector<ov::Tensor>& condition_images, int max_sequence_length, bool run_vision_tower) {
                py::gil_scoped_release rel;
                return self.infer(prompt, condition_images, max_sequence_length, run_vision_tower);
            },
            py::arg("prompt"), py::arg("condition_image"), py::arg("max_sequence_length"), py::arg("run_vision_tower") = true,
            "Set run_vision_tower=False only after infer() has encoded the same condition images.")
        .def("has_vision_tower", &ov::genai::Qwen3VLForConditionalGeneration::has_vision_tower)
        .def("get_image_pad_mask", &ov::genai::Qwen3VLForConditionalGeneration::get_image_pad_mask)
        .def("get_config", &ov::genai::Qwen3VLForConditionalGeneration::get_config)
        .def("get_vision_config", &ov::genai::Qwen3VLForConditionalGeneration::get_vision_config)
        .def("compile",
            [](ov::genai::Qwen3VLForConditionalGeneration& self, const std::string& device, const py::kwargs& kwargs) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                self.compile(device, map);
            },
            py::arg("device"));
}

void init_qwen_image21_transformer_2d_model(py::module_& m) {
    auto cls = py::class_<ov::genai::QwenImage21Transformer2DModel>(m, "QwenImage21Transformer2DModel", "QwenImage21Transformer2DModel class.")
        .def(py::init([](const std::filesystem::path& root_dir) {
            return std::make_unique<ov::genai::QwenImage21Transformer2DModel>(root_dir);
        }),
        py::arg("root_dir"), "Model root directory")
        .def(py::init([](
            const std::filesystem::path& root_dir,
            const std::string& device,
            const py::kwargs& kwargs
        ) {
            return std::make_unique<ov::genai::QwenImage21Transformer2DModel>(root_dir, device, pyutils::kwargs_to_any_map(kwargs));
        }),
        py::arg("root_dir"), "Model root directory",
        py::arg("device"), "Device on which inference will be done");

    py::class_<ov::genai::QwenImage21Transformer2DModel::Config>(cls, "Config")
        .def(py::init([](const std::filesystem::path& config_path) {
            return std::make_unique<ov::genai::QwenImage21Transformer2DModel::Config>(config_path);
        }), py::arg("config_path"))
        .def_readwrite("in_channels", &ov::genai::QwenImage21Transformer2DModel::Config::in_channels)
        .def_readwrite("out_channels", &ov::genai::QwenImage21Transformer2DModel::Config::out_channels)
        .def_readwrite("context_in_dim", &ov::genai::QwenImage21Transformer2DModel::Config::context_in_dim)
        .def_readwrite("attention_head_dim", &ov::genai::QwenImage21Transformer2DModel::Config::attention_head_dim)
        .def_readwrite("num_layers", &ov::genai::QwenImage21Transformer2DModel::Config::num_layers)
        .def_readwrite("axes_dims_rope", &ov::genai::QwenImage21Transformer2DModel::Config::axes_dims_rope);

    cls.def("get_config", &ov::genai::QwenImage21Transformer2DModel::get_config)
        .def("infer", &ov::genai::QwenImage21Transformer2DModel::infer, py::call_guard<py::gil_scoped_release>(), py::arg("latent"), py::arg("timestep"))
        .def("set_hidden_states", &ov::genai::QwenImage21Transformer2DModel::set_hidden_states, py::arg("tensor_name"), py::arg("tensor"))
        .def("has_prefix_cache",
            &ov::genai::QwenImage21Transformer2DModel::has_prefix_cache,
            "Whether the graph keeps the prefix keys/values in its state. Models exported before the prefix KV cache "
            "have no state and always process the whole joint sequence.")
        .def("set_cache_context",
            &ov::genai::QwenImage21Transformer2DModel::set_cache_context,
            py::arg("context"),
            "Makes the infer request of the given cache context the one that the inputs, the adapters and the "
            "inference apply to. Context 0 is the request created at compilation, the other ones are created on "
            "first use.")
        .def("reset_prefix_cache",
            &ov::genai::QwenImage21Transformer2DModel::reset_prefix_cache,
            "Empties the prefix KV cache of the current cache context, keeping the rest of its state (e.g. LoRA).")
        .def("compile",
            [](ov::genai::QwenImage21Transformer2DModel& self, const std::string& device, const py::kwargs& kwargs) {
                auto map = pyutils::kwargs_to_any_map(kwargs);
                py::gil_scoped_release rel;
                self.compile(device, map);
            },
            py::arg("device"));
}
