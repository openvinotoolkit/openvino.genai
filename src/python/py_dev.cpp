// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cstring>
#include <exception>
#include <memory>
#include <mutex>

#include "openvino/genai/dev/extension_export.hpp"
#include "openvino/genai/dev/extensions.hpp"
#include "openvino/genai/dev/generic_pipeline.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "openvino/runtime/tensor.hpp"
#include "py_utils.hpp"

namespace py = pybind11;

namespace {

// The canonical value set of the extension API is narrower than what ov::genai::AnyMap properties accept (that one also
// takes float, int, std::vector<float>, ...), and its tensors must come back as numpy views, so the dev module keeps its
// own ov::Any <-> Python conversion (any_to_py / any_map_to_dict below) instead of the generic one of py_utils.cpp.
//
// Input conversion. generate() inputs are built as non-owning views over the caller's buffers, so their lifetime is
// bounded by the caller's: a contiguous numpy array is viewed in place, a strided one is copied into `keepalive`, and
// `keepalive` lives until generate() returns (see the lifetime contract in init_dev() and generic_pipeline.hpp). The
// extension only reads the tensors during generate(); it must not keep a copy of the buffer past that call. Pipeline
// properties outlive the conversion (see ndarray_to_tensor), so they are copied into owning tensors instead.
struct InputContext {
    std::vector<py::object> keepalive;
    std::shared_ptr<std::exception_ptr> callback_error = std::make_shared<std::exception_ptr>();
};

ov::Tensor ndarray_to_tensor(const py::array& array, InputContext& ctx, bool owning = false);
ov::AnyMap dict_to_any_map(const py::dict& dict,
                           InputContext& ctx,
                           const std::string& path,
                           bool owning_tensors = false);

// The numpy dtype <-> ov::element::Type pairs of the canonical tensor set. ndarray_to_tensor below converts the inputs,
// element_type_to_dtype the output views.
ov::element::Type dtype_to_element_type(const py::dtype& dtype) {
    if (dtype.is(py::dtype::of<uint8_t>())) return ov::element::u8;
    if (dtype.is(py::dtype::of<int8_t>())) return ov::element::i8;
    if (dtype.is(py::dtype::of<uint16_t>())) return ov::element::u16;
    if (dtype.is(py::dtype::of<int16_t>())) return ov::element::i16;
    if (dtype.is(py::dtype::of<uint32_t>())) return ov::element::u32;
    if (dtype.is(py::dtype::of<int32_t>())) return ov::element::i32;
    if (dtype.is(py::dtype::of<uint64_t>())) return ov::element::u64;
    if (dtype.is(py::dtype::of<int64_t>())) return ov::element::i64;
    if (dtype.is(py::dtype::of<float>())) return ov::element::f32;
    if (dtype.is(py::dtype::of<double>())) return ov::element::f64;
    if (dtype.is(py::dtype::of<bool>())) return ov::element::boolean;
    if (dtype.attr("kind").cast<std::string>() == "f" && dtype.attr("itemsize").cast<int>() == 2) {
        return ov::element::f16;
    }
    throw py::type_error("unsupported numpy dtype for GenericPipeline: " + py::repr(dtype).cast<std::string>());
}

// A numpy scalar is the Python spelling of a canonical scalar: normalized exactly as the plain Python type would be, at
// any nesting depth (the list branch below would otherwise read an ndarray scalar as a tensor).
ov::Any numpy_scalar_to_any(const py::handle& scalar);

// Output conversion of an ov::AnyMap / a vector<ov::AnyMap> at any nesting depth: any_to_py below uses it for the nested
// map branches, so it is declared here and defined after any_to_py.
py::dict any_map_to_dict(const ov::AnyMap& map);

// `owning` false: the tensor is a view over `array` (or over the contiguous copy kept in `ctx`), valid only as long as
// `ctx` and the caller's array are. `owning` true: the bytes are copied into a tensor of its own, which stays valid
// after `ctx` is gone -- required wherever the tensor outlives the conversion.
ov::Tensor ndarray_to_tensor(const py::array& array, InputContext& ctx, bool owning) {
    py::array contiguous = py::array::ensure(array, py::array::c_style);
    if (!contiguous) {
        throw py::type_error("cannot convert array to a C-contiguous array");
    }
    const ov::element::Type element_type = dtype_to_element_type(contiguous.dtype());
    std::vector<size_t> shape(contiguous.shape(), contiguous.shape() + contiguous.ndim());
    const bool empty = contiguous.size() == 0;
    if (owning) {
        ov::Tensor tensor(element_type, ov::Shape(shape));
        if (!empty) {
            std::memcpy(tensor.data(), contiguous.data(), static_cast<size_t>(contiguous.nbytes()));
        }
        return tensor;
    }
    if (empty) {
        return ov::Tensor(element_type, ov::Shape(shape));
    }
    ctx.keepalive.push_back(contiguous);
    return ov::Tensor(element_type, ov::Shape(shape), const_cast<void*>(contiguous.data()));
}

ov::Any numpy_scalar_to_any(const py::handle& scalar) {
    const py::dtype dtype = scalar.attr("dtype");
    const std::string kind = dtype.attr("kind").cast<std::string>();
    if (kind == "b") {
        return ov::Any(scalar.attr("item")().cast<bool>());
    }
    if (kind == "u") {
        return ov::Any(scalar.attr("item")().cast<uint64_t>());
    }
    if (kind == "i") {
        return ov::Any(scalar.attr("item")().cast<int64_t>());
    }
    if (kind == "f") {
        return ov::Any(scalar.attr("item")().cast<double>());  // every floating width normalizes to double
    }
    // 'c' (complex), 'O' (object), 'S'/'U' (bytes/str), 'm'/'M' (timedelta/datetime), 'V' (void): none of them is a
    // canonical scalar, and the previous fallback silently narrowed each of them to a double. TypeError, like every other
    // value outside the canonical set, so the caller sees the offending type instead of a lossy conversion.
    throw py::type_error("unsupported numpy scalar dtype for GenericPipeline: " + py::repr(dtype).cast<std::string>());
}

py::dtype element_type_to_dtype(const ov::element::Type& type) {
    switch (type) {
    case ov::element::Type_t::u8: return py::dtype::of<uint8_t>();
    case ov::element::Type_t::i8: return py::dtype::of<int8_t>();
    case ov::element::Type_t::u16: return py::dtype::of<uint16_t>();
    case ov::element::Type_t::i16: return py::dtype::of<int16_t>();
    case ov::element::Type_t::u32: return py::dtype::of<uint32_t>();
    case ov::element::Type_t::i32: return py::dtype::of<int32_t>();
    case ov::element::Type_t::u64: return py::dtype::of<uint64_t>();
    case ov::element::Type_t::i64: return py::dtype::of<int64_t>();
    case ov::element::Type_t::f32: return py::dtype::of<float>();
    case ov::element::Type_t::f64: return py::dtype::of<double>();
    case ov::element::Type_t::boolean: return py::dtype::of<bool>();
    case ov::element::Type_t::f16: return py::dtype("float16");
    default:
        throw py::type_error("unsupported ov::Tensor element type for numpy: " + type.get_type_name());
    }
}

// Zero copy view; the capsule keeps the ov::Tensor (and therefore its buffer and allocator) alive, so the returned
// array stays valid after the chunk, the callback and the pipeline are gone.
py::object tensor_to_numpy(const ov::Tensor& tensor) {
    auto* holder = new ov::Tensor(tensor);
    py::capsule owner(holder, [](void* ptr) {
        delete static_cast<ov::Tensor*>(ptr);
    });
    std::vector<py::ssize_t> shape(tensor.get_shape().begin(), tensor.get_shape().end());
    std::vector<py::ssize_t> strides;
    for (const auto s : tensor.get_strides()) {
        strides.push_back(static_cast<py::ssize_t>(s));
    }
    return py::array(element_type_to_dtype(tensor.get_element_type()), shape, strides, tensor.data(), owner);
}

// The chunk of the streamer callback: a tensor it holds must own its memory, because the callback (and the result it
// returns) outlive generate(). A copy is only made where a tensor does not own its buffer already.
ov::Tensor owning_tensor(const ov::Tensor& tensor) {
    if (!tensor || tensor.is<ov::RemoteTensor>()) {
        return tensor;  // nothing to copy: empty, or the buffer lives outside the host
    }
    ov::Tensor copy(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(copy);
    return copy;
}

ov::AnyMap owning_chunk(const ov::AnyMap& map) {
    ov::AnyMap result;
    for (const auto& [key, value] : map) {
        if (value.is<ov::Tensor>()) {
            result.emplace(key, owning_tensor(value.as<ov::Tensor>()));
        } else if (value.is<std::vector<ov::Tensor>>()) {
            std::vector<ov::Tensor> tensors;
            for (const auto& tensor : value.as<std::vector<ov::Tensor>>()) {
                tensors.push_back(owning_tensor(tensor));
            }
            result.emplace(key, std::move(tensors));
        } else if (value.is<ov::AnyMap>()) {
            result.emplace(key, owning_chunk(value.as<ov::AnyMap>()));
        } else if (value.is<std::vector<ov::AnyMap>>()) {
            std::vector<ov::AnyMap> maps;
            for (const auto& map : value.as<std::vector<ov::AnyMap>>()) {
                maps.push_back(owning_chunk(map));
            }
            result.emplace(key, std::move(maps));
        } else {
            result.emplace(key, value);
        }
    }
    return result;
}

py::object any_to_py(const ov::Any& value) {
    if (value.empty()) return py::none();
    if (value.is<bool>()) return py::cast(value.as<bool>());
    if (value.is<int64_t>()) return py::cast(value.as<int64_t>());
    if (value.is<uint64_t>()) return py::cast(value.as<uint64_t>());
    if (value.is<double>()) return py::cast(value.as<double>());
    if (value.is<std::string>()) return py::cast(value.as<std::string>());
    if (value.is<ov::Tensor>()) return tensor_to_numpy(value.as<ov::Tensor>());
    if (value.is<std::vector<ov::Tensor>>()) {
        py::list list;
        for (const auto& t : value.as<std::vector<ov::Tensor>>()) list.append(tensor_to_numpy(t));
        return list;
    }
    if (value.is<std::vector<bool>>()) return py::cast(value.as<std::vector<bool>>());
    if (value.is<std::vector<int64_t>>()) return py::cast(value.as<std::vector<int64_t>>());
    if (value.is<std::vector<uint64_t>>()) return py::cast(value.as<std::vector<uint64_t>>());
    if (value.is<std::vector<double>>()) return py::cast(value.as<std::vector<double>>());
    if (value.is<std::vector<std::string>>()) return py::cast(value.as<std::vector<std::string>>());
    // Nested maps are converted with any_map_to_dict, not with py_utils.cpp: a tensor they hold must come back as a numpy
    // view here, not as an ov::Tensor.
    if (value.is<ov::AnyMap>()) return any_map_to_dict(value.as<ov::AnyMap>());
    if (value.is<std::vector<ov::AnyMap>>()) {
        py::list list;
        for (const auto& m : value.as<std::vector<ov::AnyMap>>()) list.append(any_map_to_dict(m));
        return list;
    }
    throw py::type_error(std::string("cannot convert GenericPipeline output to Python: unsupported stored type '") +
                         value.type_info().name() + "' (not in the canonical value set)");
}

// The Python dict an ov::AnyMap becomes: every value goes through any_to_py, so tensors at any nesting depth are numpy
// views and a value outside the canonical set throws TypeError (naming the type) instead of being silently dropped.
py::dict any_map_to_dict(const ov::AnyMap& map) {
    py::dict result;
    for (const auto& [key, value] : map) {
        result[py::str(key)] = any_to_py(value);
    }
    return result;
}

ov::genai::dev::GenericStreamerCallback wrap_callback(const py::object& callable, InputContext& ctx) {
    auto error = ctx.callback_error;
    // Python objects must only be destroyed with the GIL held.
    auto holder = std::shared_ptr<py::object>(new py::object(callable), [](py::object* obj) {
        py::gil_scoped_acquire gil;
        delete obj;
    });
    return [holder, error](const ov::AnyMap& chunk) -> ov::genai::StreamingStatus {
        py::gil_scoped_acquire gil;
        if (*error) {
            return ov::genai::StreamingStatus::CANCEL;
        }
        try {
            // A key the extension sends with a type outside the canonical set is a contract violation of that extension:
            // any_to_py throws TypeError (naming the type) instead of dropping the value from the callback's dict.
            py::dict py_chunk = any_map_to_dict(owning_chunk(chunk));
            py::object result = (*holder)(py_chunk);
            if (result.is_none()) {
                return ov::genai::StreamingStatus::RUNNING;
            }
            if (py::isinstance<ov::genai::StreamingStatus>(result)) {
                return result.cast<ov::genai::StreamingStatus>();
            }
            return result.cast<bool>() ? ov::genai::StreamingStatus::STOP : ov::genai::StreamingStatus::RUNNING;
        } catch (...) {
            *error = std::current_exception();
            return ov::genai::StreamingStatus::CANCEL;
        }
    };
}

// `owning` tensors governs numpy arrays nested anywhere in `obj` (see ndarray_to_tensor): properties outlive the
// conversion, generate() inputs do not.
ov::Any py_to_any(const py::handle& obj, InputContext& ctx, const std::string& path, bool owning_tensors = false) {
    py::module_ numpy = py::module_::import("numpy");
    if (obj.is_none()) {
        return ov::Any{};
    }
    if (py::isinstance<py::bool_>(obj)) {
        return ov::Any(obj.cast<bool>());
    }
    if (py::isinstance<py::int_>(obj)) {
        try {
            return ov::Any(obj.cast<int64_t>());
        } catch (const py::cast_error&) {
            return ov::Any(obj.cast<uint64_t>());
        }
    }
    if (py::isinstance<py::float_>(obj)) {
        return ov::Any(obj.cast<double>());
    }
    if (py::isinstance<py::str>(obj)) {
        return ov::Any(obj.cast<std::string>());
    }
    if (py::isinstance(obj, numpy.attr("ndarray"))) {
        return ov::Any(ndarray_to_tensor(obj.cast<py::array>(), ctx, owning_tensors));
    }
    if (py::isinstance(obj, numpy.attr("generic"))) {
        return numpy_scalar_to_any(obj);
    }
    if (py::isinstance<ov::Tensor>(obj)) {
        return ov::Any(obj.cast<ov::Tensor>());
    }
    if (py::isinstance<py::dict>(obj)) {
        return ov::Any(dict_to_any_map(obj.cast<py::dict>(), ctx, path, owning_tensors));
    }
    if (py::isinstance<py::list>(obj) || py::isinstance<py::tuple>(obj)) {
        py::sequence seq = obj.cast<py::sequence>();
        const auto n = seq.size();
        if (n == 0) {
            // No element to take the type from. Guessing (int64) would hand the extension a value the caller never wrote;
            // the previous silent narrowing is the kind of conversion the canonical set exists to rule out.
            throw py::type_error(path + ": an empty list has no element type; omit the argument or pass None");
        }
        bool all_bool = true, all_int = true, all_unsigned = true, all_number = true, all_str = true, all_dict = true,
             all_tensor = true;
        for (const auto& item : seq) {
            const bool is_numpy_scalar = py::isinstance(item, numpy.attr("generic"));

            const auto scalar_kind = [&]() -> char {
                if (py::isinstance<py::bool_>(item)) return 'b';
                if (py::isinstance<py::int_>(item)) return 'i';
                if (py::isinstance<py::float_>(item)) return 'f';
                if (is_numpy_scalar) return item.attr("dtype").attr("kind").cast<std::string>().at(0);
                return 'o';
            }();
            const bool is_bool = scalar_kind == 'b';
            const bool is_int = scalar_kind == 'i' || scalar_kind == 'u';
            const bool is_float = scalar_kind == 'f';
            all_bool &= is_bool;
            all_int &= is_int;
            // A pure unsigned list (numpy uint64 scalars, or none at all: `all_int` already rejects that case) keeps the
            // full uint64 range, exactly like the single scalar path; mixing it with signed integers would decide the
            // sign of the storage, so such a list goes through std::vector<int64_t> instead.
            all_unsigned &= is_int && scalar_kind == 'u';
            all_number &= (is_int || is_float);
            all_str &= py::isinstance<py::str>(item);
            all_dict &= py::isinstance<py::dict>(item);
            // A 0-d numpy array is a tensor like any other ndarray; a numpy scalar was normalized above.
            all_tensor &= (!is_numpy_scalar && py::isinstance(item, numpy.attr("ndarray"))) || py::isinstance<ov::Tensor>(item);
        }
        if (all_bool) return ov::Any(obj.cast<std::vector<bool>>());
        if (all_unsigned) return ov::Any(obj.cast<std::vector<uint64_t>>());
        if (all_int) return ov::Any(obj.cast<std::vector<int64_t>>());
        if (all_number) return ov::Any(obj.cast<std::vector<double>>());
        if (all_str) return ov::Any(obj.cast<std::vector<std::string>>());
        if (all_dict) {
            std::vector<ov::AnyMap> maps;
            size_t i = 0;
            for (const auto& item : seq) {
                maps.push_back(
                    dict_to_any_map(item.cast<py::dict>(), ctx, path + "[" + std::to_string(i++) + "]", owning_tensors));
            }
            return ov::Any(std::move(maps));
        }
        if (all_tensor) {
            std::vector<ov::Tensor> tensors;
            for (const auto& item : seq) {
                tensors.push_back(py_to_any(item, ctx, path, owning_tensors).as<ov::Tensor>());
            }
            return ov::Any(std::move(tensors));
        }
        throw py::type_error(path + ": list elements must all be of one canonical type");
    }
    if (PyCallable_Check(obj.ptr())) {
        return ov::Any(wrap_callback(py::reinterpret_borrow<py::object>(obj), ctx));
    }
    throw py::type_error(path + ": unsupported Python type '" + py::str(py::type::of(obj).attr("__name__")).cast<std::string>() +
                         "' (not in the canonical value set)");
}

ov::AnyMap dict_to_any_map(const py::dict& dict, InputContext& ctx, const std::string& path, bool owning_tensors) {
    ov::AnyMap result;
    for (const auto& item : dict) {
        const std::string key = py::str(item.first).cast<std::string>();
        result.emplace(key, py_to_any(item.second, ctx, path.empty() ? key : path + "." + key, owning_tensors));
    }
    return result;
}

ov::AnyMap kwargs_to_properties(const py::kwargs& kwargs) {
    // The properties are handed to the pipeline, which outlives this function: a tensor over the caller's numpy buffer
    // (or over the contiguous copy in `ctx`, released on return) would dangle. They are copied into owning tensors.
    InputContext ctx;
    ov::AnyMap result;
    for (const auto& item : kwargs) {
        const std::string key = py::str(item.first).cast<std::string>();
        const auto value = py::reinterpret_borrow<py::object>(item.second);
        if (key == "extensions") {
            // Not a canonical value: the public `extensions` property keeps the conversion every other pipeline uses.
            if (!py::isinstance<py::list>(value) && !py::isinstance<py::tuple>(value)) {
                throw py::type_error("properties.extensions must be a list");
            }
            result.merge(ov::genai::pybind::utils::properties_to_any_map({{key, py::list(value)}}));
            continue;
        }
        result.emplace(key, py_to_any(value, ctx, "properties." + key, /*owning_tensors=*/true));
    }
    return result;
}

}  // namespace

void init_dev(py::module_& main_module) {
    py::module_ m = main_module.def_submodule("dev", "Experimental extension API (openvino_genai.dev)");
    m.def(
        "add_extension",
        [](const std::filesystem::path& path) {
            py::gil_scoped_release release;
            ov::genai::dev::add_extension(path);
        },
        py::arg("library_path"),
        "Loads an OpenVINO runtime extension and / or a GenAI extension library. Repeated calls with the same path are no-ops.");
    m.def(
        "add_extension",
        [](const std::shared_ptr<ov::Extension>& extension) {
            ov::genai::dev::add_extension(extension);
        },
        py::arg("extension"));
    m.def(
        "add_extension",
        [](const std::vector<std::shared_ptr<ov::Extension>>& extensions) {
            ov::genai::dev::add_extension(extensions);
        },
        py::arg("extensions"));
    m.def(
        "export_model_with_extensions",
        [](const std::string& model_type,
           const std::filesystem::path& model_dir,
           const std::filesystem::path& output_dir,
           const py::dict& options,
           bool dry_run) -> py::object {
            InputContext ctx;
            const ov::AnyMap props = dict_to_any_map(options, ctx, "options");
            std::optional<ov::AnyMap> report;
            {
                py::gil_scoped_release release;
                report = ov::genai::dev::export_model_with_extensions(model_type, model_dir, output_dir, props, dry_run);
            }
            if (!report) {
                return py::none();
            }
            return any_map_to_dict(*report);
        },
        py::arg("model_type"),
        py::arg("model_dir"),
        py::arg("output_dir"),
        py::arg("options") = py::dict(),
        py::arg("dry_run") = false,
        "Converts a checkpoint of `model_type` with the loaded GenAI extension that declares it and returns the report "
        "(dict: `submodels`, `ov_extensions`), or None if no loaded extension declares `model_type`. `options` are the "
        "genai-cli export options by long name with '_'; the extension raises for options it does not support. "
        "dry_run only validates and describes the result.");

    m.def(
        "declared_model_types",
        []() {
            return ov::genai::dev::declared_model_types();
        },
        "The `model_type`s declared by the GenAI extensions loaded with add_extension(), sorted. Diagnostics only: it "
        "explains why export_model_with_extensions() returns None for a model type.");

    py::class_<ov::genai::dev::GenericPipeline>(m,
                                           "GenericPipeline",
                                           "Task agnostic pipeline served by an extension loaded with add_extension().\n\n"
                                           "Inputs and outputs of generate() are restricted to the canonical value set: None, "
                                           "bool, int, float, str, numpy arrays / ov::Tensor, lists of one canonical type, dicts "
                                           "and callables (inputs only); empty lists are rejected. Narrow integers and floats "
                                           "are normalized like the C++ API normalizes them (int -> int64, unsigned -> uint64, "
                                           "float -> double). Input "
                                           "tensors only borrow the caller's memory: numpy arrays are viewed in place (strided "
                                           "ones are copied for the duration of the call) and are only read while generate() "
                                           "runs, so the extension must not keep a reference to their buffer after it returns. "
                                           "Output tensors and streamer chunks own their memory through a capsule and stay "
                                           "valid after generate() returns.")
        .def(py::init([](const std::string& task_type,
                         const std::filesystem::path& models_path,
                         const std::string& device,
                         const py::kwargs& kwargs) {
                 auto props = kwargs_to_properties(kwargs);
                 py::gil_scoped_release release;
                 return std::make_unique<ov::genai::dev::GenericPipeline>(task_type, models_path, device, props);
             }),
             py::arg("task_type"),
             py::arg("models_path"),
             py::arg("device"))
        .def(py::init([](const std::filesystem::path& models_path, const std::string& device, const py::kwargs& kwargs) {
                 auto props = kwargs_to_properties(kwargs);
                 py::gil_scoped_release release;
                 return std::make_unique<ov::genai::dev::GenericPipeline>(models_path, device, props);
             }),
             py::arg("models_path"),
             py::arg("device"))
        .def("task_type", &ov::genai::dev::GenericPipeline::task_type)
        .def(
            "generate",
            [](ov::genai::dev::GenericPipeline& pipe, const py::object& inputs, const py::kwargs& kwargs) {
                InputContext ctx;
                ov::AnyMap in;
                if (!inputs.is_none()) {
                    if (!py::isinstance<py::dict>(inputs)) {
                        throw py::type_error("inputs must be a dict");
                    }
                    in = dict_to_any_map(inputs.cast<py::dict>(), ctx, "inputs");
                }
                for (auto& [key, value] : dict_to_any_map(kwargs, ctx, "inputs")) {
                    in[key] = value;
                }
                // `ctx` (and therefore the arrays / contiguous copies the input tensors borrow) outlives the call:
                // input tensors are only read while generate() runs, which is exactly the documented contract.
                ov::AnyMap out;
                {
                    py::gil_scoped_release release;
                    try {
                        out = pipe.generate(in);
                    } catch (...) {
                        py::gil_scoped_acquire gil;
                        if (*ctx.callback_error) {
                            std::rethrow_exception(*ctx.callback_error);
                        }
                        throw;
                    }
                }
                if (*ctx.callback_error) {
                    std::rethrow_exception(*ctx.callback_error);
                }
                return any_map_to_dict(out);
            },
            py::arg("inputs") = py::none(),
            "Runs the pipeline. Inputs: dict and / or keyword arguments restricted to canonical types "
            "(numpy arrays, str, int, float, bool, lists, dicts, callables).\n\n"
            "Input tensors borrow the caller's memory and are only read while generate() runs: the arrays passed here "
            "must not be mutated or resized by another thread before it returns, and the extension must not retain "
            "their buffer. The returned dict carries the canonical output types; numpy arrays in it are zero copy views "
            "that keep their ov::Tensor alive and stay valid after the pipeline is gone. A streamer callback receives "
            "chunks whose values are converted from the canonical scalar / tensor types only; a chunk key of any other "
            "type raises TypeError instead of being dropped.");
}
