// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "safetensors/safetensors_utils.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "openvino/core/except.hpp"

extern "C" {
#include "safetensors.h"
}

namespace ov::genai::safetensors_utils {

ov::element::Type safetensors_to_ov_element_type(int dtype) {
    switch (dtype) {
    case SAFETENSORS_F32:
        return ov::element::f32;
    case SAFETENSORS_F16:
        return ov::element::f16;
    case SAFETENSORS_BF16:
        return ov::element::bf16;
    case SAFETENSORS_I64:
        return ov::element::i64;
    case SAFETENSORS_I32:
        return ov::element::i32;
    default:
        OPENVINO_THROW("Not supported safetensors dtype: ", dtype);
    }
}

namespace {

// Safetensor file parser that deallocates temporary buffers automatically.
// Drop-in replacement for the third party safetensors_File struct.
struct AutoSafetensor : public safetensors_File {
    ~AutoSafetensor() {
        std::free(tensors);
        std::free(metadata);
    }
};

// Size of the 64-bit little-endian header length that starts a safetensors file.
constexpr size_t HEADER_LENGTH_BYTES = sizeof(uint64_t);

// a * b, throws on size_t overflow.
size_t checked_mul(size_t a, size_t b, const std::string& name) {
    OPENVINO_ASSERT(b == 0 || a <= std::numeric_limits<size_t>::max() / b,
                    "Safetensors tensor ", name, ": the byte size overflows");
    return a * b;
}

}  // namespace

ConstantMap safetensor_to_constant_map(const ov::Tensor& safetensor) {
    // safetensors_file_init doesn't check the buffer size: it reads the header length and the header as given in the
    // file, and takes the tensor offsets and shapes as they are. Check that the header fits the buffer before parsing,
    // and that every tensor lies in the payload after the header and has exactly the bytes of its shape and type.
    const size_t buffer_size = safetensor.get_byte_size();
    OPENVINO_ASSERT(buffer_size >= HEADER_LENGTH_BYTES,
                    "Cannot parse safetensor: ", buffer_size, " bytes is less than the header length field");
    uint64_t header_size = 0;
    std::memcpy(&header_size, safetensor.data(), HEADER_LENGTH_BYTES);
    OPENVINO_ASSERT(header_size <= buffer_size - HEADER_LENGTH_BYTES,
                    "Cannot parse safetensor: the header of ", header_size, " bytes exceeds the ", buffer_size,
                    " bytes buffer");

    AutoSafetensor safe_tensors_file{};
    // Intentionally discard const qualifier used as read only in safetensors_file_init
    auto safetensor_data = const_cast<char*>(safetensor.data<char>());
    OPENVINO_ASSERT(safetensors_file_init(safetensor_data, buffer_size, &safe_tensors_file) == nullptr,
        "Cannot parse safetensor as a Safetensors file format. Safetensors file format is supported only"
    );

    char* payload = safetensor_data + HEADER_LENGTH_BYTES + header_size;
    const size_t payload_size = buffer_size - HEADER_LENGTH_BYTES - header_size;

    ConstantMap tensors;
    for (int i = 0; i < safe_tensors_file.num_tensors; i++) {
        safetensors_TensorDescriptor tensor = safe_tensors_file.tensors[i];
        std::string name(tensor.name.ptr, tensor.name.ptr + tensor.name.len);
        auto type = safetensors_to_ov_element_type(tensor.dtype);

        OPENVINO_ASSERT(tensor.n_dimensions >= 0 && tensor.n_dimensions <= SAFETENSORS_MAX_DIM,
                        "Safetensors tensor ", name, ": invalid number of dimensions ", tensor.n_dimensions);
        ov::Shape shape;
        size_t byte_size = type.size();
        for (int d = 0; d < tensor.n_dimensions; ++d) {
            OPENVINO_ASSERT(tensor.shape[d] >= 0, "Safetensors tensor ", name, ": negative dimension ", tensor.shape[d]);
            shape.push_back(static_cast<size_t>(tensor.shape[d]));
            byte_size = checked_mul(byte_size, shape.back(), name);
        }

        const int64_t begin = tensor.begin_offset_bytes, end = tensor.end_offset_bytes;
        OPENVINO_ASSERT(begin >= 0 && begin <= end && static_cast<uint64_t>(end) <= payload_size,
                        "Safetensors tensor ", name, ": data offsets [", begin, ", ", end, ") are out of the ",
                        payload_size, " bytes of tensor data");
        OPENVINO_ASSERT(static_cast<uint64_t>(end - begin) == byte_size,
                        "Safetensors tensor ", name, ": data offsets [", begin, ", ", end, ") hold ", end - begin,
                        " bytes, the shape ", shape, " of ", type, " needs ", byte_size);
        void* ptr = payload + begin;     // FIXME: needs a non-constant pointer because Tensor doesn't accept a constant pointer

        auto constant =
            std::make_shared<ov::op::v0::Constant>(type, shape, ptr, nullptr);      // wraps existing memory, no ownership
        constant->get_rt_info()["__safetensors_buffer_holder"] = safetensor;    // to automatically deallocate underlying memory buffer when last constant that holds it is destroyed
        tensors[name] = constant;
    }
    return tensors;
}

ConstantMap read_safetensors(const std::filesystem::path& filename) {
    auto safetensor = ov::read_tensor_data(filename);
    return safetensor_to_constant_map(safetensor);
}

}  // namespace ov::genai::safetensors_utils
