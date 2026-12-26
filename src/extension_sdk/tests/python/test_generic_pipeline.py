# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GenericPipeline / add_extension Python tests using the mock GenAI extension.

Environment:
  MOCK_EXT_DIR      directory with the mock_* fixtures (genai_ext_fixtures)
  OV_GENAI_PY_DIR   directory containing py_openvino_genai (defaults to the openvino_genai package)
  OPENVINO_LIB_PATHS  Windows only: directories of the OpenVINO libraries (set by setupvars)
"""

import gc
import os
import pathlib
import sys
import tempfile
import threading
import unittest

import numpy as np

# On Windows the built extension and libopenvino_genai.dll are found through the DLL search path, not PATH.
if hasattr(os, "add_dll_directory"):
    for _dir in os.environ.get("OPENVINO_LIB_PATHS", "").split(os.pathsep):
        if _dir and os.path.isdir(_dir):
            os.add_dll_directory(_dir)

if os.environ.get("OV_GENAI_PY_DIR"):
    sys.path.insert(0, os.environ["OV_GENAI_PY_DIR"])
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(os.environ["OV_GENAI_PY_DIR"])
    import py_openvino_genai as ov_genai
else:
    import openvino_genai as ov_genai

MOCK_EXT_DIR = os.environ["MOCK_EXT_DIR"]


def mock_path(name):
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    return os.path.join(MOCK_EXT_DIR, name + suffix)


def model_dir(name, task="ext_echo"):
    path = os.path.join(tempfile.gettempdir(), f"genai_ext_py_{os.getpid()}", name)
    os.makedirs(path, exist_ok=True)
    if task:
        with open(os.path.join(path, "openvino_genai_pipeline.json"), "w") as f:
            f.write('{"task": "%s"}' % task)
    return path


class GenericPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ov_genai.dev.add_extension(mock_path("mock_ok"))

    def test_add_extension_idempotent(self):
        ov_genai.dev.add_extension(mock_path("mock_ok"))
        ov_genai.dev.add_extension(mock_path("mock_ok"))

    def test_add_extension_rejects_bad_library(self):
        # A library with no entry of its own goes to the OpenVINO Core (D5), whose loader refuses it.
        with self.assertRaises(RuntimeError):
            ov_genai.dev.add_extension(mock_path("mock_no_entry"))
        with self.assertRaisesRegex(RuntimeError, "SPI version mismatch"):
            ov_genai.dev.add_extension(mock_path("mock_bad_spi"))

    def test_add_extension_takes_a_library_path_only(self):
        """add_extension() accepts a library path and nothing else: an ov::Extension object is registered through the
        `extensions` property of a pipeline, and the object overloads of the C++ API have no Python counterpart."""
        with self.assertRaises(TypeError):
            ov_genai.dev.add_extension([])  # a list of ov::Extension objects used to be an overload
        with self.assertRaises(TypeError):
            ov_genai.dev.add_extension()

    def test_task_and_properties(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("props"), "GPU", cache_dir="./c", depth=3)
        self.assertEqual(pipe.task_type(), "ext_echo")
        out = pipe.generate()
        self.assertEqual(out["device"], "GPU@props")
        self.assertEqual(out["prop_keys"], ["cache_dir", "depth"])
        pipe2 = ov_genai.dev.GenericPipeline("ext_echo", model_dir("props2"), "CPU")
        self.assertEqual(pipe2.task_type(), "ext_echo")

    def test_numpy_property_is_an_owning_tensor(self):
        """A numpy array passed as a property must not borrow the caller's buffer: the conversion context is gone once
        the constructor returns, and the pipeline outlives it. Both the top level properties and the arrays nested in
        one are checked: the extension reads them back after the constructor returned, and the caller's arrays are
        overwritten in place afterwards, so a borrowed view would echo the new (or the freed) bytes instead of the
        original ones."""
        strided = np.arange(16, dtype=np.float32)[::2]
        contiguous = np.arange(4, dtype=np.float32) + 100.0
        nested_strided = np.arange(8, dtype=np.float32)[::2]
        nested_contiguous = np.arange(3, dtype=np.float32) + 200.0
        original = {
            name: arr.copy()
            for name, arr in [
                ("weights", strided),
                ("scale", contiguous),
                ("cfg.w", nested_strided),
                ("cfg.c", nested_contiguous),
            ]
        }
        pipe = ov_genai.dev.GenericPipeline(
            model_dir("np_props"),
            "CPU",
            weights=strided,
            scale=contiguous,
            cfg={"w": nested_strided, "c": nested_contiguous},
            depth=2,
        )
        self.assertEqual(pipe.task_type(), "ext_echo")
        self.assertEqual(pipe.generate()["prop_keys"], ["cfg", "depth", "scale", "weights"])

        # The caller's buffers are reused for other data once the properties have been handed over.
        for arr in (strided, contiguous, nested_strided, nested_contiguous):
            arr[:] = -1.0
        del strided, contiguous, nested_strided, nested_contiguous
        gc.collect()

        # Every property, top level and nested, still holds the bytes it had when the pipeline was constructed.
        out = pipe.generate(echo_prop="weights", echo_nested_prop="cfg.w")
        np.testing.assert_array_equal(out["echo_prop"], original["weights"])
        np.testing.assert_array_equal(out["echo_nested_prop"], original["cfg.w"])
        out = pipe.generate(echo_prop="scale", echo_nested_prop="cfg.c")
        np.testing.assert_array_equal(out["echo_prop"], original["scale"])
        np.testing.assert_array_equal(out["echo_nested_prop"], original["cfg.c"])

    def test_no_provider(self):
        with self.assertRaisesRegex(RuntimeError, "needs a task_type or .openvino_genai_pipeline.json."):
            ov_genai.dev.GenericPipeline(model_dir("none", task=None), "CPU")

    def test_scalar_and_container_conversion(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("conv"), "CPU")
        out = pipe.generate(
            {
                "i": 7,
                "f": 1.5,
                "b": True,
                "s": "txt",
                "np_i": np.int32(5),
                "vi": [1, 2],
                "vd": [1, 2.5],
                "vs": ["a"],
                "m": {"inner": 3},
                "vm": [{"k": 1}],
            },
        )
        self.assertEqual(out["type_of_i"], "int64")
        self.assertEqual(out["type_of_f"], "double")
        self.assertEqual(out["type_of_b"], "bool")
        self.assertEqual(out["type_of_np_i"], "int64")
        self.assertEqual(out["type_of_vi"], "vec_int64")
        self.assertEqual(out["type_of_vd"], "vec_double")
        self.assertEqual(out["type_of_vs"], "vec_string")
        self.assertEqual(out["type_of_m"], "map")
        self.assertEqual(out["type_of_vm"], "vec_map")
        self.assertEqual(out["i"], 7)
        self.assertEqual(out["m"], {"inner": 3})
        self.assertEqual(out["vm"], [{"k": 1}])

    def test_numpy_input_is_a_tensor(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("np"), "CPU")
        arr = np.arange(12, dtype=np.uint8).reshape(3, 4)
        out = pipe.generate(x=arr)
        self.assertEqual(out["type_of_x"], "tensor")
        # strided input is made contiguous and still converted
        out = pipe.generate(x=arr[:, ::2])
        self.assertEqual(out["type_of_x"], "tensor")

    def test_output_numpy_zero_copy_and_outlives_pipeline(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("out"), "CPU")
        out = pipe.generate(make_tensor=16)
        del pipe
        gc.collect()
        arr = out["tensor"]
        self.assertEqual(arr.dtype, np.float32)
        np.testing.assert_array_equal(arr, np.arange(16, dtype=np.float32))
        self.assertFalse(arr.flags.owndata)

    def test_passthrough_output_does_not_borrow_input(self):
        """The input tensor is a view of the numpy buffer (or of the contiguous copy that dies with the call), so an
        output the extension returns as is must be detached from it before the call returns."""
        pipe = ov_genai.dev.GenericPipeline(model_dir("passthrough"), "CPU")
        arr = np.arange(8, dtype=np.float32)
        out = pipe.generate(x=arr)
        self.assertFalse(np.shares_memory(out["x"], arr))
        out = pipe.generate(x=arr[::2])  # strided: the contiguous copy dies with the call
        gc.collect()
        np.testing.assert_array_equal(out["x"], [0, 2, 4, 6])

    def test_nested_passthrough_output_does_not_borrow_input(self):
        """A tensor inside an output map, or inside a list of maps, is detached like a top level one: the echo runner
        returns the input dict as is, so a nested output would otherwise be a view of the caller's buffer."""
        pipe = ov_genai.dev.GenericPipeline(model_dir("nested_passthrough"), "CPU")
        arr = np.arange(8, dtype=np.float32)
        out = pipe.generate(m={"y": arr}, vm=[{"y": arr}])
        self.assertFalse(np.shares_memory(out["m"]["y"], arr))
        self.assertFalse(np.shares_memory(out["vm"][0]["y"], arr))

    def test_nested_input_echoed_to_top_level_output_does_not_borrow(self):
        """The echo runner answers `nested_tensor` with the tensor of the map it was given: the ranges of an input one
        level down are borrowed as well."""
        pipe = ov_genai.dev.GenericPipeline(model_dir("nested_input_echo"), "CPU")
        arr = np.arange(8, dtype=np.float32)
        out = pipe.generate(nested_map={"y": arr}, nested_tensor=True)
        self.assertFalse(np.shares_memory(out["tensor"], arr))
        np.testing.assert_array_equal(out["tensor"], arr)

    def test_chunk_does_not_borrow_input(self):
        """The mock streams the `chunk` template as it is, so its tensor is the input tensor: the chunk the callback
        keeps must hold a copy of the memory instead."""
        pipe = ov_genai.dev.GenericPipeline(model_dir("chunk_passthrough"), "CPU")
        chunks = []

        def cb(chunk):
            chunks.append(chunk)
            return True

        arr = np.arange(4, dtype=np.float32)
        pipe.generate(chunk={"t": arr}, video_streamer=cb)
        self.assertEqual(len(chunks), 1)
        arr[...] = -1
        np.testing.assert_array_equal(chunks[0]["t"], [0, 1, 2, 3])

    def test_extensions_property(self):
        """`extensions` keeps the conversion every other pipeline uses for that property: a list of paths or pathlib
        paths, not a canonical value."""
        for value in (mock_path("mock_ok"), pathlib.Path(mock_path("mock_ok"))):
            pipe = ov_genai.dev.GenericPipeline(model_dir("extprop"), "CPU", extensions=[value])
            self.assertEqual(pipe.generate()["prop_keys"], [])
        with self.assertRaisesRegex(TypeError, "extensions must be a list"):
            ov_genai.dev.GenericPipeline(model_dir("extprop"), "CPU", extensions="x.so")

    def test_empty_tensor_dropped(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("empty"), "CPU")
        self.assertNotIn("empty", pipe.generate(empty_tensor=True))

    def test_non_canonical_inputs_rejected(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("bad"), "CPU")
        with self.assertRaisesRegex(TypeError, "inputs.x: unsupported Python type 'object'"):
            pipe.generate(x=object())
        with self.assertRaisesRegex(TypeError, "inputs.m.deep"):
            pipe.generate(m={"deep": object()})
        with self.assertRaisesRegex(TypeError, "inputs must be a dict"):
            pipe.generate([1, 2])
        # A numpy scalar outside b/u/i/f is not in the canonical set: TypeError naming the dtype, not a lossy narrowing
        # to double (the previous fallback turned np.complex64 into its real part).
        with self.assertRaisesRegex(TypeError, "unsupported numpy scalar dtype"):
            pipe.generate(z=np.complex64(1 + 2j))
        with self.assertRaisesRegex(TypeError, "unsupported numpy scalar dtype"):
            pipe.generate(z=np.datetime64("2026-01-01"))
        # An empty list has no element type: guessing one (int64, never produced by this conversion for a C++ caller)
        # would hand the extension a value the caller never wrote.
        with self.assertRaisesRegex(TypeError, "inputs.x: an empty list has no element type"):
            pipe.generate(x=[])
        with self.assertRaisesRegex(TypeError, "inputs.m.v: an empty list"):
            pipe.generate(m={"v": ()})

    def test_extension_exception_translated(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("throw"), "CPU")
        with self.assertRaisesRegex(RuntimeError, "boom 42"):
            pipe.generate(throw="boom 42")
        pipe.generate(k=1)

    def test_streaming_callback(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("stream"), "CPU")
        chunks, ended = [], []

        def cb(chunk):
            if "video" in chunk:
                chunks.append(int(chunk["video"].flat[0]))
            if "end" in chunk:
                ended.append(chunk["end"])

        out = pipe.generate(stream=3, video_streamer=cb)
        self.assertEqual(chunks, [0, 1, 2])
        self.assertEqual(ended, [True])
        self.assertEqual(out["chunks_sent"], 3)

    def test_streaming_stop_and_cancel(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("stop"), "CPU")
        for status in (ov_genai.StreamingStatus.STOP, ov_genai.StreamingStatus.CANCEL, True):
            seen = []

            def cb(chunk, status=status):
                if "video" in chunk:
                    seen.append(1)
                    if len(seen) == 2:
                        return status
                return ov_genai.StreamingStatus.RUNNING

            out = pipe.generate(stream=10, video_streamer=cb)
            self.assertEqual(len(seen), 2)
            self.assertEqual(out["chunks_sent"], 2)

    def test_exception_in_callback_propagates(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("cbexc"), "CPU")

        def cb(chunk):
            raise ValueError("callback failed")

        with self.assertRaisesRegex(ValueError, "callback failed"):
            pipe.generate(stream=3, video_streamer=cb)
        pipe.generate(k=1)

    def test_streamer_chunk_values_are_any_to_py_converted(self):
        """Every chunk value goes through any_to_py: nested maps, uint64, bool, str and vector<Tensor> come out as their
        Python counterparts. The mock streams the `chunk` map unchanged, so this is the conversion of one chunk."""
        pipe = ov_genai.dev.GenericPipeline(model_dir("chunktypes"), "CPU")
        seen = []

        def cb(chunk):
            seen.append(chunk)

        tensor = np.arange(4, dtype=np.float32).reshape(2, 2)
        out = pipe.generate(
            video_streamer=cb,
            chunk={
                "i": 7,
                "u": 2**63 + 1,
                "f": 1.5,
                "b": True,
                "s": "txt",
                "t": tensor,
                "nested": {"deep": {"d": 2.5}},
                "vm": [{"k": 1}],
            },
        )
        self.assertEqual(len(seen), 1)
        chunk = seen[0]
        self.assertNotIn("chunk", out)  # the template is not echoed back either
        self.assertNotIn("video_streamer", out)  # the callback itself is never echoed back
        self.assertEqual(
            {k: type(v) for k, v in chunk.items() if k != "t"},
            {"i": int, "u": int, "f": float, "b": bool, "s": str, "nested": dict, "vm": list},
        )
        self.assertEqual(chunk["i"], 7)
        self.assertEqual(chunk["u"], 2**63 + 1)  # beyond int64: the canonical uint64_t slot survives the conversion
        self.assertEqual(chunk["f"], 1.5)
        self.assertIs(chunk["b"], True)
        self.assertEqual(chunk["s"], "txt")
        self.assertIsInstance(chunk["t"], np.ndarray)  # vector<Tensor> became a list of numpy views, not a list of Any
        self.assertEqual(chunk["t"].dtype, np.float32)
        np.testing.assert_array_equal(chunk["t"], tensor)
        self.assertEqual(chunk["nested"], {"deep": {"d": 2.5}})  # every nesting level went through any_to_py
        self.assertIsInstance(chunk["nested"]["deep"], dict)
        self.assertEqual(chunk["vm"], [{"k": 1}])

    def test_streamer_callback_receives_canonical_chunk_types(self):
        """Every key of the streamed chunk reaches the callback, the caller's own state (`end`) is not mixed into one
        chunk value, and the pipeline stays usable afterwards."""
        pipe = ov_genai.dev.GenericPipeline(model_dir("chunkmap"), "CPU")
        chunks = []

        def cb(chunk):
            chunks.append(chunk)

        out = pipe.generate(stream=2, video_streamer=cb, chunk={"i": 1, "nested": {"k": {"u": 7}}, "u": np.uint64(9)})
        self.assertEqual(out["chunks_sent"], 2)
        streamed = [c for c in chunks if "video" in c]  # the end marker carries no video tensor
        self.assertEqual(len(streamed), 2)
        for chunk in streamed:
            # Every default key is still there, and every key of the template: none dropped, none invented.
            self.assertEqual(set(chunk), {"video", "i", "nested", "u"})
            self.assertEqual(chunk["i"], 1)
            self.assertEqual(chunk["nested"], {"k": {"u": 7}})
            self.assertEqual(chunk["u"], 9)
        # The last callback of a finished stream carries the end marker alone.
        self.assertEqual([chunk for chunk in chunks if "end" in chunk], [{"end": True}])
        pipe.generate(make_tensor=2)  # the pipeline is still usable afterwards

    def test_streamer_chunk_overrides_the_default_video_tensor(self):
        """The default chunk is a u8 {1,1,1,2,2} tensor under "video"; keys of `chunk` replace it for streamed chunks."""
        pipe = ov_genai.dev.GenericPipeline(model_dir("chunkvideo"), "CPU")
        chunks = []

        def cb(chunk):
            chunks.append(chunk)

        pipe.generate(stream=2, video_streamer=cb)
        video = [c["video"] for c in chunks if "video" in c]
        self.assertEqual(len(video), 2)
        for chunk in video:
            self.assertEqual(chunk.shape, (1, 1, 1, 2, 2))
            self.assertEqual(chunk.dtype, np.uint8)

        chunks.clear()
        pipe.generate(stream=2, video_streamer=cb, chunk={"video": np.zeros((1, 3), dtype=np.int64)})
        video = [c["video"] for c in chunks if "video" in c]
        self.assertEqual(len(video), 2)
        for chunk in video:
            self.assertEqual(chunk.shape, (1, 3))
            self.assertEqual(chunk.dtype, np.int64)

    def test_uint64_and_vector_tensor_inputs(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("u64"), "CPU")
        big = 2**63 + 5  # does not fit int64_t: the canonical uint64_t slot
        out = pipe.generate(u=big, vt=[np.zeros(2, dtype=np.float32), np.ones((1, 3), dtype=np.int64)])
        self.assertEqual(out["type_of_u"], "uint64")
        self.assertEqual(out["u"], big)
        self.assertEqual(out["type_of_vt"], "other")  # the echo's type_name() has no vector<Tensor> slot
        self.assertEqual(len(out["vt"]), 2)
        self.assertTrue(all(isinstance(t, np.ndarray) for t in out["vt"]))
        np.testing.assert_array_equal(out["vt"][0], np.zeros(2, dtype=np.float32))
        np.testing.assert_array_equal(out["vt"][1], np.ones((1, 3), dtype=np.int64))

    def test_numpy_scalar_in_a_list_is_normalized_not_a_tensor(self):
        """np.int64 inside a list is the Python spelling of an int: the list stays a vector, not a vector<Tensor>."""
        pipe = ov_genai.dev.GenericPipeline(model_dir("nplist"), "CPU")
        out = pipe.generate(
            vi=[np.int64(1), np.int64(2)], vu=[np.uint64(3), np.uint64(4)], vf=[np.float32(1.5), np.float32(2.5)]
        )
        self.assertEqual(out["type_of_vi"], "vec_int64")
        self.assertEqual(out["vi"], [1, 2])
        # An all unsigned list keeps the full uint64 range, exactly like a single np.uint64 scalar (see u above); a signed
        # element decides the sign of the storage, so a mixed list goes through vector<int64_t> instead.
        self.assertEqual(out["type_of_vu"], "vec_uint64")
        self.assertEqual(out["vu"], [3, 4])
        big = 2**63 + 5  # does not fit int64_t
        self.assertEqual(pipe.generate(vu=[np.uint64(big)])["vu"], [big])
        self.assertEqual(pipe.generate(vu=[np.uint64(1), np.int64(2)])["type_of_vu"], "vec_int64")
        self.assertEqual(out["type_of_vf"], "vec_double")
        self.assertEqual(out["vf"], [1.5, 2.5])

    def test_generate_releases_gil(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("gil"), "CPU")
        results = []

        def worker():
            for _ in range(20):
                results.append(pipe.generate(make_tensor=8)["tensor"].sum())

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 80)
        self.assertTrue(all(r == 28 for r in results))


if __name__ == "__main__":
    unittest.main()
