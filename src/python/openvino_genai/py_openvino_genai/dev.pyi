"""
Experimental extension API (openvino_genai.dev)
"""
from __future__ import annotations
import collections.abc
import openvino._pyopenvino
import typing
__all__: list[str] = ['GenericPipeline', 'add_extension', 'declared_model_types', 'export_model_with_extensions']
class GenericPipeline:
    """
    Task agnostic pipeline served by an extension loaded with add_extension().
    
    Inputs and outputs of generate() are restricted to the canonical value set: None, bool, int, float, str, numpy arrays / ov::Tensor, lists of one canonical type, dicts and callables (inputs only). Narrow integers and floats are normalized like the C++ API normalizes them (int -> int64, unsigned -> uint64, float -> double). Input tensors only borrow the caller's memory: numpy arrays are viewed in place (strided ones are copied for the duration of the call) and are only read while generate() runs, so the extension must not keep a reference to their buffer after it returns. Output tensors and streamer chunks own their memory through a capsule and stay valid after generate() returns.
    """
    @typing.overload
    def __init__(self, task_type: str, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        ...
    @typing.overload
    def __init__(self, models_path: os.PathLike | str | bytes, device: str, **kwargs) -> None:
        ...
    def generate(self, inputs: typing.Any = None, **kwargs) -> dict:
        """
        Runs the pipeline. Inputs: dict and / or keyword arguments restricted to canonical types (numpy arrays, str, int, float, bool, lists, dicts, callables).
        
        Input tensors borrow the caller's memory and are only read while generate() runs: the arrays passed here must not be mutated or resized by another thread before it returns, and the extension must not retain their buffer. The returned dict carries the canonical output types; numpy arrays in it are zero copy views that keep their ov::Tensor alive and stay valid after the pipeline is gone. A streamer callback receives chunks whose values are converted from the canonical scalar / tensor types only; a chunk key of any other type raises TypeError instead of being dropped.
        """
    def task_type(self) -> str:
        ...
def add_extension(library_path: os.PathLike | str | bytes) -> None:
    """
    Loads an OpenVINO runtime extension and / or a GenAI extension library. A GenAI extension (one that exports `ov_genai_query_extension`) is loaded once per file: repeated calls with the same file are no-ops. Any other library is handed to the OpenVINO Core exactly as it was given, so the Core decides what is a duplicate.
    """
def declared_model_types() -> list[str]:
    """
    The `model_type`s declared by the GenAI extensions loaded with add_extension(), sorted. Diagnostics only: it explains why export_model_with_extensions() returns None for a model type.
    """
def export_model_with_extensions(model_type: str, model_dir: os.PathLike | str | bytes, output_dir: os.PathLike | str | bytes, options: dict = {}, dry_run: bool = False) -> typing.Any:
    """
    Converts a checkpoint of `model_type` with the loaded GenAI extension that declares it and returns the report (dict: `submodels`, `ov_extensions`), or None if no loaded extension declares `model_type`. `options` are the genai-cli export options by long name with '_'; the extension raises for options it does not support. dry_run only validates and describes the result.
    """
