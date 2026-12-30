# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native genai-cli exporter of Qwen2-VL image-text-to-text models; the export is implemented in export.py."""

from openvino_genai._cli.exporters.qwen2_vl.export import Qwen2VLExporter

__all__ = ["Qwen2VLExporter"]
