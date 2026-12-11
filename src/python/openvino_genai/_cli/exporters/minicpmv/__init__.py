# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native genai-cli exporter of MiniCPM-V image-text-to-text models; the export is implemented in export.py."""

from openvino_genai._cli.exporters.minicpmv.export import MiniCPMVExporter

__all__ = ["MiniCPMVExporter"]
