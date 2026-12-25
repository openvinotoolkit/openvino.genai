# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native genai-cli exporter of Wan text-to-video pipelines; the export is implemented in export.py."""

from openvino_genai._cli.exporters.wan.export import WanExporter

__all__ = ["WanExporter"]
