# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native genai-cli exporter of InternVL (internvl_chat) image-text-to-text models; the export is in export.py."""

from openvino_genai._cli.exporters.internvl_chat.export import InternVLChatExporter

__all__ = ["InternVLChatExporter"]
