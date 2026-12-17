// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace ov::genai {

/// Controls how a validating target pipeline exports hidden states to a paired draft.
enum class TargetHiddenExportMode {
    NONE,                           ///< Standalone draft (FastDraft): target exports no hidden states
    VALIDATION_WINDOW,              ///< MTP: target exports hidden states for the validation window
    SCHEDULED_WINDOW_WITH_PROGRESS  ///< EAGLE3 / DFlash: target exports hidden states and processed-token progress
};

/// Controls how a draft pipeline imports target hidden states and aligns its KV window.
enum class DraftHiddenImportMode {
    NONE,                         ///< Standalone draft (FastDraft): draft takes only token IDs / embeddings
    STEP_PAIRED_RETAINED_PREFIX,  ///< EAGLE3: 1st step imports retained/tree rows, 2nd..K use HS_INTERNAL
    STEP_PAIRED_LAST_ACCEPTED,    ///< MTP: 1st step imports make_mtp_draft_update_plan rows, 2nd..K use HS_INTERNAL
    BLOCK_WINDOW                  ///< DFlash: single-pass [target context_rows ; seed + mask block]
};

/// Controls how `multistep()` executes draft proposals per speculative iteration.
enum class DraftStepSchedule {
    AUTOREGRESSIVE_LOOP,       ///< FastDraft, EAGLE3 (chain or tree), MTP
    SINGLE_PASS_BLOCK_WINDOW   ///< DFlash block-window forward
};

/// Controls how `ModelRunner` populates `position_ids` on `ModelInputType::EMBEDDINGS`.
enum class DraftPositionMode {
    TARGET_POSITIONS,          ///< Use target/embedder M-RoPE positions when rank-3
    SEQUENTIAL_TEXT_POSITIONS  ///< Force rank-1 sequential text positions when draft lacks M-RoPE position_ids
};

/// Orthogonal speculative engine configuration replacing method-named boolean flags.
struct SpeculativeDecodingConfig {
    TargetHiddenExportMode target_hidden_export = TargetHiddenExportMode::NONE;
    DraftHiddenImportMode draft_hidden_import = DraftHiddenImportMode::NONE;
    DraftStepSchedule draft_step_schedule = DraftStepSchedule::AUTOREGRESSIVE_LOOP;
    DraftPositionMode draft_position_mode = DraftPositionMode::TARGET_POSITIONS;

    static constexpr SpeculativeDecodingConfig standalone() {
        return {};
    }

    static constexpr SpeculativeDecodingConfig eagle3(bool is_validation_target) {
        return is_validation_target
                   ? SpeculativeDecodingConfig{TargetHiddenExportMode::SCHEDULED_WINDOW_WITH_PROGRESS,
                                               DraftHiddenImportMode::NONE,
                                               DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                                               DraftPositionMode::TARGET_POSITIONS}
                   : SpeculativeDecodingConfig{TargetHiddenExportMode::NONE,
                                               DraftHiddenImportMode::STEP_PAIRED_RETAINED_PREFIX,
                                               DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                                               DraftPositionMode::TARGET_POSITIONS};
    }

    static constexpr SpeculativeDecodingConfig mtp(bool is_validation_target) {
        return is_validation_target
                   ? SpeculativeDecodingConfig{TargetHiddenExportMode::VALIDATION_WINDOW,
                                               DraftHiddenImportMode::NONE,
                                               DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                                               DraftPositionMode::TARGET_POSITIONS}
                   : SpeculativeDecodingConfig{TargetHiddenExportMode::NONE,
                                               DraftHiddenImportMode::STEP_PAIRED_LAST_ACCEPTED,
                                               DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                                               DraftPositionMode::SEQUENTIAL_TEXT_POSITIONS};
    }

    static constexpr SpeculativeDecodingConfig dflash(bool is_validation_target, bool embeddings_input) {
        return is_validation_target
                   ? SpeculativeDecodingConfig{TargetHiddenExportMode::SCHEDULED_WINDOW_WITH_PROGRESS,
                                               DraftHiddenImportMode::NONE,
                                               DraftStepSchedule::AUTOREGRESSIVE_LOOP,
                                               DraftPositionMode::TARGET_POSITIONS}
                   : SpeculativeDecodingConfig{TargetHiddenExportMode::NONE,
                                               DraftHiddenImportMode::BLOCK_WINDOW,
                                               DraftStepSchedule::SINGLE_PASS_BLOCK_WINDOW,
                                               embeddings_input ? DraftPositionMode::SEQUENTIAL_TEXT_POSITIONS
                                                                : DraftPositionMode::TARGET_POSITIONS};
    }
};

}  // namespace ov::genai
