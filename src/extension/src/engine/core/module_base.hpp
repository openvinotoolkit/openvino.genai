// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "pipeline/engine/core/module_base.hpp"

#include "engine/schema/module_spec.hpp"

namespace ov {
namespace pipeline {

void check_params_with_spec(const IBaseModuleDesc& module_desc, const ModuleSpec& spec);

/// Validates a module descriptor against its spec.
/// @param allow_undeclared_ports when true, input/output ports that the spec does not declare are
///        accepted. Control-flow modules (loop begin/end) expose a user-defined passthrough port
///        surface and opt into this; every other module keeps check_params_with_spec()'s strict
///        behaviour.
void check_module_spec(const IBaseModuleDesc& module_desc, const ModuleSpec& spec, bool allow_undeclared_ports);

}  // namespace pipeline
}  // namespace ov
