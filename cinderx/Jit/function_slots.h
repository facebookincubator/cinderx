// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

namespace cinderx::jit {

// Report logical compilation ownership from the function or code GC slots.
// The patched types are process-global, so hooks are restored on unload.
void initJitGcSlots();

// Restore the original GC slots.
void shutdownJitGcSlots();

} // namespace cinderx::jit
