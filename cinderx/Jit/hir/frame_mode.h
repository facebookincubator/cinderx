// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Jit/hir/function.h"

#include <optional>
#include <string>

namespace cinderx::jit::hir {

// Explain why `func` must set up its root interpreter frame on entry, or
// return nullopt if it could leave the frame uninitialized and unlinked while
// its body runs.
//
// A function can skip root frame setup when no code outside its compiled body
// can run while the body executes, so nothing can observe the missing frame,
// and when every way out of the body other than a normal return is a deopt,
// which builds the frame from metadata. `func` must be fully optimized: this
// inspects the final HIR, including refcount operations.
std::optional<std::string> lazyRootFrameBlocker(const Function& func);

} // namespace cinderx::jit::hir
