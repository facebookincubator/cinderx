// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/define.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/hir/function.h"

#include <optional>
#include <string>

namespace cinderx::jit::hir {

// Whether this build can compile functions with FrameMode::kLazyRoot.
inline constexpr bool kLazyRootFramesSupported = CINDER_LAZY_ROOT_FRAMES;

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

// Choose the frame mode to compile `func` with, from the JIT config and
// lazyRootFrameBlocker().
FrameMode selectFrameMode(const Function& func);

} // namespace cinderx::jit::hir
