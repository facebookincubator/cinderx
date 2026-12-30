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

// Whether frames may stay unlinked while code outside the compiled body runs
// (see JitConfig::unlinked_frames).
inline bool unlinkedFramesEnabled() {
  return kLazyRootFramesSupported && getConfig().unlinked_frames;
}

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

// Explain why `func` must set up its root interpreter frame on entry even when
// the frame can be linked hidden (FrameMode::kHiddenRoot), or return nullopt.
// Unlike lazyRootFrameBlocker(), the body may run arbitrary code. What remains
// are features that read or own state in the root frame itself.
std::optional<std::string> hiddenRootFrameBlocker(const Function& func);

// Like lazyRootFrameBlocker(), but allows code outside the compiled body to
// run while the root frame is unlinked, at the cost of that code seeing the
// caller's frame (see JitConfig::unlinked_frames). Returns nullopt whenever
// lazyRootFrameBlocker() does. Otherwise still explains why `func` must link
// its frame if an instruction in it needs the frame (see
// unlinkedInstrBlocker()).
std::optional<std::string> unlinkedRootFrameBlocker(const Function& func);

// Explain why the frame that `instr` runs in must be linked even when code
// outside the compiled body may see the caller's frame instead (see
// JitConfig::unlinked_frames), or return nullopt if it needn't be. It must be
// linked if `instr`, or a runtime helper it calls, finds its own frame through
// the thread state, or if `instr` loads a builtin that reads the frame of its
// caller (globals(), locals(), vars(), dir(), eval() or exec()) by name. Such a
// builtin reached any other way, such as through an alias or the builtins
// module, sees the caller's frame.
std::optional<std::string> unlinkedInstrBlocker(const Instr& instr);

// Record whether sys._getframe reveals hidden frames. Calling the original
// directly from a function with a hidden root frame would hand CPython that
// frame, so selectFrameMode() uses FrameMode::kHiddenRoot only if it does.
void setGetframeRevealsHiddenFrames(bool reveals);

// Choose the frame mode to compile `func` with from the JIT config and
// the applicable frame blockers.
FrameMode selectFrameMode(const Function& func);

} // namespace cinderx::jit::hir
