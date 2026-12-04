// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Jit/hir/pass.h"

namespace cinderx::jit::hir {

// Handle calls to builtins that read the calling frame's namespaces, such as
// exec() or eval() without explicit globals and locals. JIT frames don't keep
// those namespaces up to date, so calls with a known positional argument count
// are surrounded with MaterializeFrameLocals and ClearFrameLocals, which store
// the frame's locals into it for the duration of the call. Calls that can't be
// rewritten (unknown argument counts, keyword arguments, or method calls) are
// rejected by throwing.
//
// Must run before Simplify, which can rewrite calls into forms that no longer
// expose the callee and argument count.
class CheckBannedCalls final : public Pass {
 public:
  CheckBannedCalls() : Pass("CheckBannedCalls") {}

  bool run(Function& func) override;

  static std::unique_ptr<CheckBannedCalls> factory() {
    return std::make_unique<CheckBannedCalls>();
  }
};

} // namespace cinderx::jit::hir
