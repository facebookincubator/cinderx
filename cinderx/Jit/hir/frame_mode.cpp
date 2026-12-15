// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/frame_mode.h"

#include "cinderx/Common/code.h"
#include "cinderx/Common/log.h"
#include "cinderx/Jit/hir/instr_effects.h"

#include <fmt/format.h>

namespace cinderx::jit::hir {

namespace {

std::optional<std::string> instrBlocker(const Instr& instr) {
  switch (instr.opcode()) {
    case Opcode::kLoadFrame:
      // Sets up the root frame itself.
      return std::nullopt;
    case Opcode::kUpdatePrevInstr:
      // Only records where execution is for an observer of the frame, and
      // nothing observes a frame that isn't linked.
      return std::nullopt;
    case Opcode::kBeginInlinedFunction:
      if (!static_cast<const BeginInlinedFunction&>(instr).lazyFrames()) {
        return "an inlined function needs its frame linked";
      }
      return std::nullopt;
    case Opcode::kEndInlinedFunction:
      if (!static_cast<const EndInlinedFunction&>(instr).lazyFrames()) {
        return "an inlined function needs its frame linked";
      }
      return std::nullopt;
    case Opcode::kRunPeriodicTasks:
      // rt::runPeriodicTasksWithRootFrame() links the root frame for as long
      // as pending work runs.
      return std::nullopt;
    default:
      break;
  }
  if (hasArbitraryExecution(instr)) {
    return fmt::format("{} can run arbitrary code", instr.opname());
  }
  return std::nullopt;
}

} // namespace

std::optional<std::string> lazyRootFrameBlocker(const Function& func) {
  if (func.code == nullptr) {
    return "no code object";
  }
  if (func.code->co_flags & kCoFlagsAnyGenerator) {
    return "generators and coroutines own their frame";
  }
  if (numCellvars(func.code) > 0 || numFreevars(func.code) > 0) {
    return "cell and free variables live in the frame";
  }
  for (const auto& block : func.cfg.blocks) {
    for (const auto& instr : block) {
      if (auto blocker = instrBlocker(instr)) {
        return blocker;
      }
    }
  }
  return std::nullopt;
}

FrameMode selectFrameMode(const Function& func) {
  if (!kLazyRootFramesSupported || !getConfig().no_frames) {
    return FrameMode::kFramed;
  }
  if (auto blocker = lazyRootFrameBlocker(func)) {
    JIT_DLOG("{} keeps its root frame: {}", func.fullname, *blocker);
    return FrameMode::kFramed;
  }
  return FrameMode::kLazyRoot;
}

} // namespace cinderx::jit::hir
