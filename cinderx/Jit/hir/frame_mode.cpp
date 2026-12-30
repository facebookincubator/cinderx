// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/frame_mode.h"

#include "cinderx/Common/code.h"
#include "cinderx/Common/log.h"
#include "cinderx/Jit/hir/instr_effects.h"

#include <fmt/format.h>

namespace cinderx::jit::hir {

namespace {

// Builtins that read the namespace of the frame that calls them, so they would
// see the caller's namespace from a function whose root frame isn't linked.
constexpr const char* kFrameReadingBuiltins[] = {
    "globals",
    "locals",
    "vars",
    "dir",
    "eval",
    "exec",
};

bool isFrameReadingBuiltinName(BorrowedRef<> name) {
  for (const char* builtin : kFrameReadingBuiltins) {
    if (PyUnicode_CompareWithASCIIString(name, builtin) == 0) {
      return true;
    }
  }
  return false;
}

std::optional<std::string> instrBlocker(
    const Instr& instr,
    bool allow_arbitrary_execution) {
  if (allow_arbitrary_execution) {
    if (auto blocker = unlinkedInstrBlocker(instr)) {
      return blocker;
    }
  }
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
  if (!allow_arbitrary_execution && hasArbitraryExecution(instr)) {
    return fmt::format("{} can run arbitrary code", instr.opname());
  }
  return std::nullopt;
}

std::optional<std::string> codeBlocker(const Function& func, bool allow_cells) {
  if (func.code == nullptr) {
    return "no code object";
  }
  if (func.code->co_flags & kCoFlagsAnyGenerator) {
    return "generators and coroutines own their frame";
  }
  // Compiled code keeps cells in registers. A frame that may stay unlinked
  // only gets its free variables while pending work runs with it linked, and
  // deopt builds them from metadata.
  if (!allow_cells &&
      (numCellvars(func.code) > 0 || numFreevars(func.code) > 0)) {
    return "cell and free variables live in the frame";
  }
  return std::nullopt;
}

bool getframe_reveals_hidden_frames = false;

std::optional<std::string> hiddenInstrBlocker(const Instr& instr) {
  switch (instr.opcode()) {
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
    case Opcode::kImportName:
    case Opcode::kEagerImportName:
      return "imports read globals from the current frame";
    default:
      return std::nullopt;
  }
}

std::optional<std::string> rootFrameBlocker(
    const Function& func,
    bool allow_arbitrary_execution) {
  if (auto blocker = codeBlocker(func, allow_arbitrary_execution)) {
    return blocker;
  }
  for (const auto& block : func.cfg.blocks) {
    for (const auto& instr : block) {
      if (auto blocker = instrBlocker(instr, allow_arbitrary_execution)) {
        return blocker;
      }
    }
  }
  return std::nullopt;
}

} // namespace

std::optional<std::string> unlinkedInstrBlocker(const Instr& instr) {
  switch (instr.opcode()) {
    case Opcode::kImportName:
    case Opcode::kEagerImportName:
    case Opcode::kImportFrom:
      return "imports read globals through the current frame";
    case Opcode::kCallStaticRetVoid:
      if (static_cast<const CallStaticRetVoid&>(instr).name() ==
          "checkRecompile") {
        return "recompile checks find their compilation through the current "
               "frame";
      }
      return std::nullopt;
    case Opcode::kLoadGlobal: {
      auto name = static_cast<const LoadGlobal&>(instr).name();
      if (isFrameReadingBuiltinName(name)) {
        return fmt::format(
            "{}() reads the current frame", PyUnicode_AsUTF8(name));
      }
      return std::nullopt;
    }
    case Opcode::kLoadGlobalCached: {
      const auto& load = static_cast<const LoadGlobalCached&>(instr);
      BorrowedRef<> name =
          PyTuple_GET_ITEM(load.code()->co_names, load.nameIdx());
      if (isFrameReadingBuiltinName(name)) {
        return fmt::format(
            "{}() reads the current frame", PyUnicode_AsUTF8(name));
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

std::optional<std::string> lazyRootFrameBlocker(const Function& func) {
  return rootFrameBlocker(func, /*allow_arbitrary_execution=*/false);
}

std::optional<std::string> unlinkedRootFrameBlocker(const Function& func) {
  auto blocker = rootFrameBlocker(func, /*allow_arbitrary_execution=*/true);
  if (blocker.has_value() && !lazyRootFrameBlocker(func).has_value()) {
    // No outside code runs while the frame is unlinked, so nothing can find
    // the caller's frame in its place.
    return std::nullopt;
  }
  return blocker;
}

std::optional<std::string> hiddenRootFrameBlocker(const Function& func) {
  if (auto blocker = codeBlocker(func, /*allow_cells=*/false)) {
    return blocker;
  }
  if (getConfig().recompile_threshold != 0) {
    return "recompile checks find their compilation through the current frame";
  }
  for (const auto& block : func.cfg.blocks) {
    for (const auto& instr : block) {
      if (auto blocker = hiddenInstrBlocker(instr)) {
        return blocker;
      }
    }
  }
  return std::nullopt;
}

void setGetframeRevealsHiddenFrames(bool reveals) {
  getframe_reveals_hidden_frames = reveals;
}

FrameMode selectFrameMode(const Function& func) {
  const auto& config = getConfig();
  if (!kLazyRootFramesSupported ||
      !(config.no_frames || config.unlinked_frames)) {
    return FrameMode::kFramed;
  }
  if (config.unlinked_frames) {
    if (auto blocker = unlinkedRootFrameBlocker(func)) {
      JIT_DLOG("{} keeps its root frame: {}", func.fullname, *blocker);
      return FrameMode::kFramed;
    }
    return FrameMode::kLazyRoot;
  }
  if (!lazyRootFrameBlocker(func)) {
    return FrameMode::kLazyRoot;
  }
  if (!getframe_reveals_hidden_frames) {
    JIT_DLOG(
        "{} keeps its root frame: sys._getframe doesn't reveal hidden frames",
        func.fullname);
    return FrameMode::kFramed;
  }
  if (auto blocker = hiddenRootFrameBlocker(func)) {
    JIT_DLOG("{} keeps its root frame: {}", func.fullname, *blocker);
    return FrameMode::kFramed;
  }
  return FrameMode::kHiddenRoot;
}

} // namespace cinderx::jit::hir
