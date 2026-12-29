// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/codegen/gen_asm.h"

#include "internal/pycore_ceval.h"
#include "internal/pycore_pyerrors.h" // _PyErr_ClearExcState()
#include "internal/pycore_pystate.h"

#include "cinderx/Common/extra-py-flags.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/util.h"
#include "cinderx/Interpreter/interpreter.h"
#include "cinderx/Jit/bytecode.h"
#include "cinderx/Jit/code_allocator.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/codegen/autogen.h"
#include "cinderx/Jit/codegen/code_section.h"
#include "cinderx/Jit/codegen/gen_asm_utils.h"
#include "cinderx/Jit/compilation_lock.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/frame_header.h"
#include "cinderx/Jit/gdb_support.h"
#include "cinderx/Jit/generators_rt.h"
#include "cinderx/Jit/hir/analysis.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/hir/printer.h"
#include "cinderx/Jit/jit_rt.h"
#include "cinderx/Jit/jit_time_log.h"
#include "cinderx/Jit/lir/dce.h"
#include "cinderx/Jit/lir/generator.h"
#include "cinderx/Jit/lir/linear_scan.h"
#include "cinderx/Jit/lir/postalloc.h"
#include "cinderx/Jit/lir/postgen.h"
#include "cinderx/Jit/lir/printer.h"
#include "cinderx/Jit/lir/regalloc.h"
#include "cinderx/Jit/lir/spill_alloc.h"
#include "cinderx/Jit/lir/target_select.h"
#include "cinderx/Jit/lir/verify.h"
#include "cinderx/Jit/perf_jitdump.h"
#include "cinderx/Jit/root_frame.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/UpstreamBorrow/borrowed.h"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace asmjit;
using namespace cinderx::jit;
using namespace cinderx::jit::hir;
using namespace cinderx::jit::lir;
using namespace cinderx::jit::util;

namespace cinderx::jit::codegen {

namespace {

#define ASM_CHECK_THROW(exp)                         \
  {                                                  \
    auto err = (exp);                                \
    if (err != kErrorOk) {                           \
      auto message = DebugUtils::errorAsString(err); \
      throw AsmJitException(err, #exp, message);     \
    }                                                \
  }

#define ASM_CHECK(exp, what)             \
  {                                      \
    auto err = (exp);                    \
    JIT_CHECK(                           \
        err == kErrorOk,                 \
        "Failed generating {}: {}",      \
        (what),                          \
        DebugUtils::errorAsString(err)); \
  }

// Scratch register used by the various deopt trampolines.
[[maybe_unused]] const auto deopt_scratch_reg = arch::reg_scratch_deopt;

// Raise an exception if an LIR function exceeds a reasonable size.
void checkLirSize(const lir::Function& func) {
  auto name = [&] {
    auto hir_func = func.hirFunc();
    return hir_func != nullptr ? hir_func->fullname : "<unknown func>";
  };

  auto num_blocks = func.getNumBasicBlocks();
  auto max_blocks = getConfig().max_lir_blocks;
  if (num_blocks > max_blocks) {
    throw std::runtime_error{fmt::format(
        "LIR function '{}' has too many basic blocks ({}, max={})",
        name(),
        num_blocks,
        max_blocks)};
  }

  auto num_instrs = func.getNumInstrs();
  auto max_instrs = getConfig().max_lir_instrs;
  if (num_instrs > max_instrs) {
    throw std::runtime_error{fmt::format(
        "LIR function '{}' has too many instructions ({}, max={})",
        name(),
        num_instrs,
        max_instrs)};
  }
}

void raiseUnboundLocalError(BorrowedRef<> name) {
  // name is converted into a `char*` in format_exc_check_arg

  const char* msg =
      "cannot access local variable '%.200s' where it is not associated with "
      "a value";

  _PyEval_FormatExcCheckArg(
      _PyThreadState_GET(), PyExc_UnboundLocalError, msg, name);
}

void raiseUnboundFreevarError(BorrowedRef<> name) {
  // name is converted into a `char*` in format_exc_check_arg

  const char* msg =
      "cannot access free variable '%.200s' where it is not associated with a"
      " value in enclosing scope";

  _PyEval_FormatExcCheckArg(_PyThreadState_GET(), PyExc_NameError, msg, name);
}

void raiseAttributeError(BorrowedRef<> receiver, BorrowedRef<> name) {
  PyErr_Format(
      PyExc_AttributeError,
      "'%.50s' object has no attribute '%U'",
      Py_TYPE(receiver)->tp_name,
      name);
}

// Offset of an inlined frame's stack slot relative to the deopt-time frame
// pointer. Mirrors frameOffsetOf() and calcInlineStackSize, all frames
// are grouped together in the same stack space. Lazy frames have no stack
// slot, so this is only meaningful for depths that aren't lazy.
Py_ssize_t frameOffset(const DeoptMetadata& deopt_meta, size_t depth) {
  Py_ssize_t off = 0;
  for (size_t i = 0; i <= depth; i++) {
    off -= frameHeaderSize(deopt_meta.frame_meta.at(i).code());
  }
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  if (depth == 0) {
    // The root frame sits kFrameHeaderOverhead into its slot (see prologue).
    off += kFrameHeaderOverhead;
  }
#endif
  return off;
}

// Deepest depth whose frame is linked into the thread state. Depths deeper
// than this are unlinked lazy frames. A lazy region only ever nests
// lazy-or-eliminated pairs, so every depth on the deopt path at or below a
// linked frame is a normally-initialized frame.
size_t deepestLinkedDepth(
    uintptr_t rbp,
    const DeoptMetadata& deopt_meta,
    size_t depth,
    _PyInterpreterFrame* cur_frame) {
  for (size_t d = depth; d != 0; d--) {
    if (deopt_meta.frame_meta.at(d).lazyFrame()) {
      // Never linked, and has no stack slot to compare against.
      continue;
    }
    _PyInterpreterFrame* slot = reinterpret_cast<_PyInterpreterFrame*>(
        rbp + frameOffset(deopt_meta, d));
    if (slot == cur_frame) {
      for (size_t outer = 1; outer < d; outer++) {
        JIT_CHECK(
            !deopt_meta.frame_meta.at(outer).lazyFrame(),
            "Lazy frame at depth {} encloses linked frame at depth {}",
            outer,
            d);
      }
      return d;
    }
  }
  return 0;
}

// Push a frame for a function whose compiled code never set one up, so deopt
// builds it from scratch.
_PyInterpreterFrame* pushInitializedFrame(
    PyThreadState* tstate,
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<PyCodeObject> code,
    _PyInterpreterFrame* previous) {
  _PyInterpreterFrame* frame =
      _PyThreadState_PushFrame(tstate, code->co_framesize);
  if (frame == nullptr) {
    return nullptr;
  }
  jitFrameInit(tstate, frame, func, code, 0, FRAME_OWNED_BY_THREAD, previous);
#if CINDER_FRAME_HAS_JIT_MARKER
  setFrameJITMarker(frame, false);
#endif
  return frame;
}

_PyInterpreterFrame* materializeDeoptFrame(
    PyThreadState* tstate,
    const DeoptMetadata& deopt_meta,
    size_t depth,
    _PyInterpreterFrame* src) {
  const DeoptFrameMetadata& frame_meta = deopt_meta.frame_meta.at(depth);
  auto code = frame_meta.code();
  if (code != nullptr && (code->co_flags & kCoFlagsAnyGenerator)) {
    jitFramePopulateFrame(src);
    jitFrameRemoveReifier(src);
#if CINDER_FRAME_HAS_JIT_MARKER
    setFrameJITMarker(src, false);
#endif
    return src;
  }
  if (frame_meta.lazyFrame()) {
    BorrowedRef<PyFunctionObject> func = frame_meta.func;
    JIT_CHECK(
        func != nullptr, "Lazy frame for {} has no function", codeName(code));
    return pushInitializedFrame(tstate, func, code, nullptr);
  }
  return convertInterpreterFrameFromStackToSlab(tstate, src);
}

// Helper to recursively reify the lightweight frames. We need to reify the
// outermost lightweight frame first and work inwards to have the frames
// allocated correctly on the slab. We then need to update the inner functions
// previous to point at any updated outer frames. So we recurse to the inner
// most frame, convert it, return the new frame, and continue converting as
// we unwind. If we have inlined frames that are lazily populated we just
// create and initialize them.
_PyInterpreterFrame* reifyLightweightFrames(
    PyThreadState* tstate,
    uintptr_t fp,
    const DeoptMetadata& deopt_meta,
    size_t depth,
    size_t linked,
    _PyInterpreterFrame* cur_frame) {
  _PyInterpreterFrame* prev = nullptr;
  if (depth > 0) {
    prev = reifyLightweightFrames(
        tstate, fp, deopt_meta, depth - 1, linked, cur_frame);
    if (prev == nullptr) {
      return nullptr;
    }
  }
  _PyInterpreterFrame* src;
  if (depth > linked) {
    // Unlinked frames are lazy. They have no stack slot and are built
    // entirely from metadata.
    JIT_CHECK(
        deopt_meta.frame_meta.at(depth).lazyFrame(),
        "Unlinked frame at depth {} is not lazy",
        depth);
    src = nullptr;
  } else {
    src = cur_frame;
    for (size_t d = linked; d > depth; d--) {
      src = src->previous;
    }
  }
  _PyInterpreterFrame* cur =
      materializeDeoptFrame(tstate, deopt_meta, depth, src);
  if (cur == nullptr) {
    return nullptr;
  }
  if (prev != nullptr) {
    cur->previous = prev;
  }
  return cur;
}

// The exception is already set and no handler covers this raise, so there
// is nothing for the interpreter to resume. Record the traceback against
// the reified frame, then pop the frame the way the interpreter's
// exit_unwind path does. Like the interpreter, a bare `raise` re-raises the
// active exception without adding this frame to its traceback.
PyObject* handleRaiseUnhandled(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame,
    bool is_reraise) {
#if PY_VERSION_HEX < 0x030E0000
  // The frame was reified to resume at the raise, so prev_instr sits just
  // before it. The traceback must record the raise itself.
  frame->prev_instr++;
#endif
  if (!is_reraise && !_PyFrame_IsIncomplete(frame)) {
    PyFrameObject* fobj = _PyFrame_GetFrameObject(frame);
    if (fobj != nullptr) {
      PyTraceBack_Here(fobj);
    }
  }
  // Pop remaining stack entries, as exception_unwind does before the
  // frame is cleared: this releases stack values before frame-object
  // ownership transfer in the clear below takes over the locals.
#if PY_VERSION_HEX >= 0x030E0000
  _PyStackRef* stackbase = _PyFrame_Stackbase(frame);
  while (frame->stackpointer > stackbase) {
    _PyStackRef ref = _PyFrame_StackPop(frame);
    PyStackRef_XCLOSE(ref);
  }
#else
  while (frame->stacktop > frame->f_code->co_nlocalsplus) {
    PyObject* obj = _PyFrame_StackPop(frame);
    Py_XDECREF(obj);
  }
#endif
  _PyInterpreterFrame* dying = frame;
  _PyInterpreterFrame* previous = dying->previous;
  setCurrentFrame(tstate, previous);
  if (previous != nullptr) {
    previous->return_offset = 0;
  }
#if PY_VERSION_HEX >= 0x030E0000
#if defined(ENABLE_INTERPRETER_LOOP) || PY_VERSION_HEX >= 0x030F0000
  _PyEval_FrameClearAndPop(tstate, dying);
#else
  // On 3.14 _PyEval_FrameClearAndPop is a borrowed definition that only
  // exists when the interpreter loop is built, so configs without it
  // (e.g. feature-free) have no such symbol to link against. Mirror its
  // clear_thread_frame/clear_gen_frame branches with symbols that are
  // available in every config.
  if (dying->owner == FRAME_OWNED_BY_THREAD) {
    _PyFrame_ClearExceptCode(dying);
    PyStackRef_CLEAR(dying->f_executable);
    _PyThreadState_PopFrame(tstate, dying);
  } else {
    PyGenObject* gen = _PyGen_GetGeneratorFromFrame(dying);
    gen->gi_frame_state = FRAME_CLEARED;
    tstate->exc_info = gen->gi_exc_state.previous_item;
    gen->gi_exc_state.previous_item = nullptr;
    dying->previous = nullptr;
    _PyFrame_ClearExceptCode(dying);
    _PyErr_ClearExcState(&gen->gi_exc_state);
  }
#endif
#else
  tstate->c_recursion_remaining--;
  _PyFrame_ClearExceptCode(dying);
  Py_DECREF(dying->f_code);
  tstate->c_recursion_remaining++;
  _PyThreadState_PopFrame(tstate, dying);
#endif
  return nullptr;
}

// A JIT generator allocates its generator object and frame in its prologue,
// but the frame is only linked into the thread state when the generator is
// first resumed. Code before the initial yield, such as the `GET_ITER` that
// 3.15+ generator expressions run before `RETURN_GENERATOR`, can still deopt.
// Link the not-yet-started generator's frame on top of its caller, where the
// interpreter has it at that point, so it is the frame that gets reified and
// resumed.
_PyInterpreterFrame* linkUnstartedGeneratorFrame(
    PyThreadState* tstate,
    uintptr_t frame_base,
    _PyInterpreterFrame* caller) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  PyGenObject* gen = reinterpret_cast<GenDataFooter*>(frame_base)->gen;
  if (gen->gi_frame_state != FRAME_CREATED) {
    return caller;
  }
  _PyInterpreterFrame* frame = generatorFrame(gen);
  frame->previous = caller;
  setCurrentFrame(tstate, frame);
  return frame;
}

// Build every frame of a deopting unit whose root frame isn't linked (see
// FrameMode::kLazyRoot), outermost first, with `caller` as the root's
// previous frame. The prologue stored the root's function in the f_funcobj
// field of the root frame's otherwise uninitialized stack slot, and every
// inlined frame is lazy, so everything else comes from metadata.
_PyInterpreterFrame* materializeUnlinkedUnit(
    PyThreadState* tstate,
    uintptr_t fp,
    const DeoptMetadata& deopt_meta,
    _PyInterpreterFrame* caller) {
  auto slot =
      reinterpret_cast<_PyInterpreterFrame*>(fp + frameOffset(deopt_meta, 0));
  BorrowedRef<PyFunctionObject> func{frameFunction(slot)};
  _PyInterpreterFrame* frame = pushInitializedFrame(
      tstate, func, deopt_meta.frame_meta.at(0).code(), caller);
  if (frame == nullptr) {
    return nullptr;
  }
  for (size_t depth = 1; depth <= deopt_meta.inline_depth(); depth++) {
    JIT_CHECK(
        deopt_meta.frame_meta.at(depth).lazyFrame(),
        "Inlined frame at depth {} under an unlinked root is not lazy",
        depth);
    _PyInterpreterFrame* inner =
        materializeDeoptFrame(tstate, deopt_meta, depth, nullptr);
    if (inner == nullptr) {
      return nullptr;
    }
    inner->previous = frame;
    frame = inner;
  }
  return frame;
}

// The interpreter frames reified for a deopting unit.
struct DeoptFrames {
  // The innermost frame, linked into the thread state.
  _PyInterpreterFrame* frame;
  // Whether this deopt was forced by patching the return address of a call
  // the unit made (see deoptAllJitFramesOnStack()), rather than raised by the
  // unit itself.
  bool is_instrumentation_deopt;
};

// The value of the register that the deopting unit's frame offsets are
// relative to.
uintptr_t deoptFrameBase(
    const uint64_t* regs,
    const CodeRuntime* code_runtime) {
  const auto config =
      FrameBaseConfig::getConfig(code_runtime->code()->co_flags);
  return regs[config.frameBase().loc];
}

// Reify an interpreter frame for every depth of the deopting unit, outermost
// first, and link the innermost one into the thread state.
DeoptFrames acquireDeoptFrames(
    PyThreadState* tstate,
    const uint64_t* regs,
    const CodeRuntime* code_runtime,
    const DeoptMetadata& deopt_meta) {
  _PyInterpreterFrame* frame = currentFrame(tstate);
  const uintptr_t frame_base = deoptFrameBase(regs, code_runtime);
  if (code_runtime->code()->co_flags & kCoFlagsAnyGenerator) {
    frame = linkUnstartedGeneratorFrame(tstate, frame_base, frame);
  }

  if (code_runtime->frameMode() == FrameMode::kHiddenRoot) {
    // The root frame is always linked. Reveal it if nothing else has, and
    // continue as for any linked frame.
    auto root = reinterpret_cast<_PyInterpreterFrame*>(
        frame_base + frameOffset(deopt_meta, 0));
    JIT_DCHECK(frame == root, "Hidden root frame isn't the current frame");
    revealFrame(tstate, root);
  }

  if (code_runtime->frameMode() == FrameMode::kLazyRoot &&
      frame !=
          reinterpret_cast<_PyInterpreterFrame*>(
              frame_base + frameOffset(deopt_meta, 0))) {
    // The unit's root frame is only linked while pending work runs, and it
    // isn't linked now. Any code the unit called has returned, so the current
    // frame is the unit's caller.
    // Only linked frames have their return addresses patched for forced
    // deopts, so this can't be an instrumentation deopt.
    frame = materializeUnlinkedUnit(tstate, frame_base, deopt_meta, frame);
    if (frame == nullptr) {
      Py_FatalError("Cannot recover from OOM");
    }
    setCurrentFrame(tstate, frame);
    return DeoptFrames{.frame = frame, .is_instrumentation_deopt = false};
  }

  size_t linked = deepestLinkedDepth(
      frame_base, deopt_meta, deopt_meta.inline_depth(), frame);

  bool is_instrumentation_deopt = false;
  // Check JIT_FRAME_DEOPT_PATCHED on the outermost frame's header before
  // reification destroys it.
#if CINDER_CAN_IDENTIFY_JIT_FRAMES
  {
    _PyInterpreterFrame* outer = frame;
    for (size_t i = 0; i < linked; i++) {
      outer = outer->previous;
    }
    is_instrumentation_deopt =
        (jitFrameGetHeader(outer)->frame_status & JIT_FRAME_DEOPT_PATCHED) != 0;
  }
#endif

  frame = reifyLightweightFrames(
      tstate, frame_base, deopt_meta, deopt_meta.inline_depth(), linked, frame);
  if (frame == nullptr) {
    Py_FatalError("Cannot recover from OOM");
  }
  setCurrentFrame(tstate, frame);
  return DeoptFrames{
      .frame = frame, .is_instrumentation_deopt = is_instrumentation_deopt};
}

// Move the deopting unit's live values into its reified frames, then do the
// bookkeeping that every deopt shares: push the result of a completed call
// for instrumentation deopts, record the deopt, release the unit's references
// and raise any exception the deopt reason implies.
void completeDeopt(
    const uint64_t* regs,
    CodeRuntime* code_runtime,
    std::size_t deopt_idx,
    const DeoptMetadata& deopt_meta,
    const DeoptFrames& frames) {
  auto* ctx = getContext();
  _PyInterpreterFrame* frame = frames.frame;
  bool is_instrumentation_deopt = frames.is_instrumentation_deopt;
  _PyInterpreterFrame* frame_iter = frame;

  // Shared by every frame of this deopt so that a live value referenced by
  // more than one of them is only boxed once.
  MemoryView mem{regs, deoptFrameBase(regs, code_runtime)};

  // Iterate one past the inline depth because that is the caller frame.
  for (int i = deopt_meta.inline_depth(); i >= 0; i--) {
    // Transfer ownership of a light weight frame to the interpreter. The
    // associated Python frame will be ignored during future attempts to
    // materialize the stack.
    reifyFrame(
        frame_iter,
        deopt_meta,
        deopt_meta.frame_meta.at(i),
        mem,
        is_instrumentation_deopt);
    frame_iter = frame_iter->previous;
  }

  // For instrumentation deopts where the bytecode's C call completed
  // (reason != kPeriodicTaskFailure), push its return value onto the
  // operand stack on top of the pre-instruction state restored by reifyStack.
  if (is_instrumentation_deopt) {
    if (deopt_meta.reason != DeoptReason::kPeriodicTaskFailure &&
        !PyErr_Occurred()) {
      PyObject* retval = reinterpret_cast<PyObject*>(
          regs[codegen::arch::reg_general_return_loc.loc]);
      if (retval == &rt::iterDoneSentinel) {
        // The FOR_ITER's iterator ran out, so it resumes past the loop body and
        // its END_FOR and has no result to push.  Like the interpreter, 3.12
        // also drops the iterator there.
#if PY_VERSION_HEX < 0x030E0000
        frame->stacktop--;
        Ci_STACK_CLOSE(frame->localsplus[frame->stacktop]);
#endif
      } else if (retval != nullptr) {
#if PY_VERSION_HEX >= 0x030E0000
        *(frame->stackpointer) = PyStackRef_FromPyObjectSteal(retval);
        frame->stackpointer++;
#else
        frame->localsplus[frame->stacktop] = Ci_STACK_STEAL(retval);
        frame->stacktop++;
#endif
      } else {
        PyErr_SetString(
            PyExc_SystemError,
            "JIT instrumentation deopt: call returned NULL without "
            "setting an exception");
      }
    }
  }
  // Clear our references now that we've transferred them to the frame
  {
    Ref<> deopt_obj;
    if (!is_instrumentation_deopt) {
      // TODO(T262342844): Add USDT support for instrumentation-related deopts.
      deopt_obj = profileDeopt(deopt_meta, mem);
    }
    ctx->recordDeopt(code_runtime, deopt_idx, deopt_obj);

    releaseRefs(deopt_meta, mem);
    if (_PyFrame_GetCode(frame)->co_flags & kCoFlagsAnyGenerator) {
      BorrowedRef<PyGenObject> base_gen = _PyGen_GetGeneratorFromFrame(frame);
      JitGenObject* gen = JitGenObject::cast(base_gen.get());
      JIT_CHECK(gen != nullptr, "Not a JIT generator");
      deopt_jit_gen_object_only(gen);
    }
    if (!PyErr_Occurred() && !is_instrumentation_deopt) {
      auto reason = deopt_meta.reason;
      switch (reason) {
        case DeoptReason::kGuardFailure: {
          if (ctx->guardFailed(code_runtime, deopt_meta)) {
            _PyInterpreterFrame* outer_frame = frame;
            for (int i = 0; i < deopt_meta.inline_depth(); ++i) {
              outer_frame = outer_frame->previous;
            }
            rt::recoverFromGuardFailure(
                reinterpret_cast<PyFunctionObject*>(frameFunction(outer_frame)),
                code_runtime);
          }
          break;
        }
        case DeoptReason::kRaise:
        case DeoptReason::kYieldFrom: {
          break;
        }
        case DeoptReason::kUnhandledNullField:
          raiseAttributeError(deopt_obj, deopt_meta.eh_name);
          break;
        case DeoptReason::kUnhandledUnboundLocal:
          raiseUnboundLocalError(deopt_meta.eh_name);
          break;
        case DeoptReason::kUnhandledUnboundFreevar:
          raiseUnboundFreevarError(deopt_meta.eh_name);
          break;
        case DeoptReason::kUnhandledException:
        case DeoptReason::kPeriodicTaskFailure:
          JIT_ABORT("unhandled exception without error set");
        case DeoptReason::kRaiseStatic:
          JIT_ABORT("Lost exception when raising static exception");
        case DeoptReason::kRaiseUnhandled:
          JIT_ABORT("No exception set for unhandled exception");
      }
    }
  }
}

PyObject* resumeInInterpreter(
    const uint64_t* regs,
    CodeRuntime* code_runtime,
    std::size_t deopt_idx) {
  JIT_CHECK(code_runtime != nullptr, "CodeRuntime cannot be a nullptr");
  JIT_CHECK(deopt_idx != -1ull, "deopt_idx must be valid");
#ifndef ENABLE_PREFORK_MODEL
  auto compilation_data = code_runtime->compilationData();
  Py_XINCREF(compilation_data.get());
#endif
  const DeoptMetadata& deopt_meta = code_runtime->getDeoptMetadata(deopt_idx);
  PyThreadState* tstate = PyThreadState_GetUnchecked();
  DeoptFrames frames =
      acquireDeoptFrames(tstate, regs, code_runtime, deopt_meta);

#if defined(CINDER_X86_64) && defined(_WIN32)
  std::array<uint64_t, NUM_GP_REGS> send_regs;
  if (frames.is_instrumentation_deopt &&
      deopt_meta.reason != DeoptReason::kPeriodicTaskFailure &&
      deopt_meta.innermostFrame().sendJumpTarget().has_value()) {
    // Windows returns GenSendRes through a hidden buffer, not RAX:RDX.
    const auto* result = reinterpret_cast<const rt::GenSendRes*>(
        regs[arch::reg_general_return_loc.loc]);
    std::copy_n(regs, NUM_GP_REGS, send_regs.begin());
    send_regs[arch::reg_general_return_loc.loc] =
        reinterpret_cast<uint64_t>(result->retval);
    send_regs[arch::reg_general_auxilary_return_loc.loc] = result->done;
    regs = send_regs.data();
  }
#endif

  completeDeopt(regs, code_runtime, deopt_idx, deopt_meta, frames);
  _PyInterpreterFrame* frame = frames.frame;

  // Resume the reified frames in the interpreter.
#ifndef ENABLE_PREFORK_MODEL
  auto owned_compilation_data =
      Ref<CompiledFunctionData>::steal(code_runtime->compilationData());
  SCOPE_EXIT({
    FreeThreadedJITEntrypointGuard guard;
    if (owned_compilation_data != nullptr && owned_compilation_data->retired &&
        !_Py_IsImmortal(owned_compilation_data.get())) {
      static_cast<void>(owned_compilation_data->defer());
    }
    owned_compilation_data.reset();
  });
#endif

  tstate = PyThreadState_Get();

  // For instrumentation deopts, only enter error handler if actually excepted.
  int err_occurred = PyErr_Occurred() != nullptr;

  if (deopt_meta.reason == DeoptReason::kRaiseUnhandled &&
      deopt_meta.inline_depth() == 0 &&
      !(_PyFrame_GetCode(frame)->co_flags & kCoFlagsAnyGenerator) &&
      err_occurred) {
    return handleRaiseUnhandled(
        tstate, frame, deopt_meta.innermostFrame().causeIsBareRaise());
  }

  PyObject* result = nullptr;
  // Resume all of the inlined frames and the caller
  int inline_depth = deopt_meta.inline_depth();
  while (inline_depth >= 0) {
    // TODO(emacs): Investigate skipping resuming frames that do not have
    // try/catch. Will require re-adding _PyShadowFrame_Pop back for
    // non-generators and unlinking the frame manually.

    // Resume one frame.
    _PyInterpreterFrame* prev_frame = frame->previous;
    // Delegate management of `tstate->frame` to the interpreter loop. On
    // entry, it expects that tstate->frame points to the frame for the calling
    // function.
    JIT_CHECK(
        currentFrame(tstate) == frame, "unexpected frame at top of stack");
    setCurrentFrame(tstate, frame->previous);
    // The interpreter calls _Py_Instrument() on the initial RESUME opcode in a
    // function, but we don't do this in the JIT. Calling it now is a bit
    // dubious, because we are splitting execution of the same function between
    // instrumented and not. However, if we don't do this and instrumentation
    // is enabled we might hit assertions in the deopted execution because the
    // code's instrumentation version doesn't match the interpreter's.
    //
    // _Py_Instrument() can fail, e.g. with a MemoryError. RESUME raises that
    // error in the frame, so resume the frame with it being raised.
    if (_Py_Instrument(frameCode(frame), tstate->interp) < 0) {
      err_occurred = 1;
    }

    // For generator frames, ensure the exception state is properly linked
    // before resuming in the interpreter. In Python 3.15+, generator
    // expressions may raise exceptions before RETURN_GENERATOR (e.g., GET_ITER
    // on a non-iterable). The interpreter expects tstate->exc_info to point to
    // the generator's exception state for generator frames.
    // The interpreter's clear_gen_frame() will handle restoring the previous
    // exception state, so we don't need to do any cleanup after
    // _PyEval_EvalFrame. Note: We only set this up if it's not already set
    // (e.g., jitgen_am_send may have already set it up before we got here).
    //
    // Additionally, if the generator was never returned to the caller (i.e.,
    // exception occurred before RETURN_GENERATOR), we need to decref the
    // generator since nobody owns the reference. We detect this by checking
    // if gi_frame_state was FRAME_CREATED before executing.
    PyGenObject* gen_to_cleanup = nullptr;
    if (frame->owner == FRAME_OWNED_BY_GENERATOR) {
      PyGenObject* gen = _PyGen_GetGeneratorFromFrame(frame);
      if (gen->gi_frame_state == FRAME_CREATED) {
        // This generator was never returned to the caller (before
        // RETURN_GENERATOR). If an exception occurs, we need to clean it up.
        gen_to_cleanup = gen;
      }
      if (tstate->exc_info != &gen->gi_exc_state) {
        gen->gi_exc_state.previous_item = tstate->exc_info;
        tstate->exc_info = &gen->gi_exc_state;
      }
    }

#ifdef ENABLE_INTERPRETER_LOOP
    // Biased open-coding of _PyEval_EvalFrame(): the upstream inline reads
    // interp->eval_frame at a compiled-in offset, which is wrong when the
    // loaded runtime's layout differs (see cinderx/Common/runtime_offsets.h).
    // We don't actually dispatch to the current hooked eval frame. If the eval
    // frame is hooked then the hooked eval frame has already entered our eval
    // frame and we've entered JITed code. We should de-opt to our eval frame.
    _PyFrameEvalFunction eval_frame = CiInterpPre(tstate->interp)->eval_frame;
    result = eval_frame == nullptr
        ? _PyEval_EvalFrameDefault(tstate, frame, err_occurred)
        : Ci_EvalFrame(tstate, frame, err_occurred);
#else
    result = _PyEval_EvalFrameDefault(tstate, frame, err_occurred);
#endif

    // If exception occurred before RETURN_GENERATOR, the generator was never
    // returned to anyone. The JIT created the generator early, but the caller
    // never received it. We need to decref it to avoid a memory leak.
    if (result == nullptr && gen_to_cleanup != nullptr) {
      Py_DECREF(gen_to_cleanup);
    }

    frame = prev_frame;

    err_occurred = result == nullptr;
    // Push the previous frame's result onto the value stack. We can't push
    // after resuming because f_stacktop is nullptr during execution of a frame.
    if (!err_occurred && inline_depth > 0) {
      // The caller is at inline depth 0, so we only attempt to push the
      // result onto the stack in the deeper (> 0) frames. Otherwise, we
      // should just return the value from the native code in the way our
      // native calling convention requires.
#if PY_VERSION_HEX >= 0x030E0000
      _PyFrame_StackPush(frame, Ci_STACK_STEAL(result));
#else
      frame->localsplus[frame->stacktop++] = result;
#endif
    }
    inline_depth--;
  }
  return result;
}

// Convert the interpreter's boxed result for a function returning a primitive.
uint64_t unboxReturnValue(BorrowedRef<> result, hir::ValueKind kind) {
  switch (kind) {
    case hir::ValueKind::kSigned:
      return static_cast<uint64_t>(PyLong_AsSsize_t(result));
    case hir::ValueKind::kUnsigned:
      return PyLong_AsSize_t(result);
    case hir::ValueKind::kBool:
      JIT_DCHECK(
          PyBool_Check(result),
          "Expected a bool, got {}",
          Py_TYPE(result)->tp_name);
      return result == Py_True;
    case hir::ValueKind::kDouble:
      return std::bit_cast<uint64_t>(PyFloat_AsDouble(result));
    case hir::ValueKind::kObject:
      break;
  }
  JIT_ABORT("Object return value is not a primitive");
}

// Entry point of the deopt trampoline, which returns from the deopted function
// with this function's result in the general return register and regs[] for
// the auxiliary return register, which callers of a function returning a
// primitive check as its error flag. Such a function resumed in the
// interpreter returns a boxed object, so return the primitive its native
// callers expect.
uint64_t deoptAndResumeInInterpreter(
    uint64_t* regs,
    CodeRuntime* code_runtime,
    std::size_t deopt_idx) {
  hir::ValueKind return_kind = code_runtime->returnKind();
  PyObject* result = resumeInInterpreter(regs, code_runtime, deopt_idx);
  uint64_t value = reinterpret_cast<uint64_t>(result);
  bool ok = result != nullptr;
  if (ok && return_kind != hir::ValueKind::kObject) {
    value = unboxReturnValue(result, return_kind);
    Py_DECREF(result);
    ok = PyErr_Occurred() == nullptr;
  }
  regs[arch::reg_general_auxilary_return_loc.loc] = ok;
  return value;
}

void* finalizeCode(arch::Builder& builder, std::string_view name) {
  if (auto err = builder.finalize(); err != kErrorOk) {
    throw std::runtime_error{fmt::format(
        "Failed to finalize asmjit builder for {}, got error code {}",
        name,
        DebugUtils::errorAsString(err))};
  }

  CodeAllocator* code_allocator =
      cinderx::getModuleState()->code_allocator.get();
  AllocateResult result = code_allocator->addCode(builder.code());
  if (result.error != kErrorOk) {
    throw std::runtime_error{fmt::format(
        "Failed to add generated code for {} to asmjit runtime, got error code "
        "{}",
        name,
        DebugUtils::errorAsString(result.error))};
  }
  return result.addr;
}

// Emit machine code from LIR blocks by translating each instruction via the
// AutoTranslator.  Populates env->block_label_map and records annotations.
//
// When |code| and |metadata| are non-null, CodeSectionOverride is applied per
// block (for multi-section support in normal JIT functions).  When they are
// null the section override is skipped (standalone trampolines).
void emitLIRBlocks(
    Environ* env,
    lir::Function* lir_func,
    const asmjit::CodeHolder* code = nullptr,
    CodeHolderMetadata* metadata = nullptr) {
  auto* as = env->as;
  auto& blocks = lir_func->basicBlocks();

  for (auto& basicblock : blocks) {
    env->block_label_map.emplace(basicblock, as->newLabel());
  }

  std::string pending_annotation;
  asmjit::BaseNode* annotation_cursor = nullptr;

  for (lir::BasicBlock* basicblock : blocks) {
    // Optional section override for multi-section code layout.
    std::optional<CodeSectionOverride> section_override;
    if (code != nullptr && metadata != nullptr) {
      section_override.emplace(as, code, metadata, basicblock->section());
    }

    as->bind(env->block_label_map[basicblock]);
    for (auto& instr : basicblock->instructions()) {
      asmjit::BaseNode* cursor = as->cursor();

      // Check for annotation BEFORE translating so cursor captures the
      // position before the instruction's code is emitted.
      auto* annot_text = lir_func->getAnnotation(instr.get());
      if (annot_text) {
        // Close any previous pending annotation.
        if (!pending_annotation.empty()) {
          JIT_DCHECK(annotation_cursor != nullptr, "should be set");
          env->addAnnotation(std::move(pending_annotation), annotation_cursor);
        }
        // Start new annotation range from current cursor position.
        pending_annotation = *annot_text;
        annotation_cursor = cursor;
      }

      env->suppress_annotations = !pending_annotation.empty();
      autogen::AutoTranslator::getInstance().translateInstr(env, instr.get());
      env->suppress_annotations = false;

      if (!pending_annotation.empty()) {
        // Under an active annotation — don't emit per-instruction annotations.
      } else if (instr->origin() != nullptr) {
        env->addAnnotation(instr.get(), cursor);
      }
    }
    // Close pending annotation at block boundary.
    if (!pending_annotation.empty()) {
      env->addAnnotation(std::move(pending_annotation), annotation_cursor);
      pending_annotation.clear();
    }
  }
}

void emitPerfEvents(
    asmjit::CodeHolder& code_holder,
    void* entry_base,
    const char* symbol_name) {
  // Perf events are only supported on Linux and macOS.
  if constexpr (kOS == OS::kWindows) {
    return;
  }

  std::vector<std::pair<void*, std::size_t>> code_sections;
  populateCodeSections(code_sections, code_holder, entry_base);
  auto mod_state = cinderx::getModuleState();
  JITCompilationLock lock;
  for (auto& [code, size] : code_sections) {
    perf::Entry entry{symbol_name, code, size};
    for (auto& writer : mod_state->perf_writers) {
      writer->writeEntry(entry);
    }
  }
  // Flush under the lock so nothing is still buffered at fork time, where a
  // child would write it into the parent's file.
  for (auto& writer : mod_state->perf_writers) {
    writer->flush();
  }
}

// Emit LIR blocks to machine code, finalize, register debug/perf symbols, and
// return the entry address.  Shared by all standalone trampoline generators.
static void* emitAndRegisterTrampoline(
    lir::Function* lir_func,
    const char* name) {
  auto mod_state = cinderx::getModuleState();
  if (mod_state == nullptr) {
    throw std::runtime_error{
        fmt::format("CinderX not initialized, cannot generate {}", name)};
  }

  CodeHolder code;
  CodeAllocator* code_allocator = mod_state->code_allocator.get();
  ASM_CHECK(code.init(code_allocator->asmJitEnvironment()), name);
  arch::Builder a(&code);

  Environ env;
  env.as = &a;
  emitLIRBlocks(&env, lir_func);

  void* result = finalizeCode(a, name);
  JIT_LOGIF(
      getConfig().log.dump_asm,
      "Disassembly for {}\n{}",
      name,
      env.annotations.disassemble(mod_state->symbolizer.get(), result, code));

  auto code_size = code.codeSize();
  register_raw_debug_symbol(name, __FILE__, __LINE__, result, code_size, 0);

  auto symbol_name = fmt::format("{}:{}", perf::kInternalSymbolPrefix, name);
  emitPerfEvents(code, result, symbol_name.c_str());

  // Unwind info for the trampoline was registered by the code
  // allocator in `finalizeCode`, once per chunk or once per
  // allocation.  A second, per-trampoline registration must not be
  // added here: its range would lie inside the chunk-wide frame, and
  // libgcc's FDE lookup picks the frame with the greatest start
  // address at or below the PC, so it would land on the trampoline
  // frame for PCs past the trampoline and stop the walk.

  return result;
}

void* generateDeoptTrampoline(bool generator_mode) {
  lir::Function lir_func;
  lir::GenerateDeoptTrampolineBlocks(
      &lir_func,
      generator_mode,
      reinterpret_cast<void*>(deoptAndResumeInInterpreter));

  return emitAndRegisterTrampoline(
      &lir_func,
      generator_mode ? "deopt_trampoline_generators" : "deopt_trampoline");
}

void* generateFailedDeferredCompileTrampoline() {
  lir::Function lir_func;
  lir::GenerateFailedDeferredCompileBlocks(
      &lir_func, reinterpret_cast<void*>(rt::failedDeferredCompileShim));

  return emitAndRegisterTrampoline(
      &lir_func, "failedDeferredCompileTrampoline");
}

// Helper template implementing double-checked locking for lazy trampoline
// initialization. |slot| is the atomic cache, |generator| is a callable that
// creates the trampoline when it has not yet been initialized.
template <typename Generator>
void* getOrCreateTrampoline(std::atomic<void*>& slot, Generator&& generator) {
  void* trampoline = slot.load(std::memory_order_acquire);
  if (trampoline == nullptr) {
    JITCompilationLock lock;
    trampoline = slot.load(std::memory_order_relaxed);
    if (trampoline == nullptr) {
      trampoline = generator();
      slot.store(trampoline, std::memory_order_release);
    }
  }
  return trampoline;
}

// The JIT-to-JIT link/relink trampolines reuse the deferred-compile wrapper: it
// spills the argument registers, passes a pointer to them as the first argument
// (so the shim can recover both the args and the caller's return address),
// calls the shim, and returns the shim's result.
void* generateJitToJitLinkTrampoline() {
  lir::Function lir_func;
  lir::GenerateFailedDeferredCompileBlocks(
      &lir_func, reinterpret_cast<void*>(rt::jitToJitLinkShim));
  return emitAndRegisterTrampoline(&lir_func, "jitToJitLinkTrampoline");
}

void* generateJitToJitRelinkTrampoline() {
  lir::Function lir_func;
  lir::GenerateFailedDeferredCompileBlocks(
      &lir_func, reinterpret_cast<void*>(rt::jitToJitRelinkShim));
  return emitAndRegisterTrampoline(&lir_func, "jitToJitRelinkTrampoline");
}

#if defined(_WIN32) && defined(CINDER_X86_64)
// Bridges the Microsoft x64 sret ABI to the JIT's internal reentry ABI.
//
// The JIT "reentry with processed args" entry point expects the plain
// vectorcall convention (RCX=callable, RDX=args, R8=nargsf, R9=kwnames) and
// returns its two result values in RAX:RDX (or XMM0:XMM1 for functions which
// return a primitive double).  The C++ runtime helpers that re-dispatch through
// the reentry (e.g. rt::callWithIncorrectArgcount) are typed to return the
// 16-byte rt::StaticCallReturn / rt::StaticCallFPReturn structs.  On the MS
// x64 ABI a struct larger than 8 bytes is returned via a hidden sret pointer in
// RCX, which shifts every argument by one register -- so without this bridge
// the reentry would read the callable (in RDX) as its args array and crash.
//
// This trampoline is itself invoked as a 16-byte-struct-returning function, so
// at entry the registers are:
//   RCX        = hidden sret buffer pointer
//   RDX        = reentry entry point
//   R8         = callable (PyObject*)
//   R9         = args (PyObject**)
//   [RSP+0x28] = nargsf
//   [RSP+0x30] = kwnames
// It rearranges these into the plain vectorcall ABI, calls the reentry, stores
// the two return values into the sret buffer, and returns the buffer in RAX (as
// required for an sret return on the MS x64 ABI).
void* generateStaticReentryTrampoline(bool fp) {
  CodeHolder code;
  CodeAllocator* code_allocator =
      cinderx::getModuleState()->code_allocator.get();
  const char* name =
      fp ? "static_reentry_trampoline_fp" : "static_reentry_trampoline";
  ASM_CHECK(code.init(code_allocator->asmJitEnvironment()), name);
  arch::Builder a(&code);

  a.push(x86::rbx); // preserve callee-saved RBX; holds the sret buffer
  a.mov(x86::rbx, x86::rcx); // RBX = sret buffer (survives the call)
  a.mov(x86::rax, x86::rdx); // RAX = reentry target (scratch)
  a.mov(x86::rcx, x86::r8); // RCX = callable (vectorcall arg 0)
  a.mov(x86::rdx, x86::r9); // RDX = args (vectorcall arg 1)
  // The two stack args are 8 bytes higher than at entry due to the pushed RBX.
  a.mov(x86::r8, x86::ptr(x86::rsp, 0x30)); // R8 = nargsf (vectorcall arg 2)
  a.mov(x86::r9, x86::ptr(x86::rsp, 0x38)); // R9 = kwnames (vectorcall arg 3)
  a.sub(x86::rsp, 0x20); // shadow space (keeps RSP 16-byte aligned at the call)
  a.call(x86::rax);
  a.add(x86::rsp, 0x20);
  if (fp) {
    a.movsd(x86::ptr(x86::rbx, 0), x86::xmm0);
    a.movsd(x86::ptr(x86::rbx, 8), x86::xmm1);
  } else {
    a.mov(x86::ptr(x86::rbx, 0), x86::rax);
    a.mov(x86::ptr(x86::rbx, 8), x86::rdx);
  }
  a.mov(x86::rax, x86::rbx); // return the sret buffer pointer in RAX
  a.pop(x86::rbx);
  a.ret();

  return finalizeCode(a, name);
}
#endif

class AsmJitException : public std::exception {
 public:
  AsmJitException(Error err, std::string expr, std::string message) noexcept
      : err(err), expr(std::move(expr)), message(std::move(message)) {}

  const char* what() const noexcept override {
    return message.c_str();
  }

  Error const err;
  std::string const expr;
  std::string const message;
};

class ThrowableErrorHandler : public ErrorHandler {
 public:
  void handleError(Error err, const char* message, BaseEmitter*) override {
    throw AsmJitException(err, "<unknown>", message);
  }
};

} // namespace

void* getStaticReentryTrampoline(bool fp) {
#if defined(_WIN32) && defined(CINDER_X86_64)
  // Lazily generate and cache once.  Magic-static initialization is
  // thread-safe, and the code allocator is always ready by the time
  // JIT-compiled code (which is the only caller) runs.
  if (fp) {
    static void* trampoline = generateStaticReentryTrampoline(true);
    return trampoline;
  }
  static void* trampoline = generateStaticReentryTrampoline(false);
  return trampoline;
#else
  (void)fp;
  JIT_ABORT("static reentry trampoline is only needed on Windows x64");
#endif
}

NativeGenerator::NativeGenerator(
    const hir::Function* func,
    NativeGeneratorFactory& factory)
    : func_{func},
      inline_stack_size_{calcInlineStackSize(func)},
      factory_(factory) {}

NativeGenerator::~NativeGenerator() {
  if (as_ != nullptr) {
    delete as_;
  }
}

#ifdef __ASM_DEBUG
extern "C" void ___debug_helper(const char* name) {
  fprintf(stderr, "Entering %s...\n", name);
}
#endif

PhyLocation get_arg_location_phy_location(int arg) {
  if (static_cast<size_t>(arg) < ARGUMENT_REGS.size()) {
    return ARGUMENT_REGS[arg];
  }

  JIT_ABORT("only six first registers should be used");
}

std::span<const std::byte> NativeGenerator::getCodeBuffer() const {
  return std::span{
      reinterpret_cast<const std::byte*>(code_start_), compiled_size_};
}

void* NativeGenerator::getVectorcallEntry() {
  if (vectorcall_entry_ != nullptr) {
    // already compiled
    return vectorcall_entry_;
  }

  JIT_CHECK(as_ == nullptr, "Builder should not have been initialized.");

  CodeHolder code;
  CodeAllocator* code_allocator =
      cinderx::getModuleState()->code_allocator.get();
  code.init(code_allocator->asmJitEnvironment());
  ThrowableErrorHandler eh;
  code.setErrorHandler(&eh);

  if (getConfig().mem.multiple_code_sections) {
    Section* cold_text;
    ASM_CHECK_THROW(code.newSection(
        &cold_text,
        codeSectionName(CodeSection::kCold),
        SIZE_MAX,
        code.textSection()->flags(),
        code.textSection()->alignment()));
  }

  as_ = new arch::Builder(&code);

  env_.as = as_;
  env_.hard_exit_label = as_->newLabel();
  env_.gen_resume_entry_label = as_->newLabel();
  env_.is_generator = isGen();
  env_.frame_base = FrameBaseConfig::getConfig(func_->code->co_flags);

  // Prepare the location for where our arguments will go.  This just
  // uses general purpose registers while available for non-floating
  // point values, and floating point values while available for fp
  // arguments.
  const std::vector<TypedArgument>& checks = getFunction()->typed_args;

  // Whether argument `i` is a primitive double, and therefore wants a vector
  // register rather than a general-purpose one.
  auto is_double_arg = [&checks](size_t i, size_t& check_index) {
    if (check_index >= checks.size() ||
        checks[check_index].locals_idx != static_cast<int>(i)) {
      return false;
    }
    bool is_double = checks[check_index].jit_type <= TCDouble;
    check_index++;
    return is_double;
  };

#if defined(CINDER_X86_64) && defined(_WIN32)
  // Windows x64 gives general-purpose and vector arguments the same four
  // positional slots: slot N arrives in either ARGUMENT_REGS[N] or
  // FP_ARGUMENT_REGS[N] according to its type, and the slot is spent either
  // way.  rewriteRegularFunction() in postalloc.cpp assigns the caller's
  // registers on the same rule; the two have to agree, or a double written to
  // one register is read back from another.  Slot 0 holds the function, as it
  // does on System V.
  for (size_t i = 0, check_index = 0, slot = 1;
       i < static_cast<size_t>(getFunction()->numArgs());
       i++) {
    bool is_double = is_double_arg(i, check_index);
    if (slot >= ARGUMENT_REGS.size()) {
      // The argument comes in on the stack, and the backend will access it
      // via __asm_extra_args.
      env_.arg_locations.emplace_back(PhyLocation::REG_INVALID);
      continue;
    }
    env_.arg_locations.push_back(
        is_double ? FP_ARGUMENT_REGS[slot] : ARGUMENT_REGS[slot]);
    slot++;
  }
#else
  // System V draws general-purpose and vector arguments from independent
  // pools, so a double never consumes a general-purpose register.
  //
  // gp_index starts at 1 because the first argument is reserved for the
  // function
  for (size_t i = 0, check_index = 0, gp_index = 1, fp_index = 0;
       i < static_cast<size_t>(getFunction()->numArgs());
       i++) {
    if (is_double_arg(i, check_index)) {
      if (fp_index < FP_ARGUMENT_REGS.size()) {
        env_.arg_locations.push_back(FP_ARGUMENT_REGS[fp_index++]);
      } else {
        // The register will come in on the stack, and the backend
        // will access it via __asm_extra_args.
        env_.arg_locations.emplace_back(PhyLocation::REG_INVALID);
      }
    } else if (gp_index < ARGUMENT_REGS.size()) {
      env_.arg_locations.push_back(ARGUMENT_REGS[gp_index++]);
    } else {
      env_.arg_locations.emplace_back(PhyLocation::REG_INVALID);
    }
  }
#endif

  // Arguments that do not fit in registers are read at the same offsets from
  // INITIAL_EXTRA_ARGS_REG whether they come in on the stack (static entry) or
  // in the vectorcall argument array, which only works when they are
  // consecutive arguments.  A register-bound double between them leaves the
  // function to the interpreter.
  auto first_extra = std::find(
      env_.arg_locations.begin(),
      env_.arg_locations.end(),
      PhyLocation::REG_INVALID);
  JIT_THROW_IF(
      std::find(
          std::find_if(
              first_extra,
              env_.arg_locations.end(),
              [](PhyLocation loc) { return loc != PhyLocation::REG_INVALID; }),
          env_.arg_locations.end(),
          PhyLocation::REG_INVALID) != env_.arg_locations.end(),
      "Arguments passed on the stack must be consecutive");

  auto func = getFunction();

  env_.ctx = getContext();
  env_.reifier = func->env.reifier;
  env_.code_rt = env_.allocateCodeRuntime(
      func->code.get(), func->builtins.get(), func->globals.get());
  env_.code_rt->setFrameMode(func->frame_mode);

  env_.addReference(func->code.getObj());
  env_.addReference(func->builtins.getObj());
  env_.addReference(func->globals.getObj());
  for (auto& ref : func->env.references()) {
    env_.addReference(ref);
  }

  // Ensure the JIT-to-JIT link/relink trampolines exist and are published
  // before lowering, so the LIR generator can emit call sites that target the
  // link trampoline.
  env_.publishable_compile = factory_.publishableCompiles();
  if (env_.publishable_compile && useJitToJitCallingConvention()) {
    factory_.ensureJitToJitTrampolines();
  }

  lir::LIRGenerator lirgen(getFunction(), &env_);
  std::unique_ptr<lir::Function> lir_func;

#if defined(CINDER_X86_64) && defined(_WIN32)
  {
    int fh_size = jit::frameHeaderSize(func_->code) + sizeof(void*);
    env_.win_struct_ret_offset = -(fh_size + inline_stack_size_ + 16);
  }
#endif

  {
    ScopedTimer timer{
        getFunction()->compilation_phase_timer.get(), "Lowering into LIR"};
    lir_func = lirgen.translateFunction();
  }
  env_.code_rt->setDeoptMetadatas(std::move(env_.deopt_metadatas));
  checkLirSize(*lir_func);

  JIT_LOGIF(
      getConfig().log.dump_lir,
      "LIR for {} after generation:\n{}",
      getFunction()->fullname,
      *lir_func);

  PostGenerationRewrite post_gen(lir_func.get(), &env_);
  {
    ScopedTimer timer{
        getFunction()->compilation_phase_timer.get(), "LIR transformations"};
    post_gen.run();
  }

  JIT_LOGIF(
      getConfig().log.dump_lir,
      "LIR for {} after postgen rewrites:\n{}",
      getFunction()->fullname,
      *lir_func);

  {
    ScopedTimer timer{
        getFunction()->compilation_phase_timer.get(), "DeadCodeElimination"};
    eliminateDeadCode(lir_func.get());
  }

  {
    ScopedTimer timer{
        getFunction()->compilation_phase_timer.get(),
        "Target Selection and Legalization"};
    selectTargetOpcodes(lir_func.get());
  }

  JIT_LOGIF(
      getConfig().log.dump_lir,
      "LIR for {} after target selection and legalization:\n{}",
      getFunction()->fullname,
      *lir_func);

  int frame_header_size = frameHeaderSize(func_->code);
  frame_header_size += sizeof(void*);

  int reserved_stack_space = frame_header_size + inline_stack_size_;
  if constexpr (kBuildArch == Arch::kX86_64 && kOS == OS::kWindows) {
    reserved_stack_space += 16;
  }

  std::unique_ptr<RegisterAllocator> allocator;
  switch (getConfig().reg_alloc) {
    case RegAllocKind::kLinearScan:
      allocator = std::make_unique<LinearScanAllocator>(
          lir_func.get(), reserved_stack_space, env_.frame_base);
      break;
    case RegAllocKind::kSpill:
      allocator = std::make_unique<SpillAllocator>(
          lir_func.get(), reserved_stack_space, env_.frame_base);
      break;
  }

  {
    ScopedTimer timer{
        getFunction()->compilation_phase_timer.get(), "Register Allocation"};
    allocator->run();
  }

  env_.shadow_frames_and_spill_size = allocator->getFrameSize();
  env_.changed_regs =
      allocator->getChangedRegs() | env_.frame_base.reservedRegs();
  env_.exit_label = as_->newLabel();
  env_.can_deopt = getFunction()->canDeopt();

  JIT_LOGIF(
      getConfig().log.dump_lir,
      "LIR for {} after register allocation:\n{}",
      getFunction()->fullname,
      *lir_func);

  PostRegAllocRewrite post_rewrite(
      lir_func.get(), &env_, allocator->takeLastUses());
  {
    ScopedTimer timer{
        getFunction()->compilation_phase_timer.get(), "Post Reg Alloc Rewrite"};
    post_rewrite.run();
  }

#if defined(CINDER_AARCH64)
  // Peepholes go last, once nothing else will add to or remove from the
  // instruction stream.
  {
    ScopedTimer timer{
        getFunction()->compilation_phase_timer.get(),
        "Post Reg Alloc Peephole"};
    runPostRegAllocPeephole(lir_func.get(), env_.frame_base);
  }
#endif

  JIT_LOGIF(
      getConfig().log.dump_lir,
      "LIR for {} after postalloc rewrites:\n{}",
      getFunction()->fullname,
      *lir_func);

  if (!verifyPostRegAllocInvariants(lir_func.get(), std::cerr)) {
    JIT_ABORT(
        "LIR for {} failed verification:\n{}",
        getFunction()->fullname,
        *lir_func);
  }

  lir_func_ = std::move(lir_func);
  allocator.reset();

  try {
    ScopedTimer timer{
        getFunction()->compilation_phase_timer.get(), "Code Generation"};
    generateCode(code, lirgen.frameSetupBlock());
  } catch (const AsmJitException& ex) {
    String s;
    FormatOptions formatOptions;
    formatOptions.setFlags(FormatFlags::kHexImms);
    Formatter::formatNodeList(s, formatOptions, as_);
    JIT_ABORT(
        "Failed to emit code for '{}': '{}' failed with '{}'\n\n"
        "Builder contents on failure:\n{}",
        getFunction()->fullname,
        ex.expr,
        ex.message,
        s.data());
  }

  /* After code generation CodeHolder->codeSize() *should* return the actual
   * size of the generated code. This relies on the implementation of
   * JitRuntime::_add and may break in the future.
   */

  lir_func_.reset();

  JIT_DCHECK(code.codeSize() < INT_MAX, "Code size is larger than INT_MAX");
  compiled_size_ = code.codeSize();
  JIT_DCHECK(
      env_.stack_frame_size <= std::numeric_limits<int16_t>::max(),
      "Frame size {} grew after generateCode() checked it",
      env_.stack_frame_size);
  env_.code_rt->setFrameSize(static_cast<int16_t>(env_.stack_frame_size));
  if (getFunction()->returnsPrimitive()) {
    env_.code_rt->setReturnKind(deoptValueKind(getFunction()->return_type));
  }
  if (getFunction()->code->co_flags & kCoFlagsAnyGenerator) {
    JIT_DCHECK(
        env_.shadow_frames_and_spill_size % kPointerSize == 0,
        "Bad spill alignment");
    env_.code_rt->setSpillSize(env_.shadow_frames_and_spill_size);
  }
  return vectorcall_entry_;
}

void* NativeGenerator::getStaticEntry() {
  if (!hasStaticEntry()) {
    return nullptr;
  }
  // Force compile, if needed.
  getVectorcallEntry();
  return reinterpret_cast<void*>(
      reinterpret_cast<uintptr_t>(vectorcall_entry_) +
      JITRT_STATIC_ENTRY_OFFSET);
}

int NativeGenerator::getCompiledFunctionStackSize() const {
  return env_.stack_frame_size;
}

int NativeGenerator::getCompiledFunctionSpillStackSize() const {
  return spill_stack_size_;
}

void NativeGenerator::generateFunctionEntry() {
#if defined(CINDER_X86_64)
  as_->push(x86::rbp);
  as_->mov(x86::rbp, x86::rsp);
#elif defined(CINDER_AARCH64)
  as_->stp(arch::fp, arch::lr, a64::ptr_pre(a64::sp, -arch::kFrameRecordSize));
  as_->mov(arch::fp, a64::sp);
#else
  CINDER_UNSUPPORTED
#endif
}

void NativeGenerator::generateFunctionExit() {
#if defined(CINDER_X86_64)
  as_->leave();
  as_->ret();
#elif defined(CINDER_AARCH64)
  as_->mov(a64::sp, arch::fp);
  as_->ldp(arch::fp, arch::lr, a64::ptr_post(a64::sp, arch::kFrameRecordSize));
  as_->ret(arch::lr);
#else
  CINDER_UNSUPPORTED
#endif
}

NativeGenerator::FrameInfo NativeGenerator::computeFrameInfo() {
  // During execution, the stack looks like the diagram below. The column to
  // left indicates how many words on the stack each line occupies.
  //
  // Legend:
  //  - <empty> - 1 word
  //  - N       - A fixed number of words > 1
  //  - *       - 0 or more words
  //  - ?       - 0 or 1 words
  //
  // +-----------------------+
  // | * memory arguments    |
  // |   return address      |
  // |   saved rbp           | <-- rbp
  // | N frame header        | See frame.h
  // | * inl. shad. frame 0  |
  // | * inl. shad. frame 1  |
  // | * inl. shad. frame .  |
  // | * inl. shad. frame N  |
  // | * spilled values      |
  // | ? alignment padding   |
  // | * callee-saved regs   |
  // | ? call arg buffer     | <-- rsp
  // +-----------------------+
  FrameInfo info{
      // The frame header size and inlined shadow frames are already included in
      // env_.shadow_frames_and_spill_size.
      // Make sure we have at least one word for scratch in the epilogue.
      .header_and_spill_size =
          std::max(env_.shadow_frames_and_spill_size, kPointerSize),
      .saved_regs = env_.changed_regs & CALLEE_SAVE_REGS,
      .arg_buffer_size = env_.max_arg_buffer_size + env_.reserve_stack_size +
          env_.call_array_size,
  };
  if ((info.header_and_spill_size + info.saved_regs_size() +
       info.arg_buffer_size) %
      kStackAlign) {
    info.header_and_spill_size += kPointerSize;
  }
  spill_stack_size_ = env_.shadow_frames_and_spill_size;
  env_.last_callee_saved_reg_off =
      info.header_and_spill_size + info.saved_regs_size();
  env_.stack_frame_size = info.size();
  return info;
}

arch::Gp get_arg_location(int arg) {
#if defined(CINDER_X86_64)
  auto phyloc = get_arg_location_phy_location(arg);

  if (phyloc.isRegister()) {
    return x86::gpq(phyloc.loc);
  }
#elif defined(CINDER_AARCH64)
  auto phyloc = get_arg_location_phy_location(arg);

  if (phyloc.isRegister()) {
    return a64::x(phyloc.loc);
  }
#else
  CINDER_UNSUPPORTED
#endif

  JIT_ABORT("should only be used with first six args");
}

void NativeGenerator::linkDeoptPatchers(const asmjit::CodeHolder& code) {
  JIT_CHECK(code.hasBaseAddress(), "code not generated!");
  uint64_t base = code.baseAddress();
  for (const auto& udp : env_.pending_deopt_patchers) {
    uint64_t patchpoint = base + code.labelOffsetFromBase(udp.patchpoint);
    uint64_t deopt_exit = base + code.labelOffsetFromBase(udp.deopt_exit);
    udp.patcher->linkJump(patchpoint, deopt_exit);

    // Register patcher with the runtime if it is type-based.
    if (auto typed_patcher = dynamic_cast<TypeDeoptPatcher*>(udp.patcher)) {
      // The watch is installed in finalizePendingCompiles() for threaded
      // compiles, by which time the type may have changed without the watch
      // firing. Re-validate the patcher's assumptions before watching,
      // preferring a validator attached at the patchpoint's creation site.
      Context::TypeWatchValidator validator =
          func_->env.watchValidator(typed_patcher);
      if (validator == nullptr) {
        validator = [typed_patcher] {
          return typed_patcher->assumptionsStillValid();
        };
      }
      env_.ctx->watchType(
          typed_patcher->type(), typed_patcher, std::move(validator));
    }

    // Register patcher with the runtime if it watches a function.
    if (auto func_patcher = dynamic_cast<FuncCodeDeoptPatcher*>(udp.patcher)) {
      Context::FuncWatchValidator validator =
          func_->env.watchValidator(func_patcher);
      if (validator == nullptr) {
        validator = [func_patcher] {
          return func_patcher->assumptionsStillValid();
        };
      }
      env_.ctx->watchFunc(
          func_patcher->func(), func_patcher, std::move(validator));
    }
  }

  // Any patchers that aren't linked at this point are pointing to patch points
  // that were optimized out.  It's safe to delete them.
  std::erase_if(
      const_cast<hir::Function*>(func_)->code_patchers,
      [](std::unique_ptr<CodePatcher>& patcher) {
        return !patcher->isLinked();
      });
}

Py_ssize_t NativeGenerator::giJITDataOffset() {
  Py_ssize_t python_frame_slots =
      _PyFrame_NumSlotsForCodeObject(getFunction()->code);
  return _PyObject_VAR_SIZE(
      cinderx::getModuleState()->gen_type, python_frame_slots);
}

void NativeGenerator::generateStaticEntryPoint(
    Label finish_frame_setup,
    Label static_jmp_location,
    [[maybe_unused]] bool jit_to_jit) {
#if defined(CINDER_X86_64)
  auto static_entry_cursor = as_->cursor();
  as_->bind(static_jmp_location);

  if (jit_to_jit) {
    // Leading patchable NOP slot: when the register entry goes stale the relink
    // patch overwrites this with a JMP to the far-relink stub, a pure NOP->JMP
    // store that never touches the prologue below.  It is a 5-byte NOP so it is
    // exactly the width of the JMP rel32 that patchJump writes (kJmpNopBytes).
    // Static Python static entries are never patched, so they omit this slot.
    static constexpr uint8_t kJmpNopBytes[] = {0x0f, 0x1f, 0x44, 0x00, 0x00};
    as_->embed(kJmpNopBytes, sizeof(kJmpNopBytes));
  }

  generateFunctionEntry();

  size_t total_args = (size_t)getFunction()->numArgs();

  if (total_args + 1 > ARGUMENT_REGS.size()) {
    // Capture the extra args pointer from the stack. For generators on 3.12+
    // this must happen before frame linking replaces rbp.
    //
    // Stack arguments sit above the saved rbp and the return address, and on
    // Windows above the caller's shadow space as well.  Reading from rbp+16
    // there returns the shadow space's contents -- the caller's spilled
    // registers and return addresses -- instead of the arguments.
    as_->lea(x86::r10, x86::ptr(x86::rbp, 16 + kShadowSpaceSize));
  } else {
    for (int i = 0; i < 4; i++) {
      as_->nop();
    }
  }

  as_->jmp(finish_frame_setup);
  env_.addAnnotation("StaticEntryPoint", static_entry_cursor);
#elif defined(CINDER_AARCH64)
  // Emit the static entry point inline at the fixed-offset location.
  auto static_entry_cursor = as_->cursor();
  as_->bind(static_jmp_location);

  if (jit_to_jit) {
    // Leading patchable NOP: the relink patch overwrites this single word with
    // a B, which is a CMODX-safe (NOP->B) modification -- unlike overwriting
    // the prologue, which is not safe to modify while another core executes it.
    // Static Python static entries are never patched, so they omit this slot.
    as_->nop();
  }

  generateFunctionEntry();

  size_t total_args = (size_t)getFunction()->numArgs();

  if (total_args + 1 > ARGUMENT_REGS.size()) {
    // Capture the extra args pointer above the native stack frame record.
    as_->add(a64::x10, arch::fp, arch::kFrameRecordSize);
  } else {
    as_->nop();
  }

  as_->b(finish_frame_setup);
  env_.addAnnotation("StaticEntryPoint", static_entry_cursor);
#else
  CINDER_UNSUPPORTED
#endif
}

bool NativeGenerator::hasStaticEntry() const {
  PyCodeObject* code = getFunction()->code;
  return (code->co_flags & CI_CO_STATICALLY_COMPILED);
}

bool NativeGenerator::hasRegisterEntry() const {
  return hasStaticEntry() ||
      (env_.publishable_compile && isJitToJitCallTarget(getFunction()->code));
}

// Compiled code is published by patching the function's vectorcall, which
// skips the frame evaluator.  Tools such as Dynamo install their evaluator only
// around the code they manage, so a function compiled with no evaluator
// installed can later be called with one.  In PEP 523-only mode the vectorcall
// entry checks on every call and, while another evaluator is installed, sends
// the call through the interpreter so the evaluator sees the frame.  The
// interpreter's frame-entry check (Ci_JitFrameEntry) then runs the compiled
// code through its re-entry point, which skips this check.
bool NativeGenerator::needsFrameEvaluatorCheck() const {
  return getConfig().pep523_only &&
      !(getFunction()->code->co_flags & CI_CO_STATICALLY_COMPILED);
}

void NativeGenerator::generatePrologueBlocks(lir::BasicBlock* frameSetupBlock) {
  // Pre-assign finish_frame_setup to the frame setup block so
  // generateAssemblyBody binds it at the block's start.
  env_.block_label_map[frameSetupBlock] = env_.finish_frame_setup;

  // Build pre-body LIR blocks in assembly order. Each Generate* call appends
  // blocks to the end. The body blocks (from TranslateFunction) are already
  // at the front.
  //
  // We pre-allocate the entry block (for arg loading), remove it from the
  // list, generate all other prologue blocks (which append in the correct
  // order), then push the entry block back at the end — right before the
  // body blocks. A single rotate then moves the entire prologue prefix to
  // the front.
  //
  // Final block order:
  //   [wrapper?] [func_entry] [argcount/primitive] [typechecks?]
  //   [entry(args)] [body...] [exit] [resume?] [deopt_exits]
  auto& blocks = lir_func_->basicBlocks();
  size_t body_end = blocks.size();

  auto* entry_block = lir_func_->allocateBasicBlock();
  blocks.pop_back();
  env_.block_label_map[entry_block] = env_.correct_arg_count;

  // Boxed-return wrapper (if needed) — comes first so the vectorcall entry
  // falls through to it.
  Label generic_entry;
  if (func_->returnsPrimitive()) {
    generic_entry = as_->newLabel();
    env_.wrapper_exit = as_->newLabel();
    lir::GenerateBoxedReturnWrapperBlocks(
        lir_func_.get(), func_->return_type, generic_entry, env_.wrapper_exit);
  }

  // PEP 523-only mode: send calls back through a foreign frame evaluator
  // before setting up the frame.
  Label func_entry = generic_entry;
  if (needsFrameEvaluatorCheck()) {
    JIT_CHECK(
        !func_entry.isValid(),
        "Boxed-return wrapper and frame evaluator check are exclusive");
    func_entry = as_->newLabel();
    _PyFrameEvalFunction own_eval_frame = nullptr;
#ifdef ENABLE_INTERPRETER_LOOP
    own_eval_frame = Ci_EvalFrame;
#endif
    lir::GenerateFrameEvaluatorCheckBlock(
        lir_func_.get(),
        &CiInterpPre(ThreadedCompileContext::interpreter())->eval_frame,
        own_eval_frame,
        func_entry);
  }

  // Function entry prologue (push rbp / mov rbp, rsp).
  lir::GenerateFunctionEntryBlock(lir_func_.get());
  if (func_entry.isValid()) {
    env_.block_label_map[lir_func_->basicBlocks().back()] = func_entry;
  }

  // Argcount check or primitive-args prologue. The correct-args path
  // branches to correct_arg_count, which is assigned below to either the
  // typecheck dispatch block (if type checks exist) or the entry block.
  env_.prologue_exit = as_->newLabel();
  if (func_->has_primitive_args) {
    BorrowedRef<_PyTypedArgsInfo> info = func_->prim_args_info;
    env_.addReference(info);

    lir::GeneratePrimitiveArgsPrologueBlock(
        lir_func_.get(),
        reinterpret_cast<PyObject*>(info.get()),
        func_->returnsPrimitiveDouble(),
        env_.prologue_exit);
  } else {
    lir::GenerateArgcountCheckBlocks(
        lir_func_.get(),
        getFunction(),
        env_.correct_arg_count,
        env_.prologue_exit);
  }

  // Static argument type checking (if applicable).
  if (hasStaticEntry() && !func_->has_primitive_args &&
      !getFunction()->typed_args.empty()) {
    env_.static_arg_typecheck_failed_label = as_->newLabel();
    auto jt = lir::GenerateStaticTypeCheckBlocks(
        lir_func_.get(),
        entry_block,
        getFunction()->typed_args,
        getFunction()->numArgs(),
        &env_,
        env_.static_arg_typecheck_failed_label);
    env_.static_typecheck_table = jt.table;
    env_.static_typecheck_jt_entries = std::move(jt.entries);
    // Reassign correct_arg_count from entry_block to the dispatch block so
    // the argcount correct path and reentry go through type checks before
    // entry(args). entry_block gets a fresh label from emitLIRBlocks.
    env_.block_label_map.erase(entry_block);
    env_.block_label_map[jt.dispatch_block] = env_.correct_arg_count;
  }

  // Push entry_block back and populate it with arg loading.
  blocks.push_back(entry_block);
  lir::PopulateEntryBlock(entry_block, env_.arg_locations);

  // Move the prologue blocks from [body_end, end) to the front.
  std::rotate(blocks.begin(), blocks.begin() + body_end, blocks.end());
}

void NativeGenerator::generateCode(
    CodeHolder& codeholder,
    lir::BasicBlock* frameSetupBlock) {
  // computeFrameInfo() is called before generateAssemblyBody() so that
  // env_.last_callee_saved_reg_off is available to the exit block's custom
  // translators. All of computeFrameInfo()'s inputs
  // (shadow_frames_and_spill_size, changed_regs, max_arg_buffer_size) are set
  // during register allocation, which completes before generateCode() is
  // called.
  auto frame_info = computeFrameInfo();
  // Refuse an oversized frame before linkDeoptPatchers() registers any watch:
  // a throw after it frees patchers the Context still holds.
  JIT_THROW_IF(
      env_.stack_frame_size > std::numeric_limits<int16_t>::max(),
      "Frame size {} is too large",
      env_.stack_frame_size);

  // Populate frame layout fields on Environ for the kSetupFrame autogen
  // translator. These are computed from FrameInfo after register allocation.
  env_.resume_frame_total_size = frame_info.size();
  env_.resume_header_and_spill_size = frame_info.header_and_spill_size;
  env_.resume_saved_regs = frame_info.saved_regs;

  // --- Emit code in final assembly order ---
  //
  // The layout is:
  //   [static entry point]        (optional, at fixed negative offset)
  //   [reentry with processed args] (at fixed negative offset)
  //   [vectorcall entry label]
  //   [LIR blocks: wrapper → func_entry → argcount → typechecks → entry(args)
  //                → body → exit → resume → deopt_exits]
  //   [exit label]
  //   [typecheck failure stub]    (optional)
  //   [prologue exit stub]        (optional)
  //   [wrapper exit stub]         (optional)
  //   [aarch64 constant pool]     (optional)

  // Create labels used by both the raw-asm entry points and the LIR
  // prologue blocks. finish_frame_setup is bound by generatePrologueBlocks
  // to the frame setup block; correct_arg_count is bound to the entry block.
  env_.finish_frame_setup = as_->newLabel();
  env_.correct_arg_count = as_->newLabel();

  Label static_jmp_location = as_->newLabel();
  // Target for JIT-to-JIT call sites that cannot reach the link trampoline with
  // a relative call (code chunks are independent mmaps).  Emitted in this
  // function's own code below, so it is always reachable from its call sites.
  Label jit_to_jit_far_link_stub = as_->newLabel();
  // Target for the register-entry relink patch: this function's own register
  // entry is patched to branch here when it goes stale, and this stub jumps to
  // the relink trampoline.  Emitted in this function, so the patch's relative
  // branch always reaches it regardless of how far the relink trampoline is.
  Label jit_to_jit_far_relink_stub = as_->newLabel();
  // Static Python functions get a static register entry; ordinary functions
  // that are JIT-to-JIT call targets get a JIT-to-JIT register entry instead.
  // The two are mutually exclusive (see isJitToJitCallTarget).
  bool has_static_entry = hasStaticEntry();
  bool has_jit_to_jit_entry = !has_static_entry && env_.publishable_compile &&
      isJitToJitCallTarget(getFunction()->code);
  bool has_register_entry = has_static_entry || has_jit_to_jit_entry;
  if (has_register_entry) {
    // On free-threaded x86 a JIT-to-JIT entry is patched to the relink
    // trampoline by overwriting its leading NOP slot with a single atomic
    // 8-byte store, so the slot (i.e. the entry) must be 8-byte aligned.  The
    // alignment padding precedes the entry and shifts it and the vectorcall
    // entry equally, preserving the fixed entry offset.  (SP static entries are
    // never patched, so they don't need this; aarch64 uses a naturally-aligned
    // 4-byte store over its own leading NOP slot.)
    if constexpr (kFreeThreadedBuild && kBuildArch == Arch::kX86_64) {
      if (has_jit_to_jit_entry) {
        as_->align(AlignMode::kCode, 8);
      }
    }
    generateStaticEntryPoint(
        env_.finish_frame_setup, static_jmp_location, has_jit_to_jit_entry);
  }

  // Reentry point: dispatched to from rt::callWithIncorrectArgcount and
  // rt::callWithKeywordArgs after argument binding. Must be exactly
  // JITRT_CALL_REENTRY_OFFSET bytes before the vectorcall entry.
  auto arg_reentry_cursor = as_->cursor();
  Label correct_args_entry = as_->newLabel();
  as_->bind(correct_args_entry);
  generateFunctionEntry();

#if defined(CINDER_X86_64) && defined(_WIN32)
  // The near form, to match JITRT_CALL_REENTRY_OFFSET. A short jump cannot
  // reach `correct_arg_count` on Windows: the sret bridge the ABI forces into
  // the argcount check pushes it past the 127-byte limit.
  as_->long_().jmp(env_.correct_arg_count);
#elif defined(CINDER_X86_64)
  as_->short_().jmp(env_.correct_arg_count);
#elif defined(CINDER_AARCH64)
  as_->b(env_.correct_arg_count);
#else
  CINDER_UNSUPPORTED
#endif

  env_.addAnnotation("Reentry with processed args", arg_reentry_cursor);

  // Generate prologue LIR blocks (wrapper, func_entry, argcount, typechecks,
  // entry with arg loading) and prepend them to the body block list.
  generatePrologueBlocks(frameSetupBlock);

  // Vectorcall entry point. The prologue LIR blocks are first in the block
  // list, so the vectorcall entry falls through to them.
  Label vectorcall_entry_label = as_->newLabel();
  as_->bind(vectorcall_entry_label);

  // Append suffix blocks to the block list. These come after the body's exit
  // block but before code emission.
  if (getFunction()->code->co_flags & kCoFlagsAnyGenerator) {
    env_.gi_jit_data_offset = giJITDataOffset();

    auto* bb = lir_func_->resumeEntryBlock();
    JIT_CHECK(
        bb != nullptr,
        "Generator must have a resume entry block {}",
        lir_func_->hirFunc()->fullname);
    lir::PopulateResumeEntryBlock(bb, env_.gi_jit_data_offset, env_.frame_base);
    env_.block_label_map[bb] = env_.gen_resume_entry_label;
    lir_func_->basicBlocks().push_back(bb);
  }

  // Generate deopt exit LIR blocks (stage 1 + stage 2). These must be
  // appended before generateAssemblyBody because the body block translators
  // (Guard, DeoptPatchpoint) reference the deopt_exit_blocks map.
  env_.deopt_trampoline = getFunction()->code->co_flags & kCoFlagsAnyGenerator
      ? factory_.deoptTrampolineGenerators()
      : factory_.deoptTrampoline();
  lir::GenerateDeoptExitBlocks(lir_func_.get(), &env_);

  generateAssemblyBody(codeholder);

  as_->bind(env_.exit_label);

  if (env_.static_arg_typecheck_failed_label.isValid()) {
    auto static_typecheck_cursor = as_->cursor();
    as_->bind(env_.static_arg_typecheck_failed_label);

#if defined(CINDER_X86_64) && defined(_WIN32)
    // RSP is still at RBP here -- the body's frame is set up further down --
    // so the callee's shadow space would otherwise be this frame's saved RBP
    // and return address, which the `leave; ret` below reads back.
    //
    // The two primitive variants also return 16-byte structs, which the ABI
    // returns through a hidden sret pointer in RCX, shifting the four
    // vectorcall arguments one register along and kwnames onto the stack:
    //   [RSP + 0x30] sret struct (16 bytes)
    //   [RSP + 0x20] 4th arg (kwnames)
    //   [RSP + 0x00] shadow space (32 bytes)
    constexpr int kSretFrameSize = 64;
    constexpr int kSretStructOffset = 0x30;
    if (getFunction()->returnsPrimitive()) {
      as_->sub(x86::rsp, kSretFrameSize);
      as_->mov(x86::ptr(x86::rsp, 0x20), x86::r9);
      as_->mov(x86::r9, x86::r8);
      as_->mov(x86::r8, x86::rdx);
      as_->mov(x86::rdx, x86::rcx);
      as_->lea(x86::rcx, x86::ptr(x86::rsp, kSretStructOffset));
      if (getFunction()->returnsPrimitiveDouble()) {
        as_->call(
            reinterpret_cast<uint64_t>(
                rt::reportStaticArgTypecheckErrorsWithDoubleReturn));
        as_->movsd(x86::xmm0, x86::ptr(x86::rsp, kSretStructOffset));
        as_->movsd(x86::xmm1, x86::ptr(x86::rsp, kSretStructOffset + 8));
      } else {
        as_->call(
            reinterpret_cast<uint64_t>(
                rt::reportStaticArgTypecheckErrorsWithPrimitiveReturn));
        as_->mov(x86::rax, x86::ptr(x86::rsp, kSretStructOffset));
        as_->mov(x86::rdx, x86::ptr(x86::rsp, kSretStructOffset + 8));
      }
    } else {
      as_->sub(x86::rsp, kShadowSpaceSize);
      as_->call(reinterpret_cast<uint64_t>(rt::reportStaticArgTypecheckErrors));
    }
    // `leave` restores RSP from RBP, so none of the above is undone here.
    as_->leave();
    as_->ret();
#elif defined(CINDER_X86_64)
    if (getFunction()->returnsPrimitive()) {
      if (getFunction()->returnsPrimitiveDouble()) {
        as_->call(
            reinterpret_cast<uint64_t>(
                rt::reportStaticArgTypecheckErrorsWithDoubleReturn));
      } else {
        as_->call(
            reinterpret_cast<uint64_t>(
                rt::reportStaticArgTypecheckErrorsWithPrimitiveReturn));
      }
    } else {
      as_->call(reinterpret_cast<uint64_t>(rt::reportStaticArgTypecheckErrors));
    }
    as_->leave();
    as_->ret();
#elif defined(CINDER_AARCH64)
    if (getFunction()->returnsPrimitive()) {
      if (getFunction()->returnsPrimitiveDouble()) {
        as_->bl(rt::reportStaticArgTypecheckErrorsWithDoubleReturn);
      } else {
        as_->bl(rt::reportStaticArgTypecheckErrorsWithPrimitiveReturn);
      }
    } else {
      as_->bl(rt::reportStaticArgTypecheckErrors);
    }

    // leave + ret equivalent on aarch64
    as_->mov(a64::sp, arch::fp);
    as_->ldp(
        arch::fp, arch::lr, a64::ptr_post(a64::sp, arch::kFrameRecordSize));
    as_->ret(arch::lr);
#else
    CINDER_UNSUPPORTED
#endif

    env_.addAnnotation(
        "Static argument typecheck failure stub", static_typecheck_cursor);
  }

  // Prologue exit stub: the argcount-check LIR blocks branch here after
  // calling the keyword-args or incorrect-argcount helper. The helpers
  // return the result in the ABI return register; we just tear down the
  // minimal frame (push rbp / mov rbp, rsp) and return.
  if (env_.prologue_exit.isValid()) {
    as_->bind(env_.prologue_exit);
    generateFunctionExit();
  }

  // Boxed-return wrapper exit stub: the wrapper LIR blocks branch here
  // after boxing (or on error). Tears down the wrapper's own minimal frame.
  if (env_.wrapper_exit.isValid()) {
    as_->bind(env_.wrapper_exit);
    generateFunctionExit();
  }

  // Far-link stub: JIT-to-JIT call sites that cannot reach the link trampoline
  // with a relative call target this stub instead.  It branches to the link
  // trampoline with the argument registers intact (clobbering only a scratch
  // register that is not live at a call boundary).  Such sites stay on the
  // vectorcall path and are never optimized to a direct call.
  if (!env_.jit_to_jit_call_site_labels.empty()) {
    auto far_link_cursor = as_->cursor();
    as_->bind(jit_to_jit_far_link_stub);
    auto link = reinterpret_cast<uint64_t>(jitToJitLinkTrampoline());
#if defined(CINDER_X86_64)
    as_->mov(x86::rax, link);
    as_->jmp(x86::rax);
#elif defined(CINDER_AARCH64)
    as_->mov(a64::x16, link);
    as_->br(a64::x16);
#else
    CINDER_UNSUPPORTED
#endif
    env_.addAnnotation("JIT-to-JIT far-link stub", far_link_cursor);
  }

  // Far-relink stub: when this function's JIT-to-JIT register entry goes stale
  // it is patched to branch here; this stub jumps to the relink trampoline with
  // the argument registers intact.  Patching a relative branch from the entry
  // always reaches this in-function stub, even when the relink trampoline is
  // far.
  if (has_jit_to_jit_entry) {
    auto far_relink_cursor = as_->cursor();
    as_->bind(jit_to_jit_far_relink_stub);
    auto relink = reinterpret_cast<uint64_t>(jitToJitRelinkTrampoline());
#if defined(CINDER_X86_64)
    as_->mov(x86::rax, relink);
    as_->jmp(x86::rax);
#elif defined(CINDER_AARCH64)
    as_->mov(a64::x16, relink);
    as_->br(a64::x16);
#else
    CINDER_UNSUPPORTED
#endif
    env_.addAnnotation("JIT-to-JIT far-relink stub", far_relink_cursor);
  }

#if defined(CINDER_AARCH64)
  // Emit constant pool data for MovConstPool instructions. Each entry is an
  // 8-byte value loaded via PC-relative ldr.
  for (auto& [value, label] : env_.const_pool_labels) {
    as_->bind(label);
    as_->embed(&value, sizeof(value));
  }
#endif

  code_start_ = finalizeCode(*as_, getFunction()->fullname);

  // ------------- code_start_
  // ^
  // | JITRT_STATIC_ENTRY_OFFSET / JITRT_JIT_TO_JIT_ENTRY_OFFSET
  // | JITRT_CALL_REENTRY_OFFSET (6 bytes, 9 on Windows)
  // v
  // ------------- vectorcall_entry_
  if (has_register_entry) {
    int register_entry_offset = has_jit_to_jit_entry
        ? JITRT_JIT_TO_JIT_ENTRY_OFFSET
        : JITRT_STATIC_ENTRY_OFFSET;
    JIT_CHECK(
        codeholder.labelOffsetFromBase(static_jmp_location) ==
            codeholder.labelOffsetFromBase(vectorcall_entry_label) +
                register_entry_offset,
        "bad register-entry offset {} ",
        codeholder.labelOffsetFromBase(vectorcall_entry_label) -
            codeholder.labelOffsetFromBase(static_jmp_location));
  }
  JIT_CHECK(
      codeholder.labelOffset(correct_args_entry) ==
          codeholder.labelOffset(vectorcall_entry_label) +
              JITRT_CALL_REENTRY_OFFSET,
      "bad re-entry offset, correct_args_entry={}, vectorcall_entry={}",
      codeholder.labelOffset(correct_args_entry),
      codeholder.labelOffset(vectorcall_entry_label));

  linkDeoptPatchers(codeholder);
  if constexpr (kLightweightFrames) {
    env_.code_rt->debugInfo()->resolvePending(
        env_.pending_debug_locs, *getFunction(), codeholder);
  }

  // Resolve callsite->deopt-exit label pairs (recorded in TranslateGuard)
  // to addresses now that code is finalized.
  {
    uint64_t base = codeholder.baseAddress();
    for (const auto& entry : env_.callsite_deopt_pending) {
      uintptr_t return_addr =
          base + codeholder.labelOffsetFromBase(entry.return_addr_label);
      uintptr_t exit_addr =
          base + codeholder.labelOffsetFromBase(entry.deopt_exit_label);
      env_.code_rt->addCallsiteDeoptExit(return_addr, exit_addr);
    }
  }

  vectorcall_entry_ = static_cast<char*>(code_start_) +
      codeholder.labelOffsetFromBase(vectorcall_entry_label);

  // Resolve JIT-to-JIT call-site labels (bound at the first byte of each E8
  // rel32 placeholder) to absolute addresses, and fill in the displacement to
  // the link trampoline.  The addresses are also retained for the stale-code
  // GC.
  if (!env_.jit_to_jit_call_site_labels.empty()) {
    uint64_t base = codeholder.baseAddress();
    auto link = reinterpret_cast<uintptr_t>(jitToJitLinkTrampoline());
    JIT_CHECK(link != 0, "JIT-to-JIT link trampoline not initialized");
    uintptr_t far_link_stub =
        base + codeholder.labelOffsetFromBase(jit_to_jit_far_link_stub);
    env_.jit_to_jit_call_sites.clear();
    env_.jit_to_jit_call_sites.reserve(env_.jit_to_jit_call_site_labels.size());
    for (auto [label, site] : env_.jit_to_jit_call_site_labels) {
      uintptr_t call_site = base + codeholder.labelOffsetFromBase(label);
      // First execution dispatches to the link trampoline, which patches this
      // site to the callee's register entry.  If the trampoline is too far for
      // a relative call (code chunks are independent mmaps), route through the
      // in-function far-link stub instead -- the site then stays on the
      // vectorcall path and is never optimized (the link shim won't patch a
      // site that cannot reach the trampoline directly).
      uintptr_t target = link;
      if (!inRelBranchRange(call_site, link)) {
        JIT_DLOG(
            "JIT-to-JIT call site at {:#x} cannot reach the link trampoline; "
            "routing through the far-link stub",
            call_site);
        target = far_link_stub;
        JIT_CHECK(
            inRelBranchRange(call_site, far_link_stub),
            "JIT-to-JIT far-link stub unreachable from call site {:#x}",
            call_site);
      }
      patchCall(call_site, target);
      site.address = call_site;
      env_.jit_to_jit_call_sites.push_back(site);
    }
    std::sort(
        env_.jit_to_jit_call_sites.begin(),
        env_.jit_to_jit_call_sites.end(),
        [](const auto& a, const auto& b) { return a.address < b.address; });
  }

  // Resolve the far-relink stub address so the register-entry relink patch can
  // target it (it runs later, when the function is deopted/deallocated).
  if (has_jit_to_jit_entry) {
    jit_to_jit_far_relink_stub_ = static_cast<char*>(code_start_) +
        codeholder.labelOffsetFromBase(jit_to_jit_far_relink_stub);
  }

  for (auto& entry : env_.unresolved_gen_entry_labels) {
    entry.first->setResumeTarget(
        codeholder.labelOffsetFromBase(entry.second) +
        codeholder.baseAddress());
  }

  // allocateGenAndInterpreterFrame reads the resume entry out of the
  // CodeRuntime rather than taking it as an argument, which keeps that call
  // down to four arguments.
  if (getFunction()->code->co_flags & kCoFlagsAnyGenerator) {
    auto resume_entry = static_cast<uintptr_t>(
        codeholder.baseAddress() +
        codeholder.labelOffsetFromBase(env_.gen_resume_entry_label));
    env_.code_rt->setGenResumeEntry(
        reinterpret_cast<GenResumeFunc>(resume_entry));
  }

  // Resolve the static type check jump table entries now that block labels
  // have been bound to code addresses.
  for (auto& [index, block] : env_.static_typecheck_jt_entries) {
    auto label = map_get(env_.block_label_map, block);
    env_.static_typecheck_table[index] = reinterpret_cast<void*>(
        codeholder.baseAddress() + codeholder.labelOffsetFromBase(label));
  }

  // After code generation CodeHolder->codeSize() *should* return the actual
  // size of the generated code and associated data. This relies on the
  // implementation of asmjit::JitRuntime::_add and may break in the future.
  JIT_DCHECK(
      codeholder.codeSize() < INT_MAX, "Code size is larger than INT_MAX");
  compiled_size_ = codeholder.codeSize();

  JIT_LOGIF(
      getConfig().log.dump_asm,
      "Disassembly for {}\n{}",
      getFunction()->fullname,
      env_.annotations.disassemble(
          cinderx::getModuleState()->symbolizer.get(),
          code_start_,
          codeholder));
  {
    for (auto& x : env_.function_indirections) {
      *x.second.indirect = factory_.failedDeferredCompileTrampoline();
    }
  }

  const hir::Function* func = getFunction();
  if (!func->perf_name.empty()) {
    auto symbol_name =
        fmt::format("{}:{}", perf::kFuncSymbolPrefix, func->perf_name);
    emitPerfEvents(codeholder, code_start_, symbol_name.c_str());
  }

  // Unwind info for this code was registered by the code allocator in
  // `finalizeCode`, once per chunk or once per allocation, and is
  // deregistered when the allocator frees the code.
}

#ifdef __ASM_DEBUG
const char* NativeGenerator::getPyFunctionName() const {
  return PyUnicode_AsUTF8(getFunction()->code->co_name);
}
#endif

void NativeGenerator::generateAssemblyBody(const asmjit::CodeHolder& code) {
  emitLIRBlocks(&env_, lir_func_.get(), &code, &metadata_);
}

// Stack space needed below the root frame's slot for the interpreter frames
// of inlined functions. Each inlined frame's slot sits directly below its
// caller's (see frameOffsetOf() in the LIR generator), so this is the deepest
// sum of inlined frame sizes along any inline chain, not counting the root
// frame, which is reserved separately. Unlike the root frame, an inlined
// frame's pointer is the start of its slot and its FrameHeader lies just below
// that, so the deepest frame's header needs kFrameHeaderOverhead more bytes.
//
// Lazy frames are never written to the stack (deopt materializes them from
// metadata), so they get no space. A lazy region only nests lazy or eliminated
// regions, so leaving them out doesn't move any frame that is written.
//
// This must work with nullptr HIR functions because it's valid to call
// NativeGenerator with only LIR (e.g., from a test). In the case of an
// LIR-only function, there is no HIR inlining.
int NativeGenerator::calcInlineStackSize(const hir::Function* func) {
  if (func == nullptr) {
    return 0;
  }
  int result = 0;
  for (const auto& block : func->cfg.blocks) {
    for (const auto& instr : block) {
      if (instr.opcode() != hir::Opcode::kBeginInlinedFunction) {
        continue;
      }
      auto bif = static_cast<const BeginInlinedFunction*>(&instr);
      if (bif->lazyFrames()) {
        continue;
      }
      int depth = frameHeaderSize(bif->code());
      for (auto frame = bif->callerFrameState(); frame->parent != nullptr;
           frame = frame->parent) {
        depth += frameHeaderSize(frame->code);
      }
      depth += static_cast<int>(kFrameHeaderOverhead);
      result = std::max(depth, result);
    }
  }
  return result;
}

NativeGeneratorFactory::NativeGeneratorFactory(bool publishable_compiles)
    : publishable_compiles_(publishable_compiles) {}

void* NativeGeneratorFactory::deoptTrampoline() {
  return getOrCreateTrampoline(
      deopt_trampoline_, [] { return generateDeoptTrampoline(false); });
}

void* NativeGeneratorFactory::deoptTrampolineGenerators() {
  return getOrCreateTrampoline(deopt_trampoline_generators_, [] {
    return generateDeoptTrampoline(true);
  });
}

void* NativeGeneratorFactory::failedDeferredCompileTrampoline() {
  return getOrCreateTrampoline(failed_deferred_compile_trampoline_, [] {
    return generateFailedDeferredCompileTrampoline();
  });
}

void NativeGeneratorFactory::ensureJitToJitTrampolines() {
  std::call_once(jit_to_jit_trampolines_once_, [this] {
    jit_to_jit_link_trampoline_ = generateJitToJitLinkTrampoline();
    jit_to_jit_relink_trampoline_ = generateJitToJitRelinkTrampoline();
    setJitToJitTrampolines(
        jit_to_jit_link_trampoline_, jit_to_jit_relink_trampoline_);
  });
}

std::unique_ptr<NativeGenerator> NativeGeneratorFactory::operator()(
    const hir::Function* func) {
  return std::make_unique<NativeGenerator>(func, *this);
}

} // namespace cinderx::jit::codegen
