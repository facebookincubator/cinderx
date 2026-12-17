// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/root_frame.h"

#include "cinderx/Common/code.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/lir/interpframe.h"

namespace cinderx::jit {

void initRootFrame(
    [[maybe_unused]] PyThreadState* tstate,
    [[maybe_unused]] _PyInterpreterFrame* frame,
    [[maybe_unused]] _PyInterpreterFrame* previous,
    [[maybe_unused]] PyFunctionObject* func,
    [[maybe_unused]] CodeRuntime* code_rt,
    [[maybe_unused]] _Py_CODEUNIT* instr_ptr) {
#if CINDER_LAZY_ROOT_FRAMES
  using lir::FrameFieldKind;

  BorrowedRef<> reifier = code_rt->reifier();
  auto* base = reinterpret_cast<uint8_t*>(frame);
  for (size_t i = 0; i < lir::kFrameInitTable.num_fields; i++) {
    const lir::FrameFieldInit& field = lir::kFrameInitTable.fields[i];
    uint64_t value = 0;
    switch (field.kind) {
      case FrameFieldKind::kExecutable:
        value = reinterpret_cast<uint64_t>(func->func_code);
        break;
      case FrameFieldKind::kPrevFrame:
        value = reinterpret_cast<uint64_t>(previous);
        break;
      case FrameFieldKind::kFuncObj:
        value = reinterpret_cast<uint64_t>(func);
        break;
      case FrameFieldKind::kFrameReifier:
        value = reinterpret_cast<uint64_t>(reifier.get());
        break;
      case FrameFieldKind::kInstrPtr:
        value = reinterpret_cast<uint64_t>(instr_ptr);
        break;
      case FrameFieldKind::kStackPointer:
        value = reinterpret_cast<uint64_t>(frame->localsplus);
        break;
      case FrameFieldKind::kBuiltins:
        value = reinterpret_cast<uint64_t>(func->func_builtins);
        break;
      case FrameFieldKind::kGlobals:
        value = reinterpret_cast<uint64_t>(func->func_globals);
        break;
      case FrameFieldKind::kCodeRuntime:
        value = reinterpret_cast<uint64_t>(code_rt);
        break;
      case FrameFieldKind::kThreadState:
        value = reinterpret_cast<uint64_t>(tstate);
        break;
      case FrameFieldKind::kFrameFlagsByte:
#if CINDER_FRAME_HAS_JIT_MARKER
        value = lir::kInitialFrameFlags;
#else
        JIT_ABORT("kFrameFlagsByte is unsupported on this build");
#endif
        break;
      case FrameFieldKind::kZero:
      case FrameFieldKind::kOwnerThread:
      case FrameFieldKind::kFrameHeaderFunc:
        static_assert(FRAME_OWNED_BY_THREAD == 0);
        break;
    }
    uint8_t* dst = base + field.offset;
    switch (lir::bitSize(field.data_type)) {
      case 8:
        *dst = static_cast<uint8_t>(value);
        break;
      case 16:
        *reinterpret_cast<uint16_t*>(dst) = static_cast<uint16_t>(value);
        break;
      case 32:
        *reinterpret_cast<uint32_t*>(dst) = static_cast<uint32_t>(value);
        break;
      case 64:
        *reinterpret_cast<uint64_t*>(dst) = value;
        break;
      default:
        JIT_ABORT("Unexpected frame field width");
    }
  }
  Py_INCREF(reifier);
#else
  JIT_ABORT("Lazy root frames are not supported on this build");
#endif
}

void revealFrame(
    [[maybe_unused]] PyThreadState* tstate,
    [[maybe_unused]] _PyInterpreterFrame* frame) {
#if CINDER_LAZY_ROOT_FRAMES
  if (!isHiddenJitFrame(frame)) {
    return;
  }
  // Hidden frames are never generator frames, so the header sits directly in
  // front of the frame. jitFrameGetHeader() can't be used: it reads the code
  // object from f_executable.
  CodeRuntime* code_rt =
      (reinterpret_cast<FrameHeader*>(frame) - 1)->code_runtime;
  BorrowedRef<PyCodeObject> code = code_rt->code();
  JIT_DCHECK(
      numFreevars(code) == 0,
      "Hidden frame of {} has free variables, which reveal doesn't fill in",
      codeQualname(code));
  // Start at the first traceable instruction so that CPython treats the frame
  // as complete. The reifier computes the real location from the return
  // address when something asks for it.
  _Py_CODEUNIT* instr_ptr = _PyCode_CODE(code.get()) + code->_co_firsttraceable;
  initRootFrame(
      tstate,
      frame,
      frame->previous,
      reinterpret_cast<PyFunctionObject*>(frameFunction(frame)),
      code_rt,
      instr_ptr);
#endif
}

int revealFrames(PyThreadState* tstate) {
  int revealed = 0;
  for (_PyInterpreterFrame* frame = currentFrame(tstate); frame != nullptr;
       frame = frame->previous) {
    if (isHiddenJitFrame(frame)) {
      revealFrame(tstate, frame);
      revealed++;
    }
  }
  return revealed;
}

} // namespace cinderx::jit
