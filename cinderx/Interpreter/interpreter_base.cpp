// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/python.h"

#include "internal/pycore_pyerrors.h"

#include "cinderx/Common/code.h"
#include "cinderx/Common/extra-py-flags.h"
#include "cinderx/Common/log.h"
#include "cinderx/Interpreter/interpreter.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/UpstreamBorrow/borrowed.h"

#if PY_VERSION_HEX < 0x030D0000
#include "internal/pycore_frame.h"
#else
#include "internal/pycore_interpframe.h"
#include "internal/pycore_stackref.h"
#endif

#include <cassert>

#if PY_VERSION_HEX >= 0x030D0000
#include "internal/pycore_function.h"
#endif

#if PY_VERSION_HEX < 0x030D0000 && defined(ENABLE_EVAL_HOOK)
#include "cinder/hooks.h"
#endif

using namespace cinderx;

extern "C" {

int Ci_InitFrameEvalFunc() {
#ifdef ENABLE_INTERPRETER_LOOP
  Ci_SetStaticFunctionVectorcall(Ci_StaticFunction_Vectorcall);
#ifdef ENABLE_EVAL_HOOK
  Ci_hook_EvalFrame = Ci_EvalFrame;
#elif defined(ENABLE_PEP523_HOOK)
  // Allow borrowed specialization code to recognize CinderX's evaluator.
  Ci_SetEvalFrameFunc(Ci_EvalFrame);
  auto interp = _PyInterpreterState_GET();
  auto current_eval_frame = _PyInterpreterState_GetEvalFrameFunc(interp);
  if (current_eval_frame == Ci_EvalFrame) {
    return 0;
  }
  if (current_eval_frame != _PyEval_EvalFrameDefault) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "CinderX tried to set a frame evaluator function but something else "
        "has done it first, this is not supported");
    return -1;
  }

  _PyInterpreterState_SetEvalFrameFunc(interp, Ci_EvalFrame);
#if PY_VERSION_HEX >= 0x030F0000
  _PyInterpreterState_SetEvalFrameAllowSpecialization(interp, 1);
#endif
#endif
#endif

  return 0;
}

void Ci_FiniFrameEvalFunc() {
#ifdef ENABLE_INTERPRETER_LOOP
  Ci_SetStaticFunctionVectorcall(nullptr);
#ifdef ENABLE_EVAL_HOOK
  Ci_hook_EvalFrame = nullptr;
#elif defined(ENABLE_PEP523_HOOK)
  _PyInterpreterState_SetEvalFrameFunc(_PyInterpreterState_GET(), nullptr);
  Ci_SetEvalFrameFunc(nullptr);
#endif
#endif
}

// Defined in the version-specific ceval code included by interpreter.c
// (renamed to _CiEval_FrameClearAndPop by borrowed.h on 3.14+). Without
// the interpreter loop that code is not compiled, so call CPython's
// function directly instead of the renamed one.
#if PY_VERSION_HEX >= 0x030D0000 && !defined(ENABLE_INTERPRETER_LOOP)
#undef _PyEval_FrameClearAndPop
#endif
void _PyEval_FrameClearAndPop(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame);

// Unlinks frame from the thread's frame chain, making caller_frame current
// again. The frame stays allocated on the data stack and keeps owning its
// localsplus, so its bound arguments can be lent to the compiled code.
static void Ci_JitFrameEntryUnlink(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame,
    _PyInterpreterFrame* caller_frame) {
  frame->previous = caller_frame;
#if PY_VERSION_HEX >= 0x030D0000
  tstate->current_frame = caller_frame;
#else
  tstate->cframe->current_frame = caller_frame;
#endif
}

// Clears and frees a frame unlinked by Ci_JitFrameEntryUnlink, as the
// interpreter loop does when a frame returns. The frame must be the top of
// the data stack again.
static void Ci_JitFrameEntryClear(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame) {
#if PY_VERSION_HEX >= 0x030D0000
  _PyEval_FrameClearAndPop(tstate, frame);
#else
  // _PyEval_FrameClearAndPop is static in the borrowed 3.12 ceval code
  // and cannot be called from this TU; replicate clear_thread_frame().
  assert(frame->owner == FRAME_OWNED_BY_THREAD);
  tstate->c_recursion_remaining--;
  assert(frame->frame_obj == NULL || frame->frame_obj->f_frame == frame);
  _PyFrame_ClearExceptCode(frame);
  Py_DECREF(frame->f_code);
  tstate->c_recursion_remaining++;
  _PyThreadState_PopFrame(tstate, frame);
#endif
}

// Calls the re-entry point with the nargs bound arguments in frame's
// localsplus, borrowing the frame's references to them.
static PyObject* Ci_JitFrameEntryCall(
    vectorcallfunc reentry,
    PyObject* func,
    _PyInterpreterFrame* frame,
    Py_ssize_t nargs) {
#if PY_VERSION_HEX < 0x030D0000
  // The bound arguments already sit in localsplus in the order the
  // JIT re-entry point expects them
  return reentry(func, frame->localsplus, (size_t)nargs, nullptr);
#else
  // Stack references may carry tag bits, so strip them into a separate
  // array, falling back to the heap only for very large parameter lists.
  constexpr Py_ssize_t kMaxStackArgs = 24;
  PyObject* stack_args[kMaxStackArgs];
  PyObject** args = stack_args;
  if (nargs > kMaxStackArgs) {
    args = (PyObject**)PyMem_Malloc((size_t)nargs * sizeof(PyObject*));
    if (args == nullptr) {
      return PyErr_NoMemory();
    }
  }
  for (Py_ssize_t i = 0; i < nargs; i++) {
#ifdef Py_GIL_DISABLED
    // The free-threaded GC only finds deferred references through frames
    // linked from the thread state, which this frame no longer is.
    frame->localsplus[i] = PyStackRef_AsStrongReference(frame->localsplus[i]);
#endif
    args[i] = PyStackRef_AsPyObjectBorrow(frame->localsplus[i]);
  }
  PyObject* result = reentry(func, args, (size_t)nargs, nullptr);
  if (args != stack_args) {
    PyMem_Free(args);
  }
  return result;
#endif
}

// If the function behind a fresh frame is JIT-compiled, run the compiled
// entry point instead of interpreting the frame.  Uses when PEP-523 is
// hooked and we're not allowing the vectorcall entry point to proceed.
bool Ci_JitFrameEntry(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame,
    _PyInterpreterFrame* caller_frame,
    PyObject** result) {
  JIT_DCHECK(Ci_GetPep523Only(), "should be hooked");
  JIT_DCHECK(!PyErr_Occurred(), "no errors should be present");

#if PY_VERSION_HEX < 0x030D0000
  BorrowedRef<PyFunctionObject> func{frame->f_funcobj};
  BorrowedRef<PyCodeObject> code{frame->f_code};
#else
  BorrowedRef<PyFunctionObject> func{
      PyStackRef_AsPyObjectBorrow(frame->f_funcobj)};
  BorrowedRef<PyCodeObject> code{_PyFrame_GetCode(frame)};
#endif
  JIT_DCHECK(code != nullptr, "should have code");
  if (code->co_flags & (CO_ASYNC_GENERATOR | CI_CO_STATICALLY_COMPILED)) {
    return false;
  }

  // We only JIT entry when we're at the start of the function
#if PY_VERSION_HEX < 0x030D0000
  if (_PyInterpreterFrame_LASTI(frame) != -1) {
    return false;
  }
#else
  _Py_CODEUNIT* bytecode = _PyFrame_GetBytecode(frame);
  if (frame->instr_ptr != bytecode) {
    return false;
  }
#endif

  // Fresh frames are always thread-owned: _PyFrame_Initialize sets the
  // owner, and ownership only changes to generator-owned inside
  // RETURN_GENERATOR, which also advances the frame past the freshness
  // check above. Clearing below requires thread ownership.
  JIT_DCHECK(
      frame->owner == FRAME_OWNED_BY_THREAD, "should have a fresh frame");
  Ci_JitFrameEntryCompileFunc compile = Ci_GetJitFrameEntryCompile();
  if (compile == nullptr) {
    return false;
  }
  vectorcallfunc entry = compile(func);
  if (entry == nullptr && _PyErr_Occurred(tstate) == nullptr) {
    return false;
  }

  // Unlink the frame first, the JIT will push it's own frame
  Ci_JitFrameEntryUnlink(tstate, frame, caller_frame);

  if (entry != nullptr) {
    *result = Ci_JitFrameEntryCall(
        JITRT_GET_REENTRY(entry), func.getObj(), frame, totalCodeArgs(code));
  } else {
    *result = nullptr;
  }

  Ci_JitFrameEntryClear(tstate, frame);
  return true;
}

} // extern "C"
