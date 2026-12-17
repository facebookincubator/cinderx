// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "internal/pycore_frame.h"

#if PY_VERSION_HEX >= 0x030E0000
#include "internal/pycore_interpframe_structs.h"
#endif

#include "cinderx/Jit/code_runtime.h"

namespace cinderx::jit {

// Initialize the root frame slot of a compiled function as an ordinary
// lightweight frame owned by the thread, with `previous` as its caller and
// `instr_ptr` as its location, and take a reference to the compilation's
// reifier. Fills the same fields as the framed prologue, from
// lir::kFrameInitTable. Doesn't link the frame. Only supported on builds with
// CINDER_LAZY_ROOT_FRAMES.
void initRootFrame(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame,
    _PyInterpreterFrame* previous,
    PyFunctionObject* func,
    CodeRuntime* code_rt,
    _Py_CODEUNIT* instr_ptr);

// Turn a hidden frame (see isHiddenJitFrame()) on `tstate`'s frame chain into
// an ordinary lightweight frame, in place. It stays linked where it is. Does
// nothing if `frame` isn't hidden. Doesn't fill in free variables, so the
// frame must belong to a function without any.
void revealFrame(PyThreadState* tstate, _PyInterpreterFrame* frame);

// Reveal every hidden frame on `tstate`'s frame chain, and return how many
// there were.
int revealFrames(PyThreadState* tstate);

} // namespace cinderx::jit
