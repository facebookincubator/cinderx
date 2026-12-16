// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "internal/pycore_frame.h"

#if PY_VERSION_HEX >= 0x030E0000
#include "internal/pycore_interpframe_structs.h"
#endif

#include "cinderx/Common/ref.h"
#include "cinderx/Jit/code_runtime.h"
#include "cinderx/Jit/frame_header.h"
#include "cinderx/module_state.h"

namespace cinderx::jit {

// A singleton reifier object that was set _PyInterpreterFrame's f_funcobj
// to. The Python runtime will call this object when it needs a complete
// frame.
struct JitFrameReifier {
  PyObject_HEAD
  vectorcallfunc vectorcall;
};

extern PyType_Spec JitFrameReifier_Spec;

// The vectorcallfunc which gets used for our singleton JitFrameReifier object.
PyObject* jitFrameReifierVectorcall(
    JitFrameReifier* state,
    PyObject* const* args,
    size_t nargsf);

// Initializes lazily populated data in the frame. This can include the locals,
// builtins, globals, etc...
void jitFramePopulateFrame(_PyInterpreterFrame* frame);

// Initializes the frame so that it holds directly onto the function object
// removing the reifier object. This is required before returning execution
// to the interpreter.
void jitFrameRemoveReifier(_PyInterpreterFrame* frame);

// Turns a stack allocated interpreter frame into a slab allocated one.
_PyInterpreterFrame* convertInterpreterFrameFromStackToSlab(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame);

// Gets the PyFunctionObject that is stashed away in a JIT frame. We
// store the function as an extra local.
BorrowedRef<PyFunctionObject> jitFrameGetFunction(_PyInterpreterFrame* frame);
// Sets the PyFunctionObject to be stashed away in an interpreter frame.
void jitFrameSetFunction(_PyInterpreterFrame* frame, PyFunctionObject* func);

// Checks if the interpreter frame is an inlined JIT frame (tagged with
// JIT_FRAME_INLINED in the FrameHeader).
bool isInlinedFrame(_PyInterpreterFrame* frame);

FrameHeader* jitFrameGetHeader(_PyInterpreterFrame* frame);

// Returns the runtime for the compilation that created this JIT frame.
CodeRuntime* jitFrameGetCodeRuntime(_PyInterpreterFrame* frame);

// Like _PyFrame_ClearExceptCode but will handle partially initialized
// JIT frames and only clean up the necessary state.
void jitFrameClearExceptCode(
    _PyInterpreterFrame* frame,
    FrameHeader* generator_header = nullptr);

// Initializes a JIT interpreter frame. Equivalent to _PyFrame_Initialize
// accounting for version differences.
void jitFrameInit(
    PyThreadState* tstate,
    _PyInterpreterFrame* frame,
    PyFunctionObject* func,
    PyCodeObject* code,
    int null_locals_from,
    _frameowner owner,
    _PyInterpreterFrame* previous);

Ref<> makeFrameReifier(BorrowedRef<PyCodeObject> code);

// Whether `frame` is a hidden frame. Always false on builds without
// CINDER_LAZY_ROOT_FRAMES.
//
// A hidden frame is the root frame of a compiled function, linked into the
// thread's frame chain but owned by FRAME_OWNED_BY_INTERPRETER, so that
// CPython skips it as an incomplete frame. Only its previous, f_funcobj,
// f_executable (the function's code object), and FrameHeader::code_runtime
// fields are valid, and it holds no references. The interpreter's own entry
// frames have the same owner but hold None in f_executable. Holding the code
// object there also gives the few places in CPython that read the current
// frame's code without skipping incomplete frames the right answer: compile()
// inherits the function's compiler flags through it. Revealing a hidden frame
// turns it into an ordinary lightweight frame in place (see revealFrame()).
bool isHiddenJitFrame(_PyInterpreterFrame* frame);

// Walk all thread stacks and patch JIT frame return addresses to their
// per-callsite deopt exit stubs, causing frames to deopt on return.
// Requires lightweight frames or the JIT frame marker.
void deoptAllJitFramesOnStack();

#if defined(META_PYTHON) && defined(Py_GIL_DISABLED)
void registerJitGCDeferredRefVisitor(PyInterpreterState* interp);
void clearJitGCDeferredRefVisitor(PyInterpreterState* interp);
#endif

} // namespace cinderx::jit
