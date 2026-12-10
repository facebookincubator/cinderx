// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

// Exporting Ci_PyFunction_Vectorcall and getInterpretedVectorcall.
#include "cinderx/module_c_state.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The CinderX frame evaluator function (interpreter loop).
 */
PyObject* _Py_HOT_FUNCTION Ci_EvalFrame(
    PyThreadState* tstate,
    struct _PyInterpreterFrame* f,
    int throwflag);

/*
 * Frame-entry JIT check, defined in interpreter_base.cpp.  Returns true
 * if the frame was consumed and *result holds its result (or NULL with an
 * error set); returns false if the frame should be interpreted normally.
 * caller_frame is the frame that was current before frame was pushed.
 */
bool Ci_JitFrameEntry(
    PyThreadState* tstate,
    struct _PyInterpreterFrame* frame,
    struct _PyInterpreterFrame* caller_frame,
    PyObject** result);

/*
 * General vectorcall entry point to a function compiled by the Static Python
 * compiler.  The function will be executed in the interpreter.
 */
PyObject* Ci_StaticFunction_Vectorcall(
    PyObject* func,
    PyObject* const* stack,
    size_t nargsf,
    PyObject* kwnames);

/*
 * Optimized form of Ci_StaticFunction_Vectorcall, where all arguments are
 * guaranteed to have the correct type and do not use `kwnames`.
 */
PyObject* Ci_PyFunction_CallStatic(
    PyFunctionObject* func,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames);

/*
 * Install the CinderX frame evaluator function into the runtime.
 */
int Ci_InitFrameEvalFunc();

/*
 * Remove the CinderX frame evaluator function from the runtime.
 */
void Ci_FiniFrameEvalFunc();

void Ci_InitOpcodes();

#ifdef __cplusplus
}
#endif
