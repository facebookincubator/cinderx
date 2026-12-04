// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/code_extra.h"

#if PY_VERSION_HEX >= 0x030D0000
#include "internal/pycore_code.h"
#endif

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Gets the qualified name of the code object or "<null>" if it's not set.
const char* codeName(PyCodeObject* code);

// Get the internal _Py_CODEUNIT buffer from a code object.
_Py_CODEUNIT* codeUnit(PyCodeObject* code);

// Read the code unit at the given index. Instrumentation can rewrite code
// units while other threads read them, so free-threaded builds use a relaxed
// atomic load, matching CPython's _Py_GetBaseCodeUnit().
_Py_CODEUNIT loadCodeUnit(PyCodeObject* code, int index);

// Count the number of "indices" in a code object.  This used to make more sense
// when each instruction occupied a fixed number of bytes in the bytecode.  In
// some cases it's still helpful to consider sizeof(_Py_CODEUNIT) sized chunks.
size_t countIndices(PyCodeObject* code);

// Convert a specialized opcode back to its base form.
int unspecialize(int opcode);

// Convert an instrumented opcode back to its base form.
int uninstrument(PyCodeObject* code, int index);

// Get the name of a Python opcode.
const char* opcodeName(int opcode);

// Get the name index from a LOAD_ATTR's oparg.
int loadAttrIndex(int oparg);

// Get the name index from a LOAD_GLOBAL's oparg.
int loadGlobalIndex(int oparg);

// Initialize and finalize the index of the extra data Cinder attaches onto code
// objects.
void initCodeExtraIndex();
void finiCodeExtraIndex();

// Get the extra data object associated with a code object. Lazily allocates
// this data if this is the first access. Returns nullptr on failure with no
// Python error set.
CodeExtra* codeExtra(PyCodeObject* code);

// Get the extra data object associated with a code object, without allocating
// it if it doesn't exist yet.  Unlike codeExtra() this is safe to call without
// the GIL.  Returns nullptr if there is no data.
CodeExtra* codeExtraIfPresent(PyCodeObject* code);

// Get the number of times a code object has been called by the interpreter.
// Calls to JIT-compiled code objects are currently uncounted.
size_t codeCallCount(PyCodeObject* code);

// Get the estimated number of bytecode code units that a code object has
// executed in interpreted loops.
size_t codeInterpretedBytecodeCount(PyCodeObject* code);

// Whether the bytecode at the given code-unit index is covered by an entry
// in the code object's exception table, i.e. an exception raised there
// would be handled inside the code object. A malformed table is treated
// as covering the index.
bool bytecodeIndexInExceptionHandler(PyCodeObject* code, int index);

// Count the various frame variables that a code object will use.
int numLocals(PyCodeObject* code);
int numCellvars(PyCodeObject* code);
int numFreevars(PyCodeObject* code);
int numLocalsplus(PyCodeObject* code);

#if PY_VERSION_HEX >= 0x030E0000
#include "internal/pycore_instruments.h"

uint8_t Cix_GetOriginalOpcode(
    _PyCoLineInstrumentationData* line_data,
    int index);
#else
static inline uint8_t Cix_GetOriginalOpcode(
    _PyCoLineInstrumentationData* line_data,
    int index) {
  return line_data[index].original_opcode;
}
#endif

#ifdef __cplusplus
} // extern "C"

#include "cinderx/Common/ref.h"

#include <string>

namespace cinderx {

std::string codeFullname(
    BorrowedRef<PyObject> module,
    BorrowedRef<PyCodeObject> code);
std::string funcFullname(BorrowedRef<PyFunctionObject> func);

// Given a code object and an index into f_localsplus, compute which of
// code->co_varnames, code->cellvars, or code->freevars contains the name of the
// variable. Return a new reference to that tuple and adjust idx as needed.
PyObject* getVarnameTuple(BorrowedRef<PyCodeObject> code, int* idx);

// Similar to getVarnameTuple, but return the name itself rather than the
// containing tuple.
PyObject* getVarname(BorrowedRef<PyCodeObject> code, int idx);

// Return the qualname of the given code object, falling back to its name or
// "<unknown>" if not set.
std::string codeQualname(BorrowedRef<PyCodeObject> code);

// Gets the total number of arguments (objects passed) to a code object.
Py_ssize_t totalCodeArgs(BorrowedRef<PyCodeObject> code);

} // namespace cinderx

#endif
