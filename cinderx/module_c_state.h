// Copyright (c) Meta Platforms, Inc. and affiliates.

// C APIs to ModuleState.

#pragma once

#include "cinderx/python.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Copy of CPython's vectorcall implementation for PyFunctionObject.
#if PY_VERSION_HEX >= 0x030F0000

#include "internal/pycore_function.h"

#define Ci_PyFunction_Vectorcall _PyFunction_Vectorcall
#else
extern vectorcallfunc Ci_PyFunction_Vectorcall;
#endif

// Get the appropriate vectorcall entry point for executing a function in the
// interpreter.  Returns the static function vectorcall for Static Python
// functions (CI_CO_STATICALLY_COMPILED) and Ci_PyFunction_Vectorcall otherwise.
vectorcallfunc getInterpretedVectorcall(const PyFunctionObject* func);

// Set the vectorcall entry point used for Static Python functions in the
// interpreter.  Called during interpreter initialization.
void Ci_SetStaticFunctionVectorcall(vectorcallfunc vcall);

// Access the CinderX evaluator used by borrowed specialization code to
// distinguish CinderX from other PEP 523 evaluators.
_PyFrameEvalFunction Ci_GetEvalFrameFunc(void);
void Ci_SetEvalFrameFunc(_PyFrameEvalFunction eval_frame);

// Get the StaticTypeError exception type.
PyObject* Ci_GetStaticTypeError(void);

// Generic type instantiation cache.
PyObject* Ci_GetGenericInstCache(void);
void Ci_SetGenericInstCache(PyDictObject* cache);
void Ci_ClearGenericInstCache(void);

// Class loader type resolution cache.
PyObject* Ci_GetClassLoaderCache(void);
void Ci_SetClassLoaderCache(PyDictObject* cache);
void Ci_ClearClassLoaderCache(void);

// Class loader module-to-keys mapping for cache invalidation.
PyObject* Ci_GetClassLoaderCacheModuleToKeys(void);
void Ci_SetClassLoaderCacheModuleToKeys(PyDictObject* cache);
void Ci_ClearClassLoaderCacheModuleToKeys(void);

// Value cache for adaptive interpreter.
PyObject* Ci_GetValueCache(void);
void Ci_SetValueCache(PyListObject* cache);
void Ci_ClearValueCache(void);

// Value-to-index mapping.
PyObject* Ci_GetValueIndices(void);
void Ci_SetValueIndices(PyDictObject* indices);
void Ci_ClearValueIndices(void);

// Type index offset for value cache.
int32_t Ci_GetTypeIndexOffset(void);
void Ci_AddTypeIndexOffset(int32_t offset);

// dlopen handle cache (lib_name -> handle).
PyObject* Ci_GetDlopenCache(void);
void Ci_SetDlopenCache(PyDictObject* cache);

// dlsym address cache ((lib_name, symbol_name) -> address).
PyObject* Ci_GetDlsymCache(void);
void Ci_SetDlsymCache(PyDictObject* cache);

// Cached reference to __static__.native_utils.invoke_native.
PyObject* Ci_GetInvokeNativeHelper(void);
void Ci_SetInvokeNativeHelper(PyFunctionObject* helper);

// Cached reference to __static__._return_none.
PyObject* Ci_GetReturnNone(void);
void Ci_SetReturnNone(PyFunctionObject* obj);

// Cached PyCFunction for weakref callback.
PyObject* Ci_GetWeakrefCallback(void);
void Ci_SetWeakrefCallback(PyCFunctionObject* cb);

// Static Python audit hook installation flag.
bool Ci_GetSpAuditHookInstalled(void);
void Ci_SetSpAuditHookInstalled(bool installed);

// Cached "list index out of range" error string.
PyObject* Ci_GetIndexErr(void);
void Ci_SetIndexErr(PyUnicodeObject* err);

// WatcherState.

int Ci_Watchers_WatchDict(PyObject* dict);
int Ci_Watchers_UnwatchDict(PyObject* dict);

int Ci_Watchers_WatchType(PyTypeObject* type);
int Ci_Watchers_UnwatchType(PyTypeObject* type);

// GlobalCacheManager.

PyObject**
Ci_GetGlobalCache(PyObject* builtins, PyObject* globals, PyObject* key);

PyObject** Ci_GetDictCache(PyObject* dict, PyObject* key);

void Ci_free_jit_list_gen(PyGenObject* obj);

// Whether the JIT runs in PEP 523-only mode (see CINDERX_PEP523_ONLY).
bool Ci_GetPep523Only(void);

// Compiles (if needed) the function behind a fresh interpreter frame and
// returns its JIT entry point, for use in PEP 523-only mode.  The JIT registers
// this when it initializes, which keeps the interpreter from having a link-time
// dependency on the JIT.  NULL while the JIT isn't initialized.  See
// cinderx::jit::checkCompileFunction.
typedef vectorcallfunc (*Ci_JitFrameEntryCompileFunc)(PyFunctionObject* func);
Ci_JitFrameEntryCompileFunc Ci_GetJitFrameEntryCompile(void);
void Ci_SetJitFrameEntryCompile(Ci_JitFrameEntryCompileFunc func);

// Adaptive interpreter configuration.
bool Ci_GetDelayAdaptiveCode(void);
void Ci_SetDelayAdaptiveCode(bool delay);
uint64_t Ci_GetAdaptiveThreshold(void);
void Ci_SetAdaptiveThreshold(uint64_t threshold);
#ifdef ENABLE_PREFORK_MODEL
// Set while the JIT is disabled. Prefork servers disable it before forking,
// and the interpreter then stops counting calls so children don't write to
// code objects shared with the parent.
extern bool Ci_code_counters_frozen;
#endif

// Awaitable wrapper type.
PyTypeObject* Ci_GetAwaitableWrapperType(void);
void Ci_SetAwaitableWrapperType(PyTypeObject* type);

// Strict module type.
PyTypeObject* Ci_GetStrictModuleType(void);

// Cached property types.
PyTypeObject* Ci_GetAsyncCachedClassPropertyType(void);
PyTypeObject* Ci_GetAsyncCachedPropertyType(void);
PyTypeObject* Ci_GetAsyncCachedPropertyWithDescrType(void);
PyTypeObject* Ci_GetCachedClassPropertyType(void);
PyTypeObject* Ci_GetCachedPropertyType(void);
PyTypeObject* Ci_GetCachedPropertyWithDescrType(void);

// Common constants array (Python 3.14+).
#if PY_VERSION_HEX >= 0x030E0000
#include "pycore_opcode_utils.h" // NUM_COMMON_CONSTANTS
extern PyObject* Ci_common_consts[NUM_COMMON_CONSTANTS];
#endif

#ifdef __cplusplus
} // extern "C"
#endif
