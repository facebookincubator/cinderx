// Copyright (c) Meta Platforms, Inc. and affiliates.
#pragma once

#include "cinderx/python.h"

#include "internal/pycore_frame.h"

#include "cpython/genobject.h"

#ifdef __cplusplus

#include "cinderx/Common/py-portability.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/gen_data_footer.h"
#include "cinderx/module_state.h" // @donotremove

namespace cinderx::jit {

struct GenDataFooter;
extern PyType_Spec JitGen_Spec;
extern PyType_Spec JitCoro_Spec;
extern PyType_Spec JitCoroWrapper_Spec;

template <typename PyObjectT>
int JitGen_CheckAny(PyObjectT* op) {
  return Py_IS_TYPE(
             reinterpret_cast<PyObject*>(op),
             cinderx::getModuleState()->gen_type) ||
      Py_IS_TYPE(
             reinterpret_cast<PyObject*>(op),
             cinderx::getModuleState()->coro_type);
}

struct JitGenObject : PyGenObject {
  JitGenObject() = delete;

  template <typename PyGenObjectT>
  static JitGenObject* cast(PyGenObjectT* gen) {
    return JitGen_CheckAny(gen) ? reinterpret_cast<JitGenObject*>(gen)
                                : nullptr;
  }

  GenDataFooter** genDataFooterPtr() {
    return jitGenDataFooterPtr(this);
  }

  GenDataFooter* genDataFooter() {
    return *genDataFooterPtr();
  }

  PyObject* yieldFrom();
};

// Converts a JitGenObject into a regular PyGenObject. This assumes deopting
// the associated frame will be done elsewhere.
void deopt_jit_gen_object_only(
    JitGenObject* gen,
    GenDataFooter* footer = nullptr,
    ModuleState* state = nullptr);

// Fully deopt a generator so it'll be ready for use in the interpreter. Note
// this cannot be done on a currently executing JIT generator and will return
// false in this case. The caller should issue an appropriate error.
bool deopt_jit_gen(PyObject* op);
inline bool deopt_jit_gen(PyGenObject* gen) {
  return deopt_jit_gen(reinterpret_cast<PyObject*>(gen));
}

void init_jit_genobject_type(ModuleState* state);
void shutdown_jit_genobject_type();

// Swap am_send on JIT gen/coro types to a wrapper that deopts generators
// before resuming. Called when the JIT is paused for instrumentation.
void patchJitGenAmSendForDeopt();
// Restore the normal JIT am_send. Called when the JIT is re-enabled.
void unpatchJitGenAmSendForDeopt();

} // namespace cinderx::jit
#endif // __cplusplus

#ifdef __cplusplus
extern "C" {
#endif

int JitGen_CheckExact(PyObject* o);
int JitCoro_CheckExact(PyObject* o);
PyObject* JitCoro_GetAwaitableIter(PyObject* o);
PyObject* JitGen_yf(PyGenObject* gen);

#ifdef __cplusplus
}
#endif
