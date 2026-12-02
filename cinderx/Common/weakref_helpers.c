// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Common/py-portability.h"

#if PY_VERSION_HEX >= 0x030E0000
#include "internal/pycore_weakref.h"
#endif

void Ci_ClearWeakRefs(PyObject* self, PyObject* weakrefs) {
#if PY_VERSION_HEX >= 0x030E0000
  FT_CLEAR_WEAKREFS(self, weakrefs);
#else
  if (weakrefs != NULL) {
    PyObject_ClearWeakRefs(self);
  }
#endif
}

#ifdef Py_GIL_DISABLED
void Ci_LockWeakrefs(PyObject* obj) {
  LOCK_WEAKREFS(obj);
}

void Ci_UnlockWeakrefs(PyObject* obj) {
  UNLOCK_WEAKREFS(obj);
}
#endif
