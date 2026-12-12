// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Common/string.h"

#include "cinderx/Common/log.h"
#include "cinderx/Common/py-portability.h"

extern "C" PyObject* Ci_InitStaticStringImpl(const char* s) {
  PyObject* obj = PyUnicode_FromString(s);
  JIT_CHECK(
      obj != nullptr,
      "Fatal error, failed to initialize static string '{}'",
      s);

  // Empty and one-character names give the runtime's shared strings, which
  // are already immortal and may be statically allocated.
  if (_Py_IsImmortal(obj)) {
    return obj;
  }

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  obj->ob_tid = _Py_UNOWNED_TID;
  obj->ob_ref_local = _Py_IMMORTAL_REFCNT_LOCAL;
  obj->ob_ref_shared = 0;
  _Py_atomic_or_uint8(&obj->ob_gc_bits, _PyGC_BITS_DEFERRED);
  _PyASCIIObject_CAST(obj)->state.statically_allocated = 0;
#else
  obj->ob_refcnt = 0x3fffffff;
#endif

  return obj;
}

#ifdef Py_GIL_DISABLED
extern "C" PyObject* Ci_PublishStaticStringImpl(
    PyObject** slot,
    const char* s) {
  PyObject* obj = Ci_InitStaticStringImpl(s);
  // The string is not interned, so its hash is otherwise computed lazily by
  // whichever thread first needs it, racing readers of the hash field.
  (void)PyObject_Hash(obj);
  PyObject* expected = nullptr;
  if (_Py_atomic_compare_exchange_ptr(slot, &expected, obj)) {
    return obj;
  }
  // Another thread published first. This copy is immortal, so it cannot be
  // freed; at most one copy per racing thread is lost.
  return expected;
}
#endif
