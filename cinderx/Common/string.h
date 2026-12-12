// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#ifdef __cplusplus
extern "C" {
#endif

// Create a function static variable for Python string. This string is
// explicitly immortalized, but not interned because doing so will cause it to
// be released by the runtime at shutdown. We cannot use
// _Py_SetImmortalUntracked() as this has an assertion to force the use of
// _PyUnicode_InternImmortal() for strings.
#ifdef Py_GIL_DISABLED
// Without a GIL several threads can reach the first use at once, so the slot
// is only accessed atomically: it is loaded with acquire, so no thread sees a
// string before it is built, and published with a compare-exchange, so it is
// written once. NAME is a local copy of the published string.
#define DEFINE_NAMED_STATIC_STRING(NAME, STR)                    \
  static PyObject* NAME##_slot = NULL;                           \
  PyObject* NAME = Ci_LoadStaticStringImpl(&NAME##_slot, (STR)); \
  (void)(NAME);
#else
#define DEFINE_NAMED_STATIC_STRING(NAME, STR) \
  static PyObject* NAME = NULL;               \
  if ((NAME) == NULL) {                       \
    NAME = Ci_InitStaticStringImpl((STR));    \
  }
#endif

// Shorter variant of DEFINE_NAMED_STATIC_STRING.
#define DEFINE_STATIC_STRING(STR) DEFINE_NAMED_STATIC_STRING(s_##STR, (#STR))

// Helper for DEFINE_NAMED_STATIC_STRING.  Do not call this directly.
PyObject* Ci_InitStaticStringImpl(const char* s);

#ifdef Py_GIL_DISABLED
// Helpers for DEFINE_NAMED_STATIC_STRING.  Do not call these directly.
PyObject* Ci_PublishStaticStringImpl(PyObject** slot, const char* s);

static inline PyObject* Ci_LoadStaticStringImpl(
    PyObject** slot,
    const char* s) {
  PyObject* str = (PyObject*)_Py_atomic_load_ptr_acquire(slot);
  return str != NULL ? str : Ci_PublishStaticStringImpl(slot, s);
}
#endif

#ifdef __cplusplus
} // extern "C"
#endif
