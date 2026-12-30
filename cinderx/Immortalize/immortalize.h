// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include <stdbool.h>

namespace cinderx {

/*
 * Immortalizes a Python object but does not check if that makes sense to do so.
 * You probably want to use the `immortalize()` function instead.
 */
#if defined(Py_IMMORTAL_INSTANCES)
#define IMMORTALIZE(OBJ) Py_SET_IMMORTAL(OBJ)
#elif PY_VERSION_HEX >= 0x030E0000
inline void set_immortal(PyObject* obj) {
  Py_SET_REFCNT(obj, _Py_IMMORTAL_INITIAL_REFCNT);
  // free threading builds don't use the immortal flag, and checking we're in a
  // 64 bit build
#if !defined(Py_GIL_DISABLED) && SIZEOF_VOID_P > 4
  obj->ob_flags |= _Py_IMMORTAL_FLAGS;
#endif
}
#define IMMORTALIZE(OBJ) ::cinderx::set_immortal(OBJ)
#else
#define IMMORTALIZE(OBJ) Py_SET_REFCNT((OBJ), _Py_IMMORTAL_REFCNT)
#endif

/*
 * Check if a Python object can be immortalized.
 */
bool can_immortalize(PyObject* obj);

/*
 * Immortalize a Python object, returning true if the operation was successful
 * and false otherwise.
 */
bool immortalize(PyObject* obj);

/*
 * Immortalize the Python objects currently on the heap.
 */
PyObject* immortalize_heap(PyObject* mod);

} // namespace cinderx
