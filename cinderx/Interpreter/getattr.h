// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Copy of PyObject_GetAttr which uses Cix_set_attribute_error_context to add
 * the name and object to a raised AttributeError.
 */
PyObject* _Cix_GetAttr(PyObject* v, PyObject* name);

#ifdef __cplusplus
}
#endif
