// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/StaticPython/type.h"

#include "internal/pycore_unionobject.h"

#include "cinderx/Common/extra-py-flags.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/StaticPython/errors.h"
#include "cinderx/StaticPython/generic_type.h"
#include "cinderx/StaticPython/typed_method_def.h"
#include "cinderx/UpstreamBorrow/borrowed.h"
#include "cinderx/module_c_state.h"

Py_ssize_t _PyClassLoader_PrimitiveTypeToSize(int primitive_type) {
  switch (primitive_type) {
    case TYPED_INT8:
      return sizeof(char);
    case TYPED_INT16:
      return sizeof(short);
    case TYPED_INT32:
      return sizeof(int);
    case TYPED_INT64:
      return sizeof(long);
    case TYPED_UINT8:
      return sizeof(unsigned char);
    case TYPED_UINT16:
      return sizeof(unsigned short);
    case TYPED_UINT32:
      return sizeof(unsigned int);
    case TYPED_UINT64:
      return sizeof(unsigned long);
    case TYPED_BOOL:
      return sizeof(char);
    case TYPED_DOUBLE:
      return sizeof(double);
    case TYPED_SINGLE:
      return sizeof(float);
    case TYPED_CHAR:
      return sizeof(char);
    case TYPED_OBJECT:
      return sizeof(PyObject*);
    default:
      PyErr_Format(PyExc_ValueError, "unknown struct type: %d", primitive_type);
      return -1;
  }
}

int _PyClassLoader_PrimitiveTypeToStructMemberType(int primitive_type) {
  switch (primitive_type) {
    case TYPED_INT8:
      return T_BYTE;
    case TYPED_INT16:
      return T_SHORT;
    case TYPED_INT32:
      return T_INT;
    case TYPED_INT64:
      return T_LONG;
    case TYPED_UINT8:
      return T_UBYTE;
    case TYPED_UINT16:
      return T_USHORT;
    case TYPED_UINT32:
      return T_UINT;
    case TYPED_UINT64:
      return T_ULONG;
    case TYPED_BOOL:
      return T_BOOL;
    case TYPED_DOUBLE:
      return T_DOUBLE;
    case TYPED_SINGLE:
      return T_FLOAT;
    case TYPED_CHAR:
      return T_CHAR;
    case TYPED_OBJECT:
      return T_OBJECT_EX;
    default:
      PyErr_Format(PyExc_ValueError, "unknown struct type: %d", primitive_type);
      return -1;
  }
}

PyObject* _PyClassLoader_Box(uint64_t value, int primitive_type) {
  PyObject* new_val;
  double dbl;
  switch (primitive_type) {
    case TYPED_BOOL:
      new_val = value ? Py_True : Py_False;
      Py_INCREF(new_val);
      break;
    case TYPED_INT8:
      new_val = PyLong_FromLong((int8_t)value);
      break;
    case TYPED_INT16:
      new_val = PyLong_FromLong((int16_t)value);
      break;
    case TYPED_INT32:
      new_val = PyLong_FromLong((int32_t)value);
      break;
    case TYPED_INT64:
      new_val = PyLong_FromSsize_t((Py_ssize_t)value);
      break;
    case TYPED_UINT8:
      new_val = PyLong_FromUnsignedLong((uint8_t)value);
      break;
    case TYPED_UINT16:
      new_val = PyLong_FromUnsignedLong((uint16_t)value);
      break;
    case TYPED_UINT32:
      new_val = PyLong_FromUnsignedLong((uint32_t)value);
      break;
    case TYPED_UINT64:
      new_val = PyLong_FromSize_t((size_t)value);
      break;
    case TYPED_DOUBLE:
      memcpy(&dbl, &value, sizeof(double));
      new_val = PyFloat_FromDouble(dbl);
      break;
    default:
      assert(0);
      PyErr_SetString(PyExc_RuntimeError, "unsupported primitive type");
      new_val = NULL;
      break;
  }
  return new_val;
}

uint64_t _PyClassLoader_Unbox(PyObject* value, int primitive_type) {
  uint64_t new_val;
  double res;
  switch (primitive_type) {
    case TYPED_BOOL:
      new_val = value == Py_True ? 1 : 0;
      break;
    case TYPED_INT8:
    case TYPED_INT16:
    case TYPED_INT32:
    case TYPED_INT64:
      new_val = (uint64_t)PyLong_AsSsize_t(value);
      break;
    case TYPED_UINT8:
    case TYPED_UINT16:
    case TYPED_UINT32:
    case TYPED_UINT64:
      new_val = (uint64_t)PyLong_AsSize_t(value);
      break;
    case TYPED_DOUBLE:
      res = PyFloat_AsDouble(value);
      memcpy(&new_val, &res, sizeof(double));
      break;
    default:
      assert(0);
      PyErr_SetString(PyExc_RuntimeError, "unsupported primitive type");
      new_val = 0;
      break;
  }
  return new_val;
}

static PyObject*
classloader_instantiate_generic(PyObject* gtd, PyObject* name, PyObject* path) {
  if (!PyType_Check(gtd)) {
    PyErr_Format(
        CiExc_StaticTypeError,
        "generic type instantiation without type: %R on "
        "%R from %s",
        path,
        name,
        gtd->ob_type->tp_name);
    return NULL;
  }
  PyObject* tmp_tuple = PyTuple_New(PyTuple_GET_SIZE(name));
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(name); i++) {
    int optional, exact;
    PyObject* param = (PyObject*)_PyClassLoader_ResolveType(
        PyTuple_GET_ITEM(name, i), &optional, &exact);
    if (param == NULL) {
      Py_DECREF(tmp_tuple);
      return NULL;
    }
    if (optional) {
      PyObject* union_obj = _Py_union_type_or(param, Py_None);
      if (union_obj == NULL) {
        Py_DECREF(tmp_tuple);
        return NULL;
      }
      param = union_obj;
    }
    PyTuple_SET_ITEM(tmp_tuple, i, param);
  }

  PyObject* next = _PyClassLoader_GetGenericInst(
      gtd, ((PyTupleObject*)tmp_tuple)->ob_item, PyTuple_GET_SIZE(tmp_tuple));
  Py_DECREF(tmp_tuple);
  return next;
}

// Like PyDict_GetItem (errors suppressed), but returns a strong reference
// taken atomically with the lookup on free-threaded builds.
static PyObject* dict_get_ref(PyObject* dict, PyObject* key) {
#if PY_VERSION_HEX >= 0x030D0000
  PyObject* res;
  if (PyDict_GetItemRef(dict, key, &res) < 0) {
    PyErr_Clear();
  }
  return res;
#else
  return Py_XNewRef(PyDict_GetItem(dict, key));
#endif
}

PyObject* _PyClassLoader_GetModuleAttr(PyObject* module, PyObject* name) {
  if (!PyModule_CheckExact(module)) {
    return PyObject_GetAttr(module, name);
  }
  PyObject* module_dict = PyModule_GetDict(module);
  PyObject* res = dict_get_ref(module_dict, name);
  if (res == NULL) {
    PyErr_Format(
        CiExc_StaticTypeError,
        "bad name provided for class loader, %R has no member %R",
        module,
        name);
    return NULL;
  }
  return res;
}

static PyObject* resolve_module(PyThreadState* tstate, PyObject* module_name) {
  PyObject* sys_modules = CI_INTERP_IMPORT_FIELD(tstate->interp, modules);

  if (sys_modules == NULL) {
    PyErr_Format(
        PyExc_RuntimeError,
        "classloader_get_member() when import system is pre-init or "
        "post-teardown");
    return NULL;
  }

  // Strong: reading an attribute of a non-exact module can run Python that
  // removes the module from sys.modules.
  PyObject* module = dict_get_ref(sys_modules, module_name);
  if (module == NULL) {
    PyObject* mod =
        PyImport_ImportModuleLevelObject(module_name, NULL, NULL, NULL, 0);
    if (mod == NULL) {
      PyObject *et = NULL, *ev = NULL, *tb = NULL;
      PyErr_Fetch(&et, &ev, &tb);
      PyErr_Format(
          CiExc_StaticTypeError, "Could not load module %R", module_name);
      _PyErr_ChainExceptions1(ev);
      return NULL;
    }
    module = dict_get_ref(sys_modules, module_name);
    Py_DECREF(mod);
    assert(module != NULL);
  }

  return module;
}

// Resolves a container (module or type) to the underlying object.
// Descriptor is in the format (module_name, type_name | None)
PyObject* _PyClassLoader_ResolveContainer(PyObject* container_path) {
  if (!PyTuple_Check(container_path)) {
    PyErr_Format(
        PyExc_TypeError,
        "bad type descriptor, expected module and type %R",
        container_path);
    return NULL;
  }

  PyObject* module_name = PyTuple_GET_ITEM(container_path, 0);
  PyThreadState* tstate = PyThreadState_GET();
  PyObject* module = resolve_module(tstate, module_name);
  if (module == NULL) {
    return NULL;
  }

  if (PyTuple_GET_SIZE(container_path) < 2) {
    return module;
  }

  PyObject* type_name = PyTuple_GET_ITEM(container_path, 1);
  PyObject* type = _PyClassLoader_GetModuleAttr(module, type_name);
  if (type == Py_None && PyModule_CheckExact(module) &&
      PyModule_GetDict(module) == CiInterpPre(tstate->interp)->builtins) {
    /* special case builtins.None, it's used to represent NoneType */
    Py_DECREF(type);
    type = (PyObject*)Py_TYPE(Py_None);
  }
  Py_DECREF(module);

  if (type != NULL) {
    // Deal with generic and nested types
    for (Py_ssize_t i = 2; i < PyTuple_GET_SIZE(container_path); i++) {
      if (!PyType_Check(type)) {
        break;
      }

      PyObject* type_arg = PyTuple_GET_ITEM(container_path, i);
      if (PyTuple_CheckExact(type_arg)) {
        // Generic type instantation
        PyObject* new_type =
            classloader_instantiate_generic(type, type_arg, Py_None);
        Py_DECREF(type);
        if (new_type == NULL) {
          return NULL;
        }
        type = new_type;
      } else if (
          PyUnicode_Check(type_arg) &&
          (PyUnicode_CompareWithASCIIString(type_arg, "?") == 0 ||
           PyUnicode_CompareWithASCIIString(type_arg, "#") == 0 ||
           PyUnicode_CompareWithASCIIString(type_arg, "!") == 0)) {
        // Optional, primitive, final specification
        continue;
      } else {
        // Nested type
        PyObject* new_type =
            dict_get_ref(_PyType_GetDict((PyTypeObject*)type), type_arg);
        if (new_type == NULL) {
          PyErr_Format(
              CiExc_StaticTypeError,
              "bad name provided for class loader: %R doesn't exist in type "
              "'%R'",
              type_arg,
              type);
          Py_DECREF(type);
          return NULL;
        }
        Py_SETREF(type, new_type);
      }
    }
  }

  return type;
}

/**
    Makes sure the given type is a PyTypeObject (raises an error if not)
*/
int _PyClassLoader_VerifyType(PyObject* type, PyObject* path) {
  if (type == NULL) {
    assert(PyErr_Occurred());
    return -1;
  } else if (!PyType_Check(type)) {
    PyErr_Format(
        CiExc_StaticTypeError,
        "bad name provided for class loader: %R, not a class",
        path);
    return -1;
  }
  return 0;
}

// Returns a new reference to dict[key], inserting value first if the key is
// absent, and sets *inserted to whether it did.
static PyObject* dict_setdefault_ref(
    PyObject* dict,
    PyObject* key,
    PyObject* value,
    int* inserted) {
#if PY_VERSION_HEX >= 0x030D0000
  PyObject* result;
  int found = PyDict_SetDefaultRef(dict, key, value, &result);
  if (found < 0) {
    return NULL;
  }
  *inserted = !found;
  return result;
#else
  PyObject* existing = PyDict_GetItem(dict, key);
  *inserted = existing == NULL;
  if (existing != NULL) {
    return Py_NewRef(existing);
  }
  if (PyDict_SetItem(dict, key, value) < 0) {
    return NULL;
  }
  return Py_NewRef(value);
#endif
}

// Removes key from dict, if it is still there.
static int dict_discard(PyObject* dict, PyObject* key) {
#if PY_VERSION_HEX >= 0x030D0000
  return PyDict_Pop(dict, key, NULL) < 0 ? -1 : 0;
#else
  if (PyDict_DelItem(dict, key) == 0) {
    return 0;
  }
  if (!PyErr_ExceptionMatches(PyExc_KeyError)) {
    return -1;
  }
  PyErr_Clear();
  return 0;
#endif
}

/* Resolve a tuple type descr in the form ("module", "submodule", "Type") to a
 * PyTypeObject*` and `optional` integer out param.
 */
PyTypeObject*
_PyClassLoader_ResolveType(PyObject* descr, int* optional, int* exact) {
  if (!PyTuple_Check(descr) || PyTuple_GET_SIZE(descr) < 2) {
    PyErr_Format(CiExc_StaticTypeError, "unknown type %R", descr);
    return NULL;
  }

  Py_ssize_t items = PyTuple_GET_SIZE(descr);
  PyObject* last = PyTuple_GET_ITEM(descr, items - 1);

  *optional = 0;
  *exact = 0;

  while (PyUnicode_Check(last)) {
    if (PyUnicode_CompareWithASCIIString(last, "?") == 0) {
      *optional = 1;
    } else if (PyUnicode_CompareWithASCIIString(last, "!") == 0) {
      *exact = 1;
    } else if (PyUnicode_CompareWithASCIIString(last, "#") != 0) {
      break;
    } else {
      *exact = 1;
    }
    items--;
    last = PyTuple_GET_ITEM(descr, items - 1);
  }

  // Fast path that hits the cache.
  PyObject* cl_cache = Ci_GetClassLoaderCache();
  if (cl_cache != NULL) {
#if PY_VERSION_HEX >= 0x030D0000
    PyObject* cached;
    if (PyDict_GetItemRef(cl_cache, descr, &cached) < 0) {
      return NULL;
    }
#else
    PyObject* cached = Py_XNewRef(PyDict_GetItem(cl_cache, descr));
#endif
    if (cached != NULL) {
      return (PyTypeObject*)cached;
    }
  }

  PyObject* res = _PyClassLoader_ResolveContainer(descr);
  if (_PyClassLoader_VerifyType(res, descr)) {
    Py_XDECREF(res);
    return NULL;
  }

  // Ensure type resolution cache is set up.
  cl_cache = _PyClassLoader_GetCache();
  if (cl_cache == NULL) {
    Py_DECREF(res);
    return NULL;
  }

  PyObject* mod_to_keys = Ci_GetClassLoaderCacheModuleToKeys();
  if (mod_to_keys == NULL) {
    mod_to_keys = PyDict_New();
    if (mod_to_keys == NULL) {
      Py_DECREF(res);
      return NULL;
    }
    Ci_SetClassLoaderCacheModuleToKeys((PyDictObject*)mod_to_keys);
    Py_DECREF(mod_to_keys);
  }

  // Resolving can run code that resolves and caches the same descr, and so
  // can another thread. Whoever caches it first records it for invalidation.
  int inserted;
  PyObject* cached = dict_setdefault_ref(cl_cache, descr, res, &inserted);
  Py_DECREF(res);
  if (cached == NULL || !inserted) {
    return (PyTypeObject*)cached;
  }
  PyObject* keys = PyList_New(0);
  if (keys == NULL) {
    Py_DECREF(cached);
    return NULL;
  }
  PyObject* mod_name = PyTuple_GET_ITEM(descr, 0);
  Py_SETREF(keys, dict_setdefault_ref(mod_to_keys, mod_name, keys, &inserted));
  if (keys == NULL || PyList_Append(keys, descr) < 0) {
    Py_XDECREF(keys);
    Py_DECREF(cached);
    return NULL;
  }
  // On free-threaded builds the module can be invalidated meanwhile, taking
  // the list before descr was appended. Then nothing would invalidate descr,
  // so drop it from the cache. A lock here would have to be taken inside the
  // sys.modules watcher, where blocking releases the sys.modules lock.
#if PY_VERSION_HEX >= 0x030D0000
  PyObject* current;
  int err = PyDict_GetItemRef(mod_to_keys, mod_name, &current) < 0;
#else
  PyObject* current = Py_XNewRef(PyDict_GetItem(mod_to_keys, mod_name));
  int err = 0;
#endif
  if (!err && current != keys) {
    err = dict_discard(cl_cache, descr) < 0;
  }
  Py_XDECREF(current);
  Py_DECREF(keys);
  if (err) {
    Py_DECREF(cached);
    return NULL;
  }
  return (PyTypeObject*)cached;
}

int _PyClassLoader_CheckModuleChange(PyDictObject* dict, PyObject* key) {
  PyThreadState* tstate = PyThreadState_GET();
  PyObject* modules_dict = CI_INTERP_IMPORT_FIELD(tstate->interp, modules);
  if (((PyObject*)dict) != modules_dict) {
    return 0;
  }
  PyObject* mod_to_keys = Ci_GetClassLoaderCacheModuleToKeys();
  if (mod_to_keys == NULL) {
    return 0;
  }
#if PY_VERSION_HEX >= 0x030D0000
  // Most sys.modules writes are for modules with no cached types, so check
  // without locking first: a lock taken in this watcher can block, and on
  // free-threaded builds blocking releases the lock on sys.modules while it
  // is being updated.
  PyObject* keys;
  int found = PyDict_GetItemRef(mod_to_keys, key, &keys);
  if (found <= 0) {
    return found;
  }
  Py_DECREF(keys);
  if (PyDict_Pop(mod_to_keys, key, &keys) <= 0) {
    return PyErr_Occurred() ? -1 : 0;
  }
#else
  PyObject* keys = Py_XNewRef(PyDict_GetItem(mod_to_keys, key));
  if (keys == NULL || PyDict_DelItem(mod_to_keys, key) < 0) {
    Py_XDECREF(keys);
    return keys == NULL ? 0 : -1;
  }
#endif
  PyObject* keys_to_invalidate = PySequence_Tuple(keys);
  Py_DECREF(keys);
  if (keys_to_invalidate == NULL) {
    return -1;
  }
  PyObject* cl_cache = Ci_GetClassLoaderCache();
  int res = 0;
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(keys_to_invalidate); i++) {
    if (dict_discard(cl_cache, PyTuple_GET_ITEM(keys_to_invalidate, i)) < 0) {
      res = -1;
      break;
    }
  }
  Py_DECREF(keys_to_invalidate);
  return res;
}

void _PyClassLoader_ClearCache() {
  Ci_ClearClassLoaderCache();
  Ci_ClearClassLoaderCacheModuleToKeys();
}

PyObject* _PyClassLoader_GetCache() {
  PyObject* cl_cache = Ci_GetClassLoaderCache();
  if (cl_cache == NULL) {
    cl_cache = PyDict_New();
    if (cl_cache != NULL) {
      Ci_SetClassLoaderCache((PyDictObject*)cl_cache);
      Py_DECREF(cl_cache);
    }
  }
  return cl_cache;
}

/* Resolve a tuple type descr to a `prim_type` integer (`TYPED_*`); return -1
 * and set an error if the type cannot be resolved. */
int _PyClassLoader_ResolvePrimitiveType(PyObject* descr) {
  if (!PyTuple_Check(descr) || PyTuple_GET_SIZE(descr) < 2) {
    PyErr_Format(CiExc_StaticTypeError, "unknown type %R", descr);
    return -1;
  }

  PyObject* last_elem = PyTuple_GetItem(descr, PyTuple_GET_SIZE(descr) - 1);
  if (!PyUnicode_CheckExact(last_elem) ||
      PyUnicode_CompareWithASCIIString(last_elem, "#") != 0) {
    return TYPED_OBJECT;
  }

  int optional, exact;
  PyTypeObject* type = _PyClassLoader_ResolveType(descr, &optional, &exact);
  if (type == NULL) {
    return -1;
  }
  int res = _PyClassLoader_GetTypeCode(type);
  Py_DECREF(type);
  return res;
}

int is_static_type(PyTypeObject* type) {
  return (type->tp_flags &
          (Ci_Py_TPFLAGS_IS_STATICALLY_DEFINED |
           Ci_Py_TPFLAGS_GENERIC_TYPE_INST)) ||
      !(type->tp_flags & Py_TPFLAGS_HEAPTYPE);
}
