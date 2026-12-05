// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Common/type.h"

#include "internal/pycore_typeobject.h" // @donotremove

#include "cinderx/Common/define.h"
#include "cinderx/Common/dict.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/compilation_lock.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/UpstreamBorrow/borrowed.h"

#include <optional>

namespace cinderx {

std::string typeFullname(PyTypeObject* type) {
  PyObject* dict = _PyType_GetDict(type);
  PyObject* module_str =
      dict ? PyDict_GetItemString(dict, "__module__") : nullptr;
  if (module_str != nullptr && PyUnicode_Check(module_str)) {
    return fmt::format("{}:{}", unicodeAsString(module_str), type->tp_name);
  }
  return type->tp_name;
}

PyObject* getBorrowedTypeDictSafe(PyTypeObject* self) {
  if (jit::ThreadedCompileContext::compileRunning() &&
      self->tp_flags & _Py_TPFLAGS_STATIC_BUILTIN) {
    PyInterpreterState* interp = jit::ThreadedCompileContext::interpreter();
    managed_static_type_state* state = Cix_PyStaticType_GetState(interp, self);
    return state->tp_dict;
  }
  return getBorrowedTypeDict(self);
}

Ref<> typeLookupSafe(BorrowedRef<PyTypeObject> type, BorrowedRef<> name) {
  JIT_CHECK(PyUnicode_CheckExact(name), "name must be a str");

  // Silence false positive from TSAN when checking Py_TPFLAGS_READY.
  // This flag should never change during compilation although other
  // flags may. We also need an attached thread state in free-threaded
  // builds for the dict lookup.
  std::optional<jit::ThreadedCompileGILHolder> guard;
  if constexpr (kFreeThreadedBuild || kTsanEnabled) {
    guard.emplace();
  } else if (!PyType_HasFeature(type, Py_TPFLAGS_IMMUTABLETYPE)) {
    guard.emplace();
  }

  BorrowedRef<PyTupleObject> mro{type->tp_mro};
  for (size_t i = 0, n = PyTuple_GET_SIZE(mro); i < n; ++i) {
    BorrowedRef<PyTypeObject> base_ty{PyTuple_GET_ITEM(mro, i)};
    PyObject* dict = getBorrowedTypeDictSafe(base_ty);
    JIT_DCHECK(
        !PyType_HasFeature(type, Py_TPFLAGS_IMMUTABLETYPE) ||
            PyType_HasFeature(base_ty, Py_TPFLAGS_IMMUTABLETYPE),
        "immutable types shouldn't have mutable bases");
    if (!PyType_HasFeature(base_ty, Py_TPFLAGS_READY) ||
        !hasOnlyUnicodeKeys(dict)) {
      // Abort the whole search if any base class dict is poorly-behaved
      // (before we find the name); it could contain the key we're looking for.
      return nullptr;
    }
    if (BorrowedRef<> value{PyDict_GetItemWithError(dict, name)}) {
      // A background compile runs detached, so the caller cannot incref this
      // later: the defining type can be mutated and the value freed before the
      // compile ends.  Take the reference here instead, under the lock the
      // lookup ran under.  The immutable-MRO path skipped that lock, and a
      // detached incref needs a thread state, so take it now; the value cannot
      // have been replaced, because every type in the MRO is immutable.
      if (!guard.has_value()) {
        guard.emplace();
      }
      return Ref<>::create(value);
    }
  }
  return nullptr;
}

bool ensureVersionTag(BorrowedRef<PyTypeObject> type) {
  // We may be racing with the GIL here but we can tolerate it, we could
  // invalidate the version tag after releasing the GIL anyway.
  if (Ci_Type_HasValidVersionTag(type)) {
    return true;
  }
  jit::ThreadedCompileGILHolder lock;
  return PyUnstable_Type_AssignVersionTag(type);
}

} // namespace cinderx
