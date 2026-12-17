// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/inline_cache.h"

#include "internal/pycore_long.h"
#include "internal/pycore_object.h"

#if PY_VERSION_HEX >= 0x030F0000
#include "internal/pycore_lazyimportobject.h" // PyLazyImport_CheckExact
#endif

#include "cinderx/Common/compiler.h"
#include "cinderx/Common/containers.h"
#include "cinderx/Common/dict.h"
#include "cinderx/Common/func.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/type.h"
#include "cinderx/Common/util.h"
#include "cinderx/Interpreter/getattr.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/StaticPython/strictmoduleobject.h"
#include "cinderx/UpstreamBorrow/borrowed.h"
#include "cinderx/module_state.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>

#define PyObject_GetAttr _Cix_GetAttr

namespace cinderx::jit {

namespace {

template <class T>
struct TypeWatcher {
  UnorderedMap<BorrowedRef<PyTypeObject>, UnorderedSet<T*>> caches;

  void watch(BorrowedRef<PyTypeObject> type, T* cache) {
    if (PyType_HasFeature(type, Py_TPFLAGS_IMMUTABLETYPE) &&
        !PyType_HasFeature(type, Py_TPFLAGS_HEAPTYPE)) {
      // Static immutable types can be neither modified nor freed. Immutable
      // heap types still need watching: a mutable base can change what they
      // resolve, and once freed a new type allocated at the same address
      // would hit their stale entries.
      return;
    }
    JIT_CHECK(
        cinderx::getModuleState()->watcher_state.watchType(type) == 0,
        "Failed to watch type {} for attribute cache",
        type->tp_name);
    caches[type].emplace(cache);
  }

  void unwatch(BorrowedRef<PyTypeObject> type, T* cache) {
    auto it = caches.find(type);
    if (it == caches.end()) {
      return;
    }
    it->second.erase(cache);
    // don't unwatch type; other watchers may still be watching it
  }

  // Notify caches watching a type. Calls Callback(cache, type) for each
  // registered cache. The default callback calls cache->typeChanged(type).
  template <typename Callback>
  void typeChanged(BorrowedRef<PyTypeObject> type, Callback cb) {
    auto it = caches.find(type);
    if (it == caches.end()) {
      return;
    }
    UnorderedSet<T*> to_notify = std::move(it->second);
    caches.erase(it);
    for (T* cache : to_notify) {
      cb(cache, type);
    }
  }

  void typeChanged(BorrowedRef<PyTypeObject> type) {
    typeChanged(type, [](T* cache, BorrowedRef<PyTypeObject> tp) {
      cache->typeChanged(tp);
    });
  }
};

TypeWatcher<AttributeCache> ac_watcher;
TypeWatcher<AttributeCache> ac_descr_watcher;
TypeWatcher<LoadTypeAttrCache> ltac_watcher;
TypeWatcher<LoadMethodCache> lm_watcher;
TypeWatcher<LoadTypeMethodCache> ltm_watcher;
// AttributeMutator bitpacks Kind into the topmost bits of its type pointer.
//
// The top bits are used rather than the low alignment bits so the tag clears
// the widest user-space virtual address either target can produce: x86-64
// 5-level paging tops out at 57 significant bits and aarch64 LVA at 52.
//
// What this layout does NOT tolerate is a pointer carrying a tag in its top
// byte, as HWASAN and MTE produce on aarch64 -- those overlap the tag directly.
// setType checks for that rather than silently truncating.
static_assert(
    sizeof(uintptr_t) == 8,
    "The Kind layout assumes 64-bit pointers");

constexpr unsigned kKindShift = 64 - kAttrKindBitCount;
constexpr uintptr_t kKindMask = (uintptr_t{kAttrKindLimit} - 1) << kKindShift;

// Low-bit tag on a LoadMethodCache entry's cached value. When clear, the value
// is an untagged PyObject* for a bound method -- the common, hot case -- and is
// bound to the receiver as a method. When set, the value is *not* a bound
// method and falls into one of two cases distinguished by the rest of the bits:
//   * value == kLoadMethodGetAttrSentinel (just the tag bit, no pointer): the
//     attribute is absent from the type and must be resolved via __getattr__ /
//     __getattribute__ dispatch.
//   * value > kLoadMethodGetAttrSentinel: a tagged PyObject* for a class
//     variable; untag it and return it as a plain attribute (no self binding).
constexpr uintptr_t kLoadMethodUnboundTag = 0x1;
constexpr uintptr_t kLoadMethodGetAttrSentinel = kLoadMethodUnboundTag;
constexpr uintptr_t kLoadMethodTypeReceiverTag = 0x1;

bool loadMethodTypeIsReceiver(BorrowedRef<PyTypeObject> type) {
  return (reinterpret_cast<uintptr_t>(type.get()) &
          kLoadMethodTypeReceiverTag) != 0;
}

BorrowedRef<PyTypeObject> tagLoadMethodTypeReceiver(
    BorrowedRef<PyTypeObject> type) {
  return reinterpret_cast<PyTypeObject*>(
      reinterpret_cast<uintptr_t>(type.get()) | kLoadMethodTypeReceiverTag);
}

uintptr_t tagLoadMethodValue(PyObject* value, bool is_bound_method) {
  uintptr_t bits = reinterpret_cast<uintptr_t>(value);
  JIT_DCHECK(
      (bits & kLoadMethodUnboundTag) == 0,
      "PyObject* expected to be aligned, low bit is used as a tag");
  if (value == nullptr) {
    // The attribute is absent from the type: store the getattr/getattribute
    // sentinel (just the tag bit, no pointer).
    return kLoadMethodGetAttrSentinel;
  }
  return is_bound_method ? bits : (bits | kLoadMethodUnboundTag);
}

PyObject* loadMethodValuePtr(uintptr_t bits) {
  return reinterpret_cast<PyObject*>(bits & ~kLoadMethodUnboundTag);
}

bool loadMethodValueIsUnbound(uintptr_t bits) {
  return (bits & kLoadMethodUnboundTag) != 0;
}

// For a class-method descriptor `descr` found on a type, returns the callable
// to cache (which lookup() binds to the receiver's type), or nullptr if it
// isn't safe to cache.
BorrowedRef<> classMethodCacheableCallable(BorrowedRef<> descr) {
  if (Py_TYPE(descr) == &PyClassMethodDescr_Type) {
    // A C-level classmethod descriptor (e.g. dict.fromkeys). It is immutable
    // and directly callable with the bound type as its first argument, so cache
    // the descriptor itself.
    return descr;
  }
  // A Python-level classmethod. Only cache when it wraps a plain function;
  // other callables may run arbitrary user code when bound.
  BorrowedRef<> callable = Ci_PyClassMethod_GetFunc(descr);
  if (callable != nullptr && Py_TYPE(callable) == &PyFunction_Type) {
    return callable;
  }
  return nullptr;
}

BorrowedRef<> loadMethodCachedValue(const LoadMethodCache::Entry& entry) {
  BorrowedRef<> value = loadMethodValuePtr(entry.value);
  if (!(entry.flags & LoadMethodCache::Entry::kIsPythonDescriptor)) {
    return value;
  }
  if (entry.flags & LoadMethodCache::Entry::kIsClassMethod) {
    return classMethodCacheableCallable(value);
  }
  return Ci_PyStaticMethod_GetFunc(value);
}

// Sentinel PyTypeObject that must never escape into user code.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
PyTypeObject s_empty_type_attr_cache = {
    PyVarObject_HEAD_INIT(NULL, 0) "EmptyLoadTypeAttrCache",
};
#pragma clang diagnostic pop

inline BorrowedRef<PyDictObject> get_dict(
    PyObject* obj,
    Py_ssize_t dictoffset) {
  PyObject** dictptr = (PyObject**)((char*)obj + dictoffset);
  return (PyDictObject*)*dictptr;
}

inline bool is_dict_unmaterialized(PyDictObject* dict) {
  return
#if PY_VERSION_HEX < 0x030E0000
      // On 3.12 if we have values then it means we all of our dict indxes
      // are in the array. We won't have a combined mutator that has
      // this index
      _PyDictOrValues_IsValues(
          PyDictOrValues{reinterpret_cast<PyObject*>(dict)}) ||
#endif
      dict == nullptr;
}

CINDERX_NOINLINE
PyObject* raise_attribute_error(PyObject* obj, PyObject* name) {
  PyErr_Format(
      PyExc_AttributeError,
      "'%.50s' object has no attribute '%U'",
      Py_TYPE(obj)->tp_name,
      name);
  Cix_set_attribute_error_context(obj, name);
  return nullptr;
}

void maybeCollectCacheStats(
    std::unique_ptr<CacheStats>& stat,
    BorrowedRef<PyTypeObject> tp,
    BorrowedRef<> name,
    CacheMissReason reason) {
  if (!getConfig().collect_attr_cache_stats) {
    return;
  }
  std::string key =
      fmt::format("{}.{}", typeFullname(tp), PyUnicode_AsUTF8(name));
  stat->misses.insert({key, CacheMiss{0, reason}}).first->second.count++;
}

// Check whether a type's __getattr__ hook wraps PyObject_GenericGetAttr.
//
// When tp_getattro == Ci_tp_getattr_hook, the hook first calls the type's
// __getattribute__, then falls back to __getattr__ on AttributeError. Our IC
// assumes the attribute lookup follows PyObject_GenericGetAttr
// semantics (instance dict + type dict lookup). This is only correct when
// __getattribute__ resolves to object.__getattribute__.
//
// For metaclasses (subclasses of type), __getattribute__ resolves to
// type.__getattribute__ (type_getattro), which does MRO search on the class
// object. The IC's instance dict lookup cannot replicate this, so we must
// reject caching for such types.
bool hookUsesGenericGetAttr(BorrowedRef<PyTypeObject> type) {
  BorrowedRef<> getattribute = _PyType_Lookup(type, &_Py_ID(__getattribute__));
  return getattribute == cinderx::getModuleState()->object_getattribute;
}

// Whether the type looks up attributes through module's __getattribute__,
// which like the generic one finds an attribute the type doesn't define in the
// instance dict before trying anything else.
bool usesModuleGetAttribute(BorrowedRef<PyTypeObject> type) {
  if (type->tp_getattro == PyModule_Type.tp_getattro) {
    return true;
  }
  return type->tp_getattro == Ci_tp_getattr_hook &&
      _PyType_Lookup(type, &_Py_ID(__getattribute__)) ==
      _PyType_Lookup(&PyModule_Type, &_Py_ID(__getattribute__));
}

// Check whether a type uses the __getattr__ hook as its tp_getattro.
// CPython installs _Py_slot_tp_getattr_hook (captured as Ci_tp_getattr_hook)
// when a class defines __getattr__ with the default __getattribute__. This
// is the fastest and most precise check for __getattr__-eligible types.
//
// Returns the __getattr__ method if the type is eligible, or nullptr if not.
// Returns nullptr for types where the hook wraps something other than
// PyObject_GenericGetAttr (e.g., metaclasses where it wraps type_getattro).
BorrowedRef<> getGetAttrForCaching(BorrowedRef<PyTypeObject> type) {
  if (type->tp_getattro != Ci_tp_getattr_hook) {
    return nullptr;
  }

  // Look up the __getattr__ method on the type. This should always succeed
  // when tp_getattro == Ci_tp_getattr_hook, but the type could have been
  // modified between the slot being set and this check.
  return _PyType_Lookup(type, &_Py_ID(__getattr__));
}

// Call a __getattr__ method with the given object and attribute name.
// Replicates CPython's call_attribute() logic from typeobject.c.
PyObject* callGetAttr(
    BorrowedRef<> getattr_method,
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  BorrowedRef<PyTypeObject> attr_type = Py_TYPE(getattr_method);
  if (PyType_HasFeature(attr_type, Py_TPFLAGS_METHOD_DESCRIPTOR)) {
    PyObject* args[] = {obj, name};
    return PyObject_Vectorcall(getattr_method, args, 2, nullptr);
  }

  descrgetfunc f = attr_type->tp_descr_get;
  if (f != nullptr) {
    auto descr = Ref<>::steal(f(getattr_method, obj, (PyObject*)Py_TYPE(obj)));
    if (descr == nullptr) {
      return nullptr;
    }
    return PyObject_CallOneArg(descr, name);
  }

  return PyObject_CallOneArg(getattr_method, name);
}

// Try __getattr__ fallback for split/combined dict lookups where the value is
// missing. If the type has __getattr__ (tp_getattro == Ci_tp_getattr_hook),
// look it up and call it. Otherwise, raise AttributeError as usual.
CINDERX_NOINLINE
PyObject* getAttrFallback(PyObject* obj, PyObject* name) {
  BorrowedRef<PyTypeObject> type = Py_TYPE(obj);
  if (type->tp_getattro == Ci_tp_getattr_hook) {
    BorrowedRef<> getattr = _PyType_Lookup(type, &_Py_ID(__getattr__));
    if (getattr != nullptr) {
      return callGetAttr(getattr, obj, name);
    }
  }
  return raise_attribute_error(obj, name);
}

// Checks to see if the cached keys version allows a lookup w/o looking in
// the dictionary. This could be either that we have a match of the keys version
// or that we have a non-heap type w/ no dictionary.
//
// Avoid using _PyObject_GetDictPtr here as it can materialize the dictionary
// on 3.12+. Instead use version-specific APIs to check the dict state without
// side effects.
bool isValidKeysVersion(uint32_t keys_version, BorrowedRef<> obj) {
  if (keys_version == 0) {
    // 0 is an invalid keys version and a sentinel value that we'll never
    // generate a cache for a heap type with. We may have a non-heap type
    // that is cached w/ a keys_version of 0 that has no dictionary in which
    // case the cache is always valid.
    return true;
  }

  PyTypeObject* tp = Py_TYPE(obj);
  PyDictObject* dict;
#if PY_VERSION_HEX >= 0x030E0000
  if (PyType_HasFeature(tp, Py_TPFLAGS_INLINE_VALUES)) {
    if (_PyObject_InlineValues(obj)->valid) {
#if defined(ENABLE_SHARED_KEYS_TYPE_MODIFIED) || PY_VERSION_HEX >= 0x03100000
      return true;
#else
      // Inline values are still active but the shared keys may have changed
      // (e.g., a new instance attribute was added). Check the type's shared
      // keys version.
      PyHeapTypeObject* ht = reinterpret_cast<PyHeapTypeObject*>(tp);
      return ht->ht_cached_keys->dk_version == keys_version;
#endif
    }
    dict = _PyObject_GetManagedDict(obj);
  } else if (PyType_HasFeature(tp, Py_TPFLAGS_MANAGED_DICT)) {
    // Check the managed dict directly.
    dict = _PyObject_GetManagedDict(obj);
  } else {
    PyObject** dictptr = _PyObject_GetDictPtr(obj);
    JIT_DCHECK(
        dictptr != nullptr, "should have dict ptr {}", Py_TYPE(obj)->tp_name);
    dict = reinterpret_cast<PyDictObject*>(*dictptr);
  }
#else
  if (PyType_HasFeature(tp, Py_TPFLAGS_MANAGED_DICT)) {
    PyDictOrValues dorv = *_PyObject_DictOrValuesPointer(obj);
    if (_PyDictOrValues_IsValues(dorv)) {
#if defined(ENABLE_SHARED_KEYS_TYPE_MODIFIED) || PY_VERSION_HEX >= 0x03100000
      return true;
#else
      // Values are still inline but the shared keys may have changed
      // (e.g., a new instance attribute was added). Check the type's shared
      // keys version.
      PyHeapTypeObject* ht = reinterpret_cast<PyHeapTypeObject*>(tp);
      return ht->ht_cached_keys->dk_version == keys_version;
#endif
    }
    dict = (PyDictObject*)_PyDictOrValues_GetDict(dorv);
  } else {
    PyObject** dictptr = _PyObject_GetDictPtr(obj);
    JIT_DCHECK(
        dictptr != nullptr, "should have dict ptr {}", Py_TYPE(obj)->tp_name);
    dict = reinterpret_cast<PyDictObject*>(*dictptr);
  }
#endif
  return dict == nullptr || dict->ma_keys->dk_version == keys_version;
}

// If the current exception is AttributeError and the type has __getattr__,
// suppress the error and call __getattr__ as a fallback. Returns the
// __getattr__ result, or nullptr if __getattr__ was not applicable (in
// which case the original error remains set).
CINDERX_NOINLINE
PyObject* tryGetAttrFallback(
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<> cached_getattr,
    PyObject* obj,
    PyObject* name) {
  if (type->tp_getattro != Ci_tp_getattr_hook) {
    return nullptr;
  }
  if (!PyErr_ExceptionMatches(PyExc_AttributeError)) {
    return nullptr;
  }
  PyErr_Clear();
  BorrowedRef<> getattr = cached_getattr;
  if (getattr == nullptr) {
    getattr = _PyType_Lookup(type, &_Py_ID(__getattr__));
  }
  if (getattr == nullptr) {
    return nullptr;
  }
  return callGetAttr(getattr, obj, name);
}

} // namespace

void AttributeMutator::changeKindFromSplitInline(
    SplitMutator* split,
    Kind new_kind) {
  AttributeMutator* mutator = from(split);
  mutator->setType(mutator->type(), new_kind);
}

PyDictKeysObject* getSplitKeys(BorrowedRef<PyTypeObject> type) {
  JIT_DCHECK(
      PyType_HasFeature(type, Py_TPFLAGS_HEAPTYPE),
      "expected heap type {}",
      type->tp_name);
  PyHeapTypeObject* ht = reinterpret_cast<PyHeapTypeObject*>(type.get());
  return ht->ht_cached_keys;
}

bool SplitMutator::canInsertToSplitDict(
    BorrowedRef<PyDictObject> dict,
    BorrowedRef<> name) {
  if (dict->ma_keys != keys) {
    return false;
  }
  // In 3.12 we can insert in any order, we just need to update the insertion
  // order
  return (
      val_offset != -1 || (val_offset = getDictKeysIndex(keys, name)) != -1);
}

#if PY_VERSION_HEX >= 0x030E0000
PyObject* SplitMutator::getAttrInline(
    PyObject* obj,
    PyObject* name,
    SplitMutator* split) {
  JIT_DCHECK(split->val_offset != -1, "Should have value offset");
  PyDictValues* values = _PyObject_InlineValues(obj);
  if (!values->valid) {
    // Downgrade to the slightly slower path in future
    AttributeMutator::changeKindFromSplitInline(
        split, AttributeMutator::Kind::kSplit);
    return getAttr(obj, name, split);
  }
  PyObject* result = values->values[split->val_offset];
  if (result == nullptr) {
    return getAttrFallback(obj, name);
  }
  return Py_NewRef(result);
}

PyObject* SplitMutator::getAttrSlowPath(
    PyObject* obj,
    PyObject* name,
    BorrowedRef<PyDictObject> dict) {
  PyObject* attr_o;
  int res = [&] {
    auto strong_ref = Ref<>::create(dict);
    return PyDict_GetItemRef(dict, name, &attr_o);
  }();
  if (res == 0) {
    return getAttrFallback(obj, name);
  }
  if (res == -1) {
    return nullptr;
  }
  return attr_o;
}

PyObject*
SplitMutator::getAttr(PyObject* obj, PyObject* name, SplitMutator* split) {
  BorrowedRef<PyDictObject> dict = _PyObject_GetManagedDict(obj);

  if (dict == nullptr) {
    return PyObject_GetAttr(obj, name);
  }
  JIT_DCHECK(
      PyDict_Check(dict), "Expected dict, got {}", Py_TYPE(dict)->tp_name);
  JIT_DCHECK(split->val_offset != -1, "Should have value offset");

  if (dict->ma_keys != split->keys) {
    return getAttrSlowPath(obj, name, dict);
  }
  JIT_DCHECK(
      DK_IS_UNICODE(split->keys) &&
          split->val_offset < split->keys->dk_nentries,
      "Expected dictionary keys object to change");
  PyObject* attr_o = dict->ma_values->values[split->val_offset];
  if (attr_o == nullptr) {
    return getAttrFallback(obj, name);
  }
  return Py_NewRef(attr_o);
}

int SplitMutator::setAttrInline(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    SplitMutator* split) {
  JIT_DCHECK(split->val_offset != -1, "Should have value offset");
  PyDictValues* values = _PyObject_InlineValues(obj);
  PyDictObject* dict = _PyObject_GetManagedDict(obj);
  if (!values->valid || dict) {
    // Downgrade to the slightly slower path in future
    AttributeMutator::changeKindFromSplitInline(
        split, AttributeMutator::Kind::kSplit);
    return setAttr(obj, name, value, split);
  }
  auto old_value = Ref<>::steal(values->values[split->val_offset]);
  values->values[split->val_offset] = Py_NewRef(value);
  if (!old_value) {
    _PyDictValues_AddToInsertionOrder(values, split->val_offset);
  }
  return 0;
}

int SplitMutator::setAttr(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    SplitMutator* split) {
  JIT_DCHECK(split->val_offset != -1, "Should have value offset");
  BorrowedRef<PyDictObject> dict = _PyObject_GetManagedDict(obj);
  if (dict == nullptr) {
    return PyObject_SetAttr(obj, name, value);
  }
  if (split->keys != dict->ma_keys) {
    // Slow path
    auto strong_ref = Ref<>::create(dict);
    return PyDict_SetItem(dict, name, value);
  }
  _PyDict_InsertSplitValue(dict, name, value, split->val_offset);
  return 0;
}

#else

int SplitMutator::setAttr(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    SplitMutator* split) {
  PyDictOrValues dorv = *_PyObject_DictOrValuesPointer(obj);
  if (_PyDictOrValues_IsValues(dorv)) {
    // Values are stored in a values array not attached to a dictionary.
    JIT_DCHECK(split->val_offset != -1, "Should have value offset");

    PyDictValues* values = _PyDictOrValues_GetValues(dorv);
    PyObject* old_value = values->values[split->val_offset];
    values->values[split->val_offset] = value;
    Py_INCREF(value);
    if (old_value == nullptr) {
      _PyDictValues_AddToInsertionOrder(values, split->val_offset);
    } else {
      Py_DECREF(old_value);
    }
    return 0;
  }

  // Dictionary has been materialized but may still be using shared keys.
  BorrowedRef<PyDictObject> dict = (PyDictObject*)_PyDictOrValues_GetDict(dorv);
  if (dict == nullptr) {
    dict =
        reinterpret_cast<PyDictObject*>(PyObject_GenericGetDict(obj, nullptr));
    if (dict == nullptr) {
      return -1;
    }
    Py_DECREF(dict);
  }

  if (dict == nullptr) {
    return -1;
  }

  if (split->canInsertToSplitDict(dict, name)) {
    PyObject* old_value = DICT_VALUES(dict.get())[split->val_offset];
    if (old_value == nullptr) {
      // Track insertion order on 3.12.
      _PyDictValues_AddToInsertionOrder(dict->ma_values, split->val_offset);
    }
    if (!_PyObject_GC_IS_TRACKED(dict.getObj())) {
      if (_PyObject_GC_MAY_BE_TRACKED(value)) {
        PyObject_GC_Track(dict.getObj());
      }
    }

    uint64_t new_version =
        _PyDict_NotifyEvent(PyDict_EVENT_MODIFIED, dict, name, value);

    Py_INCREF(value);
    DICT_VALUES(dict.get())[split->val_offset] = value;
    dict->ma_version_tag = new_version;

    if (old_value == nullptr) {
      dict->ma_used++;
    } else {
      Py_DECREF(old_value);
    }

    return 0;
  }
  auto strong_ref = Ref<>::create(dict);
  return PyDict_SetItem(dict, name, value);
}

PyObject* getSplitAttrSlow(
    PyObject* obj,
    PyObject* name,
    SplitMutator* split,
    PyDictOrValues dorv) {
  PyDictObject* dict = (PyDictObject*)_PyDictOrValues_GetDict(dorv);
  if (dict == nullptr) {
    return getAttrFallback(obj, name);
  }
  PyObject* result = nullptr;
  if (dict->ma_keys == split->keys) {
    JIT_DCHECK(split->val_offset != -1, "Should have value offset");
    // We are still sharing keys with the inline object.
    result = DICT_VALUES(dict)[split->val_offset];
  } else {
    auto dictobj = reinterpret_cast<PyObject*>(dict);
    Py_INCREF(dictobj);
    result = PyDict_GetItem(dictobj, name);
    Py_DECREF(dictobj);
  }
  if (result == nullptr) {
    return getAttrFallback(obj, name);
  }
  Py_INCREF(result);
  return result;
}

inline PyObject*
SplitMutator::getAttr(PyObject* obj, PyObject* name, SplitMutator* split) {
  PyDictOrValues dorv = *_PyObject_DictOrValuesPointer(obj);
  if (_PyDictOrValues_IsValues(dorv)) [[likely]] {
    JIT_DCHECK(split->val_offset != -1, "Should have value offset");

    // Values are stored in values w/o materialized dictionary
    PyDictValues* values = _PyDictOrValues_GetValues(dorv);
    PyObject* result = values->values[split->val_offset];
    if (result == nullptr) [[unlikely]] {
      return getAttrFallback(obj, name);
    }
    Py_INCREF(result);
    return result;
  }
  return getSplitAttrSlow(obj, name, split, dorv);
}
#endif // PY_VERSION_HEX < 0x030E0000

int CombinedMutator::setAttr(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    CombinedMutator* combined) {
  // Using Ref<>'s here actually impacts the code gen of a hot path, so we
  // use explicit incref/decref.
  PyDictObject* dict = get_dict(obj, combined->dict_offset);
  if (dict == nullptr) {
    dict =
        reinterpret_cast<PyDictObject*>(PyObject_GenericGetDict(obj, nullptr));
    if (dict == nullptr) {
      return -1;
    }
  } else {
    Py_INCREF(dict);
  }
  auto res = PyDict_SetItem(&dict->ob_base, name, value);
  Py_DECREF(dict);
  return res;
}

inline PyObject* CombinedMutator::getAttr(
    PyObject* obj,
    PyObject* name,
    CombinedMutator* combined) {
  auto dict = get_dict(obj, combined->dict_offset);
  if (dict != nullptr) [[likely]] {
    Py_INCREF(dict);
    PyObject* result = PyDict_GetItem(dict, name);
    Py_XINCREF(result);
    Py_DECREF(dict);
    if (result != nullptr) {
      return result;
    }
  }
  return getAttrFallback(obj, name);
}

#if PY_VERSION_HEX >= 0x030E0000
int DictMutator::setAttr(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    DictMutator*) {
  Ref<PyDictObject> dict =
      Ref<PyDictObject>::create(_PyObject_GetManagedDict(obj));
  if (dict == nullptr) {
    dict = Ref<PyDictObject>::steal(
        reinterpret_cast<PyDictObject*>(PyObject_GenericGetDict(obj, nullptr)));
    if (dict == nullptr) {
      return -1;
    }
  }
  auto strong_ref = Ref<>::create(dict);
  return PyDict_SetItem(dict, name, value);
}

PyObject* DictMutator::getAttr(PyObject* obj, PyObject* name, DictMutator*) {
  BorrowedRef<PyDictObject> dict = _PyObject_GetManagedDict(obj);
  if (dict == nullptr) {
    return getAttrFallback(obj, name);
  }
  auto strong_ref = Ref<>::create(dict);
  PyObject* result = PyDict_GetItem(dict, name);
  if (result == nullptr) {
    return getAttrFallback(obj, name);
  }
  return Py_NewRef(result);
}
#else
int DictMutator::setAttr(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    DictMutator*) {
  // Materialize the dict if needed (handles DictOrValues on 3.12).
  auto dict = Ref<>::steal(PyObject_GenericGetDict(obj, nullptr));
  if (dict == nullptr) {
    return -1;
  }
  return PyDict_SetItem(dict, name, value);
}

PyObject* DictMutator::getAttr(PyObject* obj, PyObject* name, DictMutator*) {
  PyDictOrValues dorv = *_PyObject_DictOrValuesPointer(obj);
  if (_PyDictOrValues_IsValues(dorv)) {
    // Inline values are still active. The attribute is not in the shared keys
    // (we wouldn't be using DictMutator otherwise), so it cannot be in the
    // inline values array.
    return getAttrFallback(obj, name);
  }
  BorrowedRef<PyDictObject> dict = (PyDictObject*)_PyDictOrValues_GetDict(dorv);
  if (dict == nullptr) {
    return getAttrFallback(obj, name);
  }
  auto strong_ref = Ref<>::create(dict);
  PyObject* result = PyDict_GetItem(dict, name);
  if (result == nullptr) {
    return getAttrFallback(obj, name);
  }
  return Py_NewRef(result);
}
#endif

int DataDescrMutator::setAttr(
    PyObject* obj,
    PyObject* value,
    DataDescrMutator* data_descr) {
  BorrowedRef<> descr = data_descr->descr;
  return Py_TYPE(descr)->tp_descr_set(descr, obj, value);
}

PyObject* DataDescrMutator::getAttr(
    PyObject* obj,
    DataDescrMutator* data_descr) {
  BorrowedRef<> descr = data_descr->descr;
  return Py_TYPE(descr)->tp_descr_get(descr, obj, (PyObject*)Py_TYPE(obj));
}

int MemberDescrMutator::setAttr(
    PyObject* obj,
    PyObject* value,
    MemberDescrMutator* member_descr) {
  return PyMember_SetOne((char*)obj, member_descr->memberdef, value);
}

PyObject* MemberDescrMutator::getAttr(
    PyObject* obj,
    MemberDescrMutator* member_descr) {
  PyMemberDef* def = member_descr->memberdef;

  // Fast path for the common __slots__ member types -- a plain object pointer
  // at a fixed offset -- avoiding PyMember_GetOne's per-member-type dispatch.
  // Equivalent to PyMember_GetOne for these types; rarer member kinds
  // (numeric, char, relative-offset) fall back to the generic helper.
  if ((def->type == T_OBJECT_EX || def->type == T_OBJECT) &&
      !(def->flags & Py_RELATIVE_OFFSET)
#ifdef _Py_AFTER_ITEMS
      && !(def->flags & _Py_AFTER_ITEMS)
#endif
  ) {
    auto* const addr = reinterpret_cast<PyObject**>(
        reinterpret_cast<char*>(obj) + def->offset);
    PyObject* v = ftAtomicLoadPtrAcquire(*addr);
    if (v != nullptr) {
#ifdef Py_GIL_DISABLED
      if (!_Py_TryIncrefCompare(addr, v)) {
        return PyMember_GetOne(reinterpret_cast<char*>(obj), def);
      }
#else
      Py_INCREF(v);
#endif
      return v;
    }
    if (def->type == T_OBJECT) {
      Py_RETURN_NONE;
    }
    // An unset T_OBJECT_EX slot raises AttributeError, matching
    // PyMember_GetOne so the __getattr__ fallback in
    // AttributeMutator::getAttr still triggers.
    PyErr_Format(
        PyExc_AttributeError,
        "'%.200s' object has no attribute '%s'",
        Py_TYPE(obj)->tp_name,
        def->name);
    return nullptr;
  }

  return PyMember_GetOne(reinterpret_cast<char*>(obj), def);
}

// Reads name out of values laid out by the type's shared keys.
static Ref<> getSplitValue(
    PyDictValues* values,
    PyDictKeysObject* keys,
    PyObject* name,
    uint32_t keys_version,
    int16_t split_index) {
  Py_ssize_t index = split_index;
  if (index == -1) {
    if (keys_version != 0 && keys->dk_version == keys_version) {
      return nullptr;
    }
    index = getDictKeysIndex(keys, name);
    if (index < 0) {
      return nullptr;
    }
  }
  // The slot is NULL if this instance never set name; the empty Ref reads as
  // not found, like PyDict_GetItem() returning NULL.
  return Ref<>::create(values->values[index]);
}

static Ref<> getDictAttr(
    BorrowedRef<PyTypeObject> type,
    PyDictObject* dict,
    PyObject* name,
    uint32_t keys_version,
    int16_t split_index) {
  if (dict == nullptr) {
    return nullptr;
  }
  if (split_index != -1 && dict->ma_keys == getSplitKeys(type)) {
    return Ref<>::create(dict->ma_values->values[split_index]);
  }
  if (keys_version != 0 && dict->ma_keys->dk_version == keys_version) {
    return nullptr;
  }
  auto dict_ref = Ref<>::create(reinterpret_cast<PyObject*>(dict));
  return Ref<>::create(PyDict_GetItem(dict_ref, name));
}

// Looks up name in obj's instance dict, returning nullptr if it isn't there. A
// nonzero keys_version is a version of the shared keys known not to hold name.
// A split_index other than -1 is name's index in the type's shared keys.
static Ref<> getInstanceAttr(
    PyObject* obj,
    PyObject* name,
    uint32_t keys_version,
    int16_t split_index) {
  // Read inline values and managed dicts in place; _PyObject_GetDictPtr()
  // would materialize them into a dict, writing to the object.
  BorrowedRef<PyTypeObject> type = Py_TYPE(obj);
  if (PyType_HasFeature(type, Py_TPFLAGS_MANAGED_DICT) &&
      PyUnicode_CheckExact(name)) {
#if PY_VERSION_HEX >= 0x030E0000
    if (PyType_HasFeature(type, Py_TPFLAGS_INLINE_VALUES)) {
      PyDictValues* values = _PyObject_InlineValues(obj);
      if (values->valid) {
        return getSplitValue(
            values, getSplitKeys(type), name, keys_version, split_index);
      }
    }
    return getDictAttr(
        type, _PyObject_GetManagedDict(obj), name, keys_version, split_index);
#else
    PyDictOrValues dorv = *_PyObject_DictOrValuesPointer(obj);
    if (_PyDictOrValues_IsValues(dorv)) {
      return getSplitValue(
          _PyDictOrValues_GetValues(dorv),
          getSplitKeys(type),
          name,
          keys_version,
          split_index);
    }
    return getDictAttr(
        type,
        reinterpret_cast<PyDictObject*>(_PyDictOrValues_GetDict(dorv)),
        name,
        keys_version,
        split_index);
#endif
  }

  PyObject** dictptr = _PyObject_GetDictPtr(obj);
  return getDictAttr(
      type,
      dictptr == nullptr ? nullptr : reinterpret_cast<PyDictObject*>(*dictptr),
      name,
      keys_version,
      split_index);
}

// Looks up name in the dict of an object whose type doesn't manage its dict,
// returning nullptr if it isn't there. The error is left set if the lookup
// fails.
static Ref<> getUnmanagedDictAttr(BorrowedRef<> obj, BorrowedRef<> name) {
  JIT_DCHECK(
      !PyType_HasFeature(Py_TYPE(obj), Py_TPFLAGS_MANAGED_DICT),
      "_PyObject_GetDictPtr() would materialize a managed dict");
  PyObject** dictptr = _PyObject_GetDictPtr(obj);
  if (dictptr == nullptr || *dictptr == nullptr) {
    return nullptr;
  }
  auto dict = Ref<>::create(*dictptr);
  return getDictRef(dict, name);
}

int DescrOrClassVarMutator::setAttr(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    DescrOrClassVarMutator* descr_or_cvar) {
  BorrowedRef<> descr = descr_or_cvar->descr;
  descrsetfunc setter = Py_TYPE(descr)->tp_descr_set;
  if (setter != nullptr) {
    auto descr_guard = Ref<>::create(descr);
    return setter(descr, obj, value);
  }
  PyObject** dictptr = _PyObject_GetDictPtr(obj);
  if (dictptr == nullptr) {
    PyErr_Format(
        PyExc_AttributeError,
        "'%.50s' object attribute '%U' is read-only",
        Py_TYPE(obj)->tp_name,
        name);
    return -1;
  }
  BorrowedRef<PyTypeObject> type(Py_TYPE(obj));
  int st = Cix_PyObjectDict_SetItem(type, obj, dictptr, name, value);
  if (st < 0 && PyErr_ExceptionMatches(PyExc_KeyError)) {
    PyErr_SetObject(PyExc_AttributeError, name);
  }
  return st;
}

PyObject* DescrOrClassVarMutator::getAttr(
    PyObject* obj,
    PyObject* name,
    DescrOrClassVarMutator* descr_or_cvar) {
  BorrowedRef<> descr = descr_or_cvar->descr;
  BorrowedRef<PyTypeObject> descr_type(Py_TYPE(descr));
  descrsetfunc setter = descr_type->tp_descr_set;
  descrgetfunc getter = descr_type->tp_descr_get;

  auto descr_guard = Ref<>::create(descr);
  if (setter != nullptr && getter != nullptr) {
    BorrowedRef<PyTypeObject> type(Py_TYPE(obj));
    return getter(descr, obj, type);
  }

  if (Ref<> attr = getInstanceAttr(
          obj, name, descr_or_cvar->keys_version, descr_or_cvar->split_index)) {
    return attr.release();
  }

  if (getter != nullptr) {
    // Non-data descriptor
    BorrowedRef<PyTypeObject> type(Py_TYPE(obj));
    return getter(descr, obj, type);
  }

  // Class var
  return descr_guard.release();
}

// Every attribute cache entry is one of these, so its size is multiplied by
// attr_cache_size at every cached site.
static_assert(
    sizeof(AttributeMutator) == 24,
    "AttributeMutator changed size; confirm the growth is intended");

AttributeMutator::AttributeMutator() {
  reset();
}

PyTypeObject* AttributeMutator::type() const {
  // clear tagged bits and return
  return reinterpret_cast<PyTypeObject*>(type_ & ~kKindMask);
}

void AttributeMutator::reset() {
  type_ = 0;
}

bool AttributeMutator::isEmpty() const {
  return type_ == 0;
}

void AttributeMutator::setCombined(PyTypeObject* type) {
  setType(type, Kind::kCombined);
  combined_.dict_offset = type->tp_dictoffset;
  combined_.getattr_method = getGetAttrForCaching(type);
}

void AttributeMutator::setDict(PyTypeObject* type) {
  setType(type, Kind::kDict);
  dict_.getattr_method = getGetAttrForCaching(type);
}

// Select between a descriptor kind and its __getattr__-carrying twin. Under
// target promotion the twin exists and is worth having: it keeps the fallback
// out of the body every type without a __getattr__ runs. Without promotion
// there is no twin -- see CINDERX_ATTR_KIND_PROMOTION_ONLY -- and the one kind
// carries the fallback for both cases.
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
#define CINDERX_ATTR_KIND_FOR_GETATTR(base, getattr) \
  ((getattr) != nullptr ? Kind::base##GetAttr : Kind::base)
#else
#define CINDERX_ATTR_KIND_FOR_GETATTR(base, getattr) (Kind::base)
#endif

void AttributeMutator::setDataDescr(
    PyTypeObject* type,
    PyObject* descr,
    [[maybe_unused]] BorrowedRef<> getattr) {
  setType(type, CINDERX_ATTR_KIND_FOR_GETATTR(kDataDescr, getattr));
  data_descr_.descr = descr;
  data_descr_.descr_type = Py_TYPE(descr);
}

void AttributeMutator::setMemberDescr(
    PyTypeObject* type,
    PyObject* descr,
    BorrowedRef<> getattr) {
  setType(type, CINDERX_ATTR_KIND_FOR_GETATTR(kMemberDescr, getattr));
  member_descr_.memberdef = ((PyMemberDescrObject*)descr)->d_member;
  member_descr_.getattr_method = getattr;
}

void AttributeMutator::setDescrOrClassvar(
    PyTypeObject* type,
    PyObject* descr,
    uint32_t keys_version,
    int16_t split_index,
    [[maybe_unused]] BorrowedRef<> getattr) {
  setType(type, CINDERX_ATTR_KIND_FOR_GETATTR(kDescrOrClassVar, getattr));
  descr_or_cvar_.descr = descr;
  descr_or_cvar_.keys_version = keys_version;
  descr_or_cvar_.split_index = split_index;
}

#undef CINDERX_ATTR_KIND_FOR_GETATTR

void AttributeMutator::setSplit(
    PyTypeObject* type,
    Py_ssize_t val_offset,
    [[maybe_unused]] PyDictKeysObject* keys,
    bool inline_values) {
  setType(type, inline_values ? Kind::kSplitInline : Kind::kSplit);
  split_.val_offset = val_offset;
  split_.keys = keys;
}

void AttributeMutator::setGetattr(
    PyTypeObject* type,
    PyObject* getattr_method,
    uint32_t keys_version) {
  setType(type, Kind::kGetAttr);
  getattr_.getattr_method = getattr_method;
  getattr_.keys_version = keys_version;
}

#ifdef CINDERX_IC_USE_TARGET_PROMOTION
void AttributeMutator::setModule(
    PyTypeObject* type,
    BorrowedRef<PyDictObject> dict) {
  setType(type, Kind::kModule);
  // Claim the receiver now so invokeModule's dict scan finds this entry,
  // but leave the cache empty: the first getAttr fills it, which keeps the dict
  // lookup and the version read in one place instead of two.
  module_.dict = dict;
  module_.cache = nullptr;
}

void AttributeMutator::setTypeAttr(PyTypeObject* cls) {
  // The class itself, not Py_TYPE(cls) -- this kind is keyed on the receiver.
  setType(cls, Kind::kType);
  // As with setModule, claiming the receiver is enough to make invokeType's
  // scan find this entry; the first miss through it populates the value.
  type_attr_.value = nullptr;
}

void AttributeMutator::setMetaTypeAttr(PyTypeObject* cls) {
  // Keyed on the class being read, as kType is.
  setType(cls, Kind::kMetaType);
  type_instance_attr_.value = nullptr;
  // No version tag is valid, so this cannot be mistaken for a live guard even
  // if a metatype somehow presented an invalid (zero) tag. The value is null
  // until a fill records both together anyway.
  type_instance_attr_.metatype_version = 0;
}
#endif

BorrowedRef<PyTypeObject> AttributeMutator::watchedDescrType() const {
  if (baseKind(getKind()) == Kind::kDataDescr) {
    return data_descr_.descr_type;
  }
  return nullptr;
}

template <AttributeMutator::Kind K>
inline int AttributeMutator::setAttrForKind(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    AttributeMutator* entry) {
  using Kind = AttributeMutator::Kind;
  if constexpr (K == Kind::kSplit) {
    return SplitMutator::setAttr(obj, name, value, &entry->split_);
  } else if constexpr (K == Kind::kSplitInline) {
#if PY_VERSION_HEX >= 0x030E0000
    return SplitMutator::setAttrInline(obj, name, value, &entry->split_);
#else
    JIT_ABORT("kSplitInline is never populated before 3.14");
#endif
  } else if constexpr (K == Kind::kCombined) {
    return CombinedMutator::setAttr(obj, name, value, &entry->combined_);
  } else if constexpr (K == Kind::kDict) {
    return DictMutator::setAttr(obj, name, value, &entry->dict_);
  } else if constexpr (K == Kind::kDataDescr) {
    return DataDescrMutator::setAttr(obj, value, &entry->data_descr_);
  } else if constexpr (K == Kind::kMemberDescr) {
    return MemberDescrMutator::setAttr(obj, value, &entry->member_descr_);
  } else if constexpr (K == Kind::kDescrOrClassVar) {
    return DescrOrClassVarMutator::setAttr(
        obj, name, value, &entry->descr_or_cvar_);
  } else {
    // The load-only kinds land here: kGetAttr, etc...
    JIT_ABORT("Cannot invoke setAttr for attr of kind {}", static_cast<int>(K));
  }
}

template <AttributeMutator::Kind K>
inline PyObject* AttributeMutator::getAttrForKind(
    PyObject* obj,
    PyObject* name,
    AttributeMutator* entry,
    [[maybe_unused]] AttributeCache* cache) {
  using Kind = AttributeMutator::Kind;
  // A descriptor kind and its *GetAttr twin share one body and one sub-mutator,
  // so match on the pair and let K decide only whether the fallback is compiled
  // in. Every other kind is its own base.
  constexpr Kind kBase = baseKind(K);
  if constexpr (kBase == Kind::kSplit) {
    return SplitMutator::getAttr(obj, name, &entry->split_);
  } else if constexpr (kBase == Kind::kSplitInline) {
#if PY_VERSION_HEX >= 0x030E0000
    return SplitMutator::getAttrInline(obj, name, &entry->split_);
#else
    JIT_ABORT("kSplitInline is never populated before 3.14");
#endif
  } else if constexpr (kBase == Kind::kCombined) {
    return CombinedMutator::getAttr(obj, name, &entry->combined_);
  } else if constexpr (kBase == Kind::kDict) {
    return DictMutator::getAttr(obj, name, &entry->dict_);
  } else if constexpr (kBase == Kind::kDataDescr) {
    PyObject* result = DataDescrMutator::getAttr(obj, &entry->data_descr_);
    if constexpr (runsGetAttrFallback(K)) {
      if (result == nullptr) {
        result = tryGetAttrFallback(entry->type(), nullptr, obj, name);
      }
    }
    return result;
  } else if constexpr (kBase == Kind::kMemberDescr) {
    PyObject* result = MemberDescrMutator::getAttr(obj, &entry->member_descr_);
    if constexpr (runsGetAttrFallback(K)) {
      // The null check is redundant for kMemberDescrGetAttr, which is only
      // picked for a type that has a __getattr__, but it is what keeps the
      // undivided kind from calling into the fallback for a type that does not.
      if (result == nullptr && entry->member_descr_.getattr_method != nullptr) {
        result = tryGetAttrFallback(
            entry->type(), entry->member_descr_.getattr_method, obj, name);
      }
    }
    return result;
  } else if constexpr (kBase == Kind::kDescrOrClassVar) {
    PyObject* result =
        DescrOrClassVarMutator::getAttr(obj, name, &entry->descr_or_cvar_);
    if constexpr (runsGetAttrFallback(K)) {
      if (result == nullptr) {
        result = tryGetAttrFallback(entry->type(), nullptr, obj, name);
      }
    }
    return result;
  } else if constexpr (kBase == Kind::kGetAttr) {
    return GetAttrMutator::getAttr(obj, name, &entry->getattr_, cache);
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
  } else if constexpr (kBase == Kind::kModule) {
    return ModuleMutator::getAttr(obj, name, &entry->module_);
#endif
  } else {
    // Types lands here on purpose. Its entry is keyed on the receiver rather
    // than on Py_TYPE(receiver), so answering from any path that got here by
    // matching Py_TYPE(obj) would return a class's attribute to one of its
    // instances. LoadAttrCache::invokeType is the only legitimate reader, and
    // it goes through asTypeAttr() directly. See TypeMutator.
    JIT_ABORT("Cannot invoke getAttr for attr of kind {}", static_cast<int>(K));
  }
}

inline int AttributeMutator::setAttr(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    AttributeMutator* entry) {
  JIT_CHECK(
      !entry->isEmpty(),
      "Empty attribute mutator setting field {} on object of type {}",
      repr(name),
      Py_TYPE(obj)->tp_name);
  AttributeMutator::Kind kind = entry->getKind();
  switch (kind) {
// KIND rather than `name` on purpose: the body references this function's
// `name` parameter, which a macro parameter of the same name would eat.
#define CINDERX_SET_ATTR_BODY(KIND) \
  case Kind::KIND:                  \
    return setAttrForKind<Kind::KIND>(obj, name, value, entry);
#define CINDERX_SET_ATTR_CASE(KIND, store_ok) \
  CINDERX_ATTR_KIND_STORE_ONLY(store_ok, CINDERX_SET_ATTR_BODY(KIND))
    CINDERX_FOREACH_ATTR_KIND(CINDERX_SET_ATTR_CASE)
#undef CINDERX_SET_ATTR_CASE
#undef CINDERX_SET_ATTR_BODY
    // kGetAttr is skipped above: __getattr__ only applies to loads, so it
    // should never be populated in a store cache.
    default:
      JIT_ABORT(
          "Cannot invoke setAttr for attr of kind {}", static_cast<int>(kind));
  }
}

inline PyObject* AttributeMutator::getAttr(
    PyObject* obj,
    PyObject* name,
    AttributeMutator* entry,
    AttributeCache* cache) {
  JIT_CHECK(
      !entry->isEmpty(),
      "Empty attribute mutator getting field {} on object of type {}",
      repr(name),
      Py_TYPE(obj)->tp_name);
  AttributeMutator::Kind kind = entry->getKind();
  switch (kind) {
// KIND rather than `name` on purpose: see the note in setAttr.
#define CINDERX_GET_ATTR_CASE(KIND, store_ok) \
  case Kind::KIND:                            \
    return getAttrForKind<Kind::KIND>(obj, name, entry, cache);
    CINDERX_FOREACH_ATTR_KIND(CINDERX_GET_ATTR_CASE)
#undef CINDERX_GET_ATTR_CASE
    default:
      JIT_ABORT(
          "Cannot invoke getAttr for attr of kind {}", static_cast<int>(kind));
  }
}

void AttributeMutator::setType(PyTypeObject* type, Kind kind) {
  auto raw = reinterpret_cast<uintptr_t>(type);
  JIT_DCHECK(
      (raw & kKindMask) == 0,
      "PyTypeObject* for {} has bits set where the Kind tag goes; a "
      "top-byte-tagged pointer (HWASAN/MTE) cannot be packed this way",
      type->tp_name);
  type_ = raw | (static_cast<uintptr_t>(kind) << kKindShift);
}

AttributeMutator::Kind AttributeMutator::getKind() const {
  return static_cast<Kind>((type_ & kKindMask) >> kKindShift);
}

// AttributeCacheSizeTrait sizes the allocation as sizeof(AttributeCache) plus
// one AttributeMutator per configured entry, which only holds if entries_
// starts exactly at the end of everything else.
static_assert(sizeof(AttributeCache) == sizeof(LoadAttrCache));
static_assert(sizeof(AttributeCache) == sizeof(StoreAttrCache));

AttributeCache::AttributeCache() {
  for (auto& entry : entries()) {
    entry.reset();
  }
}

AttributeCache::~AttributeCache() {
  for (auto& entry : entries()) {
    if (entry.type() != nullptr) {
      ac_watcher.unwatch(entry.type(), this);
      BorrowedRef<PyTypeObject> descr_tp = entry.watchedDescrType();
      if (descr_tp != nullptr) {
        ac_descr_watcher.unwatch(descr_tp, this);
      }
      entry.reset();
    }
  }
}

void AttributeCache::typeChanged(PyTypeObject* tp) {
  for (auto& entry : entries()) {
    if (entry.type() == tp) {
      BorrowedRef<PyTypeObject> descr_tp = entry.watchedDescrType();
      // Reset the entry, this also resets the kind so after the call
      // watchedDescrType returns nullptr.
      entry.reset();
      if (descr_tp != nullptr) {
        // For entry.type() the cache is 1 to 1 between types and the cache.
        // For descriptors the same descriptor can be shared multiple times
        // per a type. So check if we have any descriptors remaining and only
        // unwatch when they're all clear.
        bool found = std::ranges::any_of(entries(), [&](auto& other) {
          return other.watchedDescrType() == descr_tp;
        });
        if (!found) {
          // there are no other entries watching this descriptor.
          ac_descr_watcher.unwatch(descr_tp, this);
        }
      }
    }
  }
  // Close up any hole the resets left so the unrolled entry points keep seeing
  // a contiguous run from index 0.
  //
  // We will update the dispatch slot on the first failed invocation rather than
  // here because we don't know if we have a load or store cache.
  packEntries();
}

void AttributeCache::descrTypeChanged(PyTypeObject* tp) {
  // We only need to unwatch this AttributeCache in the ac_descr_watcher
  // once as it applies to all entries so we use a flag to track if we've
  // already unwatched it for multiple entries (it wouldn't hurt to try
  // and unwatch multiple times but it's a couple of hash lookups)
  bool found = false;
  for (auto& entry : entries()) {
    if (entry.watchedDescrType() == tp) {
      // If we were watching the descriptor the whole cache entry is
      // invalidated and we no longer need to watch the type.
      ac_watcher.unwatch(entry.type(), this);
      entry.reset();
      if (!found) {
        // unwatch the descriptor watcher once for the whole cache
        ac_descr_watcher.unwatch(tp, this);
        found = true;
      }
    }
  }
  // See the note in typeChanged.
  packEntries();
}

void AttributeCache::resetEntry(AttributeMutator& entry) {
  JIT_DCHECK(
      entry.watchedDescrType() == nullptr,
      "resetEntry does not drop descriptor watches");
  // ~AttributeCache only unwatches the types of entries that are still
  // populated, so a watch has to be dropped along with the last entry naming
  // its type. Otherwise the registration outlives this cache and the next
  // change to the type calls typeChanged on freed memory.
  PyTypeObject* type = entry.type();
  entry.reset();
  bool still_named = std::ranges::any_of(
      entries(), [&](const AttributeMutator& e) { return e.type() == type; });
  if (!still_named) {
    ac_watcher.unwatch(type, this);
  }
}

std::span<AttributeMutator> AttributeCache::entries() {
  return {entries_, getConfig().attr_cache_size};
}

std::span<const AttributeMutator> AttributeCache::entries() const {
  return {entries_, getConfig().attr_cache_size};
}

static BorrowedRef<PyDictObject> getModuleDict(BorrowedRef<> obj);

#ifdef CINDERX_IC_USE_TARGET_PROMOTION
// A module entry holds only its module's dict, which can outlive the module.
// Name the module only if sys.modules still holds one with that dict.
static BorrowedRef<> importedModuleForDict(BorrowedRef<PyDictObject> dict) {
  BorrowedRef<> modules = PyImport_GetModuleDict();
  BorrowedRef<> name = PyDict_GetItem(dict, &_Py_ID(__name__));
  if (name == nullptr || !PyUnicode_Check(name) || !PyDict_Check(modules)) {
    return nullptr;
  }
  BorrowedRef<> module = PyDict_GetItem(modules, name);
  if (module == nullptr || getModuleDict(module) != dict) {
    return nullptr;
  }
  return module;
}
#endif

std::vector<LoadAttrCache::ProfiledEntry> LoadAttrCache::profiledEntries()
    const {
  std::vector<ProfiledEntry> result;
  for (const AttributeMutator& entry : entries()) {
    if (entry.isEmpty()) {
      continue;
    }
    ProfiledEntry profiled{entry.type(), entry.getKind()};
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
    if (entry.getKind() == AttributeMutator::Kind::kModule) {
      const ModuleMutator* module = entry.asModule();
      // Dict destruction clears the global cache, not the borrowed dict
      // pointer.
      if (module->cache != nullptr && *module->cache != nullptr) {
        profiled.module = importedModuleForDict(module->dict);
      }
    }
#endif
    result.push_back(profiled);
  }
  return result;
}

std::vector<StoreAttrCache::ProfiledEntry> StoreAttrCache::profiledEntries()
    const {
  std::vector<ProfiledEntry> result;
  for (const AttributeMutator& entry : entries()) {
    if (entry.isEmpty()) {
      continue;
    }
    result.push_back({entry.type(), entry.getKind()});
  }
  return result;
}

unsigned AttributeCache::countEntries() {
  unsigned count = 0;
  for (auto& entry : entries()) {
    if (entry.isEmpty()) {
      // Entries are packed, so the first hole ends the populated run.
      break;
    }
    if (++count == kScanEntryCount) {
      break;
    }
  }
  return count;
}

void AttributeCache::packEntries() {
  if constexpr (kInlineCachesTargetPromote) {
    auto all = entries();
    size_t out = 0;
    for (size_t in = 0; in < all.size(); in++) {
      if (all[in].isEmpty()) {
        continue;
      }
      if (in != out) {
        all[out] = all[in];
        all[in].reset();
      }
      out++;
    }
  }
}

// Whether an entry of kind `have` survives monomorphising to `want`. See the
// note on AttributeCache::monomorphise for why the class-receiver kinds are
// treated as one.
static bool sameMonomorphicFamily(
    AttributeMutator::Kind have,
    AttributeMutator::Kind want) {
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
  if (AttributeMutator::isTypeAttrKind(want)) {
    return AttributeMutator::isTypeAttrKind(have);
  }
#endif
  return have == want;
}

void AttributeCache::monomorphise(AttributeMutator::Kind kind) {
  // module and class access are exceedingly monomorphic and unlikely
  // to bounce between other attributes
  bool reset = false;
  for (auto& entry : entries()) {
    if (entry.isEmpty() || sameMonomorphicFamily(entry.getKind(), kind)) {
      continue;
    }
    // Drop the watches this entry owned before dropping the type that names
    // them. ~AttributeCache only unwatches entries that are still populated, so
    // a bare reset() would leave this cache registered under a type it no
    // longer mentions -- and that registration outlives the cache, so the next
    // change to that type would call typeChanged on freed memory.
    ac_watcher.unwatch(entry.type(), this);
    if (BorrowedRef<PyTypeObject> descr_tp = entry.watchedDescrType()) {
      // Unlike typeChanged, no surviving entry can still want this: everything
      // left is `kind`, which is never a descriptor kind.
      ac_descr_watcher.unwatch(descr_tp, this);
    }
    entry.reset();
    reset = true;
  }
  if (reset) {
    packEntries();
  }
}

AttributeMutator* AttributeCache::findEmptyEntry() {
  packEntries();
  auto it = std::ranges::find_if(
      entries(), [](const AttributeMutator& e) { return e.isEmpty(); });
  return it == entries().end() ? nullptr : &*it;
}

bool canCacheType(PyTypeObject* type) {
  if (PyType_HasFeature(type, Py_TPFLAGS_MANAGED_DICT)) {
    // We can cache values for types which have managed dictionaries on 3.12 or
    // later.
    return true;
  }

  // We only support the common case for objects - fixed-size instances
  // (tp_dictoffset > 0) of heap types (Py_TPFLAGS_HEAPTYPE).
  // tp_dictoffset == 0 means no instance dict, so nothing to cache.
  return type->tp_dictoffset > 0 &&
      PyType_HasFeature(type, Py_TPFLAGS_HEAPTYPE);
}

// Check whether a store to instances of `type` goes straight to the instance
// even though the type has an attribute of the same name, `descr`.  That's the
// case for anything other than a data descriptor, such as a dataclass field
// default.  Like CPython's STORE_ATTR specialization, this requires the
// descriptor's type to be immutable, as a mutable type could gain a __set__
// method without `type` being modified.
static bool isInstanceStore(
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<> descr) {
  BorrowedRef<PyTypeObject> descr_type{Py_TYPE(descr)};
  return PyType_HasFeature(descr_type, Py_TPFLAGS_IMMUTABLETYPE) &&
      descr_type->tp_descr_set == nullptr && canCacheType(type);
}

bool canCacheAttribute(
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<> name,
    uint32_t& keys_version,
    int16_t& split_index) {
  if (type->tp_dictoffset == 0) {
    return true;
  }

  if (!PyType_HasFeature(type, Py_TPFLAGS_HEAPTYPE)) {
    return false;
  }

  PyDictKeysObject* keys = getSplitKeys(type);
  if (keys == nullptr) {
    return false;
  }

  // If the key exists in the shared keys or we don't have a valid keys version
  // then we can't cache the value as we need to check and see if it's been
  // overridden. Shared keys are append-only, so the index of a shadowable key
  // stays valid for as long as the type does.
  Py_ssize_t index = getDictKeysIndex(keys, name);
  if (index != -1) {
    if (index <= std::numeric_limits<int16_t>::max()) {
      split_index = static_cast<int16_t>(index);
    }
    return false;
  }
  if (dictGetKeysVersion(PyInterpreterState_Get(), keys) == 0) {
    return false;
  }
  keys_version = keys->dk_version;
  return true;
}

static BorrowedRef<PyDictObject> getModuleDict(BorrowedRef<> obj) {
  if (PyModule_Check(obj)) {
    BorrowedRef<PyModuleObject> mod{obj};
    return mod->md_dict;
  } else if (Ci_StrictModule_Check(obj)) {
    BorrowedRef<Ci_StrictModuleObject> mod{obj};
    return mod->globals;
  }
  return nullptr;
}

// If we know what a module's getattr is going to do we can cache it.
static bool isCacheableModuleType(PyTypeObject* type) {
  return type->tp_getattro == PyModule_Type.tp_getattro ||
      type->tp_getattro == Ci_GetStrictModuleType()->tp_getattro;
}

#ifdef CINDERX_IC_USE_TARGET_PROMOTION
// The class-receiver kind `obj` qualifies for, or nullopt when it is not a
// class this cache can answer reads for at all.
//
// Both kinds answer out of the class's own MRO, which is only the whole answer
// when the metatype does not get in the way -- lookupTypeAttr's own
// precondition. They split on whether the metatype needs guarding: `type`
// itself is immutable, a metaclass is not. See MetaTypeMutator.
static std::optional<AttributeMutator::Kind> typeAttrKindFor(
    BorrowedRef<> obj) {
  if (!PyType_Check(obj) ||
      !PyUnstable_Type_AssignVersionTag(
          reinterpret_cast<PyTypeObject*>(obj.get()))) {
    return std::nullopt;
  }
  BorrowedRef<PyTypeObject> metatype{Py_TYPE(obj)};
  if (metatype == &PyType_Type) {
    return AttributeMutator::Kind::kType;
  }
  // A metatype that intercepts the read -- its own __getattribute__, or the
  // __getattr__ hook cinderx installs in its place -- builds an answer out of
  // more than the class's MRO, which this cache cannot replicate.
  if (metatype->tp_getattro != PyType_Type.tp_getattro) {
    return std::nullopt;
  }
  return AttributeMutator::Kind::kMetaType;
}

// Sets the mutator to handle types
static void setTypeAttrEntry(
    AttributeMutator& mut,
    BorrowedRef<PyTypeObject> cls,
    AttributeMutator::Kind kind) {
  // The receiver goes in type_, not Py_TYPE(receiver) -- see TypeMutator. That
  // makes the ordinary type watcher do the invalidating: typeChanged matches on
  // entry.type(), which is now this class.
  if (kind == AttributeMutator::Kind::kMetaType) {
    mut.setMetaTypeAttr(cls);
  } else {
    mut.setTypeAttr(cls);
  }
}
#endif

AttributeMutator*
AttributeCache::fill(BorrowedRef<> obj, BorrowedRef<> name, bool is_set) {
  AttributeMutator* mut = findEmptyEntry();
  if (mut == nullptr) {
    return nullptr;
  }

  BorrowedRef<PyTypeObject> type{Py_TYPE(obj)};
  if (!Ci_Type_HasValidVersionTag(type)) {
    // The type must have a valid version tag in order for us to be able to
    // invalidate the cache when the type is modified. See the comment at
    // the top of `PyType_Modified` for more details.
    return nullptr;
  }

#ifdef CINDERX_IC_USE_TARGET_PROMOTION
  // Modules have to be claimed before the tp_getattro test below, which is
  // exactly what rejects them today: module_getattro is not
  // PyObject_GenericGetAttr, so a module read currently falls all the way
  // through to PyObject_GetAttr on every access.
  //
  // Only for loads. A store to a module attribute is an ordinary dict store
  // with nothing worth caching, and kModule has no setAttr body.
  BorrowedRef<PyDictObject> module_dict = getModuleDict(obj);
  if (!is_set && module_dict != nullptr && isCacheableModuleType(type)) {
    mut->setModule(type, module_dict);
    // Watch the module's type, not the module: invalidation on dict mutation
    // is the version tag's job, and this keeps the entry consistent with every
    // other kind for typeChanged purposes. PyModule_Type is immutable, so in
    // practice the watcher declines it.
    ac_watcher.watch(type, this);
    return mut;
  }

  // Type objects are rejected by the same test, for the same reason:
  // type_getattro is not PyObject_GenericGetAttr. Claim them here so that
  // `SomeClass.attr` at a site with an unknown receiver gets cached rather than
  // running the full lookup every time. Loads only; neither class-receiver kind
  // has a setAttr body.
  if (!is_set) {
    if (std::optional<AttributeMutator::Kind> kind = typeAttrKindFor(obj)) {
      BorrowedRef<PyTypeObject> cls{obj};
      setTypeAttrEntry(*mut, cls, *kind);
      ac_watcher.watch(cls, this);
      return mut;
    }
  }
#endif

  if ((is_set && type->tp_setattro != PyObject_GenericSetAttr) ||
      (!is_set && type->tp_getattro != PyObject_GenericGetAttr &&
       (type->tp_getattro != Ci_tp_getattr_hook ||
        !hookUsesGenericGetAttr(type)))) {
    // tp_ slot takes precedence. When tp_getattro is the __getattr__ hook,
    // we can only cache if the hook wraps PyObject_GenericGetAttr. For
    // metaclasses, the hook wraps type_getattro which does MRO search,
    // and our IC cannot replicate that.
    return nullptr;
  }

  // Only walk the MRO once we know the type is cacheable. For uncacheable
  // types this lookup would be wasted, and these types never populate the
  // cache so they reach this slow path on every access.
  BorrowedRef<> descr = _PyType_Lookup(type, name);

  if (is_set && descr != nullptr && isInstanceStore(type, descr)) {
    // Cache it like any other instance attribute.  Caching it as a class
    // variable would send it through _PyObject_GetDictPtr(), which
    // materializes the instance dict for objects that otherwise keep their
    // attributes inline.
    descr = nullptr;
  }

  if (descr != nullptr) {
    // Resolve the type's __getattr__ once, for the descriptor kinds to pick the
    // half of themselves that runs the fallback. Loads only: the store side has
    // no __getattr__ to run and no twin to pick, so leaving this null keeps it
    // on the undivided kind. The entry is invalidated whenever the type is
    // modified, so a __getattr__ appearing or going away later cannot leave a
    // live entry on the wrong half.
    BorrowedRef<> getattr = is_set ? nullptr : getGetAttrForCaching(type);
    BorrowedRef<PyTypeObject> descr_type(Py_TYPE(descr));
    if (descr_type->tp_descr_get != nullptr &&
        descr_type->tp_descr_set != nullptr) {
      // Data descriptor
      if (descr_type == &PyMemberDescr_Type) {
        mut->setMemberDescr(type, descr, getattr);
      } else {
        // If someone modifies descr_type (e.g., deletes __set__), it may no
        // longer be a data descriptor. Watch it via the descriptor watcher
        // so the cache is invalidated.
        ac_descr_watcher.watch(descr_type, this);
        mut->setDataDescr(type, descr, getattr);
      }
    } else {
      // Non-data descriptor or class var.
      // We do NOT watch descr_type here: DescrOrClassVarMutator::getAttr
      // dynamically checks tp_descr_set/tp_descr_get at runtime, correctly
      // handling the transition if __set__ is added or removed.
      uint32_t keys_version = 0;
      int16_t split_index = -1;
      canCacheAttribute(type, name, keys_version, split_index);
      mut->setDescrOrClassvar(type, descr, keys_version, split_index, getattr);
    }
    ac_watcher.watch(type, this);
    return mut;
  }

  if (!canCacheType(type)) {
    return nullptr;
  }

  // Instance attribute with no shadowing. Specialize the lookup based on
  // whether or not the type is using split dictionaries.
  PyDictKeysObject* keys = getSplitKeys(type);
  if (PyType_HasFeature(type, Py_TPFLAGS_MANAGED_DICT)) {
    JIT_DCHECK(keys != nullptr, "Managed dict should have a split dict");
    bool inline_values = false;
#if PY_VERSION_HEX >= 0x030E0000
    inline_values = type->tp_flags & Py_TPFLAGS_INLINE_VALUES;
#endif

    Py_ssize_t index = getDictKeysIndex(keys, name);
    if (index == -1) {
      // no index exists, it could have not been set yet, the _shared
      // keys could be full, or we may have a type with __getattr__
      // where the attribute will never show up.
      if (!is_set && type->tp_getattro == Ci_tp_getattr_hook) {
        // unknown attribute and __getattr__ exists, dispatch to it
        BorrowedRef<> getattr_method = getGetAttrForCaching(type);
        if (getattr_method != nullptr) {
          uint32_t keys_version = keys->dk_version;
          if (!isValidKeysVersion(keys_version, obj)) {
            // The instance dict is not the shared dict. Set the keys version
            // to zero and the GetAttrMutator will just check for the
            // lack of the attribute.
            keys_version = 0;
          }
          mut->setGetattr(type, getattr_method, keys_version);
          ac_watcher.watch(type, this);
          return mut;
        }
      }

      if (sharedKeysAreFrozen(keys)) {
        // The attribute can never be added to the shared keys, so fall back
        // to dict access via the managed dict APIs.
        mut->setDict(type);
        ac_watcher.watch(type, this);
        return mut;
      }
      return nullptr;
    }

    // set_split handles __getattr__ fallback too
    mut->setSplit(type, index, keys, inline_values);
  } else {
    // combined handles __getattr__ fallback too
    mut->setCombined(type);
  }
  ac_watcher.watch(type, this);
  return mut;
}

StoreAttrCache::StoreAttrCache() {
  if constexpr (kInlineCachesTargetPromote) {
    // Every cache starts empty, whatever its configured size. It promotes to a
    // Kind-specialized entry point once it has exactly one entry, and demotes
    // to the scan if a second type shows up.
    setTargetAddr(invokeEmpty);
  }
}

int StoreAttrCache::invoke(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    StoreAttrCache* cache) {
  BorrowedRef<PyTypeObject> tp = Py_TYPE(obj);
  for (auto& entry : cache->entries()) {
    if (entry.type() == tp) {
      return AttributeMutator::setAttr(obj, name, value, &entry);
    }
  }
  return invokeSlowPath(obj, name, value, cache);
}

template <AttributeMutator::Kind K>
int StoreAttrCache::specialized(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    StoreAttrCache* cache) {
  // A not-yet-filled or invalidated entry holds a null type that no live
  // receiver can match, so those cases fail this guard too and get re-derived
  // by the slow path.
  AttributeMutator& entry = cache->entries_[0];
  if (entry.type() != Py_TYPE(obj)) [[unlikely]] {
    return invokeSlowPath(obj, name, value, cache);
  }
  if constexpr (AttributeMutator::kCanDriftInPlace<K>) {
    // This body can rewrite the entry's Kind without touching its type, which
    // the guard above cannot see. Pick the new entry point up now rather than
    // leaving the site pinned to a stale specialization.
    int result = AttributeMutator::setAttrForKind<K>(obj, name, value, &entry);
    if (entry.getKind() != K) [[unlikely]] {
      cache->retarget();
    }
    return result;
  } else {
    return AttributeMutator::setAttrForKind<K>(obj, name, value, &entry);
  }
}

template <unsigned N>
int StoreAttrCache::invokeUnrolled(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    StoreAttrCache* cache) {
  BorrowedRef<PyTypeObject> tp = Py_TYPE(obj);
  // N is a compile-time constant and the entries are packed, so this is a
  // straight-line run of compares with no loop and no size lookup.
  for (unsigned i = 0; i < N; i++) {
    AttributeMutator& entry = cache->entries_[i];
    if (entry.type() == tp) {
      return AttributeMutator::setAttr(obj, name, value, &entry);
    }
  }
  return invokeSlowPath(obj, name, value, cache);
}

int StoreAttrCache::invokeEmpty(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    StoreAttrCache* cache) {
  return invokeSlowPath(obj, name, value, cache);
}

StoreAttrTarget StoreAttrCache::targetForKind(AttributeMutator::Kind kind) {
  using Kind = AttributeMutator::Kind;
  switch (kind) {
#define CINDERX_STORE_TARGET_BODY(KIND) \
  case Kind::KIND:                      \
    return specialized<Kind::KIND>;
#define CINDERX_STORE_TARGET_CASE(KIND, store_ok) \
  CINDERX_ATTR_KIND_STORE_ONLY(store_ok, CINDERX_STORE_TARGET_BODY(KIND))
    CINDERX_FOREACH_ATTR_KIND(CINDERX_STORE_TARGET_CASE)
#undef CINDERX_STORE_TARGET_CASE
#undef CINDERX_STORE_TARGET_BODY
    // These kinds are load-only, so a store cache should never ask for one.
    case Kind::kGetAttr:
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
    case Kind::kDataDescrGetAttr:
    case Kind::kMemberDescrGetAttr:
    case Kind::kDescrOrClassVarGetAttr:
    case Kind::kModule:
    case Kind::kType:
    case Kind::kMetaType:
#endif
    case Kind::kMaxValue:
      break;
  }
  JIT_ABORT(
      "Cannot specialize a store attr cache for kind {}",
      static_cast<int>(kind));
}

StoreAttrTarget* StoreAttrCache::targetAddr() {
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
  return &target_.store;
#else
  JIT_THROW("targetAddr: not supported");
#endif
}

void StoreAttrCache::retarget() {
  if constexpr (kInlineCachesTargetPromote) {
    switch (countEntries()) {
      case 0:
        setTargetAddr(invokeEmpty);
        break;
      case 1:
        setTargetAddr(targetForKind(entries_[0].getKind()));
        break;
      case 2:
        setTargetAddr(invokeUnrolled<2>);
        break;
      case 3:
        setTargetAddr(invokeUnrolled<3>);
        break;
      case 4:
        setTargetAddr(invokeUnrolled<4>);
        break;
      default:
        // Too many types to be worth unrolling; fall back to the general scan.
        setTargetAddr(invoke);
        break;
    }
  }
}

CINDERX_NOINLINE
int StoreAttrCache::invokeSlowPath(
    PyObject* obj,
    PyObject* name,
    PyObject* value,
    StoreAttrCache* cache) {
  int result = PyObject_SetAttr(obj, name, value);
  if (result < 0) {
    JIT_DCHECK(
        PyErr_Occurred(),
        "PyObject_SetAttr failed so there should be a Python error");
    return result;
  }

  if (cache->fill(obj, name, /* is_set */ true)) {
    cache->retarget();
  }
  return result;
}

LoadAttrCache::LoadAttrCache() {
  if constexpr (kInlineCachesTargetPromote) {
    // See the note in StoreAttrCache's constructor.
    setTargetAddr(invokeEmpty);
  }
}

PyObject*
LoadAttrCache::invoke(PyObject* obj, PyObject* name, LoadAttrCache* cache) {
  PyTypeObject* tp = Py_TYPE(obj);
  for (auto& entry : cache->entries()) {
    if (entry.type() == tp) {
      return AttributeMutator::getAttr(obj, name, &entry, cache);
    }
  }
  return invokeSlowPath(obj, name, cache);
}

template <AttributeMutator::Kind K>
PyObject* LoadAttrCache::specialized(
    PyObject* obj,
    PyObject* name,
    LoadAttrCache* cache) {
  // See the notes in StoreAttrCache::specialized.
  AttributeMutator& entry = cache->entries_[0];
  if (entry.type() == Py_TYPE(obj)) [[likely]] {
    PyObject* result =
        AttributeMutator::getAttrForKind<K>(obj, name, &entry, cache);
    if constexpr (AttributeMutator::kCanDriftInPlace<K>) {
      if (entry.getKind() != K) [[unlikely]] {
        cache->retarget(&entry);
      }
    }
    return result;
  }

  return invokeSlowPath(obj, name, cache);
}

template <unsigned N>
PyObject* LoadAttrCache::invokeUnrolled(
    PyObject* obj,
    PyObject* name,
    LoadAttrCache* cache) {
  // See StoreAttrCache::invokeUnrolled.
  PyTypeObject* tp = Py_TYPE(obj);
  for (unsigned i = 0; i < N; i++) {
    AttributeMutator& entry = cache->entries_[i];
    if (entry.type() == tp) {
      return AttributeMutator::getAttr(obj, name, &entry, cache);
    }
  }
  return invokeSlowPath(obj, name, cache);
}

PyObject* LoadAttrCache::invokeEmpty(
    PyObject* obj,
    PyObject* name,
    LoadAttrCache* cache) {
  return invokeSlowPath(obj, name, cache);
}

LoadAttrTarget LoadAttrCache::targetForKind(AttributeMutator::Kind kind) {
  using Kind = AttributeMutator::Kind;
  switch (kind) {
#define CINDERX_LOAD_TARGET_CASE(KIND, store_ok) \
  case Kind::KIND:                               \
    return specialized<Kind::KIND>;
    CINDERX_FOREACH_ATTR_KIND(CINDERX_LOAD_TARGET_CASE)
#undef CINDERX_LOAD_TARGET_CASE
    case Kind::kMaxValue:
      break;
  }
  JIT_ABORT(
      "Cannot specialize a load attr cache for kind {}",
      static_cast<int>(kind));
}

// Address of the dispatch slot, for codegen to load and call through.
LoadAttrTarget* LoadAttrCache::targetAddr() {
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
  return &target_.load;
#else
  JIT_THROW("targetAddr: not supported");
#endif
}

void LoadAttrCache::retarget([[maybe_unused]] AttributeMutator* mut) {
  if constexpr (kInlineCachesTargetPromote) {
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
    switch (mut->getKind()) {
      case AttributeMutator::Kind::kModule:
        // Module attributes are exceedingly monomorphic so we
        // specialize to only support modules and everything else
        // will fallback to PyObject_GetAttr.
        monomorphise(AttributeMutator::Kind::kModule);
        setTargetAddr(invokeModule);
        return;
      case AttributeMutator::Kind::kType:
      case AttributeMutator::Kind::kMetaType:
        // Same story for class attributes, and here monomorphising is not just
        // a bet on the receiver: a class-receiver entry is keyed on the class
        // rather than on Py_TYPE(class), so it can only be read by a scan that
        // knows to match it that way. The two kinds share a slow path and
        // survive each other's monomorphisation. See TypeMutator.
        monomorphise(mut->getKind());
        setTypeTarget();
        return;
      default:
        break;
    }
#endif
    switch (countEntries()) {
      case 0:
        setTargetAddr(invokeEmpty);
        break;
      case 1:
        setTargetAddr(targetForKind(entries_[0].getKind()));
        break;
      case 2:
        setTargetAddr(invokeUnrolled<2>);
        break;
      case 3:
        setTargetAddr(invokeUnrolled<3>);
        break;
      case 4:
        setTargetAddr(invokeUnrolled<4>);
        break;
      default:
        // See the note in StoreAttrCache::retarget.
        setTargetAddr(invoke);
        break;
    }
  }
}

CINDERX_NOINLINE
PyObject* LoadAttrCache::invokeSlowPath(
    PyObject* obj,
    PyObject* name,
    LoadAttrCache* cache) {
  auto result = Ref<>::steal(PyObject_GetAttr(obj, name));
  if (result == nullptr) {
    JIT_DCHECK(
        PyErr_Occurred(),
        "PyObject_GetAttr failed so there should be a Python error");
    return nullptr;
  }

  if (AttributeMutator* mut = cache->fill(obj, name, /* is_set */ false)) {
    cache->retarget(mut);
  }

  return result.release();
}

LoadTypeAttrCache::LoadTypeAttrCache() {
  reset();
}

LoadTypeAttrCache::~LoadTypeAttrCache() {
  ltac_watcher.unwatch(type_, this);
}

PyObject* LoadTypeAttrCache::invoke(
    LoadTypeAttrCache* cache,
    PyObject* obj,
    PyObject* name) {
  // The fast path is handled by direct memory access via valueAddr().
  return cache->invokeSlowPath(obj, name);
}

PyTypeObject** LoadTypeAttrCache::typeAddr() {
  return &type_;
}

PyObject** LoadTypeAttrCache::valueAddr() {
  return &value_;
}

// Replicate type_getattro for a type receiver, reporting whether the result may
// be cached against the type.
//
// `cacheable` is false for every path whose answer depends on something other
// than (type, name) -- a descriptor that has to run, or a fallback to the
// metatype -- as well as for the error paths. A false with a non-null value
// still means the value is correct to return, just not to store.
//
// NB: This function needs to be kept in sync with PyType_Type.tp_getattro.
static std::pair<Ref<>, bool> lookupTypeAttr(
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  BorrowedRef<PyTypeObject> metatype{Py_TYPE(obj)};
  if (metatype->tp_getattro != PyType_Type.tp_getattro) {
    return {Ref<>::steal(PyObject_GetAttr(obj, name)), false};
  }

  BorrowedRef<PyTypeObject> type{obj};
  if (PyType_Ready(type) < 0) {
    return {nullptr, false};
  }

  descrgetfunc meta_get = nullptr;
  auto meta_attribute = Ref<>::create(_PyType_Lookup(metatype, name));
  // A metatype attribute of a mutable type can become a data descriptor, which
  // would shadow the type's own attribute, without either type changing.
  bool meta_attribute_type_is_mutable = meta_attribute != nullptr &&
      !PyType_HasFeature(Py_TYPE(meta_attribute), Py_TPFLAGS_IMMUTABLETYPE);
  if (meta_attribute != nullptr) {
    meta_get = Py_TYPE(meta_attribute)->tp_descr_get;
    if (meta_get != nullptr && PyDescr_IsData(meta_attribute)) {
      // Data descriptors implement tp_descr_set to intercept writes. Assume the
      // attribute is not overridden in type's tp_dict (and bases): call the
      // descriptor now.
      return {Ref<>::steal(meta_get(meta_attribute, type, metatype)), false};
    }
  }

  // No data descriptor found on metatype. Look in tp_dict of this type and its
  // bases.
  auto attribute = Ref<>::create(_PyType_Lookup(type, name));
  if (attribute != nullptr) {
    // Implement descriptor functionality, if any.
    descrgetfunc local_get = Py_TYPE(attribute)->tp_descr_get;

    meta_attribute.reset();

    bool is_cachable = local_get == nullptr;
    if (PyFunction_Check(attribute)) {
      // Loading a function from a type returns the type
      is_cachable = true;
    } else if (Py_TYPE(attribute) == &PyStaticMethod_Type) {
      // static method returns the underlying object
      attribute = Ref<>::create(Ci_PyStaticMethod_GetFunc(attribute));
      is_cachable = true;
    }
    if (!is_cachable) {
      // nullptr 2nd argument indicates the descriptor was found on the target
      // object itself (or a base).
      return {Ref<>::steal(local_get(attribute, nullptr, type)), false};
    }

    return {std::move(attribute), !meta_attribute_type_is_mutable};
  }

  // No attribute found in local __dict__ (or bases): use the descriptor from
  // the metatype, if any.
  if (meta_get != nullptr) {
    return {Ref<>::steal(meta_get(meta_attribute, type, metatype)), false};
  }

  // If an ordinary attribute was found on the metatype, return it now.
  if (meta_attribute != nullptr) {
    return {std::move(meta_attribute), false};
  }

  // Give up.
  raise_attribute_error(obj, name);
  return {nullptr, false};
}

PyObject* LoadTypeAttrCache::invokeSlowPath(
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  auto [value, cacheable] = lookupTypeAttr(obj, name);
  if (value != nullptr && cacheable) {
    fill(BorrowedRef<PyTypeObject>{obj}, value);
  }
  return value.release();
}

void LoadTypeAttrCache::typeChanged(
    [[maybe_unused]] BorrowedRef<PyTypeObject> arg) {
  JIT_DCHECK(arg == type_, "Type watcher notified the wrong LoadTypeAttrCache");
  reset();
}

void LoadTypeAttrCache::fill(
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<> value) {
  if (!Ci_Type_HasValidVersionTag(type)) {
    // The type must have a valid version tag in order for us to be able to
    // invalidate the cache when the type is modified. See the comment at
    // the top of `PyType_Modified` for more details.
    return;
  }

  ltac_watcher.unwatch(type_, this);
  type_ = type;
  value_ = value;
  ltac_watcher.watch(type_, this);
}

void LoadTypeAttrCache::reset() {
  // We need to return a PyTypeObject* even in the empty case so that subsequent
  // refcounting operations work correctly.
  type_ = &s_empty_type_attr_cache;
  value_ = nullptr;
}

std::string_view kCacheMissReasons[] = {
#define NAME_REASON(reason) #reason,
    FOREACH_CACHE_MISS_REASON(NAME_REASON)
#undef NAME_REASON
};

std::string_view cacheMissReason(CacheMissReason reason) {
  return kCacheMissReasons[static_cast<size_t>(reason)];
}

static_assert(
    sizeof(LoadMethodCache) == 104,
    "LoadMethodCache must stay compact");

LoadMethodCache::~LoadMethodCache() {
  for (auto& entry : entries_) {
    if (entry.type != nullptr && !loadMethodTypeIsReceiver(entry.type)) {
      lm_watcher.unwatch(entry.type, this);
      entry.type.reset();
      entry.value = 0;
    }
  }
}

LoadMethodResult LoadMethodCache::lookupHelper(
    LoadMethodCache* cache,
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  return cache->lookup(obj, name);
}

PyObject* GetAttrMutator::getAttr(
    PyObject* obj,
    PyObject* name,
    GetAttrMutator* getattr,
    AttributeCache* cache) {
  // Make sure the attribute we're cached against isn't overridden. We can
  // either have cached against a dictionary which doesn't have split keys
  // (keys_version == 0) or a dictionary with split keys w/ a valid version
  // which doesn't include the key.
  BorrowedRef<> getattr_method = getattr->getattr_method;
  uint32_t keys_version = getattr->keys_version;

  if (keys_version == 0) {
    // dictionary w/o split keys, see if the value has been overridden, if not
    // call __getattr__.
#if PY_VERSION_HEX >= 0x030E0000
    auto dict = get_dict(obj, MANAGED_DICT_OFFSET);
    if (dict == nullptr) {
      return callGetAttr(getattr_method, obj, name);
    }
    Py_INCREF(dict);
    PyObject* res =
        PyDict_GetItem(reinterpret_cast<PyObject*>(dict.get()), name);
    Py_XINCREF(res);
    Py_DECREF(dict);
    if (res != nullptr) {
      return res;
    }
    return callGetAttr(getattr_method, obj, name);
#else
    // On 3.12 the managed-dict slot may hold a tagged inline-values pointer
    // rather than a real dict. We must check for inline values *before*
    // treating the slot as a PyObject*, otherwise get_dict() would incref a
    // tagged (misaligned) pointer and corrupt the heap.
    PyDictOrValues dorv = *_PyObject_DictOrValuesPointer(obj);
    if (!_PyDictOrValues_IsValues(dorv)) {
      BorrowedRef<PyDictObject> dict =
          reinterpret_cast<PyDictObject*>(_PyDictOrValues_GetDict(dorv));
      if (dict == nullptr) {
        return callGetAttr(getattr_method, obj, name);
      }
      Ref<PyDictObject> dict_ref = Ref<PyDictObject>::create(dict);
      PyObject* res =
          PyDict_GetItem(reinterpret_cast<PyObject*>(dict.get()), name);
      if (res != nullptr) {
        return Py_NewRef(res);
      }
      return callGetAttr(getattr_method, obj, name);
    }
    // we have inline values, try and reset again.
#endif
  } else if (isValidKeysVersion(keys_version, obj)) {
    return callGetAttr(getattr_method, obj, name);
  }

  // We leave a hole in the caches here but it's fine, we'll stick with
  // our existing cache type until we re-fill
  cache->resetEntry(*AttributeMutator::from(getattr));
  return PyObject_GetAttr(obj, name);
}

LoadMethodResult LoadMethodCache::lookup(
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  BorrowedRef<PyTypeObject> tp = Py_TYPE(obj);

  if (tp == &PyType_Type) {
    BorrowedRef<PyTypeObject> type{obj};
    BorrowedRef<PyTypeObject> key = tagLoadMethodTypeReceiver(type);
    for (const Entry& entry : entries_) {
      if (entry.type == key && entry.keys_version == type->tp_version_tag) {
        BorrowedRef<> value = loadMethodCachedValue(entry);
        if (value == nullptr) {
          return lookupTypeReceiverSlowPath(type, name);
        }
        if (entry.flags & Entry::kIsClassMethod) {
          return {Py_NewRef(value), Py_NewRef(obj)};
        }
        return {Py_None, Py_NewRef(value)};
      }
    }
    return lookupTypeReceiverSlowPath(type, name);
  }

  for (auto& entry : entries_) {
    if (entry.type == tp) {
      if (!isValidKeysVersion(entry.keys_version, obj)) {
        continue;
      }

      uintptr_t value = entry.value;
      if (!loadMethodValueIsUnbound(value)) {
        // Bound method (common case): the low bit is clear, so the value is an
        // untagged PyObject* which is a method-like object.
        return {Py_NewRef(reinterpret_cast<PyObject*>(value)), Py_NewRef(obj)};
      } else if (entry.flags & Entry::kIsPythonDescriptor) {
        BorrowedRef<> callable = loadMethodCachedValue(entry);
        if (callable == nullptr) {
          return lookupSlowPath(obj, name);
        }
        if (entry.flags & Entry::kIsClassMethod) {
          return {Py_NewRef(callable), Py_NewRef(tp.getObj())};
        }
        return {Py_None, Py_NewRef(callable)};
      } else if (entry.flags & Entry::kIsClassMethod) {
        // Class method: the (tagged) value is the underlying callable. Bind it
        // to the receiver's type rather than the receiver itself.
        return {
            Py_NewRef(loadMethodValuePtr(value)),
            Py_NewRef(reinterpret_cast<PyObject*>(tp.get()))};
      } else if (entry.split_index != -1) {
        // An attribute absent from the type that instances store in their
        // dict. If this instance doesn't have it, fall through to the getattr
        // sentinel handling below.
        if (Ref<> attr = getInstanceAttr(obj, name, 0, entry.split_index)) {
          return {Py_None, attr.release()};
        }
      } else if (value != kLoadMethodGetAttrSentinel) {
        // Tagged pointer that's not a staticmethod (handled in the python
        // descriptor case), so a class variable.
        return {Py_None, Py_NewRef(loadMethodValuePtr(value))};
      }

      // getattr/getattribute sentinel (value == kLoadMethodGetAttrSentinel).
      // Two kinds of types cache the sentinel (see lookupSlowPath); the cache
      // is invalidated if the type changes:
      //
      //  * A type whose __getattr__ hook wraps the generic getattr we
      //    replicate: the attribute is genuinely absent, so we skip straight
      //    to __getattr__ via getAttrFallback().
      //
      //  * A type with a lookup we can't replicate (custom __getattribute__,
      //    or a metaclass instance using type_getattro): we don't know the
      //    result, so dispatch through the type's own lookup.
      //
      // Either kind may have instance dicts without split keys, in which case
      // the instance dict is checked first.
      if (entry.flags & Entry::kNonSplitKeys) {
        if (Ref<> attr = getUnmanagedDictAttr(obj, name)) {
          return {Py_None, attr.release()};
        }
        if (PyErr_Occurred()) {
          return {nullptr, nullptr};
        }
      }
      PyObject* result = (entry.flags & Entry::kHasGetAttrHook)
          ? getAttrFallback(obj, name)
          : PyObject_GetAttr(obj, name);
      if (result == nullptr) {
        return {nullptr, nullptr};
      }
      return {Py_None, result};
    }
  }

  return lookupSlowPath(obj, name);
}

void LoadMethodCache::typeChanged(PyTypeObject* type) {
  for (auto& entry : entries_) {
    if (entry.type == type) {
      entry.type.reset();
      entry.value = 0;
    }
  }
}

std::vector<LoadMethodCache::ProfiledEntry> LoadMethodCache::profiledEntries()
    const {
  std::vector<ProfiledEntry> result;
  bool saw_type_receiver = false;
  for (const Entry& entry : entries_) {
    if (entry.type == nullptr) {
      continue;
    }
    if (loadMethodTypeIsReceiver(entry.type)) {
      saw_type_receiver = true;
      continue;
    }
    result.push_back(
        {.type = entry.type.get(),
         .is_bound_method = !loadMethodValueIsUnbound(entry.value) &&
             !(entry.flags & Entry::kIsClassMethod),
         .is_type_receiver = false});
  }
  if (saw_type_receiver) {
    result.push_back(
        {.type = &PyType_Type,
         .is_bound_method = false,
         .is_type_receiver = true});
  }
  return result;
}

void LoadMethodCache::initCacheStats(
    const char* filename,
    const char* method_name) {
  cache_stats_ = std::make_unique<CacheStats>();
  cache_stats_->filename = filename;
  cache_stats_->method_name = method_name;
}

void LoadMethodCache::clearCacheStats() {
  cache_stats_->misses.clear();
}

const CacheStats* LoadMethodCache::cacheStats() {
  return cache_stats_.get();
}

// Flags for a getattr sentinel entry for an attribute the type doesn't define,
// on a type whose lookup checks the instance dict first.
static uint8_t getAttrSentinelFlags(bool has_getattr_hook) {
  uint8_t flags = LoadMethodCache::Entry::kNonSplitKeys;
  if (has_getattr_hook) {
    flags |= LoadMethodCache::Entry::kHasGetAttrHook;
  }
  return flags;
}

CINDERX_NOINLINE
LoadMethodResult LoadMethodCache::lookupSlowPath(
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  PyTypeObject* tp = Py_TYPE(obj);
  PyObject* descr;
  descrgetfunc f = nullptr;
  bool is_method = false;
  bool is_static_method = false;
  bool is_class_method = false;

  // A type with a __getattr__ hook is cacheable as long as the hook wraps the
  // generic getattr we replicate below: the type-dict lookup is authoritative,
  // and a genuine miss is forwarded to __getattr__ (and cached as the
  // sentinel).
  bool has_getattr_hook =
      tp->tp_getattro == Ci_tp_getattr_hook && hookUsesGenericGetAttr(tp);

  if (tp->tp_getattro != PyObject_GenericGetAttr && !has_getattr_hook) {
    // The type has a custom lookup we can't replicate (a custom
    // __getattribute__, or a metaclass instance whose __getattribute__ is
    // type_getattro). Cache the getattr sentinel so future lookups hit the
    // cache and dispatch straight through the type's own lookup (see lookup()),
    // then service this miss now. Module's lookup checks the instance dict
    // first like the generic one, so its instance dict can be checked too.
    uint8_t flags = 0;
    if (usesModuleGetAttribute(tp) && _PyType_Lookup(tp, name) == nullptr) {
      flags |= Entry::kNonSplitKeys;
    }
    fill(tp, nullptr, name, flags);
    PyObject* res = PyObject_GetAttr(obj, name);
    if (res != nullptr) {
      maybeCollectCacheStats(
          cache_stats_, tp, name, CacheMissReason::kWrongTpGetAttro);
      return {Py_None, res};
    }
    return {nullptr, nullptr};
  } else if (_PyType_GetDict(tp) == nullptr && PyType_Ready(tp) < 0) {
    return {nullptr, nullptr};
  }

  descr = _PyType_Lookup(tp, name);
  if (descr != nullptr) {
    Py_INCREF(descr);
    if (PyFunction_Check(descr) || Py_TYPE(descr) == &PyMethodDescr_Type ||
        PyType_HasFeature(Py_TYPE(descr), Py_TPFLAGS_METHOD_DESCRIPTOR)) {
      is_method = true;
    } else if (Py_TYPE(descr) == &PyStaticMethod_Type) {
      // A staticmethod is a non-data descriptor; it can still be shadowed by an
      // instance attribute, so defer caching until after the instance dict
      // check below.
      is_static_method = !kFreeThreadedBuild;
      f = descr->ob_type->tp_descr_get;
    } else if (
        Py_TYPE(descr) == &PyClassMethod_Type ||
        Py_TYPE(descr) == &PyClassMethodDescr_Type) {
      // A class method (Python-level classmethod or C-level
      // classmethod_descriptor). Both are non-data descriptors that can be
      // shadowed by an instance attribute, so defer caching until after the
      // instance dict check below. `f` is set so we can still dispatch through
      // the descriptor if it turns out not to be cacheable.
      is_class_method =
          !kFreeThreadedBuild || Py_TYPE(descr) == &PyClassMethodDescr_Type;
      f = descr->ob_type->tp_descr_get;
    } else {
      f = descr->ob_type->tp_descr_get;
      if (f != nullptr && PyDescr_IsData(descr)) {
        maybeCollectCacheStats(
            cache_stats_, tp, name, CacheMissReason::kPyDescrIsData);
        PyObject* result = f(descr, obj, (PyObject*)obj->ob_type);
        Py_DECREF(descr);
        if (result == nullptr) {
          // Replicate slot_tp_getattr_hook semantics: an AttributeError
          // raised by the descriptor's __get__ (e.g. an unset slot) falls
          // back to __getattr__ rather than propagating.
          result = tryGetAttrFallback(tp, nullptr, obj, name);
          if (result == nullptr) {
            return {nullptr, nullptr};
          }
        }
        return {Py_None, result};
      }
    }
  }

  if (Ref<> attr = getInstanceAttr(obj, name, 0, -1)) {
    if (descr == nullptr) {
      fill(
          tp,
          nullptr,
          name,
          getAttrSentinelFlags(has_getattr_hook),
          /*is_bound_method=*/false,
          /*is_instance_attr=*/true);
    } else {
      maybeCollectCacheStats(
          cache_stats_, tp, name, CacheMissReason::kUncategorized);
      Py_DECREF(descr);
    }
    return {Py_None, attr.release()};
  }

  if (is_method) {
    fill(tp, descr, name);
    Py_INCREF(obj);
    return {descr, obj};
  }

  if (is_static_method) {
    BorrowedRef<> callable = Ci_PyStaticMethod_GetFunc(descr);
    if (callable != nullptr) {
      fill(
          tp,
          descr,
          name,
          Entry::kIsPythonDescriptor,
          /*is_bound_method=*/false);
      LoadMethodResult result = {Py_None, Py_NewRef(callable)};
      Py_DECREF(descr);
      return result;
    }
  }

  if (is_class_method) {
    BorrowedRef<> callable = classMethodCacheableCallable(descr);
    if (callable != nullptr) {
      fill(
          tp,
          descr,
          name,
          Entry::kIsClassMethod |
              (Py_TYPE(descr) == &PyClassMethod_Type
                   ? Entry::kIsPythonDescriptor
                   : 0),
          /*is_bound_method=*/false);
      LoadMethodResult result = {
          Py_NewRef(callable), Py_NewRef(reinterpret_cast<PyObject*>(tp))};
      Py_DECREF(descr);
      return result;
    }
  }

  if (f != nullptr) {
    maybeCollectCacheStats(
        cache_stats_, tp, name, CacheMissReason::kUncategorized);
    PyObject* result = f(descr, obj, (PyObject*)Py_TYPE(obj));
    Py_DECREF(descr);
    if (result == nullptr) {
      // As above: route an AttributeError from __get__ to __getattr__.
      result = tryGetAttrFallback(tp, nullptr, obj, name);
      if (result == nullptr) {
        return {nullptr, nullptr};
      }
    }
    return {Py_None, result};
  }

  if (descr != nullptr) {
    // A class variable / non-descriptor attribute found on the type dict and
    // not shadowed by an instance attribute. Cache it and return it as a plain
    // attribute (not bound to the receiver).
    fill(tp, descr, name, /*flags=*/0, /*is_bound_method=*/false);
    return {Py_None, descr};
  }

  // The attribute is absent from both the type dict and the instance dict. If
  // the type has a __getattr__ hook, cache the getattr sentinel so future
  // lookups hit the cache and dispatch to __getattr__ directly (see lookup()),
  // then service this miss through __getattr__ now.
  if (has_getattr_hook) {
    fill(tp, nullptr, name, getAttrSentinelFlags(/*has_getattr_hook=*/true));
    PyObject* result = getAttrFallback(obj, name);
    if (result == nullptr) {
      return {nullptr, nullptr};
    }
    return {Py_None, result};
  }

  raise_attribute_error(obj, name);
  return {nullptr, nullptr};
}

namespace {

// Returns the value of `type.name` when type_getattro() would produce it
// purely from the dicts along type's MRO, so the type's version tag guards it,
// and nullptr otherwise. Only valid for a type whose metaclass is exactly
// `type`. Python staticmethod/classmethod descriptors are returned intact;
// their mutable wrapped callable is resolved by loadMethodCachedValue().
BorrowedRef<> cacheableTypeReceiverAttr(
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<> name,
    bool& is_class_method,
    bool& is_python_descriptor) {
  if (!PyType_HasFeature(type, Py_TPFLAGS_READY)) {
    return nullptr;
  }
  // A data descriptor on the metaclass takes precedence over the type's own
  // attributes. `type` is immutable, so which names those are never changes.
  BorrowedRef<> meta_attr = _PyType_Lookup(&PyType_Type, name);
  if (meta_attr != nullptr && Py_TYPE(meta_attr)->tp_descr_get != nullptr &&
      PyDescr_IsData(meta_attr)) {
    return nullptr;
  }

  BorrowedRef<> attr = _PyType_Lookup(type, name);
  if (attr == nullptr) {
    return nullptr;
  }
  BorrowedRef<PyTypeObject> attr_type = Py_TYPE(attr);
  if (attr_type == &PyFunction_Type || attr_type == &PyMethodDescr_Type ||
      attr_type == &PyWrapperDescr_Type) {
    // These return themselves from __get__ when looked up on a type.
    return attr;
  }
  if (attr_type == &PyStaticMethod_Type) {
    is_python_descriptor = true;
    return Ci_PyStaticMethod_GetFunc(attr) != nullptr ? attr : nullptr;
  }
  if (attr_type == &PyClassMethod_Type ||
      attr_type == &PyClassMethodDescr_Type) {
    if (classMethodCacheableCallable(attr) == nullptr) {
      return nullptr;
    }
    is_class_method = true;
    is_python_descriptor = attr_type == &PyClassMethod_Type;
    return attr;
  }
  if (attr_type->tp_descr_get == nullptr &&
      PyType_HasFeature(attr_type, Py_TPFLAGS_IMMUTABLETYPE)) {
    // A plain class attribute whose type can't later grow a __get__.
    return attr;
  }
  return nullptr;
}

} // namespace

CINDERX_NOINLINE
LoadMethodResult LoadMethodCache::lookupTypeReceiverSlowPath(
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<> name) {
  // The entry holds borrowed references that a concurrent modification of the
  // type could free, so it is only used with the GIL.
  if constexpr (!kFreeThreadedBuild) {
    bool is_class_method = false;
    bool is_python_descriptor = false;
    BorrowedRef<> value = cacheableTypeReceiverAttr(
        type, name, is_class_method, is_python_descriptor);
    if (value != nullptr && ensureVersionTag(type)) {
      BorrowedRef<PyTypeObject> key = tagLoadMethodTypeReceiver(type);
      Entry* target = nullptr;
      Entry* replacement = nullptr;
      for (Entry& entry : entries_) {
        if (entry.type == key) {
          target = &entry;
          break;
        }
        if (target == nullptr && entry.type == nullptr) {
          target = &entry;
        }
        if (replacement == nullptr && loadMethodTypeIsReceiver(entry.type)) {
          replacement = &entry;
        }
      }
      // Full mixed sites keep their instance entries; class entries may be
      // replaced without inspecting a possibly dead receiver.
      if (target == nullptr) {
        target = replacement;
      }
      const Entry new_entry{
          .type = key,
          .value = tagLoadMethodValue(value, /*is_bound_method=*/false),
          .keys_version = type->tp_version_tag,
          .flags = static_cast<uint8_t>(
              (is_class_method ? Entry::kIsClassMethod : 0) |
              (is_python_descriptor ? Entry::kIsPythonDescriptor : 0))};
      if (target != nullptr) {
        *target = new_entry;
      }
      BorrowedRef<> callable = loadMethodCachedValue(new_entry);
      if (is_class_method) {
        return {Py_NewRef(callable), Py_NewRef(type.getObj())};
      }
      return {Py_None, Py_NewRef(callable)};
    }
  }

  maybeCollectCacheStats(
      cache_stats_, &PyType_Type, name, CacheMissReason::kWrongTpGetAttro);
  PyObject* result = PyObject_GetAttr(type, name);
  if (result == nullptr) {
    return {nullptr, nullptr};
  }
  return {Py_None, result};
}

void LoadMethodCache::fill(
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<> value,
    BorrowedRef<> name,
    uint8_t flags,
    bool is_bound_method,
    bool is_instance_attr) {
  // The type must have a valid version tag in order for us to be able to
  // invalidate the cache when the type is modified. See the comment at the top
  // of `PyType_Modified` for more details.  Assigning rather than only testing
  // matters from 3.14 on, where the tag is handed out lazily and a type that
  // has only ever been used through this cache never gets one.
  if (!ensureVersionTag(type)) {
    return;
  }

  // `value` may be NULL here, which is encoded as the getattr sentinel (value
  // == kLoadMethodGetAttrSentinel) meaning "the attribute is absent from the
  // type" (see tagLoadMethodValue). This happens for types with a __getattr__
  // hook or an unreplicable lookup (see lookupSlowPath); lookup() turns such a
  // hit into a __getattr__ / __getattribute__ dispatch. An instance attribute
  // is cached the same way along with its index in the shared keys, which
  // lookup() checks first.
  //
  // kNonSplitKeys in `flags` means the caller allows the entry to check the
  // instance dict, for a type with no split keys to rule the attribute out.
  Entry* target = nullptr;
  Entry* replacement = nullptr;
  for (Entry& entry : entries_) {
    if (entry.type == nullptr) {
      target = &entry;
      break;
    }
    if (replacement == nullptr && loadMethodTypeIsReceiver(entry.type)) {
      replacement = &entry;
    }
  }
  if (target == nullptr) {
    target = replacement;
  }
  if (target == nullptr) {
    return;
  }
  uint32_t keys_version = 0;
  int16_t split_index = -1;
  bool can_cache = canCacheAttribute(type, name, keys_version, split_index);
  uint8_t entry_flags = flags & ~Entry::kNonSplitKeys;
  if (is_instance_attr && split_index != -1 &&
      split_index <= std::numeric_limits<int8_t>::max()) {
    // lookup() reads the attribute from the instance at split_index.
  } else if (can_cache) {
    split_index = -1;
  } else if (
      (flags & Entry::kNonSplitKeys) && split_index == -1 &&
      !PyType_HasFeature(type, Py_TPFLAGS_MANAGED_DICT)) {
    entry_flags |= Entry::kNonSplitKeys;
  } else {
    return;
  }

  lm_watcher.watch(type, this);
  target->type = type;
  target->value = tagLoadMethodValue(value, is_bound_method);
  target->keys_version = keys_version;
  target->flags = entry_flags;
  target->split_index = static_cast<int8_t>(split_index);
}

LoadTypeMethodCache::~LoadTypeMethodCache() {
  if (type_ != nullptr) {
    ltm_watcher.unwatch(type_, this);
  }
}

LoadMethodResult LoadTypeMethodCache::lookupHelper(
    LoadTypeMethodCache* cache,
    PyTypeObject* obj,
    PyObject* name) {
  return cache->lookup(obj, name);
}

LoadMethodResult LoadTypeMethodCache::getValueHelper(
    LoadTypeMethodCache* cache,
    PyObject* obj) {
  PyObject* result = cache->value_;
  Py_INCREF(result);
  if (cache->is_unbound_meth_) {
    Py_INCREF(obj);
    return {result, obj};
  }
  return {Py_None, result};
}

// This needs to be kept in sync with PyType_Type.tp_getattro.
LoadMethodResult LoadTypeMethodCache::lookup(
    BorrowedRef<PyTypeObject> obj,
    BorrowedRef<> name) {
  PyTypeObject* metatype = Py_TYPE(obj);
  if (metatype->tp_getattro != PyType_Type.tp_getattro) {
    maybeCollectCacheStats(
        cache_stats_, metatype, name, CacheMissReason::kWrongTpGetAttro);
    PyObject* res = PyObject_GetAttr(obj, name);
    return {Py_None, res};
  }
  if (_PyType_GetDict(obj) == nullptr) {
    if (PyType_Ready(obj) < 0) {
      return {nullptr, nullptr};
    }
  }

  descrgetfunc meta_get = nullptr;
  PyObject* meta_attribute = _PyType_Lookup(metatype, name);
  if (meta_attribute != nullptr) {
    Py_INCREF(meta_attribute);
    meta_get = Py_TYPE(meta_attribute)->tp_descr_get;

    if (meta_get != nullptr && PyDescr_IsData(meta_attribute)) {
      /* Data descriptors implement tp_descr_set to intercept
       * writes. Assume the attribute is not overridden in
       * type's tp_dict (and bases): call the descriptor now.
       */
      maybeCollectCacheStats(
          cache_stats_, metatype, name, CacheMissReason::kPyDescrIsData);
      PyObject* res =
          meta_get(meta_attribute, obj, reinterpret_cast<PyObject*>(metatype));
      Py_DECREF(meta_attribute);
      return {Py_None, res};
    }
  }

  /* No data descriptor found on metatype. Look in tp_dict of this
   * type and its bases */
  PyObject* attribute = _PyType_Lookup(obj, name);
  if (attribute != nullptr) {
    Py_XDECREF(meta_attribute);
    BorrowedRef<PyTypeObject> attribute_type = Py_TYPE(attribute);
    // An uninitialized classmethod or staticmethod has no callable; its
    // tp_descr_get below raises.
    BorrowedRef<> cm_callable = attribute_type == &PyClassMethod_Type
        ? Ci_PyClassMethod_GetFunc(attribute)
        : nullptr;
    if (cm_callable != nullptr) {
      if (Py_TYPE(cm_callable) == &PyFunction_Type) {
        Py_INCREF(obj);
        Py_INCREF(cm_callable);

        // Get the underlying callable from classmethod and return the
        // callable alongside the class object, allowing the runtime to call
        // the method as an unbound method.
        fill(obj, cm_callable, true);
        return {cm_callable, obj};
      } else if (Py_TYPE(cm_callable)->tp_descr_get != nullptr) {
        // cm_callable has custom tp_descr_get that can run arbitrary
        // user code. Do not cache in this instance.
        maybeCollectCacheStats(
            cache_stats_, metatype, name, CacheMissReason::kUncategorized);
        return {
            Py_None, Py_TYPE(cm_callable)->tp_descr_get(cm_callable, obj, obj)};
      } else {
        // It is not safe to cache custom objects decorated with classmethod
        // as they can be modified later
        maybeCollectCacheStats(
            cache_stats_, metatype, name, CacheMissReason::kUncategorized);
        BorrowedRef<> py_meth = PyMethod_New(cm_callable, obj);
        return {Py_None, py_meth};
      }
    }
    BorrowedRef<> sm_callable = attribute_type == &PyStaticMethod_Type
        ? Ci_PyStaticMethod_GetFunc(attribute)
        : nullptr;
    if (sm_callable != nullptr) {
      Py_INCREF(sm_callable);
      fill(obj, sm_callable, false);
      return {Py_None, sm_callable};
    }
    if (PyFunction_Check(attribute)) {
      Py_INCREF(attribute);
      fill(obj, attribute, false);
      return {Py_None, attribute};
    }
    Py_INCREF(attribute);
    /* Implement descriptor functionality, if any */
    descrgetfunc local_get = Py_TYPE(attribute)->tp_descr_get;
    if (local_get != nullptr) {
      /* nullptr 2nd argument indicates the descriptor was
       * found on the target object itself (or a base)  */
      maybeCollectCacheStats(
          cache_stats_, metatype, name, CacheMissReason::kUncategorized);
      PyObject* res = local_get(attribute, nullptr, obj);
      Py_DECREF(attribute);
      return {Py_None, res};
    }
    maybeCollectCacheStats(
        cache_stats_, metatype, name, CacheMissReason::kUncategorized);
    return {Py_None, attribute};
  }

  /* No attribute found in local __dict__ (or bases): use the
   * descriptor from the metatype, if any */
  if (meta_get != nullptr) {
    maybeCollectCacheStats(
        cache_stats_, metatype, name, CacheMissReason::kUncategorized);
    PyObject* res;
    res = meta_get(meta_attribute, obj, reinterpret_cast<PyObject*>(metatype));
    Py_DECREF(meta_attribute);
    return {Py_None, res};
  }

  /* If an ordinary attribute was found on the metatype, return it now */
  if (meta_attribute != nullptr) {
    maybeCollectCacheStats(
        cache_stats_, metatype, name, CacheMissReason::kUncategorized);
    return {Py_None, meta_attribute};
  }

  raise_attribute_error(obj, name);
  return {nullptr, nullptr};
}

PyTypeObject** LoadTypeMethodCache::typeAddr() {
  return &type_;
}

BorrowedRef<> LoadTypeMethodCache::value() {
  return value_;
}

void LoadTypeMethodCache::typeChanged(BorrowedRef<PyTypeObject> /* type */) {
  type_ = nullptr;
  value_.reset();
}

void LoadTypeMethodCache::initCacheStats(
    const char* filename,
    const char* method_name) {
  cache_stats_ = std::make_unique<CacheStats>();
  cache_stats_->filename = filename;
  cache_stats_->method_name = method_name;
}

void LoadTypeMethodCache::clearCacheStats() {
  cache_stats_->misses.clear();
}

const CacheStats* LoadTypeMethodCache::cacheStats() {
  return cache_stats_.get();
}

void LoadTypeMethodCache::fill(
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<> value,
    bool is_unbound_meth) {
  if (!Ci_Type_HasValidVersionTag(type)) {
    // The type must have a valid version tag in order for us to be able to
    // invalidate the cache when the type is modified. See the comment at
    // the top of `PyType_Modified` for more details.
    return;
  }

  ltm_watcher.unwatch(type_, this);
  type_ = type;
  value_ = value;
  is_unbound_meth_ = is_unbound_meth;
  ltm_watcher.watch(type_, this);
}

#if PY_VERSION_HEX >= 0x030E0000
// getModuleDict() for the receivers of LoadModuleAttrCached and
// LoadModuleMethodCached, which are known to be modules or strict modules.
// Both keep their dict right after the object header.
static BorrowedRef<PyDictObject> knownModuleDict(BorrowedRef<> module) {
  static_assert(
      offsetof(PyModuleObject, md_dict) ==
      offsetof(Ci_StrictModuleObject, globals));
  return reinterpret_cast<PyDictObject*>(
      reinterpret_cast<PyModuleObject*>(module.get())->md_dict);
}
#endif

PyObject* LoadModuleAttrCache::lookupHelper(
    LoadModuleAttrCache* cache,
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  return cache->lookup(obj, name);
}

PyObject* LoadModuleAttrCache::lookup(
    BorrowedRef<> object,
    BorrowedRef<> name) {
  // First, check if we can use the cached value. If we can, we will return a
  // new reference to it.
#if PY_VERSION_HEX >= 0x030E0000
  if (module_ == object && cache_ != nullptr &&
      knownModuleDict(object) == dict_) {
    BorrowedRef<> res = *cache_;
    if (res != nullptr) {
      return Py_NewRef(res);
    }
  }
#else
  if (module_ == object && value_ != nullptr) {
    BorrowedRef<PyDictObject> dict = getModuleDict(object);
    if (dict != nullptr && version_ == Ci_DictVersionTag(dict)) {
      return Py_NewRef(value_);
    }
  }
#endif

  // Otherwise, we will fall back to the slow path.
  return lookupSlowPath(object, name);
}

static std::pair<BorrowedRef<PyDictObject>, Ref<>> getModuleDictAndAttribute(
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  BorrowedRef<PyTypeObject> tp = Py_TYPE(obj);
  BorrowedRef<PyDictObject> dict = getModuleDict(obj);

  if (dict != nullptr && isCacheableModuleType(tp) &&
      _PyType_Lookup(tp, name) == nullptr) {
#if PY_VERSION_HEX >= 0x030E0000
    PyObject* value = nullptr;
    // PyDict_GetItemRef matches PyDict_GetItemWithError's miss/error handling
    // while returning a strong reference on hit. There is no need to check its
    // return code here: callers only need value, which is populated on hit and
    // left null on miss or error; errors remain represented by the exception
    // state.
    PyDict_GetItemRef(dict, name, &value);
#if PY_VERSION_HEX >= 0x030F0000
    // A lazy import (PEP 810) in the module dict is only resolved by the
    // module's getattr, which also replaces it in the dict, so leave it to the
    // generic path.
    if (value != nullptr && PyLazyImport_CheckExact(value)) {
      Py_DECREF(value);
      return {nullptr, nullptr};
    }
#endif
    return {dict, Ref<>::steal(value)};
#else
    PyObject* value = PyDict_GetItemWithError(dict, name);
    return {dict, Ref<>::create(value)};
#endif
  }

  return {nullptr, nullptr};
}

CINDERX_NOINLINE
PyObject* LoadModuleAttrCache::lookupSlowPath(
    BorrowedRef<> object,
    BorrowedRef<> name) {
  auto [module_dict, value] = getModuleDictAndAttribute(object, name);

  if (value != nullptr) {
#if PY_VERSION_HEX >= 0x030E0000
    BorrowedRef<PyUnicodeObject> uname{name};
    if (hasOnlyUnicodeKeys(module_dict)) {
      cache_ = cinderx::getModuleState()->cache_manager->getGlobalCache(
          module_dict, module_dict, uname);
      dict_ = module_dict;
    }
#else
    value_ = value.get();
    version_ = Ci_DictVersionTag(module_dict);
#endif
    module_ = object;

    return value.release();
  }

  auto generic = Ref<>::steal(PyObject_GetAttr(object, name));
  return generic == nullptr ? nullptr : generic.release();
}

LoadMethodResult LoadModuleMethodCache::lookupHelper(
    LoadModuleMethodCache* cache,
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  return cache->lookup(obj, name);
}

LoadMethodResult LoadModuleMethodCache::lookup(
    BorrowedRef<> obj,
    BorrowedRef<> name) {
#if PY_VERSION_HEX >= 0x030E0000
  if (module_obj_ == obj && cache_ != nullptr &&
      knownModuleDict(obj) == module_dict_) {
    BorrowedRef<> res = *cache_;
    if (res != nullptr) {
      return {Py_None, Py_NewRef(res)};
    }
  }
#else
  if (module_obj_ == obj && value_ != nullptr) {
    BorrowedRef<PyDictObject> dict = getModuleDict(obj);
    if (dict != nullptr && module_version_ == Ci_DictVersionTag(dict)) {
      return {Py_None, Py_NewRef(value_)};
    }
  }
#endif

  return lookupSlowPath(obj, name);
}

BorrowedRef<> LoadModuleMethodCache::moduleObj() {
  return module_obj_;
}

#if PY_VERSION_HEX < 0x030E0000
BorrowedRef<> LoadModuleMethodCache::value() {
  return value_;
}
#endif

CINDERX_NOINLINE
LoadMethodResult LoadModuleMethodCache::lookupSlowPath(
    BorrowedRef<> obj,
    BorrowedRef<> name) {
  auto [module_dict, res] = getModuleDictAndAttribute(obj, name);

  if (res != nullptr) {
    if (PyFunction_Check(res) || PyCFunction_Check(res) ||
        Py_TYPE(res) == &PyMethodDescr_Type) {
      module_obj_ = obj;
#if PY_VERSION_HEX >= 0x030E0000
      BorrowedRef<PyUnicodeObject> uname{name};
      cache_ = cinderx::getModuleState()->cache_manager->getGlobalCache(
          module_dict, module_dict, uname);
      module_dict_ = module_dict;
#else
      module_version_ = Ci_DictVersionTag(module_dict);
      value_ = res.get();
#endif
    }
    return {Py_None, res.release()};
  }
  auto generic_res = Ref<>::steal(PyObject_GetAttr(obj, name));
  if (generic_res != nullptr) {
    return {Py_None, generic_res.release()};
  }
  return {nullptr, nullptr};
}

#ifdef CINDERX_IC_USE_TARGET_PROMOTION
// Populate (or re-populate) this mutator for `obj`, and return the attribute.
// Split out of getAttr so the hit path stays a straight line.
CINDERX_NOINLINE
static PyObject*
fillModuleMutator(ModuleMutator* mut, PyObject* obj, PyObject* name) {
  auto [module_dict, value] = getModuleDictAndAttribute(obj, name);
  if (value == nullptr) {
    // Not a cacheable module read -- a shadowing type attribute, a subclass
    // with its own tp_getattro, or simply absent. Fall back without touching
    // the cached state, so an existing good entry survives a one-off miss.
    return PyObject_GetAttr(obj, name);
  }

  BorrowedRef<PyUnicodeObject> uname{name};
  mut->cache = hasOnlyUnicodeKeys(module_dict)
      ? cinderx::getModuleState()->cache_manager->getGlobalCache(
            module_dict, module_dict, uname)
      : nullptr;
  mut->dict = module_dict;
  return value.release();
}

// `dict` is obj's dict, which says obj is *this* module; the global cache says
// the dict has not changed under us.
static PyObject* getModuleMutatorAttr(
    PyObject* obj,
    BorrowedRef<PyDictObject> dict,
    PyObject* name,
    ModuleMutator* mod) {
  if (mod->cache != nullptr && dict == mod->dict) {
    BorrowedRef<> res = *mod->cache;
    if (res != nullptr) {
      return Py_NewRef(res);
    }
  }

  return fillModuleMutator(mod, obj, name);
}

PyObject*
ModuleMutator::getAttr(PyObject* obj, PyObject* name, ModuleMutator* mod) {
  // The enclosing entry's type guard only established that obj is a module.
  return getModuleMutatorAttr(obj, getModuleDict(obj), name, mod);
}

PyObject* LoadAttrCache::invokeModule(
    PyObject* obj,
    PyObject* name,
    LoadAttrCache* cache) {
  BorrowedRef<PyDictObject> dict = getModuleDict(obj);
  for (auto& entry : cache->entries()) {
    if (!entry.type()) {
      break;
    }
    JIT_DCHECK(
        entry.getKind() == AttributeMutator::Kind::kModule,
        "should only have modules");
    ModuleMutator* module = entry.asModule();
    if (module->dict == dict) {
      return getModuleMutatorAttr(obj, dict, name, module);
    }
  }
  PyTypeObject* tp = Py_TYPE(obj);
  if (dict != nullptr && isCacheableModuleType(tp)) {
    AttributeMutator* mut = cache->findEmptyEntry();
    if (mut != nullptr) {
      mut->setModule(tp, dict);
      return fillModuleMutator(mut->asModule(), obj, name);
    }
  } else {
    // polymorphic module + other things, just give up...
    cache->setTargetAddr(reinterpret_cast<LoadAttrTarget>(PyObject_GetAttr));
  }
  return PyObject_GetAttr(obj, name);
}

// Populate (or re-populate) the class-receiver entry for `obj` in `entries`,
// and return the attribute. Split out of the class-receiver entry points so
// their hit paths stay a straight line.
//
// The lookup can run arbitrary code: the MRO walk compares `name` with every
// colliding key in each class dict, and a non-str key's __eq__ can do anything,
// including modify the class or read through this same cache. Modifying the
// class resets its entry, packEntries() can then slide another class's entry
// into the slot, and a re-entrant read can claim the slot for a different
// class. So the entry is looked up again afterwards, and the value is only
// stored if neither the class nor its metatype changed during the lookup.
CINDERX_NOINLINE
static PyObject* fillTypeMutator(
    std::span<AttributeMutator> entries,
    PyObject* obj,
    PyObject* name) {
  BorrowedRef<PyTypeObject> cls{obj};
  BorrowedRef<PyTypeObject> metatype{Py_TYPE(obj)};
  uint32_t cls_version = cls->tp_version_tag;
  uint32_t metatype_version =
      PyUnstable_Type_AssignVersionTag(metatype) ? metatype->tp_version_tag : 0;

  auto [value, cacheable] = lookupTypeAttr(obj, name);
  if (value == nullptr || !cacheable) {
    // Either an error, or an answer that depends on more than (class, name) --
    // a descriptor that has to run, or a metatype fallback. Return it without
    // caching. The entry stays claimed for this class, so the read keeps
    // landing here rather than burning another slot on a retry that would
    // reach the same conclusion.
    return value.release();
  }

  if (cls_version == 0 || cls->tp_version_tag != cls_version ||
      metatype->tp_version_tag != metatype_version) {
    // The lookup modified the class or its metatype. The value is still this
    // read's answer, but not one to cache.
    return value.release();
  }
  auto it = std::ranges::find_if(entries, [&](const AttributeMutator& e) {
    return e.type() == cls && AttributeMutator::isTypeAttrKind(e.getKind());
  });
  if (it == entries.end()) {
    return value.release();
  }
  AttributeMutator& entry = *it;

  if (entry.getKind() == AttributeMutator::Kind::kMetaType) {
    if (metatype_version == 0) {
      // Can't guard the metaclass, so return the value without caching it and
      // leave the entry claimed, as for an uncacheable read above. Resetting it
      // here would drop the class's only entry without dropping the cache's
      // watch on the class.
      return value.release();
    }
    MetaTypeMutator* mut = entry.asMetaTypeAttr();
    mut->metatype_version = metatype_version;
    mut->value = value.get();
    return value.release();
  }

  // No version tag is recorded: this entry is watched, and typeChanged resets
  // it on any change to the class or to anything it derives from.
  entry.asTypeAttr()->value = value.get();
  return value.release();
}

// What a class-receiver entry whose class has already been matched can answer
// with, or null when it has nothing to answer with and has to be re-filled.
static PyObject* typeAttrEntryValue(AttributeMutator& entry, PyObject* obj) {
  if (entry.getKind() == AttributeMutator::Kind::kMetaType) {
    MetaTypeMutator* mut = entry.asMetaTypeAttr();
    // The watcher covers the class; the metaclass is covered by its version
    // tag, so a data descriptor added there -- which would take precedence over
    // the class's own MRO -- is caught here. See MetaTypeMutator.
    return Py_TYPE(obj)->tp_version_tag == mut->metatype_version
        ? mut->value.get()
        : nullptr;
  }
  // Identity is the whole guard. The watcher clears this entry the moment the
  // class is modified, so a surviving value is by construction current.
  return entry.asTypeAttr()->value.get();
}

// The packed word an entry of `kind` keyed on the class `obj` would hold. Lets
// a guard establish the receiver's identity and the entry's kind in one
// compare; see invokeType.
static uintptr_t packedTypeAndKind(PyObject* obj, AttributeMutator::Kind kind) {
  return reinterpret_cast<uintptr_t>(obj) |
      (static_cast<uintptr_t>(kind) << kKindShift);
}

PyObject*
LoadAttrCache::invokeType(PyObject* obj, PyObject* name, LoadAttrCache* cache) {
  // Class-attribute sites are overwhelmingly monomorphic, so the leading entry
  // is checked on its own rather than through entries(), whose extent is a
  // runtime config value and so costs a load and an unknown trip count. The
  // rest is out of line in invokeTypeSlow.
  AttributeMutator& entry = cache->entries_[0];
  // Matching the receiver itself, not Py_TYPE(receiver) -- see TypeMutator.
  if (entry.typeAndKind() ==
      packedTypeAndKind(obj, AttributeMutator::Kind::kType)) {
    // Identity is the whole guard. The watcher clears this entry the moment the
    // class is modified, so a surviving value is by construction current.
    if (PyObject* value = entry.asTypeAttr()->value.get()) {
      return Py_NewRef(value);
    }
  }
  return invokeTypeSlow(obj, name, cache);
}

PyObject* LoadAttrCache::invokeMetaType(
    PyObject* obj,
    PyObject* name,
    LoadAttrCache* cache) {
  AttributeMutator& entry = cache->entries_[0];
  if (entry.typeAndKind() ==
      packedTypeAndKind(obj, AttributeMutator::Kind::kMetaType)) {
    MetaTypeMutator* mut = entry.asMetaTypeAttr();
    // The watcher covers the class, as it does for kType; the metaclass is
    // covered by its version tag, so a data descriptor added there -- which
    // would take precedence over the class's own MRO -- is caught here. See
    // MetaTypeMutator.
    if (Py_TYPE(obj)->tp_version_tag == mut->metatype_version) {
      if (PyObject* value = mut->value.get()) {
        return Py_NewRef(value);
      }
    }
  }
  return invokeTypeSlow(obj, name, cache);
}

void LoadAttrCache::setTypeTarget() {
  setTargetAddr(
      entries_[0].getKind() == AttributeMutator::Kind::kMetaType
          ? invokeMetaType
          : invokeType);
}

CINDERX_NOINLINE
PyObject* LoadAttrCache::invokeTypeSlow(
    PyObject* obj,
    PyObject* name,
    LoadAttrCache* cache) {
  for (auto& entry : cache->entries()) {
    PyTypeObject* cls = entry.type();
    if (cls == nullptr) {
      break;
    }
    JIT_DCHECK(
        AttributeMutator::isTypeAttrKind(entry.getKind()),
        "should only have type attributes");
    if (reinterpret_cast<PyObject*>(cls) == obj) {
      if (&entry == &cache->entries_[0]) {
        // Reaching the slow path on the leading entry means the fast path
        // declined it, which an invalidation that packed a different kind into
        // this slot would cause. Re-point the slot while we are here.
        cache->setTypeTarget();
      }
      // Either the leading entry with a value still to fill or a guard that no
      // longer holds, or a later entry no fast path ever looks at.
      if (PyObject* value = typeAttrEntryValue(entry, obj)) {
        return Py_NewRef(value);
      }
      return fillTypeMutator(cache->entries(), obj, name);
    }
  }
  if (std::optional<AttributeMutator::Kind> kind = typeAttrKindFor(obj)) {
    BorrowedRef<PyTypeObject> cls{obj};
    AttributeMutator* mut = cache->findEmptyEntry();
    if (mut != nullptr) {
      setTypeAttrEntry(*mut, cls, *kind);
      ac_watcher.watch(cls, cache);
      cache->setTypeTarget();
      return fillTypeMutator(cache->entries(), obj, name);
    }
  } else {
    // polymorphic class + other things, just give up...
    cache->setTargetAddr(reinterpret_cast<LoadAttrTarget>(PyObject_GetAttr));
  }
  return PyObject_GetAttr(obj, name);
}

#endif

// Single source of truth for BinaryOpCache's specializations, in priority
// order.  Each row is X(Name, Lhs, Rhs, Ret, Op, Fallback):
//   - Name           unique identifier; becomes Specialization::k<Name>.
//   - Lhs, Rhs, Ret  operand and result types (SpecializedType values); their
//                    checks are derived via checkFor().  Ret is verified at
//                    runtime only when it is a refinement (see
//                    returnNeedsCheck)
//                    -- e.g. compact/compact/compact steps down to
//                    compact/compact/long when a result overflows the compact
//                    range, which in turn steps down to long/long/long when the
//                    operands stop being compact.
//   - Op             fast-path operation (e.g. longAdd, defined in
//                    inline_cache.cpp).
//   - Fallback       the per-op Specialization to step down to once this row
//                    stops matching.
//
// These macros are defined here (rather than in inline_cache.cpp) so the
// Specialization enum below can be generated from the same lists that drive the
// dispatch switches.  The Op/Fallback columns are only expanded inside
// inline_cache.cpp, so naming file-local op helpers here is fine.
#define FOREACH_ADD_SPECIALIZATION(X)                                     \
  X(AddCompactCompactCompact,                                             \
    CompactLong,                                                          \
    CompactLong,                                                          \
    CompactLong,                                                          \
    compactLongAdd,                                                       \
    kAddCompactCompactLong)                                               \
  X(AddCompactCompactLong,                                                \
    CompactLong,                                                          \
    CompactLong,                                                          \
    Long,                                                                 \
    compactLongAdd,                                                       \
    kAddLongLongLong)                                                     \
  X(AddLongLongLong, Long, Long, Long, longAdd, kAddGeneric)              \
  X(AddUnicode, Unicode, Unicode, Unicode, PyUnicode_Concat, kAddGeneric) \
  X(AddFloat, Float, Float, Float, floatAdd, kAddGeneric)                 \
  X(AddList, List, List, List, listAdd, kAddGeneric)                      \
  X(AddTuple, Tuple, Tuple, Tuple, tupleAdd, kAddGeneric)                 \
  X(AddComplex, Complex, Complex, Complex, complexAdd, kAddGeneric)

// Specializations for the multiply op.  Note the (sequence, long) rows have
// distinct lhs/rhs/result types: list/str/tuple repeated by an integer count.
#define FOREACH_MULTIPLY_SPECIALIZATION(X)                        \
  X(MulCompactCompactCompact,                                     \
    CompactLong,                                                  \
    CompactLong,                                                  \
    CompactLong,                                                  \
    compactLongMul,                                               \
    kMulCompactCompactLong)                                       \
  X(MulCompactCompactLong,                                        \
    CompactLong,                                                  \
    CompactLong,                                                  \
    Long,                                                         \
    compactLongMul,                                               \
    kMulLongLongLong)                                             \
  X(MulLongLongLong, Long, Long, Long, longMul, kMultiplyGeneric) \
  X(MulFloat, Float, Float, Float, floatMul, kMultiplyGeneric)    \
  X(MulList, List, Long, List, listMul, kMultiplyGeneric)         \
  X(MulUnicode, Unicode, Long, Unicode, strMul, kMultiplyGeneric) \
  X(MulTuple, Tuple, Long, Tuple, tupleMul, kMultiplyGeneric)     \
  X(MulComplex, Complex, Long, Complex, complexMul, kMultiplyGeneric)

// Specializations for the subtract op.  Unlike add there are no sequence rows
// (sequences have no '-'), but sets do: set - set is difference.
#define FOREACH_SUBTRACT_SPECIALIZATION(X)                               \
  X(SubCompactCompactCompact,                                            \
    CompactLong,                                                         \
    CompactLong,                                                         \
    CompactLong,                                                         \
    compactLongSub,                                                      \
    kSubCompactCompactLong)                                              \
  X(SubCompactCompactLong,                                               \
    CompactLong,                                                         \
    CompactLong,                                                         \
    Long,                                                                \
    compactLongSub,                                                      \
    kSubLongLongLong)                                                    \
  X(SubLongLongLong, Long, Long, Long, longSub, kSubtractGeneric)        \
  X(SubFloat, Float, Float, Float, floatSub, kSubtractGeneric)           \
  X(SubComplex, Complex, Complex, Complex, complexSub, kSubtractGeneric) \
  X(SubSet, Set, Set, Set, setSub, kSubtractGeneric)

// Specializations for the true-divide op.  Float leads: unlike add/sub/mul
// there is no BINARY_OP_TRUE_DIVIDE_FLOAT interpreter specialization, so HIR
// cannot type-prove float division and every float '/' reaches this cache.
//
// Note the return column: int / int yields a *float*, so the two long rows
// return Float rather than a long.  returnNeedsCheck(kFloat) is false, so there
// is no result check and no compact -> long step-down the way add/sub have;
// the rows simply fall back to each other and then to generic.
#define FOREACH_TRUEDIVIDE_SPECIALIZATION(X)                         \
  X(DivFloat, Float, Float, Float, floatTrueDiv, kTrueDivideGeneric) \
  X(DivCompactCompact,                                               \
    CompactLong,                                                     \
    CompactLong,                                                     \
    Float,                                                           \
    compactLongTrueDiv,                                              \
    kDivLongLong)                                                    \
  X(DivLongLong, Long, Long, Float, longTrueDiv, kTrueDivideGeneric) \
  X(DivComplex, Complex, Complex, Complex, complexTrueDiv, kTrueDivideGeneric)

// The full specialization list (add, multiply, subtract, then true-divide),
// used to generate the single Specialization enum and the specializedTypes()
// switch that covers all values.
#define FOREACH_BINARY_OP_SPECIALIZATION(X) \
  FOREACH_ADD_SPECIALIZATION(X)             \
  FOREACH_MULTIPLY_SPECIALIZATION(X)        \
  FOREACH_SUBTRACT_SPECIALIZATION(X)        \
  FOREACH_TRUEDIVIDE_SPECIALIZATION(X)

enum class BinaryOpCache::Specialization : uint8_t {
#define DECLARE_BINARY_OP_SPECIALIZATION(NAME, LHS, RHS, RET, OP, FALLBACK) \
  k##NAME,
  kUninitializedAdd,
  kAddGeneric,
  FOREACH_ADD_SPECIALIZATION(DECLARE_BINARY_OP_SPECIALIZATION)
      kUninitializedMultiply,
  kMultiplyGeneric,
  FOREACH_MULTIPLY_SPECIALIZATION(DECLARE_BINARY_OP_SPECIALIZATION)
      kUninitializedSubtract,
  kSubtractGeneric,
  FOREACH_SUBTRACT_SPECIALIZATION(DECLARE_BINARY_OP_SPECIALIZATION)
      kUninitializedTrueDivide,
  kTrueDivideGeneric,
  FOREACH_TRUEDIVIDE_SPECIALIZATION(DECLARE_BINARY_OP_SPECIALIZATION)
#undef DECLARE_BINARY_OP_SPECIALIZATION
};

BinaryOpCache::BinaryOpCache(hir::BinaryOpKind op)
    : specialization_{selectInitialSpecialization(op)} {}

BinaryOpCache::Specialization BinaryOpCache::getSpecialization() const {
  return specialization_.load(std::memory_order_relaxed);
}

void BinaryOpCache::setSpecialization(
    Specialization expected,
    Specialization desired) {
  if constexpr (kFreeThreadedBuild) {
    // A delayed population or fallback must not overwrite a newer fallback.
    specialization_.compare_exchange_strong(
        expected, desired, std::memory_order_relaxed);
  } else {
    specialization_.store(desired, std::memory_order_relaxed);
  }
}

BinaryOpCache::Specialization BinaryOpCache::selectInitialSpecialization(
    hir::BinaryOpKind op) {
  switch (op) {
    case hir::BinaryOpKind::kAdd:
      return Specialization::kUninitializedAdd;
    case hir::BinaryOpKind::kMultiply:
      return Specialization::kUninitializedMultiply;
    case hir::BinaryOpKind::kSubtract:
      return Specialization::kUninitializedSubtract;
    case hir::BinaryOpKind::kTrueDivide:
      return Specialization::kUninitializedTrueDivide;
    default:
      throw std::runtime_error(
          fmt::format(
              "BinaryOpCache does not support binary op kind: {}",
              hir::GetBinaryOpName(op)));
  }
}

namespace {
// Type-check / fast-path helpers used to instantiate
// BinaryOpCache::invokeSpecialized for each supported operand type.
bool checkLong(PyObject* op) {
  return PyLong_CheckExact(op);
}

bool checkCompactLong(PyObject* op) {
  return PyLong_CheckExact(op) &&
      _PyLong_IsCompact(reinterpret_cast<PyLongObject*>(op));
}

bool checkUnicode(PyObject* op) {
  return PyUnicode_CheckExact(op);
}

bool checkFloat(PyObject* op) {
  return PyFloat_CheckExact(op);
}

bool checkComplex(PyObject* op) {
  return PyComplex_CheckExact(op);
}

bool checkList(PyObject* op) {
  return PyList_CheckExact(op);
}

bool checkTuple(PyObject* op) {
  return PyTuple_CheckExact(op);
}

// Exact sets only, matching the *_CheckExact convention of the predicates
// above.  frozenset has no row of its own and falls through to the generic
// path, though caching it would be sound: its nb_subtract slot is the same
// set_sub function, which builds its result from the type of the lhs.
bool checkSet(PyObject* op) {
  return PySet_CheckExact(op);
}

bool checkDict(PyObject* op) {
  return PyDict_CheckExact(op);
}

bool checkBool(PyObject* op) {
  return op == Py_True || op == Py_False;
}

bool checkNone(PyObject* op) {
  return op == Py_None;
}

bool checkFrozenSet(PyObject* op) {
  return PyFrozenSet_CheckExact(op);
}
} // namespace

// Predicate testing whether an operand has the exact type a SpecializedType
// expects (e.g. PyLong_CheckExact, PyUnicode_CheckExact).
using CheckFn = bool (*)(PyObject* op);

// Maps a SpecializedType to its type-check predicate (check<Name>).  This
// lets the SpecializedType tables name a SpecializedType and derive the check
// from it, rather than repeating the check function in every row.  consteval
// so it can be used in the invokeSpecialized<> template arguments below.
consteval CheckFn checkFor(SpecializedType kind) {
  switch (kind) {
#define CHECK_FOR(NAME)          \
  case SpecializedType::k##NAME: \
    return check##NAME;
    FOREACH_SPECIALIZATION_TYPE(CHECK_FOR)
#undef CHECK_FOR
    default:
      break;
  }
  // Called for a SpecializedType with no type check
  // (kUninitialized/kGeneric); reaching this during constant evaluation is a
  // compile error.
  throw std::runtime_error(
      "checkFor: SpecializedType has no associated type check");
}

// Whether a specialization with the given return type must verify its result
// at runtime.  Only the compact-int refinement can be violated by an
// otherwise-matching specialization (a compact+compact op may produce a
// non-compact result); every other return type is guaranteed by its op.
consteval bool returnNeedsCheck(SpecializedType ret) {
  return ret == SpecializedType::kCompactLong;
}

// Specialized entry for a (lhs, rhs) -> ret triple.  Derives the lhs/rhs
// checks from LhsKind/RhsKind and runs the fast-path Op on a match.  When
// ReturnKind is a refinement (returnNeedsCheck), it also verifies the result
// and steps the specialization down to Fallback if the result doesn't match.
// When the operands stop matching it sets the specialization to Fallback and
// re-dispatches through ReDispatch (the matching add()/multiply()).
template <
    auto Current,
    auto LhsKind,
    auto RhsKind,
    auto ReturnKind,
    auto Op,
    auto Fallback,
    auto ReDispatch>
PyObject* BinaryOpCache::invokeSpecialized(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* cache) {
  constexpr CheckFn lhsCheck = checkFor(LhsKind);
  constexpr CheckFn rhsCheck = checkFor(RhsKind);
  if (lhsCheck(lhs) && rhsCheck(rhs)) {
    PyObject* result = Op(lhs, rhs);
    if constexpr (returnNeedsCheck(ReturnKind)) {
      // The declared return type is a refinement the op may not actually
      // produce; if the result doesn't match, step specialization_ down to
      // the (wider) Fallback but still return the already-correct result.
      if (result != nullptr && !checkFor(ReturnKind)(result)) {
        cache->setSpecialization(Current, Fallback);
      }
    }
    return result;
  }

  // The operands no longer match; step down to the Fallback specialization so
  // future calls skip this type guard, then re-dispatch.
  cache->setSpecialization(Current, Fallback);
  return ReDispatch(lhs, rhs, cache);
}

// Emits one type-guarded populate arm: if lhs/rhs match their (derived) checks,
// transition specialization_ to the matching state and re-dispatch through
// DISPATCH (add/multiply), which runs it.  The ADD/MULTIPLY wrappers bind
// DISPATCH so the same body serves both ops.
#define POPULATE_BINARY_SPECIALIZATION(                               \
    DISPATCH, INITIAL, NAME, LHS, RHS, RET, OP, FALLBACK)             \
  if (constexpr CheckFn lhsCheck = checkFor(SpecializedType::k##LHS), \
      rhsCheck = checkFor(SpecializedType::k##RHS);                   \
      lhsCheck(lhs) && rhsCheck(rhs)) {                               \
    cache->setSpecialization(                                         \
        BinaryOpCache::Specialization::INITIAL,                       \
        BinaryOpCache::Specialization::k##NAME);                      \
    return DISPATCH(lhs, rhs, cache);                                 \
  }
#define POPULATE_ADD_SPECIALIZATION(...) \
  POPULATE_BINARY_SPECIALIZATION(add, kUninitializedAdd, __VA_ARGS__)
#define POPULATE_MULTIPLY_SPECIALIZATION(...) \
  POPULATE_BINARY_SPECIALIZATION(multiply, kUninitializedMultiply, __VA_ARGS__)
#define POPULATE_SUBTRACT_SPECIALIZATION(...) \
  POPULATE_BINARY_SPECIALIZATION(subtract, kUninitializedSubtract, __VA_ARGS__)
#define POPULATE_TRUEDIVIDE_SPECIALIZATION(...) \
  POPULATE_BINARY_SPECIALIZATION(               \
      trueDivide, kUninitializedTrueDivide, __VA_ARGS__)

// Emits one dispatch-switch arm that runs the specialization directly via
// invokeSpecialized<>, threading the Fallback value and the matching
// re-dispatch entry point.  The ADD/MULTIPLY wrappers bind DISPATCH.
#define DISPATCH_BINARY_SPECIALIZATION(          \
    DISPATCH, NAME, LHS, RHS, RET, OP, FALLBACK) \
  case BinaryOpCache::Specialization::k##NAME:   \
    return invokeSpecialized<                    \
        Specialization::k##NAME,                 \
        SpecializedType::k##LHS,                 \
        SpecializedType::k##RHS,                 \
        SpecializedType::k##RET,                 \
        OP,                                      \
        Specialization::FALLBACK,                \
        &BinaryOpCache::DISPATCH>(lhs, rhs, cache);
#define DISPATCH_ADD_SPECIALIZATION(...) \
  DISPATCH_BINARY_SPECIALIZATION(add, __VA_ARGS__)
#define DISPATCH_MULTIPLY_SPECIALIZATION(...) \
  DISPATCH_BINARY_SPECIALIZATION(multiply, __VA_ARGS__)
#define DISPATCH_SUBTRACT_SPECIALIZATION(...) \
  DISPATCH_BINARY_SPECIALIZATION(subtract, __VA_ARGS__)
#define DISPATCH_TRUEDIVIDE_SPECIALIZATION(...) \
  DISPATCH_BINARY_SPECIALIZATION(trueDivide, __VA_ARGS__)

// Emits one specializedTypes() switch arm mapping a specialization to its
// (lhs, rhs, return) operand types.  A single enum lets one switch cover both
// ops, so no per-op wrapper is needed.
#define SPECIALIZATION_TYPES_ENTRY(NAME, LHS, RHS, RET, OP, FALLBACK) \
  case BinaryOpCache::Specialization::k##NAME:                        \
    return BinarySpecialization{                                      \
        SpecializedType::k##LHS,                                      \
        SpecializedType::k##RHS,                                      \
        SpecializedType::k##RET};

static inline PyObject* longAdd(PyObject* lhs, PyObject* rhs) {
  return PyLong_Type.tp_as_number->nb_add(lhs, rhs);
}

// Fast path for two compact ints: add their machine-word values directly.
// Both operands are single-digit (guaranteed by _PyLong_IsCompact), so the
// sum cannot overflow Py_ssize_t.  The result may itself be non-compact; the
// compact/compact/compact specialization detects that via its return-type
// check and steps down to compact/compact/long.
static inline PyObject* compactLongAdd(PyObject* lhs, PyObject* rhs) {
  Py_ssize_t a = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(lhs));
  Py_ssize_t b = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(rhs));
  return PyLong_FromSsize_t(a + b);
}

static inline PyObject* floatAdd(PyObject* lhs, PyObject* rhs) {
  double a = reinterpret_cast<PyFloatObject*>(lhs)->ob_fval;
  double b = reinterpret_cast<PyFloatObject*>(rhs)->ob_fval;
  return PyFloat_FromDouble(a + b);
}

static inline PyObject* complexAdd(PyObject* lhs, PyObject* rhs) {
  Py_complex a = reinterpret_cast<PyComplexObject*>(lhs)->cval;
  Py_complex b = reinterpret_cast<PyComplexObject*>(rhs)->cval;
  return PyComplex_FromCComplex(_Py_c_sum(a, b));
}

static inline PyObject* listAdd(PyObject* lhs, PyObject* rhs) {
  return PyList_Type.tp_as_sequence->sq_concat(lhs, rhs);
}

static inline PyObject* tupleAdd(PyObject* lhs, PyObject* rhs) {
  return PyTuple_Type.tp_as_sequence->sq_concat(lhs, rhs);
}

static inline PyObject* longMul(PyObject* lhs, PyObject* rhs) {
#if PY_VERSION_HEX >= 0x030F0000
  // _PyLong_Multiply was removed in 3.15.  Both operands are exact ints here,
  // so the public number slot is equivalent and returns a new reference.
  return PyLong_Type.tp_as_number->nb_multiply(lhs, rhs);
#else
  return _PyLong_Multiply(
      reinterpret_cast<PyLongObject*>(lhs),
      reinterpret_cast<PyLongObject*>(rhs));
#endif
}

// Fast path for two compact ints: multiply their machine-word values
// directly. Both operands are single-digit (guaranteed by _PyLong_IsCompact),
// so the product cannot overflow Py_ssize_t.  The result may itself be
// non-compact; the compact/compact/compact specialization detects that via
// its return-type check and steps down to compact/compact/long.
static inline PyObject* compactLongMul(PyObject* lhs, PyObject* rhs) {
  Py_ssize_t a = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(lhs));
  Py_ssize_t b = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(rhs));
  return PyLong_FromSsize_t(a * b);
}

static inline PyObject* floatMul(PyObject* lhs, PyObject* rhs) {
  double a = reinterpret_cast<PyFloatObject*>(lhs)->ob_fval;
  double b = reinterpret_cast<PyFloatObject*>(rhs)->ob_fval;
  return PyFloat_FromDouble(a * b);
}

static inline PyObject* complexMul(PyObject* lhs, PyObject* rhs) {
  // complex * long: the complex nb_multiply slot coerces the integer operand.
  return PyComplex_Type.tp_as_number->nb_multiply(lhs, rhs);
}

// Sequence-repeat helpers for (sequence, long) multiplication.  The repeat
// count is the integer rhs; an out-of-range count surfaces as an error from
// PyLong_AsSsize_t, matching the generic path.
static inline PyObject*
sequenceRepeat(PySequenceMethods* methods, PyObject* seq, PyObject* count) {
  Py_ssize_t n = PyLong_AsSsize_t(count);
  if (n == -1 && PyErr_Occurred()) {
    return nullptr;
  }
  return methods->sq_repeat(seq, n);
}

static inline PyObject* listMul(PyObject* lhs, PyObject* rhs) {
  return sequenceRepeat(PyList_Type.tp_as_sequence, lhs, rhs);
}

static inline PyObject* strMul(PyObject* lhs, PyObject* rhs) {
  return sequenceRepeat(PyUnicode_Type.tp_as_sequence, lhs, rhs);
}

static inline PyObject* tupleMul(PyObject* lhs, PyObject* rhs) {
  return sequenceRepeat(PyTuple_Type.tp_as_sequence, lhs, rhs);
}

static inline PyObject* longSub(PyObject* lhs, PyObject* rhs) {
  return PyLong_Type.tp_as_number->nb_subtract(lhs, rhs);
}

// Fast path for two compact ints: subtract their machine-word values directly.
// Both operands are single-digit (guaranteed by _PyLong_IsCompact), so the
// difference cannot overflow Py_ssize_t.  The result may itself be non-compact;
// the compact/compact/compact specialization detects that via its return-type
// check and steps down to compact/compact/long.
static inline PyObject* compactLongSub(PyObject* lhs, PyObject* rhs) {
  Py_ssize_t a = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(lhs));
  Py_ssize_t b = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(rhs));
  return PyLong_FromSsize_t(a - b);
}

static inline PyObject* floatSub(PyObject* lhs, PyObject* rhs) {
  double a = reinterpret_cast<PyFloatObject*>(lhs)->ob_fval;
  double b = reinterpret_cast<PyFloatObject*>(rhs)->ob_fval;
  return PyFloat_FromDouble(a - b);
}

static inline PyObject* complexSub(PyObject* lhs, PyObject* rhs) {
  Py_complex a = reinterpret_cast<PyComplexObject*>(lhs)->cval;
  Py_complex b = reinterpret_cast<PyComplexObject*>(rhs)->cval;
  return PyComplex_FromCComplex(_Py_c_diff(a, b));
}

// set - set is difference.  Both operands are exact sets (checkSet), so
// PySet_Type's own slot applies.
static inline PyObject* setSub(PyObject* lhs, PyObject* rhs) {
  return PySet_Type.tp_as_number->nb_subtract(lhs, rhs);
}

// A true-divide fast path can raise (ZeroDivisionError), returning nullptr,
// which invokeSpecialized propagates unchanged.  Every row below hands the
// divide-by-zero case to the operand type's own nb_true_divide slot so the
// exception and its message come from CPython verbatim.
static inline PyObject* longTrueDiv(PyObject* lhs, PyObject* rhs) {
  return PyLong_Type.tp_as_number->nb_true_divide(lhs, rhs);
}

// Fast path for two floats, mirroring floatAdd/floatSub/floatMul.  This is the
// row that matters most: CPython has no BINARY_OP_TRUE_DIVIDE specialization,
// so HIR cannot type-prove float division and every float '/' reaches here.
//
// float_div is just a zero check followed by `a / b`, so dividing inline is
// bit-identical for finite, infinite and NaN inputs alike.  Note -0.0 compares
// equal to 0.0 and so takes the raising path, which is what CPython does.
static inline PyObject* floatTrueDiv(PyObject* lhs, PyObject* rhs) {
  double b = reinterpret_cast<PyFloatObject*>(rhs)->ob_fval;
  if (b == 0.0) {
    return PyFloat_Type.tp_as_number->nb_true_divide(lhs, rhs);
  }
  double a = reinterpret_cast<PyFloatObject*>(lhs)->ob_fval;
  return PyFloat_FromDouble(a / b);
}

// Fast path for two compact ints.  A compact int is a single digit, so
// |value| < 2**30 and both operands convert to double exactly; IEEE division of
// two exactly-represented doubles is correctly rounded, which is the same
// result long_true_divide computes the slow way.  Signed zero agrees too:
// CPython documents 0/b as returning 0.0 or -0.0 following the sign of b, which
// is what the hardware does.  Division by zero is the one case that cannot be
// done inline, so it defers to the slot to raise ZeroDivisionError.
static inline PyObject* compactLongTrueDiv(PyObject* lhs, PyObject* rhs) {
  Py_ssize_t b = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(rhs));
  if (b == 0) {
    return longTrueDiv(lhs, rhs);
  }
  Py_ssize_t a = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(lhs));
  return PyFloat_FromDouble(static_cast<double>(a) / static_cast<double>(b));
}

static inline PyObject* complexTrueDiv(PyObject* lhs, PyObject* rhs) {
  return PyComplex_Type.tp_as_number->nb_true_divide(lhs, rhs);
}

PyObject* BinaryOpCache::addGeneric(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* /* cache */) {
  return PyNumber_Add(lhs, rhs);
}

PyObject* BinaryOpCache::multiplyGeneric(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* /* cache */) {
  return PyNumber_Multiply(lhs, rhs);
}

PyObject* BinaryOpCache::subtractGeneric(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* /* cache */) {
  return PyNumber_Subtract(lhs, rhs);
}

PyObject* BinaryOpCache::trueDivideGeneric(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* /* cache */) {
  return PyNumber_TrueDivide(lhs, rhs);
}

PyObject* BinaryOpCache::populateAndInvokeAdd(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* cache) {
  FOREACH_ADD_SPECIALIZATION(POPULATE_ADD_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedAdd, Specialization::kAddGeneric);
  return addGeneric(lhs, rhs, cache);
}

PyObject* BinaryOpCache::populateAndInvokeMultiply(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* cache) {
  FOREACH_MULTIPLY_SPECIALIZATION(POPULATE_MULTIPLY_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedMultiply, Specialization::kMultiplyGeneric);
  return multiplyGeneric(lhs, rhs, cache);
}

PyObject* BinaryOpCache::populateAndInvokeSubtract(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* cache) {
  FOREACH_SUBTRACT_SPECIALIZATION(POPULATE_SUBTRACT_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedSubtract, Specialization::kSubtractGeneric);
  return subtractGeneric(lhs, rhs, cache);
}

PyObject* BinaryOpCache::populateAndInvokeTrueDivide(
    PyObject* lhs,
    PyObject* rhs,
    BinaryOpCache* cache) {
  FOREACH_TRUEDIVIDE_SPECIALIZATION(POPULATE_TRUEDIVIDE_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedTrueDivide,
      Specialization::kTrueDivideGeneric);
  return trueDivideGeneric(lhs, rhs, cache);
}

// Dispatch on the cache's current specialization and run the corresponding
// add operation directly.  The arms cover only the add subset of the single
// Specialization enum (generated from FOREACH_ADD_SPECIALIZATION); multiply
// states never reach here because codegen calls add() only for kAdd caches.
PyObject*
BinaryOpCache::add(PyObject* lhs, PyObject* rhs, BinaryOpCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedAdd:
      return populateAndInvokeAdd(lhs, rhs, cache);
    case Specialization::kAddGeneric:
      return addGeneric(lhs, rhs, cache);
      FOREACH_ADD_SPECIALIZATION(DISPATCH_ADD_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in BinaryOpCache::add");
  }
}

// Dispatch on the cache's current specialization.  Mirrors add() but over the
// multiply subset of the enum (FOREACH_MULTIPLY_SPECIALIZATION).
PyObject*
BinaryOpCache::multiply(PyObject* lhs, PyObject* rhs, BinaryOpCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedMultiply:
      return populateAndInvokeMultiply(lhs, rhs, cache);
    case Specialization::kMultiplyGeneric:
      return multiplyGeneric(lhs, rhs, cache);
      FOREACH_MULTIPLY_SPECIALIZATION(DISPATCH_MULTIPLY_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in BinaryOpCache::multiply");
  }
}

// Dispatch on the cache's current specialization.  Mirrors add() but over the
// subtract subset of the enum (FOREACH_SUBTRACT_SPECIALIZATION).
PyObject*
BinaryOpCache::subtract(PyObject* lhs, PyObject* rhs, BinaryOpCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedSubtract:
      return populateAndInvokeSubtract(lhs, rhs, cache);
    case Specialization::kSubtractGeneric:
      return subtractGeneric(lhs, rhs, cache);
      FOREACH_SUBTRACT_SPECIALIZATION(DISPATCH_SUBTRACT_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in BinaryOpCache::subtract");
  }
}

// Dispatch on the cache's current specialization.  Mirrors add() but over the
// true-divide subset of the enum (FOREACH_TRUEDIVIDE_SPECIALIZATION).
PyObject*
BinaryOpCache::trueDivide(PyObject* lhs, PyObject* rhs, BinaryOpCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedTrueDivide:
      return populateAndInvokeTrueDivide(lhs, rhs, cache);
    case Specialization::kTrueDivideGeneric:
      return trueDivideGeneric(lhs, rhs, cache);
      FOREACH_TRUEDIVIDE_SPECIALIZATION(DISPATCH_TRUEDIVIDE_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in BinaryOpCache::trueDivide");
  }
}

BinaryOpCache::BinarySpecialization BinaryOpCache::specializedTypes() const {
  switch (getSpecialization()) {
    case Specialization::kUninitializedAdd:
    case Specialization::kUninitializedMultiply:
    case Specialization::kUninitializedSubtract:
    case Specialization::kUninitializedTrueDivide:
      return BinarySpecialization{
          SpecializedType::kUninitialized,
          SpecializedType::kUninitialized,
          SpecializedType::kUninitialized};
    case Specialization::kAddGeneric:
    case Specialization::kMultiplyGeneric:
    case Specialization::kSubtractGeneric:
    case Specialization::kTrueDivideGeneric:
      return BinarySpecialization{
          SpecializedType::kGeneric,
          SpecializedType::kGeneric,
          SpecializedType::kGeneric};
      FOREACH_BINARY_OP_SPECIALIZATION(SPECIALIZATION_TYPES_ENTRY)
  }
  JIT_ABORT("Unknown BinaryOpCache specialization");
}

// Specialization rows for CompareCache's equality ops (== and !=). Each row
// is X(Name, Lhs, Rhs, Ret, Op, Fallback) mirroring the BinaryOpCache rows:
// Name becomes Specialization::k<Name>, Lhs/Rhs/Ret are SpecializedType
// values, Op is the fast-path comparison, and Fallback is the per-op
// Specialization to step down to.
#define FOREACH_COMPARE_EQ_ROWS(PREFIX, PY_OP, X)                           \
  X(PREFIX##CompactLong,                                                    \
    CompactLong,                                                            \
    CompactLong,                                                            \
    Bool,                                                                   \
    compactLongCompare<PY_OP>,                                              \
    k##PREFIX##Long)                                                        \
  X(PREFIX##Long, Long, Long, Bool, longCompare<PY_OP>, k##PREFIX##Generic) \
  X(PREFIX##Unicode,                                                        \
    Unicode,                                                                \
    Unicode,                                                                \
    Bool,                                                                   \
    unicodeCompare<PY_OP>,                                                  \
    k##PREFIX##Generic)                                                     \
  X(PREFIX##Float,                                                          \
    Float,                                                                  \
    Float,                                                                  \
    Bool,                                                                   \
    floatCompare<PY_OP>,                                                    \
    k##PREFIX##Generic)                                                     \
  X(PREFIX##List, List, List, Bool, listCompare<PY_OP>, k##PREFIX##Generic) \
  X(PREFIX##Tuple,                                                          \
    Tuple,                                                                  \
    Tuple,                                                                  \
    Bool,                                                                   \
    tupleCompare<PY_OP>,                                                    \
    k##PREFIX##Generic)                                                     \
  X(PREFIX##Complex,                                                        \
    Complex,                                                                \
    Complex,                                                                \
    Bool,                                                                   \
    complexCompare<PY_OP>,                                                  \
    k##PREFIX##Generic)                                                     \
  X(PREFIX##Set, Set, Set, Bool, setCompare<PY_OP>, k##PREFIX##Generic)

// Specialization rows for CompareCache's ordering ops (<, <=, >, >=).
// Identical to the equality rows except complex is excluded: complex ordering
// raises TypeError, and complex_richcompare signals that via NotImplemented,
// which must not be returned directly.
#define FOREACH_COMPARE_ORDER_ROWS(PREFIX, PY_OP, X)                        \
  X(PREFIX##CompactLong,                                                    \
    CompactLong,                                                            \
    CompactLong,                                                            \
    Bool,                                                                   \
    compactLongCompare<PY_OP>,                                              \
    k##PREFIX##Long)                                                        \
  X(PREFIX##Long, Long, Long, Bool, longCompare<PY_OP>, k##PREFIX##Generic) \
  X(PREFIX##Unicode,                                                        \
    Unicode,                                                                \
    Unicode,                                                                \
    Bool,                                                                   \
    unicodeCompare<PY_OP>,                                                  \
    k##PREFIX##Generic)                                                     \
  X(PREFIX##Float,                                                          \
    Float,                                                                  \
    Float,                                                                  \
    Bool,                                                                   \
    floatCompare<PY_OP>,                                                    \
    k##PREFIX##Generic)                                                     \
  X(PREFIX##List, List, List, Bool, listCompare<PY_OP>, k##PREFIX##Generic) \
  X(PREFIX##Tuple,                                                          \
    Tuple,                                                                  \
    Tuple,                                                                  \
    Bool,                                                                   \
    tupleCompare<PY_OP>,                                                    \
    k##PREFIX##Generic)                                                     \
  X(PREFIX##Set, Set, Set, Bool, setCompare<PY_OP>, k##PREFIX##Generic)

#define FOREACH_EQUAL_SPECIALIZATION(X) FOREACH_COMPARE_EQ_ROWS(Equal, Py_EQ, X)
#define FOREACH_NOTEQUAL_SPECIALIZATION(X) \
  FOREACH_COMPARE_EQ_ROWS(NotEqual, Py_NE, X)
#define FOREACH_LESSTHAN_SPECIALIZATION(X) \
  FOREACH_COMPARE_ORDER_ROWS(LessThan, Py_LT, X)
#define FOREACH_LESSTHANEQUAL_SPECIALIZATION(X) \
  FOREACH_COMPARE_ORDER_ROWS(LessThanEqual, Py_LE, X)
#define FOREACH_GREATERTHAN_SPECIALIZATION(X) \
  FOREACH_COMPARE_ORDER_ROWS(GreaterThan, Py_GT, X)
#define FOREACH_GREATERTHANEQUAL_SPECIALIZATION(X) \
  FOREACH_COMPARE_ORDER_ROWS(GreaterThanEqual, Py_GE, X)

#define FOREACH_COMPARE_SPECIALIZATION(X) \
  FOREACH_EQUAL_SPECIALIZATION(X)         \
  FOREACH_NOTEQUAL_SPECIALIZATION(X)      \
  FOREACH_LESSTHAN_SPECIALIZATION(X)      \
  FOREACH_LESSTHANEQUAL_SPECIALIZATION(X) \
  FOREACH_GREATERTHAN_SPECIALIZATION(X)   \
  FOREACH_GREATERTHANEQUAL_SPECIALIZATION(X)

enum class CompareCache::Specialization : uint8_t {
#define DECLARE_COMPARE_SPECIALIZATION(NAME, LHS, RHS, RET, OP, FALLBACK) \
  k##NAME,
  kUninitializedEqual,
  kEqualGeneric,
  FOREACH_EQUAL_SPECIALIZATION(DECLARE_COMPARE_SPECIALIZATION)
      kUninitializedNotEqual,
  kNotEqualGeneric,
  FOREACH_NOTEQUAL_SPECIALIZATION(DECLARE_COMPARE_SPECIALIZATION)
      kUninitializedLessThan,
  kLessThanGeneric,
  FOREACH_LESSTHAN_SPECIALIZATION(DECLARE_COMPARE_SPECIALIZATION)
      kUninitializedLessThanEqual,
  kLessThanEqualGeneric,
  FOREACH_LESSTHANEQUAL_SPECIALIZATION(DECLARE_COMPARE_SPECIALIZATION)
      kUninitializedGreaterThan,
  kGreaterThanGeneric,
  FOREACH_GREATERTHAN_SPECIALIZATION(DECLARE_COMPARE_SPECIALIZATION)
      kUninitializedGreaterThanEqual,
  kGreaterThanEqualGeneric,
  FOREACH_GREATERTHANEQUAL_SPECIALIZATION(DECLARE_COMPARE_SPECIALIZATION)
#undef DECLARE_COMPARE_SPECIALIZATION
};

CompareCache::CompareCache(hir::CompareOp op)
    : specialization_{selectInitialSpecialization(op)} {}

CompareCache::Specialization CompareCache::getSpecialization() const {
  return specialization_.load(std::memory_order_relaxed);
}

void CompareCache::setSpecialization(
    Specialization expected,
    Specialization desired) {
  if constexpr (kFreeThreadedBuild) {
    specialization_.compare_exchange_strong(
        expected, desired, std::memory_order_relaxed);
  } else {
    specialization_.store(desired, std::memory_order_relaxed);
  }
}

CompareCache::Specialization CompareCache::selectInitialSpecialization(
    hir::CompareOp op) {
  switch (op) {
    case hir::CompareOp::kEqual:
      return Specialization::kUninitializedEqual;
    case hir::CompareOp::kNotEqual:
      return Specialization::kUninitializedNotEqual;
    case hir::CompareOp::kLessThan:
      return Specialization::kUninitializedLessThan;
    case hir::CompareOp::kLessThanEqual:
      return Specialization::kUninitializedLessThanEqual;
    case hir::CompareOp::kGreaterThan:
      return Specialization::kUninitializedGreaterThan;
    case hir::CompareOp::kGreaterThanEqual:
      return Specialization::kUninitializedGreaterThanEqual;
    default:
      JIT_THROW(
          "CompareCache does not support compare op kind: {}",
          hir::GetCompareOpName(op));
  }
}

template <
    auto Current,
    auto LhsKind,
    auto RhsKind,
    auto ReturnKind,
    auto Op,
    auto Fallback,
    auto ReDispatch>
PyObject* CompareCache::invokeSpecialized(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* cache) {
  constexpr CheckFn lhsCheck = checkFor(LhsKind);
  constexpr CheckFn rhsCheck = checkFor(RhsKind);
  if (lhsCheck(lhs) && rhsCheck(rhs)) {
    PyObject* result = Op(lhs, rhs);
    if constexpr (returnNeedsCheck(ReturnKind)) {
      if (result != nullptr && !checkFor(ReturnKind)(result)) {
        cache->setSpecialization(Current, Fallback);
      }
    }
    return result;
  }

  cache->setSpecialization(Current, Fallback);
  return ReDispatch(lhs, rhs, cache);
}

#define POPULATE_COMPARE_SPECIALIZATION(                              \
    DISPATCH, INITIAL, NAME, LHS, RHS, RET, OP, FALLBACK)             \
  if (constexpr CheckFn lhsCheck = checkFor(SpecializedType::k##LHS), \
      rhsCheck = checkFor(SpecializedType::k##RHS);                   \
      lhsCheck(lhs) && rhsCheck(rhs)) {                               \
    cache->setSpecialization(                                         \
        CompareCache::Specialization::INITIAL,                        \
        CompareCache::Specialization::k##NAME);                       \
    return DISPATCH(lhs, rhs, cache);                                 \
  }
#define POPULATE_EQUAL_SPECIALIZATION(...) \
  POPULATE_COMPARE_SPECIALIZATION(equal, kUninitializedEqual, __VA_ARGS__)
#define POPULATE_NOTEQUAL_SPECIALIZATION(...) \
  POPULATE_COMPARE_SPECIALIZATION(notEqual, kUninitializedNotEqual, __VA_ARGS__)
#define POPULATE_LESSTHAN_SPECIALIZATION(...) \
  POPULATE_COMPARE_SPECIALIZATION(lessThan, kUninitializedLessThan, __VA_ARGS__)
#define POPULATE_LESSTHANEQUAL_SPECIALIZATION(...) \
  POPULATE_COMPARE_SPECIALIZATION(                 \
      lessThanEqual, kUninitializedLessThanEqual, __VA_ARGS__)
#define POPULATE_GREATERTHAN_SPECIALIZATION(...) \
  POPULATE_COMPARE_SPECIALIZATION(               \
      greaterThan, kUninitializedGreaterThan, __VA_ARGS__)
#define POPULATE_GREATERTHANEQUAL_SPECIALIZATION(...) \
  POPULATE_COMPARE_SPECIALIZATION(                    \
      greaterThanEqual, kUninitializedGreaterThanEqual, __VA_ARGS__)

#define DISPATCH_COMPARE_SPECIALIZATION(         \
    DISPATCH, NAME, LHS, RHS, RET, OP, FALLBACK) \
  case CompareCache::Specialization::k##NAME:    \
    return invokeSpecialized<                    \
        Specialization::k##NAME,                 \
        SpecializedType::k##LHS,                 \
        SpecializedType::k##RHS,                 \
        SpecializedType::k##RET,                 \
        OP,                                      \
        Specialization::FALLBACK,                \
        &CompareCache::DISPATCH>(lhs, rhs, cache);
#define DISPATCH_EQUAL_SPECIALIZATION(...) \
  DISPATCH_COMPARE_SPECIALIZATION(equal, __VA_ARGS__)
#define DISPATCH_NOTEQUAL_SPECIALIZATION(...) \
  DISPATCH_COMPARE_SPECIALIZATION(notEqual, __VA_ARGS__)
#define DISPATCH_LESSTHAN_SPECIALIZATION(...) \
  DISPATCH_COMPARE_SPECIALIZATION(lessThan, __VA_ARGS__)
#define DISPATCH_LESSTHANEQUAL_SPECIALIZATION(...) \
  DISPATCH_COMPARE_SPECIALIZATION(lessThanEqual, __VA_ARGS__)
#define DISPATCH_GREATERTHAN_SPECIALIZATION(...) \
  DISPATCH_COMPARE_SPECIALIZATION(greaterThan, __VA_ARGS__)
#define DISPATCH_GREATERTHANEQUAL_SPECIALIZATION(...) \
  DISPATCH_COMPARE_SPECIALIZATION(greaterThanEqual, __VA_ARGS__)

#define COMPARE_SPECIALIZATION_TYPES_ENTRY(NAME, LHS, RHS, RET, OP, FALLBACK) \
  case CompareCache::Specialization::k##NAME:                                 \
    return CompareSpecialization{                                             \
        SpecializedType::k##LHS,                                              \
        SpecializedType::k##RHS,                                              \
        SpecializedType::k##RET};

template <int Op>
static inline PyObject* compactLongCompare(PyObject* lhs, PyObject* rhs) {
  Py_ssize_t a = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(lhs));
  Py_ssize_t b = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(rhs));
  bool result;
  if constexpr (Op == Py_EQ) {
    result = (a == b);
  } else if constexpr (Op == Py_NE) {
    result = (a != b);
  } else if constexpr (Op == Py_LT) {
    result = (a < b);
  } else if constexpr (Op == Py_LE) {
    result = (a <= b);
  } else if constexpr (Op == Py_GT) {
    result = (a > b);
  } else if constexpr (Op == Py_GE) {
    result = (a >= b);
  } else {
    static_assert(Op >= Py_LT && Op <= Py_GE, "invalid compare op");
  }
  if (result) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

template <int Op>
static inline PyObject* floatCompare(PyObject* lhs, PyObject* rhs) {
  double a = reinterpret_cast<PyFloatObject*>(lhs)->ob_fval;
  double b = reinterpret_cast<PyFloatObject*>(rhs)->ob_fval;
  bool result;
  if constexpr (Op == Py_EQ) {
    result = (a == b);
  } else if constexpr (Op == Py_NE) {
    result = (a != b);
  } else if constexpr (Op == Py_LT) {
    result = (a < b);
  } else if constexpr (Op == Py_LE) {
    result = (a <= b);
  } else if constexpr (Op == Py_GT) {
    result = (a > b);
  } else if constexpr (Op == Py_GE) {
    result = (a >= b);
  } else {
    static_assert(Op >= Py_LT && Op <= Py_GE, "invalid compare op");
  }
  if (result) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

template <int Op>
static inline PyObject* longCompare(PyObject* lhs, PyObject* rhs) {
  return PyLong_Type.tp_richcompare(lhs, rhs, Op);
}

template <int Op>
static inline PyObject* unicodeCompare(PyObject* lhs, PyObject* rhs) {
  return PyUnicode_Type.tp_richcompare(lhs, rhs, Op);
}

template <int Op>
static inline PyObject* listCompare(PyObject* lhs, PyObject* rhs) {
  return PyList_Type.tp_richcompare(lhs, rhs, Op);
}

template <int Op>
static inline PyObject* tupleCompare(PyObject* lhs, PyObject* rhs) {
  return PyTuple_Type.tp_richcompare(lhs, rhs, Op);
}

template <int Op>
static inline PyObject* complexCompare(PyObject* lhs, PyObject* rhs) {
  static_assert(
      Op == Py_EQ || Op == Py_NE, "complex only supports equality comparisons");
  return PyComplex_Type.tp_richcompare(lhs, rhs, Op);
}

template <int Op>
static inline PyObject* setCompare(PyObject* lhs, PyObject* rhs) {
  return PySet_Type.tp_richcompare(lhs, rhs, Op);
}

PyObject* CompareCache::equalGeneric(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* /* cache */) {
  return PyObject_RichCompare(lhs, rhs, Py_EQ);
}

PyObject* CompareCache::notEqualGeneric(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* /* cache */) {
  return PyObject_RichCompare(lhs, rhs, Py_NE);
}

PyObject* CompareCache::lessThanGeneric(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* /* cache */) {
  return PyObject_RichCompare(lhs, rhs, Py_LT);
}

PyObject* CompareCache::lessThanEqualGeneric(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* /* cache */) {
  return PyObject_RichCompare(lhs, rhs, Py_LE);
}

PyObject* CompareCache::greaterThanGeneric(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* /* cache */) {
  return PyObject_RichCompare(lhs, rhs, Py_GT);
}

PyObject* CompareCache::greaterThanEqualGeneric(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* /* cache */) {
  return PyObject_RichCompare(lhs, rhs, Py_GE);
}

PyObject* CompareCache::populateAndInvokeEqual(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* cache) {
  FOREACH_EQUAL_SPECIALIZATION(POPULATE_EQUAL_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedEqual, Specialization::kEqualGeneric);
  return equalGeneric(lhs, rhs, cache);
}

PyObject* CompareCache::populateAndInvokeNotEqual(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* cache) {
  FOREACH_NOTEQUAL_SPECIALIZATION(POPULATE_NOTEQUAL_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedNotEqual, Specialization::kNotEqualGeneric);
  return notEqualGeneric(lhs, rhs, cache);
}

PyObject* CompareCache::populateAndInvokeLessThan(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* cache) {
  FOREACH_LESSTHAN_SPECIALIZATION(POPULATE_LESSTHAN_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedLessThan, Specialization::kLessThanGeneric);
  return lessThanGeneric(lhs, rhs, cache);
}

PyObject* CompareCache::populateAndInvokeLessThanEqual(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* cache) {
  FOREACH_LESSTHANEQUAL_SPECIALIZATION(POPULATE_LESSTHANEQUAL_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedLessThanEqual,
      Specialization::kLessThanEqualGeneric);
  return lessThanEqualGeneric(lhs, rhs, cache);
}

PyObject* CompareCache::populateAndInvokeGreaterThan(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* cache) {
  FOREACH_GREATERTHAN_SPECIALIZATION(POPULATE_GREATERTHAN_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedGreaterThan,
      Specialization::kGreaterThanGeneric);
  return greaterThanGeneric(lhs, rhs, cache);
}

PyObject* CompareCache::populateAndInvokeGreaterThanEqual(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* cache) {
  FOREACH_GREATERTHANEQUAL_SPECIALIZATION(
      POPULATE_GREATERTHANEQUAL_SPECIALIZATION)

  cache->setSpecialization(
      Specialization::kUninitializedGreaterThanEqual,
      Specialization::kGreaterThanEqualGeneric);
  return greaterThanEqualGeneric(lhs, rhs, cache);
}

PyObject*
CompareCache::equal(PyObject* lhs, PyObject* rhs, CompareCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedEqual:
      return populateAndInvokeEqual(lhs, rhs, cache);
    case Specialization::kEqualGeneric:
      return equalGeneric(lhs, rhs, cache);
      FOREACH_EQUAL_SPECIALIZATION(DISPATCH_EQUAL_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in CompareCache::equal");
  }
}

PyObject*
CompareCache::notEqual(PyObject* lhs, PyObject* rhs, CompareCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedNotEqual:
      return populateAndInvokeNotEqual(lhs, rhs, cache);
    case Specialization::kNotEqualGeneric:
      return notEqualGeneric(lhs, rhs, cache);
      FOREACH_NOTEQUAL_SPECIALIZATION(DISPATCH_NOTEQUAL_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in CompareCache::notEqual");
  }
}

PyObject*
CompareCache::lessThan(PyObject* lhs, PyObject* rhs, CompareCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedLessThan:
      return populateAndInvokeLessThan(lhs, rhs, cache);
    case Specialization::kLessThanGeneric:
      return lessThanGeneric(lhs, rhs, cache);
      FOREACH_LESSTHAN_SPECIALIZATION(DISPATCH_LESSTHAN_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in CompareCache::lessThan");
  }
}

PyObject*
CompareCache::lessThanEqual(PyObject* lhs, PyObject* rhs, CompareCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedLessThanEqual:
      return populateAndInvokeLessThanEqual(lhs, rhs, cache);
    case Specialization::kLessThanEqualGeneric:
      return lessThanEqualGeneric(lhs, rhs, cache);
      FOREACH_LESSTHANEQUAL_SPECIALIZATION(
          DISPATCH_LESSTHANEQUAL_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in CompareCache::lessThanEqual");
  }
}

PyObject*
CompareCache::greaterThan(PyObject* lhs, PyObject* rhs, CompareCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedGreaterThan:
      return populateAndInvokeGreaterThan(lhs, rhs, cache);
    case Specialization::kGreaterThanGeneric:
      return greaterThanGeneric(lhs, rhs, cache);
      FOREACH_GREATERTHAN_SPECIALIZATION(DISPATCH_GREATERTHAN_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in CompareCache::greaterThan");
  }
}

PyObject* CompareCache::greaterThanEqual(
    PyObject* lhs,
    PyObject* rhs,
    CompareCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitializedGreaterThanEqual:
      return populateAndInvokeGreaterThanEqual(lhs, rhs, cache);
    case Specialization::kGreaterThanEqualGeneric:
      return greaterThanEqualGeneric(lhs, rhs, cache);
      FOREACH_GREATERTHANEQUAL_SPECIALIZATION(
          DISPATCH_GREATERTHANEQUAL_SPECIALIZATION)
    default:
      JIT_ABORT("Unexpected specialization in CompareCache::greaterThanEqual");
  }
}

CompareCache::CompareSpecialization CompareCache::specializedTypes() const {
  switch (getSpecialization()) {
    case Specialization::kUninitializedEqual:
    case Specialization::kUninitializedNotEqual:
    case Specialization::kUninitializedLessThan:
    case Specialization::kUninitializedLessThanEqual:
    case Specialization::kUninitializedGreaterThan:
    case Specialization::kUninitializedGreaterThanEqual:
      return CompareSpecialization{
          SpecializedType::kUninitialized,
          SpecializedType::kUninitialized,
          SpecializedType::kUninitialized};
    case Specialization::kEqualGeneric:
    case Specialization::kNotEqualGeneric:
    case Specialization::kLessThanGeneric:
    case Specialization::kLessThanEqualGeneric:
    case Specialization::kGreaterThanGeneric:
    case Specialization::kGreaterThanEqualGeneric:
      return CompareSpecialization{
          SpecializedType::kGeneric,
          SpecializedType::kGeneric,
          SpecializedType::kGeneric};
      FOREACH_COMPARE_SPECIALIZATION(COMPARE_SPECIALIZATION_TYPES_ENTRY)
  }
  JIT_ABORT("Unknown CompareCache specialization");
}

// One row per operand type ToBoolCache specializes on, in populate
// priority order. Each row is X(Name, Kind, Op, Fallback): Name becomes
// Specialization::k<Name>, Kind is the SpecializedType whose check guards
// the row, Op is the fast-path truthiness operation, and Fallback is the
// specialization to step down to once the row stops matching. Compact
// ints step down to general ints; every other row steps down to generic.
#define FOREACH_TO_BOOL_SPECIALIZATION(X)               \
  X(Bool, Bool, boolToBool, kGeneric)                   \
  X(CompactLong, CompactLong, compactLongToBool, kLong) \
  X(Long, Long, longToBool, kGeneric)                   \
  X(List, List, sizeToBool, kGeneric)                   \
  X(None, None, noneToBool, kGeneric)                   \
  X(Unicode, Unicode, sizeToBool, kGeneric)             \
  X(Set, Set, sizeToBool, kGeneric)                     \
  X(FrozenSet, FrozenSet, sizeToBool, kGeneric)         \
  X(Tuple, Tuple, sizeToBool, kGeneric)

enum class ToBoolCache::Specialization : uint8_t {
  kUninitialized,
  kGeneric,
#define DECLARE_TO_BOOL_SPECIALIZATION(NAME, KIND, OP, FALLBACK) k##NAME,
  FOREACH_TO_BOOL_SPECIALIZATION(DECLARE_TO_BOOL_SPECIALIZATION)
#undef DECLARE_TO_BOOL_SPECIALIZATION
};

ToBoolCache::ToBoolCache() : specialization_{Specialization::kUninitialized} {}

ToBoolCache::Specialization ToBoolCache::getSpecialization() const {
  return specialization_.load(std::memory_order_relaxed);
}

void ToBoolCache::setSpecialization(
    Specialization expected,
    Specialization desired) {
  if constexpr (kFreeThreadedBuild) {
    specialization_.compare_exchange_strong(
        expected, desired, std::memory_order_relaxed);
  } else {
    specialization_.store(desired, std::memory_order_relaxed);
  }
}

namespace {

PyObject* boolObject(bool value) {
  return Py_NewRef(value ? Py_True : Py_False);
}

PyObject* boolToBool(PyObject* obj) {
  return Py_NewRef(obj);
}

PyObject* compactLongToBool(PyObject* obj) {
  Py_ssize_t value = _PyLong_CompactValue(reinterpret_cast<PyLongObject*>(obj));
  return boolObject(value != 0);
}

PyObject* longToBool(PyObject* obj) {
  if (auto nb_bool = PyLong_Type.tp_as_number->nb_bool) {
    int result = nb_bool(obj);
    if (result < 0) {
      return nullptr;
    }
    return boolObject(result != 0);
  }
  int result = PyObject_IsTrue(obj);
  if (result < 0) {
    return nullptr;
  }
  return boolObject(result != 0);
}

PyObject* noneToBool(PyObject* /* obj */) {
  return Py_NewRef(Py_False);
}

// Exact lists, strings, sets, frozensets and tuples are truthy iff
// non-empty. The exact-type check already rules out subclasses, so the
// length slot cannot run user code.
PyObject* sizeToBool(PyObject* obj) {
  Py_ssize_t size = PyObject_Size(obj);
  if (size < 0) {
    return nullptr;
  }
  return boolObject(size != 0);
}

} // namespace

template <auto Current, auto Kind, auto Op, auto Fallback, auto ReDispatch>
PyObject* ToBoolCache::invokeSpecialized(PyObject* obj, ToBoolCache* cache) {
  constexpr CheckFn check = checkFor(Kind);
  if (check(obj)) {
    return Op(obj);
  }
  cache->setSpecialization(Current, Fallback);
  return ReDispatch(obj, cache);
}

PyObject* ToBoolCache::generic(PyObject* obj, ToBoolCache* /* cache */) {
  int result = PyObject_IsTrue(obj);
  if (result < 0) {
    return nullptr;
  }
  return boolObject(result != 0);
}

PyObject* ToBoolCache::populateAndInvoke(PyObject* obj, ToBoolCache* cache) {
#define POPULATE_TO_BOOL_SPECIALIZATION(NAME, KIND, OP, FALLBACK)   \
  if (constexpr CheckFn check = checkFor(SpecializedType::k##KIND); \
      check(obj)) {                                                 \
    cache->setSpecialization(                                       \
        ToBoolCache::Specialization::kUninitialized,                \
        ToBoolCache::Specialization::k##NAME);                      \
    return invoke(obj, cache);                                      \
  }
  FOREACH_TO_BOOL_SPECIALIZATION(POPULATE_TO_BOOL_SPECIALIZATION)
#undef POPULATE_TO_BOOL_SPECIALIZATION

  cache->setSpecialization(
      Specialization::kUninitialized, Specialization::kGeneric);
  return generic(obj, cache);
}

PyObject* ToBoolCache::invoke(PyObject* obj, ToBoolCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitialized:
      return populateAndInvoke(obj, cache);
    case Specialization::kGeneric:
      return generic(obj, cache);
#define DISPATCH_TO_BOOL_SPECIALIZATION(NAME, KIND, OP, FALLBACK) \
  case Specialization::k##NAME:                                   \
    return invokeSpecialized<                                     \
        Specialization::k##NAME,                                  \
        SpecializedType::k##KIND,                                 \
        OP,                                                       \
        Specialization::FALLBACK,                                 \
        &ToBoolCache::invoke>(obj, cache);
      FOREACH_TO_BOOL_SPECIALIZATION(DISPATCH_TO_BOOL_SPECIALIZATION)
#undef DISPATCH_TO_BOOL_SPECIALIZATION
  }
  JIT_ABORT("Unknown ToBoolCache specialization");
}

SpecializedType ToBoolCache::specializedType() const {
  switch (getSpecialization()) {
    case Specialization::kUninitialized:
      return SpecializedType::kUninitialized;
    case Specialization::kGeneric:
      return SpecializedType::kGeneric;
#define TO_BOOL_SPECIALIZATION_TYPE_ENTRY(NAME, KIND, OP, FALLBACK) \
  case Specialization::k##NAME:                                     \
    return SpecializedType::k##KIND;
      FOREACH_TO_BOOL_SPECIALIZATION(TO_BOOL_SPECIALIZATION_TYPE_ENTRY)
#undef TO_BOOL_SPECIALIZATION_TYPE_ENTRY
  }
  JIT_ABORT("Unknown ToBoolCache specialization");
}

ContainsCache::Specialization ContainsCache::getSpecialization() const {
  return specialization_.load(std::memory_order_relaxed);
}

void ContainsCache::setSpecialization(
    Specialization expected,
    Specialization desired) {
  if constexpr (kFreeThreadedBuild) {
    specialization_.compare_exchange_strong(
        expected, desired, std::memory_order_relaxed);
  } else {
    specialization_.store(desired, std::memory_order_relaxed);
  }
}

// Fast paths for ContainsCache, mirroring the ones CompareBool codegen emits
// for statically known container types. Each takes (container, needle) and
// returns -1 on error, 0/1 otherwise. The set path uses the set sequence
// slot rather than PySet_Contains, which skips the fallback for set keys,
// e.g. `{1} in {frozenset({1})}`.
static inline int containsUnicode(PyObject* container, PyObject* needle) {
  return PyUnicode_Contains(container, needle);
}

static inline int containsDict(PyObject* container, PyObject* needle) {
  return PyDict_Contains(container, needle);
}

static inline int containsSet(PyObject* container, PyObject* needle) {
  return PySet_Type.tp_as_sequence->sq_contains(container, needle);
}

template <
    auto Current,
    auto ContainerKind,
    auto Op,
    auto Fallback,
    auto ReDispatch>
int ContainsCache::invokeSpecialized(
    PyObject* needle,
    PyObject* container,
    ContainsCache* cache) {
  constexpr CheckFn containerCheck = checkFor(ContainerKind);
  if (containerCheck(container)) {
    return Op(container, needle);
  }

  cache->setSpecialization(Current, Fallback);
  return ReDispatch(needle, container, cache);
}

int ContainsCache::containsGeneric(
    PyObject* needle,
    PyObject* container,
    ContainsCache* /* cache */) {
  return PySequence_Contains(container, needle);
}

int ContainsCache::populateAndInvoke(
    PyObject* needle,
    PyObject* container,
    ContainsCache* cache) {
  if (checkUnicode(container)) {
    cache->setSpecialization(
        Specialization::kUninitialized, Specialization::kUnicode);
    return contains(needle, container, cache);
  }
  if (checkDict(container)) {
    cache->setSpecialization(
        Specialization::kUninitialized, Specialization::kDict);
    return contains(needle, container, cache);
  }
  if (checkSet(container)) {
    cache->setSpecialization(
        Specialization::kUninitialized, Specialization::kSet);
    return contains(needle, container, cache);
  }
  if (checkFrozenSet(container)) {
    cache->setSpecialization(
        Specialization::kUninitialized, Specialization::kFrozenSet);
    return contains(needle, container, cache);
  }

  cache->setSpecialization(
      Specialization::kUninitialized, Specialization::kGeneric);
  return containsGeneric(needle, container, cache);
}

int ContainsCache::contains(
    PyObject* needle,
    PyObject* container,
    ContainsCache* cache) {
  switch (cache->getSpecialization()) {
    case Specialization::kUninitialized:
      return populateAndInvoke(needle, container, cache);
    case Specialization::kGeneric:
      return containsGeneric(needle, container, cache);
    case Specialization::kUnicode:
      return invokeSpecialized<
          Specialization::kUnicode,
          SpecializedType::kUnicode,
          containsUnicode,
          Specialization::kGeneric,
          &ContainsCache::contains>(needle, container, cache);
    case Specialization::kDict:
      return invokeSpecialized<
          Specialization::kDict,
          SpecializedType::kDict,
          containsDict,
          Specialization::kGeneric,
          &ContainsCache::contains>(needle, container, cache);
    case Specialization::kSet:
      return invokeSpecialized<
          Specialization::kSet,
          SpecializedType::kSet,
          containsSet,
          Specialization::kGeneric,
          &ContainsCache::contains>(needle, container, cache);
    case Specialization::kFrozenSet:
      return invokeSpecialized<
          Specialization::kFrozenSet,
          SpecializedType::kFrozenSet,
          containsSet,
          Specialization::kGeneric,
          &ContainsCache::contains>(needle, container, cache);
    default:
      JIT_ABORT("Unexpected specialization in ContainsCache::contains");
  }
}

int ContainsCache::notContains(
    PyObject* needle,
    PyObject* container,
    ContainsCache* cache) {
  int result = contains(needle, container, cache);
  return result < 0 ? -1 : !result;
}

ContainsCache::ContainsSpecialization ContainsCache::specializedTypes() const {
  switch (getSpecialization()) {
    case Specialization::kUninitialized:
      return ContainsSpecialization{
          SpecializedType::kUninitialized, SpecializedType::kUninitialized};
    case Specialization::kGeneric:
      return ContainsSpecialization{
          SpecializedType::kGeneric, SpecializedType::kGeneric};
    case Specialization::kUnicode:
      return ContainsSpecialization{
          SpecializedType::kUnicode, SpecializedType::kBool};
    case Specialization::kDict:
      return ContainsSpecialization{
          SpecializedType::kDict, SpecializedType::kBool};
    case Specialization::kSet:
      return ContainsSpecialization{
          SpecializedType::kSet, SpecializedType::kBool};
    case Specialization::kFrozenSet:
      return ContainsSpecialization{
          SpecializedType::kFrozenSet, SpecializedType::kBool};
  }
  JIT_ABORT("Unknown ContainsCache specialization");
}

void notifyICsTypeChanged(BorrowedRef<PyTypeObject> type) {
  ac_watcher.typeChanged(type);
  ac_descr_watcher.typeChanged(
      type, [](AttributeCache* cache, BorrowedRef<PyTypeObject> tp) {
        cache->descrTypeChanged(tp);
      });
  ltac_watcher.typeChanged(type);
  lm_watcher.typeChanged(type);
  ltm_watcher.typeChanged(type);
}

std::optional<hir::Type> specializedTypeToHirType(SpecializedType type) {
  switch (type) {
    case SpecializedType::kCompactLong:
      return hir::TLongCompact;
    case SpecializedType::kLong:
      return hir::TLongExact;
    case SpecializedType::kUnicode:
      return hir::TUnicodeExact;
    case SpecializedType::kFloat:
      return hir::TFloatExact;
    case SpecializedType::kList:
      return hir::TListExact;
    case SpecializedType::kTuple:
      return hir::TTupleExact;
    case SpecializedType::kComplex:
      return hir::TComplexExact;
    case SpecializedType::kSet:
      return hir::TSetExact;
    case SpecializedType::kDict:
      return hir::TDictExact;
    case SpecializedType::kBool:
      // Only comparison specializations produce bools; no binary-op row uses
      // this, so mapping it here is unreachable for binary ops.
      return hir::TBool;
    case SpecializedType::kNone:
      return hir::TNoneType;
    case SpecializedType::kFrozenSet:
      return hir::TFrozenSetExact;
    default:
      return std::nullopt;
  }
}

} // namespace cinderx::jit
