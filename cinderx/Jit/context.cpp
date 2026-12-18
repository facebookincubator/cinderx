// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/context.h"

#include "internal/pycore_interp.h"
#include "internal/pycore_object.h"
#include "internal/pycore_pystate.h"

#include "cinderx/Common/dict.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/watchers.h"
#include "cinderx/Jit/code_patcher.h"
#include "cinderx/Jit/compilation_lock.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/eligibility.h"
#include "cinderx/Jit/nested_compile.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/StaticPython/classloader.h"
#include "cinderx/module_state.h"
#include "cinderx/python_runtime.h"

#include <algorithm>
#include <optional>
#include <utility>

namespace cinderx::jit {

namespace {

PyModuleDef* findBuiltinsModule() {
  // We want to check the exact function address, rather than relying on modules
  // which can be mutated.  First find builtins, which we have to do a search
  // for because PyEval_GetBuiltins() returns the module dict.
  BorrowedRef<> mods =
      CI_INTERP_IMPORT_FIELD(_PyInterpreterState_GET(), modules_by_index);
  for (Py_ssize_t i = 0; i < PyList_GET_SIZE(mods); i++) {
    BorrowedRef<> cur = PyList_GET_ITEM(mods.get(), i);
    if (Py_IsNone(cur)) {
      continue;
    }
    PyModuleDef* def = PyModule_GetDef(cur);
    if (def == nullptr) {
      PyErr_Clear();
      continue;
    }
    if (std::strcmp(def->m_name, "builtins") == 0) {
      return def;
    }
  }
  return nullptr;
}

#ifndef ENABLE_PREFORK_MODEL
void collectAndClearInlineCacheStats(
    InlineCacheStats& stats,
    const std::vector<InlineCacheSite>& sites,
    InlineCacheSite::Kind kind) {
  for (const auto& site : sites) {
    if (site.kind != kind) {
      continue;
    }
    auto collect = [&stats](auto* cache) {
      if (cache->cacheStats() == nullptr) {
        return;
      }
      stats.push_back(*cache->cacheStats());
      cache->clearCacheStats();
    };
    if (kind == InlineCacheSite::Kind::kLoadMethod) {
      collect(site.cache.load_method);
    } else {
      JIT_DCHECK(
          kind == InlineCacheSite::Kind::kLoadTypeMethod,
          "unsupported inline cache stats kind");
      collect(site.cache.load_type_method);
    }
  }
}
#endif

// Indexes of the locals in the innermost frame of `meta` that hold its guilty
// value.
std::vector<size_t> guiltyLocals(const DeoptMetadata& meta) {
  std::vector<size_t> locals;
  if (meta.guilty_value == -1) {
    return locals;
  }
  const DeoptFrameMetadata& frame = meta.innermostFrame();
  for (size_t i = 0; i < frame.localsplus.size(); ++i) {
    if (frame.localsplus[i] == meta.guilty_value) {
      locals.push_back(i);
    }
  }
  return locals;
}

// Whether `meta` is a profile guard in `code` whose guilty value is held by one
// of `locals`.
bool guardsAnyLocal(
    const DeoptMetadata& meta,
    BorrowedRef<PyCodeObject> code,
    const std::vector<size_t>& locals) {
  if (meta.reason != DeoptReason::kGuardFailure || meta.guilty_value == -1) {
    return false;
  }
  const DeoptFrameMetadata& frame = meta.innermostFrame();
  if (frame.code() != code || !frame.profile_cause().has_value()) {
    return false;
  }
  return std::any_of(locals.begin(), locals.end(), [&](size_t i) {
    return i < frame.localsplus.size() &&
        frame.localsplus[i] == meta.guilty_value;
  });
}

} // namespace

PyObject* yieldFromValue(
    GenDataFooter* gen_footer,
    const GenYieldPoint* yield_point) {
  return yield_point->isYieldFrom()
      ? reinterpret_cast<PyObject*>(
            *(reinterpret_cast<uint64_t*>(gen_footer) +
              yield_point->yieldFromOffset()))
      : nullptr;
}

void Builtins::init() {
  ThreadedCompileGILHolder gil;
  auto guard = std::lock_guard{mtx_};
  if (is_initialized_) {
    return;
  }
  PyModuleDef* builtins = findBuiltinsModule();
  JIT_CHECK(builtins != nullptr, "Could not find builtins module");

  auto add = [this](const std::string& name, PyMethodDef* meth) {
    cfunc_to_name_[meth] = name;
    name_to_cfunc_[name] = meth;
  };
  // Find all free functions.
  for (PyMethodDef* fdef = builtins->m_methods; fdef->ml_name != nullptr;
       fdef++) {
    add(fdef->ml_name, fdef);
  }
  // Find all methods on types.
  PyTypeObject* types[] = {
      &PyDict_Type,
      &PyList_Type,
      &PyTuple_Type,
      &PyUnicode_Type,
  };
  for (auto type : types) {
    for (PyMethodDef* fdef = type->tp_methods; fdef->ml_name != nullptr;
         fdef++) {
      add(fmt::format("{}.{}", type->tp_name, fdef->ml_name), fdef);
    }
  }
  // Only mark as initialized after everything is done to avoid concurrent
  // reads of an unfinished map.
  is_initialized_ = true;
}

bool Builtins::isInitialized() const {
  return is_initialized_;
}

std::optional<std::string> Builtins::find(PyMethodDef* meth) const {
  auto result = cfunc_to_name_.find(meth);
  if (result == cfunc_to_name_.end()) {
    return std::nullopt;
  }
  return result->second;
}

std::optional<PyMethodDef*> Builtins::find(const std::string& name) const {
  auto result = name_to_cfunc_.find(name);
  if (result == name_to_cfunc_.end()) {
    return std::nullopt;
  }
  return result->second;
}

std::mutex Context::reverse_index_mutex_;
std::map<uintptr_t, CompiledFunctionData*> Context::code_owner_index_;

Context::Context(WatcherState& watcher_state)
    : str_build_class_(Ref<>::create(&_Py_ID(__build_class__))),
      watcher_state_{watcher_state} {
#if PY_VERSION_HEX >= 0x030E0000
  for (int i = 0; i < NUM_COMMON_CONSTANTS; i++) {
    JIT_CHECK(Ci_common_consts[i] != nullptr, "common_consts[{}] is null", i);
    common_constant_types_.emplace_back(
        hir::Type::fromObject(Ci_common_consts[i]));
  }
#endif
}

Context::~Context() {
  std::optional<FreeThreadedJITEntrypointGuard> guard;
  if (!isWorldStopped()) {
    guard.emplace();
  }
  std::vector<Ref<CompiledFunctionData>> indexed_data;
  std::vector<CompiledFunctionData*> detached;
  withLock(reverse_index_mutex_, [&]() {
    for (auto& [address, data] : code_owner_index_) {
      if (data->jit_to_jit_owner == this) {
        indexed_data.push_back(Ref<CompiledFunctionData>::create(data));
        detached.push_back(data);
      }
    }
  });
  retireJitToJitCodeBatch(detached);

  // Do this first, while everything the release path re-enters - lookups,
  // forgetCompiledFunction(), the nested-compile maps - is still intact.
  releaseFunctionCompileRefs();
#ifdef ENABLE_CODE_OBJECT_GC
  auto owned_codes = std::move(code_compilations_);
  code_compilations_.clear();
  compiled_entries_.clear();
  compiled_codes_.clear();
  retired_compiled_codes_.clear();
#else
  // Code objects outlive the Context, so their back-pointers into
  // nested_compile_data_ have to be dropped before it's destroyed.
  for (auto& [code, data] : nested_compile_data_) {
    unpublishNestedCompileData(data.get());
  }

#endif

  // Clear all of the CompiledFunctions before destroying context-owned stable
  // storage.
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
#ifdef ENABLE_CODE_OBJECT_GC
  for (auto& [_, compiles] : owned_codes) {
    for (auto& compiled : compiles) {
      compiled->clear(CompiledFunction::ClearReason::kContextFinalizing);
    }
  }
#else
  forEachCompiledFunction([](BorrowedRef<CompiledFunction> compiled) {
    compiled->clear(CompiledFunction::ClearReason::kContextFinalizing);
  });
#endif

  for (auto& compiled : orphaned_compiled_codes_) {
    compiled->clear(CompiledFunction::ClearReason::kContextFinalizing);
  }

  // The deferred map's keys hold owning references to module dicts (the code's
  // globals/builtins captured in OwnedCompilationKey).  During interpreter
  // finalization those dicts may already have been GC-untracked by the runtime
  // while our map still holds the last reference.  Letting the map's destructor
  // decref them would re-run PyObject_GC_UnTrack on an already-untracked object
  // and crash.  Since the process is exiting, intentionally leak the keys
  // instead of releasing them.  Outside of finalization the normal map
  // destruction releases them.
  //
  // The values are left alone.  A CompiledFunctionData is ours rather than the
  // runtime's, so destroying it is safe this late, and it is what hands the
  // code buffer back to the allocator.  Releasing it here instead would leak
  // every compile that no generation-2 GC reached -- which is all of them for a
  // process that de-opts during finalization and then exits.
  if (Py_IsFinalizing()) {
    for (auto& entry : deferred_compiled_data_) {
      OwnedCompilationKey& key = const_cast<OwnedCompilationKey&>(entry.first);
      (void)key.code.release();
      (void)key.builtins.release();
      (void)key.globals.release();
    }
  }
  for (auto& data : indexed_data) {
    data->releaseRuntimeResources();
    data->owner = nullptr;
    data->releaseRuntimeReferences();
  }
}

void Context::mlockProfilerDependencies() {
#if !defined(WIN32) && defined(ENABLE_PREFORK_MODEL)
  JITCompilationLock lock;
  for (auto& codert : stable_storage_.codeRuntimes()) {
    if (codert.isCleared()) {
      continue;
    }
    PyCodeObject* code = codert.code().get();
    if (code == nullptr) {
      continue;
    }
    ::mlock(code, sizeof(PyCodeObject));
    ::mlock(code->co_qualname, Py_SIZE(code->co_qualname));
  }
  stable_storage_.codeRuntimes().mlock();
#endif
}

Ref<> Context::pageInProfilerDependencies() {
  std::vector<Ref<>> qualname_refs;
  // We want to force the OS to page in the memory on the
  // code_rt->code->qualname path and keep the compiler from optimizing away
  // the code to do so. There are probably more efficient ways of doing this
  // but perf isn't a major concern.
  {
    JITCompilationLock lock;
#ifdef ENABLE_PREFORK_MODEL
    for (auto& code_rt : stable_storage_.codeRuntimes()) {
      if (code_rt.isCleared()) {
        continue;
      }
      BorrowedRef<> qualname = code_rt.code()->co_qualname;
      if (qualname == nullptr) {
        continue;
      }
      qualname_refs.push_back(Ref<>::create(qualname));
    }
#else
    forEachCompiledFunction([&](BorrowedRef<CompiledFunction> compiled) {
      CodeRuntime* code_rt = compiled->runtime();
      if (code_rt == nullptr || code_rt->isCleared()) {
        return;
      }
      BorrowedRef<> qualname = code_rt->code()->co_qualname;
      if (qualname != nullptr) {
        qualname_refs.push_back(Ref<>::create(qualname));
      }
    });
#endif
  }

  Ref<> qualnames = Ref<>::steal(PyList_New(qualname_refs.size()));
  if (qualnames == nullptr) {
    return nullptr;
  }
  for (Py_ssize_t i = 0; i < qualname_refs.size(); i++) {
    if (PyList_SetItem(qualnames, i, qualname_refs[i].release()) < 0) {
      return nullptr;
    }
  }
  return qualnames;
}

void** Context::findFunctionEntryCache(BorrowedRef<PyCodeObject> code) {
  auto result = function_entry_caches_.emplace(
      std::piecewise_construct,
      std::forward_as_tuple(code),
      std::forward_as_tuple());
  if (result.second) {
    result.first->second.ptr = pointer_caches_.allocate();
    // _PyClassLoader_HasPrimitiveArgs doesn't work well in multi-threaded
    // compile in 3.12+ due to access of a dictionary with non-key strings.
    // We fix this up post-compile in the multi-threaded case.
    if (!ThreadedCompileContext::compileRunning() &&
        _PyClassLoader_HasPrimitiveArgs(code)) {
      result.first->second.arg_info = Ref<_PyTypedArgsInfo>::steal(
          _PyClassLoader_GetTypedArgsInfo(code, 1));
    }
  }
  return result.first->second.ptr;
}

void Context::clearFunctionEntryCache(BorrowedRef<PyCodeObject> code) {
  function_entry_caches_.erase(code);
}

#ifndef ENABLE_CODE_OBJECT_GC
NestedCompileData* Context::getOrCreateNestedCompileData(
    BorrowedRef<> module_name,
    BorrowedRef<PyCodeObject> code,
    JitEligibility eligibility) {
  JITCompilationLock lock;
  auto [it, inserted] = nested_compile_data_.try_emplace(code, nullptr);
  if (inserted) {
    it->second =
        std::make_unique<NestedCompileData>(module_name, code, eligibility);
    // Make it reachable from the code object itself, so that every path that
    // creates a function from this code can find it.
    publishNestedCompileData(it->second.get());
  } else {
    it->second->setEligibility(eligibility);
  }
  auto outer_it = code_outer_funcs_.find(code);
  if (outer_it != code_outer_funcs_.end() &&
      outer_it->second->func_code == code) {
    it->second->markOwnsCodeOuterFuncEntry();
  }
  return it->second.get();
}

NestedCompileData* Context::findNestedCompileData(
    BorrowedRef<PyCodeObject> code) {
  JITCompilationLock lock;
  auto it = nested_compile_data_.find(code);
  return it == nested_compile_data_.end() ? nullptr : it->second.get();
}

void Context::eraseNestedCompileData(BorrowedRef<PyCodeObject> code) {
  JITCompilationLock lock;
  auto it = nested_compile_data_.find(code);
  if (it == nested_compile_data_.end()) {
    return;
  }
  unpublishNestedCompileData(it->second.get());
  // The anchor index points at the entry, so it has to let go first.
  unanchorNestedCompile(*it->second);
  // Pull the node out and then let the NestedCompileData get freed
  auto node = nested_compile_data_.extract(it);
}

BorrowedRef<PyFunctionObject> Context::nestedCompileAnchor(
    BorrowedRef<PyCodeObject> code,
    BorrowedRef<PyFunctionObject> func) {
  auto it = code_outer_funcs_.find(code);
  return it != code_outer_funcs_.end() ? it->second : func;
}

void Context::refreshNestedCompileData(ModuleState& state) {
  JITCompilationLock lock;
  for (auto& [code, data] : nested_compile_data_) {
    data->setEligibility(
        getCompilationEligibility(state, data->moduleName(), data->code()));
  }
}

#endif // !ENABLE_CODE_OBJECT_GC

// See comments in findFunctionEntryCache.
void Context::fixupFunctionEntryCachePostMultiThreadedCompile() {
  for (auto& entry : function_entry_caches_) {
    BorrowedRef<PyCodeObject> code{entry.first};
    if (entry.second.arg_info.get() == nullptr &&
        _PyClassLoader_HasPrimitiveArgs(code)) {
      entry.second.arg_info = Ref<_PyTypedArgsInfo>::steal(
          _PyClassLoader_GetTypedArgsInfo(code, 1));
    }
  }
}

bool Context::hasFunctionEntryCache(BorrowedRef<PyCodeObject> code) const {
  return function_entry_caches_.contains(code);
}

_PyTypedArgsInfo* Context::findFunctionPrimitiveArgInfo(
    BorrowedRef<PyCodeObject> code) {
  auto cache = function_entry_caches_.find(code);
  if (cache == function_entry_caches_.end()) {
    return nullptr;
  }
  return cache->second.arg_info.get();
}

void Context::recordDeopt(
    CodeRuntime* code_runtime,
    std::size_t idx,
    BorrowedRef<> guilty_value) {
  withLock(deopt_stats_mutex_, [&]() {
    DeoptStat& stat = deopt_stats_[code_runtime][idx];
    stat.count++;
    if (guilty_value != nullptr) {
      stat.types.recordType(Py_TYPE(guilty_value));
    }
  });
}

const DeoptStat* Context::deoptStat(
    const CodeRuntime* code_runtime,
    std::size_t deopt_idx) const {
  auto map_it = deopt_stats_.find(code_runtime);
  if (map_it == deopt_stats_.end()) {
    return nullptr;
  }
  auto stat_it = map_it->second.find(deopt_idx);
  if (stat_it == map_it->second.end()) {
    return nullptr;
  }
  return &stat_it->second;
}

void Context::clearDeoptStats() {
  withLock(deopt_stats_mutex_, [&]() { deopt_stats_.clear(); });
}

#ifndef ENABLE_PREFORK_MODEL
InlineCacheStats Context::getAndClearInlineCacheStats(
    InlineCacheSite::Kind kind) {
  JITCompilationLock lock;
  InlineCacheStats stats;
  std::unordered_set<const CompiledFunctionData*> visited;
  auto collect = [&](const CompiledFunctionData* data) {
    if (visited.insert(data).second) {
      collectAndClearInlineCacheStats(
          stats, data->stable_storage->inlineCacheSites(), kind);
    }
  };
  forEachCompiledFunction([&](BorrowedRef<CompiledFunction> compiled) {
    if (compiled->runtime() == nullptr || compiled->runtime()->isCleared()) {
      return;
    }
    collect(compiled->data());
  });
  for (auto& compiled : orphaned_compiled_codes_) {
    if (compiled->runtime() == nullptr || compiled->runtime()->isCleared()) {
      continue;
    }
    collect(compiled->data());
  }
  withLock(deferred_compile_data_mutex_, [&]() {
    for (auto& entry : deferred_compiled_data_) {
      collect(entry.second.get());
    }
  });
  return stats;
}
#endif

InlineCacheStats Context::getAndClearLoadMethodCacheStats() {
#ifdef ENABLE_PREFORK_MODEL
  return stable_storage_.getAndClearLoadMethodCacheStats();
#else
  return getAndClearInlineCacheStats(InlineCacheSite::Kind::kLoadMethod);
#endif
}

InlineCacheStats Context::getAndClearLoadTypeMethodCacheStats() {
#ifdef ENABLE_PREFORK_MODEL
  return stable_storage_.getAndClearLoadTypeMethodCacheStats();
#else
  return getAndClearInlineCacheStats(InlineCacheSite::Kind::kLoadTypeMethod);
#endif
}

void Context::setGuardFailureCallback(Context::GuardFailureCallback cb) {
  guard_failure_callback_ = cb;
}

bool Context::guardFailed(
    CodeRuntime* code_runtime,
    const DeoptMetadata& deopt_meta) {
  if (guard_failure_callback_) {
    guard_failure_callback_(deopt_meta);
  }
  const DeoptFrameMetadata& frame_meta = deopt_meta.innermostFrame();
  std::optional<BCIndex> profile_cause = frame_meta.profile_cause();
  if (!profile_cause.has_value()) {
    return false;
  }
  BorrowedRef<CompiledFunctionData> compilation_data =
      code_runtime->compilationData();
  if (compilation_data == nullptr ||
      compilation_data->profile_collector == nullptr) {
    return false;
  }
  BorrowedRef<PyCodeObject> code = frame_meta.code();
  ProfileLocation location{code, *profile_cause};
  ProfileCollector& collector = *compilation_data->profile_collector;
  const bool was_removed = collector.isRemoved(location);
  const uint32_t count = collector.recordGuardFailure(location);
  if (!was_removed) {
    // The profiled type of the guarded local is stale too, so also drop the
    // entries behind every other profile guard on that local.
    std::vector<size_t> locals = guiltyLocals(deopt_meta);
    if (!locals.empty()) {
      for (const DeoptMetadata& other : code_runtime->deoptMetadatas()) {
        if (guardsAnyLocal(other, code, locals)) {
          collector.remove(
              ProfileLocation{code, *other.innermostFrame().profile_cause()});
        }
      }
    }
  }
  return getConfig().recompile_threshold != 0 &&
      count >= kProfileGuardFailureThreshold && !PyErr_Occurred();
}

void Context::clearGuardFailureCallback() {
  guard_failure_callback_ = nullptr;
}

void Context::releaseReferences() {
#ifdef ENABLE_PREFORK_MODEL
  // Walked without the compilation lock: this only runs from jit::finalize(),
  // after the compile workers have been joined and background compiles
  // drained, so nothing allocates CodeRuntimes any more.
  for (auto& code_rt : stable_storage_.codeRuntimes()) {
    if (code_rt.isCleared()) {
      continue;
    }
    code_rt.releaseReferences();
  }
#else
  // CodeRuntime owns the compilation identity objects through its reference
  // set, but CompiledFunction::~CompiledFunction() reads the corresponding
  // borrowed fields when it defers CompiledFunctionData destruction. Keep the
  // identities alive until after the temporary CompiledFunction references
  // below have been released. The declaration order is intentional: locals
  // are destroyed in reverse order.
  std::vector<OwnedCompilationKey> compilation_keys;
  std::vector<Ref<CompiledFunction>> compiled_functions;
  compilation_keys.reserve(
      compiled_codes_.size() + retired_compiled_codes_.size() +
      orphaned_compiled_codes_.size());
  compiled_functions.reserve(
      compiled_codes_.size() + retired_compiled_codes_.size() +
      orphaned_compiled_codes_.size());
  forEachCompiledFunction([&](BorrowedRef<CompiledFunction> compiled) {
    CodeRuntime* runtime = compiled->runtime();
    if (runtime != nullptr && !runtime->isCleared()) {
      compilation_keys.emplace_back(
          Ref<>::create(runtime->code()),
          Ref<>::create(runtime->builtins()),
          Ref<>::create(runtime->globals()));
    }
    compiled_functions.emplace_back(Ref<CompiledFunction>::create(compiled));
  });
  for (auto& compiled : orphaned_compiled_codes_) {
    CodeRuntime* runtime = compiled->runtime();
    if (runtime != nullptr && !runtime->isCleared()) {
      compilation_keys.emplace_back(
          Ref<>::create(runtime->code()),
          Ref<>::create(runtime->builtins()),
          Ref<>::create(runtime->globals()));
    }
    compiled_functions.emplace_back(
        Ref<CompiledFunction>::create(compiled.get()));
  }
  for (auto& compiled : compiled_functions) {
    if (compiled->runtime() != nullptr && !compiled->runtime()->isCleared()) {
      compiled->runtime()->releaseReferences();
    }
  }
  for (auto& [_, completed] : completed_compiles_) {
    CodeRuntime* runtime = completed.first.runtime;
    if (runtime != nullptr && !runtime->isCleared()) {
      runtime->releaseReferences();
    }
  }
  std::vector<Ref<CompiledFunctionData>> deferred;
  withLock(deferred_compile_data_mutex_, [&]() {
    deferred.reserve(deferred_compiled_data_.size());
    for (auto& [_, data] : deferred_compiled_data_) {
      deferred.emplace_back(Ref<CompiledFunctionData>::create(data.get()));
    }
  });
  for (auto& data : deferred) {
    if (data->runtime != nullptr && !data->runtime->isCleared()) {
      data->runtime->releaseReferences();
    }
  }
#endif
  type_deopt_patchers_.clear();
}

#ifdef ENABLE_PREFORK_MODEL
StableStorage& Context::stableStorage() {
  return stable_storage_;
}
#endif

const Builtins& Context::builtins() {
  // Lock-free fast path followed by single-lock slow path during
  // initialization.
  if (!builtins_.isInitialized()) {
    builtins_.init();
  }
  return builtins_;
}

void Context::unwatch(TypeDeoptPatcher* patcher) {
  JITCompilationLock lock;
  type_deopt_patchers_[patcher->type()].erase(patcher);
  // Mirror unwatchFunc(): a released patcher must not leave a deferred watch
  // behind, or watchPendingTypes() would read it through the default validator
  // and patch it when validation fails.
  if (auto it = pending_watches_.find(patcher->type());
      it != pending_watches_.end()) {
    std::erase_if(it->second, [&](const PendingTypeWatch& watch) {
      return watch.patcher == patcher;
    });
  }
}

void Context::watchType(
    BorrowedRef<PyTypeObject> type,
    TypeDeoptPatcher* patcher,
    TypeWatchValidator validate) {
  JITCompilationLock lock;
  type_deopt_patchers_[type].emplace(patcher);
  // We require the interpreter state in order to watch types
  if (ThreadedCompileContext::compileRunning()) {
    pending_watches_[type].emplace_back(patcher, std::move(validate));
    return;
  }

  JIT_CHECK(
      watcher_state_.watchType(type) == 0,
      "Failed to watch type {}",
      type->tp_name);
}

BorrowedRef<> Context::strBuildClass() {
  return str_build_class_.get();
}

void Context::watchPendingTypes() {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  JITCompilationLock lock;
  for (auto& [type, watches] : pending_watches_) {
    auto it = type_deopt_patchers_.find(type);
    if (it == type_deopt_patchers_.end()) {
      continue;
    }
    std::unordered_set<TypeDeoptPatcher*>& patchers = it->second;
    for (auto& watch : watches) {
      // notifyTypeModified() drops a patcher once it patches it, and patching
      // clears state the validator would read, so only patchers still
      // registered are validated.
      if (!patchers.contains(watch.patcher)) {
        continue;
      }
      // The type may have been modified after the compile checked its
      // assumptions but before the watch could be installed, in which case
      // the watch would never fire for that change. Eagerly deopt instead.
      if (watch.validate && !watch.validate()) {
        if (watch.patcher->isLinked() && !watch.patcher->isPatched()) {
          watch.patcher->patch();
        }
        patchers.erase(watch.patcher);
      }
    }
    if (patchers.empty()) {
      type_deopt_patchers_.erase(it);
      continue;
    }
    JIT_CHECK(
        watcher_state_.watchType(type) == 0,
        "Failed to watch pending type {}",
        type->tp_name);
  }
  pending_watches_.clear();
}

void Context::notifyTypeModified(
    BorrowedRef<PyTypeObject> lookup_type,
    BorrowedRef<PyTypeObject> new_type) {
  notifyICsTypeChanged(lookup_type);

  JITCompilationLock lock;
  auto it = type_deopt_patchers_.find(lookup_type);
  if (it == type_deopt_patchers_.end()) {
    return;
  }

  std::unordered_set<TypeDeoptPatcher*> remaining_patchers;
  for (TypeDeoptPatcher* patcher : it->second) {
    if (!patcher->maybePatch(new_type)) {
      remaining_patchers.emplace(patcher);
    }
  }

  if (remaining_patchers.empty()) {
    type_deopt_patchers_.erase(it);
    // don't unwatch type; other watchers may still be watching it
  } else {
    it->second = std::move(remaining_patchers);
  }
}

void Context::watchFunc(
    BorrowedRef<PyFunctionObject> func,
    FuncCodeDeoptPatcher* patcher,
    FuncWatchValidator validate) {
  JITCompilationLock lock;
  func_deopt_patchers_[func].emplace(patcher);
  // No interpreter state is needed for the deopt itself, so unlike a type
  // watch it is installed immediately. Only the validator is deferred when
  // compiling on a background thread.
  if (ThreadedCompileContext::compileRunning()) {
    pending_func_watches_.emplace_back(func, patcher, std::move(validate));
  }
}

void Context::unwatchFunc(FuncCodeDeoptPatcher* patcher) {
  JITCompilationLock lock;
  auto it = func_deopt_patchers_.find(patcher->func());
  if (it != func_deopt_patchers_.end()) {
    it->second.erase(patcher);
  }
  std::erase_if(pending_func_watches_, [&](const PendingFuncWatch& watch) {
    return watch.patcher == patcher;
  });
}

void Context::watchPendingFuncs() {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  JITCompilationLock lock;
  for (auto& watch : pending_func_watches_) {
    // The code may have been swapped after the compile checked it but before
    // the watch was installed, in which case the watch would never fire for
    // that change. Eagerly deopt instead.
    if (watch.validate && !watch.validate()) {
      if (watch.patcher->isLinked() && !watch.patcher->isPatched()) {
        watch.patcher->patch();
      }
      if (auto it = func_deopt_patchers_.find(watch.func);
          it != func_deopt_patchers_.end()) {
        it->second.erase(watch.patcher);
        if (it->second.empty()) {
          func_deopt_patchers_.erase(it);
        }
      }
    }
  }
  pending_func_watches_.clear();
}

void Context::notifyFuncModified(BorrowedRef<PyFunctionObject> func) {
  JITCompilationLock lock;
  auto it = func_deopt_patchers_.find(func);
  if (it == func_deopt_patchers_.end()) {
    return;
  }

  for (FuncCodeDeoptPatcher* patcher : it->second) {
    if (patcher->isLinked() && !patcher->isPatched()) {
      patcher->patch();
    }
  }

  func_deopt_patchers_.erase(it);
}

bool Context::hasCompletedCompile(const CompilationKey& key) {
  JITCompilationLock lock;
  return completed_compiles_.contains(key);
}

Ref<PyFunctionObject> Context::addDeferredFinalization(
    const CompilationKey& key,
    Ref<PyFunctionObject>&& func) {
  JITCompilationLock lock;
  for (const auto& [deferred_func, deferred_key] : deferred_finalizations_) {
    if (deferred_func.get() == func.get() && deferred_key == key) {
      return std::move(func);
    }
  }
  deferred_finalizations_.emplace_back(
      Ref<PyFunctionObject>::steal(func.release()), key);
  return nullptr;
}

void Context::finalizePendingCompiles() {
  // Destructed outside the lock: decref can block on the GIL, which deadlocks
  // against funcDestroyed().
  decltype(completed_compiles_) completed;
  decltype(deferred_finalizations_) deferred;

  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  {
    FreeThreadedJITEntrypointGuard guard;
    fixupFunctionEntryCachePostMultiThreadedCompile();

    {
      JITCompilationLock lock;
      watchPendingTypes();
      watchPendingFuncs();
      completed.swap(completed_compiles_);
      deferred.swap(deferred_finalizations_);
    }

    std::vector<Ref<CompiledFunction>> compiled_funcs;
    compiled_funcs.reserve(completed.size());
    for (auto& codes : completed) {
      if (auto cf = makeCompiledFunction(
              codes.second.second,
              codes.first,
              std::move(codes.second.first))) {
        compiled_funcs.emplace_back(std::move(cf));
      }
    }

    for (auto& [func, key] : deferred) {
      // Re-resolve the compile rather than trusting a pointer cached while the
      // GIL was released; the CompiledFunction may have been freed since, in
      // which case it has already erased itself from compiled_codes_ and there
      // is nothing left to attach the function to.
      auto it = compiled_codes_.find(key);
      if (it != compiled_codes_.end() && CompilationKey{func} == key &&
          !isJitCompiled(func)) {
        finalizeFunc(func, it->second, /*park_if_paused=*/true);
      }
    }

    compiled_funcs.clear();
  }
}

void Context::completeRecompile(BackgroundCompileTask& task) {
  FreeThreadedJITEntrypointGuard guard;
  // A failed or skipped recompile has no replacement to publish.
  if (!task.replacement) {
    return;
  }
  // Code generation has already registered type/function watches. Give the
  // result an owner so a discarded candidate unregisters those watches when
  // its deferred data is released.
  auto replacement = std::move(task.replacement);
  // As in makeCompiledFunction(): a background compile deferred owning its
  // codegen references to this GIL-held point, reached after the worker
  // reacquires the GIL; finalizePendingCompiles() does not see a
  // replacement, so transfer here before the code can run.
  replacement->transferPendingReferences();
  auto compiled =
      CompiledFunction::create(std::move(*replacement), *this, false);
  if (compiled == nullptr) {
    PyErr_Clear();
    return;
  }
  addCompileTime(compiled->compileTime());
  CompilationKey key{task.code, task.builtins, task.globals};
  {
    std::lock_guard<std::mutex> lock(background_compile_registry_.mutex);
    // The atexit drain stops the worker before the JIT becomes unusable. An
    // in-flight compile may finish during that drain, but must not publish.
    if (background_compile_registry_.shutdown) {
      return;
    }
  }
  // Adopt only if the JIT is still usable and the triggering function still
  // has the captured code/environment and calls the expected live generation.
  if (!isJitUsable() || CompilationKey{task.func} != key ||
      lookupFunc(task.func) != task.expected ||
      task.expected->runtime() == nullptr ||
      task.func->vectorcall != task.expected->vectorcallEntry()) {
    return;
  }
  adoptRecompile(task.func, task.expected, compiled);
}

void Context::adoptRecompile(
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<CompiledFunction> expected,
    BorrowedRef<CompiledFunction> compiled) {
  FreeThreadedJITEntrypointGuard guard;
  if (lookupFunc(func) != expected ||
      func->vectorcall != expected->vectorcallEntry()) {
    return;
  }
#ifdef ENABLE_CODE_OBJECT_GC
  retainCodeCompile(func->func_code, compiled);
#endif
  retired_compiled_codes_.try_emplace(expected->vectorcallEntry(), expected);
  Ref<CompiledFunction> old = expected->stealFunction(func);
  // Cache the replacement before publishing its entrypoint so function GC
  // traversal can recover the function's reference to it.
  compiled_codes_.insert_or_assign(CompilationKey{func}, compiled);
  registerCodeOwner(compiled->data());
  finalizeFunc(func, compiled);
  if constexpr (kCodeObjectGC) {
    if (old != nullptr && old->numFunctions() == 0) {
      old->clear();
    }
  }
}

void Context::finalizeFunc(
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<CompiledFunction> compiled,
    bool park_if_paused) {
  JIT_DCHECK(
      !isJitCompiled(func), "should never finalize an already compiled func");

  const bool paused = isJitPaused();
  if (paused && deoptedCompile(func) != nullptr) {
    return;
  }
  const bool parked = park_if_paused && paused;
  compiled->addFunction(func, parked);
  if (parked) {
    addDeoptedFunc(func, compiled);
  }

#ifndef ENABLE_CODE_OBJECT_GC
  // Cached regardless of whether `func` still carries its code object's name;
  // see Context::codeCompiled.
  if (NestedCompileData* data = nestedCompileData(func->func_code)) {
    addNestedCompile(
        nestedCompileAnchor(func->func_code, func), *data, compiled);
  }
#endif
}

Ref<PyFunctionObject> Context::codeCompiled(
    CompilationKey& key,
    CompiledFunctionData&& compiled_func,
    Ref<PyFunctionObject>&& func) {
  addCompileTime(compiled_func.compile_time);

  if (ThreadedCompileContext::compileRunning()) {
    JITCompilationLock lock;
    // Stealing rather than referencing: no refcount is touched, so this is
    // safe with the GIL released.
    completed_compiles_.emplace(
        key,
        std::pair(
            std::move(compiled_func),
            Ref<PyFunctionObject>::steal(func.release())));
    return nullptr;
  }

  makeCompiledFunction(
      BorrowedRef<PyFunctionObject>{func}, key, std::move(compiled_func));
  return std::move(func);
}

const hir::Type& Context::typeForCommonConstant([[maybe_unused]] int i) const {
#if PY_VERSION_HEX >= 0x030E0000
  return common_constant_types_.at(i);
#endif
  JIT_ABORT("Common constants are a feature of 3.14+");
}

void Context::forgetCode(BorrowedRef<PyFunctionObject> func) {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  auto it = compiled_codes_.find(CompilationKey{func});
  if (it == compiled_codes_.end()) {
    return;
  }

  // Hold the compile alive across the teardown below: dropping the
  // nested-compile cache's reference can otherwise be the last one.
  Ref<CompiledFunction> compiled = Ref<CompiledFunction>::create(it->second);

#ifndef ENABLE_CODE_OBJECT_GC
  // Drop the nested-compile cache's reference too, otherwise it would keep the
  // compile alive after we've been asked to forget it.
  auto nested_it = nested_compile_data_.find(
      BorrowedRef<PyCodeObject>{
          reinterpret_cast<PyCodeObject*>(it->first.code)});
  if (nested_it != nested_compile_data_.end() &&
      nested_it->second->compiledFunction() == compiled) {
    clearNestedCompile(*nested_it->second);
  }

#endif

  compiled_codes_.erase(CompilationKey{func});
  compiled->clear();
#ifdef ENABLE_CODE_OBJECT_GC
  auto owned =
      code_compilations_.find(BorrowedRef<PyCodeObject>{func->func_code});
  if (owned != code_compilations_.end()) {
    auto item = owned->second.find(compiled);
    if (item != owned->second.end()) {
      owned->second.erase(item);
    }
    if (owned->second.empty()) {
      code_compilations_.erase(owned);
    }
  }
#endif
}

void Context::forgetCompiledFunction(CompiledFunction& function) {
  FreeThreadedJITEntrypointGuard guard;
  // tp_clear() can reach here from GC without going through a guarded
  // top-level JIT entrypoint, so this path has to take a lock.
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
#ifdef ENABLE_CODE_OBJECT_GC
  compiled_entries_.erase(function.vectorcallEntry());
#endif
  auto retired = retired_compiled_codes_.find(function.vectorcallEntry());
  if (retired != retired_compiled_codes_.end() &&
      retired->second == &function) {
    retired_compiled_codes_.erase(retired);
  }
  if (function.runtime() != nullptr) {
#ifndef ENABLE_CODE_OBJECT_GC
    auto nested_it = nested_compile_data_.find(function.runtime()->code());
    if (nested_it != nested_compile_data_.end()) {
      if (nested_it->second->compiledFunction() == &function) {
        unanchorNestedCompile(*nested_it->second);
      }
      nested_it->second->clearCompiledFunction(&function);
    }
#endif

    auto it = compiled_codes_.find(
        CompilationKey{
            function.runtime()->code(),
            function.runtime()->builtins(),
            function.runtime()->globals()});
    if (it != compiled_codes_.end() && it->second == &function) {
      compiled_codes_.erase(it);
    }
#ifdef ENABLE_CODE_OBJECT_GC
    auto owned = code_compilations_.find(function.runtime()->code());
    if (owned != code_compilations_.end()) {
      auto item = owned->second.find(BorrowedRef<CompiledFunction>{&function});
      if (item != owned->second.end()) {
        owned->second.erase(item);
      }
      if (owned->second.empty()) {
        code_compilations_.erase(owned);
      }
    }
#endif
  }
}

BorrowedRef<CompiledFunction> Context::lookupFunc(
    BorrowedRef<PyFunctionObject> func) {
  const vectorcallfunc entry = getVectorcall(func);
#ifdef ENABLE_CODE_OBJECT_GC
  if (auto it = compiled_entries_.find(entry); it != compiled_entries_.end()) {
    return it->second;
  }
#endif
  BorrowedRef<CompiledFunction> current =
      lookupCode(func->func_code, func->func_builtins, func->func_globals);
  if (current != nullptr && current->vectorcallEntry() == entry) {
    return current;
  }
  auto it = retired_compiled_codes_.find(entry);
  if (it != retired_compiled_codes_.end()) {
    return it->second;
  }
  return current;
}

CodeRuntime* Context::lookupCodeRuntime(BorrowedRef<PyFunctionObject> func) {
  CompiledFunction* compiled = lookupFunc(func);
  if (compiled == nullptr) {
    // For multi-threaded compile tests we clear the compiled codes while the
    // functions may still be running, so fall back to the orphaned compiles,
    // which still know which functions are using them (orphaned_compiled_codes_
    // will be empty outside of these tests))
    for (auto& orphan : orphaned_compiled_codes_) {
      if (orphan->vectorcallEntry() == func->vectorcall) {
        return orphan->runtime();
      }
    }
    return nullptr;
  }
  return compiled->runtime();
}

const UnorderedMap<CompilationKey, BorrowedRef<CompiledFunction>>&
Context::compiledCodes() const {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  return compiled_codes_;
}

std::vector<Ref<PyFunctionObject>> getCompiledFunctions() {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");

  std::vector<Ref<PyFunctionObject>> functions;
  auto wrapper = [](PyObject* obj, void* arg) {
    auto funcs = static_cast<std::vector<Ref<PyFunctionObject>>*>(arg);
    if (PyFunction_Check(obj)) {
      BorrowedRef<PyFunctionObject> func{obj};
      if (isJitCompiled(func)) {
        funcs->push_back(Ref<PyFunctionObject>::create(func));
      }
    }
    return 1;
  };
  PyUnstable_GC_VisitObjects(wrapper, static_cast<void*>(&functions));
  return functions;
}

const UnorderedMap<
    BorrowedRef<PyFunctionObject>,
    BorrowedRef<CompiledFunction>>&
Context::deoptedFuncs() {
  return deopted_funcs_;
}

void Context::addCompileTime(std::chrono::nanoseconds time) {
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(time);
  total_compile_time_ms_.fetch_add(ms.count(), std::memory_order_relaxed);
}

std::chrono::milliseconds Context::totalCompileTime() const {
  return std::chrono::milliseconds{
      total_compile_time_ms_.load(std::memory_order_relaxed)};
}

void Context::clearForMultithreadedCompileTest() {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  // Visit-safe: a map lookup, a field store, and an incref into a C++ vector.
  // Nothing here allocates or frees a Python object.
  for (auto& func : getCompiledFunctions()) {
    BorrowedRef<CompiledFunction> compiled = lookupFunc(func);
    if (compiled == nullptr) {
      return;
    }
    // Keep the old CompiledFunction alive via a strong reference.
    orphaned_compiled_codes_.emplace_back(
        Ref<CompiledFunction>::create(compiled));
    compiled->removeFunction(func);
  }
  for (auto& [_, compiled] : retired_compiled_codes_) {
    orphaned_compiled_codes_.emplace_back(
        Ref<CompiledFunction>::create(compiled));
  }
  retired_compiled_codes_.clear();
  compiled_codes_.clear();
#ifdef ENABLE_CODE_OBJECT_GC
  for (auto& [_, compiles] : code_compilations_) {
    for (auto& compiled : compiles) {
      orphaned_compiled_codes_.push_back(
          Ref<CompiledFunction>::create(compiled));
    }
  }
  compiled_entries_.clear();
  code_compilations_.clear();
#else
  nested_compile_anchors_.clear();
#endif
#ifndef ENABLE_CODE_OBJECT_GC
  for (auto& [_, data] : nested_compile_data_) {
    data->setOuterFunc(nullptr);
    data->setCompiledFunction(nullptr);
  }
#endif
}

std::vector<Ref<CompiledFunction>> Context::releaseFunction(
    BorrowedRef<PyFunctionObject> func) {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  FreeThreadedJITEntrypointGuard guard;
  // This runs every time a JIT-compiled function dies, e.g. for each lambda or
  // generator expression a compiled function creates.  With a GIL, everything
  // it touches (the function and code registrations, the deopted-function and
  // nested-compile maps) is only ever accessed with the GIL held, so the
  // compilation lock is extra overhead.
  std::optional<JITCompilationLock> lock;
  if constexpr (kFreeThreadedBuild) {
    lock.emplace();
  }
  std::vector<Ref<CompiledFunction>> compiled_funcs;
  if (Ref<CompiledFunction> compiled = stealFuncRegistration(func)) {
    if constexpr (kCodeObjectGC) {
      auto* runtime = compiled->runtime();
      if (compiled->numFunctions() == 0 && runtime != nullptr &&
          lookupCode(
              runtime->code(), runtime->builtins(), runtime->globals()) !=
              compiled) {
        compiled->clear();
      }
    }
    compiled_funcs.emplace_back(std::move(compiled));
  }
#ifndef ENABLE_CODE_OBJECT_GC
  stealNestedCompiles(func, compiled_funcs);
#endif
  // This doesn't modify compiled_codes_, so if this is a nested function it can
  // easily be reopted later.
  return compiled_funcs;
}

Ref<CompiledFunction> Context::stealFuncRegistration(
    BorrowedRef<PyFunctionObject> func) {
  if (BorrowedRef<CompiledFunction> parked = removeDeoptedFunc(func)) {
    // Parked by a deopt-all: it still owns a reference to its compile even
    // though its vectorcall no longer says so, and stealFunction() would miss
    // it for exactly that reason.  Taken from the compile it was parked on,
    // which is not necessarily the one currently registered for its code.
    return parked->stealDeoptedFunction(func);
  }
  if (BorrowedRef<CompiledFunction> compiled = lookupFunc(func)) {
    // Puts the function back on the interpreter entry point if it was using
    // this compile, and steals the reference that went with it.
    if (Ref<CompiledFunction> stolen = compiled->stealFunction(func)) {
      return stolen;
    }
  }
#ifdef ENABLE_CODE_OBJECT_GC
  // lookupFunc() matches older generations by entry point, which misses a
  // function moved off its compile's entry point by PyFunction_SetVectorcall().
  // Every compile of the function's code is owned here, so check them all.
  auto owned =
      code_compilations_.find(BorrowedRef<PyCodeObject>{func->func_code});
  if (owned != code_compilations_.end()) {
    for (auto& compiled : owned->second) {
      if (Ref<CompiledFunction> stolen = compiled->stealFunction(func)) {
        return stolen;
      }
    }
  }
#endif
  return nullptr;
}

void Context::releaseFunctionCompileRefs() {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  if constexpr (kCodeObjectGC) {
    forEachCompiledFunction([](BorrowedRef<CompiledFunction> compiled) {
      compiled->releaseFunctionRefs();
    });
    deopted_funcs_.clear();
  } else {
    UnorderedMap<vectorcallfunc, BorrowedRef<CompiledFunction>> by_entry;
    forEachCompiledFunction([&](BorrowedRef<CompiledFunction> compiled) {
      if (compiled->numFunctions() > 0) {
        by_entry.emplace(compiled->vectorcallEntry(), compiled);
      }
    });
    if (by_entry.empty()) {
      return;
    }

    FreeThreadedJITEntrypointGuard guard;
    // removeFunction() can drop the last reference to a compile, which
    // re-enters forgetCompiledFunction() and erases it from compiled_codes_.
    // That's why the index above is built up front instead of walking
    // compiled_codes_ here.
    for (auto& func : getCompiledFunctions()) {
      auto it = by_entry.find(func->vectorcall);
      if (it != by_entry.end()) {
        it->second->removeFunction(func);
      }
    }
  }
}

BorrowedRef<CompiledFunction> Context::lookupCode(
    BorrowedRef<PyCodeObject> code,
    BorrowedRef<PyDictObject> builtins,
    BorrowedRef<PyDictObject> globals) {
  // This function should be called with the GIL held but we can't assert it
  // here. We might be called during parallel GC in which case we will have no
  // interpreter state.
  auto it = compiled_codes_.find(CompilationKey{code, builtins, globals});
  return it == compiled_codes_.end() ? nullptr : it->second.get();
}

#ifdef ENABLE_CODE_OBJECT_GC
void Context::retainCodeCompile(
    BorrowedRef<PyCodeObject> code,
    BorrowedRef<CompiledFunction> compiled) {
  JIT_CHECK(
      PyType_HasFeature(Py_TYPE(code), Py_TPFLAGS_HAVE_GC),
      "Compiled code requires GC-capable code objects");
  code_compilations_[code].insert(Ref<CompiledFunction>::create(compiled));
  compiled_entries_.emplace(compiled->vectorcallEntry(), compiled);
  if (!_Py_IsImmortal(code) && !PyObject_GC_IsTracked(code)) {
    PyObject_GC_Track(code);
  }
}

int Context::traverseCode(
    BorrowedRef<PyCodeObject> code,
    visitproc visit,
    void* arg) {
  // GC holds the GIL or has stopped the world; do not acquire JIT locks.
  auto it = code_compilations_.find(code);
  if (it != code_compilations_.end()) {
    for (auto& compiled : it->second) {
      if (isCollectableCompile(compiled)) {
        Py_VISIT(compiled.get());
      }
    }
  }
  return 0;
}

std::vector<Ref<CompiledFunction>> Context::releaseCode(
    BorrowedRef<PyCodeObject> code) {
  std::vector<Ref<CompiledFunction>> released;
  auto node = code_compilations_.extract(code);
  if (!node.empty()) {
    auto& compiles = node.mapped();
    released.reserve(compiles.size());
    while (!compiles.empty()) {
      auto compiled = compiles.extract(compiles.begin());
      released.push_back(std::move(compiled.value()));
    }
  }
  for (auto& compiled : released) {
    compiled->releaseFunctionRefs();
    forgetCompiledFunction(*compiled);
  }
  clearFunctionEntryCache(code);
  return released;
}
#else
void Context::addNestedCompile(
    BorrowedRef<PyFunctionObject> outer,
    NestedCompileData& data,
    BorrowedRef<CompiledFunction> compiled) {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  FreeThreadedJITEntrypointGuard guard;
  if (outer == nullptr) {
    // With no function to report the reference from, holding the compile would
    // pin its code object and its module's globals for the life of the process.
    // Recompiling later is the lesser evil.
    clearNestedCompile(data);
    return;
  }
  if (outer != data.outerFunc()) {
    // Re-anchoring: the entry is changing hands, so take it off the old
    // anchor's list first.
    unanchorNestedCompile(data);
    nested_compile_anchors_[outer].emplace_back(&data);
    data.setOuterFunc(outer);
  }
  data.setCompiledFunction(compiled);
}

void Context::unanchorNestedCompile(NestedCompileData& data) {
  BorrowedRef<PyFunctionObject> outer = data.outerFunc();
  if (outer == nullptr) {
    return;
  }
  data.setOuterFunc(nullptr);
  auto it = nested_compile_anchors_.find(outer);
  if (it == nested_compile_anchors_.end()) {
    return;
  }
  std::erase(it->second, &data);
  if (it->second.empty()) {
    nested_compile_anchors_.erase(it);
  }
}

void Context::clearNestedCompile(NestedCompileData& data) {
  unanchorNestedCompile(data);
  // May drop the last reference to the compile, which re-enters
  // forgetCompiledFunction(), so nothing above may still be mid-update.
  data.setCompiledFunction(nullptr);
}

int Context::traverseNestedCompiles(
    BorrowedRef<PyFunctionObject> outer,
    visitproc visit,
    void* arg) {
  // No lock: this only runs from a GC traversal, which holds the GIL or has the
  // world stopped.  See lookupCode.
  auto it = nested_compile_anchors_.find(outer);
  if (it == nested_compile_anchors_.end()) {
    return 0;
  }
  for (NestedCompileData* data : it->second) {
    BorrowedRef<CompiledFunction> compiled = data->compiledFunction();
    if (isCollectableCompile(compiled)) {
      Py_VISIT(reinterpret_cast<PyObject*>(compiled.get()));
    }
  }
  return 0;
}

void Context::stealNestedCompiles(
    BorrowedRef<PyFunctionObject> outer,
    std::vector<Ref<CompiledFunction>>& funcs) {
  auto it = nested_compile_anchors_.find(outer);
  if (it == nested_compile_anchors_.end()) {
    return;
  }
  for (NestedCompileData* data : it->second) {
    data->setOuterFunc(nullptr);
    if (Ref<CompiledFunction> compiled = data->stealCompiledFunction()) {
      funcs.emplace_back(std::move(compiled));
    }
  }
  nested_compile_anchors_.erase(it);
}

#endif

void Context::addDeoptedFunc(
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<CompiledFunction> compiled) {
  JITCompilationLock lock;
  deopted_funcs_.emplace(func, compiled);
}

#ifdef ENABLE_CODE_OBJECT_GC
void Context::forgetDeoptedFunction(
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<CompiledFunction> compiled) {
  auto it = deopted_funcs_.find(func);
  if (it != deopted_funcs_.end() && it->second == compiled) {
    deopted_funcs_.erase(it);
  }
}
#endif

BorrowedRef<CompiledFunction> Context::removeDeoptedFunc(
    BorrowedRef<PyFunctionObject> func) {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
  // This is almost always empty and only has things when the JIT is disabled.
  if (deopted_funcs_.empty()) {
    return nullptr;
  }
  auto it = deopted_funcs_.find(func);
  if (it == deopted_funcs_.end()) {
    return nullptr;
  }
  BorrowedRef<CompiledFunction> compiled = it->second;
  deopted_funcs_.erase(it);
  return compiled;
}

BorrowedRef<CompiledFunction> Context::deoptedCompile(
    BorrowedRef<PyFunctionObject> func) {
  if (deopted_funcs_.empty()) {
    return nullptr;
  }
  auto it = deopted_funcs_.find(func);
  return it == deopted_funcs_.end() ? nullptr : it->second;
}

bool Context::addActiveCompile(
    const CompilationKey& key,
    CompilationOrigin origin) {
  JITCompilationLock lock;
  return active_compiles_.emplace(key, origin).second;
}

void Context::removeActiveCompile(const CompilationKey& key) {
  JITCompilationLock lock;
  active_compiles_.erase(key);
}

void Context::removeBackgroundActiveCompiles() {
  JITCompilationLock lock;
  for (auto it = active_compiles_.begin(); it != active_compiles_.end();) {
    if (it->second == CompilationOrigin::kBackground) {
      active_compiles_.erase(it++);
    } else {
      ++it;
    }
  }
}

bool Context::hasActiveCompile(const CompilationKey& key) {
  JITCompilationLock lock;
  return active_compiles_.contains(key);
}

Ref<CompiledFunction> Context::makeCompiledFunction(
    BorrowedRef<PyFunctionObject> func,
    const CompilationKey& key,
    CompiledFunctionData&& compiled_func) {
  JIT_DCHECK(PyThreadState_GetUnchecked() != nullptr, "GIL should be held");
#ifdef ENABLE_CODE_OBJECT_GC
  bool immortal = kPreforkModel || _Py_IsImmortal(key.code) ||
      (func != nullptr && _Py_IsImmortal(func));
#else
  BorrowedRef<PyFunctionObject> outer = nullptr;
  auto outer_it = code_outer_funcs_.find(key.code);
  if (outer_it != code_outer_funcs_.end() && outer_it->second != func) {
    outer = outer_it->second;
  }
  // In the prefork model JIT-compiled functions are always immortalized (see
  // kPreforkModel); otherwise they're only immortal if the owning function is.
  bool immortal = kPreforkModel || (func != nullptr && _Py_IsImmortal(func)) ||
      (outer != nullptr && _Py_IsImmortal(outer));
#endif
  // A threaded compile deferred owning its codegen references to this
  // GIL-held publication point; own them before the code can run.
  compiled_func.transferPendingReferences();
  immortal = immortal && !compiled_func.participatesInJitToJitCalls();
  auto compiled =
      CompiledFunction::create(std::move(compiled_func), *this, immortal);
  if (compiled == nullptr) {
    // The function stays interpreted, and the interpreter must not be entered
    // with an exception set.
    PyErr_Clear();
    return nullptr;
  }

  registerCodeOwner(compiled->data());

  BorrowedRef<PyCodeObject> code{key.code};
#ifdef ENABLE_CODE_OBJECT_GC
  retainCodeCompile(code, compiled);
#endif
  if (hasFunctionEntryCache(code)) {
    void** indirect = findFunctionEntryCache(code);
    *indirect = compiled->staticEntry();
  }

  // Borrowed; the compile is kept alive by the function objects using it.
  auto pair = compiled_codes_.emplace(key, compiled);
  JIT_CHECK(
      pair.second,
      "CompilationKey already present {}",
      PyUnicode_AsUTF8(reinterpret_cast<PyCodeObject*>(key.code)->co_qualname));

  // The function can change while a batch/background worker compiles its
  // snapshot. Preserve the replacement's entrypoint in that case.
  if (func != nullptr && CompilationKey{func} == key && !isJitCompiled(func)) {
    finalizeFunc(func, compiled, /*park_if_paused=*/true);
  }

#ifndef ENABLE_CODE_OBJECT_GC
  // The nested-compile entry is what carries the compile across the gaps
  // between instances of a nested function, anchored on the function the code
  // was found in.  The compile is cached even when `func` has been renamed away
  // from its code object -- functools.update_wrapper() renames every instance
  // of a nested function, and without this each one recompiles from scratch.
  // The name still decides who may *take* the compile: scheduleNestedFunction()
  // only speaks for functions carrying the code's own name, and checks the
  // entry's eligibility before handing the compile over.
  auto nested_it = nested_compile_data_.find(key.code);
  if (nested_it != nested_compile_data_.end()) {
    addNestedCompile(
        nestedCompileAnchor(key.code, func), *nested_it->second, compiled);
  }

#endif

  // If the original function changed, let waiting siblings keep the compile
  // alive by attaching to it.
  if (compiled->numFunctions() == 0) {
    JITCompilationLock lock;
    for (auto& [deferred_func, deferred_key] : deferred_finalizations_) {
      if (deferred_key == key && CompilationKey{deferred_func} == key &&
          !isJitCompiled(deferred_func)) {
        finalizeFunc(deferred_func, compiled, /*park_if_paused=*/true);
      }
    }
  }

  return compiled;
}

void Context::deferCompiledData(
    Ref<> code,
    Ref<> builtins,
    Ref<> globals,
    CompiledFunctionData* data) {
  OwnedCompilationKey key{
      std::move(code), std::move(builtins), std::move(globals)};
  withLock(deferred_compile_data_mutex_, [&]() {
    deferred_compiled_data_.emplace(
        std::move(key), Ref<CompiledFunctionData>::steal(data));
  });
  // Deferred data keeps its runtime's references, which can include functions
  // of the _cinderx module that owns this Context.  Nothing drains the map
  // before that module is freed, so during finalization holding them would
  // keep the module (and the JIT) alive forever.  Release whatever no frame is
  // still executing right away.
  if (Py_IsFinalizing()) {
    processDeferredCleanup();
  }
}

void Context::processDeferredCleanup() {
  // Keep stack inspection and destruction outside the registry mutex: stack
  // inspection can pause threads, and finalizers can reenter deferred cleanup.
  decltype(deferred_compiled_data_) pending;
  decltype(deferred_compiled_data_) still_active;
  withLock(deferred_compile_data_mutex_, [&]() {
    pending.swap(deferred_compiled_data_);
  });
  if (pending.empty()) {
    return;
  }

  retainActiveDeferredData(pending, still_active);
  withLock(deferred_compile_data_mutex_, [&]() {
    deferred_compiled_data_.merge(still_active);
  });
}

void Context::registerCodeOwner(CompiledFunctionData* data) {
  if (data == nullptr || data->code.data() == nullptr) {
    return;
  }
  // Only functions that can be a JIT-to-JIT caller (emit call sites) or callee
  // (have a register entry) ever need to be resolved from a code address.
  bool participates = data->participatesInJitToJitCalls();
  if (!participates) {
    return;
  }
  auto start = reinterpret_cast<uintptr_t>(data->code.data());
  withLock(reverse_index_mutex_, [&]() {
    code_owner_index_[start] = data;
    data->jit_to_jit_registered = true;
    data->jit_to_jit_owner = this;
  });
}

CompiledFunctionData* Context::lookupCodeOwner(uintptr_t addr) {
  return withLock(reverse_index_mutex_, [&]() -> CompiledFunctionData* {
    // Greatest blob start <= addr, then bounds-check against its extent.
    auto it = code_owner_index_.upper_bound(addr);
    if (it == code_owner_index_.begin()) {
      return nullptr;
    }
    --it;
    CompiledFunctionData* data = it->second;
    uintptr_t start = it->first;
    uintptr_t end = start + data->code.size();
    return (addr >= start && addr < end) ? data : nullptr;
  });
}

void Context::recordJitToJitEdge(
    CompiledFunctionData* caller,
    CompiledFunctionData* callee) {
  withLock(reverse_index_mutex_, [&]() {
    callee->callers.insert(caller);
    caller->callees.insert(callee);
  });
}

void Context::relinkAndDetachStaleCode(
    const std::vector<CompiledFunctionData*>& freed) {
  if (freed.empty()) {
    return;
  }
  withLock(reverse_index_mutex_, [&]() {
    // Register entries of the blobs being freed that could be direct-call
    // targets.  A patched JIT-to-JIT call site always targets one of these.
    std::unordered_set<uintptr_t> stale_entries;
    for (CompiledFunctionData* data : freed) {
      if (data->jit_to_jit_target && data->has_register_entry &&
          data->vectorcall_entry != nullptr) {
        stale_entries.insert(
            reinterpret_cast<uintptr_t>(
                JITRT_GET_JIT_TO_JIT_ENTRY(data->vectorcall_entry)));
      }
    }

    // Phase 1 -- revert live callers of the stale callees.  Union the callers
    // across all freed callees (dedup), then scan each caller's own frozen
    // call-site list exactly once against the whole stale set. Code remains
    // allocated until after all incoming sites have been reverted.
    if (!stale_entries.empty()) {
      if (void* link = jitToJitLinkTrampoline()) {
        auto link_addr = reinterpret_cast<uintptr_t>(link);
        std::unordered_set<CompiledFunctionData*> stale_callers;
        for (CompiledFunctionData* data : freed) {
          stale_callers.insert(data->callers.begin(), data->callers.end());
        }
        for (CompiledFunctionData* caller : stale_callers) {
          for (const auto& call_site : caller->jit_to_jit_call_sites) {
            uintptr_t site = call_site.address;
            if (!stale_entries.contains(decodeCallTarget(site))) {
              continue;
            }
            // Every direct-patched site is reachable to the link trampoline --
            // the link shim only patches sites that are (see jitToJitLinkShim).
            JIT_CHECK(
                inRelBranchRange(site, link_addr),
                "stale-targeting JIT-to-JIT call site {:#x} cannot reach the "
                "link trampoline",
                site);
            patchCall(site, link_addr);
          }
        }
      }
    }

    // Phase 2 -- detach every freed blob from the reverse index so no live
    // CompiledFunctionData is left holding a pointer to freed memory.
    for (CompiledFunctionData* data : freed) {
      for (CompiledFunctionData* callee : data->callees) {
        callee->callers.erase(data);
      }
      for (CompiledFunctionData* caller : data->callers) {
        caller->callees.erase(data);
      }
      data->callees.clear();
      data->callers.clear();
      data->jit_to_jit_registered = false;
      data->jit_to_jit_owner = nullptr;
      if (data->code.data() != nullptr) {
        code_owner_index_.erase(reinterpret_cast<uintptr_t>(data->code.data()));
      }
    }
  });
}

Context* getContext() {
  auto state = cinderx::getModuleState();
  if (state == nullptr) {
    return nullptr;
  }
  return static_cast<Context*>(state->jit_context.get());
}

} // namespace cinderx::jit
