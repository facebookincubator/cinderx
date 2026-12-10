// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/containers.h"
#include "cinderx/Common/hugepages.h"
#include "cinderx/Common/py_object_allocator.h"
#include "cinderx/Common/runtime_offsets.h"
#include "cinderx/Common/watchers.h"
#include "cinderx/Jit/code_allocator.h"
#include "cinderx/Jit/context_iface.h"
#include "cinderx/Jit/global_cache_iface.h"
#include "cinderx/Jit/jit_list.h"
#include "cinderx/Jit/jit_unwind.h"
#include "cinderx/Jit/perf_jitdump.h"
#include "cinderx/Jit/symbolizer.h"
#include "cinderx/async_lazy_value_iface.h"

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

namespace cinderx {

struct ModuleState;

extern ModuleState* s_cinderx_state;

// State for the entire CinderX module.
//
// Prefer stashing data here instead of in global variables whenever possible.
// Especially for Python objects as this state is traversed and cleared by the
// Python GC.
struct ModuleState {
  ModuleState();
  ~ModuleState();

  // Implement CPython's traverse functionality for tracing through to GC
  // references.
  int traverse(visitproc visit, void* arg);

  // Implement CPython's clear functionality for dropping GC references.
  int clear();

  // Return the HugePageArena shared by all live SlabArenas, creating it on
  // demand. The arena (and every 2MB chunk it owns) stays alive as long as at
  // least one holder exists, and is freed once the last one is destroyed. A
  // subsequent call after that creates a fresh arena.
  std::shared_ptr<HugePageArena> getSharedHugePageArena();

  void afterForkChild();

  // pthread_atfork() handlers.
  void atForkPrepare();
  void atForkParent();
  void atForkChild();

  // Wait for any background multi-threaded compile worker threads to finish
  // and drop them. The caller holds the worker lock with its thread state
  // detached. Safe to call when no compile is in progress (no-op).
  void joinCompileWorkers(std::unique_lock<std::mutex> lock);

  // State for dict/type/code/func watchers registered with CPython.
  WatcherState watcher_state;

  // Assorted JIT state.
  std::unique_ptr<jit::IGlobalCacheManager> cache_manager;
  std::unique_ptr<jit::CodeAllocator> code_allocator;
  std::unique_ptr<jit::Symbolizer> symbolizer;
  std::unique_ptr<jit::IJitContext> jit_context;
  std::unique_ptr<jit::JITList> jit_list;
  std::unique_ptr<PyObjectAllocator> jit_gen_allocator;

  // Permanent unwind registrations, for code that is never freed.
  // Owned here rather than in a process-global so the frames are
  // deregistered when the module state is torn down; see
  // `JitUnwindPermanentRegistry`.
  jit::JitUnwindPermanentRegistry permanent_unwind_registrations;

  std::unique_ptr<IAsyncLazyValueState> async_lazy_value;

  // CinderX's own coroutine and generator types used by the JIT.
  Ref<PyTypeObject> coro_type;
  Ref<PyTypeObject> coro_wrapper_type;
  Ref<PyTypeObject> gen_type;

  // Type for the custom awaitable returned by CinderX's anext() replacement.
  Ref<PyTypeObject> anext_awaitable_type;

  // Types for JIT-compiled functions and their detached data.  Created lazily
  // when the JIT is initialized.
  Ref<PyTypeObject> compiled_function_type;
  Ref<PyTypeObject> compiled_function_data_type;

  // Type for the awaitable wrapper used by the Static Python classloader.
  Ref<PyTypeObject> awaitable_wrapper_type;

  // Strict module type.
  Ref<PyTypeObject> strict_module_type;

  // Cached property types.
  Ref<PyTypeObject> async_cached_class_property_type;
  Ref<PyTypeObject> async_cached_property_type;
  Ref<PyTypeObject> async_cached_property_with_descr_type;
  Ref<PyTypeObject> cached_class_property_type;
  Ref<PyTypeObject> cached_property_type;
  Ref<PyTypeObject> cached_property_with_descr_type;

  // The cinderx.StaticTypeError exception type.
  Ref<PyTypeObject> static_type_error;

  // Cache for generic type instantiations (e.g. list[int]).
  Ref<PyDictObject> genericinst_cache;

  // Cache for the Static Python class loader.
  Ref<PyDictObject> classloader_cache;

  // Mapping from module name to classloader cache keys for that module.
  Ref<PyDictObject> classloader_cache_module_to_keys;

  // Cache for Static Python primitive values (int/float/etc.) by type.
  Ref<PyListObject> value_cache;

  // Mapping from Static Python value types to their indices.
  Ref<PyDictObject> value_indices;

  // Running offset for assigning type indices to Static Python types.
  int32_t type_index_offset{0};

  // Cache of dlopen'd shared library handles for invoke_native.
  Ref<PyDictObject> dlopen_cache;

  // Cache of dlsym'd function pointers for invoke_native.
  Ref<PyDictObject> dlsym_cache;

  // Python helper function used by the invoke_native implementation.
  Ref<PyFunctionObject> invoke_native_helper;

  // A callable that simply returns None, used by Static Python coroutines.
  Ref<PyFunctionObject> return_none;

  // Weak reference callback for Static Python type cleanup.
  Ref<PyCFunctionObject> weakref_callback;

  // Cached IndexError message for Static Python checked list access.
  Ref<PyUnicodeObject> indexerr;

  // object.__getattribute__
  Ref<> object_getattribute;

  // Sentinel function object placed in JIT frames to identify them.
  Ref<> frame_reifier;

#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
  // Destructor of the runtime's JIT executable type, taken from an instance
  // created during CinderX initialization.
  destructor jit_executable_dealloc{nullptr};
#endif

  // Original sys._clear_type_cache, forwarded to by our replacement.
  Ref<> sys_clear_caches;

  // Reference to builtins.next so the JIT can recognize and inline calls to it.
  Ref<> builtin_next;

  // Original references to instrumentation functions that CinderX patches over.
  Ref<> orig_sys_monitoring_register_callback;
  Ref<> orig_sys_monitoring_free_tool_id;
  Ref<> orig_sys_setprofile;
  Ref<> orig_sys_settrace;
  Ref<> orig_sys_setprofileallthreads;
  Ref<> orig_sys_settraceallthreads;

  // Function objects registered for pre-fork perf-trampoline compilation.
  UnorderedSet<BorrowedRef<PyFunctionObject>> perf_trampoline_worklist;

  // The CinderX PyModule instance itself.  Stored so that code with data backed
  // by the module (e.g. the generator allocator) can prevent premature cleanup
  // by holding a reference to it.
  BorrowedRef<> cinderx_module;

  // Counters for multithreaded compilation diagnostics.
  std::atomic<int> compile_workers_attempted{0};
  std::atomic<int> compile_workers_retries{0};

  // Background worker threads spawned for the current multi-threaded compile.
  // Tracked here so the runtime can wait for them to finish before finalizing
  // JIT state they depend on.
  std::mutex compile_worker_mutex;
  std::vector<std::thread> compile_worker_threads;

  // Collection of writers of Linux perf events.
  std::vector<std::unique_ptr<jit::perf::Writer>> perf_writers;

  // Index for the extra data that CinderX saves on code objects with
  // PyUnstable_Code_SetExtra, and loads with PyUnstable_Code_GetExtra.
  Py_ssize_t code_extra_index{-1};

  // Whether the Static Python audit hook has been installed.
  bool sp_audit_hook_installed{false};

  // The vectorcall entry point for Static Python functions executed in the
  // interpreter.  Set when the interpreter feature is enabled, otherwise
  // nullptr which causes getInterpretedVectorcall to fall back to
  // Ci_PyFunction_Vectorcall.
  std::atomic<vectorcallfunc> static_function_vectorcall{nullptr};

  // Frame-entry compile hook for PEP 523-only mode, set by the JIT while it's
  // running.  Same type as Ci_JitFrameEntryCompileFunc in module_c_state.h.
  std::atomic<vectorcallfunc (*)(PyFunctionObject*)> jit_frame_entry_compile{
      nullptr};

  // Whether runtime modification of Strict Module types is allowed.
  bool enable_patching{false};

  // Whether this module state was fully initialized. False for subinterpreters
  // where _cinderx does not support loading.
  bool fully_initialized{false};

  bool tstate_offset_inited{false};
  int32_t tstate_offset{-1};

#if PY_VERSION_HEX >= 0x030E0000
  // Cached runtime-correct deltas for CPython interpreter and thread-state
  // fields. Computed once in setModuleState(), before any biased access can
  // run. The zero-init is fail-closed: thread_known == 0 aborts at first
  // use. Deltas are process-invariant (debug offsets plus compiled layout),
  // so they are never recomputed, including after fork.
  Ci_RuntimeDeltas runtime_deltas{};
#endif

 private:
  std::mutex mutex_;
  std::weak_ptr<HugePageArena> huge_page_arena_;
};

// Get the ModuleState from the CinderX module object.
inline ModuleState* getModuleState() {
  return s_cinderx_state;
}

// Get the ModuleState from the CinderX module object.
//
// Prefer this to using the global singleton when possible (unless
// it's in a very hot part of code).
ModuleState* getModuleState(BorrowedRef<> mod);

// Set the global ModuleState singleton, using the CinderX module object.
void setModuleState(BorrowedRef<> mod);

// Unset the global ModuleState singleton, but don't destroy it.
//
// Destroying the state object is done manually.
void removeModuleState();

} // namespace cinderx

// Common constants array (Python 3.14+).
#if PY_VERSION_HEX >= 0x030E0000
extern "C" {
#include "pycore_opcode_utils.h" // NUM_COMMON_CONSTANTS
extern PyObject* Ci_common_consts[NUM_COMMON_CONSTANTS];
}
#endif
