// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/containers.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Common/slab_arena.h"
#include "cinderx/Common/util.h"
#include "cinderx/Common/watchers.h"
#include "cinderx/Jit/code_runtime.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/compilation_key.h"
#include "cinderx/Jit/compilation_lock.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/context_iface.h"
#include "cinderx/Jit/deopt.h"
#include "cinderx/Jit/fixed_type_profiler.h"
#include "cinderx/Jit/func_deopt_patcher.h"
#include "cinderx/Jit/gen_data_footer.h"
#include "cinderx/Jit/hir/preload.h"
#include "cinderx/Jit/inline_cache.h"
#include "cinderx/Jit/nested_compile.h"
#include "cinderx/Jit/pyjit_result.h"
#include "cinderx/Jit/stable_storage.h"
#include "cinderx/Jit/type_deopt_patchers.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cinderx {
struct ModuleState;
} // namespace cinderx

namespace cinderx::jit {

// Identifies the path that reserved an active compilation. Background
// reservations are discarded in the child after fork.
enum class CompilationOrigin {
  kForeground,
  kBackground,
};

// State handed off to the background compilation worker. Holds Python
// references (via the preloaders, func, and code) that must be released while
// attached to the interpreter.
struct BackgroundCompileTask {
  Ref<PyFunctionObject> func;
  hir::PreloaderMap preloaders;
  Ref<PyCodeObject> code;
  Ref<PyDictObject> builtins;
  Ref<PyDictObject> globals;
  Ref<CompiledFunction> expected;
  std::unique_ptr<CompiledFunctionData> replacement;
  Profile profile;
  // Set by the worker when the compiler rejected the code.
  bool compile_failed{false};
};

// Process-wide state for background compilation. A pool of long-lived
// worker threads (started lazily on the first scheduled compile, sized by
// `Config::background_compile_workers`) consumes `queue`. Lives as a member
// of Context.
struct BackgroundCompileRegistry {
  BackgroundCompileRegistry() = default;

  BackgroundCompileRegistry(const BackgroundCompileRegistry&) = delete;
  BackgroundCompileRegistry& operator=(const BackgroundCompileRegistry&) =
      delete;

  // Guards every field below.
  std::mutex mutex;
  // Notified when work is enqueued or a stop is requested; the worker waits on
  // it.
  std::condition_variable queue_cv;
  // Notified when a compile finishes; finalization waits on it to drain.
  std::condition_variable drain_cv;
  // Pending compilation tasks waiting for the worker.
  std::deque<std::unique_ptr<BackgroundCompileTask>> queue;
  // How many background compiles are scheduled but not yet finished (covers
  // both queued and in-progress tasks).
  size_t in_flight_count{0};
  // Changes when fork discards inherited tasks, including surviving preload
  // calls.
  std::size_t generation{0};
  // The worker threads, and whether the pool has been started.  Handles of
  // workers that exited early (e.g. after the target size was lowered) stay
  // here until shutdown joins them.
  std::vector<std::thread> workers;
  bool worker_started{false};
  // Workers currently running.
  size_t live_workers{0};
  // Desired pool size.  Zero until the pool is first started, when it is set
  // from `Config::background_compile_workers`
  size_t worker_target{0};
  // Id handed out to the next worker, only used for thread names.
  size_t next_worker_id{0};
  // Set when we want the background compilation threads to shutdown and
  // stop processing further requests
  bool shutdown{false};
};

PyObject* yieldFromValue(
    GenDataFooter* gen_footer,
    const GenYieldPoint* yield_point);

// Information about the runtime behavior of a single deopt point: how often
// it's been hit, and the frequency of guilty types, if applicable.
struct DeoptStat {
  std::size_t count;
  FixedTypeProfiler<4> types;
};

// Map from CodeRuntime to stats about each deopt point.
//
// Uses an unordered map to store the deopt stats for each code object as it's
// meant to be sparse.  We expect most deopt points to be unused.
using DeoptStats =
    UnorderedMap<const CodeRuntime*, UnorderedMap<std::size_t, DeoptStat>>;

class Builtins {
 public:
  void init();
  bool isInitialized() const;
  std::optional<std::string> find(PyMethodDef* meth) const;
  std::optional<PyMethodDef*> find(const std::string& name) const;

 private:
  std::atomic<bool> is_initialized_{false};
  std::mutex mtx_;
  UnorderedMap<PyMethodDef*, std::string> cfunc_to_name_;
  UnorderedMap<std::string, PyMethodDef*> name_to_cfunc_;
};

/*
 * A jit::Context encapsulates all the state managed by an instance of the JIT.
 */
class Context : public IJitContext, public CompiledFunctionOwner {
 public:
  explicit Context(WatcherState& watcher_state);

  ~Context() override;

  /*
   * Park a function that was deopted because the JIT was disabled: it comes off
   * its compiled entry point but KEEPS the reference it owns on its compile, so
   * the compile is still there to be rebound when the JIT is re-enabled.
   */
  void addDeoptedFunc(
      BorrowedRef<PyFunctionObject> func,
      BorrowedRef<CompiledFunction> compiled);

  /*
   * Take a function out of the parked set, returning the compile it still owns
   * a reference to - which the caller is now responsible for - or null if it
   * was not parked.
   *
   * The compile is recorded rather than looked up because it can be forgotten
   * while the function is parked (force_uncompile() during a disabled window),
   * after which lookupFunc() would no longer find it and the reference would
   * have nowhere to go.
   */
  BorrowedRef<CompiledFunction> removeDeoptedFunc(
      BorrowedRef<PyFunctionObject> func);

  /* The compile a parked function is holding, without unparking it. */
  BorrowedRef<CompiledFunction> deoptedCompile(
      BorrowedRef<PyFunctionObject> func);

  /*
   * Fully remove all effects of compilation from a function.
   */
  void uncompile(BorrowedRef<PyFunctionObject> func);

  /*
   * Adds a record indicating that the specified function is currently being
   * compiled. This is used to prevent multiple threads from compiling the same
   * function at the same time.
   */
  bool addActiveCompile(
      const CompilationKey& key,
      CompilationOrigin origin = CompilationOrigin::kForeground);

  /*
   * Indicates that the specified function is no longer being compiled.
   */
  void removeActiveCompile(const CompilationKey& key);

  // Discard background reservations whose tasks do not survive fork.
  void removeBackgroundActiveCompiles();

  /*
   * Whether the specified compilation is currently registered as in progress.
   */
  bool hasActiveCompile(const CompilationKey& key);

  /*
   * Creates the CompiledFunction object for a given compilation key.
   * The compiled code can then be shared amongst compatible functions.
   */
  Ref<CompiledFunction> makeCompiledFunction(
      BorrowedRef<PyFunctionObject> func,
      const CompilationKey& key,
      CompiledFunctionData&& compiled_func);

  // Attach an existing compile, or park it if publishing work that completed
  // after the JIT was paused.
  void finalizeFunc(
      BorrowedRef<PyFunctionObject> func,
      BorrowedRef<CompiledFunction> compiled,
      bool park_if_paused = false);

  /*
   * Remove the specified code object from the known compiled codes.
   */
  void forgetCode(BorrowedRef<PyFunctionObject> func);

  /*
   * Remove the specified code object from the known compiled codes.
   */
  void forgetCompiledFunction(CompiledFunction& function) override;
#ifdef ENABLE_CODE_OBJECT_GC
  void forgetDeoptedFunction(
      BorrowedRef<PyFunctionObject> func,
      BorrowedRef<CompiledFunction> compiled) override;
#endif
  /*
   * Look up the compiled function object for a given Python function object.
   */
  BorrowedRef<CompiledFunction> lookupFunc(BorrowedRef<PyFunctionObject> func);

  /*
   * Gets the CompiledFunction for a given code/builtins/globals triplet.
   */
  BorrowedRef<CompiledFunction> lookupCode(
      BorrowedRef<PyCodeObject> code,
      BorrowedRef<PyDictObject> builtins,
      BorrowedRef<PyDictObject> globals);

  /*
   * Looks up the CodeRuntime for a given function.
   */
  CodeRuntime* lookupCodeRuntime(BorrowedRef<PyFunctionObject> func) override;

  /*
   * Get the map of all compiled code objects, keyed by their address and also
   * their builtins and globals objects.
   */
  const UnorderedMap<CompilationKey, BorrowedRef<CompiledFunction>>&
  compiledCodes() const;

  /*
   * Get a range over all function objects parked by a JIT-disabling deopt,
   * along with the compile each one is still holding.
   */
  const UnorderedMap<
      BorrowedRef<PyFunctionObject>,
      BorrowedRef<CompiledFunction>>&
  deoptedFuncs();

  /*
   * Get the total time spent compiling functions thus far.
   */
  std::chrono::milliseconds totalCompileTime() const;

  /*
   * Adds time to the record of how much time has been spent compiling
   * functions.
   */
  void addCompileTime(std::chrono::nanoseconds time);
  /*
   * Clear cache of compiled code such that subsequent compilations are always
   * full rather than just re-binding pre-compiled code. Only intended to be
   * used during multithreaded_compile_test.
   */
  void clearForMultithreadedCompileTest();

  /*
   * Drop everything held on behalf of `func`, when it is destroyed or when the
   * collector clears it: its own registration on its compile, which also puts
   * it back on the interpreter entry point, and the nested compiles it is the
   * anchor for.
   *
   * The references come back to the caller rather than being released here.
   * Releasing the last one can run arbitrary code, including freeing this
   * Context at shutdown, so the caller must be done with the Context first.
   */
  [[nodiscard]] std::vector<Ref<CompiledFunction>> releaseFunction(
      BorrowedRef<PyFunctionObject> func);

  /*
   * Put every function that is still running one of this Context's compiles
   * back on the interpreter entry point, releasing the reference it owns.
   *
   * A JIT-compiled function's reference to its CompiledFunction is held
   * logically, and lookupFunc() uses its vectorcall entry to find its owner.
   * Once this Context is gone nothing can find those references again,
   * so they have to be handed back while it is still intact.
   *
   * Normally a no-op: jit::finalize() deopts every compiled function before
   * dropping the Context.  It's the callers that stand up a Context of their
   * own, such as the runtime tests, that reach here with functions attached.
   */
  void releaseFunctionCompileRefs();

#ifdef ENABLE_CODE_OBJECT_GC
  int traverseCode(BorrowedRef<PyCodeObject> code, visitproc visit, void* arg);
  [[nodiscard]] std::vector<Ref<CompiledFunction>> releaseCode(
      BorrowedRef<PyCodeObject> code);
#else
  /*
   * Have `data` hold `compiled` on behalf of a nested function, and have
   * `outer` - the function the nested code was found in - report that reference
   * to the garbage collector.
   *
   * A nested function's compile has to outlive any single instance of that
   * nested function, or creating the next instance recompiles it.  The
   * NestedCompileData bridges that gap because it is keyed by the nested code
   * object, which outlives the instances made from it.
   */
  void addNestedCompile(
      BorrowedRef<PyFunctionObject> outer,
      NestedCompileData& data,
      BorrowedRef<CompiledFunction> compiled);

  /*
   * Drop the compile `data` holds, along with its reporting anchor.
   */
  void clearNestedCompile(NestedCompileData& data);

  /*
   * Stop reporting `data`'s compile from its outer function, without dropping
   * the compile itself.
   */
  void unanchorNestedCompile(NestedCompileData& data);

  /*
   * The function that should report a compile of `code` to the GC: the function
   * the code was found in, falling back to `func` itself.
   */
  BorrowedRef<PyFunctionObject> nestedCompileAnchor(
      BorrowedRef<PyCodeObject> code,
      BorrowedRef<PyFunctionObject> func);

  /*
   * Report the nested compiles `outer` is the anchor for to a GC traversal.
   * Returns non-zero if the visit callback did.
   */
  int traverseNestedCompiles(
      BorrowedRef<PyFunctionObject> outer,
      visitproc visit,
      void* arg);

  /* Cheap gate so processes with no nested compiles pay nothing per traverse.
   */
  bool hasNestedCompiles() const {
    return !nested_compile_anchors_.empty();
  }

#endif

#ifndef ENABLE_CODE_OBJECT_GC
  NestedCompileData* getOrCreateNestedCompileData(
      BorrowedRef<> module_name,
      BorrowedRef<PyCodeObject> code,
      JitEligibility eligibility) override;

  NestedCompileData* findNestedCompileData(BorrowedRef<PyCodeObject> code);

  void eraseNestedCompileData(BorrowedRef<PyCodeObject> code);

  /*
   * Recompute the cached eligibility of every known NestedCompileData entry.
   * Needed when the JIT list changes, as eligibility is only sampled when an
   * entry is created.
   */
  void refreshNestedCompileData(ModuleState& state);

#endif

  // Methods moved from Runtime class

  void mlockProfilerDependencies();

  // Find a cache for the indirect static entry point for a function.
  void** findFunctionEntryCache(BorrowedRef<PyCodeObject> code);

  void clearFunctionEntryCache(BorrowedRef<PyCodeObject> code);

  // Checks to see if we already have an entry for indirect static entry point
  bool hasFunctionEntryCache(BorrowedRef<PyCodeObject> code) const;

  // Gets information about the primitive arguments that a function
  // is typed to.  Typed object references are explicitly excluded.
  _PyTypedArgsInfo* findFunctionPrimitiveArgInfo(
      BorrowedRef<PyCodeObject> code);

  // Invoke f with the DeoptStat for the given deopt index if it exists.
  // Returns true if the stat was found and f was called.
  //
  // Note: f runs while deopt_stats_mutex_ is held. If f triggers
  // recordDeopt() or clearDeoptStats(), the non-recursive mutex will
  // deadlock.
  template <typename F>
  bool ifDeoptStat(
      const CodeRuntime* code_runtime,
      std::size_t deopt_idx,
      F&& f) const {
    return withLock(deopt_stats_mutex_, [&]() {
      const DeoptStat* stat = deoptStat(code_runtime, deopt_idx);
      if (stat == nullptr) {
        return false;
      }
      f(*stat);
      return true;
    });
  }

  // Record that a deopt of the given index happened at runtime, with an
  // optional guilty value.
  void recordDeopt(
      CodeRuntime* code_runtime,
      std::size_t idx,
      BorrowedRef<> guilty_value);

  // Clear all deopt stats.
  void clearDeoptStats();

  // Get and clear inline cache stats.
  InlineCacheStats getAndClearLoadMethodCacheStats();
  InlineCacheStats getAndClearLoadTypeMethodCacheStats();

  using GuardFailureCallback = std::function<void(const DeoptMetadata&)>;

  // Add a function to be called when deoptimization occurs due to guard
  // failure. Intended to be used for testing/debugging only.
  void setGuardFailureCallback(GuardFailureCallback cb);
  // Record the failure and return whether recovery should be requested.
  bool guardFailed(CodeRuntime* code_runtime, const DeoptMetadata& deopt_meta);
  void clearGuardFailureCallback();

  // Release any references this Context holds to Python objects.
  void releaseReferences();

#ifdef ENABLE_PREFORK_MODEL
  StableStorage& stableStorage();
#endif

  const Builtins& builtins();

  // Some profilers need to walk the code_rt->code->qualname chain for jitted
  // functions on the call stack. The JIT rarely touches this memory and, as a
  // result, the OS may page it out. Out of process profilers (i.e. those that
  // use eBPF) that attempt to read the memory after it has been paged out will
  // fail; the read would cause a page fault which is currently unsupported
  // inside of an eBPF probe. Periodically calling this function will ensure
  // that the OS doesn't page out the memory too aggressively.
  //
  // Returns a PyListObject containing the qualnames of the units for which
  // memory was paged in.
  Ref<> pageInProfilerDependencies();

  // Validates that the assumptions a pending type watch was created with still
  // hold. Evaluated with the GIL held in watchPendingTypes(), after a
  // threaded/background compile finishes and before the watch is installed.
  // Must only use GIL-held-safe operations: no ThreadedCompileGILHolder, as
  // the compile context is still active when finalizing on a background
  // worker.
  using TypeWatchValidator = std::function<bool()>;

  // When type is modified or an instance of type has __class__ assigned to,
  // call patcher->maybePatch(new_ty).
  //
  // During threaded/background compilation the actual type watch cannot be
  // installed (it needs the interpreter state), so the watch is deferred to
  // watchPendingTypes(). `validate` re-checks the assumptions the compiled
  // code relies on; if it reports false the type may have changed while the
  // GIL was released, so the patcher is eagerly patched instead of watched.
  void watchType(
      BorrowedRef<PyTypeObject> type,
      TypeDeoptPatcher* patcher,
      TypeWatchValidator validate = nullptr);

  // Stops watching for a specific TypeDeoptPatcher.
  void unwatch(TypeDeoptPatcher* patcher) override;

  // Validates that the assumptions a pending function watch was created with
  // still hold. Evaluated with the GIL held in watchPendingFuncs(), after a
  // threaded/background compile finishes.
  using FuncWatchValidator = std::function<bool()>;

  // Watch func for __code__ swaps, calling patcher->patch() when one
  // happens (via notifyFuncModified).
  void watchFunc(
      BorrowedRef<PyFunctionObject> func,
      FuncCodeDeoptPatcher* patcher,
      FuncWatchValidator validate);

  // Stops watching for a specific FuncCodeDeoptPatcher.
  void unwatchFunc(FuncCodeDeoptPatcher* patcher) override;

  // Callback for when a function's __code__ is swapped out (from
  // pyjit::funcModified, before func_code is updated). Patches every
  // registered patchpoint that inlined the old code.
  void notifyFuncModified(BorrowedRef<PyFunctionObject> func);

  // Callback for when a type is modified or destroyed. lookup_type should be
  // the type that triggered the call (the type that's being
  // modified/deleted/otherwise messed with), and new_type should be the "new"
  // type that is taking its place.
  //
  // In the case of a modification, this new type will be the same as
  // lookup_type, and for type destruction it will be nullptr. For __class__
  // assignment, it will be the new type assigned to the object, in case the
  // deopt patcher determines that the new type is still suitable for the
  // specialized code.
  void notifyTypeModified(
      BorrowedRef<PyTypeObject> lookup_type,
      BorrowedRef<PyTypeObject> new_type);

  // Checks to see if we've compiled a code but not yet created a
  // CompiledFunction object.
  bool hasCompletedCompile(const CompilationKey& key);

  // Defer attaching a function to a compile shared with another function.
  // finalizePendingCompiles() completes this after compilation.
  //
  // Takes over `func`, an owned reference the caller acquired while it held
  // the GIL.  Referencing the function here instead would poke a refcount with
  // the GIL released and race the interpreter.  Returns it again, for the
  // caller to release, if the function is already waiting for this compile.
  Ref<PyFunctionObject> addDeferredFinalization(
      const CompilationKey& key,
      Ref<PyFunctionObject>&& func);

  // Publish completed worker compiles and finalize waiting functions after
  // either serial or multithreaded compilation.
  void finalizePendingCompiles();
  void completeRecompile(BackgroundCompileTask& task);
  void adoptRecompile(
      BorrowedRef<PyFunctionObject> func,
      BorrowedRef<CompiledFunction> expected,
      BorrowedRef<CompiledFunction> compiled);

  // Notifies that a compilation is complete. If we're not in multi-threaded
  // compile the CompiledFunction will immediately be created, otherwise the
  // CompiledFunctionData will be preserved until the multi-threaded compile can
  // finalize things.
  //
  // Takes over `func` as addDeferredFinalization() does, and returns it again
  // if it wasn't needed.
  Ref<PyFunctionObject> codeCompiled(
      CompilationKey& key,
      CompiledFunctionData&& compiled_func,
      Ref<PyFunctionObject>&& func);

  BorrowedRef<> strBuildClass();

  void watchPendingTypes();
  void watchPendingFuncs();
  void fixupFunctionEntryCachePostMultiThreadedCompile();

  const hir::Type& typeForCommonConstant(int i) const;

  // Accept a CompiledFunctionData for deferred cleanup.  The data will be
  // kept alive until processDeferredCleanup() determines no thread is
  // executing the associated code.
  void deferCompiledData(
      Ref<> code,
      Ref<> builtins,
      Ref<> globals,
      CompiledFunctionData* data) override;

  // Walk all thread stacks and release deferred compilation data that is no
  // longer in use.
  void processDeferredCleanup();

  // --- JIT-to-JIT reverse index -------------------------------------------
  // Support O(callers) relinking of stale JIT-to-JIT call sites.  See the
  // callers/callees fields on CompiledFunctionData.

  // Index this blob so lookupCodeOwner() can map any address inside it back to
  // its CompiledFunctionData.  No-op for code that never participates in
  // JIT-to-JIT calls.  Called once when the CompiledFunction is created.
  void registerCodeOwner(CompiledFunctionData* data);

  // Map a code address (e.g. a call site) to the CompiledFunctionData whose
  // blob contains it, or nullptr if none.  Thread-safe.
  CompiledFunctionData* lookupCodeOwner(uintptr_t addr);

  // Record that `caller` has a direct call patched into `callee`'s register
  // entry (mirrored edge).  Thread-safe; called from the link shim.
  void recordJitToJitEdge(
      CompiledFunctionData* caller,
      CompiledFunctionData* callee);

  // Reclamation step for the set of blobs about to be freed: revert live
  // callers of any stale callee back to the link trampoline, then detach every
  // freed blob from the reverse index.  Must run with the world stopped (or GIL
  // held) so no call site is executed or patched concurrently.
  void retireJitToJitCode(CompiledFunctionData* data) override;
  void retireJitToJitCodeBatch(const std::vector<CompiledFunctionData*>& data);

  void relinkAndDetachStaleCode(
      const std::vector<CompiledFunctionData*>& freed);

#ifndef ENABLE_CODE_OBJECT_GC
  // Map of all code objects to the functions that they were found in.
  // Needed for printing the name of the code object and for preloading.
  UnorderedMap<BorrowedRef<PyCodeObject>, BorrowedRef<PyFunctionObject>>&
  codeOuterFunctions() {
    return code_outer_funcs_;
  }

  // The nested code objects registered in codeOuterFunctions() as found in each
  // function.
  UnorderedMap<
      BorrowedRef<PyFunctionObject>,
      std::vector<BorrowedRef<PyCodeObject>>>&
  outerFuncNestedCodes() {
    return outer_func_nested_codes_;
  }
#endif

#ifdef ENABLE_PREFORK_MODEL
  ContextStableStorage stable_storage_;
#endif
  SlabArena<void*> pointer_caches_;

  FunctionEntryCacheMap function_entry_caches_;

  // Background compilation state: a single long-lived worker consuming the
  // queue. Lives as a member of Context so its lifetime is tied to the JIT
  // context.
  BackgroundCompileRegistry background_compile_registry_;

  BackgroundCompileRegistry& backgroundCompileRegistry() {
    return background_compile_registry_;
  }
  const BackgroundCompileRegistry& backgroundCompileRegistry() const {
    return background_compile_registry_;
  }

  template <typename F>
  decltype(auto) withLock(std::mutex& lock, F&& f) const {
    if constexpr (kFreeThreadedBuild) {
      std::lock_guard<std::mutex> guard(lock);
      return f();
    }
    return f();
  }

  std::vector<DeoptMetadata> deopt_metadata_;
  DeoptStats deopt_stats_;
  // Only needed in free-threaded builds; kept unconditional so callers can use
  // kFreeThreadedBuild instead of #ifdefs.
  mutable std::mutex deopt_stats_mutex_;
  mutable std::mutex deferred_compile_data_mutex_;
  // Guards the JIT-to-JIT reverse index: code_owner_index_ and every
  // CompiledFunctionData's callers/callees.  Leaf lock -- never
  // acquire another lock while holding it.
  static std::mutex reverse_index_mutex_;

  // Get the stat object for a given deopt. It will not exist if the deopt has
  // never been hit. Caller must hold deopt_stats_mutex_ in free-threaded
  // builds.
  const DeoptStat* deoptStat(
      const CodeRuntime* code_runtime,
      std::size_t deopt_idx) const;

  GuardFailureCallback guard_failure_callback_;

  Builtins builtins_;

  std::unordered_map<
      BorrowedRef<PyTypeObject>,
      std::unordered_set<TypeDeoptPatcher*>>
      type_deopt_patchers_;

  Ref<> str_build_class_;

  // A type watch deferred during threaded/background compilation, along with
  // the validator for the assumptions the compiled code made about the type.
  struct PendingTypeWatch {
    TypeDeoptPatcher* patcher;
    TypeWatchValidator validate;
  };
  std::unordered_map<BorrowedRef<PyTypeObject>, std::vector<PendingTypeWatch>>
      pending_watches_;

  std::unordered_map<
      BorrowedRef<PyFunctionObject>,
      std::unordered_set<FuncCodeDeoptPatcher*>>
      func_deopt_patchers_;

  // A function watch deferred during threaded/background compilation, along
  // with the validator for the assumptions the compiled code made about the
  // function's code object.
  struct PendingFuncWatch {
    BorrowedRef<PyFunctionObject> func;
    FuncCodeDeoptPatcher* patcher;
    FuncWatchValidator validate;
  };
  std::vector<PendingFuncWatch> pending_func_watches_;

  std::vector<hir::Type> common_constant_types_;

 private:
  WatcherState& watcher_state_;

  template <typename F>
  void forEachCompiledFunction(F&& visit) {
#ifdef ENABLE_CODE_OBJECT_GC
    for (auto& [_, compiles] : code_compilations_) {
      for (auto& compiled : compiles) {
        visit(BorrowedRef<CompiledFunction>{compiled});
      }
    }
#else
    for (auto& [_, compiled] : compiled_codes_) {
      visit(compiled);
    }
    for (auto& [_, compiled] : retired_compiled_codes_) {
      visit(compiled);
    }
#endif
  }

  /* Deopts a function but doesn't touch deopted_funcs_. */
  bool deoptFuncImpl(BorrowedRef<PyFunctionObject> func);

  /*
   * Steal whatever registration `func` has on its compile, whether it is on the
   * compiled entry point or parked by a deopt-all.
   */
  Ref<CompiledFunction> stealFuncRegistration(
      BorrowedRef<PyFunctionObject> func);

#ifndef ENABLE_CODE_OBJECT_GC
  /* Steal the nested compiles that `outer` is the anchor for. */
  void stealNestedCompiles(
      BorrowedRef<PyFunctionObject> outer,
      std::vector<Ref<CompiledFunction>>& funcs);

#endif

#ifndef ENABLE_PREFORK_MODEL
  InlineCacheStats getAndClearInlineCacheStats(InlineCacheSite::Kind kind);
#endif

  /*
   * Map of all compiled code objects, keyed by their address and also their
   * builtins and globals objects.
   */
  UnorderedMap<CompilationKey, BorrowedRef<CompiledFunction>> compiled_codes_;
  // Borrowed index for functions still using an older generation. Its owners
  // keep the wrapper alive; destruction hands native data to deferred cleanup.
  UnorderedMap<vectorcallfunc, BorrowedRef<CompiledFunction>>
      retired_compiled_codes_;

  /* Set of which functions were JIT-compiled but have since been deopted.
   *
   * Only includes functions deopted due to being disabled so is empty when
   * the JIT is enabled.
   */
  UnorderedMap<BorrowedRef<PyFunctionObject>, BorrowedRef<CompiledFunction>>
      deopted_funcs_;

#ifdef ENABLE_CODE_OBJECT_GC
  // Each code object owns one reference per distinct CompiledFunction,
  // reported once by its GC slots.
  using CodeCompilations = UnorderedSet<
      Ref<CompiledFunction>,
      RefHasher<CompiledFunction>,
      std::equal_to<>>;
  UnorderedMap<BorrowedRef<PyCodeObject>, CodeCompilations> code_compilations_;
  UnorderedMap<vectorcallfunc, BorrowedRef<CompiledFunction>> compiled_entries_;

  void retainCodeCompile(
      BorrowedRef<PyCodeObject> code,
      BorrowedRef<CompiledFunction> compiled);
#else
  /*
   * Index from an outer function to the nested-compile entries whose references
   * it reports to the garbage collector.  See addNestedCompile() for why that
   * reporting is what keeps the compiles collectable.
   *
   * Holds no references of its own: the single reference to each compile lives
   * on the NestedCompileData, and this only says who is responsible for it.
   */
  UnorderedMap<BorrowedRef<PyFunctionObject>, std::vector<NestedCompileData*>>
      nested_compile_anchors_;

#endif

  /*
   * Compilations that are currently active, with compilation origins so fork
   * cleanup can discard background work while preserving foreground work.
   */
  UnorderedMap<CompilationKey, CompilationOrigin> active_compiles_;

  /*
   * Compilations which have been finished but we haven't created the
   * CompiledFunction objects yet. These are used in the multi-threaded compile
   * case to avoid creating CompiledFunction objects until after all the
   * compiles have completed.
   */
  UnorderedMap<
      CompilationKey,
      std::pair<CompiledFunctionData, Ref<PyFunctionObject>>>
      completed_compiles_;

  /*
   * Functions that need to be finalized with already-existing
   * CompiledFunctions. This happens when lookupCode finds a pre-existing
   * CompiledFunction during multi-threaded compile - we can't call
   * finalizeFunc on a worker thread because it does Python allocations.
   *
   * Stores the compilation key rather than the CompiledFunction that lookupCode
   * returned, so that a compile forgotten between scheduling and finalization
   * simply isn't found rather than being resurrected.
   */
  std::vector<std::pair<Ref<PyFunctionObject>, CompilationKey>>
      deferred_finalizations_;

  /*
   * Code which is being kept alive in case it was in use when
   * clearCache was called. Only intended to be used during
   * multithreaded_compile_test.
   */
  std::vector<Ref<CompiledFunction>> orphaned_compiled_codes_;

  std::atomic_size_t total_compile_time_ms_;

#ifndef ENABLE_CODE_OBJECT_GC
  // Map of all code objects to the functions that they were found in.
  UnorderedMap<BorrowedRef<PyCodeObject>, BorrowedRef<PyFunctionObject>>
      code_outer_funcs_;

  // The nested code objects registered in code_outer_funcs_ as found in each
  // function, kept so that they are unregistered exactly when it dies:
  // searching its code again by then can miss some, since its __module__ may
  // have been reassigned or cleared by the GC, or the JIT list changed. Keys
  // and codes are only compared, never dereferenced. A recorded code can't
  // dangle: it is reachable from its function's func_code->co_consts, and
  // funcModified() drops the record before func_code changes.
  UnorderedMap<
      BorrowedRef<PyFunctionObject>,
      std::vector<BorrowedRef<PyCodeObject>>>
      outer_func_nested_codes_;

  UnorderedMap<BorrowedRef<PyCodeObject>, std::unique_ptr<NestedCompileData>>
      nested_compile_data_;
#endif

  std::unordered_multimap<OwnedCompilationKey, Ref<CompiledFunctionData>>
      deferred_compiled_data_;

  // JIT-to-JIT reverse index: maps each compiled blob's start address to its
  // CompiledFunctionData, so a call-site address can be resolved to its owning
  // function.  Ordered by blob start for range lookups.  Guarded by
  // reverse_index_mutex_.
  static std::map<uintptr_t, CompiledFunctionData*> code_owner_index_;
};

// A CompilerContext is like a Context but it also holds a compiler object
// of the consumers choosing.
template <typename T>
class CompilerContext : public Context {
 public:
  explicit CompilerContext(WatcherState& watcher_state)
      : Context{watcher_state} {}

  T& compiler() {
    return compiler_;
  }

 private:
  T compiler_;
};

// Keep deferred data for generations in JIT frames.
void retainActiveDeferredData(
    std::unordered_multimap<OwnedCompilationKey, Ref<CompiledFunctionData>>&
        pending,
    std::unordered_multimap<OwnedCompilationKey, Ref<CompiledFunctionData>>&
        still_active);

// Get the global JIT context. Returns nullptr if the JIT is not initialized.
// This is equivalent to jitCtx() but can be used without depending on pyjit.
Context* getContext();

// Functions are enumerated by walking the GC heap, so this is O(heap size) and
// is only suitable for infrequent operations, not for anything on a call path.
std::vector<Ref<PyFunctionObject>> getCompiledFunctions();

} // namespace cinderx::jit
