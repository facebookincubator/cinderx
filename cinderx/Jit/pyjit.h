// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/hir/preload.h"
#include "cinderx/Jit/pyjit_result.h"
#include "cinderx/Jit/threaded_compile_queue.h"

#include <vector>

namespace cinderx {
struct ModuleState;
}

namespace cinderx::jit {

/*
 * This defines the global public API for the JIT that is consumed by the
 * runtime.
 *
 * These methods assume that the GIL is held unless it is explicitly stated
 * otherwise.
 */

/*
 * Initialize any global state required by the JIT.
 *
 * This must be called before attempting to use the JIT.
 *
 * Returns 0 on success, -1 on error, or -2 if we just printed the JIT args.
 */
int initialize(BorrowedRef<> cinderx_module);

// Temporary strong reference to the _cinderx module, held while a JIT entry
// point compiles a function or runs it. On Python 3.12 a daemon thread that
// tries to take the GIL during finalization exits via PyThread_exit_thread(),
// whose forced unwind runs this destructor with no thread state attached. If
// that was the last reference, releasing it would deallocate the module
// without the GIL, so the reference is leaked instead; the process is exiting.
class ModuleOwner {
 public:
  ModuleOwner() = default;
  explicit ModuleOwner(Ref<> module) : module_{std::move(module)} {}
  ModuleOwner(const ModuleOwner&) = delete;
  ModuleOwner(ModuleOwner&&) = delete;
  ModuleOwner& operator=(const ModuleOwner&) = delete;
  ModuleOwner& operator=(ModuleOwner&&) = delete;

  ~ModuleOwner();

  BorrowedRef<> get() const {
    return module_;
  }

  bool operator!=(std::nullptr_t) const {
    return module_ != nullptr;
  }

 private:
  Ref<> module_;
};

// Returns an empty owner if the native module is unavailable or being
// destroyed.
ModuleOwner retainModuleOwner();
ModuleOwner retainModuleOwner(ModuleState& state);

/*
 * Clean up any resources allocated by the JIT.
 *
 * This is intended to be called at interpreter shutdown in Py_Finalize().
 */
void finalize(ModuleState& state);

// Stop new compilation and drain workers while they can still acquire the GIL.
// Keep runtime resources alive until finalize().
void beginShutdown(ModuleState& state);

/*
 * Stop the background-compilation worker (if any) and cancel all in-flight
 * background compiles to finish.
 *
 * Background compilation stays disabled afterwards; this is only meant to be
 * called on the way out of the interpreter, and a worker started after the
 * drain can no longer be joined once the runtime is finalizing.  Background
 * compilation comes back when the JIT is re-initialized, which builds a fresh
 * registry.
 */
void cancelBackgroundCompiles(Context& ctx);

/*
 * Overwrite the entry point of a function so that it tries to JIT-compile
 * itself in the future.
 *
 * By default this will trigger the JIT the next time the function is called,
 * unless AutoJIT is enabled, in that case the function will compile after it is
 * called more times than the AutoJIT threshold.  Before that it will run
 * through the interpreter.
 *
 * Return true if the function was successfully scheduled for compilation, or if
 * it is already compiled.
 */
bool scheduleJitCompile(ModuleState& state, BorrowedRef<PyFunctionObject> func);

/*
 * JIT compile func and patch its entry point.
 *
 * On success, positional only calls to func will use the JIT compiled version.
 */
Result compileFunction(ModuleState& state, BorrowedRef<PyFunctionObject> func);

// Adopt the current compilation or request a background replacement for the
// generation executing func. Completion publishes to the triggering function.
void scheduleRecompile(
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<CompiledFunction> expected);

/*
 * If func is JIT-compiled (or becomes JIT-compiled by this call), return
 * its compiled entry point.  Returns nullptr when the function should be
 * interpreted; PyErr_Occurred() distinguishes a compilation error (fail the
 * frame) from a plain miss.  Intended to be called from the frame evaluator
 * for functions that never pass through their vectorcall.
 */
vectorcallfunc checkCompileFunction(PyFunctionObject* func);

/*
 * Preload a function, along with any functions that it calls that we might want
 * to compile afterwards as well.  This is to support inlining and faster
 * invokes for Static Python functions.
 *
 * Setting the `forcePreload` will bypass the "might want to compile" logic and
 * force all the preloads to happen unconditionally.
 *
 * Return the functions that were successfully preloaded and not invalidated
 * by re-entrant execution. An empty list can mean all targets were invalidated;
 * PyErr_Occurred() distinguishes this from a Python error during preloading.
 */
std::vector<CompilationUnit> preloadFuncAndDeps(
    ModuleState& state,
    BorrowedRef<PyFunctionObject> func,
    bool forcePreload = false);

/*
 * Inform the JIT that a code, function, or type object is being modified or
 * destroyed.
 */
// Callers hold FreeThreadedJITEntrypointGuard during code/function cleanup.
void codeDestroyed(Context& ctx, BorrowedRef<PyCodeObject> code);
// Callers release returned references after their entry guard.
[[nodiscard]] std::vector<Ref<CompiledFunction>> funcDestroyed(
    ModuleState& state,
    BorrowedRef<PyFunctionObject> func);
void funcModified(ModuleState& state, BorrowedRef<PyFunctionObject> func);
void typeDestroyed(BorrowedRef<PyTypeObject> type);
void typeModified(BorrowedRef<PyTypeObject> type);
void typeNameModified(BorrowedRef<PyTypeObject> type);

// Exposed for unit tests
//
// Takes ownership of `func`, which the caller must have referenced while it
// held the GIL, and hands it to whichever structure ends up keeping the
// function alive past this call.  The returned reference is whatever was left
// over -- null once something took the function over.  Threaded compiles run
// with the GIL released and so cannot reference or release the function
// themselves; they must pass one in and give the leftover back to someone who
// releases it under the GIL.
std::pair<Result, Ref<PyFunctionObject>> compilePreloaderImpl(
    jit::CompilerContext<Compiler>* jit_ctx,
    const hir::Preloader& preloader,
    Ref<PyFunctionObject>&& func,
    std::unique_ptr<CompiledFunctionData>* replacement = nullptr,
    bool keep_reservation = false,
    Profile* profile = nullptr);

bool isPreforkCompilationEnabled();

} // namespace cinderx::jit
