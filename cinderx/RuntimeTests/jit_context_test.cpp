// Copyright (c) Meta Platforms, Inc. and affiliates.
#include <gtest/gtest.h>

#include "cinderx/Common/ref.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/bytecode.h"
#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/pyjit.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/Jit/type_deopt_patchers.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <vector>

namespace cinderx {

using namespace cinderx::jit;

using JITModuleTest = RuntimeTest;

TEST_F(
    JITModuleTest,
    PageInProfilerDependenciesWithoutContextReturnsEmptyList) {
  ModuleState* state = moduleState();
  Ref<> query = Ref<>::steal(PyObject_GetAttrString(
      state->cinderx_module, "page_in_profiler_dependencies"));
  ASSERT_NE(query, nullptr);

  std::unique_ptr<IJitContext> saved = std::move(state->jit_context);
  Ref<> result = Ref<>::steal(PyObject_CallNoArgs(query));
  state->jit_context = std::move(saved);

  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(PyList_Check(result));
  EXPECT_EQ(PyList_Size(result), 0);
  EXPECT_EQ(PyErr_Occurred(), nullptr);
}

TEST_F(JITModuleTest, InlineCacheStatsWithoutContextReturnsEmptyDict) {
  ModuleState* state = moduleState();
  Ref<> query = Ref<>::steal(PyObject_GetAttrString(
      state->cinderx_module, "get_and_clear_inline_cache_stats"));
  ASSERT_NE(query, nullptr);

  std::unique_ptr<IJitContext> saved = std::move(state->jit_context);
  Ref<> result = Ref<>::steal(PyObject_CallNoArgs(query));
  state->jit_context = std::move(saved);

  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(PyDict_Check(result));
  EXPECT_EQ(PyDict_Size(result), 0);
  EXPECT_EQ(PyErr_Occurred(), nullptr);
}

TEST_F(JITModuleTest, ForceCompileWithoutModuleStateRaises) {
  Ref<> native = Ref<>::steal(PyImport_ImportModule("_cinderx"));
  ASSERT_NE(native, nullptr);
  Ref<> force_compile =
      Ref<>::steal(PyObject_GetAttrString(native, "force_compile"));
  ASSERT_NE(force_compile, nullptr);
  Ref<> receiver = Ref<>::steal(PyModule_New("no_state"));
  ASSERT_NE(receiver, nullptr);
  Ref<PyFunctionObject> func{compileAndGet("def func(): return 42", "func")};
  ASSERT_NE(func, nullptr);

  Ref<> result =
      Ref<>::steal(PyCFunction_GetFunction(force_compile)(receiver, func));
  EXPECT_EQ(result, nullptr);
  ASSERT_TRUE(PyErr_ExceptionMatches(PyExc_RuntimeError));
  Ref<> error = Ref<>::steal(PyErr_GetRaisedException());
  ASSERT_NE(error, nullptr);
  Ref<> message = Ref<>::steal(PyObject_Str(error));
  ASSERT_NE(message, nullptr);
  EXPECT_EQ(
      PyUnicode_CompareWithASCIIString(message, "PYJIT_NOT_INITIALIZED"), 0);
}

TEST_F(JITModuleTest, ForcedVectorcallWithoutModuleStateFallsBack) {
  runCode(R"(
import cinderx.jit
def func():
    return 42
assert cinderx.jit.lazy_compile(func)
)");
  Ref<PyFunctionObject> func{getGlobal("func")};
  ASSERT_NE(func, nullptr);
  Ref<> receiver = Ref<>::steal(PyModule_New("no_state"));
  ASSERT_NE(receiver, nullptr);
  ModuleState* state = moduleState();
  BorrowedRef<> saved = state->cinderx_module;
  state->cinderx_module = receiver;
  Ref<> result = Ref<>::steal(PyObject_CallNoArgs(func));
  state->cinderx_module = saved;

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
  EXPECT_FALSE(isJitCompiled(func));
  EXPECT_EQ(PyErr_Occurred(), nullptr);
}

TEST_F(JITModuleTest, CompilationQueryUsesReceiverContext) {
  Ref<> native = Ref<>::steal(PyImport_ImportModule("_cinderx"));
  ASSERT_NE(native, nullptr);
  Ref<> query =
      Ref<>::steal(PyObject_GetAttrString(native, "get_compilation_time"));
  ASSERT_NE(query, nullptr);
  auto* state = getModuleState(PyCFunction_GetSelf(query));
  auto* ctx = static_cast<Context*>(state->jit_context.get());
  ASSERT_NE(ctx, nullptr);
  ctx->addCompileTime(std::chrono::milliseconds{7});

  // A singleton lookup would see no context and report zero.
  ModuleState alternate;
  ModuleState* saved = s_cinderx_state;
  s_cinderx_state = &alternate;
  Ref<> result = Ref<>::steal(PyObject_CallNoArgs(query));
  s_cinderx_state = saved;

  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), ctx->totalCompileTime().count());
}

TEST_F(JITModuleTest, FrameEntryIgnoresEntryPointOfAnotherCode) {
  const char* src = R"(
def compiled(x):
  return x + 1

def copy(x):
  y = x * 2
  return y - x
)";
  Ref<PyFunctionObject> compiled(compileAndGet(src, "compiled"));
  Ref<PyFunctionObject> copy(compileAndGet(src, "copy"));
  ASSERT_EQ(compileFunction(*moduleState(), compiled), Result::OK);
  ASSERT_TRUE(isJitCompiled(compiled));
  EXPECT_EQ(checkCompileFunction(compiled), compiled->vectorcall);

  // As Dynamo's _PyFunction_CopyWithNewCode does.
  copy->vectorcall = compiled->vectorcall;
  EXPECT_NE(checkCompileFunction(copy), compiled->vectorcall);
}

class JITContextTest : public RuntimeTest {
 public:
  void SetUp() override {
    RuntimeTest::SetUp();
    jit_ctx_ = std::make_unique<CompilerContext<Compiler>>(
        moduleState()->watcher_state);
    ASSERT_NE(jit_ctx_, nullptr) << "Failed creating jit context";
  }

  void TearDown() override {
    jit_ctx_.reset();
    RuntimeTest::TearDown();
  }

  std::unique_ptr<CompilerContext<Compiler>> jit_ctx_;
};

TEST_F(JITContextTest, FirstBuiltinLookupDuringDetachedCompilation) {
  bool found;
  {
    ThreadedCompileContext compile;
    compile.releaseGil();
    found = jit_ctx_->builtins().find("len").has_value();
  }
  EXPECT_TRUE(found);
}

std::vector<const hir::PreloadedImport*> importRecords(
    const hir::Preloader& preloader) {
  std::vector<const hir::PreloadedImport*> records;
  for (const auto& instr : BytecodeInstructionBlock{preloader.code()}) {
    if (instr.opcode() != IMPORT_NAME && instr.opcode() != EAGER_IMPORT_NAME) {
      continue;
    }
    if (const auto* info = preloader.preloadedImport(instr.baseOffset())) {
      EXPECT_EQ(info->opcode, instr.opcode());
      records.push_back(info);
    }
  }
  return records;
}

TEST_F(JITContextTest, PreloaderCanonicalImportsPopulateSiteRecords) {
  const char* src = R"(
import types

def func():
    import types
    from types import SimpleNamespace
    return types, SimpleNamespace
)";
  Ref<PyFunctionObject> func{compileAndGet(src, "func")};
  std::unique_ptr<hir::Preloader> preloader{
      hir::Preloader::make(hir::PreloadUnit{func})};
  ASSERT_NE(preloader, nullptr);

  std::vector<const hir::PreloadedImport*> records = importRecords(*preloader);
  ASSERT_EQ(records.size(), 2);

  const hir::PreloadedImport* import_name = records[0];
  const hir::PreloadedImport* import_from = records[1];
  ASSERT_TRUE(import_name->from_members.empty());
  ASSERT_EQ(import_from->from_members.size(), 1);
  EXPECT_EQ(
      PyUnicode_CompareWithASCIIString(
          import_from->from_members[0].name, "SimpleNamespace"),
      0);

  for (const hir::PreloadedImport* info : records) {
    EXPECT_EQ(
        ftAtomicLoadPtrAcquire(*info->full_module.cache),
        info->full_module.expected);
    EXPECT_EQ(
        ftAtomicLoadPtrAcquire(*info->returned_module.cache),
        info->returned_module.expected);
    EXPECT_EQ(
        ftAtomicLoadPtrAcquire(*info->import_func.cache),
        info->import_func.expected);
    EXPECT_TRUE(PyDict_CheckExact(info->modules));
    EXPECT_TRUE(PyDict_CheckExact(info->source_module_dict));
  }
  EXPECT_EQ(
      ftAtomicLoadPtrAcquire(*import_from->from_members[0].value.cache),
      import_from->from_members[0].value.expected);
}

TEST_F(JITContextTest, PreloaderUnsafeImportFormsDoNotPopulateRecords) {
  const char* src = R"(
def replacement_import(*args, **kwargs):
    return None

def template():
    import types

custom = type(template)(
    template.__code__,
    {"__builtins__": {"__import__": replacement_import}},
)

def relative():
    from . import missing
)";
  runCode(src);

  for (const char* name : {"custom", "relative"}) {
    Ref<PyFunctionObject> func{getGlobal(name)};
    std::unique_ptr<hir::Preloader> preloader{
        hir::Preloader::make(hir::PreloadUnit{func})};
    ASSERT_NE(preloader, nullptr);
    EXPECT_TRUE(importRecords(*preloader).empty()) << name;
  }

#if PY_VERSION_HEX >= 0x030F0000
  runCode(R"(
import dis

def lazy_template():
    import types

code = bytearray(lazy_template.__code__.co_code)
for instr in dis.get_instructions(lazy_template):
    if instr.opname == "IMPORT_NAME":
        code[instr.offset + 1] = (instr.arg & ~3) | 1
lazy = type(lazy_template)(
    lazy_template.__code__.replace(co_code=bytes(code)),
    globals(),
)
)");
  Ref<PyFunctionObject> lazy_func{getGlobal("lazy")};
  std::unique_ptr<hir::Preloader> lazy_preloader{
      hir::Preloader::make(hir::PreloadUnit{lazy_func})};
  ASSERT_NE(lazy_preloader, nullptr);
  EXPECT_TRUE(importRecords(*lazy_preloader).empty());
#endif
}

TEST_F(JITContextTest, PreloaderDeclinesCinderXModuleImports) {
  const char* src = R"(
def import_module():
    import _cinderx

def import_member():
    from _cinderx import _next_or_sentinel
)";
  runCode(src);

  for (const char* name : {"import_module", "import_member"}) {
    Ref<PyFunctionObject> func{getGlobal(name)};
    std::unique_ptr<hir::Preloader> preloader{
        hir::Preloader::make(hir::PreloadUnit{func})};
    ASSERT_NE(preloader, nullptr);
    EXPECT_TRUE(importRecords(*preloader).empty()) << name;
  }
}

TEST_F(JITContextTest, UnwatchableBuiltins) {
  // This is a C++ test rather than in test_cinderjit so we can guarantee a
  // fresh runtime state with a watchable builtins dict when the test begins.
  const char* py_src = R"(
import builtins

def del_foo():
    global foo
    del foo

def func():
    foo
    builtins.__dict__[42] = 42
    del_foo()

foo = "hello"
)";

  Ref<PyFunctionObject> func(compileAndGet(py_src, "func"));
  std::unique_ptr<hir::Preloader> preloader(
      hir::Preloader::make(
          hir::PreloadUnit{func}, makeFrameReifier(func->func_code)));

  // compilePreloaderImpl() expects its caller to have already claimed the
  // compile under the GIL; the production entry points do that in
  // admitCompile(), so a direct call has to register the key itself.
  ASSERT_TRUE(jit_ctx_->addActiveCompile(
      CompilationKey{
          preloader->code(), preloader->builtins(), preloader->globals()}));

  auto [comp_result, unclaimed] = compilePreloaderImpl(
      jit_ctx_.get(), *preloader, Ref<PyFunctionObject>::create(func));
  ASSERT_EQ(comp_result, Result::OK);

  auto empty_tuple = Ref<>::steal(PyTuple_New(0));
  auto result = Ref<>::steal(PyObject_Call(func, empty_tuple, nullptr));
  ASSERT_EQ(result, Py_None);
}

// A compile run detached from the GIL under a ThreadedCompileContext
// defers owning its codegen references to finalizePendingCompiles(),
// where the GIL is already held, instead of acquiring it at the end of
// Compiler::compile(). The deferred references must land in the
// CodeRuntime when the compile is published: the code, globals, and
// builtins references are always collected during codegen, so the runtime
// must traverse at least those three afterwards, and the function must
// run. The preloader stays alive across finalization, as a detached
// worker's preloader manager does.
TEST_F(JITContextTest, DeferredReferencesTransferredByFinalize) {
  Ref<PyFunctionObject> func{
      compileAndGet("def func():\n    return 42\n", "func")};
  std::unique_ptr<hir::Preloader> preloader{hir::Preloader::make(
      hir::PreloadUnit{func}, makeFrameReifier(func->func_code))};
  ASSERT_NE(preloader, nullptr);
  ASSERT_TRUE(jit_ctx_->addActiveCompile(
      CompilationKey{
          preloader->code(), preloader->builtins(), preloader->globals()}));

  {
    ThreadedCompileContext compile;
    // Hand the reference down before detaching, as a compile worker
    // does: creating a reference with the GIL released races the
    // interpreter. Detach so the compile defers its reference transfer
    // instead of acquiring the GIL for it.
    auto func_arg = Ref<PyFunctionObject>::create(func);
    PyThreadState* saved = PyEval_SaveThread();
    auto [comp_result, unclaimed] =
        compilePreloaderImpl(jit_ctx_.get(), *preloader, std::move(func_arg));
    PyEval_RestoreThread(saved);
    ASSERT_EQ(comp_result, Result::OK);
    // Stashed in completed_compiles_: not published yet.
    EXPECT_EQ(unclaimed.get(), nullptr);
    EXPECT_EQ(
        jit_ctx_->lookupCode(
            preloader->code(), preloader->builtins(), preloader->globals()),
        nullptr);
    jit_ctx_->finalizePendingCompiles();
  }

  BorrowedRef<CompiledFunction> compiled = jit_ctx_->lookupCode(
      preloader->code(), preloader->builtins(), preloader->globals());
  ASSERT_NE(compiled, nullptr);
  EXPECT_TRUE(isJitCompiled(func));
  EXPECT_TRUE(compiled->data()->pending_references.empty());
  EXPECT_TRUE(compiled->data()->pending_strong_references.empty());

  int visited = 0;
  auto visit = [](PyObject*, void* arg) {
    ++*static_cast<int*>(arg);
    return 0;
  };
  ASSERT_EQ(compiled->runtime()->traverse(visit, &visited), 0);
  EXPECT_GE(visited, 3);

  auto empty_tuple = Ref<>::steal(PyTuple_New(0));
  auto result = Ref<>::steal(PyObject_Call(func, empty_tuple, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_TRUE(isIntEquals(result, 42));
}

// Releasing a dying function's compile only touches state guarded by the GIL,
// so it must not wait for the compilation lock, which background compiles take
// without the GIL.
TEST_F(JITContextTest, ReleaseFunctionDoesNotWaitForCompilationLock) {
  if constexpr (kFreeThreadedBuild) {
    SKIP("Free-threaded builds serialize on the compilation lock");
  }

  runCode(R"(
import cinderx.jit

def make_adder():
    return lambda x: x + 1

adder = make_adder()
assert cinderx.jit.force_compile(adder)
)");
  Ref<PyFunctionObject> adder(getGlobal("adder"));
  ASSERT_NE(adder, nullptr);
  ASSERT_TRUE(isJitCompiled(adder));

  std::promise<void> locked;
  std::promise<void> done;
  std::atomic<bool> holder_timed_out{false};
  std::thread holder([&] {
    JITCompilationLock lock;
    locked.set_value();
    if (done.get_future().wait_for(std::chrono::seconds(30)) ==
        std::future_status::timeout) {
      holder_timed_out = true;
    }
  });
  locked.get_future().wait();

  std::vector<Ref<CompiledFunction>> released =
      getContext()->releaseFunction(adder);
  done.set_value();
  holder.join();

  EXPECT_FALSE(holder_timed_out);
  EXPECT_EQ(released.size(), 1);
  EXPECT_FALSE(isJitCompiled(adder));
}

namespace {

PyObject*
replacementVectorcall(PyObject*, PyObject* const*, size_t, PyObject*) {
  return PyLong_FromLong(7);
}

} // namespace

// PyFunction_SetVectorcall() can move a registered function off its compile's
// entry point.  Releasing the function must still drop the compile's record of
// it, which code object GC keeps as a borrowed pointer.
TEST_F(JITContextTest, ReleaseFunctionAfterVectorcallReplaced) {
  if constexpr (!kCodeObjectGC) {
    SKIP("Only code object GC keeps a set of registered functions");
  }

  runCode(R"(
import cinderx.jit

def func():
    return 42

assert cinderx.jit.force_compile(func)
)");
  Ref<PyFunctionObject> func(getGlobal("func"));
  ASSERT_NE(func, nullptr);
  auto compiled = Ref<CompiledFunction>::create(getContext()->lookupFunc(func));
  ASSERT_NE(compiled, nullptr);
  ASSERT_EQ(compiled->numFunctions(), 1);

  PyFunction_SetVectorcall(func, replacementVectorcall);
  std::vector<Ref<CompiledFunction>> released =
      getContext()->releaseFunction(func);

  EXPECT_EQ(released.size(), 1);
  EXPECT_EQ(compiled->numFunctions(), 0);
  EXPECT_EQ(getVectorcall(func), replacementVectorcall);
}

TEST_F(JITContextTest, ReleaseFunctionRefsOnlyRestoresOwnedVectorcall) {
  if constexpr (!kCodeObjectGC) {
    SKIP("Only code object GC keeps a set of registered functions");
  }

  runCode(R"(
import cinderx.jit

def make_func():
    def func():
        return 42
    return func

owned = make_func()
replaced = make_func()
)");
  Ref<PyFunctionObject> owned(getGlobal("owned"));
  Ref<PyFunctionObject> replaced(getGlobal("replaced"));
  ASSERT_NE(owned, nullptr);
  ASSERT_NE(replaced, nullptr);
  const vectorcallfunc interpreted = getVectorcall(owned);
  runCode(R"(
assert cinderx.jit.force_compile(owned)
assert cinderx.jit.force_compile(replaced)
)");

  auto compiled =
      Ref<CompiledFunction>::create(getContext()->lookupFunc(owned));
  ASSERT_NE(compiled, nullptr);
  ASSERT_EQ(getContext()->lookupFunc(replaced), compiled.get());
  ASSERT_EQ(compiled->numFunctions(), 2);
  ASSERT_NE(getVectorcall(owned), interpreted);

  PyFunction_SetVectorcall(replaced, replacementVectorcall);
  compiled->releaseFunctionRefs();

  EXPECT_EQ(compiled->numFunctions(), 0);
  EXPECT_EQ(getVectorcall(owned), interpreted);
  EXPECT_EQ(getVectorcall(replaced), replacementVectorcall);
}

#ifdef ENABLE_PREFORK_MODEL
// Background compiles allocate CodeRuntimes in the context's arena without the
// GIL, holding only the compilation lock, so walking the arena for
// mlockProfilerDependencies() must hold that lock as well. Without it TSAN
// reports the walk racing with the allocations.
TEST_F(JITContextTest, MlockProfilerDependenciesExcludesArenaGrowth) {
  Ref<> func_obj = compileAndGet("def func():\n    return 42\n", "func");
  ASSERT_NE(func_obj, nullptr);
  BorrowedRef<PyFunctionObject> func{func_obj.get()};
  Context* ctx = getContext();

  // Enough to fill several slabs, so the arena's slab vector grows too.
  constexpr int kAllocations = 1000;
  std::thread compiler([&] {
    for (int i = 0; i < kAllocations; ++i) {
      ctx->stableStorage().allocateCodeRuntime(func);
    }
  });
  for (int i = 0; i < 20; ++i) {
    ctx->mlockProfilerDependencies();
  }
  compiler.join();
}
#endif

TEST_F(JITContextTest, ReentrantCompileDuringCleanup) {
  runCode(R"(
import weakref
import cinderx.jit

def to_compile(x):
    return x + 1

callback_ran = False

@cinderx.jit.jit_suppress
def on_delete(ref):
    global callback_ran
    assert cinderx.jit.force_compile(to_compile)
    callback_ran = True

class Target:
    pass

target = Target()
ref = weakref.ref(target, on_delete)
assert not cinderx.jit.is_jit_compiled(to_compile)
)");

  PyThreadState* attached = PyThreadState_Get();
  {
    // Worker cleanup runs attached while its compile context is still active.
    ThreadedCompileContext compile;
    runCode("del target\n");
    EXPECT_EQ(PyThreadState_GetUnchecked(), attached);
    EXPECT_EQ(getGlobal("callback_ran"), Py_True);
    getContext()->finalizePendingCompiles();
    runCode("assert cinderx.jit.is_jit_compiled(to_compile)\n");
  }
  EXPECT_EQ(PyThreadState_GetUnchecked(), attached);
}

// Defines `outer`, with a nested `inner`, in a module named "mymod" and
// compiles it. The legacy JIT records inner's code as found in outer.
constexpr const char* kOuterWithNestedCode = R"(
import gc
import types
import weakref

import cinderx.jit

g = {"__name__": "mymod"}
exec("def outer():\n    def inner():\n        return 42\n    return inner\n", g)
outer = g.pop("outer")
assert cinderx.jit.force_compile(outer)
inner_code = next(
    c for c in outer.__code__.co_consts if isinstance(c, types.CodeType)
)
outer_ref = weakref.ref(outer)
)";

constexpr const char* kCompileFromNestedCode = R"(
f = types.FunctionType(inner_code, g)
cinderx.jit.force_compile(f)
assert f() == 42
)";

#ifndef ENABLE_CODE_OBJECT_GC
bool isFoundIn(
    Context* ctx,
    BorrowedRef<PyCodeObject> code,
    BorrowedRef<> outer) {
  auto& outer_funcs = ctx->codeOuterFunctions();
  auto it = outer_funcs.find(code);
  return it != outer_funcs.end() && it->second.getObj() == outer.get();
}
#endif

// When a function dies, the legacy JIT must unregister the nested code even
// if its __module__ has changed to one the JIT never compiles.
// (gc.collect() is only for free-threaded builds, which defer the
// function's reference count.)
TEST_F(JITContextTest, CodeOuterFuncDroppedAfterModuleChange) {
  runCode(kOuterWithNestedCode);
#ifndef ENABLE_CODE_OBJECT_GC
  Ref<> inner_code = getGlobal("inner_code");
  BorrowedRef<PyCodeObject> code{inner_code.get()};
  Ref<> outer = getGlobal("outer");
  ASSERT_TRUE(isFoundIn(getContext(), code, outer));
  // Only compared once outer is freed.
  BorrowedRef<PyFunctionObject> dead_outer{outer.get()};
  outer.reset();
#endif

  runCode(R"(
outer.__module__ = "cinderx"
del outer
gc.collect()
assert outer_ref() is None
)");
#ifndef ENABLE_CODE_OBJECT_GC
  EXPECT_FALSE(getContext()->codeOuterFunctions().contains(code));
  EXPECT_FALSE(getContext()->outerFuncNestedCodes().contains(dead_outer));
#endif
  runCode(kCompileFromNestedCode);
}

// The same for a function freed by the cyclic GC, which clears its __module__
// before the function watcher reports its destruction. A module:qualname JIT
// list then no longer matches the nested code.
TEST_F(JITContextTest, CodeOuterFuncDroppedAfterCycleCollection) {
  runCode(R"(
import cinderx.jit

cinderx.jit.append_jit_list("mymod:outer")
cinderx.jit.append_jit_list("mymod:outer.<locals>.inner")
)");
  runCode(kOuterWithNestedCode);
#ifndef ENABLE_CODE_OBJECT_GC
  Ref<> inner_code = getGlobal("inner_code");
  BorrowedRef<PyCodeObject> code{inner_code.get()};
  Ref<> outer = getGlobal("outer");
  ASSERT_TRUE(isFoundIn(getContext(), code, outer));
  // Only compared once outer is freed.
  BorrowedRef<PyFunctionObject> dead_outer{outer.get()};
  outer.reset();
#endif

  runCode(R"(
# A tuple has no tp_clear, so the collector has to clear outer itself.
outer.__defaults__ = (outer,)
del outer
gc.collect()
assert outer_ref() is None
)");
#ifndef ENABLE_CODE_OBJECT_GC
  EXPECT_FALSE(getContext()->codeOuterFunctions().contains(code));
  EXPECT_FALSE(getContext()->outerFuncNestedCodes().contains(dead_outer));
#endif
  runCode(kCompileFromNestedCode);
}

// A watch deferred during threaded compilation must be validated before it is
// installed: the type may have changed after the compile checked its
// assumptions but before the watch was installed, in which case the watch
// would never fire for that change and the code must deopt eagerly instead.
TEST_F(JITContextTest, PendingTypeWatchPatchedWhenStale) {
  runCode("class Foo:\n    x = 1\n");
  Ref<> foo_obj = getGlobal("Foo");
  ASSERT_TRUE(PyType_Check(foo_obj.get()));
  BorrowedRef<PyTypeObject> foo{foo_obj.get()};
  Ref<> name_obj{Ref<>::steal(PyUnicode_InternFromString("x"))};
  ASSERT_NE(name_obj, nullptr);
  BorrowedRef<PyUnicodeObject> name{name_obj.get()};
  Ref<> target{Ref<>::steal(PyObject_GetAttr(foo_obj.get(), name_obj.get()))};
  ASSERT_NE(target, nullptr);

  TypeAttrDeoptPatcher patcher{foo, name, target};
  ASSERT_TRUE(patcher.assumptionsStillValid());

  std::array<uint8_t, 8> scratch{};
  patcher.linkJump(
      reinterpret_cast<uintptr_t>(scratch.data()),
      reinterpret_cast<uintptr_t>(scratch.data()));
  ASSERT_TRUE(patcher.isLinked());

  {
    ThreadedCompileContext compile;
    jit_ctx_->watchType(
        foo, &patcher, [&patcher] { return patcher.assumptionsStillValid(); });
    // Simulate the race: the type changes after the compile's checks but
    // before the watch is installed, so no notification fires. The compile
    // context stays active with the GIL held throughout, matching
    // finalizePendingCompiles() on a background worker.
    runCode("Foo.x = 2\n");
    ASSERT_FALSE(patcher.assumptionsStillValid());
    jit_ctx_->watchPendingTypes();
  }
  EXPECT_TRUE(patcher.isPatched());
}

// A function can be called while its compile has finished but isn't published
// yet: a batch or background compile publishes in finalizePendingCompiles(),
// and Python code (a finalizer, say) can run on that thread first. Through the
// JIT entry, the call has to run in the interpreter until then.
TEST_F(JITContextTest, CallBeforeCompileIsPublishedRunsInterpreted) {
  Ref<PyFunctionObject> func{
      compileAndGet("def func():\n    return 42\n", "func")};
  auto* ctx =
      static_cast<CompilerContext<Compiler>*>(moduleState()->jit_context.get());
  std::unique_ptr<hir::Preloader> preloader{hir::Preloader::make(
      hir::PreloadUnit{func}, makeFrameReifier(func->func_code))};
  ASSERT_NE(preloader, nullptr);
  ASSERT_TRUE(ctx->addActiveCompile(
      CompilationKey{
          preloader->code(), preloader->builtins(), preloader->globals()}));
  // Calls go through the JIT entry, as with jit-all.
  runCode("import cinderx.jit\nassert cinderx.jit.lazy_compile(func)\n");

  ThreadedCompileContext compile;
  auto func_arg = Ref<PyFunctionObject>::create(func);
  PyThreadState* saved = PyEval_SaveThread();
  auto [comp_result, unclaimed] =
      compilePreloaderImpl(ctx, *preloader, std::move(func_arg));
  PyEval_RestoreThread(saved);
  ASSERT_EQ(comp_result, Result::OK);
  ASSERT_FALSE(isJitCompiled(func));

  auto result = Ref<>::steal(PyObject_CallNoArgs(func));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);

  ctx->finalizePendingCompiles();
  EXPECT_TRUE(isJitCompiled(func));
}

// Likewise on a compile thread for a function whose code is already compiled:
// attaching the code to it is deferred to the next finalizePendingCompiles().
TEST_F(JITContextTest, CallOfDeferredFinalizationRunsInterpreted) {
  runCode(R"(
import cinderx.jit

def func():
    return 42

other = type(func)(func.__code__, globals())
assert cinderx.jit.lazy_compile(other)
assert cinderx.jit.force_compile(func)
assert not cinderx.jit.is_jit_compiled(other)
)");
  Ref<> other = getGlobal("other");
  ASSERT_NE(other, nullptr);

  ThreadedCompileContext compile;
  Py_ssize_t refs = Py_REFCNT(other.get());
  for (int i = 0; i < 10; ++i) {
    auto result = Ref<>::steal(PyObject_CallNoArgs(other));
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(PyLong_AsLong(result), 42);
  }
  // Waiting for the attach holds one reference, however many calls queue it.
  EXPECT_EQ(Py_REFCNT(other.get()), refs + 1);

  getContext()->finalizePendingCompiles();
  EXPECT_TRUE(isJitCompiled(BorrowedRef<PyFunctionObject>{other.get()}));
}

TEST_F(JITContextTest, PendingTypeWatchInstalledWhenValid) {
  runCode("class Bar:\n    x = 1\n");
  Ref<> bar_obj = getGlobal("Bar");
  ASSERT_TRUE(PyType_Check(bar_obj.get()));
  BorrowedRef<PyTypeObject> bar{bar_obj.get()};
  Ref<> name_obj{Ref<>::steal(PyUnicode_InternFromString("x"))};
  ASSERT_NE(name_obj, nullptr);
  BorrowedRef<PyUnicodeObject> name{name_obj.get()};
  Ref<> target{Ref<>::steal(PyObject_GetAttr(bar_obj.get(), name_obj.get()))};
  ASSERT_NE(target, nullptr);

  TypeAttrDeoptPatcher patcher{bar, name, target};

  std::array<uint8_t, 8> scratch{};
  patcher.linkJump(
      reinterpret_cast<uintptr_t>(scratch.data()),
      reinterpret_cast<uintptr_t>(scratch.data()));

  {
    ThreadedCompileContext compile;
    jit_ctx_->watchType(
        bar, &patcher, [&patcher] { return patcher.assumptionsStillValid(); });
    jit_ctx_->watchPendingTypes();
  }
  EXPECT_FALSE(patcher.isPatched());
  // Detach so a later notification for the still-installed global watch
  // cannot reach the destroyed patcher.
  jit_ctx_->unwatch(&patcher);
}

// The generic TypeDeoptPatcher cannot re-derive its assumptions, so its
// creation site attaches a validator comparing the descriptor slots. A change
// to tp_descr_get between the compile's checks and the watch installation
// must eagerly deopt instead of installing a stale watch.
TEST_F(JITContextTest, PendingGenericWatchPatchedWhenSlotsChange) {
  runCode("class Qux:\n    pass\n");
  Ref<> qux_obj = getGlobal("Qux");
  ASSERT_TRUE(PyType_Check(qux_obj.get()));
  BorrowedRef<PyTypeObject> qux{qux_obj.get()};

  descrgetfunc descr_get = qux->tp_descr_get;
  descrsetfunc descr_set = qux->tp_descr_set;

  TypeDeoptPatcher patcher{qux};
  // Mirror simplifyLoadAttrGenericDescriptor: the validator lives in the
  // compilation env's side table, keyed by the patcher.
  hir::Environment env;
  env.setWatchValidator(&patcher, [qux, descr_get, descr_set] {
    return qux->tp_descr_get == descr_get && qux->tp_descr_set == descr_set;
  });

  std::array<uint8_t, 8> scratch{};
  patcher.linkJump(
      reinterpret_cast<uintptr_t>(scratch.data()),
      reinterpret_cast<uintptr_t>(scratch.data()));
  ASSERT_TRUE(patcher.isLinked());

  {
    ThreadedCompileContext compile;
    // Mirror linkDeoptPatchers: look the validator up in the env side table.
    jit_ctx_->watchType(qux, &patcher, env.watchValidator(&patcher));
    // Simulate the race: the slot changes without any notification firing.
    // PyProperty_Type's slot is a real, distinct descrgetfunc. The compile
    // context stays active with the GIL held, matching finalization on a
    // background worker.
    descrgetfunc saved_get = qux->tp_descr_get;
    qux->tp_descr_get = PyProperty_Type.tp_descr_get;
    ASSERT_NE(qux->tp_descr_get, descr_get);
    jit_ctx_->watchPendingTypes();
    qux->tp_descr_get = saved_get;
  }
  EXPECT_TRUE(patcher.isPatched());
}

class CompilationKeyRuntimeTest : public RuntimeTest {
 public:
  void SetUp() override {
    RuntimeTest::SetUp();
    saved_annotation_guards_ = getConfig().emit_type_annotation_guards;
    getMutableConfig().emit_type_annotation_guards = true;
  }

  void TearDown() override {
    getMutableConfig().emit_type_annotation_guards = saved_annotation_guards_;
    RuntimeTest::TearDown();
  }

 private:
  bool saved_annotation_guards_;
};

TEST_F(CompilationKeyRuntimeTest, StalePreloadUnitIgnoresReplacementMetadata) {
#if PY_VERSION_HEX >= 0x030E0000
  runCode(R"(
def func(x=1):
    return x

def replacement(x=2):
    return x + 10

def annotate(format):
    raise RuntimeError("replacement annotations must not be evaluated")
)");
  Ref<PyFunctionObject> func{getGlobal("func")};
  hir::PreloadUnit unit{func};
  runCode(R"(
func.__code__ = replacement.__code__
func.__defaults__ = replacement.__defaults__
func.__annotate__ = annotate
)");

  std::unique_ptr<hir::Preloader> preloader{hir::Preloader::make(unit)};
  ASSERT_NE(preloader, nullptr);
  EXPECT_EQ(preloader->code(), unit.key.code);
  EXPECT_EQ(preloader->annotations(), nullptr);
  EXPECT_EQ(preloader->funcDefaults(), nullptr);
#else
  SKIP("Deferred annotations require Python 3.14+");
#endif
}

TEST_F(CompilationKeyRuntimeTest, CachedSnapshotDoesNotUpdateChangedFunction) {
#if PY_VERSION_HEX >= 0x030E0000
  runCode(R"(
import cinderx.jit
import types

def func():
    return 1

def replacement():
    return 2

sibling = types.FunctionType(func.__code__, func.__globals__)
calls = []

def annotate(format):
    calls.append(format)
    assert cinderx.jit.force_compile(sibling)
    func.__code__ = replacement.__code__
    return {}

func.__annotate__ = annotate
cinderx.jit.lazy_compile(func)
assert cinderx.jit.precompile_all(workers=2)
assert len(calls) == 1, calls
assert func.__code__ is replacement.__code__
assert cinderx.jit.get_compiled_function(func) is not cinderx.jit.get_compiled_function(sibling)
assert cinderx.jit.is_jit_compiled(sibling)
assert func() == 2
assert sibling() == 1
)");
#else
  SKIP("Deferred annotations require Python 3.14+");
#endif
}

TEST_F(
    CompilationKeyRuntimeTest,
    CompileAllFinalizesSharedFunctionAndNestedKey) {
  runCode(R"(
import cinderx.jit
import types

def outer():
    def inner(x):
        return x + 1
    return inner

first = outer()
second = types.FunctionType(first.__code__, first.__globals__)
cinderx.jit.lazy_compile(first)
cinderx.jit.lazy_compile(second)
assert cinderx.jit.precompile_all(workers=2)
assert cinderx.jit.is_jit_compiled(first)
assert cinderx.jit.is_jit_compiled(second)
assert cinderx.jit.get_compiled_function(first) is cinderx.jit.get_compiled_function(second)
assert first(1) == 2
assert second(2) == 3
)");
}

#ifdef ENABLE_CODE_OBJECT_GC
using CodeLifetimeRuntimeTest = RuntimeTest;

TEST_F(CodeLifetimeRuntimeTest, NestedDiscoveryOnlyRunsInCompileAll) {
  runCode(R"(
import cinderx.jit

cinderx.jit.append_jit_list(f"{__name__}:func")
cinderx.jit.append_jit_list(f"{__name__}:func.<locals>.inner")
)");
  Ref<PyFunctionObject> outer = compileAndGet(
      "def func():\n    def inner(x): return x + 1\n    return inner", "func");
  BorrowedRef<PyCodeObject> outer_code{outer->func_code};
  Ref<PyCodeObject> inner_code;
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(outer_code->co_consts); ++i) {
    PyObject* constant = PyTuple_GET_ITEM(outer_code->co_consts, i);
    if (PyCode_Check(constant)) {
      inner_code = Ref<PyCodeObject>::create(constant);
      break;
    }
  }
  ASSERT_NE(inner_code, nullptr);
  EXPECT_EQ(
      getContext()->lookupCode(
          inner_code, outer->func_builtins, outer->func_globals),
      nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), outer), Result::OK);
  EXPECT_EQ(
      getContext()->lookupCode(
          inner_code, outer->func_builtins, outer->func_globals),
      nullptr);

  runCode("cinderx.jit.precompile_all()");
  EXPECT_NE(
      getContext()->lookupCode(
          inner_code, outer->func_builtins, outer->func_globals),
      nullptr);
  Ref<PyFunctionObject> inner = Ref<PyFunctionObject>::steal(
      PyFunction_New(inner_code, outer->func_globals));
  ASSERT_NE(inner, nullptr);
  EXPECT_TRUE(isJitCompiled(inner));
  EXPECT_TRUE(
      isIntEquals(Ref<>::steal(PyObject_CallOneArg(inner, Py_True)), 2));
}

TEST_F(CodeLifetimeRuntimeTest, AttachingCompileTracksUntrackedCode) {
  Ref<PyFunctionObject> func =
      compileAndGet("def func(x): return x + 1", "func");
  ASSERT_NE(func, nullptr);
  PyObject_GC_UnTrack(func->func_code);
  ASSERT_FALSE(PyObject_GC_IsTracked(func->func_code));
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  EXPECT_TRUE(PyObject_GC_IsTracked(func->func_code));
  runCode(R"(
import cinderx.jit
import gc
import weakref

code_ref = weakref.ref(func.__code__)
compiled = cinderx.jit.get_compiled_function(func)
assert compiled is not None
compiled_id = id(compiled)
compiled_type = type(compiled)
del compiled, func
)");
  func.reset();
  hir::preloaderManager().extract().clear();
  for (int i = 0; i < 3; ++i) {
    ASSERT_GE(PyGC_Collect(), 0);
  }
  runCode(R"(
assert code_ref() is None
for obj in gc.get_objects():
    if type(obj) is compiled_type:
        assert id(obj) != compiled_id
del obj
)");
}

TEST_F(CodeLifetimeRuntimeTest, CodeTraversalReportsOwnershipExactlyOnce) {
  Ref<PyFunctionObject> func =
      compileAndGet("def func(x): return x + 1", "func");
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  BorrowedRef<CompiledFunction> compiled = getContext()->lookupFunc(func);
  ASSERT_NE(compiled, nullptr);
  struct VisitState {
    PyObject* expected;
    size_t count;
  } state{reinterpret_cast<PyObject*>(compiled.get()), 0};
  auto visitor = [](PyObject* obj, void* arg) {
    auto* state = static_cast<VisitState*>(arg);
    state->count += obj == state->expected;
    return 0;
  };
  ASSERT_EQ(PyCode_Type.tp_traverse(func->func_code, visitor, &state), 0);
  EXPECT_EQ(state.count, 1);
  state.count = 0;
  ASSERT_EQ(PyFunction_Type.tp_traverse(func, visitor, &state), 0);
  EXPECT_EQ(state.count, 0);
  auto stop = [](PyObject*, void*) { return 17; };
  EXPECT_EQ(PyCode_Type.tp_traverse(func->func_code, stop, nullptr), 17);
}

TEST_F(CodeLifetimeRuntimeTest, EitherClearOrderResetsSharedFunctions) {
  for (bool code_first : {false, true}) {
    Ref<PyFunctionObject> first =
        compileAndGet("def func(x): return x + 1", "func");
    ASSERT_EQ(compileFunction(*moduleState(), first), Result::OK);
    Ref<PyFunctionObject> second = Ref<PyFunctionObject>::steal(
        PyFunction_New(first->func_code, first->func_globals));
    ASSERT_EQ(compileFunction(*moduleState(), second), Result::OK);
    Ref<CompiledFunction> compiled =
        Ref<CompiledFunction>::create(getContext()->lookupFunc(first));
    ASSERT_EQ(getContext()->lookupFunc(second), compiled);
    Ref<PyCodeObject> code = Ref<PyCodeObject>::create(first->func_code);
    PyObject* constants = code->co_consts;
    if (code_first) {
      ASSERT_EQ(PyCode_Type.tp_clear(code), 0);
      ASSERT_EQ(Py_TYPE(compiled)->tp_clear(compiled), 0);
    } else {
      ASSERT_EQ(Py_TYPE(compiled)->tp_clear(compiled), 0);
      ASSERT_EQ(PyCode_Type.tp_clear(code), 0);
    }
    EXPECT_FALSE(isJitCompiled(first));
    EXPECT_FALSE(isJitCompiled(second));
    EXPECT_EQ(compiled->numFunctions(), 0);
    EXPECT_EQ(code->co_consts, constants);
    EXPECT_EQ(getContext()->lookupFunc(first), nullptr);
    EXPECT_EQ(getContext()->lookupFunc(second), nullptr);
    EXPECT_EQ(PyCode_Type.tp_clear(code), 0);
    EXPECT_TRUE(
        isIntEquals(Ref<>::steal(PyObject_CallOneArg(first, Py_True)), 2));
    ASSERT_EQ(compileFunction(*moduleState(), second), Result::OK);
    EXPECT_NE(getContext()->lookupFunc(second), compiled);
  }
}

TEST_F(CodeLifetimeRuntimeTest, ClearPurgesOnlyItsDeoptedFunctions) {
  constexpr size_t kCodes = 32;
  constexpr size_t kFunctions = 3;
  std::array<std::array<Ref<PyFunctionObject>, kFunctions>, kCodes> funcs;
  std::array<Ref<PyCodeObject>, kCodes> codes;
  std::array<Ref<CompiledFunction>, kCodes> compiled;
  for (size_t i = 0; i < kCodes; ++i) {
    std::string source = "def func(): return " + std::to_string(i);
    funcs[i][0] = compileAndGet(source.c_str(), "func");
    ASSERT_NE(funcs[i][0], nullptr);
    ASSERT_EQ(compileFunction(*moduleState(), funcs[i][0]), Result::OK);
    codes[i] = Ref<PyCodeObject>::create(funcs[i][0]->func_code);
    compiled[i] =
        Ref<CompiledFunction>::create(getContext()->lookupFunc(funcs[i][0]));
    ASSERT_NE(compiled[i], nullptr);
    for (size_t j = 1; j < kFunctions; ++j) {
      funcs[i][j] = Ref<PyFunctionObject>::steal(
          PyFunction_New(codes[i], funcs[i][0]->func_globals));
      ASSERT_NE(funcs[i][j], nullptr);
      ASSERT_EQ(compileFunction(*moduleState(), funcs[i][j]), Result::OK);
      ASSERT_EQ(getContext()->lookupFunc(funcs[i][j]), compiled[i]);
    }
    ASSERT_EQ(compiled[i]->numFunctions(), kFunctions);
  }

  runCode("import cinderx.jit\ncinderx.jit.disable(deopt_all=True)");
  for (size_t i = 0; i < kCodes; ++i) {
    for (const auto& func : funcs[i]) {
      ASSERT_FALSE(isJitCompiled(func));
      ASSERT_EQ(getContext()->deoptedCompile(func), compiled[i]);
    }
  }

  for (size_t i = 0; i + 1 < kCodes; ++i) {
    if (i % 2 == 0) {
      ASSERT_EQ(PyCode_Type.tp_clear(codes[i]), 0);
      ASSERT_EQ(Py_TYPE(compiled[i])->tp_clear(compiled[i]), 0);
    } else {
      ASSERT_EQ(Py_TYPE(compiled[i])->tp_clear(compiled[i]), 0);
      ASSERT_EQ(PyCode_Type.tp_clear(codes[i]), 0);
    }
    EXPECT_EQ(compiled[i]->numFunctions(), 0);
    for (const auto& func : funcs[i]) {
      EXPECT_EQ(getContext()->deoptedCompile(func), nullptr);
      EXPECT_FALSE(isJitCompiled(func));
      EXPECT_TRUE(isIntEquals(Ref<>::steal(PyObject_CallNoArgs(func)), i));
    }
    for (const auto& func : funcs[i + 1]) {
      EXPECT_EQ(getContext()->deoptedCompile(func), compiled[i + 1]);
    }
  }

  runCode("cinderx.jit.enable()");
  for (const auto& func : funcs.back()) {
    EXPECT_EQ(getContext()->deoptedCompile(func), nullptr);
    EXPECT_TRUE(isJitCompiled(func));
    EXPECT_TRUE(
        isIntEquals(Ref<>::steal(PyObject_CallNoArgs(func)), kCodes - 1));
  }
}

TEST_F(CodeLifetimeRuntimeTest, ClearedFunctionFieldsStillUnregister) {
  Ref<PyFunctionObject> func =
      compileAndGet("def func(x): return x + 1", "func");
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  Ref<CompiledFunction> compiled =
      Ref<CompiledFunction>::create(getContext()->lookupFunc(func));
  Ref<PyCodeObject> code = Ref<PyCodeObject>::create(func->func_code);
  runCode("del func");
  ASSERT_EQ(PyFunction_Type.tp_clear(func), 0);
  ASSERT_EQ(func->func_globals, nullptr);
  ASSERT_EQ(func->func_builtins, nullptr);
  EXPECT_EQ(getContext()->lookupFunc(func), compiled);
  func.reset();
#ifdef Py_GIL_DISABLED
  ASSERT_GE(PyGC_Collect(), 0);
#endif
  EXPECT_EQ(compiled->numFunctions(), 0);
  EXPECT_EQ(PyCode_Type.tp_clear(code), 0);
}

TEST_F(CodeLifetimeRuntimeTest, CodeClearPreservesRaisedException) {
  Ref<PyFunctionObject> func =
      compileAndGet("def func(x): return x + 1", "func");
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  Ref<> exception = Ref<>::steal(PyObject_CallNoArgs(PyExc_ValueError));
  ASSERT_NE(exception, nullptr);
  PyErr_SetObject(PyExc_ValueError, exception);
  int result = PyCode_Type.tp_clear(func->func_code);
  Ref<> preserved = Ref<>::steal(PyErr_GetRaisedException());
  EXPECT_EQ(result, 0);
  EXPECT_EQ(preserved, exception);
  EXPECT_FALSE(isJitCompiled(func));
}

namespace {
class CodeResurrectionWatcher {
 public:
  explicit CodeResurrectionWatcher(PyCodeObject* code) : target_(code) {
    active_ = this;
    id_ = PyCode_AddWatcher(watch);
  }

  ~CodeResurrectionWatcher() {
    if (id_ >= 0) {
      PyCode_ClearWatcher(id_);
    }
    active_ = nullptr;
  }

  int id() const {
    return id_;
  }

  BorrowedRef<PyCodeObject> resurrected() const {
    return resurrected_;
  }

 private:
  static int watch(PyCodeEvent event, PyCodeObject* code) {
    if (event == PY_CODE_EVENT_DESTROY && active_ != nullptr &&
        active_->target_ == code && active_->resurrected_ == nullptr) {
      active_->resurrected_ = Ref<PyCodeObject>::create(code);
    }
    return 0;
  }

  static inline CodeResurrectionWatcher* active_{nullptr};
  PyCodeObject* target_;
  Ref<PyCodeObject> resurrected_;
  int id_;
};
} // namespace

TEST_F(CodeLifetimeRuntimeTest, DestroyedCodeCanResurrectAndCompileAgain) {
  Ref<PyFunctionObject> func =
      compileAndGet("def func(x): return x + 1", "func");
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  Ref<PyCodeObject> code = Ref<PyCodeObject>::create(func->func_code);
  Ref<> globals = Ref<>::create(func->func_globals);
  CodeResurrectionWatcher watcher(code);
  ASSERT_GE(watcher.id(), 0);
  runCode("del func");
  func.reset();
  hir::preloaderManager().extract().clear();
  code.reset();
  for (int i = 0; i < 3; ++i) {
    EXPECT_GE(PyGC_Collect(), 0);
  }
  ASSERT_NE(watcher.resurrected(), nullptr);
  Ref<PyFunctionObject> replacement = Ref<PyFunctionObject>::steal(
      PyFunction_New(watcher.resurrected().getObj(), globals));
  ASSERT_NE(replacement, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), replacement), Result::OK);
  EXPECT_TRUE(
      isIntEquals(Ref<>::steal(PyObject_CallOneArg(replacement, Py_True)), 2));
}
#endif

// A notification can patch the patcher of a deferred watch while the compile
// waits for the GIL. Here a __class__ assignment reaches the module's JIT
// context through its audit hook. Patching clears the state the validator
// reads, so finalizing must drop the watch rather than validate it.
TEST_F(JITContextTest, PendingTypeWatchDroppedAfterClassAssignment) {
  runCode(R"(
class Base:
    x = 1

class Other(Base):
    pass

obj = Base()
)");
  Ref<> base_obj = getGlobal("Base");
  ASSERT_TRUE(PyType_Check(base_obj.get()));
  BorrowedRef<PyTypeObject> base{base_obj.get()};
  Ref<> name_obj{Ref<>::steal(PyUnicode_InternFromString("x"))};
  ASSERT_NE(name_obj, nullptr);
  BorrowedRef<PyUnicodeObject> name{name_obj.get()};
  Ref<> target{Ref<>::steal(PyObject_GetAttr(base_obj.get(), name_obj.get()))};
  ASSERT_NE(target, nullptr);

  TypeAttrDeoptPatcher patcher{base, name, target};
  alignas(8) std::array<uint8_t, 8> scratch{};
  patcher.linkJump(
      reinterpret_cast<uintptr_t>(scratch.data()),
      reinterpret_cast<uintptr_t>(scratch.data()));

  Context* ctx = getContext();
  {
    ThreadedCompileContext compile;
    ctx->watchType(
        base, &patcher, [&patcher] { return patcher.assumptionsStillValid(); });
  }
  runCode("obj.__class__ = Other\n");
  ASSERT_TRUE(patcher.isPatched());
  {
    ThreadedCompileContext compile;
    ctx->watchPendingTypes();
  }
  EXPECT_TRUE(patcher.isPatched());
}

// As above, but a later compile has deferred another watch on the same type
// before finalization. The patched patcher's watch is dropped; the other one
// is still validated and installed.
TEST_F(JITContextTest, PendingTypeWatchDroppedAlongsideLiveWatch) {
  runCode(R"(
class Base:
    y = 2

    def __init__(self):
        self.x = 1

class Other(Base):
    pass

obj = Base()
obj2 = Base()
)");
  Ref<> base_obj = getGlobal("Base");
  ASSERT_TRUE(PyType_Check(base_obj.get()));
  BorrowedRef<PyTypeObject> base{base_obj.get()};
  Ref<> x_obj{Ref<>::steal(PyUnicode_InternFromString("x"))};
  ASSERT_NE(x_obj, nullptr);
  Ref<> y_obj{Ref<>::steal(PyUnicode_InternFromString("y"))};
  ASSERT_NE(y_obj, nullptr);
  Ref<> y_target{Ref<>::steal(PyObject_GetAttr(base_obj.get(), y_obj.get()))};
  ASSERT_NE(y_target, nullptr);

  SplitDictDeoptPatcher stale{
      base,
      BorrowedRef<PyUnicodeObject>{x_obj.get()},
      reinterpret_cast<PyHeapTypeObject*>(base.get())->ht_cached_keys};
  TypeAttrDeoptPatcher live{
      base, BorrowedRef<PyUnicodeObject>{y_obj.get()}, y_target};
  alignas(8) std::array<uint8_t, 8> stale_scratch{};
  stale.linkJump(
      reinterpret_cast<uintptr_t>(stale_scratch.data()),
      reinterpret_cast<uintptr_t>(stale_scratch.data()));
  alignas(8) std::array<uint8_t, 8> live_scratch{};
  live.linkJump(
      reinterpret_cast<uintptr_t>(live_scratch.data()),
      reinterpret_cast<uintptr_t>(live_scratch.data()));

  Context* ctx = getContext();
  {
    ThreadedCompileContext compile;
    ctx->watchType(
        base, &stale, [&stale] { return stale.assumptionsStillValid(); });
  }
  runCode("obj.__class__ = Other\n");
  ASSERT_TRUE(stale.isPatched());
  ASSERT_EQ(base->tp_watched, 0);
  {
    ThreadedCompileContext compile;
    ctx->watchType(
        base, &live, [&live] { return live.assumptionsStillValid(); });
    ctx->watchPendingTypes();
  }
  EXPECT_TRUE(stale.isPatched());
  EXPECT_FALSE(live.isPatched());
  EXPECT_NE(base->tp_watched, 0);
  // The live patcher is still registered, so the next notification patches it.
  runCode("obj2.__class__ = Other\n");
  EXPECT_TRUE(live.isPatched());
  ctx->unwatch(&live);
}

} // namespace cinderx
