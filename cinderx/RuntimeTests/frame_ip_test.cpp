// Copyright (c) Meta Platforms, Inc. and affiliates.
#include <gtest/gtest.h>

#include "cinderx/Common/ref.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/gen_data_footer.h"
#include "cinderx/Jit/generators_rt.h"
#include "cinderx/Jit/pyjit.h"
#include "cinderx/Jit/stack_walk.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <cstdint>
#include <memory>

namespace cinderx {

using namespace cinderx::jit;

// Reifying a JIT frame recovers the bytecode offset it is stopped at from the
// unit's current instruction pointer, which means finding where the native
// frame the unit is running in saved that address.
class FrameIPTest : public RuntimeTest {
 public:
  // Prefork compilations use the interpreter JIT context's stable storage.
  void compile(const char* name) {
    Ref<PyFunctionObject> func{getGlobal(name)};
    ASSERT_TRUE(PyFunction_Check(func)) << name << " is not a function";
    std::unique_ptr<hir::Preloader> preloader{hir::Preloader::make(
        hir::PreloadUnit{func}, makeFrameReifier(func->func_code))};
    ASSERT_NE(preloader, nullptr) << "Failed preloading " << name;
    auto* jit_ctx = getContext();
    ASSERT_NE(jit_ctx, nullptr) << "JIT context was not initialized";
    // compilePreloaderImpl() expects its caller to have already claimed the
    // compile under the GIL; the production entry points do that in
    // admitCompile(), so a direct call has to register the key itself.
    ASSERT_TRUE(jit_ctx->addActiveCompile(
        CompilationKey{
            preloader->code(), preloader->builtins(), preloader->globals()}))
        << "Compile of " << name << " is already in flight";
    ASSERT_EQ(
        compilePreloaderImpl(jit_ctx, *preloader, Ref<>::create(func)).first,
        Result::OK)
        << "Failed compiling " << name;
  }

  Ref<> call(const char* name) {
    Ref<> func{getGlobal(name)};
    return Ref<>::steal(PyObject_CallNoArgs(func));
  }
};

namespace {

#if defined(CINDER_AARCH64)
[[maybe_unused]] PyObject* callCheckingGeneratorFrameBase(
    unaryfunc operation,
    PyObject* object) {
  constexpr uintptr_t kCallerValue = 0x123456789abcdef;
  register uintptr_t caller_value asm("x27") = kCallerValue;
  asm volatile("" : "+r"(caller_value));
  PyObject* result = operation(object);
  asm volatile("" : "+r"(caller_value));
  // GCC rejects passing the register variable by reference to EXPECT_EQ.
  const uintptr_t observed_caller_value = caller_value;
  EXPECT_EQ(observed_caller_value, kCallerValue);
  return result;
}
#endif

// Each function below reports the line it is stopped at relative to its own
// `def`, so the expected value stays correct no matter where in this file the
// source happens to sit.
const char* kSource = R"(
import sys

def line_in_caller(depth):
    return sys._getframe(depth).f_lineno

def plain():
    return line_in_caller(1) - plain.__code__.co_firstlineno

def generator():
    yield line_in_caller(1) - generator.__code__.co_firstlineno

def calls_generator():
    gen = inner_generator()
    line = next(gen)
    # Finish the generator here: left suspended, deferred reference counting
    # can keep it alive until the interpreter is torn down, by which point the
    # test has already released the compiled code it refers to.
    gen.close()
    return line - calls_generator.__code__.co_firstlineno

def inner_generator():
    yield line_in_caller(2)
)";

} // namespace

TEST_F(FrameIPTest, ReifyingRunningJitFrameReportsLineBeingExecuted) {
  runCode(kSource);
  compile("plain");

  EXPECT_TRUE(isIntEquals(call("plain"), 1));
}

#if CINDER_CAN_IDENTIFY_JIT_FRAMES
TEST_F(FrameIPTest, ReifyingActiveFrameAfterUnregistrationUsesOriginalRuntime) {
  runCode(R"(
def func():
    probe()
    return 42
)");
  Ref<PyFunctionObject> func{getGlobal("func")};
  static PyMethodDef probe_def = {
      "probe",
      [](PyObject* self, PyObject*) -> PyObject* {
        auto* func =
            static_cast<PyFunctionObject*>(PyCapsule_GetPointer(self, nullptr));
        auto* ctx = static_cast<Context*>(getModuleState()->jit_context.get());
        Ref<CompiledFunction> compiled =
            Ref<CompiledFunction>::create(ctx->lookupFunc(func));
        EXPECT_NE(compiled, nullptr);
        if (compiled == nullptr) {
          Py_RETURN_NONE;
        }
        CodeRuntime* runtime = compiled->runtime();
        _PyInterpreterFrame* frame = currentFrame(PyThreadState_Get());
        EXPECT_EQ(jitFrameGetCodeRuntime(frame), runtime);
        compiled->removeFunction(func);
        ctx->forgetCode(func);
        EXPECT_EQ(ctx->lookupCodeRuntime(func), nullptr);
        EXPECT_EQ(jitFrameGetCodeRuntime(frame), runtime);
        Ref<PyFrameObject> reified = Ref<PyFrameObject>::steal(
            PyThreadState_GetFrame(PyThreadState_Get()));
        EXPECT_NE(reified, nullptr);
        Py_RETURN_NONE;
      },
      METH_NOARGS,
      nullptr};
  Ref<> capsule = Ref<>::steal(PyCapsule_New(func.get(), nullptr, nullptr));
  ASSERT_NE(capsule, nullptr);
  Ref<> probe = Ref<>::steal(PyCFunction_New(&probe_def, capsule));
  ASSERT_NE(probe, nullptr);
  ASSERT_EQ(PyDict_SetItemString(func->func_globals, "probe", probe), 0);
  compile("func");
  EXPECT_TRUE(isIntEquals(call("func"), 42));
}
#endif

TEST_F(FrameIPTest, ReifyingRunningJitGeneratorReportsLineBeingExecuted) {
  runCode(kSource);
  compile("generator");

  Ref<> gen = call("generator");
  ASSERT_NE(gen, nullptr);
#if CINDER_FRAME_HAS_JIT_MARKER
  auto* frame = generatorFrame(reinterpret_cast<PyGenObject*>(gen.get()));
  EXPECT_TRUE(frameJITMarker(frame));
#endif
  EXPECT_TRUE(isIntEquals(Ref<>::steal(PyIter_Next(gen)), 1));
#if CINDER_FRAME_HAS_JIT_MARKER
  EXPECT_TRUE(frameJITMarker(frame));
  ASSERT_TRUE(deopt_jit_gen(gen.get()));
  EXPECT_FALSE(frameJITMarker(frame));
#endif
}

// Reification must reach the caller through a running generator.
TEST_F(FrameIPTest, ReifyingJitFrameBelowRunningGeneratorReportsItsOwnLine) {
  runCode(kSource);
  compile("calls_generator");
  compile("inner_generator");

  EXPECT_TRUE(isIntEquals(call("calls_generator"), 2));
}

#if CINDER_CAN_IDENTIFY_JIT_FRAMES
TEST_F(FrameIPTest, RunningJitGeneratorKeepsNativeFramePointerOnStack) {
  if constexpr (kBuildArch != Arch::kAarch64) {
    SKIP("Requires ARM64 native generator frame pointers");
  }

  runCode(R"(
def generator():
    yield probe()
    yield probe()
)");
  Ref<PyFunctionObject> func{getGlobal("generator")};
  static PyMethodDef probe_def = {
      "probe",
      [](PyObject* self, PyObject*) -> PyObject* {
        auto* func =
            static_cast<PyFunctionObject*>(PyCapsule_GetPointer(self, nullptr));
        if (func == nullptr) {
          return nullptr;
        }
        auto* ctx = static_cast<Context*>(getModuleState()->jit_context.get());
        Ref<CompiledFunction> compiled =
            Ref<CompiledFunction>::create(ctx->lookupFunc(func));
        EXPECT_NE(compiled, nullptr);
        if (compiled == nullptr) {
          Py_RETURN_NONE;
        }

        _PyInterpreterFrame* frame = currentFrame(PyThreadState_Get());
        EXPECT_NE(frame, nullptr);
        if (frame == nullptr) {
          Py_RETURN_NONE;
        }
        EXPECT_EQ(frame->owner, FRAME_OWNED_BY_GENERATOR);
        if (frame->owner != FRAME_OWNED_BY_GENERATOR) {
          Py_RETURN_NONE;
        }
        GenDataFooter* footer =
            jitGenDataFooter(_PyGen_GetGeneratorFromFrame(frame));
        const StackBounds bounds = StackWalk::currentStackBounds();
        EXPECT_TRUE(bounds.known());
        EXPECT_FALSE(bounds.contains(footer, sizeof(*footer)));
        EXPECT_TRUE(bounds.contains(
            reinterpret_cast<const void*>(footer->originalFramePointer),
            sizeof(StackFrame)));

        const auto code = compiled->codeBuffer();
        const uintptr_t code_start = reinterpret_cast<uintptr_t>(code.data());
        const void* generator_fp = nullptr;
        WalkResult result =
            StackWalk::walkSelf([&](const void* frame_pointer, const void* pc) {
              const uintptr_t address = reinterpret_cast<uintptr_t>(pc);
              if (address < code_start || address - code_start >= code.size()) {
                return true;
              }
              generator_fp = frame_pointer;
              return false;
            });
        EXPECT_EQ(result, WalkResult::Completed);
        EXPECT_NE(generator_fp, nullptr);
        if (generator_fp != nullptr) {
          EXPECT_TRUE(bounds.contains(generator_fp, sizeof(StackFrame)))
              << "Generator FP: " << generator_fp
              << ", heap footer: " << footer;
          EXPECT_EQ(
              reinterpret_cast<uintptr_t>(generator_fp),
              footer->originalFramePointer);
        }
        return PyLong_FromLong(42);
      },
      METH_NOARGS,
      nullptr};
  Ref<> capsule = Ref<>::steal(PyCapsule_New(func.get(), nullptr, nullptr));
  ASSERT_NE(capsule, nullptr);
  Ref<> probe = Ref<>::steal(PyCFunction_New(&probe_def, capsule));
  ASSERT_NE(probe, nullptr);
  ASSERT_EQ(PyDict_SetItemString(func->func_globals, "probe", probe), 0);
  compile("generator");

#if defined(CINDER_AARCH64)
  Ref<> gen =
      Ref<>::steal(callCheckingGeneratorFrameBase(PyObject_CallNoArgs, func));
#else
  Ref<> gen = call("generator");
#endif
  ASSERT_NE(gen, nullptr);
  ASSERT_TRUE(JitGen_CheckAny(gen.get()));
  for (int resume = 0; resume < 3; resume++) {
    SCOPED_TRACE(resume);
#if defined(CINDER_AARCH64)
    Ref<> result =
        Ref<>::steal(callCheckingGeneratorFrameBase(PyIter_Next, gen));
#else
    Ref<> result = Ref<>::steal(PyIter_Next(gen));
#endif
    if (resume < 2) {
      EXPECT_TRUE(isIntEquals(result, 42));
    } else {
      EXPECT_EQ(result, nullptr);
    }
  }
  EXPECT_FALSE(PyErr_Occurred());
}
#endif

} // namespace cinderx
