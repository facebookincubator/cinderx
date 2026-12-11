// Copyright (c) Meta Platforms, Inc. and affiliates.
#include <gtest/gtest.h>

#include "cinderx/Common/ref.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/frame_header.h"
#include "cinderx/Jit/generators_rt.h"
#include "cinderx/Jit/pyjit.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <cstdint>
#include <vector>

namespace cinderx {

using namespace cinderx::jit;

#if CINDER_CAN_IDENTIFY_JIT_FRAMES
class FrameRuntimeTest : public RuntimeTest {
 public:
  Ref<CompiledFunction> compile(const char* name) {
    Ref<PyFunctionObject> func{getGlobal(name)};
    EXPECT_EQ(compileFunction(*moduleState(), func), Result::OK);
    return Ref<CompiledFunction>::create(context()->lookupFunc(func));
  }

  Context* context() {
    return static_cast<Context*>(getModuleState()->jit_context.get());
  }

  void detach(BorrowedRef<PyFunctionObject> func, CompiledFunction& compiled) {
    compiled.removeFunction(func);
    context()->forgetCode(func);
    EXPECT_EQ(context()->lookupCodeRuntime(func), nullptr);
  }

  void checkActiveFrame(bool expect_inline) {
    static PyMethodDef probe_def = {"probe", probe, METH_NOARGS, nullptr};
    Ref<> capsule = Ref<>::steal(PyCapsule_New(this, nullptr, nullptr));
    ASSERT_NE(capsule, nullptr);
    Ref<> probe_func = Ref<>::steal(PyCFunction_New(&probe_def, capsule));
    ASSERT_NE(probe_func, nullptr);
    runCode(
        expect_inline ? R"(
def helper():
    probe()
    return 42

def func():
    return helper()
)"
                      : R"(
def func():
    probe()
    return 42
)");
    Ref<PyFunctionObject> func{getGlobal("func")};
    ASSERT_EQ(PyDict_SetItemString(func->func_globals, "probe", probe_func), 0);
    expect_inline_ = expect_inline;
    compiled_ = compile("func");
    ASSERT_NE(compiled_, nullptr);
    Ref<> result = Ref<>::steal(PyObject_CallNoArgs(getGlobal("func")));
    EXPECT_TRUE(isIntEquals(result, 42));
    EXPECT_EQ(probes_, 1);
    compiled_.reset();
  }

 private:
  static PyObject* probe(PyObject* self, PyObject*) {
    auto* test =
        static_cast<FrameRuntimeTest*>(PyCapsule_GetPointer(self, nullptr));
    _PyInterpreterFrame* frame = currentFrame(PyThreadState_Get());
    test->probes_++;
    EXPECT_EQ(isInlinedFrame(frame), test->expect_inline_);
    EXPECT_EQ(jitFrameGetCodeRuntime(frame), test->compiled_->runtime());
    if (test->expect_inline_) {
      frame = frame->previous;
      EXPECT_FALSE(isInlinedFrame(frame));
      EXPECT_EQ(jitFrameGetCodeRuntime(frame), test->compiled_->runtime());
    }
    Ref<PyFunctionObject> func{test->getGlobal("func")};
    CodeRuntime* original_runtime = test->compiled_->runtime();
    test->detach(func, *test->compiled_);
    Ref<CompiledFunction> replacement = test->compile("func");
    EXPECT_NE(replacement, nullptr);
    if (replacement == nullptr) {
      Py_RETURN_NONE;
    }
    EXPECT_NE(replacement->runtime(), original_runtime);
    EXPECT_EQ(jitFrameGetCodeRuntime(frame), original_runtime);
    Ref<PyFrameObject> reified =
        Ref<PyFrameObject>::steal(PyThreadState_GetFrame(PyThreadState_Get()));
    EXPECT_NE(reified, nullptr);
    Py_RETURN_NONE;
  }

  Ref<CompiledFunction> compiled_;
  bool expect_inline_{false};
  int probes_{0};
};

TEST_F(FrameRuntimeTest, ActiveFrameUsesOriginalRuntimeAfterRebinding) {
  checkActiveFrame(false);
}

TEST_F(FrameRuntimeTest, InlinedFrameUsesRootCompilationRuntime) {
  if constexpr (!kLightweightFrames) {
    SKIP("Inlining requires lightweight frames");
  }
  checkActiveFrame(true);
}

TEST_F(FrameRuntimeTest, SuspendedGeneratorUsesOriginalRuntimeAfterRebinding) {
  runCode(R"(
def func():
    yield 1
    yield 2
)");
  Ref<CompiledFunction> compiled = compile("func");
  ASSERT_NE(compiled, nullptr);
  Ref<PyFunctionObject> func{getGlobal("func")};
  Ref<> gen = Ref<>::steal(PyObject_CallNoArgs(func));
  ASSERT_NE(gen, nullptr);
  EXPECT_TRUE(isIntEquals(Ref<>::steal(PyIter_Next(gen)), 1));
  auto* frame = generatorFrame(reinterpret_cast<PyGenObject*>(gen.get()));
  CodeRuntime* original_runtime = compiled->runtime();
  EXPECT_EQ(jitFrameGetCodeRuntime(frame), original_runtime);
  detach(func, *compiled);
  Ref<CompiledFunction> replacement = compile("func");
  ASSERT_NE(replacement, nullptr);
  EXPECT_NE(replacement->runtime(), original_runtime);
  EXPECT_EQ(jitFrameGetCodeRuntime(frame), original_runtime);
  EXPECT_TRUE(isIntEquals(Ref<>::steal(PyIter_Next(gen)), 2));
  EXPECT_EQ(PyIter_Next(gen), nullptr);
  EXPECT_FALSE(PyErr_Occurred());
}

#if PY_VERSION_HEX < 0x030E0000
TEST_F(FrameRuntimeTest, DeoptAllSkipsEntryFrameOverStaleJitFrame) {
  if constexpr (kBuildArch != Arch::kX86_64) {
    SKIP("The return address slot is only at a fixed offset on x86-64");
  }
  runCode(R"(
def func():
    return 42
)");
  Ref<CompiledFunction> compiled = compile("func");
  ASSERT_NE(compiled, nullptr);
  CodeRuntime* runtime = compiled->runtime();
  Ref<PyFunctionObject> func{getGlobal("func")};
  auto code = reinterpret_cast<PyCodeObject*>(func->func_code);

  // The interpreter's entry frame lives on the C stack and leaves `f_funcobj`
  // and the words around it uninitialized, so it can sit on what a JIT frame of
  // `func` left behind: a header naming `func`'s runtime, the reifier, and a
  // return address that has a deopt exit.
  constexpr uintptr_t kReturnAddr = 0x1000;
  constexpr uintptr_t kDeoptExit = 0x2000;
  runtime->addCallsiteDeoptExit(kReturnAddr, kDeoptExit);
  size_t frame_words = sizeof(_PyInterpreterFrame) / sizeof(uintptr_t) + 1;
  size_t header_words = sizeof(FrameHeader) / sizeof(uintptr_t);
  size_t below = runtime->frameSize() / sizeof(uintptr_t) + header_words + 8;
  std::vector<uintptr_t> stack(below + code->co_framesize + frame_words);
  auto frame = reinterpret_cast<_PyInterpreterFrame*>(&stack[below]);
  auto header = reinterpret_cast<FrameHeader*>(frame) - 1;
  header->code_runtime = runtime;
  header->frame_status = JIT_FRAME_INITIALIZED | JIT_FRAME_DEOPT_PATCHED;
  frame->f_code = code;
  frame->f_funcobj = getModuleState()->frame_reifier.get();
  frame->owner = FRAME_OWNED_BY_CSTACK;
  auto ip_slot = reinterpret_cast<uintptr_t*>(
      reinterpret_cast<uintptr_t>(frame) +
      code->co_framesize * sizeof(PyObject*) - runtime->frameSize() -
      sizeof(uintptr_t));
  *ip_slot = kReturnAddr;

  PyThreadState* tstate = PyThreadState_Get();
  frame->previous = currentFrame(tstate);
  setCurrentFrame(tstate, frame);
  deoptAllJitFramesOnStack();
  setCurrentFrame(tstate, frame->previous);

  EXPECT_EQ(*ip_slot, kReturnAddr);
}
#endif
#endif

} // namespace cinderx
