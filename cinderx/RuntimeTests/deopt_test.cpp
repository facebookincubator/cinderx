// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

// clang-format off
// This needs to come first on 3.14+ so it can redefine
// _PyFrame_MakeAndSetFrameObject before it's used by the static inline
// definition of _PyFrame_GetFrameObject in pycore_interpframe.h.
#include "cinderx/UpstreamBorrow/borrowed.h" // @donotremove
// clang-format on

#include "cinderx/Common/code.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Common/util.h"
#include "cinderx/Interpreter/cinder_opcode.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/codegen/gen_asm.h"
#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/deopt.h"
// NOLINTNEXTLINE(facebook-unused-include-check)
#include "internal/pycore_frame.h"

#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/func_deopt_patcher.h"
#include "cinderx/Jit/hir/builder.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/hir/printer.h"
#include "cinderx/Jit/pyjit.h"
#include "cinderx/Jit/type_deopt_patchers.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <algorithm>
#include <bit>

namespace cinderx {

using namespace cinderx::jit;
using namespace cinderx::jit::hir;
using namespace cinderx::jit::codegen;

#if CINDER_FRAME_HAS_JIT_MARKER && !defined(ENABLE_PREFORK_MODEL)
class CompilationHandoffTest : public RuntimeTest {
 protected:
  void TearDown() override {
    getContext()->clearGuardFailureCallback();
    compiled_.reset();
    getContext()->processDeferredCleanup();
    marker_.reset();
    RuntimeTest::TearDown();
  }

  bool markerAlive() {
    Ref<> marker = Ref<>::steal(PyObject_CallNoArgs(marker_));
    EXPECT_NE(marker, nullptr);
    return marker != nullptr && marker != Py_None;
  }

  static PyObject* retire(PyObject* self, PyObject*) {
    auto* test = static_cast<CompilationHandoffTest*>(
        PyCapsule_GetPointer(self, nullptr));
    Ref<PyFunctionObject> func{test->getGlobal("func")};
    EXPECT_TRUE(frameJITMarker(currentFrame(PyThreadState_Get())));
    if (PyDict_SetItemString(
            func->func_globals, "len", test->getGlobal("collect")) < 0) {
      return nullptr;
    }
    test->compiled_->removeFunction(func);
    test->getContext()->forgetCode(func);
    test->compiled_->clear();
    test->compiled_.reset();
    Py_RETURN_NONE;
  }

  static PyObject* collect(PyObject* self, PyObject*) {
    auto* test = static_cast<CompilationHandoffTest*>(
        PyCapsule_GetPointer(self, nullptr));
    EXPECT_FALSE(frameJITMarker(currentFrame(PyThreadState_Get())));
    PyGC_Collect();
    test->getContext()->processDeferredCleanup();
    EXPECT_TRUE(test->markerAlive());
    test->collections_++;
    return PyLong_FromLong(42);
  }

  Ref<CompiledFunction> compiled_;
  Ref<> marker_;
  int collections_{0};
};

TEST_F(CompilationHandoffTest, LiveGenerationDeoptsDoNotAddDeferredReferences) {
  runCode(R"(
import gc
gc_was_enabled = gc.isenabled()
gc.disable()
def func():
    return len([])
)");
  SCOPE_EXIT({ runCode("if gc_was_enabled: gc.enable()"); });
  Ref<PyFunctionObject> func{getGlobal("func")};
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  compiled_ = Ref<CompiledFunction>::create(getContext()->lookupFunc(func));
  ASSERT_NE(compiled_, nullptr);
  runCode("len = lambda value: 42");

  int handoffs = 0;
  getContext()->setGuardFailureCallback(
      [&](const DeoptMetadata&) { handoffs++; });
  const Py_ssize_t initial_refcount = Py_REFCNT(compiled_->data());
  for (int i = 0; i < 3; ++i) {
    Ref<> result = Ref<>::steal(compiled_->invoke(func, nullptr, 0));
    EXPECT_TRUE(isIntEquals(result, 42));
    EXPECT_FALSE(compiled_->data()->retired);
    EXPECT_EQ(Py_REFCNT(compiled_->data()), initial_refcount);
  }
  EXPECT_EQ(handoffs, 3);
  getContext()->clearGuardFailureCallback();
}

TEST_F(
    CompilationHandoffTest,
    RetiredGenerationSurvivesGCInInterpreterContinuation) {
  runCode(R"(
class Marker: pass
def func():
    retire()
    return len([])
)");
  Ref<> capsule = Ref<>::steal(PyCapsule_New(this, nullptr, nullptr));
  ASSERT_NE(capsule, nullptr);
  static PyMethodDef retire_def = {"retire", retire, METH_NOARGS, nullptr};
  static PyMethodDef collect_def = {"collect", collect, METH_O, nullptr};
  Ref<> retire_func = Ref<>::steal(PyCFunction_New(&retire_def, capsule));
  Ref<> collect_func = Ref<>::steal(PyCFunction_New(&collect_def, capsule));
  ASSERT_NE(retire_func, nullptr);
  ASSERT_NE(collect_func, nullptr);
  Ref<PyFunctionObject> func{getGlobal("func")};
  ASSERT_EQ(PyDict_SetItemString(func->func_globals, "retire", retire_func), 0);
  ASSERT_EQ(
      PyDict_SetItemString(func->func_globals, "collect", collect_func), 0);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  compiled_ = Ref<CompiledFunction>::create(getContext()->lookupFunc(func));
  ASSERT_NE(compiled_, nullptr);
  Ref<> marker = Ref<>::steal(PyObject_CallNoArgs(getGlobal("Marker")));
  ASSERT_NE(marker, nullptr);
  marker_ = Ref<>::steal(PyWeakref_NewRef(marker, nullptr));
  ASSERT_NE(marker_, nullptr);
  compiled_->runtime()->addReference(marker);
  marker.reset();

  int handoffs = 0;
  getContext()->setGuardFailureCallback([&](const DeoptMetadata&) {
    EXPECT_FALSE(frameJITMarker(currentFrame(PyThreadState_Get())));
    PyGC_Collect();
    getContext()->processDeferredCleanup();
    EXPECT_TRUE(markerAlive());
    handoffs++;
  });
  Ref<> result = Ref<>::steal(PyObject_CallNoArgs(func));
  getContext()->clearGuardFailureCallback();
  EXPECT_TRUE(isIntEquals(result, 42));
  EXPECT_EQ(handoffs, 1);
  EXPECT_EQ(collections_, 1);
  getContext()->processDeferredCleanup();
  EXPECT_FALSE(markerAlive());
}
#endif

class ReifyFrameTest : public RuntimeTest {};

static inline Ref<> runInInterpreterViaReify(
    BorrowedRef<PyFunctionObject> func,
    const DeoptMetadata& dm,
    const DeoptFrameMetadata& dfm,
    uint64_t regs[NUM_GP_REGS]) {
  PyThreadState* tstate = PyThreadState_Get();
  BorrowedRef<PyCodeObject> code = PyFunction_GetCode(func);
  _PyInterpreterFrame* interp_frame =
      Cix_PyThreadState_PushFrame(tstate, code->co_framesize);
  jitFrameInit(
      tstate, interp_frame, func, code, 0, FRAME_OWNED_BY_THREAD, nullptr);
  reifyFrame(interp_frame, dm, dfm, MemoryView{regs});
  // If we're at the start of the function, push IP past RESUME instruction
#if PY_VERSION_HEX >= 0x030E0000
  if (interp_frame->instr_ptr == _PyCode_CODE(code)) {
    interp_frame->instr_ptr = _PyCode_CODE(code) + code->_co_firsttraceable;
  }
#else
  if (interp_frame->prev_instr == _PyCode_CODE(code) - 1) {
    interp_frame->prev_instr = _PyCode_CODE(code) + code->_co_firsttraceable;
  }
#endif
  // PyEval_EvalFrame seems to steal the frame.
  PyFrameObject* frame_obj = _PyFrame_GetFrameObject(interp_frame);
#if PY_VERSION_HEX >= 0x030E0000
  _Py_Instrument(frameCode(interp_frame), tstate->interp);
#endif
  return Ref<>::steal(PyEval_EvalFrame(frame_obj));
}

TEST_F(ReifyFrameTest, ReifyAtEntry) {
  const char* src = R"(
def test(a, b):
  return a + b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);

  uint64_t regs[NUM_GP_REGS];

  auto a = Ref<>::steal(PyLong_FromLong(10));
  ASSERT_NE(a, nullptr);
  regs[ARGUMENT_REGS[0].loc] = reinterpret_cast<uint64_t>(a.get());
  LiveValue a_val{
      PhyLocation{ARGUMENT_REGS[0].loc},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};

  auto b = Ref<>::steal(PyLong_FromLong(20));
  ASSERT_NE(b, nullptr);
  regs[ARGUMENT_REGS[1].loc] = reinterpret_cast<uint64_t>(b.get());
  LiveValue b_val{
      PhyLocation{ARGUMENT_REGS[1].loc},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};

  DeoptMetadata dm;
  dm.live_values = {a_val, b_val};
  dm.reason = DeoptReason::kGuardFailure;
  DeoptFrameMetadata dfm;
  dfm.localsplus = {0, 1};
  dfm.setCauseInstrIdx(BCOffset{0});
  dm.frame_meta = {std::move(dfm)};

  Ref<> result = runInInterpreterViaReify(func, dm, dm.innermostFrame(), regs);

  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(PyLong_CheckExact(result));
  ASSERT_EQ(PyLong_AsLong(result), 30);
}

TEST_F(ReifyFrameTest, ReifyMidFunction) {
  const char* src = R"(
def test(a, b):
  return a + b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);

  uint64_t regs[NUM_GP_REGS];

  auto a = Ref<>::steal(PyLong_FromLong(10));
  ASSERT_NE(a, nullptr);
  regs[ARGUMENT_REGS[0].loc] = reinterpret_cast<uint64_t>(a.get());
  LiveValue a_val{
      PhyLocation{ARGUMENT_REGS[0].loc},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};

  auto b = Ref<>::steal(PyLong_FromLong(20));
  ASSERT_NE(b, nullptr);
  regs[ARGUMENT_REGS[1].loc] = reinterpret_cast<uint64_t>(b.get());
  LiveValue b_val{
      PhyLocation{ARGUMENT_REGS[1].loc},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};

  DeoptMetadata dm;
  dm.live_values = {a_val, b_val};
  dm.reason = DeoptReason::kGuardFailure;
  DeoptFrameMetadata dfm;
  dfm.localsplus = {0, 1};
  dfm.stack = {0, 1};
  // Resuming at BINARY_OP +
#if PY_VERSION_HEX >= 0x030F0000
  // Skip RESUME, LOAD_FAST_BORROW_LOAD_FAST_BORROW
  dfm.setCauseInstrIdx(BCOffset{6});
#elif PY_VERSION_HEX >= 0x030E0000
  // Skip RESUME, LOAD_FAST_BORROW_LOAD_FAST_BORROW
  dfm.setCauseInstrIdx(BCOffset{4});
#else
  // Skip RESUME, LOAD_FAST, LOAD_FAST
  dfm.setCauseInstrIdx(BCOffset{6});
#endif
  dm.frame_meta = {std::move(dfm)};

  Ref<> result = runInInterpreterViaReify(func, dm, dm.innermostFrame(), regs);

  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(PyLong_CheckExact(result));
  ASSERT_EQ(PyLong_AsLong(result), 30);
}

TEST_F(ReifyFrameTest, ReifyWithMemoryValues) {
  const char* src = R"(
def test(a, b):
  return a + b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);

  uint64_t mem[2];
  uint64_t regs[NUM_GP_REGS];
  regs[arch::reg_frame_pointer_loc.loc] =
      reinterpret_cast<uint64_t>(mem) + sizeof(mem);

  auto a = Ref<>::steal(PyLong_FromLong(10));
  ASSERT_NE(a, nullptr);
  LiveValue a_val{
      PhyLocation{-2 * kPointerSize},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};
  mem[0] = reinterpret_cast<uint64_t>(a.get());

  auto b = Ref<>::steal(PyLong_FromLong(20));
  ASSERT_NE(b, nullptr);
  LiveValue b_val{
      PhyLocation{-kPointerSize},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};
  mem[1] = reinterpret_cast<uint64_t>(b.get());

  DeoptMetadata dm;
  dm.live_values = {a_val, b_val};
  dm.reason = DeoptReason::kGuardFailure;
  DeoptFrameMetadata dfm;
  dfm.localsplus = {0, 1};
  dfm.stack = {0, 1};
  // Resuming at BINARY_OP +
#if PY_VERSION_HEX >= 0x030F0000
  // Skip RESUME, LOAD_FAST_BORROW_LOAD_FAST_BORROW
  dfm.setCauseInstrIdx(BCOffset{6});
#elif PY_VERSION_HEX >= 0x030E0000
  // Skip RESUME, LOAD_FAST_BORROW_LOAD_FAST_BORROW
  dfm.setCauseInstrIdx(BCOffset{4});
#else
  // Skip RESUME, LOAD_FAST, LOAD_FAST
  dfm.setCauseInstrIdx(BCOffset{6});
#endif
  dm.frame_meta = {std::move(dfm)};

  Ref<> result = runInInterpreterViaReify(func, dm, dm.innermostFrame(), regs);

  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(PyLong_CheckExact(result));
  ASSERT_EQ(PyLong_AsLong(result), 30);
}

TEST_F(ReifyFrameTest, ReifyInLoop) {
  const char* src = R"(
def test(num):
  fact = 1
  while num > 1:
    fact *= num
    num -= 1
  return fact
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);

  uint64_t regs[NUM_GP_REGS];
  auto num = Ref<>::steal(PyLong_FromLong(3));
  ASSERT_NE(num, nullptr);
  regs[ARGUMENT_REGS[0].loc] = reinterpret_cast<uint64_t>(num.get());
  LiveValue num_val{
      PhyLocation{ARGUMENT_REGS[0].loc},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};

  auto fact = Ref<>::steal(PyLong_FromLong(20));
  ASSERT_NE(fact, nullptr);
  regs[ARGUMENT_REGS[1].loc] = reinterpret_cast<uint64_t>(fact.get());
  LiveValue fact_val{
      PhyLocation{ARGUMENT_REGS[1].loc},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};

  auto tmp = Ref<>::steal(PyLong_FromLong(1));
  ASSERT_NE(tmp, nullptr);
  regs[ARGUMENT_REGS[2].loc] = reinterpret_cast<uint64_t>(tmp.get());
  LiveValue tmp_val{
      PhyLocation{ARGUMENT_REGS[2].loc},
      RefKind::kOwned,
      ValueKind::kObject,
      LiveValue::Source::kUnknown};

  DeoptMetadata dm;
  dm.live_values = {num_val, fact_val, tmp_val};
  dm.reason = DeoptReason::kGuardFailure;
  DeoptFrameMetadata dfm;
  dfm.localsplus = {0, 1};
  dfm.stack = {0, 2};
#if PY_VERSION_HEX >= 0x030F0000
  dfm.setCauseInstrIdx(BCOffset{12});
#else
  dfm.setCauseInstrIdx(BCOffset{10});
#endif
  dm.frame_meta = {std::move(dfm)};

  Ref<> result = runInInterpreterViaReify(func, dm, dm.innermostFrame(), regs);

  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(PyLong_CheckExact(result));
  ASSERT_EQ(PyLong_AsLong(result), 120);
}

#ifdef ENABLE_INTERPRETER_LOOP
// Reification resumes Static Python bytecode in the CinderX interpreter.
TEST_F(ReifyFrameTest, ReifyStaticCompareWithBool) {
  const char* src = R"(
import cinderx
from __static__ import size_t, unbox

def test(x, y):
    x1: size_t = unbox(x)
    y1: size_t = unbox(y)

    if x1 > y1:
        return True
    return False
)";
  Ref<PyFunctionObject> func(compileStaticAndGet(src, "test"));
  if (PyErr_Occurred()) {
    PyErr_Print();
  }
  ASSERT_NE(func, nullptr);

  uint64_t regs[NUM_GP_REGS];

  for (int i = 0; i < 2; i++) {
    regs[ARGUMENT_REGS[0].loc] = i;
    LiveValue a_val{
        PhyLocation{ARGUMENT_REGS[0].loc},
        RefKind::kUncounted,
        ValueKind::kBool,
        LiveValue::Source::kUnknown};

    PyCodeObject* code =
        reinterpret_cast<PyCodeObject*>(PyFunction_GetCode(func));
#if PY_VERSION_HEX < 0x030E0000
    const int jump_index = 32;
    const int pop_instr_offset = 4;
#elif PY_VERSION_HEX < 0x030F0000
    const int jump_index = 42;
    const int pop_instr_offset = 2;
#else
    const int jump_index = 44;
    const int pop_instr_offset = 2;
#endif
    auto code_bytes = Ref<>::steal(PyCode_GetCode(code));
    ASSERT_EQ(
        PyBytes_AS_STRING(code_bytes.get())[jump_index + pop_instr_offset],
        (char)POP_JUMP_IF_ZERO);

    DeoptMetadata dm;
    dm.live_values = {a_val};
    dm.reason = DeoptReason::kGuardFailure;
    DeoptFrameMetadata dfm;
    dfm.localsplus = {0};
    dfm.stack = {0};
    dfm.setCauseInstrIdx(BCOffset(jump_index));
    dm.frame_meta = {std::move(dfm)};

    Ref<> result =
        runInInterpreterViaReify(func, dm, dm.innermostFrame(), regs);

    ASSERT_NE(result, nullptr);
    ASSERT_TRUE(PyBool_Check(result));
    ASSERT_EQ(result, i ? Py_True : Py_False);
  }
}
#endif

TEST_F(ReifyFrameTest, ExplicitSpillBaseLeavesRegisterReadsUnchanged) {
  uint64_t native_slots[] = {11, 0};
  uint64_t heap_slots[] = {42, 0};
  uint64_t regs[NUM_GP_REGS]{};
  regs[arch::reg_frame_pointer_loc.loc] =
      reinterpret_cast<uintptr_t>(native_slots + 1);
  regs[ARGUMENT_REGS[0].loc] = 7;
  LiveValue spilled{
      PhyLocation{-static_cast<int>(sizeof(uint64_t))},
      RefKind::kUncounted,
      ValueKind::kUnsigned,
      LiveValue::Source::kUnknown};
  LiveValue in_register{
      ARGUMENT_REGS[0],
      RefKind::kUncounted,
      ValueKind::kUnsigned,
      LiveValue::Source::kUnknown};

  MemoryView native{regs};
  MemoryView heap{regs, reinterpret_cast<uintptr_t>(heap_slots + 1)};
  EXPECT_EQ(native.readRaw(spilled), 11);
  EXPECT_EQ(heap.readRaw(spilled), 42);
  EXPECT_EQ(heap.readRaw(in_register), 7);
  EXPECT_EQ(
      heap.readRaw(
          LiveValue{
              arch::reg_frame_pointer_loc,
              RefKind::kUncounted,
              ValueKind::kUnsigned,
              LiveValue::Source::kUnknown}),
      regs[arch::reg_frame_pointer_loc.loc]);
}

TEST_F(ReifyFrameTest, ReadOwnedDoubleReinterpretsBits) {
  uint64_t regs[NUM_GP_REGS] = {};

  const double expected = 3.5;
  regs[ARGUMENT_REGS[0].loc] = std::bit_cast<uint64_t, double>(expected);

  LiveValue value{
      PhyLocation{ARGUMENT_REGS[0].loc},
      RefKind::kUncounted,
      ValueKind::kDouble,
      LiveValue::Source::kUnknown};

  MemoryView mem{regs};
  Ref<> result = mem.readOwned(value);

  ASSERT_NE(result, nullptr);
  ASSERT_TRUE(PyFloat_CheckExact(result));
  // A buggy uint64_t -> double conversion would turn the IEEE-754 bit pattern
  // of 3.5 into a ~4.6e18 float, verify we get the same 3.5 back.
  ASSERT_EQ(PyFloat_AsDouble(result), expected);
}

TEST_F(ReifyFrameTest, ReadOwnedBoxesEachPrimitiveOnlyOnce) {
  uint64_t regs[NUM_GP_REGS] = {};
  regs[ARGUMENT_REGS[0].loc] = std::bit_cast<uint64_t, double>(3.5);
  regs[ARGUMENT_REGS[1].loc] = std::bit_cast<uint64_t, double>(3.5);

  LiveValue value{
      PhyLocation{ARGUMENT_REGS[0].loc},
      RefKind::kUncounted,
      ValueKind::kDouble,
      LiveValue::Source::kUnknown};
  // A distinct live value that happens to hold the same bits.
  LiveValue other{
      PhyLocation{ARGUMENT_REGS[1].loc},
      RefKind::kUncounted,
      ValueKind::kDouble,
      LiveValue::Source::kUnknown};

  MemoryView mem{regs};

  // Frame-state slots backed by one live value held a single object in the
  // interpreter, so they have to reify to a single object here too.
  Ref<> first = mem.readOwned(value);
  Ref<> second = mem.readOwned(value);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first, second);

  // Distinct live values stay distinct, equal bits or not.
  Ref<> unrelated = mem.readOwned(other);
  ASSERT_NE(unrelated, nullptr);
  EXPECT_NE(first, unrelated);
  EXPECT_EQ(PyFloat_AsDouble(unrelated), 3.5);

  // The objects outlive the references handed out to the frame.
  first.reset();
  second.reset();
  EXPECT_EQ(PyFloat_AsDouble(mem.readOwned(value)), 3.5);
}

class DeoptStressTest : public RuntimeTest {
 public:
  void runTest(
      const char* src,
      PyObject** args,
      Py_ssize_t nargs,
      PyObject* expected) {
    Ref<PyFunctionObject> funcobj(compileAndGet(src, "test"));
    ASSERT_NE(funcobj, nullptr);
    std::unique_ptr<Function> irfunc(buildHIR(funcobj));
    auto guards = insertDeopts(*irfunc);
    Compiler::runPasses(*irfunc, PassConfig::kAllExceptInliner);
    auto delete_one_deopt = [&](const DeoptMetadata& deopt_meta) {
#if CINDER_FRAME_HAS_JIT_MARKER
      // The guard callback runs after the frame is handed to the interpreter.
      EXPECT_FALSE(frameJITMarker(currentFrame(PyThreadState_Get())));
#endif
      auto it = guards.find(deopt_meta.nonce);
      JIT_CHECK(it != guards.end(), "No guard for nonce {}", deopt_meta.nonce);
      it->second->unlink();
      delete it->second;
      guards.erase(it);
    };
    Context* ngen_ctx = getContext();
    auto pyfunc = reinterpret_cast<PyFunctionObject*>(funcobj.get());
    while (!guards.empty()) {
      // The patchers were allocated when the HIR was built and can only be
      // linked once, so reset them before generating code again. The
      // previous generation's code is gone by this point (its factory is
      // out of scope), so resetting touches no code memory.
      resetPatchers(*irfunc, ngen_ctx);
      NativeGeneratorFactory factory;
      NativeGenerator gen(irfunc.get(), factory);
      auto jitfunc = reinterpret_cast<vectorcallfunc>(gen.getVectorcallEntry());
      ASSERT_NE(jitfunc, nullptr);
      ngen_ctx->setGuardFailureCallback(delete_one_deopt);
      auto res =
          jitfunc(reinterpret_cast<PyObject*>(pyfunc), args, nargs, nullptr);
      ngen_ctx->clearGuardFailureCallback();
      if ((res == nullptr) ||
          (PyObject_RichCompareBool(res, expected, Py_EQ) < 1)) {
        dumpDebuggingOutput(*irfunc, res, expected);
        FAIL();
      }
      Py_XDECREF(res);
    }
    // Unregister the final generation's patchers before the HIR (and
    // with it the patchers) is destroyed.
    resetPatchers(*irfunc, ngen_ctx);
  }

 private:
  // Unregister every patcher from the previous code generation and
  // forget its linked patchpoint, so the same HIR can generate code
  // again. A patcher left registered would keep patching freed code
  // after the HIR is destroyed.
  void resetPatchers(Function& irfunc, Context* ctx) {
    for (auto& patcher : irfunc.code_patchers) {
      if (auto typed_patcher = dynamic_cast<TypeDeoptPatcher*>(patcher.get())) {
        ctx->unwatch(typed_patcher);
      }
      if (auto func_patcher =
              dynamic_cast<FuncCodeDeoptPatcher*>(patcher.get())) {
        ctx->unwatchFunc(func_patcher);
      }
      patcher->reset();
    }
  }
  std::unordered_map<int, Instr*> insertDeopts(Function& irfunc) {
    std::unordered_map<int, Instr*> guards;
    Register* reg = irfunc.env.allocateRegister();
    int next_nonce{0};
    for (auto& block : irfunc.cfg.blocks) {
      bool has_periodic_tasks =
          std::any_of(block.begin(), block.end(), [](auto& instr) {
            return instr.isRunPeriodicTasks();
          });
      if (has_periodic_tasks) {
        // skip blocks that depend on the contents of the eval breaker
        continue;
      }
      for (auto it = block.begin(); it != block.end();) {
        auto& instr = *it++;
        if (instr.getDominatingFrameState() != nullptr) {
          // Nothing defines reg, so it will be null initialized and the guard
          // will fail, thus causing deopt.
          auto guard = Guard::create(reg);
          guard->insertBefore(instr);
          auto nonce = next_nonce++;
          guard->setNonce(nonce);
          guards[nonce] = guard;
        }
      }
    }
    return guards;
  }

  void
  dumpDebuggingOutput(Function& irfunc, PyObject* actual, PyObject* expected) {
    auto expected_str = Ref<>::steal(PyObject_ASCII(expected));
    ASSERT_NE(expected_str, nullptr);
    std::cerr << "Expected: " << PyUnicode_AsUTF8(expected_str) << '\n';
    std::cerr << "Actual: ";
    if (actual != nullptr) {
      auto actual_str = Ref<>::steal(PyObject_ASCII(actual));
      ASSERT_NE(actual_str, nullptr);
      std::cerr << PyUnicode_AsUTF8(actual_str) << '\n';
    } else {
      std::cerr << "nullptr";
    }
    std::cerr << '\n';
    std::cerr << "HIR of failed function:\n";
    std::cerr << HIRPrinter().toString(irfunc) << '\n';
    std::cerr << "Disassembly:\n";
    // Recompile so we get the annotated disassembly. Reset the patchers
    // from the failed generation first, and unregister this generation's
    // patchers before returning so the failing test doesn't leave watches
    // on freed patchers behind.
    resetPatchers(irfunc, getContext());
    bool old_dump_asm = true;
    std::swap(getMutableConfig().log.dump_asm, old_dump_asm);
    NativeGeneratorFactory factory;
    NativeGenerator gen(&irfunc, factory);
    gen.getVectorcallEntry();
    resetPatchers(irfunc, getContext());
    getMutableConfig().log.dump_asm = old_dump_asm;
    std::cerr << '\n';
    std::cerr << "Python traceback: ";
    PyErr_Print();
    std::cerr << '\n';
  }
};

TEST_F(DeoptStressTest, BinaryOps) {
  const char* src = R"(
def test(a, b, c):
  return a + b + c
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(100));
  auto arg2 = Ref<>::steal(PyLong_FromLong(200));
  auto arg3 = Ref<>::steal(PyLong_FromLong(300));
  PyObject* args[] = {arg1, arg2, arg3};
  auto result = Ref<>::steal(PyLong_FromLong(600));
  runTest(src, args, 3, result);
}

TEST_F(DeoptStressTest, InPlaceOps) {
  const char* src = R"(
def test(a, b, c):
  res = 0
  res += a
  res += b
  res += c
  return res
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(100));
  auto arg2 = Ref<>::steal(PyLong_FromLong(200));
  auto arg3 = Ref<>::steal(PyLong_FromLong(300));
  PyObject* args[] = {arg1, arg2, arg3};
  auto result = Ref<>::steal(PyLong_FromLong(600));
  runTest(src, args, 3, result);
}

TEST_F(DeoptStressTest, BasicForLoop) {
  const char* src = R"(
def test(n):
  res = 1
  for i in range(1, n + 1):
    res *= i
  return res
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(120));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, NestedForLoops) {
  const char* src = R"(
def test():
  vals = [10, 20, 30]
  ret = 0
  for x in vals:
    for y in vals:
      for z in vals:
        ret += x + y + z
  return ret
)";
  auto result = Ref<>::steal(PyLong_FromLong(1620));
  runTest(src, nullptr, 0, result);
}

TEST_F(DeoptStressTest, NestedWhileLoops) {
  const char* src = R"(
def test():
  vals = [10, 20, 30]
  ret = 0
  x = 0
  while x < len(vals):
    y = 0
    while y < len(vals):
      z = 0
      while z < len(vals):
        ret += vals[x] + vals[y] + vals[z]
        z += 1
      y += 1
    x += 1
  return ret
)";
  auto result = Ref<>::steal(PyLong_FromLong(1620));
  runTest(src, nullptr, 0, result);
}

TEST_F(DeoptStressTest, CallInstanceMethod) {
  const char* src = R"(
class Accum:
  def __init__(self):
    self.val = 1

  def mul(self, x):
    self.val *= x

def test(n):
  acc = Accum()
  for x in range(1, n + 1):
    acc.mul(x)
  return acc.val
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(120));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, CallMethodDescr) {
  const char* src = R"(
def test(n):
  nums = []
  for x in range(n + 1):
    nums.append(x)
  return sum(nums)
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(15));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, NestedCallMethods) {
  const char* src = R"(
class Counter:
  def __init__(self):
    self.val = 0

  def get(self):
    val = self.val
    self.val += 1
    return val

def test(n):
  c = Counter()
  nums = []
  for x in range(n + 1):
    nums.append(c.get())
  return sum(nums)
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(15));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, CallClassMethod) {
  const char* src = R"(
class BinOps:
  @classmethod
  def mul(cls, x, y):
    return x * y

def test(n):
  acc = 1
  for x in range(1, n + 1):
    acc = BinOps.mul(acc, x)
  return acc
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(120));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, CallStaticMethod) {
  const char* src = R"(
class BinOps:
  @staticmethod
  def mul(x, y):
    return x * y

def test(n):
  acc = 1
  for x in range(1, n + 1):
    acc = BinOps.mul(acc, x)
  return acc
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(120));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, CallModuleMethod) {
  const char* src = R"(
import functools

def abc(y):
  return y * y
def test(n):
  acc = 1
  for x in range(1, n + 1):
    acc += functools._unwrap_partial(abc)(x)
  return acc
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(56));
  runTest(src, args, 1, result);
}

// A module attribute that resolves to a type is pinned with a GuardIs by the
// Simplify pass. Exercise that guard (and its Snapshot) under deopt stress.
TEST_F(DeoptStressTest, CallModuleType) {
  const char* src = R"(
import collections

def test(n):
  acc = 0
  for x in range(1, n + 1):
    d = collections.OrderedDict()
    d[x] = x
    acc += d[x]
  return acc
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(15));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, CallDescriptor) {
  const char* src = R"(
class Multiplier:
  def __call__(self, *args, **kwargs):
    acc = 1
    for arg in args:
      acc *= arg
    return acc

class Descr:
  def __get__(self, obj, typ):
    return Multiplier()

class Methods:
  mul = Descr()

def test(n):
  acc = 1
  m = Methods()
  for x in range(1, n + 1):
    acc = m.mul(acc, x)
  return acc
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(120));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, CallDescriptor2) {
  const char* src = R"(
class C:
  def _get_func(self):
    def f(*args):
      return args[0] + args[1]
    return f

  a_method = property(_get_func)

def test(x, y):
  c = C()
  return c.a_method(x, y)
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(100));
  auto arg2 = Ref<>::steal(PyLong_FromLong(200));
  PyObject* args[] = {arg1, arg2};
  auto result = Ref<>::steal(PyLong_FromLong(300));
  runTest(src, args, 2, result);
}

TEST_F(DeoptStressTest, Closures) {
  const char* src = R"(
def test(n):
  x = n
  def inc():
    x += 1
  x += 10
  return x
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(5));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(15));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, StoreSubscr) {
  const char* src = R"(
def test(x, y):
  d = {'x': 1, 'y': 2}
  d['x'] = x
  d['y'] = y
  return d['x'] + d['y']
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(100));
  auto arg2 = Ref<>::steal(PyLong_FromLong(200));
  PyObject* args[] = {arg1, arg2};
  auto result = Ref<>::steal(PyLong_FromLong(300));
  runTest(src, args, 2, result);
}

TEST_F(DeoptStressTest, LoadStoreAttr) {
  const char* src = R"(
class Container:
  pass

def test(x, y, z):
  c = Container()
  c.x = x
  c.y = y
  c.z = z
  return c.x + c.y + c.z
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(100));
  auto arg2 = Ref<>::steal(PyLong_FromLong(200));
  auto arg3 = Ref<>::steal(PyLong_FromLong(300));
  PyObject* args[] = {arg1, arg2, arg3};
  auto result = Ref<>::steal(PyLong_FromLong(600));
  runTest(src, args, 3, result);
}

TEST_F(DeoptStressTest, BuildSlice) {
  const char* src = R"(
def test(n):
  vals = list(range(n))
  res = 0
  x = int(n / 2)
  for x in vals[0:x]:
    res += x
  return res
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(10));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(10));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, Conditionals) {
  const char* src = R"(
def test(n):
  res = 0
  res += n
  if n > 0:
    res += n
  return res
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(10));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(20));
  runTest(src, args, 1, result);
}

TEST_F(DeoptStressTest, Inliner) {
  const char* src = R"(
def bar(n):
  return n + 1

def test(n):
  res = 0
  res += bar(n)
  return res
)";
  auto arg1 = Ref<>::steal(PyLong_FromLong(10));
  PyObject* args[] = {arg1};
  auto result = Ref<>::steal(PyLong_FromLong(11));
  getMutableConfig().hir_opts.inliner = true;
  runTest(src, args, 1, result);
}

using DeoptTest = RuntimeTest;

TEST_F(DeoptTest, ValueKind) {
  EXPECT_EQ(deoptValueKind(TCBool), ValueKind::kBool);

  EXPECT_EQ(deoptValueKind(TCInt8), ValueKind::kSigned);
  EXPECT_EQ(deoptValueKind(TCInt8 | TNullptr), ValueKind::kSigned);

  EXPECT_EQ(deoptValueKind(TCUInt32), ValueKind::kUnsigned);
  EXPECT_EQ(deoptValueKind(TCUInt32 | TNullptr), ValueKind::kUnsigned);

  EXPECT_EQ(deoptValueKind(TLong), ValueKind::kObject);
  EXPECT_EQ(deoptValueKind(TNullptr), ValueKind::kObject);
}

TEST_F(DeoptTest, FrameMetadataTagBits) {
  const char* src = "def test():\n  return 1\n";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  BorrowedRef<PyCodeObject> code = PyFunction_GetCode(func);

  // Default state carries no code, flags, or cause.
  DeoptFrameMetadata meta;
  EXPECT_EQ(meta.code(), nullptr);
  EXPECT_FALSE(meta.lazyFrame());
  EXPECT_FALSE(meta.profile_cause().has_value());

  // Flags survive code updates in any order, and the code pointer round-trips
  // exactly: tag bits never leak into it.
  meta.setLazyFrame(true);
  meta.set_profile_cause(BCIndex{4});
  meta.setCode(code);
  EXPECT_EQ(meta.code(), code.get());
  EXPECT_TRUE(meta.lazyFrame());
  ASSERT_TRUE(meta.profile_cause().has_value());
  EXPECT_EQ(*meta.profile_cause(), BCIndex{4});

  meta.setCode(code);
  meta.setLazyFrame(false);
  EXPECT_EQ(meta.code(), code.get());
  EXPECT_FALSE(meta.lazyFrame());
  EXPECT_TRUE(meta.profile_cause().has_value());
}

#if CINDER_FRAME_HAS_JIT_MARKER
class StackDeoptTest : public RuntimeTest {
 public:
  void compile(const char* name) {
    Ref<PyFunctionObject> func{getGlobal(name)};
    ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  }

  Ref<> call(const char* name) {
    Ref<> func{getGlobal(name)};
    return Ref<>::steal(PyObject_CallNoArgs(func));
  }
};
#endif

#if CINDER_FRAME_HAS_JIT_MARKER
namespace {

PyObject* currentFrameIsJitted(PyObject*, PyObject*) {
  return PyBool_FromLong(frameJITMarker(currentFrame(PyThreadState_Get())));
}

PyMethodDef current_frame_is_jitted = {
    "current_frame_is_jitted",
    currentFrameIsJitted,
    METH_NOARGS,
    nullptr};

} // namespace

PyObject* deoptStack(PyObject*, PyObject*) {
  deoptAllJitFramesOnStack();
  Py_RETURN_NONE;
}

PyMethodDef deopt_stack = {"deopt_stack", deoptStack, METH_NOARGS, nullptr};

TEST_F(StackDeoptTest, StackDeoptTransitionsJitCallersToInterpreter) {
  Ref<> probe =
      Ref<>::steal(PyCFunction_New(&current_frame_is_jitted, nullptr));
  Ref<> deopt = Ref<>::steal(PyCFunction_New(&deopt_stack, nullptr));
  ASSERT_NE(probe, nullptr);
  ASSERT_NE(deopt, nullptr);
  runCode(R"(
def trigger():
    deopt_stack()
    return 7

def inner():
    assert is_jitted()
    result = trigger()
    assert not is_jitted()
    return result

def outer():
    assert is_jitted()
    result = 10 + inner()
    assert not is_jitted()
    return result
)");
  Ref<PyFunctionObject> outer{getGlobal("outer")};
  ASSERT_EQ(PyDict_SetItemString(outer->func_globals, "is_jitted", probe), 0);
  ASSERT_EQ(PyDict_SetItemString(outer->func_globals, "deopt_stack", deopt), 0);
  compile("inner");
  compile("outer");

  EXPECT_TRUE(isIntEquals(call("outer"), 17));
  EXPECT_TRUE(isJitCompiled(outer));
}

TEST_F(StackDeoptTest, DisableDeoptAllTransitionsActiveCallersToInterpreter) {
  Ref<> probe =
      Ref<>::steal(PyCFunction_New(&current_frame_is_jitted, nullptr));
  ASSERT_NE(probe, nullptr);
  runCode(R"(
from cinderx.jit import disable, enable

def inner():
    assert is_jitted()
    disable(deopt_all=True)
    assert not is_jitted()
    disable(deopt_all=True)
    return 7

def outer():
    assert is_jitted()
    result = 10 + inner()
    assert not is_jitted()
    return result

def test():
    try:
        return outer()
    finally:
        enable()
)");
  Ref<PyFunctionObject> outer{getGlobal("outer")};
  ASSERT_EQ(PyDict_SetItemString(outer->func_globals, "is_jitted", probe), 0);
  compile("inner");
  compile("outer");

  EXPECT_TRUE(isIntEquals(call("test"), 17));
  EXPECT_TRUE(isJitCompiled(outer));
}

TEST_F(
    StackDeoptTest,
    DisableDeoptAllTransitionsSuspendedGeneratorToInterpreter) {
  runCode(R"(
from cinderx.jit import disable, enable

def generator():
    yield 1
    yield 2
)");
  compile("generator");
  Ref<> gen = call("generator");
  ASSERT_NE(gen, nullptr);
  auto* frame = generatorFrame(reinterpret_cast<PyGenObject*>(gen.get()));
  EXPECT_TRUE(isIntEquals(Ref<>::steal(PyIter_Next(gen)), 1));
  EXPECT_TRUE(frameJITMarker(frame));

  runCode("disable(deopt_all=True)");
  EXPECT_TRUE(isIntEquals(Ref<>::steal(PyIter_Next(gen)), 2));
  EXPECT_FALSE(frameJITMarker(frame));
  runCode("enable()");
  Ref<PyFunctionObject> func{getGlobal("generator")};
  EXPECT_TRUE(isJitCompiled(func));
}

TEST_F(StackDeoptTest, DisableDeoptAllTransitionsRunningGeneratorAndCaller) {
  Ref<> probe =
      Ref<>::steal(PyCFunction_New(&current_frame_is_jitted, nullptr));
  ASSERT_NE(probe, nullptr);
  runCode(R"(
from cinderx.jit import disable, enable

def generator():
    assert is_jitted()
    disable(deopt_all=True)
    assert not is_jitted()
    yield 7

def caller():
    assert is_jitted()
    gen = generator()
    result = next(gen)
    assert not is_jitted()
    gen.close()
    return result

def test():
    try:
        return caller()
    finally:
        enable()
)");
  Ref<PyFunctionObject> caller{getGlobal("caller")};
  ASSERT_EQ(PyDict_SetItemString(caller->func_globals, "is_jitted", probe), 0);
  compile("generator");
  compile("caller");

  EXPECT_TRUE(isIntEquals(call("test"), 7));
}
#endif

} // namespace cinderx
