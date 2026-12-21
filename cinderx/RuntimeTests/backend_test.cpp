// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include "cinderx/Common/ref.h"
#include "cinderx/Jit/code_allocator.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/codegen/autogen.h"
#include "cinderx/Jit/codegen/environ.h"
#include "cinderx/Jit/codegen/gen_asm.h"
#include "cinderx/Jit/codegen/tsan.h"
#include "cinderx/Jit/disassembler.h"
#include "cinderx/Jit/jit_rt.h"
#include "cinderx/Jit/lir/instruction.h"
#include "cinderx/Jit/lir/linear_scan.h"
#include "cinderx/Jit/lir/postalloc.h"
#include "cinderx/Jit/lir/postgen.h"
#include "cinderx/RuntimeTests/fixtures.h"
#include "cinderx/module_state.h"
// NOLINTNEXTLINE(facebook-unused-include-check)
#include "internal/pycore_ceval.h" // SPECIAL___ENTER__

#include <algorithm>
#include <cstdarg>
#include <cstddef>
// NOLINTNEXTLINE(facebook-hte-BadInclude-regex)
#include <regex>
#include <sstream>

#ifdef CINDERX_RUNTIME_TESTS_USE_BUCK_RESOURCES
#include "tools/cxx/Resources.h"
#endif

using namespace cinderx::jit;
using namespace cinderx::jit::lir;

namespace cinderx::jit::codegen {

TEST(DisassemblerTest, EmptyInputDoesNotDecode) {
  Disassembler dis{nullptr, nullptr, 0};
  std::ostringstream output;
  EXPECT_FALSE(dis.disassembleOne(output));
  dis.disassembleAll(output);
  EXPECT_TRUE(output.str().empty());
}

#if defined(ENABLE_DISASSEMBLER) && \
    (defined(CINDER_X86_64) || defined(CINDER_AARCH64))
TEST(DisassemblerTest, DecodesOneInstructionThenStops) {
#if defined(CINDER_X86_64)
  const unsigned char bytes[]{0x90};
#else
  const unsigned char bytes[]{0x1f, 0x20, 0x03, 0xd5};
#endif
  auto code = reinterpret_cast<const char*>(bytes);
  Disassembler dis{nullptr, code, sizeof(bytes)};
  std::ostringstream output;
  EXPECT_TRUE(dis.disassembleOne(output));
  EXPECT_NE(output.str().find("nop"), std::string::npos);
  EXPECT_EQ(dis.cursor(), code + sizeof(bytes));
  EXPECT_FALSE(dis.disassembleOne(output));
}
#endif

class BackendTest : public RuntimeTest {
 public:
  // compile a function without generating prologue and epilogue.
  // the function is self-contained.
  // this function is used to test LIR, rewrite passes, register allocation,
  // and machine code generation.
  void* SimpleCompile(Function* lir_func, int arg_buffer_size = 0) {
    Environ env;
    InitEnviron(env);
    PostGenerationRewrite post_gen(lir_func, &env);
    post_gen.run();

    LinearScanAllocator lsalloc(lir_func);
    lsalloc.run();

    env.shadow_frames_and_spill_size = lsalloc.getFrameSize();
    env.changed_regs = lsalloc.getChangedRegs();

    PostRegAllocRewrite post_rewrite(lir_func, &env, lsalloc.takeLastUses());
    post_rewrite.run();
    arg_buffer_size = std::max(arg_buffer_size, env.max_arg_buffer_size);

    asmjit::CodeHolder code;
    CodeAllocator* code_allocator =
        cinderx::getModuleState()->code_allocator.get();
    code.init(code_allocator->asmJitEnvironment());

    arch::Builder as(&code);

    env.as = &as;

#if defined(CINDER_X86_64)
    as.push(asmjit::x86::rbp);
    as.mov(asmjit::x86::rbp, asmjit::x86::rsp);
#elif defined(CINDER_AARCH64)
    as.stp(arch::fp, arch::lr, asmjit::a64::ptr_pre(asmjit::a64::sp, -16));
    as.mov(arch::fp, asmjit::a64::sp);
#else
    CINDER_UNSUPPORTED
#endif

    auto saved_regs = env.changed_regs & CALLEE_SAVE_REGS;

#if defined(CINDER_X86_64)
    int saved_regs_size = saved_regs.count() * 8;
#elif defined(CINDER_AARCH64)
    int saved_regs_size = saved_regs.count() * 16;
#else
    CINDER_UNSUPPORTED
    int saved_regs_size = saved_regs.count() * 8;
#endif

    // Allocate stack space for the function's stack.
    // Allocate 8 bytes for the function's stack.
    // If the stack size is not a multiple of 16, add 8 bytes to the stack size.
    // This is to ensure that the stack is aligned to 16 bytes.

    int allocate_stack = std::max(env.shadow_frames_and_spill_size, 8);
    if ((allocate_stack + saved_regs_size + arg_buffer_size) % 16 != 0) {
      allocate_stack += 8;
    }

#if defined(CINDER_X86_64)
    // Allocate stack space and save the size of the function's stack.
    as.sub(asmjit::x86::rsp, allocate_stack);

    // Push used callee-saved registers.
    std::vector<int> pushed_regs;
    pushed_regs.reserve(saved_regs.count());
    while (!saved_regs.empty()) {
      as.push(asmjit::x86::gpq(saved_regs.getFirst().loc));
      pushed_regs.push_back(saved_regs.getFirst().loc);
      saved_regs.removeFirst();
    }

    if (arg_buffer_size > 0) {
      as.sub(asmjit::x86::rsp, arg_buffer_size);
    }

    NativeGeneratorFactory factory;
    NativeGenerator gen(nullptr, factory);
    gen.env_ = std::move(env);
    gen.lir_func_.reset(lir_func);
    gen.generateAssemblyBody(code);

    if (arg_buffer_size > 0) {
      as.add(asmjit::x86::rsp, arg_buffer_size);
    }

    for (auto riter = pushed_regs.rbegin(); riter != pushed_regs.rend();
         ++riter) {
      as.pop(asmjit::x86::gpq(*riter));
    }

    as.leave();
    as.ret();
#elif defined(CINDER_AARCH64)
    // Allocate stack space and save the size of the function's stack.
    JIT_CHECK(allocate_stack % kStackAlign == 0, "unaligned");
    as.sub(asmjit::a64::sp, asmjit::a64::sp, allocate_stack);

    // Push used callee-saved registers, handling GP and FP separately.
    auto gp_regs = saved_regs & ALL_GP_REGISTERS;
    auto vecd_regs = saved_regs & ALL_VECD_REGISTERS;

    std::vector<int> pushed_gp_regs;
    pushed_gp_regs.reserve(gp_regs.count());
    while (!gp_regs.empty()) {
      as.str(
          asmjit::a64::x(gp_regs.getFirst().loc),
          asmjit::a64::ptr_pre(asmjit::a64::sp, -16));
      pushed_gp_regs.push_back(gp_regs.getFirst().loc);
      gp_regs.removeFirst();
    }

    std::vector<int> pushed_vecd_regs;
    pushed_vecd_regs.reserve(vecd_regs.count());
    while (!vecd_regs.empty()) {
      as.str(
          asmjit::a64::d(vecd_regs.getFirst().loc - VECD_REG_BASE),
          asmjit::a64::ptr_pre(asmjit::a64::sp, -16));
      pushed_vecd_regs.push_back(vecd_regs.getFirst().loc);
      vecd_regs.removeFirst();
    }

    if (arg_buffer_size > 0) {
      JIT_CHECK(arg_buffer_size % kStackAlign == 0, "unaligned");
      as.sub(asmjit::a64::sp, asmjit::a64::sp, arg_buffer_size);
    }

    NativeGeneratorFactory factory;
    NativeGenerator gen(nullptr, factory);
    gen.env_ = std::move(env);
    gen.lir_func_.reset(lir_func);
    gen.generateAssemblyBody(code);

    if (arg_buffer_size > 0) {
      as.add(asmjit::a64::sp, asmjit::a64::sp, arg_buffer_size);
    }

    for (auto riter = pushed_vecd_regs.rbegin();
         riter != pushed_vecd_regs.rend();
         ++riter) {
      as.ldr(
          asmjit::a64::d(*riter - VECD_REG_BASE),
          asmjit::a64::ptr_post(asmjit::a64::sp, 16));
    }

    for (auto riter = pushed_gp_regs.rbegin(); riter != pushed_gp_regs.rend();
         ++riter) {
      as.ldr(
          asmjit::a64::x(*riter), asmjit::a64::ptr_post(asmjit::a64::sp, 16));
    }

    as.mov(asmjit::a64::sp, arch::fp);
    as.ldp(arch::fp, arch::lr, asmjit::a64::ptr_post(asmjit::a64::sp, 16));
    as.ret(arch::lr);
#else
    NativeGeneratorFactory factory;
    NativeGenerator gen(nullptr, factory);
    CINDER_UNSUPPORTED
#endif

    as.finalize();

    AllocateResult result = code_allocator->addCode(&code);
    EXPECT_EQ(result.error, asmjit::kErrorOk);
    EXPECT_TRUE(code_allocator->contains(result.addr))
        << "Compiled function should exist within the CodeAllocator";
    Function* caller_owned_lir_func = gen.lir_func_.release();
    EXPECT_EQ(caller_owned_lir_func, lir_func);
    return result.addr;
  }

  void InitEnviron(Environ& env) {
    for (const auto& loc : ARGUMENT_REGS) {
      env.arg_locations.push_back(loc);
    }
  }

#if defined(CINDER_AARCH64)
  // Compile pre-allocated LIR (physical registers + stack slots) directly to
  // machine code, bypassing register allocation.  Used for tests that need
  // precise control over which registers and stack slots are used.
  void* CompilePreAllocated(Function* lir_func, int spill_size) {
    Environ env;
    InitEnviron(env);

    // Skip PostGenerationRewrite and LinearScanAllocator — the instructions
    // are already in post-alloc form with physical registers and stack slots.
    env.shadow_frames_and_spill_size = spill_size;
    env.changed_regs = {};

    PostRegAllocRewrite post_rewrite(lir_func, &env);
    post_rewrite.run();

    asmjit::CodeHolder code;
    CodeAllocator* code_allocator =
        cinderx::getModuleState()->code_allocator.get();
    code.init(code_allocator->asmJitEnvironment());

    arch::Builder as(&code);
    env.as = &as;

    // Prologue: save frame pointer and link register, set up frame.
    as.stp(arch::fp, arch::lr, asmjit::a64::ptr_pre(asmjit::a64::sp, -16));
    as.mov(arch::fp, asmjit::a64::sp);

    // Allocate stack space for spill slots.
    int allocate_stack = spill_size;
    if (allocate_stack % kStackAlign != 0) {
      allocate_stack += kStackAlign - (allocate_stack % kStackAlign);
    }
    as.sub(asmjit::a64::sp, asmjit::a64::sp, allocate_stack);

    NativeGeneratorFactory factory;
    NativeGenerator gen(nullptr, factory);
    gen.env_ = std::move(env);
    gen.lir_func_.reset(lir_func);
    gen.generateAssemblyBody(code);

    // Epilogue: restore stack and frame pointer, return.
    as.mov(asmjit::a64::sp, arch::fp);
    as.ldp(arch::fp, arch::lr, asmjit::a64::ptr_post(asmjit::a64::sp, 16));
    as.ret(arch::lr);

    as.finalize();

    AllocateResult result = code_allocator->addCode(&code);
    EXPECT_EQ(result.error, asmjit::kErrorOk);
    return result.addr;
  }
#endif

  void CheckCast(Function* lir_func) {
    auto func =
        (PyObject * (*)(PyObject*, PyTypeObject*)) SimpleCompile(lir_func);

    auto test_noerror = [&](PyObject* a_in, PyTypeObject* b_in) -> void {
      auto ret_test = func(a_in, b_in);
      ASSERT_EQ(PyErr_Occurred(), nullptr);
      auto ret_jitrt = rt::cast(a_in, b_in);
      ASSERT_EQ(PyErr_Occurred(), nullptr);
      ASSERT_EQ(ret_test, ret_jitrt);
    };

    auto test_error = [&](PyObject* a_in, PyTypeObject* b_in) -> void {
      auto ret_test = func(a_in, b_in);
      ASSERT_TRUE(PyErr_ExceptionMatches(PyExc_TypeError));
      PyErr_Clear();

      auto ret_jitrt = rt::cast(a_in, b_in);
      ASSERT_TRUE(PyErr_ExceptionMatches(PyExc_TypeError));
      PyErr_Clear();

      ASSERT_EQ(ret_test, ret_jitrt);
    };

    test_noerror(Py_False, &PyBool_Type);
    test_noerror(Py_False, &PyLong_Type);
    test_error(Py_False, &PyUnicode_Type);
  }
};

// This is a test harness for experimenting with backends
TEST_F(BackendTest, SimpleLoadAttr) {
  const char* src = R"(
class User:
  def __init__(self, user_id):
    self._user_id = user_id

def get_user_id(user):
    return user._user_id
)";
  Ref<PyObject> globals(MakeGlobals());
  ASSERT_NE(globals.get(), nullptr) << "Failed creating globals";

  auto locals = Ref<>::steal(PyDict_New());
  ASSERT_NE(locals.get(), nullptr) << "Failed creating locals";

  auto st = Ref<>::steal(PyRun_String(src, Py_file_input, globals, locals));
  ASSERT_NE(st.get(), nullptr) << "Failed executing code";

  // Borrowed from locals
  PyObject* get_user_id = PyDict_GetItemString(locals, "get_user_id");
  ASSERT_NE(get_user_id, nullptr) << "Couldn't get get_user_id function";

  // Borrowed from get_user_id
  // code holds the code object for the function
  // code->co_consts holds the constants referenced by LoadConst
  // code->co_names holds the names referenced by LoadAttr
  PyObject* code = PyFunction_GetCode(get_user_id);
  ASSERT_NE(code, nullptr) << "Couldn't get code for user_id";

  // At this point you could patch user_id->vectorcall with a pointer to
  // your generated code for get_user_id.
  //
  // The HIR should be:
  //
  // fun get_user_id {
  //   bb 0 {
  //     CheckVar a0
  //     t0 = LoadAttr a0 0
  //     CheckExc t0
  //     Incref t0
  //     Return t0
  //   }
  // }

  // Create a user object we can use to call our function
  PyObject* user_klass = PyDict_GetItemString(locals, "User");
  ASSERT_NE(user_klass, nullptr) << "Couldn't get class User";

  auto user_id = Ref<>::steal(PyLong_FromLong(12345));
  ASSERT_NE(user_id.get(), nullptr) << "Couldn't create user id";

  auto user = Ref<>::steal(
      PyObject_CallFunctionObjArgs(user_klass, user_id.get(), nullptr));
  ASSERT_NE(user.get(), nullptr) << "Couldn't create user";

  // Finally, call get_user_id
  auto result = Ref<>::steal(
      PyObject_CallFunctionObjArgs(get_user_id, user.get(), nullptr));
  ASSERT_NE(result.get(), nullptr) << "Failed getting user id";
  ASSERT_TRUE(PyLong_CheckExact(result)) << "Incorrect type returned";
  ASSERT_EQ(PyLong_AsLong(result), PyLong_AsLong(user_id))
      << "Incorrect user id returned";
}

TEST_F(BackendTest, LoadSpecial) {
#if PY_VERSION_HEX >= 0x030E0000
  const char* src = R"(
class Ctx:
  def __enter__(self):
    return 42
  def __exit__(self, *exc):
    return False
)";
  Ref<PyObject> globals(MakeGlobals());
  ASSERT_NE(globals.get(), nullptr) << "Failed creating globals";

  auto locals = Ref<>::steal(PyDict_New());
  ASSERT_NE(locals.get(), nullptr) << "Failed creating locals";

  auto st = Ref<>::steal(PyRun_String(src, Py_file_input, globals, locals));
  ASSERT_NE(st.get(), nullptr) << "Failed executing code";

  // Borrowed from locals
  PyObject* ctx_klass = PyDict_GetItemString(locals, "Ctx");
  ASSERT_NE(ctx_klass, nullptr) << "Couldn't get class Ctx";

  auto ctx = Ref<>::steal(PyObject_CallNoArgs(ctx_klass));
  ASSERT_NE(ctx.get(), nullptr) << "Couldn't create Ctx instance";

  LoadMethodResult enter = rt::loadSpecial(ctx, SPECIAL___ENTER__);
  ASSERT_EQ(PyErr_Occurred(), nullptr);
  ASSERT_NE(enter.callable, nullptr);
  // __enter__ is returned unbound with the instance as explicit receiver.
  ASSERT_EQ(enter.self_or_null, ctx.get());
  auto enter_callable = Ref<>::steal(enter.callable);
  auto enter_self = Ref<>::steal(enter.self_or_null);
  auto enter_result = Ref<>::steal(
      PyObject_CallFunctionObjArgs(enter_callable, enter_self.get(), nullptr));
  ASSERT_NE(enter_result.get(), nullptr) << "Failed calling __enter__";
  ASSERT_EQ(PyLong_AsLong(enter_result), 42);

  LoadMethodResult missing = rt::loadSpecial(Py_None, SPECIAL___ENTER__);
  ASSERT_EQ(missing.callable, nullptr);
  ASSERT_EQ(missing.self_or_null, nullptr);
  ASSERT_TRUE(PyErr_ExceptionMatches(PyExc_TypeError));
  PyErr_Clear();
#endif
}

#ifdef ENABLE_INTERPRETER_LOOP
// Call counts are maintained by the CinderX interpreter.
TEST_F(BackendTest, CallCountTest) {
  const char* src = R"(
def foo(x: int) -> int:
  return x + 1

for i in range(30):
  foo(i)
)";

  Ref<> foo = compileAndGet(src, "foo");
  ASSERT_TRUE(PyFunction_Check(foo));

  BorrowedRef<PyCodeObject> code =
      reinterpret_cast<PyFunctionObject*>(foo.get())->func_code;

  auto extra = codeExtra(code);
  ASSERT_NE(extra, nullptr) << "Failed to load code object extra data";
  uint64_t ncalls = Ci_code_extra_get_calls(extra);

  // TASK(T190615535): This is waiting on the 3.12 custom interpreter loop.
  // Once we have that in place, we can start incrementing call counts in 3.12.
  ASSERT_EQ(ncalls, 30);
}
#endif

TEST_F(BackendTest, ExplicitLIRSubKeepsRhsRegisterLiveAcrossOutputDefine) {
#if !defined(CINDER_X86_64)
  SKIP("x86_64-specific allocator/codegen repro");
#else
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();
  auto epilogue = lirfunc->allocateBasicBlock();

  constexpr PhyLocation kLhsReg = R10;
  constexpr std::array<PhyLocation, 13> kPressureRegs = {
      RCX, RDX, RBX, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15};

  std::vector<Instruction*> pressure;
  pressure.reserve(kPressureRegs.size());
  // Bind vregs to almost every GP register without emitting code so the
  // allocator has to make a real choice at the Sub instruction.
  for (PhyLocation reg : kPressureRegs) {
    pressure.push_back(bb->allocateInstr(
        Opcode::kBind,
        nullptr,
        OutVReg{Operand::k64bit},
        PhyReg{reg, Operand::k64bit}));
  }

  bb->allocateInstr(
      Opcode::kMove, nullptr, OutPhyReg{kLhsReg, Operand::k64bit}, Imm{7});
  auto rhs = bb->allocateInstr(
      Opcode::kMove, nullptr, OutVReg{Operand::k64bit}, Imm{3});
  auto sub = bb->allocateInstr(
      Opcode::kSub,
      nullptr,
      OutVReg{Operand::k64bit},
      PhyReg{kLhsReg, Operand::k64bit},
      VReg{rhs});
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc, Operand::k64bit},
      VReg{sub});
  bb->allocateInstr(Opcode::kReturn, nullptr);
  IncomingEdge epilogue_edge = bb->addSuccessor(epilogue);
  // Keep the bound registers live across the Sub by threading them into the
  // successor block. Without this, the pressure would end before the bug site.
  for (Instruction* live_out : pressure) {
    Instruction* phi = epilogue->allocateInstr(
        Opcode::kPhi, nullptr, OutVReg{Operand::k64bit});
    phi->addPhiInput(epilogue_edge, live_out);
  }

  auto func = reinterpret_cast<uint64_t (*)()>(SimpleCompile(lirfunc.get()));

  ASSERT_TRUE(sub->output()->isReg());
  ASSERT_TRUE(sub->getInput(1)->isReg());
  // Before the fix, both operands could land in RAX here, producing
  // `mov rax, r10; sub rax, rax` and returning 0 instead of 4.
  EXPECT_NE(
      sub->output()->getPhyRegister(), sub->getInput(1)->getPhyRegister());
  EXPECT_EQ(func(), 4);
#endif
}

// A Trunc keeps the low bits of its input, folds a constant input, and is a
// plain copy when it keeps the width.
TEST_F(BackendTest, TruncKeepsLowBits) {
  constexpr uint64_t kValue = 0x1234567890ABCDEF;

  auto test = [&](DataType narrow_type, bool constant = false) -> uint64_t {
    auto lirfunc = std::make_unique<Function>();
    auto bb = lirfunc->allocateBasicBlock();

    auto value =
        bb->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{kValue});
    auto narrow = constant
        ? bb->allocateInstr(
              Opcode::kTrunc, nullptr, OutVReg{narrow_type}, Imm{kValue})
        : bb->allocateInstr(
              Opcode::kTrunc, nullptr, OutVReg{narrow_type}, VReg{value});
    auto widened = bb->allocateInstr(
        Opcode::kZext, nullptr, OutVReg{DataType::k64bit}, VReg{narrow});
    bb->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{arch::reg_general_return_loc, DataType::k64bit},
        VReg{widened});
    bb->allocateInstr(Opcode::kReturn, nullptr);

    auto epilogue = lirfunc->allocateBasicBlock();
    bb->addSuccessor(epilogue);

    auto func = (uint64_t (*)())SimpleCompile(lirfunc.get());
    return func();
  };

  EXPECT_EQ(test(DataType::k8bit), 0xEF);
  EXPECT_EQ(test(DataType::k16bit), 0xCDEF);
  EXPECT_EQ(test(DataType::k32bit), 0x90ABCDEF);
  EXPECT_EQ(test(DataType::k64bit), kValue);
  EXPECT_EQ(test(DataType::k16bit, /*constant=*/true), 0xCDEF);
}

// A truncated value compares by its own bits, without being widened again
// first: the source's higher bits must not survive in its register.
TEST_F(BackendTest, TruncatedValueComparesByItsOwnBits) {
  auto test = [&](DataType narrow_type, uint64_t arg, uint64_t low) -> bool {
    auto lirfunc = std::make_unique<Function>();
    auto bb = lirfunc->allocateBasicBlock();

    auto value =
        bb->allocateInstr(Opcode::kLoadArg, nullptr, OutVReg{}, Imm{0});
    auto narrow = bb->allocateInstr(
        Opcode::kTrunc, nullptr, OutVReg{narrow_type}, VReg{value});
    auto expected = bb->allocateInstr(
        Opcode::kMove, nullptr, OutVReg{narrow_type}, Imm{low, narrow_type});
    auto equal = bb->allocateInstr(
        Opcode::kCompare,
        nullptr,
        Condition::kEqual,
        OutVReg{DataType::k8bit},
        VReg{narrow},
        VReg{expected});
    auto widened = bb->allocateInstr(
        Opcode::kZext, nullptr, OutVReg{DataType::k64bit}, VReg{equal});
    bb->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{arch::reg_general_return_loc, DataType::k64bit},
        VReg{widened});
    bb->allocateInstr(Opcode::kReturn, nullptr);

    auto epilogue = lirfunc->allocateBasicBlock();
    bb->addSuccessor(epilogue);

    auto func = (uint64_t (*)(uint64_t))SimpleCompile(lirfunc.get());
    return func(arg) != 0;
  };

  EXPECT_TRUE(test(DataType::k8bit, 300, 44));
  EXPECT_TRUE(test(DataType::k16bit, 0x12345, 0x2345));
  EXPECT_TRUE(test(DataType::k32bit, 0x100000007, 7));
}

// floating-point arithmetic test
TEST_F(BackendTest, FPArithmetic) {
  double a = 3.12;
  double b = 1.1616;

  auto test = [&](Opcode opcode) -> double {
    auto lirfunc = std::make_unique<Function>();
    auto bb = lirfunc->allocateBasicBlock();

    auto pa = bb->allocateInstr(
        Opcode::kMove, nullptr, OutVReg(), Imm(reinterpret_cast<uint64_t>(&a)));
    auto fa = bb->allocateInstr(
        Opcode::kLoad, nullptr, OutVReg(Operand::kDouble), Ind(pa));

    auto pb = bb->allocateInstr(
        Opcode::kMove, nullptr, OutVReg(), Imm(reinterpret_cast<uint64_t>(&b)));
    auto fb = bb->allocateInstr(
        Opcode::kLoad, nullptr, OutVReg(Operand::kDouble), Ind(pb));

    auto sum = bb->allocateInstr(
        opcode, nullptr, OutVReg(Operand::kDouble), VReg(fa), VReg(fb));
    bb->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{arch::reg_double_return_loc, Operand::kDouble},
        VReg(sum));
    bb->allocateInstr(Opcode::kReturn, nullptr);

    // need this because the register allocator assumes the basic blocks
    // end with Return should have one and only one successor.
    auto epilogue = lirfunc->allocateBasicBlock();
    bb->addSuccessor(epilogue);

    auto func = (double (*)())SimpleCompile(lirfunc.get());

    return func();
  };

  ASSERT_DOUBLE_EQ(test(Opcode::kFadd), a + b);
  ASSERT_DOUBLE_EQ(test(Opcode::kFsub), a - b);
  ASSERT_DOUBLE_EQ(test(Opcode::kFmul), a * b);
  ASSERT_DOUBLE_EQ(test(Opcode::kFdiv), a / b);
}

TEST_F(BackendTest, FPCompare) {
  double a = 3.12;
  double b = 1.1616;

  auto test = [&](Condition cond) -> double {
    auto lirfunc = std::make_unique<Function>();
    auto bb = lirfunc->allocateBasicBlock();

    auto pa = bb->allocateInstr(
        Opcode::kMove, nullptr, OutVReg(), Imm(reinterpret_cast<uint64_t>(&a)));
    auto fa = bb->allocateInstr(
        Opcode::kLoad, nullptr, OutVReg(Operand::kDouble), Ind(pa));

    auto pb = bb->allocateInstr(
        Opcode::kMove, nullptr, OutVReg(), Imm(reinterpret_cast<uint64_t>(&b)));
    auto fb = bb->allocateInstr(
        Opcode::kLoad, nullptr, OutVReg(Operand::kDouble), Ind(pb));

    auto compare = bb->allocateInstr(
        Opcode::kCompare, nullptr, cond, OutVReg(), VReg(fa), VReg(fb));
    bb->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{arch::reg_general_return_loc},
        VReg(compare));
    bb->allocateInstr(Opcode::kReturn, nullptr);

    // need this because the register allocator assumes the basic blocks
    // end with Return should have one and only one successor.
    auto epilogue = lirfunc->allocateBasicBlock();
    bb->addSuccessor(epilogue);

    auto func = (bool (*)())SimpleCompile(lirfunc.get());

    return func();
  };

  ASSERT_DOUBLE_EQ(test(Condition::kEqual), a == b);
  ASSERT_DOUBLE_EQ(test(Condition::kNotEqual), a != b);
  ASSERT_DOUBLE_EQ(test(Condition::kUnsignedGT), a > b);
  ASSERT_DOUBLE_EQ(test(Condition::kUnsignedLT), a < b);
  ASSERT_DOUBLE_EQ(test(Condition::kUnsignedGE), a >= b);
  ASSERT_DOUBLE_EQ(test(Condition::kUnsignedLE), a <= b);
}

namespace {
double rt_func(
    int a,
    int b,
    int c,
    int d,
    int e,
    double fa,
    double fb,
    double fc,
    double fd,
    double fe,
    double ff,
    double fg,
    double fh,
    double fi,
    int f,
    int g,
    int h,
    double fj) {
  return fj + a + b + c + d + e + fa * fb * fc * fd * fe * ff * fg * fh * fi +
      f + g + h;
}

template <typename Arg>
auto makeOperand(Arg arg) {
  if constexpr (std::is_same_v<int, Arg>) {
    return Imm{static_cast<uint64_t>(arg)};
  } else {
    return FPImm{arg};
  }
}

uint64_t collectVarArgs(uint64_t count, ...) {
  va_list args;
  va_start(args, count);
  uint64_t result = 0;
  for (uint64_t i = 0; i < count; i++) {
    result = result * 100 + va_arg(args, uint64_t);
  }
  va_end(args);
  return result;
}
} // namespace

TEST_F(BackendTest, ManyArguments) {
  auto args = std::make_tuple(
      1,
      2,
      3,
      4,
      5,
      1.1,
      2.2,
      3.3,
      4.4,
      5.5,
      6.6,
      7.7,
      8.8,
      9.9,
      6,
      7,
      8,
      10.1);

  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();

  Instruction* call = bb->allocateInstr(
      Opcode::kCall,
      nullptr,
      OutVReg(),
      Imm(reinterpret_cast<uint64_t>(rt_func)));

  ASSERT_NE(call, nullptr);
  Instruction& call_instr = *call;

  std::apply(
      [&call_instr](auto... args) {
        call_instr.addOperands(makeOperand(args)...);
      },
      args);

  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc},
      VReg(call));
  bb->allocateInstr(Opcode::kReturn, nullptr);

  // need this because the register allocator assumes the basic blocks
  // end with Return should have one and only one successor.
  auto epilogue = lirfunc->allocateBasicBlock();
  bb->addSuccessor(epilogue);

  // rt_func takes 8 integers and 10 doubles.  System V draws the two kinds
  // from separate register files -- 6 general-purpose and 8 vector -- so 2 of
  // each spill and the buffer holds 4.  Windows gives them one shared set of 4
  // positional slots, so everything from the fifth argument on spills, and the
  // buffer also has to cover the callee's shadow space.
  constexpr int kNumIntArgs = 8;
  constexpr int kNumFpArgs = 10;
  constexpr int kNumStackArgs = kOS == OS::kWindows
      ? (kNumIntArgs + kNumFpArgs) - static_cast<int>(ARGUMENT_REGS.size())
      : std::max<int>(0, kNumIntArgs - static_cast<int>(ARGUMENT_REGS.size())) +
          std::max<int>(
              0, kNumFpArgs - static_cast<int>(FP_ARGUMENT_REGS.size()));
  constexpr int kArgBufferSize =
      kShadowSpaceSize + kNumStackArgs * kPointerSize;
  auto func = (double (*)())SimpleCompile(lirfunc.get(), kArgBufferSize);

  double expected = std::apply(rt_func, args);
  double result = func();

  ASSERT_DOUBLE_EQ(result, expected);
}

TEST_F(BackendTest, CVarArgCallUsesNativeABI) {
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();

  auto result = bb->allocateInstr(
      Opcode::kCVarArgCall,
      nullptr,
      OutVReg{DataType::k64bit},
      Imm{reinterpret_cast<uint64_t>(collectVarArgs)},
      Imm{1, DataType::k64bit},
      Imm{3, DataType::k64bit},
      Imm{11, DataType::k64bit},
      Imm{22, DataType::k64bit},
      Imm{33, DataType::k64bit});
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc, DataType::k64bit},
      VReg{result});
  bb->allocateInstr(Opcode::kReturn, nullptr);

  auto epilogue = lirfunc->allocateBasicBlock();
  bb->addSuccessor(epilogue);

  auto func = reinterpret_cast<uint64_t (*)()>(SimpleCompile(lirfunc.get()));
  EXPECT_EQ(func(), 112233);
}

namespace {
static double add(double a, double b) {
  return a + b;
}
} // namespace

TEST_F(BackendTest, FPMultipleCalls) {
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();

  double a = 1.1;
  double b = 2.2;
  double c = 3.3;
  double d = 4.4;

  auto loadFP = [&](double* n) {
    auto m1 = bb->allocateInstr(
        Opcode::kMove, nullptr, OutVReg(), Imm(reinterpret_cast<uint64_t>(n)));
    auto m2 = bb->allocateInstr(
        Opcode::kLoad, nullptr, OutVReg(Operand::kDouble), Ind(m1));
    return m2;
  };

  auto la = loadFP(&a);
  auto lb = loadFP(&b);
  auto sum1 = bb->allocateInstr(
      Opcode::kCall,
      nullptr,
      OutVReg(Operand::kDouble),
      Imm(reinterpret_cast<uint64_t>(add)),
      VReg(la),
      VReg(lb));

  auto lc = loadFP(&c);
  auto ld = loadFP(&d);
  auto sum2 = bb->allocateInstr(
      Opcode::kCall,
      nullptr,
      OutVReg(Operand::kDouble),
      Imm(reinterpret_cast<uint64_t>(add)),
      VReg(lc),
      VReg(ld));

  auto sum = bb->allocateInstr(
      Opcode::kCall,
      nullptr,
      OutVReg(Operand::kDouble),
      Imm(reinterpret_cast<uint64_t>(add)),
      VReg(sum1),
      VReg(sum2));

  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_double_return_loc, Operand::kDouble},
      VReg(sum));
  bb->allocateInstr(Opcode::kReturn, nullptr);

  auto epilogue = lirfunc->allocateBasicBlock();
  bb->addSuccessor(epilogue);

  auto func = (double (*)())SimpleCompile(lirfunc.get());
  double result = func();

  ASSERT_DOUBLE_EQ(result, a + b + c + d);
}

TEST_F(BackendTest, MoveSequenceOptTest) {
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();

  bb->allocateInstr(
      Opcode::kStore, nullptr, OutStk(-16), PhyReg(arch::reg_scratch_0_loc));
  bb->allocateInstr(
      Opcode::kStore, nullptr, OutStk(-24), PhyReg(ARGUMENT_REGS[1].loc));
  bb->allocateInstr(
      lir::Opcode::kStore, nullptr, OutStk(-32), PhyReg(ARGUMENT_REGS[3].loc));

  auto call = bb->allocateInstr(
      Opcode::kCall,
      nullptr,
      Imm(0),
      lir::Stk(-16),
      lir::Stk(-24),
      lir::Stk(-32));
  std::vector<UseSite> last_uses{{call->id(), 3}};

  Environ env;
  PostRegAllocRewrite post_rewrite(lirfunc.get(), &env, std::move(last_uses));
  post_rewrite.run();

  /*
  BB %0
  [RBP - 16]:Object = Store RAX:Object
  [RBP - 24]:Object = Store RSI:Object
        RDI:Object = Move RAX:Object
        RSI:Object = Load [RBP - 24]:Object
        RDX:Object = Move RCX:Object
                     Call Object

  [RBP - 32] is deleted: lastUse with no later stack reads.
  RSI = Load [RBP - 24] is a self-reload (RSI spilled and loaded back to RSI).
  It is left intact because reg == out_reg skips the rewrite.
  */
  ASSERT_EQ(bb->getNumInstrs(), 6);
  auto& instrs = bb->instructions();

  auto iter = instrs.begin();

  auto* spill0 = (*(iter++)).get();
  auto* spill1 = (*(iter++)).get();
  auto* arg0 = (*(iter++)).get();
  auto* arg1 = (*(iter++)).get();
  auto* arg2 = (*(iter++)).get();
  auto* call_instr = (*(iter++)).get();

  ASSERT_EQ(spill0->opcode(), Opcode::kStore);
  ASSERT_EQ(spill1->opcode(), Opcode::kStore);
  ASSERT_EQ(arg0->opcode(), Opcode::kMove);
  ASSERT_EQ(arg0->getInput(0)->type(), Operand::kReg);
  ASSERT_EQ(arg1->opcode(), Opcode::kLoad);
  ASSERT_EQ(arg1->getInput(0)->type(), Operand::kStack);
  ASSERT_EQ(arg2->opcode(), Opcode::kMove);
  ASSERT_EQ(call_instr->opcode(), Opcode::kCall);
}

TEST_F(BackendTest, MoveSequenceOpt2Test) {
  // OptimizeMoveSequence should not set reg operands that are also output
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();

  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk(-16),
      PhyReg(arch::reg_general_return_loc));

  bb->allocateInstr(
      Opcode::kAdd,
      nullptr,
      OutPhyReg(arch::reg_general_return_loc),
      PhyReg(ARGUMENT_REGS[1].loc),
      lir::Stk(-16));

  Environ env;
  PostRegAllocRewrite post_rewrite(lirfunc.get(), &env);
  post_rewrite.run();

#if defined(CINDER_X86_64)
  /*
  BB %0
  [RBP - 16]:Object = Store RAX:Object
        RAX:Object = Add RSI:Object, [RBP - 16]:Object
  */
  ASSERT_EQ(bb->getNumInstrs(), 2);
  auto& instrs = bb->instructions();

  auto iter = instrs.begin();

  ASSERT_EQ((*(iter++))->opcode(), Opcode::kStore);
  ASSERT_EQ((*iter)->opcode(), Opcode::kAdd);
  ASSERT_EQ((*iter)->getInput(1)->type(), Operand::kStack);
#elif defined(CINDER_AARCH64)
  ASSERT_EQ(bb->getNumInstrs(), 3);
  auto& instrs = bb->instructions();

  auto iter = instrs.begin();

  ASSERT_EQ((*(iter++))->opcode(), Opcode::kStore);
  // The scratch reload folds back to the register the spill came from, so it
  // ends up a reg-to-reg Move rather than a Load.
  ASSERT_EQ((*(iter++))->opcode(), Opcode::kMove);
  ASSERT_EQ((*iter)->opcode(), Opcode::kAdd);
  ASSERT_EQ((*iter)->getInput(1)->type(), Operand::kReg);
  ASSERT_NE(
      (*iter)->getInput(1)->getPhyRegister(), arch::reg_general_return_loc);
#endif
}

TEST_F(BackendTest, LastUseOnRepeatedCallArgumentsRemovesSpill) {
  Function function;
  auto* block = function.allocateBasicBlock();
  block->allocateInstr(
      Opcode::kStore, nullptr, OutStk{-16}, PhyReg{ARGUMENT_REGS[3]});
  auto* call =
      block->allocateInstr(Opcode::kCall, nullptr, Imm{0}, Stk{-16}, Stk{-16});
  std::vector<UseSite> last_uses{{call->id(), 2}};
  Environ env;
  PostRegAllocRewrite(&function, &env, std::move(last_uses)).run();
  ASSERT_EQ(block->getNumInstrs(), 3);
  for (const auto& instr : block->instructions()) {
    EXPECT_FALSE(instr->isStore());
  }
}
TEST_F(BackendTest, LastUseSurvivesCVarArgMetadataRemoval) {
  Function function;
  auto* block = function.allocateBasicBlock();
  block->allocateInstr(
      Opcode::kStore, nullptr, OutStk{-16}, PhyReg{ARGUMENT_REGS[3]});
  auto* call = block->allocateInstr(
      Opcode::kCVarArgCall, nullptr, Imm{0}, Imm{1}, Stk{-16}, Stk{-16});
  std::vector<UseSite> last_uses{{call->id(), 3}};
  Environ env;
  PostRegAllocRewrite(&function, &env, std::move(last_uses)).run();
  size_t stores = 0;
  for (const auto& instr : block->instructions()) {
    if (!instr->isStore()) {
      continue;
    }
    ++stores;
    ASSERT_TRUE(instr->output()->isInd());
    const MemoryIndirect* address = instr->output()->getMemoryIndirect();
    EXPECT_EQ(
        address->getBaseRegOperand()->getPhyRegister(),
        arch::reg_stack_pointer_loc);
    EXPECT_EQ(address->getOffset(), 0);
  }
  EXPECT_EQ(stores, kOS == OS::kMacOS && kBuildArch == Arch::kAarch64 ? 1 : 0);
}

TEST_F(BackendTest, LastUseOnStackCallArgumentRemovesSpill) {
  Function function;
  auto* block = function.allocateBasicBlock();
  block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk{-16},
      PhyReg{arch::reg_scratch_deopt_loc});
  auto* call = block->allocateInstr(Opcode::kCall, nullptr, Imm{0});
  for (size_t i = 0; i < ARGUMENT_REGS.size(); ++i) {
    call->addOperands(Imm{42});
  }
  call->addOperands(Stk{-16});
  std::vector<UseSite> last_uses{{call->id(), call->getNumInputs() - 1}};
  Environ env;
  PostRegAllocRewrite(&function, &env, std::move(last_uses)).run();
  size_t stores = 0;
  for (const auto& instr : block->instructions()) {
    if (!instr->isStore()) {
      continue;
    }
    ++stores;
    ASSERT_TRUE(instr->output()->isInd());
    const MemoryIndirect* address = instr->output()->getMemoryIndirect();
    EXPECT_EQ(
        address->getBaseRegOperand()->getPhyRegister(),
        arch::reg_stack_pointer_loc);
    EXPECT_EQ(address->getOffset(), kShadowSpaceSize);
  }
  EXPECT_EQ(stores, 1);
}

#if defined(CINDER_X86_64)
TEST_F(BackendTest, LastUseFollowsDividendWithoutKillingDivisorSpill) {
  Function function;
  auto* block = function.allocateBasicBlock();
  block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk{-16, DataType::k8bit},
      PhyReg{ARGUMENT_REGS[2], DataType::k8bit});
  block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk{-24, DataType::k8bit},
      PhyReg{ARGUMENT_REGS[3], DataType::k8bit});
  auto* divide = block->allocateInstr(
      Opcode::kDiv,
      nullptr,
      OutPhyReg{AL, DataType::k8bit},
      Imm{0, DataType::k8bit},
      Stk{-16, DataType::k8bit},
      Stk{-24, DataType::k8bit});
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{ARGUMENT_REGS[0], DataType::k8bit},
      Stk{-24, DataType::k8bit});
  std::vector<UseSite> last_uses{{divide->id(), 1}};
  Environ env;
  PostRegAllocRewrite(&function, &env, std::move(last_uses)).run();
  EXPECT_TRUE(
      std::ranges::any_of(block->instructions(), [&](const auto& instr) {
        return instr->isStore() && instr->output()->isStack() &&
            instr->output()->getStackSlot().loc == -24;
      }));
}
#endif

TEST_F(BackendTest, MoveSequenceOptLeavesSelfReloadsIntact) {
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();
  auto epilogue = lirfunc->allocateBasicBlock();

  const PhyLocation kSharedSlot{-16, 64};
  const PhyLocation kReloadReg = ARGUMENT_REGS[0];
  constexpr uint64_t kExpected = 4;

  // Set up the previously failing case:
  //
  //   [RBP - 16] = Move RSI
  //          RSI = Move [RBP - 16]   ; writes RSI, does not consume cached RSI
  //          RAX = Move [RBP - 16]   ; later stack read still needs the spill
  //
  // A bad rewrite would turn the middle instruction into `RSI = Move RSI` and
  // then conclude the spill is dead. This test checks that we keep both the
  // spill store and the explicit self-reload in the block.
  // Make a deleted spill observable instead of reading arbitrary stack data.
  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk{kSharedSlot, Operand::k64bit},
      Imm{kExpected - kExpected, Operand::k64bit});
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReloadReg, Operand::k64bit},
      Imm{kExpected, Operand::k64bit});
  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk{kSharedSlot, Operand::k64bit},
      PhyReg{kReloadReg, Operand::k64bit});

  auto self_reload = bb->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{kReloadReg, Operand::k64bit},
      Stk{kSharedSlot, Operand::k64bit});
  std::vector<UseSite> last_uses{{self_reload->id(), 0}};
  bb->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc, Operand::k64bit},
      Stk{kSharedSlot, Operand::k64bit});
  bb->allocateInstr(Opcode::kReturn, nullptr);
  bb->addSuccessor(epilogue);

  Environ env;
  PostRegAllocRewrite(lirfunc.get(), &env, std::move(last_uses)).run();
  auto func = reinterpret_cast<uint64_t (*)()>(SimpleCompile(lirfunc.get()));

  bool saw_spill = false;
  bool saw_self_reload = false;
  for (auto& instr : bb->instructions()) {
    auto* out = instr->output();
    if (instr->getNumInputs() == 0) {
      continue;
    }
    auto* in = instr->getInput(0);
    if (out->isStack() && out->getStackSlot().loc == kSharedSlot.loc &&
        in->isReg() && in->getPhyRegister() == kReloadReg) {
      saw_spill = true;
    }
    if (out->isReg() && out->getPhyRegister() == kReloadReg && in->isStack() &&
        in->getStackSlot().loc == kSharedSlot.loc) {
      saw_self_reload = true;
    }
  }

  EXPECT_TRUE(saw_spill);
  EXPECT_TRUE(saw_self_reload);
  EXPECT_EQ(func(), kExpected);
}

TEST_F(BackendTest, CastTest) {
  // constants used to print out error
  static const char* errmsg = "expected '%s', got '%s'";

  auto lirfunc = std::make_unique<Function>();
  auto bb1 = lirfunc->allocateBasicBlock();
  auto bb2 = lirfunc->allocateBasicBlock();
  auto bb3 = lirfunc->allocateBasicBlock();
  auto bb4 = lirfunc->allocateBasicBlock();
  auto epilogue = lirfunc->allocateBasicBlock();

  // BB 1 : Py_TYPE(ob) == (tp)
  auto a = bb1->allocateInstr(Opcode::kLoadArg, nullptr, OutVReg(), Imm(0));
  auto b = bb1->allocateInstr(Opcode::kLoadArg, nullptr, OutVReg(), Imm(1));

  auto a_tp = bb1->allocateInstr(
      Opcode::kLoad, nullptr, OutVReg(), Ind(a, offsetof(PyObject, ob_type)));
  auto eq1 = bb1->allocateInstr(
      Opcode::kCompare,
      nullptr,
      Condition::kEqual,
      OutVReg(),
      VReg(a_tp),
      VReg(b));
  bb1->allocateInstr(Opcode::kCondBranch, nullptr, VReg(eq1));
  bb1->addSuccessor(bb3); // true
  bb1->addSuccessor(bb2); // false

  // BB2 : PyType_IsSubtype(Py_TYPE(ob), (tp))
  auto subtype = bb2->allocateInstr(
      Opcode::kCall,
      nullptr,
      OutVReg(),
      Imm(reinterpret_cast<uint64_t>(PyType_IsSubtype)),
      VReg(a_tp),
      VReg(b));
  bb2->allocateInstr(Opcode::kCondBranch, nullptr, VReg(subtype));
  bb2->addSuccessor(bb3); // true
  bb2->addSuccessor(bb4); // false

  // BB3 : return object
  bb3->allocateInstr(
      Opcode::kMove, nullptr, OutPhyReg{arch::reg_general_return_loc}, VReg(a));
  bb3->allocateInstr(Opcode::kReturn, nullptr);
  bb3->addSuccessor(epilogue);

  // BB4 : return null
  auto a_name = bb4->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutVReg(),
      Ind(a_tp, offsetof(PyTypeObject, tp_name)));
  auto b_name = bb4->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutVReg(),
      Ind(b, offsetof(PyTypeObject, tp_name)));
  bb4->allocateInstr(
      Opcode::kCVarArgCall,
      nullptr,
      Imm(reinterpret_cast<uint64_t>(PyErr_Format)),
      Imm(2),
      Imm(reinterpret_cast<uint64_t>(PyExc_TypeError)),
      Imm(reinterpret_cast<uint64_t>(errmsg)),
      VReg(b_name),
      VReg(a_name));
  auto nll = bb4->allocateInstr(Opcode::kMove, nullptr, OutVReg(), Imm(0));
  bb4->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc},
      VReg(nll));
  bb4->allocateInstr(Opcode::kReturn, nullptr);
  bb4->addSuccessor(epilogue);

  CheckCast(lirfunc.get());
}

#if CINDER_JIT_TSAN_ENABLED

TEST_F(BackendTest, TsanLoadStorePreservesBehaviorAndFlags) {
  // TSAN instrumentation must preserve the loaded value and comparison flags.
  constexpr uint64_t expected = 0x1122334455667788ULL;
  uint64_t src = expected;
  uint64_t dst = 0;

  auto lirfunc = std::make_unique<Function>();
  auto bb0 = lirfunc->allocateBasicBlock();
  auto bb_taken = lirfunc->allocateBasicBlock();
  auto bb_not_taken = lirfunc->allocateBasicBlock();
  auto epilogue = lirfunc->allocateBasicBlock();

  auto lhs = bb0->allocateInstr(Opcode::kMove, nullptr, OutVReg(), Imm{1});
  auto rhs = bb0->allocateInstr(Opcode::kMove, nullptr, OutVReg(), Imm{1});
  bb0->allocateInstr(Opcode::kCmp, nullptr, VReg(lhs), VReg(rhs));

  auto loaded = bb0->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutVReg(Operand::k64bit),
      MemImm{&src, Operand::k64bit});
  bb0->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{R10},
      Imm{reinterpret_cast<uint64_t>(&dst)});
  bb0->allocateInstr(
      Opcode::kStore, nullptr, OutInd{R10, 0, Operand::k64bit}, VReg{loaded});
  bb0->allocateInstr(
      Opcode::kBranchCC, nullptr, Condition::kZero, Lbl{bb_taken});
  bb0->addSuccessor(bb_taken);
  bb0->addSuccessor(bb_not_taken);

  bb_taken->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc},
      VReg{loaded});
  bb_taken->allocateInstr(Opcode::kReturn, nullptr);
  bb_taken->addSuccessor(epilogue);

  bb_not_taken->allocateInstr(
      Opcode::kMove, nullptr, OutPhyReg{arch::reg_general_return_loc}, Imm{0});
  bb_not_taken->allocateInstr(Opcode::kReturn, nullptr);
  bb_not_taken->addSuccessor(epilogue);

  auto func = reinterpret_cast<uint64_t (*)()>(SimpleCompile(lirfunc.get()));
  EXPECT_EQ(expected, func());
  EXPECT_EQ(expected, dst);
}

TEST_F(BackendTest, TsanRelaxedLoadStoreUsesAtomicAccesses) {
  // Pseudo-code:
  //   value = 0
  //   rdi = expected
  //   atomic_relaxed_store(&value, rdi)
  //   byte = atomic_relaxed_load(&byte_src)
  //   atomic_relaxed_store((uint8_t*)&byte_dst, byte)
  //   return atomic_relaxed_load(&value)
  //
  // Relaxed Load/Store TSAN helpers replace the memory access, so the original
  // mov must not run a second load/store.
  constexpr uint64_t expected = 0x8877665544332211ULL;
  uint64_t value = 0;
  uint8_t byte_src = 0x07;
  uint16_t byte_dst = 0xAA00;

  auto lirfunc = std::make_unique<Function>();
  auto bb0 = lirfunc->allocateBasicBlock();
  auto epilogue = lirfunc->allocateBasicBlock();

  // RDI is also TSAN's address argument; the store must still use its value.
  bb0->allocateInstr(Opcode::kMove, nullptr, OutPhyReg{RDI}, Imm{expected});
  bb0->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutMemImm{&value, Operand::k64bit},
      MemoryOrder::kRelaxed,
      PhyReg{RDI});

  auto byte = bb0->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutVReg(Operand::k8bit),
      MemoryOrder::kRelaxed,
      MemImm{&byte_src, Operand::k8bit});
  bb0->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutMemImm{&byte_dst, Operand::k8bit},
      MemoryOrder::kRelaxed,
      VReg(byte));

  auto word = bb0->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutVReg(Operand::k64bit),
      MemoryOrder::kRelaxed,
      MemImm{&value, Operand::k64bit});
  bb0->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc},
      VReg{word});
  bb0->allocateInstr(Opcode::kReturn, nullptr);
  bb0->addSuccessor(epilogue);

  auto func = reinterpret_cast<uint64_t (*)()>(SimpleCompile(lirfunc.get()));
  EXPECT_EQ(func(), expected);
  EXPECT_EQ(value, expected);
  EXPECT_EQ(byte_dst, 0xAA00 | 0x0007);
}

TEST_F(BackendTest, TsanIsStackMemoryDetection) {
  auto lirfunc = std::make_unique<Function>();
  auto bb = lirfunc->allocateBasicBlock();
  uint64_t val = 42;

  auto rsp_store =
      bb->allocateInstr(Opcode::kStore, nullptr, OutInd{RSP, 8}, Imm{1});
  EXPECT_TRUE(isStackMemory(rsp_store->output()));

  auto rbp_store =
      bb->allocateInstr(Opcode::kStore, nullptr, OutInd{RBP, -16}, Imm{1});
  EXPECT_FALSE(isStackMemory(rbp_store->output()));

  auto r10_store =
      bb->allocateInstr(Opcode::kStore, nullptr, OutInd{R10, 0}, Imm{1});
  EXPECT_FALSE(isStackMemory(r10_store->output()));

  auto mem_store = bb->allocateInstr(
      Opcode::kStore, nullptr, OutMemImm{&val, Operand::k64bit}, Imm{1});
  EXPECT_FALSE(isStackMemory(mem_store->output()));

  Instruction dummy(bb, Opcode::kNop, nullptr);
  Operand stack_op(&dummy);
  stack_op.setStackSlot(PhyLocation{-8, 64});
  EXPECT_TRUE(isStackMemory(&stack_op));

  EXPECT_FALSE(isStackMemory(nullptr));
}

TEST_F(BackendTest, TsanRspIndirectOperandsUseCorrectStackAddress) {
  constexpr uint64_t expected = 0x99AABBCCDDEEFF00ULL;

  auto lirfunc = std::make_unique<Function>();
  auto bb0 = lirfunc->allocateBasicBlock();
  auto epilogue = lirfunc->allocateBasicBlock();

  // Initialize slot to zero.
  bb0->allocateInstr(
      Opcode::kStore, nullptr, OutInd{RSP, 0, Operand::k64bit}, Imm{0});

  // TSAN normally replaces a relaxed store with a runtime call. Saving caller
  // state for that call moves RSP, so computing [RSP] afterward would target
  // the save area instead of this stack slot. This store must run directly.
  auto val = bb0->allocateInstr(
      Opcode::kMove, nullptr, OutVReg(Operand::k64bit), Imm{expected});
  bb0->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd{RSP, 0, Operand::k64bit},
      MemoryOrder::kRelaxed,
      VReg{val});

  // Read back with an ordinary load.
  auto loaded = bb0->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutVReg(Operand::k64bit),
      Ind{RSP, 0, Operand::k64bit});

  bb0->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc},
      VReg{loaded});
  bb0->allocateInstr(Opcode::kReturn, nullptr);
  bb0->addSuccessor(epilogue);

  auto func = reinterpret_cast<uint64_t (*)()>(SimpleCompile(lirfunc.get()));
  EXPECT_EQ(func(), expected);
}

#endif // CINDER_JIT_TSAN_ENABLED

TEST_F(BackendTest, SplitBasicBlockTest) {
  auto lirfunc = std::make_unique<Function>();
  auto bb1 = lirfunc->allocateBasicBlock();
  auto bb2 = lirfunc->allocateBasicBlock();
  auto bb3 = lirfunc->allocateBasicBlock();
  auto bb4 = lirfunc->allocateBasicBlock();
  auto epilogue = lirfunc->allocateBasicBlock();

  auto r1 = bb1->allocateInstr(Opcode::kLoadArg, nullptr, OutVReg(), Imm(0));
  bb1->allocateInstr(Opcode::kCondBranch, nullptr, VReg(r1));
  bb1->addSuccessor(bb2);
  bb1->addSuccessor(bb3);

  auto r2 =
      bb2->allocateInstr(Opcode::kAdd, nullptr, OutVReg(), VReg(r1), Imm(8));
  IncomingEdge bb2_edge = bb2->addSuccessor(bb4);

  auto r3 =
      bb3->allocateInstr(Opcode::kAdd, nullptr, OutVReg(), VReg(r1), Imm(8));
  auto r4 =
      bb3->allocateInstr(Opcode::kAdd, nullptr, OutVReg(), VReg(r3), Imm(8));
  IncomingEdge bb3_edge = bb3->addSuccessor(bb4);

  auto r5 = bb4->allocateInstr(Opcode::kPhi, nullptr, OutVReg());
  r5->addPhiInput(bb2_edge, r2);
  r5->addPhiInput(bb3_edge, r4);
  bb4->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc},
      VReg(r5));
  bb4->allocateInstr(Opcode::kReturn, nullptr);
  bb4->addSuccessor(epilogue);

  // split blocks and then test that function output is still correct
  auto bb_new = bb1->splitBefore(r1);
  bb_new->splitBefore(r1); // test that bb_new is valid
  bb2->splitBefore(r2); // test fixupPhis
  auto bb_nullptr = bb2->splitBefore(r3); // test instruction not in block
  ASSERT_EQ(bb_nullptr, nullptr);
  bb3->splitBefore(r4); // test split in middle of block

  auto func = (uint64_t (*)(int64_t))SimpleCompile(lirfunc.get());

  ASSERT_EQ(func(0), 16);
  ASSERT_EQ(func(1), 9);
}

// Widening 32 bits to 64 has to reach the upper half of the destination: Zext
// must clear it and Sext must fill it with the sign bit.  Neither lowers to the
// movzx/movsx that the narrower widths use, so both get their own codegen path.
TEST_F(BackendTest, Extend32BitsTo64Bits) {
  auto compile = [this](Opcode extend) {
    auto lirfunc = std::make_unique<Function>();
    auto bb = lirfunc->allocateBasicBlock();

    // Read only the lower half of the argument register, leaving the upper half
    // holding bits that the extension is responsible for overwriting.
    auto extended = bb->allocateInstr(
        extend,
        nullptr,
        OutVReg{Operand::k64bit},
        PhyReg{ARGUMENT_REGS[0], Operand::k32bit});
    bb->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{arch::reg_general_return_loc, Operand::k64bit},
        VReg{extended});
    bb->allocateInstr(Opcode::kReturn, nullptr);

    auto epilogue = lirfunc->allocateBasicBlock();
    bb->addSuccessor(epilogue);

    return reinterpret_cast<uint64_t (*)(uint64_t)>(
        SimpleCompile(lirfunc.get()));
  };

  auto zext = compile(Opcode::kZext);
  ASSERT_NE(zext, nullptr);
  EXPECT_EQ(zext(0xDEADBEEFCAFEBABEULL), 0x00000000CAFEBABEULL);
  EXPECT_EQ(zext(0xDEADBEEF0000002AULL), 0x000000000000002AULL);

  auto sext = compile(Opcode::kSext);
  ASSERT_NE(sext, nullptr);
  EXPECT_EQ(sext(0xDEADBEEFCAFEBABEULL), 0xFFFFFFFFCAFEBABEULL);
  EXPECT_EQ(sext(0xDEADBEEF0000002AULL), 0x000000000000002AULL);
}

TEST_F(BackendTest, StorePairWithZeroImmediate) {
  auto compile = [this](bool zero_first, bool zero_second) {
    auto lirfunc = std::make_unique<Function>();
    auto* bb = lirfunc->allocateBasicBlock();
    auto base = PhyReg{ARGUMENT_REGS[0], DataType::k64bit};
    auto val = PhyReg{ARGUMENT_REGS[1], DataType::k64bit};
    if (zero_first && zero_second) {
      bb->allocateInstr(
          Opcode::kStorePair, nullptr, Imm{0}, base, Imm{0}, Imm{0});
    } else if (zero_first) {
      bb->allocateInstr(Opcode::kStorePair, nullptr, Imm{0}, base, Imm{0}, val);
    } else if (zero_second) {
      bb->allocateInstr(Opcode::kStorePair, nullptr, Imm{0}, base, val, Imm{0});
    } else {
      bb->allocateInstr(Opcode::kStorePair, nullptr, Imm{0}, base, val, val);
    }
    bb->allocateInstr(Opcode::kReturn, nullptr);
    // The register allocator assumes a block ending in Return has exactly
    // one successor.
    auto epilogue = lirfunc->allocateBasicBlock();
    bb->addSuccessor(epilogue);
    return reinterpret_cast<void (*)(uint64_t*, uint64_t)>(
        SimpleCompile(lirfunc.get()));
  };

  constexpr uint64_t kSentinel = 0xDEADBEEFCAFEBABEULL;
  constexpr uint64_t kVal = 0x1234567890ABCDEFULL;

  {
    auto fn = compile(false, true);
    ASSERT_NE(fn, nullptr);
    uint64_t buf[2] = {kSentinel, kSentinel};
    fn(buf, kVal);
    EXPECT_EQ(buf[0], kVal) << "first half clobbered by second-half zero";
    EXPECT_EQ(buf[1], 0ULL) << "second-half zero not stored";
  }
  {
    auto fn = compile(true, false);
    ASSERT_NE(fn, nullptr);
    uint64_t buf[2] = {kSentinel, kSentinel};
    fn(buf, kVal);
    EXPECT_EQ(buf[0], 0ULL) << "first-half zero not stored";
    EXPECT_EQ(buf[1], kVal) << "second half clobbered by first-half zero";
  }
  {
    auto fn = compile(true, true);
    ASSERT_NE(fn, nullptr);
    uint64_t buf[2] = {kSentinel, kSentinel};
    fn(buf, kVal);
    EXPECT_EQ(buf[0], 0ULL) << "first-half zero not stored";
    EXPECT_EQ(buf[1], 0ULL) << "second-half zero not stored";
  }
}

// An out-of-range index is left to the runtime with the index as given, so the
// runtime's own error is the one raised.
TEST_F(BackendTest, CheckSequenceBoundsRaisesTheRuntimesError) {
  const char* src = R"(
class Seq(list):
    def __getitem__(self, i):
        raise LookupError(f"runtime saw {i}")

seq = Seq([1, 2, 3])
)";
  Ref<> seq = compileAndGet(src, "seq");
  ASSERT_NE(seq, nullptr);
  EXPECT_EQ(rt::checkSequenceBounds(seq, -3), 0);
  ASSERT_FALSE(PyErr_Occurred());

  EXPECT_EQ(rt::checkSequenceBounds(seq, -4), -1);
  PyObject *etyp, *eval, *etb;
  PyErr_Fetch(&etyp, &eval, &etb);
  auto typ = Ref<>::steal(etyp);
  auto val = Ref<>::steal(eval);
  auto tb = Ref<>::steal(etb);
  ASSERT_TRUE(PyErr_GivenExceptionMatches(typ, PyExc_LookupError));
  auto msg = Ref<>::steal(PyObject_Str(val));
  ASSERT_NE(msg, nullptr);
  EXPECT_STREQ(PyUnicode_AsUTF8(msg), "runtime saw -4");
}

#if defined(CINDER_AARCH64)
TEST_F(BackendTest, GetGpTranslatesZeroRegisters) {
  EXPECT_TRUE(autogen::AutoTranslator::getGp(DataType::k32bit, WZR).isZR());
  EXPECT_TRUE(autogen::AutoTranslator::getGp(DataType::k64bit, XZR).isZR());
}

// This test uses CompilePreAllocated to construct the exact instruction
// sequence the buggy register allocator would emit:
//   1. Store a 64-bit pointer in X19 and a 32-bit flag in X21
//   2. Swap X19↔X21 using X13 as temp with kObject-width moves
//   3. Return X21 (which should hold the original 64-bit pointer)
//
// With the fix (k64bit moves): the pointer is preserved in full.
// Without the fix (k32bit moves): upper 32 bits are zeroed.
TEST_F(BackendTest, RegSwapPreserves64BitPointers) {
  auto lirfunc = std::make_unique<Function>();
  auto bb1 = lirfunc->allocateBasicBlock();
  auto bb2 = lirfunc->allocateBasicBlock();

  // Use caller-saved registers that don't clash with argument registers
  // or the scratch register (X13). X9 and X10 are available.
  constexpr auto kReg_A = X9;
  constexpr auto kReg_B = X10;

  // BB1: Move arg0 (64-bit pointer) to X19, arg1 (32-bit flag) to X21.
  // Then perform a 3-register swap X19↔X21 using X13 (scratch) as temp,
  // emitting with kObject width — this is what the FIXED regalloc emits.
  // (The buggy version would use k32bit for the second edge, truncating.)
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReg_A, DataType::kObject},
      PhyReg{ARGUMENT_REGS[0], DataType::kObject});
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReg_B, DataType::k32bit},
      PhyReg{ARGUMENT_REGS[1], DataType::k32bit});

  // Swap X19↔X21 via X13, using k64bit (the fix) — preserves all 64 bits.
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_scratch_0_loc, DataType::kObject},
      PhyReg{kReg_A, DataType::kObject});
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReg_A, DataType::kObject},
      PhyReg{kReg_B, DataType::kObject});
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReg_B, DataType::kObject},
      PhyReg{arch::reg_scratch_0_loc, DataType::kObject});

  bb1->allocateInstr(Opcode::kBranch, nullptr, Lbl{bb2});
  bb1->addSuccessor(bb2);

  // BB2: Return X21 (should hold the original 64-bit pointer from X19).
  bb2->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc, DataType::kObject},
      PhyReg{kReg_B, DataType::kObject});

  auto func = (uint64_t (*)(uint64_t, uint64_t))CompilePreAllocated(
      lirfunc.release(), 16);
  ASSERT_NE(func, nullptr);

  // The pointer has non-zero upper 32 bits.
  // If the swap truncated it, upper bits would be zero.
  constexpr uint64_t kPtr = 0xDEADBEEFCAFEBABEULL;
  constexpr uint64_t kFlag = 42;
  uint64_t result = func(kPtr, kFlag);
  EXPECT_EQ(result, kPtr) << "Register swap truncated 64-bit pointer: got 0x"
                          << std::hex << result << ", expected 0x" << kPtr;

  // Also verify the upper 32 bits survived.
  EXPECT_EQ(result & 0xFFFFFFFF00000000ULL, 0xDEADBEEF00000000ULL)
      << "Upper 32 bits of pointer destroyed during swap: got 0x" << std::hex
      << result;
}

// Negative test: verify that k32bit swap moves DO truncate 64-bit values.
// This confirms the bug pattern — if this test ever passes, the k32bit
// codegen changed and the fix in rewriteLIREmitCopies may need revisiting.
TEST_F(BackendTest, RegSwapK32bitTruncates64BitValues) {
  auto lirfunc = std::make_unique<Function>();
  auto bb1 = lirfunc->allocateBasicBlock();
  auto bb2 = lirfunc->allocateBasicBlock();

  constexpr auto kReg_A = X9;
  constexpr auto kReg_B = X10;

  // Same setup as RegSwapPreserves64BitPointers, but swap uses k32bit
  // (the buggy data type that the unfixed regalloc would emit).
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReg_A, DataType::kObject},
      PhyReg{ARGUMENT_REGS[0], DataType::kObject});
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReg_B, DataType::k32bit},
      PhyReg{ARGUMENT_REGS[1], DataType::k32bit});

  // Swap using k32bit — this SHOULD truncate the 64-bit pointer.
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_scratch_0_loc, DataType::k32bit},
      PhyReg{kReg_A, DataType::k32bit});
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReg_A, DataType::k32bit},
      PhyReg{kReg_B, DataType::k32bit});
  bb1->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kReg_B, DataType::k32bit},
      PhyReg{arch::reg_scratch_0_loc, DataType::k32bit});

  bb1->allocateInstr(Opcode::kBranch, nullptr, Lbl{bb2});
  bb1->addSuccessor(bb2);

  bb2->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{arch::reg_general_return_loc, DataType::kObject},
      PhyReg{kReg_B, DataType::kObject});

  auto func = (uint64_t (*)(uint64_t, uint64_t))CompilePreAllocated(
      lirfunc.release(), 16);
  ASSERT_NE(func, nullptr);

  constexpr uint64_t kPtr = 0xDEADBEEFCAFEBABEULL;
  uint64_t result = func(kPtr, 42);

  // The k32bit swap SHOULD truncate — upper 32 bits should be zero.
  // This confirms the bug pattern exists in the codegen layer.
  EXPECT_NE(result, kPtr)
      << "k32bit swap should NOT preserve full 64-bit value";
  EXPECT_EQ(result & 0xFFFFFFFF00000000ULL, 0ULL)
      << "k32bit swap should zero upper 32 bits, got 0x" << std::hex << result;
}

// pairAdjacentMemoryOps must not merge two moves whose offset is out of
// stp/ldp range when either register is a scratch: the merged form has to
// materialize its address in that same scratch, and for a store that would
// overwrite the value before it is written out. PostRegAllocRewrite lowers
// memory inputs by loading them into x13/x14, so this shape is routine.
TEST_F(BackendTest, PeepholeSkipsScratchPairWhenOffsetOutOfRange) {
  auto build = [](PhyLocation reg0, PhyLocation reg1, int32_t lo) {
    auto func = std::make_unique<Function>();
    auto* bb = func->allocateBasicBlock();
    bb->allocateInstr(
        Opcode::kStore,
        nullptr,
        OutStk{PhyLocation(lo, 64), DataType::k64bit},
        PhyReg{reg0, DataType::k64bit});
    bb->allocateInstr(
        Opcode::kStore,
        nullptr,
        OutStk{PhyLocation(lo + 8, 64), DataType::k64bit},
        PhyReg{reg1, DataType::k64bit});
    runPostRegAllocPeephole(func.get());
    int pairs = 0;
    for (auto& instr : bb->instructions()) {
      pairs += instr->isStorePair() ? 1 : 0;
    }
    return pairs;
  };

  // Out of range and holding a scratch register: must be left unmerged.
  EXPECT_EQ(build(arch::reg_scratch_0_loc, X5, -520), 0);
  EXPECT_EQ(build(X4, arch::reg_scratch_1_loc, -520), 0);
  // Out of range but no scratch involved: still merged, off a scratch base.
  EXPECT_EQ(build(X4, X5, -520), 1);
  // In range: encodes directly, so scratch registers are harmless.
  EXPECT_EQ(build(arch::reg_scratch_0_loc, arch::reg_scratch_1_loc, -24), 1);
}

// A pair whose offset is out of stp/ldp range is still issued as a single
// instruction, with its address materialized in the scratch register once.
// Resolving each half separately used to recompute the address into that same
// scratch, so the second computation destroyed the first half's register.
TEST_F(BackendTest, OutOfRangePairMergesOffScratchBase) {
  constexpr uint64_t kLow = 0x1111111111111111ULL;
  constexpr uint64_t kHigh = 0x2222222222222222ULL;
  for (int32_t lo : {-24, -520}) {
    for (int word = 0; word < 2; ++word) {
      auto func = std::make_unique<Function>();
      auto* bb = func->allocateBasicBlock();
      // Hand-built pairs: a Move-based seed would be store-to-load forwarded
      // by PostRegAllocRewrite and the memory traffic would vanish.
      bb->allocateInstr(
          Opcode::kStorePair,
          nullptr,
          Imm{static_cast<uint64_t>(static_cast<int64_t>(lo))},
          PhyReg{arch::reg_frame_pointer_loc, DataType::k64bit},
          PhyReg{ARGUMENT_REGS[0], DataType::k64bit},
          PhyReg{ARGUMENT_REGS[1], DataType::k64bit});
      bb->allocateInstr(
          Opcode::kLoadPair,
          nullptr,
          OutPhyReg{X4, DataType::k64bit},
          Imm{static_cast<uint64_t>(static_cast<int64_t>(lo))},
          PhyReg{arch::reg_frame_pointer_loc, DataType::k64bit},
          PhyReg{X5, DataType::k64bit});
      bb->allocateInstr(
          Opcode::kMove,
          nullptr,
          OutPhyReg{arch::reg_general_return_loc, DataType::k64bit},
          PhyReg{word == 0 ? X4 : X5, DataType::k64bit});

      auto fn = (uint64_t (*)(uint64_t, uint64_t))CompilePreAllocated(
          func.release(), 1024);
      ASSERT_NE(fn, nullptr);
      EXPECT_EQ(fn(kLow, kHigh), word == 0 ? kLow : kHigh)
          << "slot " << lo << " word " << word;
    }
  }
}

// PostRegAllocRewrite lowers an instruction's memory operands by loading each
// into a scratch register, so the first operand's value sits in x13 while the
// second operand's address is being computed. Materializing that address in
// the shared scratch destroyed the first value; the address now goes in the
// destination register instead.
TEST_F(BackendTest, FarStackOperandsDoNotClobberEachOther) {
  for (int32_t lo : {-24, -520}) {
    auto func = std::make_unique<Function>();
    auto* bb = func->allocateBasicBlock();
    // Seed the slots with a hand-built StorePair: a Move-based seed would be
    // store-to-load forwarded by PostRegAllocRewrite and the loads under test
    // would never be emitted.
    bb->allocateInstr(
        Opcode::kStorePair,
        nullptr,
        Imm{static_cast<uint64_t>(static_cast<int64_t>(lo))},
        PhyReg{arch::reg_frame_pointer_loc, DataType::k64bit},
        PhyReg{ARGUMENT_REGS[0], DataType::k64bit},
        PhyReg{ARGUMENT_REGS[1], DataType::k64bit});
    bb->allocateInstr(
        Opcode::kAdd,
        nullptr,
        OutPhyReg{arch::reg_general_return_loc, DataType::k64bit},
        Stk{PhyLocation(lo, 64), DataType::k64bit},
        Stk{PhyLocation(lo + 8, 64), DataType::k64bit});

    auto fn = (uint64_t (*)(uint64_t, uint64_t))CompilePreAllocated(
        func.release(), 1024);
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn(3, 4), 7u) << "adding slots " << lo << " and " << (lo + 8);
  }
}

// The same collision on the store side: the value being written must not be
// evicted by the address computation.
TEST_F(BackendTest, FarStackStoreDoesNotClobberItsValue) {
  for (int32_t slot : {-24, -520}) {
    auto func = std::make_unique<Function>();
    auto* bb = func->allocateBasicBlock();
    bb->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{arch::reg_scratch_0_loc, DataType::k64bit},
        PhyReg{ARGUMENT_REGS[0], DataType::k64bit});
    bb->allocateInstr(
        Opcode::kStore,
        nullptr,
        OutStk{PhyLocation(slot, 64), DataType::k64bit},
        PhyReg{arch::reg_scratch_0_loc, DataType::k64bit});
    bb->allocateInstr(
        Opcode::kLoad,
        nullptr,
        OutPhyReg{arch::reg_general_return_loc, DataType::k64bit},
        Stk{PhyLocation(slot, 64), DataType::k64bit});

    auto fn = (uint64_t (*)(uint64_t, uint64_t))CompilePreAllocated(
        func.release(), 1024);
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn(0x1234567890abcdefULL, 0), 0x1234567890abcdefULL)
        << "storing x13 to slot " << slot;
  }
}

#endif // CINDER_AARCH64

} // namespace cinderx::jit::codegen
