// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/builder.h"

#include "ceval.h"

#include "cinderx/Jit/jit_rt.h"
#include "cinderx/python_runtime.h"

extern "C" {

#include "internal/pycore_intrinsics.h"
#include "internal/pycore_pyerrors.h"
#include "internal/pycore_runtime.h"

} // extern "C"

#include "cinderx/Common/code.h"
#include "cinderx/Common/containers.h"
#include "cinderx/Common/func.h"
#include "cinderx/Common/long.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Interpreter/cinder_opcode.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/hir/annotation_index.h"
#include "cinderx/Jit/hir/ssa.h"
#include "cinderx/Jit/hir/type.h"
#include "cinderx/Jit/profile.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/StaticPython/checked_dict.h"
#include "cinderx/StaticPython/checked_list.h"
#include "cinderx/StaticPython/classloader.h"
#include "cinderx/StaticPython/static_array.h"
#include "cinderx/StaticPython/strictmoduleobject.h"
#include "cinderx/StaticPython/typed_method_def.h"
#include "cinderx/module_state.h"

#include <algorithm>
#include <deque>
#include <memory>
#include <optional>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

// Variant of JIT_THROW() that will log the name of the code object and the
// current offset.
#define BUILDER_THROW(MSG, ...)  \
  JIT_THROW(                     \
      MSG " in {} at offset {}", \
      ##__VA_ARGS__,             \
      preloader_.fullname(),     \
      bc_instr.opcodeOffset())

namespace cinderx::jit::hir {

namespace {

void rotateStackTop(OperandStack& stack, int count) {
  if (count < 2) {
    return;
  }

  JIT_THROW_IF(
      stack.size() < count,
      "Rotate requires {} values, operand stack only has {}",
      count,
      stack.size());

  std::rotate(stack.end() - count, stack.end() - 1, stack.end());
}

// Check that an opcode is one we know how to translate into HIR.
bool isSupportedOpcode(int opcode) {
  switch (opcode) {
    case BEFORE_ASYNC_WITH:
    case BEFORE_WITH:
    case BINARY_ADD:
    case BINARY_AND:
    case BINARY_FLOOR_DIVIDE:
    case BINARY_LSHIFT:
    case BINARY_MATRIX_MULTIPLY:
    case BINARY_MODULO:
    case BINARY_MULTIPLY:
    case BINARY_OP:
    case BINARY_OR:
    case BINARY_POWER:
    case BINARY_RSHIFT:
    case BINARY_SLICE:
    case BINARY_SUBSCR:
    case BINARY_SUBTRACT:
    case BINARY_TRUE_DIVIDE:
    case BINARY_XOR:
    case BUILD_CHECKED_LIST:
    case BUILD_CHECKED_MAP:
    case BUILD_CONST_KEY_MAP:
    case BUILD_LIST:
    case BUILD_MAP:
    case BUILD_SET:
    case BUILD_SLICE:
    case BUILD_STRING:
    case BUILD_INTERPOLATION:
    case BUILD_TEMPLATE:
    case BUILD_TUPLE:
    case CONVERT_VALUE:
    case CALL:
    case CALL_FUNCTION:
    case CALL_FUNCTION_EX:
    case CALL_FUNCTION_KW:
    case CALL_INTRINSIC_1:
    case CALL_INTRINSIC_2:
    case CALL_KW:
    case CALL_METHOD:
    case CAST:
    case CHECK_EG_MATCH:
    case CHECK_EXC_MATCH:
    case CLEANUP_THROW:
    case COMPARE_OP:
    case CONVERT_PRIMITIVE:
    case CONTAINS_OP:
    case COPY:
    case COPY_DICT_WITHOUT_KEYS:
    case COPY_FREE_VARS:
#if PY_VERSION_HEX < 0x03100000
    // 3.16 (gh-145855) removed DELETE_ATTR in favor of PUSH_NULL; STORE_ATTR.
    case DELETE_ATTR:
#endif
    case DELETE_FAST:
    case DELETE_SUBSCR:
    case DICT_MERGE:
    case DICT_UPDATE:
    case DUP_TOP:
    case DUP_TOP_TWO:
    case EAGER_IMPORT_NAME:
    case END_ASYNC_FOR:
    case END_FOR:
    case END_SEND:
    case EXTENDED_ARG:
    case FAST_LEN:
    case FORMAT_SIMPLE:
#if PY_VERSION_HEX < 0x03100000
    case FORMAT_VALUE:
#endif
    case FORMAT_WITH_SPEC:
    case FOR_ITER:
    case GEN_START:
    case GET_AITER:
    case GET_ANEXT:
    case GET_AWAITABLE:
    case GET_ITER:
    case GET_LEN:
    case GET_YIELD_FROM_ITER:
#if PY_VERSION_HEX >= 0x030E0000 || ENABLE_LAZY_IMPORTS
    case IMPORT_FROM:
      // LIR generation for IMPORT_FROM depends on access to _PyEval_ImportFrom
      // (added in 3.14) or the_PyImport_ImportFrom function that's only added
      // by Lazy Imports.
#endif
    case IMPORT_NAME:
    case INPLACE_ADD:
    case INPLACE_AND:
    case INPLACE_FLOOR_DIVIDE:
    case INPLACE_LSHIFT:
    case INPLACE_MATRIX_MULTIPLY:
    case INPLACE_MODULO:
    case INPLACE_MULTIPLY:
    case INPLACE_OR:
    case INPLACE_POWER:
    case INPLACE_RSHIFT:
    case INPLACE_SUBTRACT:
    case INPLACE_TRUE_DIVIDE:
    case INPLACE_XOR:
    case INVOKE_FUNCTION:
    case INVOKE_METHOD:
    case INVOKE_NATIVE:
    case IS_OP:
    case JUMP_ABSOLUTE:
    case JUMP_BACKWARD:
    case JUMP_BACKWARD_NO_INTERRUPT:
    case JUMP_FORWARD:
    case JUMP_IF_FALSE_OR_POP:
    case JUMP_IF_NONZERO_OR_POP:
    case JUMP_IF_NOT_EXC_MATCH:
    case JUMP_IF_TRUE_OR_POP:
    case JUMP_IF_ZERO_OR_POP:
    case KW_NAMES:
    case LIST_APPEND:
    case LIST_EXTEND:
    case LIST_TO_TUPLE:
    case LOAD_ASSERTION_ERROR:
    case LOAD_ATTR:
    case LOAD_ATTR_SUPER:
    case LOAD_BUILD_CLASS:
    case LOAD_CLOSURE:
    case LOAD_COMMON_CONSTANT:
    case LOAD_CONST:
    case LOAD_DEREF:
    case LOAD_FAST:
    case LOAD_FAST_AND_CLEAR:
    case LOAD_FAST_BORROW:
    case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
    case LOAD_FAST_LOAD_FAST:
    case LOAD_FAST_CHECK:
    case LOAD_FIELD:
    case LOAD_GLOBAL:
    case LOAD_ITERABLE_ARG:
    case LOAD_MAPPING_ARG:
    case LOAD_LOCAL:
    case LOAD_METHOD:
    case LOAD_METHOD_STATIC:
    case LOAD_METHOD_SUPER:
    case LOAD_SMALL_INT:
    case LOAD_SPECIAL:
    case LOAD_SUPER_ATTR:
    case LOAD_TYPE:
    case MAKE_CELL:
    case MAKE_FUNCTION:
    case MAP_ADD:
    case MATCH_CLASS:
    case MATCH_KEYS:
    case MATCH_MAPPING:
    case MATCH_SEQUENCE:
    case NOP:
    case NOT_TAKEN:
    case POP_BLOCK:
    case POP_EXCEPT:
    case POP_ITER:
    case POP_JUMP_IF_FALSE:
    case POP_JUMP_IF_NONE:
    case POP_JUMP_IF_NONZERO:
    case POP_JUMP_IF_NOT_NONE:
    case POP_JUMP_IF_TRUE:
    case POP_JUMP_IF_ZERO:
    case POP_TOP:
    case PRIMITIVE_BINARY_OP:
    case PRIMITIVE_BOX:
    case PRIMITIVE_COMPARE_OP:
    case PRIMITIVE_LOAD_CONST:
    case PRIMITIVE_UNARY_OP:
    case PRIMITIVE_UNBOX:
    case PUSH_EXC_INFO:
    case PUSH_NULL:
    case RAISE_VARARGS:
    case REFINE_TYPE:
    case RERAISE:
    case RESUME:
    case RETURN_CONST:
    case RETURN_GENERATOR:
    case RETURN_PRIMITIVE:
    case RETURN_VALUE:
    case ROT_FOUR:
    case ROT_N:
    case ROT_THREE:
    case ROT_TWO:
    case SEND:
    case SEQUENCE_GET:
    case SEQUENCE_SET:
    case SET_ADD:
    case SET_FUNCTION_ATTRIBUTE:
    case SET_UPDATE:
    case SETUP_ASYNC_WITH:
    case SETUP_FINALLY:
    case SETUP_WITH:
    case STORE_ATTR:
    case STORE_DEREF:
    case STORE_FAST:
    case STORE_FAST_LOAD_FAST:
    case STORE_FAST_STORE_FAST:
    case STORE_FIELD:
    case STORE_GLOBAL:
    case STORE_LOCAL:
    case STORE_SLICE:
    case STORE_SUBSCR:
    case SWAP:
    case TO_BOOL:
    case TP_ALLOC:
    case UNARY_INVERT:
    case UNARY_NEGATIVE:
    case UNARY_NOT:
    case UNARY_POSITIVE:
    case UNPACK_EX:
    case UNPACK_SEQUENCE:
    case WITH_EXCEPT_START:
    case YIELD_FROM:
    case YIELD_VALUE:
      return true;
    default:
      break;
  }
  return false;
}

// Check that a symbol/name is one that the JIT has banned.
bool isBannedName(std::string_view name) {
  return name == "locals";
}

// Builtins that read the calling frame's namespaces unless passed explicit
// globals and locals.  Calls to these are checked by CheckBannedCalls, which
// only runs on the top-level function, so inlined callees ban them by name.
bool isBannedInlineName(std::string_view name) {
  return name == "eval" || name == "exec";
}

// Builtins that read the calling frame's locals when called without arguments.
// JIT frames don't keep the frame's locals up to date, so these would see an
// empty namespace.  Called with an argument they're ordinary builtins.
bool isBannedZeroArgCallName(std::string_view name) {
  return name == "dir" || name == "vars";
}

// Whether a LOAD_GLOBAL, or an IMPORT_FROM of a preloaded import, should pin
// the value it saw at compile time with a GuardIs.
//
// Pinning is what lets the rest of the compiler treat the global as a constant,
// which is the enabling step for inlining and devirtualization.  It costs a
// deopt every time the name is rebound, so it only pays off for values that are
// rebound approximately never: functions, classes and modules.
//
// Mutable data globals are the opposite.  Pinning a bool flag or an int counter
// buys no optimization, and module-level flags toggled by context managers are
// a common enough Python idiom that the deopts dominate.
// A staticmethod wrapping a C function is pinned for the same reason a C
// function is: it is rebound approximately never, and pinning lets the
// rest of the compiler treat it as the wrapped function. Other
// staticmethods are not pinned: nothing downstream specializes them, so
// pinning would only buy a deopt on rebinding.
static bool isStaticMethodWrappingCFunction(BorrowedRef<> value) {
  if (Py_TYPE(value) != &PyStaticMethod_Type) {
    return false;
  }
  PyObject* wrapped = Ci_PyStaticMethod_GetFunc(value);
  return wrapped != nullptr && Py_TYPE(wrapped) == &PyCFunction_Type;
}

static bool shouldPinGlobalValue(BorrowedRef<> value) {
  return PyFunction_Check(value) || PyCFunction_Check(value) ||
      PyType_Check(value) || PyModule_Check(value) ||
      Ci_StrictModule_Check(value) || isStaticMethodWrappingCFunction(value);
}

// Load the iterator object for a FOR_ITER-like instruction.
Register* forIterTop(FrameState& frame) {
  if constexpr (PY_VERSION_HEX >= 0x030F0000) {
    return frame.stack.top(1);
  }
  return frame.stack.top();
}

} // namespace

Register* HIRBuilder::allocateTemp() {
  return env_->allocateRegister();
}

Register* BlockCanonicalizer::getOrAllocateCanonicalStack(std::size_t idx) {
  while (idx >= canonical_stack_.size()) {
    canonical_stack_.emplace_back(env_->allocateRegister());
  }
  return canonical_stack_[idx];
}

void HIRBuilder::allocateLocalsplus(Environment* env, FrameState& state) {
  int nlocalsplus = numLocalsplus(code_);
  state.localsplus.clear();
  state.localsplus.reserve(nlocalsplus);
  for (int i = 0; i < nlocalsplus; ++i) {
    state.localsplus.emplace_back(env->allocateRegister());
  }

  state.nlocals = numLocals(code_);
}

// Holds the current state of translation for a given basic block
struct HIRBuilder::TranslationContext {
  TranslationContext(BasicBlock* b, const FrameState& fs)
      : block(b), frame(fs) {}

  template <typename T, typename... Args>
  T* emit(Args&&... args) {
    auto instr = block->appendWithOff<T>(
        frame.instrOffset(), std::forward<Args>(args)...);
    return instr;
  }

  template <typename T, typename... Args>
  T* emitChecked(Args&&... args) {
    auto instr = emit<T>(std::forward<Args>(args)...);
    auto out = instr->output();
    emit<CheckExc>(out, out, frame);
    return instr;
  }

  template <typename T, typename... Args>
  T* emitVariadic(Environment& env, std::size_t num_operands, Args&&... args) {
    Register* out = env.allocateRegister();
    auto call = emit<T>(num_operands, out, std::forward<Args>(args)...);
    for (auto i = num_operands; i > 0; i--) {
      Register* operand = frame.stack.pop();
      call->setOperand(i - 1, operand);
    }
    call->setFrameState(frame);
    frame.stack.push(out);
    return call;
  }

  void emitSnapshot() {
    emit<Snapshot>(frame);
  }

  BasicBlock* block{nullptr};
  FrameState frame;
};

bool HIRBuilder::canUseSpecializedOpcode(
    const TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) const {
  return getConfig().specialized_opcodes &&
      (profile_ == nullptr ||
       !profile_->isDeopted({tc.frame.code, bc_instr.baseOffset()}));
}

void HIRBuilder::emitSpecializedOpcodeGuard(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    Register* operand,
    Type type) {
  auto* guard = tc.emit<GuardType>(operand, type, operand, tc.frame);
  guard->setProfileCause(bc_instr.baseOffset());
}

void HIRBuilder::emitRecompileCheck(CFG& cfg, TranslationContext& tc) {
  Register* counter = allocateTemp();
  tc.emit<LoadRecompileCounterAddr>(counter);
  Register* count = allocateTemp();
  tc.emit<LoadField>(count, counter, "recompile_counter", 0, TCUInt64);
  Register* one = allocateTemp();
  tc.emit<LoadConst>(one, Type::fromCUInt(1, TCUInt64));
  Register* next = allocateTemp();
  tc.emit<IntBinaryOp>(next, BinaryOpKind::kAdd, count, one);
  Register* threshold = allocateTemp();
  tc.emit<LoadConst>(
      threshold, Type::fromCUInt(recompile_threshold_, TCUInt64));
  Register* reached = allocateTemp();
  tc.emit<PrimitiveCompare>(
      reached, PrimitiveCompareOp::kGreaterThanEqualUnsigned, next, threshold);
  BasicBlock* continuation = cfg.allocateBlock();
  TranslationContext below_threshold(cfg.allocateBlock(), tc.frame);
  TranslationContext slow(cfg.allocateBlock(), tc.frame);
  tc.emit<CondBranch>(reached, slow.block, below_threshold.block);
  Register* previous = allocateTemp();
  below_threshold.emit<LoadConst>(previous, TNullptr);
  below_threshold.emit<StoreField>(
      counter, "recompile_counter", 0, next, TCUInt64, previous);
  below_threshold.emit<Branch>(continuation);
  slow.emitSnapshot();
  auto* call = slow.emit<CallStaticRetVoid>(
      1, reinterpret_cast<void*>(rt::checkRecompile), "checkRecompile");
  call->setOperand(0, func_);
  slow.emit<Branch>(continuation);
  tc.block = continuation;
}

void HIRBuilder::addInitialYield(TranslationContext& tc) {
  auto out = allocateTemp();
  tc.emit<InitialYield>(out, tc.frame);
}

// Add LoadArg instructions for each function argument. This ensures that the
// corresponding variables are always assigned and allows for a uniform
// treatment of registers that correspond to arguments (vs locals) during
// definite assignment analysis.
void HIRBuilder::addLoadArgs(TranslationContext& tc, int num_args) {
  PyCodeObject* code = tc.frame.code;
  int starargs_idx = (code->co_flags & CO_VARARGS)
      ? code->co_argcount + code->co_kwonlyargcount
      : -1;
  for (int i = 0; i < num_args; i++) {
    // Arguments in CPython are the first N locals.
    Register* dst = tc.frame.localsplus[i];
    JIT_CHECK(dst != nullptr, "No register for argument {}", i);
    if (i == starargs_idx) {
      tc.emit<LoadArg>(dst, i, TTupleExact);
    } else {
      Type type = preloader_.checkArgType(i);
      tc.emit<LoadArg>(dst, i, type);
    }
  }
}

// Give every primitive local a definition at function entry.  Without one, a
// local first assigned inside a loop is undefined on the path into the loop
// header, and SSAify models that with LoadConst<Nullptr>, leaving the header's
// Phi with a type like {CDouble|Nullptr} that straddles two register banks.
void HIRBuilder::addPrimitiveLocalInits(TranslationContext& tc, int num_args) {
  for (auto [index, type] : preloader_.primitiveLocalTypes()) {
    // Arguments are already defined by their LoadArg.
    if (index < num_args) {
      continue;
    }
    tc.emit<LoadConst>(tc.frame.localsplus[index], primitiveZero(type));
  }
}

void HIRBuilder::addTagIfDeferredArgs(TranslationContext& tc, int num_args) {
  if constexpr (!kFreeThreadedBuild) {
    return;
  }
  PyCodeObject* code = tc.frame.code;
  int starargs_idx = (code->co_flags & CO_VARARGS)
      ? code->co_argcount + code->co_kwonlyargcount
      : -1;
  for (int i = 0; i < num_args; i++) {
    Type type = i == starargs_idx ? TTupleExact : preloader_.checkArgType(i);
    if (!type.couldBe(TObject)) {
      continue;
    }
    Register* src = tc.frame.localsplus[i];
    JIT_CHECK(src != nullptr, "No register for argument {}", i);
    Register* dst = allocateTemp();
    tc.emit<TagIfDeferred>(dst, src);
    tc.frame.localsplus[i] = dst;
  }
}

static bool should_snapshot(
    const BytecodeInstruction& bci,
    bool is_in_async_for_header_block) {
  // Taking a snapshot after a terminator doesn't make sense, as control either
  // transfers to another basic block or the function ends.
  if (bci.isTerminator()) {
    return false;
  }

  switch (bci.opcode()) {
    // These instructions only modify frame state and are always safe to
    // replay. We don't snapshot these in order to limit the amount of
    // unnecessary metadata in the lowered IR.
    case CONVERT_PRIMITIVE:
    case COPY:
    case DUP_TOP_TWO:
    case DUP_TOP:
    case END_FOR:
    case EXTENDED_ARG:
    case IS_OP:
    case KW_NAMES:
    case LOAD_ASSERTION_ERROR:
    case LOAD_CLOSURE:
    case LOAD_CONST:
    case LOAD_FAST_AND_CLEAR:
    case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
    case LOAD_FAST_BORROW:
    case LOAD_FAST_CHECK:
    case LOAD_FAST_LOAD_FAST:
    case LOAD_FAST:
    case LOAD_LOCAL:
    case NOP:
    case POP_ITER:
    case POP_TOP:
    case PRIMITIVE_BOX:
    case PRIMITIVE_LOAD_CONST:
    case PRIMITIVE_UNARY_OP:
    case PRIMITIVE_UNBOX:
    case PUSH_NULL:
    case REFINE_TYPE:
    case ROT_FOUR:
    case ROT_N:
    case ROT_THREE:
    case ROT_TWO:
    case STORE_FAST_LOAD_FAST:
    case STORE_FAST_STORE_FAST:
    case STORE_FAST:
    case STORE_LOCAL:
    case SWAP: {
      return false;
    }
    // In an async-for header block YIELD_FROM controls whether we end the loop
    case YIELD_FROM: {
      return !is_in_async_for_header_block;
    }
    case JUMP_IF_NOT_EXC_MATCH:
    case RERAISE:
    case WITH_EXCEPT_START: {
      JIT_THROW(
          "Should not be compiling except blocks (opcode {}, {})\n",
          bci.opcode(),
          opcodeName(bci.opcode()));
    }
    // Take a snapshot after translating all other bytecode instructions. This
    // may generate unnecessary deoptimization metadata but will always be
    // correct.
    default: {
      return true;
    }
  }
}

// Compute basic block boundaries and allocate corresponding HIR blocks
HIRBuilder::BlockMap HIRBuilder::createBlocks(
    Function& irfunc,
    const BytecodeInstructionBlock& bc_block) {
  BlockMap block_map;

  // Mark the beginning of each basic block in the bytecode
  std::set<BCIndex> block_starts = {BCIndex{0}};
  auto maybe_add_next_instr = [&](const BytecodeInstruction& bc_instr) {
    BCIndex next_instr_idx = bc_instr.nextInstrOffset();
    if (next_instr_idx < bc_block.size()) {
      block_starts.insert(next_instr_idx);
    }
  };
  for (auto bc_instr : bc_block) {
    if (bc_instr.isBranch()) {
      maybe_add_next_instr(bc_instr);
      BCIndex target = bc_instr.getJumpTarget();
      block_starts.insert(target);
    } else {
      auto opcode = bc_instr.opcode();
      if (
          // We always split after YIELD_FROM to handle the case where it's the
          // top of an async-for loop and so generate a HIR conditional jump.
          bc_instr.isTerminator() || (opcode == YIELD_FROM)) {
        maybe_add_next_instr(bc_instr);
      } else {
        JIT_CHECK(!bc_instr.isTerminator(), "Terminator should split block");
      }
    }
  }

  // Allocate blocks
  auto it = block_starts.begin();
  while (it != block_starts.end()) {
    BCIndex start_idx = *it;
    ++it;
    BCIndex end_idx;
    if (it != block_starts.end()) {
      end_idx = *it;
    } else {
      end_idx = BCIndex{bc_block.size()};
    }
    auto block = irfunc.cfg.allocateBlock();
    block_map.blocks[start_idx] = block;
    block_map.bc_blocks.emplace(
        std::piecewise_construct,
        std::forward_as_tuple(block),
        std::forward_as_tuple(bc_block.code(), start_idx, end_idx));
  }

  return block_map;
}

BasicBlock* HIRBuilder::getBlockAtOff(BCOffset off) {
  auto it = block_map_.blocks.find(off);
  JIT_DCHECK(it != block_map_.blocks.end(), "No block for offset {}", off);
  return it->second;
}

bool HIRBuilder::isSimpleLeafFunction(BorrowedRef<PyCodeObject> code) {
  if (code->co_flags & kCoFlagsAnyGenerator) {
    return false;
  }
  for (auto& instr : BytecodeInstructionBlock{code}) {
    switch (instr.opcode()) {
      case COPY:
      case LOAD_CONST:
      case LOAD_FAST:
      case LOAD_FAST_AND_CLEAR:
      case LOAD_FAST_BORROW:
      case LOAD_FAST_BORROW_LOAD_FAST_BORROW:
      case LOAD_FAST_CHECK:
      case LOAD_FAST_LOAD_FAST:
      case NOP:
      case NOT_TAKEN:
      case POP_TOP:
      case PUSH_NULL:
      case RESUME:
      case RETURN_CONST:
      case RETURN_VALUE:
      case STORE_FAST:
      case STORE_FAST_LOAD_FAST:
      case STORE_FAST_STORE_FAST:
      case SWAP:
        break;
      default:
        return false;
    }
    if (instr.isBackwardBranch()) {
      return false;
    }
  }
  return true;
}

std::unique_ptr<Function> buildHIR(
    const Preloader& preloader,
    uint32_t recompile_threshold,
    const Profile* profile) {
  return HIRBuilder{preloader, recompile_threshold, profile}.buildHIR();
}

std::unique_ptr<Function> buildHIR(
    const Preloader& preloader,
    const Profile& profile,
    uint32_t recompile_threshold) {
  return HIRBuilder{preloader, profile, recompile_threshold}.buildHIR();
}

// This performs an abstract interpretation over the bytecode for func in order
// to translate it from a stack to register machine. The translation proceeds
// in two passes over the bytecode. First, basic block boundaries are
// enumerated and a mapping from block start offset to basic block is
// created. Next, basic blocks are filled in by simulating the effect that each
// instruction has on the stack.
//
// The correctness of the translation depends on the invariant that the depth
// the operand stack is be constant at each program point.  All of the CPython
// bytecode that we currently support maintain this invariant. However, there
// are a few bytecodes that do not (e.g. SETUP_FINALLY). We will need to deal
// with that if we ever want to support compiling them.
std::unique_ptr<Function> HIRBuilder::buildHIR() {
  checkTranslate(/*inlining=*/false);

  is_simple_leaf_function_ = isSimpleLeafFunction(code_);

  std::unique_ptr<Function> irfunc = preloader_.makeFunction();
  buildHIRImpl(irfunc.get(), /*frame_state=*/nullptr);
  // Use mergeLinearBlocks and removeUnreachableBlocks directly instead of
  // CleanCFG because the rest of CleanCFG requires SSA.
  mergeLinearBlocks(*irfunc);
  removeUnreachableBlocks(*irfunc);
  return irfunc;
}

// Loop through each of the arguments on the current translation context and
// check and see if there is any annotation to guard against.
void HIRBuilder::emitTypeAnnotationGuards(TranslationContext& tc) {
  AnnotationIndex* index = preloader_.annotations();

  // Bail out if there are no annotations.
  if (!index) {
    return;
  }

  PyCodeObject* const code = tc.frame.code;
  bool first = true;

  for (int arg_idx = 0; arg_idx < preloader_.numArgs(); arg_idx++) {
    BorrowedRef<> arg_name = getVarname(code, arg_idx);
    const OwnedType* annotation = index->find(arg_name);

    // If there is no annotation (or the annotation was filtered out because it
    // is not a supported type such as a union), skip this argument.
    if (annotation == nullptr) {
      continue;
    }

    // If we have an annotation that we are going to guard against, we need to
    // emit a snapshot for the guard.
    //
    // It's likely that no bytecode instructions have been compiled yet, meaning
    // the instruction offset has not yet been set. Setting it to zero here
    // ensures that if we need to deopt that it starts executing the first
    // instruction.
    if (first) {
      first = false;
      tc.frame.cur_instr_offs = BCOffset(0);
      tc.emitSnapshot();
    }

    // Now guard against the type of the argument.
    auto arg = tc.frame.localsplus.at(arg_idx);
    JIT_CHECK(arg != nullptr, "No register for argument {}", arg_idx);

    Type type = annotation->toHir();
    if (!type.isExact() || type.uniquePyType() == nullptr) {
      continue;
    }

    tc.emit<GuardType>(arg, type, arg);
  }
}

BasicBlock* HIRBuilder::buildHIRImpl(
    Function* irfunc,
    FrameState* frame_state) {
  env_ = &irfunc->env;
  block_canonicalizer_.emplace(&irfunc->env);

  BytecodeInstructionBlock bc_instrs{code_};
  block_map_ = createBlocks(*irfunc, bc_instrs);

  const bool is_root_function = frame_state == nullptr;
  bool has_separate_entry_block = false;
  bool emit_recompile_check = is_root_function && recompile_threshold_ != 0 &&
      !(code_->co_flags & (CI_CO_STATICALLY_COMPILED | kCoFlagsAnyGenerator));

  // Ensure that the entry block isn't a loop header
  BasicBlock* entry_block = getBlockAtOff(BCOffset{0});
  for (const auto& bci : bc_instrs) {
    if (bci.isBranch() && bci.getJumpTarget() == 0) {
      entry_block = irfunc->cfg.allocateBlock();
      has_separate_entry_block = true;
      break;
    }
  }

  if (emit_recompile_check && !has_separate_entry_block) {
    entry_block = irfunc->cfg.allocateBlock();
  }
  if (is_root_function) {
    // Function is not being inlined (irfunc matches code) so set the whole
    // CFG's entry block.
    irfunc->cfg.entry_block = entry_block;
  }

  // Insert LoadArg, LoadClosureCell, and MakeCell/MakeNullCell instructions
  // for the entry block
  TranslationContext entry_tc{
      entry_block,
      FrameState{
          code_,
          preloader_.globals(),
          preloader_.builtins(),
          /*parent=*/frame_state}};
  entry_tc.frame.func = inlined_;
  allocateLocalsplus(&irfunc->env, entry_tc.frame);

  addLoadArgs(entry_tc, preloader_.numArgs());

  if (is_root_function) {
    func_ = allocateTemp();
    entry_tc.emit<LoadCurrentFunc>(func_);
  } else if (inlined_ != nullptr && numFreevars(code_) > 0) {
    // Inlined callee with free variables: provide the function for
    // COPY_FREE_VARS. The constant is defined in the callee region so its
    // uses rename correctly.
    func_ = allocateTemp();
    auto func_type = Type::fromObject(env_->addReference(inlined_));
    func_->setType(func_type);
    entry_tc.emit<LoadConst>(func_, func_type);
  }

  if (is_root_function) {
    entry_tc.emit<LoadFrame>();
  }

  addPrimitiveLocalInits(entry_tc, preloader_.numArgs());

  // Generators tag their args after GEN_START. Inlined callees share the
  // caller's registers, which may hold owned references, so they are not
  // tagged.
  if (is_root_function && (code_->co_flags & kCoFlagsAnyGenerator) == 0) {
    addTagIfDeferredArgs(entry_tc, preloader_.numArgs());
  }

  emitTypeAnnotationGuards(entry_tc);

  if (emit_recompile_check) {
    entry_tc.frame.cur_instr_offs = BCOffset{0};
    emitRecompileCheck(irfunc->cfg, entry_tc);
  }

  // "Initial Yield" has an explicit bytecode instruction in
  // "RETURN_GENERATOR" and so is emitted at the appropriate time.

  BasicBlock* first_block = getBlockAtOff(BCOffset{0});
  if (entry_tc.block != first_block) {
    entry_tc.block->appendWithOff<Branch>(BCOffset{0}, first_block);
  }

  entry_tc.block = first_block;
  translate(*irfunc, bc_instrs, entry_tc);

  return entry_block;
}

InlineResult HIRBuilder::inlineHIR(
    Function* caller,
    FrameState* caller_frame_state,
    BorrowedRef<PyFunctionObject> inlined) {
  checkTranslate(/*inlining=*/true);

  inlined_ = inlined;

  BasicBlock* entry_block = buildHIRImpl(caller, caller_frame_state);

  // Make one block with a Return that merges the return branches from the
  // callee.  After SSA, it will turn into a massive Phi.  The caller can find
  // the Return and use it as the output of the call instruction.
  Register* return_val = caller->env.allocateRegister();
  BasicBlock* exit_block = caller->cfg.allocateBlock();
  size_t num_preds = 0;
  for (auto block : caller->cfg.getRPOTraversal(entry_block)) {
    auto instr = block->getTerminator();
    if (instr->isReturn()) {
      auto assign = Assign::create(return_val, instr->getOperand(0));
      auto branch = Branch::create(exit_block);
      instr->expandInto({assign, branch});
      delete instr;
      num_preds += 1;
    }
  }

  // If the callee has no reachable return then the exit block is unreachable
  // and nothing flows into `return_val`.  This will wreak havoc with later
  // optimization passes as they can't handle an undefined value, so define it
  // as Bottom.
  if (num_preds == 0) {
    exit_block->append<LoadConst>(return_val, TBottom);
  }
  if (preloader_.returnType() <= TPrimitive) {
    exit_block->append<Return>(return_val, preloader_.returnType());
  } else {
    exit_block->append<Return>(return_val);
  }

  // Map of FrameState to parent pointers. We must completely disconnect the
  // inlined function's CFG from its caller for SSAify to run properly: it will
  // find uses (in FrameState) before defs and insert LoadConst<Nullptr>.
  UnorderedMap<FrameState*, FrameState*> framestate_parent;
  for (BasicBlock* block : caller->cfg.getRPOTraversal(entry_block)) {
    for (Instr& instr : *block) {
      JIT_CHECK(
          !instr.isBeginInlinedFunction(),
          "there should be no BeginInlinedFunction in inlined functions");
      JIT_CHECK(
          !instr.isEndInlinedFunction(),
          "there should be no EndInlinedFunction in inlined functions");
      FrameState* fs = nullptr;
      if (auto db = instr.asDeoptBase()) {
        fs = db->frameState();
      } else if (instr.opcode() == Opcode::kSnapshot) {
        auto snap = dynamic_cast<Snapshot*>(&instr);
        fs = snap->frameState();
      }
      if (fs == nullptr || fs->parent == nullptr) {
        continue;
      }
      bool inserted = framestate_parent.emplace(fs, fs->parent).second;
      JIT_CHECK(inserted, "there should not be duplicate FrameState pointers");
      fs->parent = nullptr;
    }
  }

  // The caller function has already been converted to SSA form and all HIR
  // passes require input to be in SSA form. SSAify the inlined function.
  SSAify{}.run(*caller, entry_block);

  // Re-link the CFG.
  for (auto& [fs, parent] : framestate_parent) {
    fs->parent = parent;
  }

  return {entry_block, exit_block};
}

void HIRBuilder::translate(
    Function& irfunc,
    const jit::BytecodeInstructionBlock& bc_instrs,
    const TranslationContext& initial_tc) {
  std::deque<TranslationContext> queue = {initial_tc};
  std::unordered_set<BasicBlock*> processed;
  std::unordered_set<BasicBlock*> loop_headers;

  while (!queue.empty()) {
    auto tc = std::move(queue.front());
    queue.pop_front();
    if (!processed.insert(tc.block).second) {
      continue;
    }

    // Translate remaining instructions into HIR.
    auto blocks_iter = block_map_.bc_blocks.find(tc.block);
    JIT_THROW_IF(
        blocks_iter == block_map_.bc_blocks.end(),
        "Failed to find basic block {} in {}",
        tc.block->id,
        irfunc.fullname);
    auto& bc_block = blocks_iter->second;

    auto is_in_async_for_header_block = [&tc, &bc_instrs]() {
      if (tc.frame.block_stack.isEmpty()) {
        return false;
      }
      const ExecutionBlock& block_top = tc.frame.block_stack.top();
      return block_top.isAsyncForHeaderBlock(bc_instrs);
    };

    BytecodeInstruction prev_bc_instr{code_, BCOffset{-2}};
    for (auto bc_it = bc_block.begin(); bc_it != bc_block.end(); ++bc_it) {
      BytecodeInstruction bc_instr = *bc_it;

      tc.frame.cur_instr_offs = bc_instr.baseOffset();
      Instr* prev_hir_instr = tc.block->getTerminator();
      // Outputting too many snapshots is safe but noisy so try to cull.
      // Note in some cases we'll have a non-empty block without yet having
      // translated any bytecodes. For example, if this is the first block and
      // there were prologue HIR instructions.
      if (
          // A completely empty block always gets a snapshot.
          prev_hir_instr == nullptr ||
          (
              // If we already have HIR instructions but haven't processed a
              // bytecode yet then conservatively emit a Snapshot.
              (prev_bc_instr.baseOffset() < 0 ||
               // Only emit a Snapshot after bytecode instructions which might
               // change the frame state.
               should_snapshot(
                   prev_bc_instr, is_in_async_for_header_block())))) {
        if (prev_hir_instr && prev_hir_instr->isSnapshot()) {
          auto snapshot = static_cast<Snapshot*>(prev_hir_instr);
          snapshot->setFrameState(tc.frame);
        } else {
          tc.emit<Snapshot>(tc.frame);
        }
      }
      prev_bc_instr = bc_instr;

      // Translate instruction
      auto opcode = bc_instr.opcode();
      switch (opcode) {
        case NOP:
        case NOT_TAKEN: {
          break;
        }
        case PUSH_NULL: {
          emitPushNull(tc);
          break;
        }
        case BINARY_ADD:
        case BINARY_AND:
        case BINARY_FLOOR_DIVIDE:
        case BINARY_LSHIFT:
        case BINARY_MATRIX_MULTIPLY:
        case BINARY_MODULO:
        case BINARY_MULTIPLY:
        case BINARY_OP:
        case BINARY_OR:
        case BINARY_POWER:
        case BINARY_RSHIFT:
        case BINARY_SUBSCR:
        case BINARY_SUBTRACT:
        case BINARY_TRUE_DIVIDE:
        case BINARY_XOR: {
          emitBinaryOp(tc, bc_instr);
          break;
        }
        case INPLACE_ADD:
        case INPLACE_AND:
        case INPLACE_FLOOR_DIVIDE:
        case INPLACE_LSHIFT:
        case INPLACE_MATRIX_MULTIPLY:
        case INPLACE_MODULO:
        case INPLACE_MULTIPLY:
        case INPLACE_OR:
        case INPLACE_POWER:
        case INPLACE_RSHIFT:
        case INPLACE_SUBTRACT:
        case INPLACE_TRUE_DIVIDE:
        case INPLACE_XOR: {
          emitInPlaceOp(tc, bc_instr);
          break;
        }
        case UNARY_NOT:
        case UNARY_NEGATIVE:
        case UNARY_POSITIVE:
        case UNARY_INVERT: {
          emitUnaryOp(tc, bc_instr);
          break;
        }
        case BUILD_LIST:
        case BUILD_TUPLE:
          emitMakeListTuple(tc, bc_instr);
          break;
        case BUILD_CHECKED_LIST: {
          emitBuildCheckedList(tc, bc_instr);
          break;
        }
        case BUILD_CHECKED_MAP: {
          emitBuildCheckedMap(tc, bc_instr);
          break;
        }
        case BUILD_MAP: {
          emitBuildMap(tc, bc_instr);
          break;
        }
        case BUILD_SET: {
          emitBuildSet(tc, bc_instr);
          break;
        }
        case BUILD_CONST_KEY_MAP: {
          emitBuildConstKeyMap(tc, bc_instr);
          break;
        }
        case CALL:
        case CALL_FUNCTION:
        case CALL_FUNCTION_EX:
        case CALL_FUNCTION_KW:
        case CALL_KW:
        case CALL_METHOD:
        case INVOKE_FUNCTION:
        case INVOKE_METHOD:
        case INVOKE_NATIVE: {
          emitAnyCall(tc, bc_it);
          break;
        }
        case CALL_INTRINSIC_1:
        case CALL_INTRINSIC_2: {
          emitCallInstrinsic(tc, bc_instr);
          break;
        }
        case RESUME: {
          emitResume(irfunc.cfg, tc, bc_instr);
          break;
        }
        case KW_NAMES: {
          emitKwNames(tc, bc_instr);
          break;
        }
        case MAKE_CELL: {
          emitMakeCell(tc, bc_instr.oparg());
          break;
        }
        case COPY: {
          emitCopy(tc, bc_instr.oparg());
          break;
        }
        case COPY_FREE_VARS: {
          emitCopyFreeVars(tc, bc_instr.oparg());
          break;
        }
        case SWAP: {
          emitSwap(tc, bc_instr.oparg());
          break;
        }
        case IS_OP: {
          emitIsOp(tc, bc_instr.oparg());
          break;
        }
        case CONTAINS_OP: {
          emitContainsOp(irfunc.cfg, tc, bc_instr);
          break;
        }
        case COMPARE_OP: {
          emitCompareOp(tc, bc_instr);
          break;
        }
        case TO_BOOL: {
          emitToBool(tc, bc_instr);
          break;
        }
        case COPY_DICT_WITHOUT_KEYS: {
          emitCopyDictWithoutKeys(tc);
          break;
        }
        case GET_LEN: {
          emitGetLen(tc);
          break;
        }
#if PY_VERSION_HEX < 0x03100000
        // 3.16 (gh-145855) removed DELETE_ATTR; `del obj.attr` is now
        // PUSH_NULL; STORE_ATTR, handled by emitStoreAttr below.
        case DELETE_ATTR: {
          emitDeleteAttr(tc, bc_instr);
          break;
        }
#endif
        case LOAD_ATTR: {
          emitLoadAttr(tc, bc_instr);
          break;
        }
        case LOAD_METHOD: {
          emitLoadMethod(tc, bc_instr, bc_instr.oparg());
          break;
        }
        case LOAD_METHOD_STATIC: {
          emitLoadMethodStatic(tc, bc_instr);
          break;
        }
        case LOAD_METHOD_SUPER: {
          emitLoadMethodOrAttrSuper(irfunc.cfg, tc, bc_instr, true);
          break;
        }
        case LOAD_ASSERTION_ERROR: {
          emitLoadAssertionError(tc);
          break;
        }
        case LOAD_ATTR_SUPER:
        case LOAD_SUPER_ATTR: {
          emitLoadMethodOrAttrSuper(irfunc.cfg, tc, bc_instr, false);
          break;
        }
        case LOAD_CLOSURE: {
          int idx = bc_instr.oparg();
          tc.frame.stack.push(tc.frame.localsplus[idx]);
          break;
        }
        case LOAD_DEREF: {
          emitLoadDeref(tc, bc_instr);
          break;
        }
        case STORE_DEREF: {
          emitStoreDeref(tc, bc_instr);
          break;
        }
        case LOAD_CLASS: {
          emitLoadClass(tc, bc_instr);
          break;
        }
        case LOAD_CONST: {
          emitLoadConst(tc, bc_instr);
          break;
        }
        case LOAD_FAST:
        case LOAD_FAST_AND_CLEAR:
        case LOAD_FAST_CHECK:
        case LOAD_FAST_BORROW: {
          emitLoadFast(tc, bc_instr);
          break;
        }
        case LOAD_FAST_LOAD_FAST:
        case LOAD_FAST_BORROW_LOAD_FAST_BORROW: {
          emitLoadFastLoadFast(tc, bc_instr);
          break;
        }
        case LOAD_LOCAL: {
          emitLoadLocal(tc, bc_instr);
          break;
        }
        case LOAD_SMALL_INT: {
          emitLoadSmallInt(tc, bc_instr);
          break;
        }
        case LOAD_SPECIAL: {
          emitLoadSpecial(tc, bc_instr);
          break;
        }
        case LOAD_TYPE: {
          emitLoadType(tc, bc_instr);
          break;
        }
        case CONVERT_PRIMITIVE: {
          emitConvertPrimitive(tc, bc_instr);
          break;
        }
        case PRIMITIVE_LOAD_CONST: {
          emitPrimitiveLoadConst(tc, bc_instr);
          break;
        }
        case PRIMITIVE_BOX: {
          emitPrimitiveBox(tc, bc_instr);
          break;
        }
        case PRIMITIVE_UNBOX: {
          emitPrimitiveUnbox(tc, bc_instr);
          break;
        }
        case PRIMITIVE_BINARY_OP: {
          emitPrimitiveBinaryOp(irfunc.cfg, tc, bc_instr);
          break;
        }
        case PRIMITIVE_COMPARE_OP: {
          emitPrimitiveCompare(tc, bc_instr);
          break;
        }
        case PRIMITIVE_UNARY_OP: {
          emitPrimitiveUnaryOp(tc, bc_instr);
          break;
        }
        case FAST_LEN: {
          emitFastLen(irfunc.cfg, tc, bc_instr);
          break;
        }
        case REFINE_TYPE: {
          emitRefineType(tc, bc_instr);
          break;
        }
        case SEQUENCE_GET: {
          emitSequenceGet(tc, bc_instr);
          break;
        }
        case SEQUENCE_SET: {
          emitSequenceSet(tc, bc_instr);
          break;
        }
        case LOAD_GLOBAL: {
          emitLoadGlobal(tc, bc_instr);
          break;
        }
        case JUMP_ABSOLUTE:
        case JUMP_BACKWARD: {
          BCOffset target_off = bc_instr.getJumpTarget();
          BasicBlock* target = getBlockAtOff(target_off);
          if (target_off <= bc_instr.baseOffset() || opcode != JUMP_ABSOLUTE) {
            loop_headers.emplace(target);
          }
          tc.emit<Branch>(target);
          break;
        }
        case JUMP_BACKWARD_NO_INTERRUPT:
        case JUMP_FORWARD: {
          BCOffset target_off = bc_instr.getJumpTarget();
          BasicBlock* target = getBlockAtOff(target_off);
          tc.emit<Branch>(target);
          break;
        }
        case JUMP_IF_FALSE_OR_POP:
        case JUMP_IF_NONZERO_OR_POP:
        case JUMP_IF_TRUE_OR_POP:
        case JUMP_IF_ZERO_OR_POP: {
          emitJumpIf(tc, bc_instr);
          break;
        }
        case POP_BLOCK: {
          popBlock(irfunc.cfg, tc);
          break;
        }
        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE: {
          BasicBlock* target = getBlockAtOff(bc_instr.getJumpTarget());
          if (bc_instr.isBackwardBranch()) {
            loop_headers.emplace(target);
          }
          emitPopJumpIf(tc, bc_instr);
          break;
        }
        case POP_JUMP_IF_NONE:
        case POP_JUMP_IF_NOT_NONE: {
          BasicBlock* target = getBlockAtOff(bc_instr.getJumpTarget());
          if (bc_instr.isBackwardBranch()) {
            loop_headers.emplace(target);
          }
          emitPopJumpIfNone(tc, bc_instr);
          break;
        }
        case POP_ITER:
          if constexpr (PY_VERSION_HEX >= 0x030F0000) {
            tc.frame.stack.pop();
          }
          tc.frame.stack.pop();
          break;
        case POP_TOP: {
          tc.frame.stack.pop();
          break;
        }
        case RETURN_CONST: {
          Register* reg = allocateTemp();
          JIT_THROW_IF(
              bc_instr.oparg() < 0 ||
                  bc_instr.oparg() >= PyTuple_Size(code_->co_consts),
              "RETURN_CONST index out of bounds");
          Type type = Type::fromObject(
              PyTuple_GET_ITEM(code_->co_consts, bc_instr.oparg()));
          tc.emit<LoadConst>(reg, type);
          if (getConfig().refine_static_python && type < TObject) {
            tc.emit<RefineType>(reg, type, reg);
          }
          emitReturn(tc, reg, type);
          break;
        }
        case RETURN_PRIMITIVE: {
          Type type = prim_type_to_type(bc_instr.oparg());
          JIT_THROW_IF(
              !(type <= preloader_.returnType()),
              "bad return type {}, expected {}",
              type,
              preloader_.returnType());
          Register* reg = tc.frame.stack.pop();
          emitReturn(tc, reg, type);
          break;
        }
        case RETURN_VALUE: {
          JIT_CHECK(
              tc.frame.block_stack.isEmpty(),
              "Returning with non-empty block stack");
          Register* reg = tc.frame.stack.pop();
          Type ret_type = preloader_.returnType();
          if (getConfig().refine_static_python && ret_type < TObject) {
            tc.emit<RefineType>(reg, ret_type, reg);
          }
          emitReturn(tc, reg, ret_type);
          break;
        }
        case ROT_N: {
          rotateStackTop(tc.frame.stack, bc_instr.oparg());
          break;
        }
        case END_ASYNC_FOR: {
          emitEndAsyncFor(tc);
          break;
        }
        case END_FOR: {
          // This instruction is only for use when FOR_ITER is specialized for a
          // generator. As we use unspecialized bytecode only, we modify
          // BytecodeInstruction::getJumpTarget() to always skip the END_FOR so
          // that block should never be processed.
          BUILDER_THROW("We should never cross an END_FOR in the HIR builder");
        }
        case SETUP_FINALLY: {
          emitSetupFinally(tc, bc_instr);
          break;
        }
        case STORE_ATTR: {
          emitStoreAttr(tc, bc_instr);
          break;
        }
        case STORE_FAST: {
          emitStoreFast(tc, bc_instr);
          break;
        }
        case STORE_FAST_STORE_FAST: {
          emitStoreFastStoreFast(tc, bc_instr);
          break;
        }
        case STORE_FAST_LOAD_FAST: {
          emitStoreFastLoadFast(tc, bc_instr);
          break;
        }
        case STORE_LOCAL: {
          emitStoreLocal(tc, bc_instr);
          break;
        }
        case BINARY_SLICE: {
          emitBinarySlice(tc);
          break;
        }
        case STORE_SLICE: {
          emitStoreSlice(tc);
          break;
        }
        case STORE_SUBSCR: {
          emitStoreSubscr(tc, bc_instr);
          break;
        }
        case BUILD_SLICE: {
          emitBuildSlice(tc, bc_instr);
          break;
        }
        case GET_AITER: {
          emitGetAIter(tc);
          break;
        }
        case GET_ANEXT: {
          emitGetANext(tc);
          break;
        }
        case GET_ITER: {
          if constexpr (PY_VERSION_HEX >= 0x030F0000) {
            if (bc_instr.oparg() > 0) {
              emitGetYieldFromIter(irfunc.cfg, tc);
              emitPushNull(tc);
            } else {
              emitGetIter(tc);
            }
          } else {
            emitGetIter(tc);
          }
          break;
        }
        case GET_YIELD_FROM_ITER: {
          emitGetYieldFromIter(irfunc.cfg, tc);
          break;
        }
        case MAKE_FUNCTION: {
          emitMakeFunction(tc, bc_instr);
          break;
        }
        case LIST_APPEND: {
          emitListAppend(tc, bc_instr);
          break;
        }
        case LIST_EXTEND: {
          emitListExtend(tc, bc_instr);
          break;
        }
        case LIST_TO_TUPLE: {
          emitListToTuple(tc);
          break;
        }
        case LOAD_ITERABLE_ARG: {
          emitLoadIterableArg(irfunc.cfg, tc, bc_instr);
          break;
        }
        case LOAD_MAPPING_ARG: {
          emitLoadMappingArg(tc, bc_instr);
          break;
        }
        case DUP_TOP: {
          auto& stack = tc.frame.stack;
          stack.push(stack.top());
          break;
        }
        case DUP_TOP_TWO: {
          auto& stack = tc.frame.stack;
          Register* top = stack.top();
          Register* snd = stack.top(1);
          stack.push(snd);
          stack.push(top);
          break;
        }
        case ROT_TWO: {
          rotateStackTop(tc.frame.stack, 2);
          break;
        }
        case ROT_THREE: {
          rotateStackTop(tc.frame.stack, 3);
          break;
        }
        case ROT_FOUR: {
          rotateStackTop(tc.frame.stack, 4);
          break;
        }
        case FOR_ITER: {
          if (canUseSpecializedOpcode(tc, bc_instr) &&
              bc_instr.specializedOpcode() == FOR_ITER_RANGE) {
            emitForIterRange(irfunc.cfg, tc, bc_instr);
          } else {
            emitForIter(tc, bc_instr);
          }
          break;
        }
        case LOAD_FIELD: {
          emitLoadField(tc, bc_instr);
          break;
        }
        case CAST: {
          emitCast(tc, bc_instr);
          break;
        }
        case TP_ALLOC: {
          emitTpAlloc(tc, bc_instr);
          break;
        }
        case STORE_FIELD: {
          emitStoreField(tc, bc_instr);
          break;
        }
        case POP_JUMP_IF_ZERO:
        case POP_JUMP_IF_NONZERO: {
          emitPopJumpIf(tc, bc_instr);
          break;
        }
        case IMPORT_FROM: {
          emitImportFrom(tc, bc_instr);
          break;
        }
        case EAGER_IMPORT_NAME:
        case IMPORT_NAME: {
          emitImportName(tc, bc_instr);
          break;
        }
        case RAISE_VARARGS: {
          emitRaiseVarargs(tc, bc_instr);
          break;
        }
        case YIELD_VALUE: {
          emitYieldValue(tc, bc_instr);
          break;
        }
        case YIELD_FROM: {
          if (is_in_async_for_header_block()) {
            emitAsyncForHeaderYieldFrom(irfunc.cfg, tc, bc_instr);
          } else {
            emitYieldFrom(irfunc.cfg, tc, allocateTemp());
          }
          break;
        }
        case GET_AWAITABLE: {
          emitGetAwaitable(irfunc.cfg, tc, bc_instr);
          break;
        }
        case BUILD_STRING: {
          emitBuildString(tc, bc_instr);
          break;
        }
#if PY_VERSION_HEX < 0x03100000
        case FORMAT_VALUE: {
          emitFormatValue(tc, bc_instr);
          break;
        }
#endif
        case FORMAT_WITH_SPEC: {
          emitFormatWithSpec(tc);
          break;
        }
        case MAP_ADD: {
          emitMapAdd(tc, bc_instr);
          break;
        }
        case SET_ADD: {
          emitSetAdd(tc, bc_instr);
          break;
        }
        case SET_UPDATE: {
          emitSetUpdate(tc, bc_instr);
          break;
        }
        case UNPACK_EX: {
          emitUnpackEx(tc, bc_instr);
          break;
        }
        case UNPACK_SEQUENCE: {
          emitUnpackSequence(irfunc.cfg, tc, bc_instr);
          break;
        }
        case DELETE_SUBSCR: {
          Register* sub = tc.frame.stack.pop();
          Register* container = tc.frame.stack.pop();
          tc.emit<DeleteSubscr>(container, sub, tc.frame);
          break;
        }
        case DELETE_FAST: {
          int var_idx = bc_instr.oparg();
          Register* var = tc.frame.localsplus[var_idx];
          moveOverwrittenStackRegisters(tc, var);
          tc.emit<LoadConst>(var, TNullptr);
          break;
        }
        case BEFORE_ASYNC_WITH:
        case BEFORE_WITH: {
          emitBeforeWith(tc, bc_instr);
          break;
        }
        case SETUP_ASYNC_WITH: {
          emitSetupAsyncWith(tc, bc_instr);
          break;
        }
        case SETUP_WITH: {
          emitSetupWith(tc, bc_instr);
          break;
        }
        case MATCH_CLASS: {
          emitMatchClass(irfunc.cfg, tc, bc_instr);
          break;
        }
        case MATCH_KEYS: {
          emitMatchKeys(irfunc.cfg, tc);
          break;
        }
        case MATCH_MAPPING: {
          emitMatchMappingSequence(irfunc.cfg, tc, Py_TPFLAGS_MAPPING);
          break;
        }
        case MATCH_SEQUENCE: {
          emitMatchMappingSequence(irfunc.cfg, tc, Py_TPFLAGS_SEQUENCE);
          break;
        }
        case GEN_START: {
          // In the interpreter this instruction behaves like POP_TOP because it
          // assumes a generator will always be sent a superfluous None value to
          // start execution via the stack. We skip doing this for JIT
          // functions. This should be fine as long as we can't de-opt after the
          // function is started but before GEN_START. This check ensures this.
          JIT_DCHECK(
              bc_instr.baseIndex() == 0, "GEN_START must be first instruction");
          addTagIfDeferredArgs(tc, preloader_.numArgs());
          break;
        }
        case DICT_UPDATE: {
          emitDictUpdate(tc, bc_instr);
          break;
        }
        case DICT_MERGE: {
          emitDictMerge(tc, bc_instr);
          break;
        }
        case RETURN_GENERATOR: {
          auto out = allocateTemp();
          tc.emit<InitialYield>(out, tc.frame);
          tc.frame.stack.push(out);
          break;
        }
        case SEND: {
          emitSend(tc, bc_instr);
          break;
        }
        case END_SEND: {
          // Pop the value and iterator off the stack and then push back the
          // value.
          Register* value = tc.frame.stack.pop();
          if constexpr (PY_VERSION_HEX >= 0x030F0000) {
            tc.frame.stack.pop();
          }
          tc.frame.stack.pop();
          tc.frame.stack.push(value);
          break;
        }
        case BUILD_INTERPOLATION: {
          emitBuildInterpolation(tc, bc_instr);
          break;
        }
        case BUILD_TEMPLATE: {
          emitBuildTemplate(tc);
          break;
        }
        case CONVERT_VALUE: {
          emitConvertValue(tc, bc_instr);
          break;
        }
        case FORMAT_SIMPLE: {
          emitFormatSimple(irfunc.cfg, tc);
          break;
        }
        case LOAD_COMMON_CONSTANT: {
          emitLoadCommonConstant(tc, bc_instr);
          break;
        }
        case SET_FUNCTION_ATTRIBUTE: {
          emitSetFunctionAttribute(tc, bc_instr);
          break;
        }
        case LOAD_BUILD_CLASS: {
          emitLoadBuildClass(tc);
          break;
        }
        case STORE_GLOBAL: {
          emitStoreGlobal(tc, bc_instr);
          break;
        }
        case CHECK_EG_MATCH:
        case CHECK_EXC_MATCH:
        case CLEANUP_THROW:
        case PUSH_EXC_INFO:
          BUILDER_THROW(
              "{} appearing outside of exception handler", opcodeName(opcode));
        default: {
          BUILDER_THROW("Unhandled opcode {} ({})", opcodeName(opcode), opcode);
        }
      }
    }
    // Insert jumps for blocks that fall through.
    auto last_instr = tc.block->getTerminator();
    if ((last_instr == nullptr) || !last_instr->isTerminator()) {
      auto off = bc_block.endOffset();
      last_instr = tc.emit<Branch>(getBlockAtOff(off));
    }

    // Make sure any values left on the stack are in the registers that we
    // expect
    block_canonicalizer_->run(tc.block, tc.frame.stack);

    // Add successors to be processed
    //
    // These bytecodes alter the operand stack along one branch and leave it
    // untouched along the other. Thus, they must be special cased.
    switch (prev_bc_instr.opcode()) {
      case FOR_ITER: {
        auto new_frame = tc.frame;
        if constexpr (PY_VERSION_HEX >= 0x030E0000) {
          // Just pop the produced value. The target POP_ITER will pop the
          // iterator.
          new_frame.stack.discard(1);
        } else {
          // Pop both the produced value and the iterator itself.
          new_frame.stack.discard(2);
        }
        if (canUseSpecializedOpcode(tc, prev_bc_instr) &&
            prev_bc_instr.specializedOpcode() == FOR_ITER_RANGE) {
          // emitForIterRange() ends the current block with an unconditional
          // Branch into the loop body and wires the exhausted edge to the
          // footer directly from the header, so recover the successors from
          // there rather than from a CondBranchIterNotDone.
          auto branch = static_cast<Branch*>(last_instr);
          queue.emplace_back(branch->target(), tc.frame);
          queue.emplace_back(
              getBlockAtOff(prev_bc_instr.getJumpTarget()), new_frame);
          break;
        }
        auto condbr = static_cast<CondBranchIterNotDone*>(last_instr);
        queue.emplace_back(condbr->true_bb(), tc.frame);
        queue.emplace_back(condbr->false_bb(), new_frame);
        break;
      }
      case JUMP_IF_FALSE_OR_POP:
      case JUMP_IF_ZERO_OR_POP: {
        auto condbr = static_cast<CondBranch*>(last_instr);
        auto new_frame = tc.frame;
        new_frame.stack.pop();
        queue.emplace_back(condbr->true_bb(), new_frame);
        queue.emplace_back(condbr->false_bb(), tc.frame);
        break;
      }
      case JUMP_IF_NONZERO_OR_POP:
      case JUMP_IF_TRUE_OR_POP: {
        auto condbr = static_cast<CondBranch*>(last_instr);
        auto new_frame = tc.frame;
        new_frame.stack.pop();
        queue.emplace_back(condbr->true_bb(), tc.frame);
        queue.emplace_back(condbr->false_bb(), new_frame);
        break;
      }
      default: {
        if (prev_bc_instr.opcode() == YIELD_FROM &&
            is_in_async_for_header_block()) {
          JIT_CHECK(
              last_instr->isCondBranchIterNotDone(),
              "Async-for header should end with CondBranchIterNotDone");
          auto condbr = static_cast<CondBranchIterNotDone*>(last_instr);
          FrameState new_frame = tc.frame;
          // Pop sentinel value signaling that iteration is complete
          new_frame.stack.pop();
          queue.emplace_back(condbr->true_bb(), tc.frame);
          queue.emplace_back(condbr->false_bb(), std::move(new_frame));
          break;
        }
        for (std::size_t i = 0; i < last_instr->numEdges(); i++) {
          auto succ = last_instr->successor(i);
          queue.emplace_back(succ, tc.frame);
        }
        break;
      }
    }
    JIT_DCHECK(
        tc.block->getTerminator() != nullptr &&
            !tc.block->getTerminator()->isSnapshot(),
        "opcodes should not end with a snapshot");
  }

  JIT_THROW_IF(
      kwnames_ != nullptr,
      "Stashed a KW_NAMES value for function {} but never consumed it",
      irfunc.fullname);

  for (auto block : loop_headers) {
    insertRunPeriodicActivitesForLoop(irfunc.cfg, block);
  }
}

void BlockCanonicalizer::insertCopies(
    Register* reg,
    Instr& terminator,
    std::vector<Register*>& alloced) {
  if (done_.contains(reg)) {
    return;
  } else if (processing_.contains(reg)) {
    // We've detected a cycle. Move the register to a new home
    // in order to break the cycle.
    auto tmp = env_->allocateRegister();
    auto mov = Assign::create(tmp, reg);
    mov->copyBytecodeOffset(terminator);
    mov->insertBefore(terminator);
    moved_[reg] = tmp;
    alloced.emplace_back(tmp);
    return;
  }

  auto orig_reg = reg;
  for (auto dst : copies_[reg]) {
    if (copies_.contains(dst)) {
      // The destination also needs to be moved. So deal with it first.
      processing_.insert(reg);
      insertCopies(dst, terminator, alloced);
      processing_.erase(reg);
      // It's possible that the register we were processing was moved
      // because it participated in a cycle
      auto it2 = moved_.find(reg);
      if (it2 != moved_.end()) {
        reg = it2->second;
      }
    }
    auto mov = Assign::create(dst, reg);
    mov->copyBytecodeOffset(terminator);
    mov->insertBefore(terminator);
  }

  done_.insert(orig_reg);
}

void BlockCanonicalizer::run(BasicBlock* block, OperandStack& stack) {
  if (stack.isEmpty()) {
    return;
  }

  processing_.clear();
  done_.clear();
  copies_.clear();
  moved_.clear();

  // Compute the desired stack layout
  std::vector<Register*> dsts;
  dsts.reserve(stack.size());
  for (std::size_t i = 0; i < stack.size(); i++) {
    auto reg = getOrAllocateCanonicalStack(i);
    dsts.emplace_back(reg);
  }

  // Compute the minimum number of copies that need to happen
  std::vector<Register*> need_copy;
  auto term = block->getTerminator();
  std::vector<Register*> alloced;
  for (std::size_t i = 0; i < stack.size(); i++) {
    auto src = stack.at(i);
    auto dst = dsts[i];
    if (src != dst) {
      need_copy.emplace_back(src);
      copies_[src].emplace_back(dst);

      if (term->uses(src)) {
        term->replaceUsesOf(src, dst);
      } else if (term->uses(dst)) {
        auto tmp = env_->allocateRegister();
        alloced.emplace_back(tmp);
        auto mov = Assign::create(tmp, dst);
        mov->insertBefore(*term);
        term->replaceUsesOf(dst, tmp);
      }
    }
  }
  if (need_copy.empty()) {
    return;
  }

  for (auto reg : need_copy) {
    insertCopies(reg, *term, alloced);
  }

  // Put the stack in canonical form
  for (std::size_t i = 0; i < stack.size(); i++) {
    stack.atPut(i, dsts[i]);
  }
}

static std::optional<BinaryOpKind> getBinaryOpKindFromOpcode(int opcode) {
  switch (opcode) {
    case BINARY_ADD:
      return BinaryOpKind::kAdd;
    case BINARY_AND:
      return BinaryOpKind::kAnd;
    case BINARY_FLOOR_DIVIDE:
      return BinaryOpKind::kFloorDivide;
    case BINARY_LSHIFT:
      return BinaryOpKind::kLShift;
    case BINARY_MATRIX_MULTIPLY:
      return BinaryOpKind::kMatrixMultiply;
    case BINARY_MODULO:
      return BinaryOpKind::kModulo;
    case BINARY_MULTIPLY:
      return BinaryOpKind::kMultiply;
    case BINARY_OR:
      return BinaryOpKind::kOr;
    case BINARY_POWER:
      return BinaryOpKind::kPower;
    case BINARY_RSHIFT:
      return BinaryOpKind::kRShift;
    case BINARY_SUBSCR:
      return BinaryOpKind::kSubscript;
    case BINARY_SUBTRACT:
      return BinaryOpKind::kSubtract;
    case BINARY_TRUE_DIVIDE:
      return BinaryOpKind::kTrueDivide;
    case BINARY_XOR:
      return BinaryOpKind::kXor;
    default:
      return std::nullopt;
  }
}

static std::optional<BinaryOpKind> getBinaryOpKindFromOparg(int oparg) {
  switch (oparg) {
    case NB_ADD:
      return BinaryOpKind::kAdd;
    case NB_AND:
      return BinaryOpKind::kAnd;
    case NB_FLOOR_DIVIDE:
      return BinaryOpKind::kFloorDivide;
    case NB_LSHIFT:
      return BinaryOpKind::kLShift;
    case NB_MATRIX_MULTIPLY:
      return BinaryOpKind::kMatrixMultiply;
    case NB_MULTIPLY:
      return BinaryOpKind::kMultiply;
    case NB_REMAINDER:
      return BinaryOpKind::kModulo;
    case NB_OR:
      return BinaryOpKind::kOr;
    case NB_POWER:
      return BinaryOpKind::kPower;
    case NB_RSHIFT:
      return BinaryOpKind::kRShift;
    case NB_SUBTRACT:
      return BinaryOpKind::kSubtract;
    case NB_TRUE_DIVIDE:
      return BinaryOpKind::kTrueDivide;
    case NB_XOR:
      return BinaryOpKind::kXor;
#if PY_VERSION_HEX >= 0x030E0000
    case NB_SUBSCR:
      return BinaryOpKind::kSubscript;
#endif
    default:
      return std::nullopt;
  }
}

static std::optional<InPlaceOpKind> getInPlaceOpKindFromOpcode(int opcode) {
  switch (opcode) {
    case INPLACE_ADD:
      return InPlaceOpKind::kAdd;
    case INPLACE_AND:
      return InPlaceOpKind::kAnd;
    case INPLACE_FLOOR_DIVIDE:
      return InPlaceOpKind::kFloorDivide;
    case INPLACE_LSHIFT:
      return InPlaceOpKind::kLShift;
    case INPLACE_MATRIX_MULTIPLY:
      return InPlaceOpKind::kMatrixMultiply;
    case INPLACE_MODULO:
      return InPlaceOpKind::kModulo;
    case INPLACE_MULTIPLY:
      return InPlaceOpKind::kMultiply;
    case INPLACE_OR:
      return InPlaceOpKind::kOr;
    case INPLACE_POWER:
      return InPlaceOpKind::kPower;
    case INPLACE_RSHIFT:
      return InPlaceOpKind::kRShift;
    case INPLACE_SUBTRACT:
      return InPlaceOpKind::kSubtract;
    case INPLACE_TRUE_DIVIDE:
      return InPlaceOpKind::kTrueDivide;
    case INPLACE_XOR:
      return InPlaceOpKind::kXor;
    default:
      return std::nullopt;
  }
}

static std::optional<InPlaceOpKind> getInPlaceOpKindFromOparg(int oparg) {
  switch (oparg) {
    case NB_INPLACE_ADD:
      return InPlaceOpKind::kAdd;
    case NB_INPLACE_AND:
      return InPlaceOpKind::kAnd;
    case NB_INPLACE_FLOOR_DIVIDE:
      return InPlaceOpKind::kFloorDivide;
    case NB_INPLACE_LSHIFT:
      return InPlaceOpKind::kLShift;
    case NB_INPLACE_MATRIX_MULTIPLY:
      return InPlaceOpKind::kMatrixMultiply;
    case NB_INPLACE_MULTIPLY:
      return InPlaceOpKind::kMultiply;
    case NB_INPLACE_REMAINDER:
      return InPlaceOpKind::kModulo;
    case NB_INPLACE_OR:
      return InPlaceOpKind::kOr;
    case NB_INPLACE_POWER:
      return InPlaceOpKind::kPower;
    case NB_INPLACE_RSHIFT:
      return InPlaceOpKind::kRShift;
    case NB_INPLACE_SUBTRACT:
      return InPlaceOpKind::kSubtract;
    case NB_INPLACE_TRUE_DIVIDE:
      return InPlaceOpKind::kTrueDivide;
    case NB_INPLACE_XOR:
      return InPlaceOpKind::kXor;
    default:
      return std::nullopt;
  }
}

void HIRBuilder::emitPushNull(TranslationContext& tc) {
  auto& stack = tc.frame.stack;
  Register* tmp = allocateTemp();
  tc.emit<LoadConst>(tmp, TNullptr);
  stack.push(tmp);
}

// Starting in 3.15 CPython doesn't handle pending interrupts at the end of a
// call that directly follows LOAD_SPECIAL (see `check_periodics_at_end()`).
// This makes a KeyboardInterrupt raised during `__enter__` get delivered inside
// the `with` block, where `__exit__` is guaranteed to run.
bool HIRBuilder::followsLoadSpecial(const BytecodeInstruction& bc_instr) const {
  if constexpr (PY_VERSION_HEX < 0x030F0000) {
    return false;
  }
  BCIndex idx = bc_instr.opcodeIndex();
  return idx.value() > 0 &&
      _Py_OPCODE(codeUnit(code_)[(idx - 1).value()]) == LOAD_SPECIAL;
}

void HIRBuilder::emitAnyCall(
    TranslationContext& tc,
    jit::BytecodeInstructionBlock::Iterator& bc_it) {
  BytecodeInstruction bc_instr = *bc_it;
  auto flags = CallFlags::None;

  auto opcode = bc_instr.opcode();
  switch (opcode) {
    case CALL_FUNCTION:
    case CALL_FUNCTION_KW: {
      // Operands include the function arguments plus the function itself.
      auto num_operands = static_cast<std::size_t>(bc_instr.oparg()) + 1;
      // Add one more operand for the kwnames tuple at the end.
      if (opcode == CALL_FUNCTION_KW) {
        num_operands++;
        flags |= CallFlags::KwArgs;
      }
      tc.emitVariadic<VectorCall>(*env_, num_operands, flags);
      break;
    }
    case CALL_FUNCTION_EX: {
      emitCallEx(tc, bc_instr);
      break;
    }
    case CALL:
    case CALL_KW:
    case CALL_METHOD: {
      auto num_operands = static_cast<std::size_t>(bc_instr.oparg()) + 2;
      auto num_stack_inputs = num_operands;
      bool is_call_kw = opcode == CALL_KW;
      if (opcode == CALL && followsLoadSpecial(bc_instr)) {
        flags |= CallFlags::SkipPeriodicCheck;
      }
      if (kwnames_ != nullptr || is_call_kw) {
        if (is_call_kw) {
          num_stack_inputs++;
        }
        num_operands++;
        flags |= CallFlags::KwArgs;
      }

      // Manually set up the instruction instead of using emitVariadic.
      // kwnames_ isn't on the stack, but it has to be part of the operand
      // count.
      Register* out = allocateTemp();
      auto call = tc.emit<CallMethod>(num_operands, out, flags);
      for (auto i = num_stack_inputs; i > 0; i--) {
        Register* arg = tc.frame.stack.pop();
        call->setOperand(i - 1, arg);
      }
      if (kwnames_ != nullptr) {
        JIT_CHECK(
            call->getOperand(num_operands - 1) == nullptr,
            "Somehow already set the kwnames argument");
        call->setOperand(num_operands - 1, kwnames_);
        kwnames_ = nullptr;
      }
      call->setFrameState(tc.frame);

      tc.frame.stack.push(out);
      break;
    }
    case INVOKE_FUNCTION: {
      emitInvokeFunction(tc, bc_instr);
      break;
    }
    case INVOKE_NATIVE: {
      emitInvokeNative(tc, bc_instr);
      break;
    }
    case INVOKE_METHOD: {
      emitInvokeMethod(tc, bc_instr);
      break;
    }
    default:
      BUILDER_THROW(
          "Unhandled call opcode {} ({})", opcodeName(opcode), opcode);
  }
}

void HIRBuilder::emitCallInstrinsic(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto oparg = bc_instr.oparg();
  auto num_operands = 1;

  Register* value = tc.frame.stack.pop();
  Register* res = allocateTemp();
  std::vector<Register*> args;
  if (bc_instr.opcode() == CALL_INTRINSIC_2) {
    JIT_THROW_IF(
        oparg > MAX_INTRINSIC_2,
        "Invalid oparg for binary intrinsic function: {}",
        oparg);
    Register* value2 = tc.frame.stack.pop();
    args.push_back(value2);
    num_operands = 2;
  } else {
    JIT_THROW_IF(
        oparg > MAX_INTRINSIC_1,
        "Invalid oparg for unary intrinsic function: {}",
        oparg);
  }
  args.push_back(value);
  tc.emitChecked<CallIntrinsic>(num_operands, res, oparg, args);
  tc.frame.stack.push(res);
}

void HIRBuilder::emitResume(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  if (bc_instr.oparg() >= 2) {
    return;
  }
  if (is_simple_leaf_function_) {
    return;
  }
  TranslationContext succ(cfg.allocateBlock(), tc.frame);
  succ.emitSnapshot();
  insertRunPeriodicActivites(cfg, tc.block, succ.block, tc.frame);
  tc.block = succ.block;
}

void HIRBuilder::emitKwNames(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  auto index = bc_instr.oparg();
  auto consts_len = PyTuple_Size(code_->co_consts);
  JIT_THROW_IF(
      index < 0 || index >= consts_len,
      "KW_NAMES index {} is greater than co_consts length {}",
      index,
      consts_len);
  JIT_THROW_IF(
      kwnames_ != nullptr,
      "Trying to save KW_NAMES({}) but previous kwnames_ value wasn't consumed "
      "by a CALL* opcode yet",
      index);

  kwnames_ = allocateTemp();
  tc.emit<LoadConst>(
      kwnames_, Type::fromObject(PyTuple_GET_ITEM(code_->co_consts, index)));
}

template <typename CacheT>
bool HIRBuilder::emitBinaryOpProfileGuards(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    Register* left,
    Register* right) {
  if (profile_ == nullptr) {
    return false;
  }
  ProfileLocation location{tc.frame.code, bc_instr.baseOffset()};
  const CacheT* binop = profile_->find<CacheT>(location);
  if (binop == nullptr) {
    return false;
  }
  auto left_guard = tc.emit<GuardType>(left, binop->left_type, left, tc.frame);
  left_guard->setProfileCause(location.bytecode_offset);
  auto right_guard =
      tc.emit<GuardType>(right, binop->right_type, right, tc.frame);
  right_guard->setProfileCause(location.bytecode_offset);
  tc.emit<ProfileUseTypes>(std::move(location), ProfileEntry{*binop});
  return true;
}

void HIRBuilder::emitBinaryOp(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* right = stack.pop();
  Register* left = stack.pop();
  Register* result = allocateTemp();

  int opcode = bc_instr.opcode();
  int oparg = bc_instr.oparg();

  if (!emitBinaryOpProfileGuards<BinaryOpProfile>(tc, bc_instr, left, right) &&
      canUseSpecializedOpcode(tc, bc_instr)) {
    switch (bc_instr.specializedOpcode()) {
      // A guarded operand lets Simplify infer types across the whole
      // expression and lower it to unboxed Long/Double arithmetic, so a
      // guarded site never reaches the binary-op inline cache; the cache
      // serves the sites the interpreter left unspecialized.
      case BINARY_OP_ADD_INT:
      case BINARY_OP_MULTIPLY_INT:
      case BINARY_OP_SUBTRACT_INT:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TLongExact);
        emitSpecializedOpcodeGuard(tc, bc_instr, right, TLongExact);
        break;
      case BINARY_OP_ADD_FLOAT:
      case BINARY_OP_MULTIPLY_FLOAT:
      case BINARY_OP_SUBTRACT_FLOAT:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TFloatExact);
        emitSpecializedOpcodeGuard(tc, bc_instr, right, TFloatExact);
        break;
      case BINARY_OP_ADD_UNICODE:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TUnicodeExact);
        emitSpecializedOpcodeGuard(tc, bc_instr, right, TUnicodeExact);
        break;
      case BINARY_OP_SUBSCR_DICT:
      case BINARY_SUBSCR_DICT:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TDictExact);
        break;
      case BINARY_OP_SUBSCR_LIST_INT:
      case BINARY_SUBSCR_LIST_INT:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TListExact);
        emitSpecializedOpcodeGuard(tc, bc_instr, right, TLongExact);
        break;
      case BINARY_OP_SUBSCR_TUPLE_INT:
      case BINARY_SUBSCR_TUPLE_INT:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TTupleExact);
        emitSpecializedOpcodeGuard(tc, bc_instr, right, TLongExact);
        break;
      default:
        break;
    }
  }

  BinaryOpKind op_kind;
  if (opcode == BINARY_OP) {
    auto opt_op_kind = getBinaryOpKindFromOparg(oparg);
    if (opt_op_kind) {
      op_kind = *opt_op_kind;
    } else {
      // BINARY_OP can also contain inplace opargs.
      auto inplace_opt_op_kind = getInPlaceOpKindFromOparg(oparg);
      JIT_THROW_IF(
          !inplace_opt_op_kind.has_value(),
          "Unrecognized oparg for BINARY_OP: {}",
          oparg);
      InPlaceOpKind inplace_op_kind = *inplace_opt_op_kind;
      tc.emit<InPlaceOp>(result, inplace_op_kind, left, right, tc.frame);
      stack.push(result);
      return;
    }
  } else {
    auto opt_op_kind = getBinaryOpKindFromOpcode(opcode);
    JIT_CHECK(
        opt_op_kind.has_value(),
        "Unrecognized opcode {} ({}) for binary operation",
        opcode,
        opcodeName(opcode));
    op_kind = *opt_op_kind;
  }

  tc.emit<BinaryOp>(result, op_kind, left, right, tc.frame);
  stack.push(result);
}

void HIRBuilder::emitInPlaceOp(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* right = stack.pop();
  Register* left = stack.pop();
  Register* result = allocateTemp();
  int opcode = bc_instr.opcode();
  auto opt_op_kind = getInPlaceOpKindFromOpcode(opcode);
  JIT_CHECK(
      opt_op_kind.has_value(),
      "Unrecognized opcode {} ({}) for inplace operation",
      opcode,
      opcodeName(opcode));
  InPlaceOpKind op_kind = *opt_op_kind;
  tc.emit<InPlaceOp>(result, op_kind, left, right, tc.frame);
  stack.push(result);
}

static inline UnaryOpKind get_unary_op_kind(
    const jit::BytecodeInstruction& bc_instr) {
  auto opcode = bc_instr.opcode();
  switch (opcode) {
    case UNARY_NOT:
      return UnaryOpKind::kNot;

    case UNARY_NEGATIVE:
      return UnaryOpKind::kNegate;

    case UNARY_POSITIVE:
      return UnaryOpKind::kPositive;

    case UNARY_INVERT:
      return UnaryOpKind::kInvert;

    default:
      break;
  }
  JIT_THROW("Unhandled unary op {} ({})", opcodeName(opcode), opcode);
}

void HIRBuilder::emitUnaryOp(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* operand = tc.frame.stack.pop();
  Register* result = allocateTemp();
  UnaryOpKind op_kind = get_unary_op_kind(bc_instr);
  tc.emit<UnaryOp>(result, op_kind, operand, tc.frame);
  tc.frame.stack.push(result);
}

void HIRBuilder::emitCallEx(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* dst = allocateTemp();
  OperandStack& stack = tc.frame.stack;
  // In 3.14+ we always have kwargs on the stack but it may be null.
  bool has_kwargs = (PY_VERSION_HEX >= 0x030E0000) || bc_instr.oparg() & 0x1;
  Register* kwargs = nullptr;
  auto flags = CallFlags::None;
  if (has_kwargs) {
    kwargs = stack.pop();
    flags |= CallFlags::KwArgs;
  } else {
    Register* nullp = allocateTemp();
    tc.emit<LoadConst>(nullp, TNullptr);
    kwargs = nullp;
  }
  Register* pargs = stack.pop();
  Register* func;
  // CALL_FUNCTION_EX has an unused value on the stack, starting with 3.12.
  // In 3.14 this swapped location.
  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
    stack.pop();
    func = stack.pop();
  } else {
    func = stack.pop();
    stack.pop();
  }
  tc.emit<CallEx>(dst, func, pargs, kwargs, flags, tc.frame);
  stack.push(dst);
}

void HIRBuilder::emitBuildSlice(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  std::size_t num_operands = static_cast<std::size_t>(bc_instr.oparg());
  tc.emitVariadic<BuildSlice>(*env_, num_operands);
}

void HIRBuilder::emitListAppend(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto item = tc.frame.stack.pop();
  auto list = tc.frame.stack.peek(bc_instr.oparg());
  auto dst = allocateTemp();
  tc.emit<ListAppend>(dst, list, item, tc.frame);
}

void HIRBuilder::emitLoadIterableArg(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto iterable = tc.frame.stack.top();
  if (iterable->type() != TTupleExact) {
    TranslationContext tuple_path{cfg.allocateBlock(), tc.frame};
    tuple_path.emitSnapshot();
    TranslationContext non_tuple_path{cfg.allocateBlock(), tc.frame};
    non_tuple_path.emitSnapshot();
    tc.emit<CondBranchCheckType>(
        iterable, TTuple, tuple_path.block, non_tuple_path.block);
    tc.block = cfg.allocateBlock();
    Register* tuple = allocateTemp();
    tc.frame.stack.topPut(0, tuple);
    tc.emitSnapshot();

    tuple_path.emit<RefineType>(tuple, TTuple, iterable);
    tuple_path.emit<Branch>(tc.block);

    non_tuple_path.emit<GetTuple>(tuple, iterable, non_tuple_path.frame);
    non_tuple_path.emit<Branch>(tc.block);
  }

  auto tuple = tc.frame.stack.pop();
  auto tmp = allocateTemp();
  auto tup_idx = allocateTemp();
  auto element = allocateTemp();
  tc.emit<LoadConst>(tmp, Type::fromCInt(bc_instr.oparg(), TCInt64));
  tc.emit<PrimitiveBox>(tup_idx, tmp, TCInt64, tc.frame);
  tc.emit<BinaryOp>(
      element, BinaryOpKind::kSubscript, tuple, tup_idx, tc.frame);
  tc.frame.stack.push(element);
  tc.frame.stack.push(tuple);
}

void HIRBuilder::emitLoadMappingArg(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  const int nargs = bc_instr.oparg();
  JIT_THROW_IF(
      nargs != 2 && nargs != 3, "Invalid LOAD_MAPPING_ARG oparg {}", nargs);
  OperandStack& stack = tc.frame.stack;
  Register* name = stack.pop();
  Register* mapping = stack.pop();
  Register* default_value;
  if (nargs == 3) {
    default_value = stack.pop();
  } else {
    default_value = allocateTemp();
    tc.emit<LoadConst>(default_value, TNullptr);
  }
  Register* out = allocateTemp();
  tc.emit<LoadMappingArg>(out, mapping, name, default_value, tc.frame);
  stack.push(out);
}

bool HIRBuilder::tryEmitDirectMethodCall(
    const InvokeTarget& target,
    TranslationContext& tc,
    long nargs) {
  if (target.is_statically_typed || nargs == target.builtin_expected_nargs) {
    Instr* staticCall;
    Register* out = nullptr;
    if (target.builtin_returns_void) {
      staticCall = tc.emit<CallStaticRetVoid>(
          nargs, target.builtin_c_func, target.builtin_name);
    } else {
      out = allocateTemp();
      Type ret_type =
          target.builtin_returns_error_code ? TCInt32 : target.return_type;
      staticCall = tc.emit<CallStatic>(
          nargs, out, target.builtin_c_func, ret_type, target.builtin_name);
    }

    auto& stack = tc.frame.stack;
    for (auto i = nargs - 1; i >= 0; i--) {
      Register* operand = stack.pop();
      staticCall->setOperand(i, operand);
    }

    if (target.builtin_returns_error_code) {
      tc.emit<CheckNeg>(out, out, tc.frame);
    } else if (out != nullptr && !(target.return_type.couldBe(TPrimitive))) {
      tc.emit<CheckExc>(out, out, tc.frame);
    }
    if (target.builtin_returns_void || target.builtin_returns_error_code) {
      // We could update the compiler so that void returning functions either
      // are only used in void contexts, or explicitly emit a LOAD_CONST None
      // when not used in a void context. For now we just produce None here (and
      // in _PyClassLoader_ConvertRet).
      Register* tmp = allocateTemp();
      tc.emit<LoadConst>(tmp, TNoneType);
      stack.push(tmp);
    } else {
      stack.push(out);
    }
    return true;
  }

  return false;
}

std::vector<Register*> HIRBuilder::setupStaticArgs(
    TranslationContext& tc,
    const InvokeTarget& target,
    long nargs,
    bool statically_invoked) {
  auto arg_regs = std::vector<Register*>(nargs, nullptr);

  for (auto i = nargs - 1; i >= 0; i--) {
    arg_regs[i] = tc.frame.stack.pop();
  }

  // If we have patched a function that accepts/returns primitives,
  // but we couldn't emit a direct x64 call, we have to box any primitive args
  if (!target.primitive_arg_types.empty() && !statically_invoked) {
    for (auto [argnum, type] : target.primitive_arg_types) {
      Register* reg = arg_regs.at(argnum);
      auto boxed_primitive_tmp = allocateTemp();
      boxPrimitive(tc, boxed_primitive_tmp, reg, type);
      arg_regs[argnum] = boxed_primitive_tmp;
    }
  }

  return arg_regs;
}

void HIRBuilder::fixStaticReturn(
    TranslationContext& tc,
    Register* ret_val,
    Type ret_type) {
  Type boxed_ret = ret_type;
  if (boxed_ret <= TPrimitive) {
    boxed_ret = boxed_ret.asBoxed();
  }
  if (getConfig().refine_static_python && boxed_ret < TObject) {
    tc.emit<RefineType>(ret_val, boxed_ret, ret_val);
  }

  // Since we are not doing an x64 call, we will get a boxed value; if the
  // function is supposed to return a primitive, we need to unbox it because
  // later code in the function will expect the primitive.
  if (ret_type <= TPrimitive) {
    unboxPrimitive(tc, ret_val, ret_val, ret_type);
  }
}

bool HIRBuilder::isStaticRand(const InvokeTarget& target) {
  return target.builtin_c_func == (void*)Ci_static_rand;
}

bool HIRBuilder::tryEmitStaticRandCall(TranslationContext& tc, long nargs) {
  // Special case for static function call
  //     rand() -> int32
  //
  // This is a hack to support __static__.rand for now, since it's the most
  // common case. Eventually we'll get the typed method def support into
  // upstream CPython or CinderX and then we'll be able to have generic strongly
  // typed methods.

  if (nargs != 0) {
    return false;
  }

  Register* out = allocateTemp();
  Type ret_type = TCInt32;
  // Ci_static_rand() boxes the return value; call rand() directly instead.
  tc.emit<CallStatic>(nargs, out, (void*)rand, ret_type, "rand");
  tc.frame.stack.push(out);
  return true;
}

void HIRBuilder::emitInvokeFunction(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> arg = constArg(bc_instr);
  BorrowedRef<> descr = PyTuple_GET_ITEM(arg.get(), 0);
  long nargs = PyLong_AsLong(PyTuple_GET_ITEM(arg.get(), 1));

  const InvokeTarget& target = preloader_.invokeFunctionTarget(descr);

  // Hack to support a static type signature for __static__.rand(). Since we
  // don't have typed method defs in 3.12 we special case it here, by ignoring
  // all the metadata generated by the compiler pipeline and simply checking
  // that we are calling the Ci_static_rand function.
  if (isStaticRand(target) && tryEmitStaticRandCall(tc, nargs)) {
    return;
  }

  Register* funcreg = allocateTemp();

  if (target.container_is_immutable) {
    // try to emit a direct x64 call (InvokeStaticFunction/CallStatic) if we can

    if (target.isFunction() && target.is_statically_typed) {
      // Direct invoke is safe whether we succeeded in JIT-compiling or not,
      // it'll just have an extra indirection if not JIT compiled.
      Register* out = allocateTemp();
      Type typ = target.return_type;
      tc.emit<LoadConst>(funcreg, Type::fromObject(target.callable));

      auto call =
          tc.emit<InvokeStaticFunction>(nargs + 1, out, target.func(), typ);

      call->setOperand(0, funcreg);

      for (auto i = nargs - 1; i >= 0; i--) {
        Register* operand = tc.frame.stack.pop();
        call->setOperand(i + 1, operand);
      }
      call->setFrameState(tc.frame);

      tc.frame.stack.push(out);

      return;
    } else if (
        target.isBuiltin() && tryEmitDirectMethodCall(target, tc, nargs)) {
      return;
    }
    // we couldn't emit an x64 call, but we know what object we'll vectorcall,
    // so load it directly
    tc.emit<LoadConst>(funcreg, Type::fromObject(target.callable));
  } else {
    // The target is patchable so we have to load it indirectly
    tc.emit<LoadFunctionIndirect>(
        target.indirect_ptr, descr, funcreg, tc.frame);
  }

  std::vector<Register*> arg_regs =
      setupStaticArgs(tc, target, nargs, false /*statically_invoked*/);

  Register* out = allocateTemp();
  auto flags = CallFlags::None;
  if (target.container_is_immutable) {
    flags |= CallFlags::Static;
  }

  // Add one for the function argument.
  auto call = tc.emit<VectorCall>(nargs + 1, out, flags);
  for (auto i = 0; i < nargs; i++) {
    call->setOperand(i + 1, arg_regs.at(i));
  }
  call->setOperand(0, funcreg);
  call->setFrameState(tc.frame);

  fixStaticReturn(tc, out, target.return_type);
  tc.frame.stack.push(out);
}

void HIRBuilder::emitInvokeNative(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> arg = constArg(bc_instr);
  BorrowedRef<> native_target_descr = PyTuple_GET_ITEM(arg.get(), 0);
  const NativeTarget& target =
      preloader_.invokeNativeTarget(native_target_descr);

  BorrowedRef<> signature = PyTuple_GET_ITEM(arg.get(), 1);

  // The last entry in the signature is the return type, so subtract 1
  Py_ssize_t nargs = PyTuple_GET_SIZE(signature.get()) - 1;

  Register* out = allocateTemp();
  Type typ = target.return_type;
  auto call =
      tc.emit<CallStatic>(nargs, out, target.callable, typ, target.name);
  for (auto i = nargs - 1; i >= 0; i--) {
    Register* operand = tc.frame.stack.pop();
    call->setOperand(i, operand);
  }

  tc.frame.stack.push(out);
}

void HIRBuilder::emitInvokeMethodVectorCall(
    TranslationContext& tc,
    std::vector<Register*>& arg_regs,
    const InvokeTarget& target) {
  Register* out = allocateTemp();

  auto vectorCall = tc.emit<VectorCall>(arg_regs.size(), out, CallFlags::None);
  for (auto i = 0; i < arg_regs.size(); i++) {
    vectorCall->setOperand(i, arg_regs.at(i));
  }
  vectorCall->setFrameState(tc.frame);

  fixStaticReturn(tc, out, target.return_type);
  tc.frame.stack.push(out);
}

void HIRBuilder::emitLoadMethodStatic(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> arg = constArg(bc_instr);
  BorrowedRef<> descr = PyTuple_GET_ITEM(arg.get(), 0);
  bool is_classmethod = _PyClassLoader_IsClassMethodDescr(arg.get());

  const InvokeTarget& target = preloader_.invokeMethodTarget(descr);

  Register* self = tc.frame.stack.pop();
  auto type = allocateTemp();
  if (!is_classmethod) {
    tc.emit<LoadField>(
        type, self, "ob_type", offsetof(PyObject, ob_type), TType);
  } else {
    type = self;
  }

  Register* vtable = allocateTemp();
  Register* func_obj = allocateTemp();

  tc.emit<LoadField>(
      vtable, type, "tp_cache", offsetof(PyTypeObject, tp_cache), TObject);
  size_t entry_offset = offsetof(_PyType_VTable, vt_entries) +
      target.slot * sizeof(_PyType_VTableEntry);

  tc.emit<LoadField>(
      func_obj,
      vtable,
      "vte_state",
      entry_offset + offsetof(_PyType_VTableEntry, vte_state),
      TObject);

  // If this is natively callable then we'll want to get load_func for
  // the dispatch later. Otherwise we'll just vectorcall to the function.
  Register* entry_func = allocateTemp();
  Register* vtable_load = allocateTemp();

  tc.emit<LoadField>(
      vtable_load,
      vtable,
      "vte_load",
      entry_offset + offsetof(_PyType_VTableEntry, vte_load),
      TCPtr);

  auto call = tc.emit<CallInd>(
      3, func_obj, "vte_load", TOptObject, vtable_load, func_obj, self);
  call->setFrameState(tc.frame);
  // loadmethodfunc returns StaticMethodInfo, two words wide.  The second word
  // is the native entry point.
  call->setOutput(1, entry_func);

  if (target.is_statically_typed) {
    // the entry func isn't used by the interpreter and can't be de-opted but
    // we can have a LOAD_METHOD_STATIC that has another LOAD_METHOD_STATIC
    // before we get to the invokes.
    static_method_stack_.push(entry_func);
  }

  tc.frame.stack.push(func_obj);
  tc.frame.stack.push(self);
}

void HIRBuilder::emitInvokeMethod(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> arg = constArg(bc_instr);
  BorrowedRef<> descr = PyTuple_GET_ITEM(arg.get(), 0);
  long nargs = PyLong_AsLong(PyTuple_GET_ITEM(arg.get(), 1)) + 2; // thunk, self

  const InvokeTarget& target = preloader_.invokeMethodTarget(descr);

  if (target.isBuiltin() && tryEmitDirectMethodCall(target, tc, nargs - 1)) {
    auto res = tc.frame.stack.pop();
    tc.frame.stack.pop(); // pop the thunk
    tc.frame.stack.push(res);
    return;
  }

  std::vector<Register*> arg_regs =
      setupStaticArgs(tc, target, nargs, target.is_statically_typed);

  if (target.is_statically_typed) {
    Register* out = allocateTemp();
    auto entry = static_method_stack_.pop();
    auto invoke =
        tc.emit<CallInd>(nargs + 1, out, "vtable invoke", target.return_type);
    invoke->setOperand(0, entry);
    for (size_t i = 0; i < arg_regs.size(); i++) {
      invoke->setOperand(i + 1, arg_regs[i]);
    }

    if (invoke->returnsPrimitive()) {
      invoke->setOutput(1, allocateTemp());
    }

    invoke->setFrameState(tc.frame);
    tc.frame.stack.push(out);
  } else {
    emitInvokeMethodVectorCall(tc, arg_regs, target);
  }
}

void HIRBuilder::emitIsOp(TranslationContext& tc, int oparg) {
  auto& stack = tc.frame.stack;
  Register* right = stack.pop();
  Register* left = stack.pop();
  Register* unboxed_result = allocateTemp();
  Register* result = allocateTemp();
  auto op =
      oparg == 0 ? PrimitiveCompareOp::kEqual : PrimitiveCompareOp::kNotEqual;
  tc.emit<PrimitiveCompare>(unboxed_result, op, left, right);
  tc.emit<PrimitiveBoxBool>(result, unboxed_result);
  stack.push(result);
}

bool HIRBuilder::emitContainsProfileGuards(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    Register* container) {
  if (profile_ == nullptr) {
    return false;
  }
  ProfileLocation location{tc.frame.code, bc_instr.baseOffset()};
  const CompareProfile* profile = profile_->find<CompareProfile>(location);
  if (profile == nullptr) {
    return false;
  }
  // An unspecialized container means the cache saw several container types:
  // emit no guard, but still report the profile as used so the caller does
  // not fall back to the interpreter's specialization.
  if (profile->right_type != TObject) {
    auto guard =
        tc.emit<GuardType>(container, profile->right_type, container, tc.frame);
    guard->setProfileCause(location.bytecode_offset);
  }
  tc.emit<ProfileUseTypes>(std::move(location), ProfileEntry{*profile});
  return true;
}

void HIRBuilder::emitContainsOp(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;

  Register* container = stack.top();
  bool used_profile = emitContainsProfileGuards(tc, bc_instr, container);

  // When this compile will be replaced by a recompile, the ContainsCache
  // gathers the container type at runtime and the recompile specializes
  // from that profile, so do not lock in the interpreter's specialization
  // of this bytecode. Without a recompilation threshold there is no
  // recompile to specialize from, so keep the interpreter specialization,
  // unless this is a recompile whose profile showed the site is polymorphic.
  if (!used_profile && recompile_threshold_ == 0 &&
      canUseSpecializedOpcode(tc, bc_instr)) {
    switch (bc_instr.specializedOpcode()) {
      case CONTAINS_OP_DICT:
        emitSpecializedOpcodeGuard(tc, bc_instr, container, TDictExact);
        break;
      case CONTAINS_OP_SET: {
        // The interpreter accepts either a set or a frozenset here, and
        // GuardType can only check for a single exact type.
        TranslationContext set_path{cfg.allocateBlock(), tc.frame};
        TranslationContext frozenset_path{cfg.allocateBlock(), tc.frame};
        frozenset_path.emitSnapshot();
        tc.emit<CondBranchCheckType>(
            container, TSetExact, set_path.block, frozenset_path.block);
        tc.block = cfg.allocateBlock();

        set_path.emit<RefineType>(container, TSetExact, container);
        set_path.emit<Branch>(tc.block);

        emitSpecializedOpcodeGuard(
            frozenset_path, bc_instr, container, TFrozenSetExact);
        frozenset_path.emit<Branch>(tc.block);
        tc.emitSnapshot();
        break;
      }
      default:
        break;
    }
  }

  Register* right = stack.pop();
  Register* left = stack.pop();
  Register* bool_result = allocateTemp();
  CompareOp op = bc_instr.oparg() == 0 ? CompareOp::kIn : CompareOp::kNotIn;
  tc.emit<CompareBool>(bool_result, op, left, right, tc.frame);
  Register* result = allocateTemp();
  tc.emit<PrimitiveBoxBool>(result, bool_result);
  stack.push(result);
}

void HIRBuilder::emitCompareOp(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int compare_op = bc_instr.oparg();

  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
    compare_op >>= 5;
  } else {
    compare_op >>= 4;
  }

  JIT_THROW_IF(
      compare_op < Py_LT || compare_op > Py_GE,
      "Invalid COMPARE_OP op {}",
      compare_op);
  auto& stack = tc.frame.stack;
  Register* right = stack.pop();
  Register* left = stack.pop();
  Register* result = allocateTemp();
  CompareOp op = static_cast<CompareOp>(compare_op);

  if (!emitBinaryOpProfileGuards<CompareProfile>(tc, bc_instr, left, right) &&
      canUseSpecializedOpcode(tc, bc_instr)) {
    switch (bc_instr.specializedOpcode()) {
      case COMPARE_OP_FLOAT:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TFloatExact);
        emitSpecializedOpcodeGuard(tc, bc_instr, right, TFloatExact);
        break;
      case COMPARE_OP_INT:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TLongExact);
        emitSpecializedOpcodeGuard(tc, bc_instr, right, TLongExact);
        break;
      case COMPARE_OP_STR:
        emitSpecializedOpcodeGuard(tc, bc_instr, left, TUnicodeExact);
        emitSpecializedOpcodeGuard(tc, bc_instr, right, TUnicodeExact);
        break;
      default:
        break;
    }
  }

  tc.emit<Compare>(result, op, left, right, tc.frame);
  stack.push(result);
  if (PY_VERSION_HEX >= 0x030E0000 && bc_instr.oparg() & 0x10) {
    // The comparison already produced a bool, and this instruction shares
    // its bytecode offset with the Compare profile entry; a ToBool cache
    // here would collide with it in the profile collector.
    emitToBool(tc, bc_instr, /*allow_inline_cache=*/false);
  }
}

bool HIRBuilder::emitToBoolProfileGuards(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    Register* operand) {
  if (profile_ == nullptr) {
    return false;
  }
  ProfileLocation location{tc.frame.code, bc_instr.baseOffset()};
  const ToBoolProfile* profile = profile_->find<ToBoolProfile>(location);
  if (profile == nullptr) {
    return false;
  }
  if (!profile->generic) {
    auto guard =
        tc.emit<GuardType>(operand, profile->operand_type, operand, tc.frame);
    guard->setProfileCause(location.bytecode_offset);
    if (profile->operand_type <= TBool) {
      // As in the TO_BOOL_BOOL case below, the guard must survive even
      // though nothing below consumes the operand with a typed use.
      tc.emit<UseType>(operand, TBool);
    }
  }
  // Carried forward in both cases: a generic entry must survive so later
  // recompiles do not fall back to the interpreter's specialized opcode.
  tc.emit<ProfileUseTypes>(std::move(location), ProfileEntry{*profile});
  return true;
}

void HIRBuilder::emitToBool(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    bool allow_inline_cache) {
  Register* operand = tc.frame.stack.pop();

  if (!emitToBoolProfileGuards(tc, bc_instr, operand)) {
    if (allow_inline_cache && recompile_threshold_ != 0) {
      // A recompile is coming: do not trust the interpreter's specialized
      // opcode, which records only the last specialization it saw. Emit a
      // ToBool inline cache instead so the recompile can specialize on the
      // operand types actually observed at runtime.
      Register* result = allocateTemp();
      tc.emit<ToBool>(result, operand, tc.frame);
      tc.frame.stack.push(result);
      return;
    } else if (canUseSpecializedOpcode(tc, bc_instr)) {
      switch (bc_instr.specializedOpcode()) {
        case TO_BOOL_BOOL:
          // The operand is already a bool, so it is also the result.
          emitSpecializedOpcodeGuard(tc, bc_instr, operand, TBool);
          // POP_JUMP_IF_FALSE/TRUE consumes the result with a PrimitiveCompare
          // against Py_True, which declares TTop operands because `is` shares
          // the instruction. Without a typed use, GuardTypeRemoval deletes the
          // guard above and truthy non-bools take the false branch.
          tc.emit<UseType>(operand, TBool);
          tc.frame.stack.push(operand);
          return;
        case TO_BOOL_INT:
          emitSpecializedOpcodeGuard(tc, bc_instr, operand, TLongExact);
          break;
        case TO_BOOL_LIST:
          emitSpecializedOpcodeGuard(tc, bc_instr, operand, TListExact);
          break;
        case TO_BOOL_NONE:
          emitSpecializedOpcodeGuard(tc, bc_instr, operand, TNoneType);
          break;
        case TO_BOOL_STR:
          emitSpecializedOpcodeGuard(tc, bc_instr, operand, TUnicodeExact);
          break;
        default:
          break;
      }
    }
  }

  Register* truthy_result = allocateTemp();
  tc.emit<IsTruthy>(truthy_result, operand, tc.frame);

  Register* coerced_result = allocateTemp();
  tc.emit<PrimitiveBoxBool>(coerced_result, truthy_result);
  tc.frame.stack.push(coerced_result);
}

void HIRBuilder::emitCopyDictWithoutKeys(TranslationContext& tc) {
  auto& stack = tc.frame.stack;
  Register* keys = stack.top();
  Register* subject = stack.top(1);
  Register* rest = allocateTemp();
  tc.emit<CopyDictWithoutKeys>(rest, subject, keys, tc.frame);
  stack.topPut(0, rest);
}

void HIRBuilder::emitGetLen(TranslationContext& tc) {
  FrameState state = tc.frame;
  auto& stack = tc.frame.stack;
  Register* obj = stack.top();
  Register* result = allocateTemp();
  tc.emit<GetLength>(result, obj, state);
  stack.push(result);
}

void HIRBuilder::emitJumpIf(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* var = tc.frame.stack.top();

  BCOffset true_offset, false_offset;
  bool check_truthy = true;
  auto opcode = bc_instr.opcode();
  switch (opcode) {
    case JUMP_IF_NONZERO_OR_POP:
      check_truthy = false;
      [[fallthrough]];
    case JUMP_IF_TRUE_OR_POP: {
      true_offset = bc_instr.getJumpTarget();
      false_offset = bc_instr.nextInstrOffset();
      break;
    }
    case JUMP_IF_ZERO_OR_POP:
      check_truthy = false;
      [[fallthrough]];
    case JUMP_IF_FALSE_OR_POP: {
      false_offset = bc_instr.getJumpTarget();
      true_offset = bc_instr.nextInstrOffset();
      break;
    }
    default: {
      BUILDER_THROW(
          "Trying to translate non-jump-if bytecode {} ({})",
          opcodeName(opcode),
          opcode);
    }
  }

  BasicBlock* true_block = getBlockAtOff(true_offset);
  BasicBlock* false_block = getBlockAtOff(false_offset);

  if (check_truthy) {
    Register* tval = allocateTemp();
    // Registers that hold the result of `IsTruthy` are guaranteed to never be
    // the home of a value left on the stack at the end of a basic block, so we
    // don't need to worry about potentially storing a PyObject in them.
    tc.emit<IsTruthy>(tval, var, tc.frame);
    tc.emit<CondBranch>(tval, true_block, false_block);
  } else {
    tc.emit<CondBranch>(var, true_block, false_block);
  }
}

#if PY_VERSION_HEX < 0x03100000
// 3.16 (gh-145855) removed DELETE_ATTR; on earlier versions `del obj.attr`
// still emits it. From 3.16 the equivalent PUSH_NULL; STORE_ATTR is handled by
// emitStoreAttr routing a NULL value to DeleteAttr.
void HIRBuilder::emitDeleteAttr(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* receiver = tc.frame.stack.pop();
  tc.emit<DeleteAttr>(receiver, bc_instr.oparg(), tc.frame);
}
#endif

void HIRBuilder::emitLoadAttr(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int oparg = bc_instr.oparg();
  int name_idx = loadAttrIndex(oparg);
  JIT_THROW_IF(
      name_idx < 0 || name_idx >= PyTuple_GET_SIZE(tc.frame.code->co_names),
      "LOAD_ATTR name index out of bounds");

  // LOAD_METHOD has been merged into LOAD_ATTR, and the oparg tells you
  // which one it should be.
  if (oparg & 1) {
    emitLoadMethod(tc, bc_instr, name_idx);
    return;
  }

  Register* receiver = tc.frame.stack.pop();

  if (!emitLoadAttrProfileGuards(tc, bc_instr, receiver) &&
      canUseSpecializedOpcode(tc, bc_instr)) {
    switch (bc_instr.specializedOpcode()) {
      case LOAD_ATTR_MODULE: {
        Type type = Type::fromTypeExact(&PyModule_Type);
        emitSpecializedOpcodeGuard(tc, bc_instr, receiver, type);
        break;
      }
      default:
        break;
    }
  }

  Register* result = allocateTemp();
  BorrowedRef<PyUnicodeObject> name{reinterpret_cast<PyUnicodeObject*>(
      PyTuple_GET_ITEM(tc.frame.code->co_names, name_idx))};
  tc.emit<LoadAttr>(1, result, receiver, name, tc.frame);
  tc.frame.stack.push(result);
}

bool HIRBuilder::emitLoadAttrProfileGuards(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    Register* receiver) {
  if (profile_ == nullptr) {
    return false;
  }
  ProfileLocation location =
      ProfileLocation(tc.frame.code, bc_instr.baseOffset());
  const LoadAttrProfile* load_attr = profile_->find<LoadAttrProfile>(location);
  if (load_attr == nullptr || load_attr->polymorphic ||
      load_attr->receiver_type == nullptr) {
    return false;
  }
  BorrowedRef<> exact;
#ifdef CINDERX_IC_USE_TARGET_PROMOTION
  if (load_attr->kind.has_value()) {
    if (AttributeMutator::isTypeAttrKind(*load_attr->kind)) {
      exact = load_attr->receiver_type.getObj();
    } else if (
        *load_attr->kind == AttributeMutator::Kind::kModule &&
        load_attr->receiver_module != nullptr) {
      exact = load_attr->receiver_module.get();
    }
  }
#endif
  if (exact != nullptr) {
    env_->addReference(exact);
    auto guard = tc.emit<GuardIs>(receiver, exact.get(), receiver);
    guard->setProfileCause(location.bytecode_offset);
  } else {
    auto guard = tc.emit<GuardType>(
        receiver,
        Type::fromTypeExact(load_attr->receiver_type.get()),
        receiver,
        tc.frame);
    guard->setProfileCause(location.bytecode_offset);
  }
  tc.emit<ProfileUseTypes>(std::move(location), ProfileEntry{*load_attr});
  return true;
}

bool HIRBuilder::emitLoadMethodProfileGuards(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    Register* receiver) {
  if (profile_ == nullptr) {
    return false;
  }
  ProfileLocation location =
      ProfileLocation(tc.frame.code, bc_instr.baseOffset());
  const LoadAttrProfile* profile = profile_->find<LoadAttrProfile>(location);
  if (profile == nullptr || profile->polymorphic ||
      profile->receiver_type == nullptr) {
    return false;
  }
  auto guard = tc.emit<GuardType>(
      receiver,
      Type::fromTypeExact(profile->receiver_type.get()),
      receiver,
      tc.frame);
  guard->setProfileCause(location.bytecode_offset);
  tc.emit<ProfileUseTypes>(std::move(location), ProfileEntry{*profile});
  return true;
}

void HIRBuilder::emitLoadMethod(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    int name_idx) {
  Register* receiver = tc.frame.stack.pop();
  emitLoadMethodProfileGuards(tc, bc_instr, receiver);
  Register* result = allocateTemp();
  Register* method_instance = allocateTemp();
  tc.emit<LoadMethod>(result, receiver, name_idx, tc.frame)
      ->setOutput(1, method_instance);
  tc.frame.stack.push(result);
  tc.frame.stack.push(method_instance);
}

void HIRBuilder::emitLoadMethodOrAttrSuper(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    bool load_method) {
  TranslationContext deopt_path{cfg.allocateBlock(), tc.frame};
  Register* receiver = tc.frame.stack.pop();
  Register* type = tc.frame.stack.pop();
  Register* global_super = tc.frame.stack.pop();
  Register* result = allocateTemp();

  int oparg = bc_instr.oparg();
  int name_idx = oparg >> 2;
  load_method = oparg & 1;
  bool no_args_in_super_call = !(oparg & 2);

  // This is assumed to be a type object by the rest of the JIT.  Ideally it
  // would be typed by whatever pushes it onto the stack.
  deopt_path.frame.cur_instr_offs = bc_instr.baseOffset();
  deopt_path.emitSnapshot();
  deopt_path.emit<Deopt>();
  BasicBlock* fast_path = cfg.allocateBlock();
  tc.emit<CondBranchCheckType>(type, TType, fast_path, deopt_path.block);
  tc.block = fast_path;
  tc.emit<RefineType>(type, TType, type);

  if (!load_method) {
    tc.emit<LoadAttrSuper>(
        result,
        global_super,
        type,
        receiver,
        name_idx,
        no_args_in_super_call,
        tc.frame);
    tc.frame.stack.push(result);
    return;
  }

  Register* method_instance = allocateTemp();
  auto load_super = tc.emit<LoadMethodSuper>(
      result,
      global_super,
      type,
      receiver,
      name_idx,
      no_args_in_super_call,
      tc.frame);
  load_super->setOutput(1, method_instance);
  tc.frame.stack.push(result);
  tc.frame.stack.push(method_instance);
}

void HIRBuilder::emitMakeCell(TranslationContext& tc, int local_idx) {
  Register* local = tc.frame.localsplus[local_idx];
  Register* cell = allocateTemp();
  tc.emit<MakeCell>(cell, local, tc.frame);
  moveOverwrittenStackRegisters(tc, local);
  tc.emit<Assign>(local, cell);
}

void HIRBuilder::emitCopy(TranslationContext& tc, int item_idx) {
  JIT_THROW_IF(
      item_idx <= 0 || static_cast<size_t>(item_idx) > tc.frame.stack.size(),
      "COPY index ({}) out of range for stack of size {}",
      item_idx,
      tc.frame.stack.size());
  Register* item = tc.frame.stack.peek(item_idx);
  tc.frame.stack.push(item);
}

void HIRBuilder::emitCopyFreeVars(TranslationContext& tc, int nfreevars) {
  JIT_THROW_IF(
      nfreevars != numFreevars(code_),
      "COPY_FREE_VARS oparg doesn't match the function's freevars tuple");
  // CPython runs COPY_FREE_VARS 0 as a no-op.
  if (nfreevars == 0) {
    return;
  }
  JIT_CHECK(func_ != nullptr, "No func_ in function with freevars");

  Register* func_closure = allocateTemp();
  tc.emit<LoadField>(
      func_closure,
      func_,
      "func_closure",
      offsetof(PyFunctionObject, func_closure),
      TTuple);
  int offset = numLocalsplus(code_) - nfreevars;
  for (int i = 0; i < nfreevars; ++i) {
    Register* dst = tc.frame.localsplus[offset + i];
    JIT_CHECK(dst != nullptr, "No register for free var {}", i);
    tc.emit<LoadTupleItem>(dst, func_closure, i);
  }
  tc.emit<InitFrameCellVars>(func_, nfreevars);
}

void HIRBuilder::emitSwap(TranslationContext& tc, int item_idx) {
  JIT_THROW_IF(
      item_idx <= 0 || static_cast<size_t>(item_idx) > tc.frame.stack.size(),
      "SWAP index ({}) out of range for stack of size {}",
      item_idx,
      tc.frame.stack.size());
  // SWAP 1 is a no-op. CPython only asserts oparg >= 2 in debug builds, and
  // TorchDynamo emits SWAP 1 when calling resume functions.
  if (item_idx == 1) {
    return;
  }
  Register* item = tc.frame.stack.peek(item_idx);
  Register* top = tc.frame.stack.top();
  tc.frame.stack.topPut(0, item);
  tc.frame.stack.topPut(item_idx - 1, top);
}

void HIRBuilder::emitLoadDeref(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int idx = bc_instr.oparg();

  Register* src = tc.frame.localsplus[idx];
  Register* dst = allocateTemp();

  tc.emit<LoadCellItem>(dst, src);

  BorrowedRef<> name = getVarname(code_, idx);
#if PY_VERSION_HEX >= 0x030D0000
  if (idx < PyUnstable_Code_GetFirstFree(code_)) {
#else
  if (idx < PyCode_GetFirstFree(code_)) {
#endif
    tc.emit<CheckVar>(dst, dst, name, tc.frame);
  } else {
    tc.emit<CheckFreevar>(dst, dst, name, tc.frame);
  }

  tc.frame.stack.push(dst);
}

void HIRBuilder::emitStoreDeref(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int idx = bc_instr.oparg();

  Register* src = tc.frame.stack.pop();
  if constexpr (PY_VERSION_HEX >= 0x03100000) {
    // Since 3.16a3 (magic 3710) DELETE_DEREF was removed and `del x` on a cell
    // compiles to PUSH_NULL; STORE_DEREF. The JIT does not compile cell
    // deletion (which must raise UnboundLocalError/NameError when the cell is
    // already empty), so bail out when storing NULL.
    Instr* src_def = src->instr();
    if (src_def != nullptr && src_def->isLoadConst() &&
        static_cast<const LoadConst*>(src_def)->type() <= TNullptr) {
      BUILDER_THROW("STORE_DEREF with NULL (cell delete) is not supported");
    }
  }

  Register* old = allocateTemp();
  Register* dst = tc.frame.localsplus[idx];
  if constexpr (kFreeThreadedBuild) {
    // Use atomic swap for thread-safe cell access in FT-Python.
    tc.emit<SwapCellItem>(old, dst, src);
  } else {
    tc.emit<StealCellItem>(old, dst);
    tc.emit<SetCellItem>(dst, src, old);
  }
}

void HIRBuilder::emitLoadAssertionError(TranslationContext& tc) {
  Register* result = allocateTemp();
  // PyExc_AssertionError is immortal so we add no reference
  tc.emit<LoadConst>(result, Type::fromObject(PyExc_AssertionError));
  tc.frame.stack.push(result);
}

void HIRBuilder::emitLoadClass(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> descr = constArg(bc_instr);
  const OwnedType* type = preloader_.preloadedType(descr);
  if (type == nullptr) {
    BUILDER_THROW(
        "LOAD_CLASS: Cannot find type for type descr {}", repr(descr));
  }
  if (type->optional) {
    BUILDER_THROW("Cannot load optional class type {}", type->type->tp_name);
  }

  Register* tmp = allocateTemp();
  tc.emit<LoadConst>(tmp, Type::fromObject(type->type));
  tc.frame.stack.push(tmp);
}

void HIRBuilder::emitLoadConst(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* tmp = allocateTemp();
  JIT_THROW_IF(
      bc_instr.oparg() < 0 ||
          bc_instr.oparg() >= PyTuple_Size(code_->co_consts),
      "LOAD_CONST index out of bounds");
  tc.emit<LoadConst>(
      tmp,
      Type::fromObject(PyTuple_GET_ITEM(code_->co_consts, bc_instr.oparg())));
  tc.frame.stack.push(tmp);
}

void HIRBuilder::emitLoadFast(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int var_idx = bc_instr.oparg();
  Register* var = tc.frame.localsplus[var_idx];
  if (bc_instr.opcode() == LOAD_FAST_CHECK) {
    tc.emit<CheckVar>(var, var, getVarname(code_, var_idx), tc.frame);
  }
  tc.frame.stack.push(var);
  if (bc_instr.opcode() == LOAD_FAST_AND_CLEAR) {
    moveOverwrittenStackRegisters(tc, var);
    tc.emit<LoadConst>(var, TNullptr);
  }
}

void HIRBuilder::emitLoadFastLoadFast(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int var_idx1 = bc_instr.oparg() >> 4;
  int var_idx2 = bc_instr.oparg() & 0xf;
  size_t localsplus_size = tc.frame.localsplus.size();
  JIT_THROW_IF(
      var_idx1 >= localsplus_size || var_idx2 >= localsplus_size,
      "LOAD_FAST_LOAD_FAST ({}, {}) out of bounds for localsplus array size {}",
      var_idx1,
      var_idx2,
      tc.frame.localsplus.size());
  Register* var1 = tc.frame.localsplus[var_idx1];
  tc.frame.stack.push(var1);

  Register* var2 = tc.frame.localsplus[var_idx2];
  tc.frame.stack.push(var2);
}

void HIRBuilder::emitLoadLocal(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  PyObject* index_and_descr =
      PyTuple_GET_ITEM(code_->co_consts, bc_instr.oparg());
  int index = PyLong_AsLong(PyTuple_GET_ITEM(index_and_descr, 0));

  auto var = tc.frame.localsplus[index];
  tc.frame.stack.push(var);
}

void HIRBuilder::emitLoadSmallInt(
    [[maybe_unused]] TranslationContext& tc,
    [[maybe_unused]] const jit::BytecodeInstruction& bc_instr) {
#if PY_VERSION_HEX >= 0x030E0000
  Register* tmp = allocateTemp();
  BorrowedRef<PyLongObject> small_int = smallInt(bc_instr.oparg());
  tc.emit<LoadConst>(tmp, Type::fromObject(small_int.getObj()));
  tc.frame.stack.push(tmp);
#else
  BUILDER_THROW("LOAD_SMALL_INT not supported on this Python version");
#endif
}

void HIRBuilder::emitStoreLocal(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* src = tc.frame.stack.pop();
  PyObject* index_and_descr =
      PyTuple_GET_ITEM(code_->co_consts, bc_instr.oparg());
  int index = PyLong_AsLong(PyTuple_GET_ITEM(index_and_descr, 0));
  auto dst = tc.frame.localsplus[index];
  moveOverwrittenStackRegisters(tc, dst);
  tc.emit<Assign>(dst, src);
}

void HIRBuilder::emitLoadType(
    TranslationContext& tc,
    const jit::BytecodeInstruction&) {
  Register* instance = tc.frame.stack.pop();
  auto type = allocateTemp();
  tc.emit<LoadField>(
      type, instance, "ob_type", offsetof(PyObject, ob_type), TType);
  tc.frame.stack.push(type);
}

void HIRBuilder::emitConvertPrimitive(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* val = tc.frame.stack.pop();
  Register* out = allocateTemp();
  Type to_type = prim_type_to_type(bc_instr.oparg() >> 4);
  tc.emit<PrimitiveConvert>(out, val, to_type);
  tc.frame.stack.push(out);
}

void HIRBuilder::emitPrimitiveLoadConst(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* tmp = allocateTemp();
  int index = bc_instr.oparg();
  JIT_THROW_IF(
      index < 0 || index >= PyTuple_Size(code_->co_consts),
      "PRIMITIVE_LOAD_CONST index out of bounds");
  PyObject* num_and_type = PyTuple_GET_ITEM(code_->co_consts, index);
  JIT_THROW_IF(
      !PyTuple_Check(num_and_type) || PyTuple_GET_SIZE(num_and_type) != 2,
      "wrong size for PRIMITIVE_LOAD_CONST arg tuple");
  PyObject* num = PyTuple_GET_ITEM(num_and_type, 0);
  Type size =
      prim_type_to_type(PyLong_AsSsize_t(PyTuple_GET_ITEM(num_and_type, 1)));
  Type type = TBottom;
  if (size == TCDouble) {
    type = Type::fromCDouble(PyFloat_AsDouble(num));
  } else if (size <= TCBool) {
    type = Type::fromCBool(num == Py_True);
  } else {
    type = (size <= TCUnsigned) ? Type::fromCUInt(PyLong_AsSize_t(num), size)
                                : Type::fromCInt(PyLong_AsSsize_t(num), size);
  }
  tc.emit<LoadConst>(tmp, type);
  tc.frame.stack.push(tmp);
}

void HIRBuilder::emitPrimitiveBox(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* tmp = allocateTemp();
  Register* src = tc.frame.stack.pop();
  Type typ = prim_type_to_type(bc_instr.oparg());
  boxPrimitive(tc, tmp, src, typ);
  tc.frame.stack.push(tmp);
}

void HIRBuilder::emitPrimitiveUnbox(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* tmp = allocateTemp();
  Register* src = tc.frame.stack.pop();
  Type typ = prim_type_to_type(bc_instr.oparg());
  unboxPrimitive(tc, tmp, src, typ);
  tc.frame.stack.push(tmp);
}

void HIRBuilder::boxPrimitive(
    TranslationContext& tc,
    Register* dst,
    Register* src,
    Type type) {
  if (type <= TCBool) {
    tc.emit<PrimitiveBoxBool>(dst, src);
  } else {
    tc.emit<PrimitiveBox>(dst, src, type, tc.frame);
  }
}

void HIRBuilder::unboxPrimitive(
    TranslationContext& tc,
    Register* dst,
    Register* src,
    Type type) {
  tc.emit<PrimitiveUnbox>(dst, src, type);
  if (!(type <= (TCBool | TCDouble))) {
    Register* did_unbox_work = allocateTemp();
    tc.emit<IsNegativeAndErrOccurred>(did_unbox_work, dst, tc.frame);
  }
}

static inline BinaryOpKind get_primitive_bin_op_kind(
    const jit::BytecodeInstruction& bc_instr) {
  switch (bc_instr.oparg()) {
    case PRIM_OP_ADD_DBL:
    case PRIM_OP_ADD_INT: {
      return BinaryOpKind::kAdd;
    }
    case PRIM_OP_AND_INT: {
      return BinaryOpKind::kAnd;
    }
    case PRIM_OP_DIV_INT: {
      return BinaryOpKind::kFloorDivide;
    }
    case PRIM_OP_DIV_UN_INT: {
      return BinaryOpKind::kFloorDivideUnsigned;
    }
    case PRIM_OP_LSHIFT_INT: {
      return BinaryOpKind::kLShift;
    }
    case PRIM_OP_MOD_INT: {
      return BinaryOpKind::kModulo;
    }
    case PRIM_OP_MOD_UN_INT: {
      return BinaryOpKind::kModuloUnsigned;
    }
    case PRIM_OP_MUL_DBL:
    case PRIM_OP_MUL_INT: {
      return BinaryOpKind::kMultiply;
    }
    case PRIM_OP_OR_INT: {
      return BinaryOpKind::kOr;
    }
    case PRIM_OP_RSHIFT_INT: {
      return BinaryOpKind::kRShift;
    }
    case PRIM_OP_RSHIFT_UN_INT: {
      return BinaryOpKind::kRShiftUnsigned;
    }
    case PRIM_OP_SUB_DBL:
    case PRIM_OP_SUB_INT: {
      return BinaryOpKind::kSubtract;
    }
    case PRIM_OP_XOR_INT: {
      return BinaryOpKind::kXor;
    }
    case PRIM_OP_DIV_DBL: {
      return BinaryOpKind::kTrueDivide;
    }
    case PRIM_OP_POW_UN_INT: {
      return BinaryOpKind::kPowerUnsigned;
    }
    case PRIM_OP_POW_INT:
    case PRIM_OP_POW_DBL: {
      return BinaryOpKind::kPower;
    }
    default: {
      JIT_THROW("Unhandled binary op {}", bc_instr.oparg());
    }
  }
}

static inline bool is_double_binop(int oparg) {
  switch (oparg) {
    case PRIM_OP_ADD_INT:
    case PRIM_OP_AND_INT:
    case PRIM_OP_DIV_INT:
    case PRIM_OP_DIV_UN_INT:
    case PRIM_OP_LSHIFT_INT:
    case PRIM_OP_MOD_INT:
    case PRIM_OP_MOD_UN_INT:
    case PRIM_OP_POW_INT:
    case PRIM_OP_POW_UN_INT:
    case PRIM_OP_MUL_INT:
    case PRIM_OP_OR_INT:
    case PRIM_OP_RSHIFT_INT:
    case PRIM_OP_RSHIFT_UN_INT:
    case PRIM_OP_SUB_INT:
    case PRIM_OP_XOR_INT: {
      return false;
    }
    case PRIM_OP_ADD_DBL:
    case PRIM_OP_SUB_DBL:
    case PRIM_OP_DIV_DBL:
    case PRIM_OP_MUL_DBL:
    case PRIM_OP_POW_DBL: {
      return true;
    }
    default: {
      JIT_THROW("Invalid binary op {}", oparg);
    }
  }
}

static inline Type element_type_from_seq_type(int seq_type) {
  switch (seq_type) {
    case SEQ_LIST:
    case SEQ_LIST_INEXACT:
    case SEQ_CHECKED_LIST:
    case SEQ_TUPLE:
      return TObject;
    case SEQ_ARRAY_INT64:
      return TCInt64;
    default:
      JIT_THROW("Invalid sequence type: ({})", seq_type);
  }
}

void HIRBuilder::emitPrimitiveBinaryOp(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* right = stack.pop();
  Register* left = stack.pop();
  Register* result = allocateTemp();

  BinaryOpKind op_kind = get_primitive_bin_op_kind(bc_instr);

  if (is_double_binop(bc_instr.oparg())) {
    tc.emit<DoubleBinaryOp>(result, op_kind, left, right);
  } else if (
      op_kind == BinaryOpKind::kFloorDivide ||
      op_kind == BinaryOpKind::kFloorDivideUnsigned ||
      op_kind == BinaryOpKind::kModulo ||
      op_kind == BinaryOpKind::kModuloUnsigned) {
    emitPrimitiveIntDivision(cfg, tc, result, op_kind, left, right);
  } else {
    tc.emit<IntBinaryOp>(result, op_kind, left, right);
  }

  stack.push(result);
}

// Integer division traps on a zero divisor and on the one quotient that
// overflows, the minimum signed value divided by -1.  Primitive arithmetic
// wraps, so that quotient is the minimum value itself and the remainder is 0,
// matching the interpreter.
void HIRBuilder::emitPrimitiveIntDivision(
    CFG& cfg,
    TranslationContext& tc,
    Register* result,
    BinaryOpKind op_kind,
    Register* left,
    Register* right) {
  BasicBlock* nonzero_block = cfg.allocateBlock();
  BasicBlock* zero_block = cfg.allocateBlock();
  tc.emit<CondBranch>(right, nonzero_block, zero_block);
  tc.block = zero_block;
  tc.emit<RaiseStatic>(
      0,
      PyExc_ZeroDivisionError,
      "integer division or modulo by zero",
      tc.frame);

  tc.block = nonzero_block;
  if (op_kind == BinaryOpKind::kFloorDivideUnsigned ||
      op_kind == BinaryOpKind::kModuloUnsigned) {
    tc.emit<IntBinaryOp>(result, op_kind, left, right);
    return;
  }

  BasicBlock* divide_block = cfg.allocateBlock();
  BasicBlock* minus_one_block = cfg.allocateBlock();
  BasicBlock* done_block = cfg.allocateBlock();
  // The bitwise inverse is zero exactly when the divisor is -1, at any width.
  Register* inverted = allocateTemp();
  tc.emit<PrimitiveUnaryOp>(inverted, PrimitiveUnaryOpKind::kInvertInt, right);
  tc.emit<CondBranch>(inverted, divide_block, minus_one_block);

  tc.block = minus_one_block;
  if (op_kind == BinaryOpKind::kFloorDivide) {
    tc.emit<PrimitiveUnaryOp>(result, PrimitiveUnaryOpKind::kNegateInt, left);
  } else {
    // The remainder is zero, as is the inverted divisor here.
    tc.emit<Assign>(result, inverted);
  }
  tc.emit<Branch>(done_block);

  tc.block = divide_block;
  tc.emit<IntBinaryOp>(result, op_kind, left, right);
  tc.emit<Branch>(done_block);

  tc.block = done_block;
}

void HIRBuilder::emitPrimitiveCompare(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* right = stack.pop();
  Register* left = stack.pop();
  Register* result = allocateTemp();
  PrimitiveCompareOp op;
  switch (bc_instr.oparg()) {
    case PRIM_OP_EQ_INT:
    case PRIM_OP_EQ_DBL:
      op = PrimitiveCompareOp::kEqual;
      break;
    case PRIM_OP_NE_INT:
    case PRIM_OP_NE_DBL:
      op = PrimitiveCompareOp::kNotEqual;
      break;
    case PRIM_OP_LT_INT:
      op = PrimitiveCompareOp::kLessThan;
      break;
    case PRIM_OP_LE_INT:
      op = PrimitiveCompareOp::kLessThanEqual;
      break;
    case PRIM_OP_GT_INT:
      op = PrimitiveCompareOp::kGreaterThan;
      break;
    case PRIM_OP_GE_INT:
      op = PrimitiveCompareOp::kGreaterThanEqual;
      break;
    case PRIM_OP_LT_UN_INT:
    case PRIM_OP_LT_DBL:
      op = PrimitiveCompareOp::kLessThanUnsigned;
      break;
    case PRIM_OP_LE_UN_INT:
    case PRIM_OP_LE_DBL:
      op = PrimitiveCompareOp::kLessThanEqualUnsigned;
      break;
    case PRIM_OP_GT_UN_INT:
    case PRIM_OP_GT_DBL:
      op = PrimitiveCompareOp::kGreaterThanUnsigned;
      break;
    case PRIM_OP_GE_UN_INT:
    case PRIM_OP_GE_DBL:
      op = PrimitiveCompareOp::kGreaterThanEqualUnsigned;
      break;
    default:
      BUILDER_THROW("Unsupported comparison oparg {}", bc_instr.oparg());
  }
  tc.emit<PrimitiveCompare>(result, op, left, right);
  stack.push(result);
}

void HIRBuilder::emitPrimitiveUnaryOp(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* value = tc.frame.stack.pop();
  Register* result = allocateTemp();
  PrimitiveUnaryOpKind op;
  switch (bc_instr.oparg()) {
    case PRIM_OP_NEG_INT: {
      op = PrimitiveUnaryOpKind::kNegateInt;
      tc.emit<PrimitiveUnaryOp>(result, op, value);
      break;
    }
    case PRIM_OP_INV_INT: {
      op = PrimitiveUnaryOpKind::kInvertInt;
      tc.emit<PrimitiveUnaryOp>(result, op, value);
      break;
    }
    case PRIM_OP_NOT_INT: {
      op = PrimitiveUnaryOpKind::kNotInt;
      tc.emit<PrimitiveUnaryOp>(result, op, value);
      break;
    }
    case PRIM_OP_NEG_DBL: {
      // For doubles, there's no easy way to unary negate a value, so just
      // multiply it by -1
      auto tmp = allocateTemp();
      tc.emit<LoadConst>(tmp, Type::fromCDouble(-1.0));
      tc.emit<DoubleBinaryOp>(result, BinaryOpKind::kMultiply, tmp, value);
      break;
    }
    default: {
      BUILDER_THROW("Unsupported unary op oparg {}", bc_instr.oparg());
    }
  }
  tc.frame.stack.push(result);
}

void HIRBuilder::emitFastLen(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto result = allocateTemp();
  Register* collection;
  auto oparg = bc_instr.oparg();
  int inexact = oparg & FAST_LEN_INEXACT;
  std::size_t offset = 0;
  auto type = TBottom;

  oparg &= ~FAST_LEN_INEXACT;
  const char* name = "";
  if (oparg == FAST_LEN_LIST) {
    type = TListExact;
    offset = offsetof(PyVarObject, ob_size);
    name = "ob_size";
  } else if (oparg == FAST_LEN_TUPLE) {
    type = TTupleExact;
    offset = offsetof(PyVarObject, ob_size);
    name = "ob_size";
  } else if (oparg == FAST_LEN_ARRAY) {
    type = TArray;
    offset = offsetof(PyVarObject, ob_size);
    name = "ob_size";
  } else if (oparg == FAST_LEN_DICT) {
    type = TDictExact;
    offset = offsetof(PyDictObject, ma_used);
    name = "ma_used";
  } else if (oparg == FAST_LEN_SET) {
    type = TSetExact;
    offset = offsetof(PySetObject, used);
    name = "used";
  } else if (oparg == FAST_LEN_STR) {
    type = TUnicodeExact;
    // Note: In debug mode, the interpreter has an assert that
    // ensures the string is "ready", check PyUnicode_GET_LENGTH
    offset = offsetof(PyASCIIObject, length);
    name = "length";
  }
  JIT_THROW_IF(offset <= 0, "Bad oparg for FAST_LEN");

  if (inexact) {
    TranslationContext deopt_path{cfg.allocateBlock(), tc.frame};
    deopt_path.frame.cur_instr_offs = bc_instr.baseOffset();
    deopt_path.emitSnapshot();
    deopt_path.emit<Deopt>();
    collection = tc.frame.stack.pop();
    BasicBlock* fast_path = cfg.allocateBlock();
    tc.emit<CondBranchCheckType>(collection, type, fast_path, deopt_path.block);
    tc.block = fast_path;
    tc.emit<RefineType>(collection, type, collection);
  } else {
    collection = tc.frame.stack.pop();
  }

  tc.emit<LoadField>(result, collection, name, offset, TCInt64);
  tc.frame.stack.push(result);
}

void HIRBuilder::emitRefineType(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> descr = constArg(bc_instr);
  const OwnedType* type = preloader_.preloadedType(descr);
  if (type == nullptr) {
    BUILDER_THROW(
        "REFINE_TYPE: Can't find type for type descr {}", repr(descr));
  }

  Register* dst = tc.frame.stack.top();
  tc.emit<RefineType>(dst, type->toHir(), dst);
}

void HIRBuilder::emitSequenceGet(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  auto idx = stack.pop();
  auto sequence = stack.pop();
  auto oparg = bc_instr.oparg();
  if (oparg == SEQ_LIST_INEXACT) {
    auto type = allocateTemp();
    tc.emit<LoadField>(
        type, sequence, "ob_type", offsetof(PyObject, ob_type), TType);
    tc.emit<GuardIs>(type, (PyObject*)&PyList_Type, type);
    tc.emit<RefineType>(sequence, TListExact, sequence);
  }

#if PY_VERSION_HEX >= 0x030D0000
  // CheckedList isn't a PyList subtype, so it keeps the path below.
  int list_oparg = oparg & ~SEQ_SUBSCR_UNCHECKED;
  if (kFreeThreadedBuild &&
      (list_oparg == SEQ_LIST || list_oparg == SEQ_LIST_INEXACT)) {
    // Another thread can resize the list or replace and free the item, so
    // read it the way the list type does, under the list's lock.
    // The helper takes a Py_ssize_t, and CallStatic doesn't sign-extend an
    // int32 argument, so widen the index first.
    Register* wide_idx = allocateTemp();
    tc.emit<PrimitiveConvert>(wide_idx, idx, TCInt64);
    Register* result = allocateTemp();
    auto load = tc.emit<CallStatic>(
        2,
        result,
        reinterpret_cast<void*>(rt::listItemRef),
        TOptObject,
        "listItemRef");
    load->setOperand(0, sequence);
    load->setOperand(1, wide_idx);
    tc.emit<CheckExc>(result, result, tc.frame);
    stack.push(result);
    return;
  }
#endif
  Register* adjusted_idx;
  int unchecked = oparg & SEQ_SUBSCR_UNCHECKED;
  if (!unchecked) {
    adjusted_idx = allocateTemp();
    tc.emit<CheckSequenceBounds>(adjusted_idx, sequence, idx, tc.frame);
  } else {
    adjusted_idx = idx;
    oparg &= ~SEQ_SUBSCR_UNCHECKED;
  }
  auto ob_item = allocateTemp();
  auto result = allocateTemp();
  if (oparg == SEQ_LIST || oparg == SEQ_LIST_INEXACT ||
      oparg == SEQ_CHECKED_LIST) {
    int offset = offsetof(PyListObject, ob_item);
    tc.emit<LoadField>(ob_item, sequence, "ob_item", offset, TCPtr);
  } else if (oparg == SEQ_ARRAY_INT64) {
    Register* offset_reg = allocateTemp();
    tc.emit<LoadConst>(
        offset_reg,
        Type::fromCInt(offsetof(PyStaticArrayObject, ob_item), TCInt64));
    tc.emit<LoadFieldAddress>(ob_item, sequence, offset_reg);
  } else {
    BUILDER_THROW("Unsupported oparg for SEQUENCE_GET: {}", oparg);
  }

  auto type = element_type_from_seq_type(oparg);
  tc.emit<LoadArrayItem>(
      result, ob_item, adjusted_idx, sequence, /*offset=*/0, type);
  stack.push(result);
}

void HIRBuilder::emitSequenceSet(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  auto idx = stack.pop();
  auto sequence = stack.pop();
  auto value = stack.pop();
  auto adjusted_idx = allocateTemp();
  auto oparg = bc_instr.oparg();
  if (oparg == SEQ_LIST_INEXACT) {
    auto type = allocateTemp();
    tc.emit<LoadField>(
        type, sequence, "ob_type", offsetof(PyObject, ob_type), TType);
    tc.emit<GuardIs>(type, (PyObject*)&PyList_Type, type);
    tc.emit<RefineType>(sequence, TListExact, sequence);
  }
  tc.emit<CheckSequenceBounds>(adjusted_idx, sequence, idx, tc.frame);
  auto ob_item = allocateTemp();
  if (oparg == SEQ_ARRAY_INT64) {
    Register* offset_reg = allocateTemp();
    tc.emit<LoadConst>(
        offset_reg,
        Type::fromCInt(offsetof(PyStaticArrayObject, ob_item), TCInt64));
    tc.emit<LoadFieldAddress>(ob_item, sequence, offset_reg);
  } else if (oparg == SEQ_LIST || oparg == SEQ_LIST_INEXACT) {
    int offset = offsetof(PyListObject, ob_item);
    tc.emit<LoadField>(ob_item, sequence, "ob_item", offset, TCPtr);
  } else {
    BUILDER_THROW("Unsupported oparg for SEQUENCE_SET: {}", oparg);
  }
  tc.emit<StoreArrayItem>(
      ob_item,
      adjusted_idx,
      value,
      sequence,
      element_type_from_seq_type(oparg));
}

void HIRBuilder::emitLoadGlobal(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int name_idx = loadGlobalIndex(bc_instr.oparg());
  Register* result = allocateTemp();

  if constexpr (PY_VERSION_HEX < 0x030E0000) {
    if (bc_instr.oparg() & 1) {
      emitPushNull(tc);
    }
  }

  auto try_fast_path = [&] {
    auto global_cache = preloader_.globalCache(name_idx);
    if (global_cache == nullptr) {
      return false;
    }
    BorrowedRef<> value = preloader_.global(name_idx);
    tc.emit<LoadGlobalCached>(
        result,
        code_,
        preloader_.builtins(),
        preloader_.globals(),
        name_idx,
        global_cache);
    if (value == nullptr) {
      tc.emit<Guard>(result, tc.frame);
      tc.emit<RefineType>(result, TObject, result);
    } else if (shouldPinGlobalValue(value)) {
      auto guard_is = tc.emit<GuardIs>(result, value, result);
      guard_is->setDescr(
          DeoptDescr::kLoadGlobal,
          PyTuple_GET_ITEM(code_->co_names, name_idx),
          *env_);
    } else {
      // The cache cell tracks rebinding, so the load already produced the live
      // value. Check that the name is still bound, mirroring CPython's
      // DEOPT_IF(res_o == NULL), then guard the type rather than the identity.
      // Rebinding a flag or a counter keeps its type, so this survives the
      // writes that a GuardIs would deopt on, while still handing the rest of
      // the compiler the exact type that its rewrites key off.
      //
      // Guard rather than CheckVar: an unbound global has to deopt and let the
      // interpreter re-run LOAD_GLOBAL so it raises NameError. CheckVar would
      // raise UnboundLocalError, which is the wrong error for a global.
      tc.emit<Guard>(result, tc.frame);
      tc.emit<RefineType>(result, TObject, result);
      tc.emit<GuardType>(
          result, Type::fromTypeExact(Py_TYPE(value)), result, tc.frame);
    }
    return true;
  };

  if (!try_fast_path()) {
    tc.emit<LoadGlobal>(result, name_idx, tc.frame);
  }

  tc.frame.stack.push(result);

  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
    if (bc_instr.oparg() & 1) {
      emitPushNull(tc);
    }
  }
}

void HIRBuilder::emitMakeFunction(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int oparg = bc_instr.oparg();
  Register* func = allocateTemp();

  // The function's qualname is computed from the code object, so we use a
  // sentinel Nullptr value here.
  Register* qualname = allocateTemp();
  tc.emit<LoadConst>(qualname, TNullptr);

  Register* codeobj = tc.frame.stack.pop();

  // make a function
  tc.emit<MakeFunction>(func, codeobj, qualname, tc.frame);

  if (oparg & MAKE_FUNCTION_CLOSURE) {
    Register* closure = tc.frame.stack.pop();
    tc.emit<SetFunctionAttr>(closure, func, FunctionAttr::kClosure);
  }
  if (oparg & MAKE_FUNCTION_ANNOTATIONS) {
    Register* annotations = tc.frame.stack.pop();
    tc.emit<SetFunctionAttr>(annotations, func, FunctionAttr::kAnnotations);
  }
  if (oparg & MAKE_FUNCTION_KWDEFAULTS) {
    Register* kwdefaults = tc.frame.stack.pop();
    tc.emit<SetFunctionAttr>(kwdefaults, func, FunctionAttr::kKwDefaults);
  }
  if (oparg & MAKE_FUNCTION_DEFAULTS) {
    Register* defaults = tc.frame.stack.pop();
    tc.emit<SetFunctionAttr>(defaults, func, FunctionAttr::kDefaults);
  }

  tc.frame.stack.push(func);
}

void HIRBuilder::emitMakeListTuple(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto num_elems = static_cast<size_t>(bc_instr.oparg());
  auto dst = allocateTemp();
  if (bc_instr.opcode() == BUILD_TUPLE) {
    tc.emit<MakeTuple>(dst, num_elems, tc.frame);
  } else {
    tc.emit<MakeList>(dst, num_elems, tc.frame);
  }
  if (num_elems > 0) {
    Instr* fill;
    if (bc_instr.opcode() == BUILD_TUPLE) {
      fill = tc.emit<InitTupleElements>(num_elems + 1);
    } else {
      fill = tc.emit<InitListElements>(num_elems + 1);
    }
    fill->setOperand(0, dst);
    for (size_t i = num_elems; i > 0; i--) {
      auto opnd = tc.frame.stack.pop();
      fill->setOperand(i, opnd);
    }
  }
  tc.frame.stack.push(dst);
}

void HIRBuilder::emitListExtend(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* iterable = tc.frame.stack.pop();
  Register* list = tc.frame.stack.peek(bc_instr.oparg());
  Register* none = allocateTemp();
  tc.emit<ListExtend>(none, list, iterable, tc.frame);
}

void HIRBuilder::emitListToTuple(TranslationContext& tc) {
  Register* list = tc.frame.stack.pop();
  Register* tuple = allocateTemp();
  tc.emit<MakeTupleFromList>(tuple, list, tc.frame);
  tc.frame.stack.push(tuple);
}

void HIRBuilder::emitBuildCheckedList(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> arg = constArg(bc_instr);
  BorrowedRef<> descr = PyTuple_GET_ITEM(arg.get(), 0);
  Py_ssize_t list_size = PyLong_AsLong(PyTuple_GET_ITEM(arg.get(), 1));

  const OwnedType* type = preloader_.preloadedType(descr);
  if (type == nullptr) {
    BUILDER_THROW(
        "BUILD_CHECKED_LIST: Can't find type for type descr {}", repr(descr));
  }
  if (!Ci_CheckedList_TypeCheck(type->type)) {
    BUILDER_THROW("Expected CheckedList type, got {}", type->toHir());
  }

  Register* list = allocateTemp();
  tc.emit<MakeCheckedList>(list, list_size, type->toHir(), tc.frame);
  if (list_size > 0) {
    auto fill = tc.emit<InitListElements>(list_size + 1);
    fill->setOperand(0, list);
    for (size_t i = list_size; i > 0; i--) {
      auto operand = tc.frame.stack.pop();
      fill->setOperand(i, operand);
    }
  }
  tc.frame.stack.push(list);
}

void HIRBuilder::emitBuildCheckedMap(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> arg = constArg(bc_instr);
  BorrowedRef<> descr = PyTuple_GET_ITEM(arg.get(), 0);
  Py_ssize_t dict_size = PyLong_AsLong(PyTuple_GET_ITEM(arg.get(), 1));

  const OwnedType* type = preloader_.preloadedType(descr);
  if (type == nullptr) {
    BUILDER_THROW(
        "BUILD_CHECKED_MAP: Can't find type for type descr {}", repr(descr));
  }
  if (!Ci_CheckedDict_TypeCheck(type->type)) {
    BUILDER_THROW("Expected CheckedDict type, got {}", type->toHir());
  }

  Register* dict = allocateTemp();
  tc.emit<MakeCheckedDict>(dict, dict_size, type->toHir(), tc.frame);
  // Fill dict
  auto& stack = tc.frame.stack;
  for (auto i = stack.size() - dict_size * 2, end = stack.size(); i < end;
       i += 2) {
    auto key = stack.at(i);
    auto value = stack.at(i + 1);
    auto result = allocateTemp();
    tc.emit<SetDictItem>(result, dict, key, value, tc.frame);
  }
  stack.discard(dict_size * 2);
  stack.push(dict);
}

void HIRBuilder::emitBuildMap(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto dict_size = bc_instr.oparg();
  Register* dict = allocateTemp();
  tc.emit<MakeDict>(dict, dict_size, tc.frame);
  // Fill dict
  auto& stack = tc.frame.stack;
  for (auto i = stack.size() - dict_size * 2, end = stack.size(); i < end;
       i += 2) {
    auto key = stack.at(i);
    auto value = stack.at(i + 1);
    auto result = allocateTemp();
    tc.emit<SetDictItem>(result, dict, key, value, tc.frame);
  }
  stack.discard(dict_size * 2);
  stack.push(dict);
}

void HIRBuilder::emitBuildSet(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* set = allocateTemp();
  tc.emit<MakeSet>(set, tc.frame);

  int oparg = bc_instr.oparg();
  for (int i = oparg; i > 0; i--) {
    auto item = tc.frame.stack.peek(i);

    auto result = allocateTemp();
    tc.emit<SetSetItem>(result, set, item, tc.frame);
  }

  tc.frame.stack.discard(oparg);

  tc.frame.stack.push(set);
}

void HIRBuilder::emitBuildConstKeyMap(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto dict_size = bc_instr.oparg();
  Register* dict = allocateTemp();
  tc.emit<MakeDict>(dict, dict_size, tc.frame);
  // Fill dict
  auto& stack = tc.frame.stack;
  Register* keys = stack.pop();
  // ceval.c checks the type and size of the keys tuple before proceeding; we
  // intentionally skip that here.
  for (auto i = 0; i < dict_size; ++i) {
    Register* key = allocateTemp();
    tc.emit<LoadTupleItem>(key, keys, i);
    Register* value = stack.at(stack.size() - dict_size + i);
    Register* result = allocateTemp();
    tc.emit<SetDictItem>(result, dict, key, value, tc.frame);
  }
  stack.discard(dict_size);
  stack.push(dict);
}

void HIRBuilder::emitPopJumpIf(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* var = tc.frame.stack.pop();
  BCOffset true_offset, false_offset;
  auto opcode = bc_instr.opcode();
  switch (opcode) {
    case POP_JUMP_IF_ZERO:
    case POP_JUMP_IF_FALSE: {
      true_offset = bc_instr.nextInstrOffset();
      false_offset = bc_instr.getJumpTarget();
      break;
    }
    case POP_JUMP_IF_NONZERO:
    case POP_JUMP_IF_TRUE: {
      true_offset = bc_instr.getJumpTarget();
      false_offset = bc_instr.nextInstrOffset();
      break;
    }
    default: {
      BUILDER_THROW(
          "Trying to translate non pop-jump bytecode {} ({})",
          opcodeName(opcode),
          opcode);
    }
  }

  BasicBlock* true_block = getBlockAtOff(true_offset);
  BasicBlock* false_block = getBlockAtOff(false_offset);

  if (bc_instr.opcode() == POP_JUMP_IF_FALSE ||
      bc_instr.opcode() == POP_JUMP_IF_TRUE) {
    Register* is_true = allocateTemp();
    // In 3.14+ coercion to exactly Py_True or Py_False is performed by earlier
    // instructions. See GH-106008.
    if constexpr (PY_VERSION_HEX >= 0x030E0000) {
      Register* const_true = allocateTemp();
      tc.emit<LoadConst>(const_true, Type::fromObject(Py_True));
      tc.emit<PrimitiveCompare>(
          is_true, PrimitiveCompareOp::kEqual, var, const_true);
    } else {
      tc.emit<IsTruthy>(is_true, var, tc.frame);
    }
    tc.emit<CondBranch>(is_true, true_block, false_block);
  } else {
    tc.emit<CondBranch>(var, true_block, false_block);
  }
}

void HIRBuilder::emitPopJumpIfNone(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* var = tc.frame.stack.pop();
  BCOffset true_offset = bc_instr.getJumpTarget();
  BCOffset false_offset = bc_instr.nextInstrOffset();

  BasicBlock* true_block = getBlockAtOff(true_offset);
  BasicBlock* false_block = getBlockAtOff(false_offset);

  auto none = allocateTemp();
  tc.emit<LoadConst>(none, Type::fromObject(Py_None));
  auto is_true = allocateTemp();
  auto op = bc_instr.opcode() == POP_JUMP_IF_NONE
      ? PrimitiveCompareOp::kEqual
      : PrimitiveCompareOp::kNotEqual;
  tc.emit<PrimitiveCompare>(is_true, op, var, none);
  tc.emit<CondBranch>(is_true, true_block, false_block);
}

void HIRBuilder::emitStoreAttr(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* receiver = tc.frame.stack.pop();
  Register* value = tc.frame.stack.pop();
  // Since 3.16 (gh-145855) `del obj.attr` is compiled as PUSH_NULL; STORE_ATTR,
  // where a NULL value performs the delete. Route that to DeleteAttr, which
  // lowers to PyObject_SetAttr(recv, name, NULL); a plain StoreAttr would
  // use an inline cache that cannot handle delete.
  if constexpr (PY_VERSION_HEX >= 0x03100000) {
    Instr* value_def = value->instr();
    if (value_def != nullptr && value_def->isLoadConst() &&
        static_cast<const LoadConst*>(value_def)->type() <= TNullptr) {
      tc.emit<DeleteAttr>(receiver, bc_instr.oparg(), tc.frame);
      return;
    }
  }
  emitStoreAttrProfileGuards(tc, bc_instr, receiver);
  tc.emit<StoreAttr>(receiver, value, bc_instr.oparg(), tc.frame);
}

bool HIRBuilder::emitStoreAttrProfileGuards(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr,
    Register* receiver) {
  if (profile_ == nullptr) {
    return false;
  }
  ProfileLocation location =
      ProfileLocation(tc.frame.code, bc_instr.baseOffset());
  const StoreAttrProfile* profile = profile_->find<StoreAttrProfile>(location);
  if (profile == nullptr || profile->polymorphic ||
      profile->receiver_type == nullptr) {
    return false;
  }
  auto guard = tc.emit<GuardType>(
      receiver,
      Type::fromTypeExact(profile->receiver_type.get()),
      receiver,
      tc.frame);
  guard->setProfileCause(location.bytecode_offset);
  tc.emit<ProfileUseTypes>(std::move(location), ProfileEntry{*profile});
  return true;
}

void HIRBuilder::moveOverwrittenStackRegisters(
    TranslationContext& tc,
    Register* dst) {
  // If we're about to overwrite a register that is on the stack, move it to a
  // new register.
  Register* tmp = nullptr;
  auto& stack = tc.frame.stack;
  for (std::size_t i = 0, stack_size = stack.size(); i < stack_size; i++) {
    if (stack.at(i) == dst) {
      if (tmp == nullptr) {
        tmp = allocateTemp();
        tc.emit<Assign>(tmp, dst);
      }
      stack.atPut(i, tmp);
    }
  }
}
void HIRBuilder::emitStoreFast(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* src = tc.frame.stack.pop();
  Register* dst = tc.frame.localsplus[bc_instr.oparg()];
  JIT_DCHECK(dst != nullptr, "no register");
  moveOverwrittenStackRegisters(tc, dst);
  tc.emit<Assign>(dst, src);
}

void HIRBuilder::emitStoreFastStoreFast(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int var_idx1 = bc_instr.oparg() >> 4;
  int var_idx2 = bc_instr.oparg() & 0xf;
  size_t localsplus_size = tc.frame.localsplus.size();
  JIT_THROW_IF(
      var_idx1 >= localsplus_size || var_idx2 >= localsplus_size,
      "STORE_FAST_STORE_FAST ({}, {}) out of bounds for localsplus array size "
      "{}",
      var_idx1,
      var_idx2,
      tc.frame.localsplus.size());
  Register* src = tc.frame.stack.pop();
  Register* dst = tc.frame.localsplus[var_idx1];
  moveOverwrittenStackRegisters(tc, dst);
  tc.emit<Assign>(dst, src);

  src = tc.frame.stack.pop();
  dst = tc.frame.localsplus[var_idx2];
  moveOverwrittenStackRegisters(tc, dst);
  tc.emit<Assign>(dst, src);
}

void HIRBuilder::emitStoreFastLoadFast(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int var_idx1 = bc_instr.oparg() >> 4;
  int var_idx2 = bc_instr.oparg() & 0xf;
  size_t localsplus_size = tc.frame.localsplus.size();
  JIT_THROW_IF(
      var_idx1 >= localsplus_size || var_idx2 >= localsplus_size,
      "STORE_FAST_LOAD_FAST ({}, {}) out of bounds for localsplus array size "
      "{}",
      var_idx1,
      var_idx2,
      tc.frame.localsplus.size());
  Register* src = tc.frame.stack.pop();
  Register* dst = tc.frame.localsplus[var_idx1];
  moveOverwrittenStackRegisters(tc, dst);
  tc.emit<Assign>(dst, src);

  Register* var = tc.frame.localsplus[var_idx2];
  tc.frame.stack.push(var);
}

void HIRBuilder::emitBinarySlice(TranslationContext& tc) {
  auto& stack = tc.frame.stack;
  tc.emitVariadic<BuildSlice>(*env_, 2);
  Register* slice = stack.pop();
  Register* container = stack.pop();
  Register* result = allocateTemp();
  tc.emit<BinaryOp>(
      result, BinaryOpKind::kSubscript, container, slice, tc.frame);
  tc.frame.stack.push(result);
}

void HIRBuilder::emitStoreSlice(TranslationContext& tc) {
  auto& stack = tc.frame.stack;
  tc.emitVariadic<BuildSlice>(*env_, 2);
  Register* slice = stack.pop();
  Register* container = stack.pop();
  Register* values = stack.pop();
  tc.emit<StoreSubscr>(container, slice, values, tc.frame);
}

void HIRBuilder::emitStoreSubscr(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* sub = stack.pop();
  Register* container = stack.pop();
  Register* value = stack.pop();

  if (canUseSpecializedOpcode(tc, bc_instr)) {
    int specialized = bc_instr.specializedOpcode();
    if (specialized == STORE_SUBSCR_DICT) {
      emitSpecializedOpcodeGuard(tc, bc_instr, container, TDictExact);
    } else if (specialized == STORE_SUBSCR_LIST_INT) {
      emitSpecializedOpcodeGuard(tc, bc_instr, container, TListExact);
      emitSpecializedOpcodeGuard(tc, bc_instr, sub, TLongExact);
    }
  }

  tc.emit<StoreSubscr>(container, sub, value, tc.frame);
}

void HIRBuilder::emitGetIter(TranslationContext& tc) {
  Register* iterable = tc.frame.stack.pop();
  Register* result = allocateTemp();
  tc.emit<GetIter>(result, iterable, tc.frame);
  tc.frame.stack.push(result);
  if constexpr (PY_VERSION_HEX >= 0x030F0000) {
    // TASK(T243355471): We should support virtual indexing
    emitPushNull(tc);
  }
}

void HIRBuilder::emitForIter(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* iterator = forIterTop(tc.frame);
  Register* next_val = allocateTemp();
  tc.emit<InvokeIterNext>(next_val, iterator, tc.frame);
  tc.frame.stack.push(next_val);
  BasicBlock* footer = getBlockAtOff(bc_instr.getJumpTarget());
  BasicBlock* body = getBlockAtOff(bc_instr.nextInstrOffset());
  tc.emit<CondBranchIterNotDone>(next_val, body, footer);
}

void HIRBuilder::emitForIterRange(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  // Local mirror of CPython's internal _PyRangeIterObject.
  struct RangeIterObject {
    PyObject_HEAD
    long start;
    long step;
    long len;
  };

  Register* iterator = forIterTop(tc.frame);
  BasicBlock* footer = getBlockAtOff(bc_instr.getJumpTarget());
  BasicBlock* body = getBlockAtOff(bc_instr.nextInstrOffset());
  Register* value = allocateTemp();
  Register* len = allocateTemp();
  Type range_type = Type::fromTypeExact(&PyRangeIter_Type);

  constexpr int32_t kStartOffset = offsetof(RangeIterObject, start);
  constexpr int32_t kStepOffset = offsetof(RangeIterObject, step);
  constexpr int32_t kLenOffset = offsetof(RangeIterObject, len);
  constexpr Type kRangeIntType =
      sizeof(long) == sizeof(int32_t) ? TCInt32 : TCInt64;

  auto emit_guard = [&](TranslationContext& iter_tc) {
    // FOR_ITER_RANGE is a specialization hint, so guard that the iterator
    // really is a range iterator.
    emitSpecializedOpcodeGuard(iter_tc, bc_instr, iterator, range_type);

    // The range iterator is only ever accessed with LoadField and StoreField
    // instructions, which will never generate UseType instructions on their
    // own.  Add one here.
    iter_tc.emit<UseType>(iterator, range_type);
  };

  auto emit_not_empty = [&](TranslationContext& iter_tc, BasicBlock* next) {
    iter_tc.emit<LoadField>(len, iterator, "len", kLenOffset, kRangeIntType);
    Register* zero = allocateTemp();
    iter_tc.emit<LoadConst>(zero, Type::fromCInt(0, kRangeIntType));
    Register* not_done = allocateTemp();
    iter_tc.emit<PrimitiveCompare>(
        not_done, PrimitiveCompareOp::kGreaterThan, len, zero);
    iter_tc.emit<CondBranch>(not_done, next, footer);
  };

  auto emit_next = [&](TranslationContext& iter_tc) {
    // Produce the next item inline (mirrors CPython's _ITER_NEXT_RANGE):
    //   value = start; start += step; len -= 1
    Register* start = allocateTemp();
    iter_tc.emit<LoadField>(
        start, iterator, "start", kStartOffset, kRangeIntType);
    iter_tc.emit<PrimitiveBox>(value, start, kRangeIntType, iter_tc.frame);

    Register* step = allocateTemp();
    iter_tc.emit<LoadField>(step, iterator, "step", kStepOffset, kRangeIntType);
    Register* new_start = allocateTemp();
    iter_tc.emit<IntBinaryOp>(new_start, BinaryOpKind::kAdd, start, step);
    Register* null_prev = allocateTemp();
    iter_tc.emit<LoadConst>(null_prev, TNullptr);
    iter_tc.emit<StoreField>(
        iterator, "start", kStartOffset, new_start, kRangeIntType, null_prev);

    Register* one = allocateTemp();
    iter_tc.emit<LoadConst>(one, Type::fromCInt(1, kRangeIntType));
    Register* new_len = allocateTemp();
    iter_tc.emit<IntBinaryOp>(new_len, BinaryOpKind::kSubtract, len, one);
    iter_tc.emit<StoreField>(
        iterator, "len", kLenOffset, new_len, kRangeIntType, null_prev);

    iter_tc.frame.stack.push(value);
    iter_tc.emit<Branch>(body);
  };

  BasicBlock* produce = cfg.allocateBlock();
  // Keep the entry edge out of the loop header so its uninitialized locals do
  // not merge with values from the backedge.  Both checks share produce.
  bool prechecked = false;
  if (tc.block->inEdges().size() == 1) {
    BasicBlock* preheader = (*tc.block->inEdges().begin())->from();
    auto* branch = dynamic_cast<Branch*>(preheader->getTerminator());
    if (branch != nullptr && branch->target() == tc.block) {
      TranslationContext initial_check{cfg.allocateBlock(), tc.frame};
      initial_check.emitSnapshot();
      emit_guard(initial_check);
      branch->setTarget(initial_check.block);
      emit_not_empty(initial_check, produce);
      block_canonicalizer_->run(initial_check.block, initial_check.frame.stack);
      prechecked = true;
    }
  }

  if (!prechecked) {
    emit_guard(tc);
  }
  emit_not_empty(tc, produce);
  tc.block = produce;
  emit_next(tc);
}

void HIRBuilder::emitGetYieldFromIter(CFG& cfg, TranslationContext& tc) {
  Register* iter_in = tc.frame.stack.pop();

  bool in_coro = code_->co_flags & (CO_COROUTINE | CO_ITERABLE_COROUTINE);
  BasicBlock* done_block = cfg.allocateBlock();
  BasicBlock* next_block = cfg.allocateBlock();
  BasicBlock* nop_block = cfg.allocateBlock();
  BasicBlock* is_coro_block = in_coro ? nop_block : cfg.allocateBlock();

  BasicBlock* check_coro_block = cfg.allocateBlock();
  tc.emit<CondBranchCheckType>(
      iter_in,
      Type::fromTypeExact(cinderx::getModuleState()->coro_type),
      is_coro_block,
      check_coro_block);

  tc.block = check_coro_block;
  tc.emit<CondBranchCheckType>(
      iter_in, Type::fromTypeExact(&PyCoro_Type), is_coro_block, next_block);

  if (!in_coro) {
    tc.block = is_coro_block;
    tc.emit<RaiseStatic>(
        0,
        PyExc_TypeError,
        "cannot 'yield from' a coroutine object in a non-coroutine generator",
        tc.frame);
  }

  tc.block = next_block;

  BasicBlock* slow_path = cfg.allocateBlock();
  Register* iter_out = allocateTemp();
  tc.emit<CondBranchCheckType>(iter_in, TGen, nop_block, slow_path);

  tc.block = slow_path;
  tc.emit<GetIter>(iter_out, iter_in, tc.frame);
  tc.emit<Branch>(done_block);

  tc.block = nop_block;
  tc.emit<RefineType>(iter_out, TGen, iter_in);
  tc.emit<Branch>(done_block);

  tc.block = done_block;
  tc.frame.stack.push(iter_out);
}

void HIRBuilder::emitUnpackEx(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  int oparg = bc_instr.oparg();
  int arg_before = oparg & 0xff;
  int arg_after = oparg >> 8;

  auto& stack = tc.frame.stack;
  Register* seq = stack.pop();

  Register* tuple = allocateTemp();
  tc.emit<UnpackExToTuple>(tuple, seq, arg_before, arg_after, tc.frame);

  int total_args = arg_before + arg_after + 1;
  for (int i = total_args - 1; i >= 0; i--) {
    Register* item = allocateTemp();
    tc.emit<LoadTupleItem>(item, tuple, i);
    stack.push(item);
  }
}

void HIRBuilder::emitUnpackSequence(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* seq = stack.top();

  if (canUseSpecializedOpcode(tc, bc_instr)) {
    switch (bc_instr.specializedOpcode()) {
      case UNPACK_SEQUENCE_LIST:
        emitSpecializedOpcodeGuard(tc, bc_instr, seq, TListExact);
        break;
      case UNPACK_SEQUENCE_TUPLE:
      case UNPACK_SEQUENCE_TWO_TUPLE:
        emitSpecializedOpcodeGuard(tc, bc_instr, seq, TTupleExact);
        break;
      default:
        break;
    }
  }

  int count = bc_instr.oparg();

  // Determine whether the slow path (iterator protocol) is needed.
  // When the type is statically known to be tuple or list (and list is
  // not disabled for free-threading), we can skip the slow path entirely.
  bool needs_slow_path =
      !seq->isA(TTupleExact) && (kFreeThreadedBuild || !seq->isA(TListExact));

  TranslationContext deopt_path{cfg.allocateBlock(), tc.frame};
  deopt_path.frame.cur_instr_offs = bc_instr.baseOffset();
  deopt_path.emitSnapshot();
  Deopt* deopt = deopt_path.emit<Deopt>();
  deopt->setGuiltyReg(seq);
  deopt->setDescr(DeoptDescr::kUnpackSequence);

  BasicBlock* fast_path = cfg.allocateBlock();
  BasicBlock* list_check_path = cfg.allocateBlock();
  BasicBlock* list_fast_path = cfg.allocateBlock();
  BasicBlock* tuple_fast_path = cfg.allocateBlock();
  Register* list_mem = allocateTemp();
  stack.pop();

  // When the slow path is needed, we pre-allocate output registers shared
  // between the fast and slow paths. Both paths write to the same items[]
  // registers (at runtime exactly one path executes), and then branch to
  // done_path where the items are pushed to the stack.
  BasicBlock* slow_path = needs_slow_path ? cfg.allocateBlock() : nullptr;
  BasicBlock* done_path = needs_slow_path ? cfg.allocateBlock() : nullptr;
  std::vector<Register*> items;
  if (needs_slow_path) {
    items.resize(count);
    for (int i = 0; i < count; i++) {
      items[i] = allocateTemp();
    }
  }

  // TODO: The manual type checks and branches should go away once we get
  // PGO support to be able to optimize to known types.

  if (seq->isA(TTupleExact)) {
    tc.emit<Branch>(tuple_fast_path);
  } else if (seq->isA(TListExact)) {
    // TODO(T255264577). Enable this again. See P2169677587.
    if constexpr (kFreeThreadedBuild) {
      tc.emit<Branch>(slow_path);
    } else {
      tc.emit<Branch>(list_fast_path);
    }
  } else {
    tc.emit<CondBranchCheckType>(
        seq, TTupleExact, tuple_fast_path, list_check_path);

    tc.block = list_check_path;
    // TODO(T255264577). Enable this again. See P2169677587.
    if constexpr (kFreeThreadedBuild) {
      tc.emit<Branch>(slow_path);
    } else {
      tc.emit<CondBranchCheckType>(seq, TListExact, list_fast_path, slow_path);
    }
  }

  tc.block = tuple_fast_path;
  Register* tuple_seq = allocateTemp();
  Register* offset_reg = allocateTemp();
  tc.emit<RefineType>(tuple_seq, TTupleExact, seq);
  tc.emit<LoadConst>(
      offset_reg, Type::fromCInt(offsetof(PyTupleObject, ob_item), TCInt64));
  tc.emit<LoadFieldAddress>(list_mem, tuple_seq, offset_reg);
  tc.emit<Branch>(fast_path);

  tc.block = list_fast_path;
  Register* list_seq = allocateTemp();
  tc.emit<RefineType>(list_seq, TListExact, seq);
  tc.emit<LoadField>(
      list_mem, list_seq, "ob_item", offsetof(PyListObject, ob_item), TCPtr);
  tc.emit<Branch>(fast_path);

  tc.block = fast_path;

  Register* fast_seq = allocateTemp();
  Register* seq_size = allocateTemp();
  Register* target_size = allocateTemp();
  Register* is_equal = allocateTemp();
  tc.emit<RefineType>(fast_seq, TListExact | TTupleExact, seq);
  tc.emit<LoadVarObjectSize>(seq_size, fast_seq);
  tc.emit<LoadConst>(target_size, Type::fromCInt(count, TCInt64));
  tc.emit<PrimitiveCompare>(
      is_equal, PrimitiveCompareOp::kEqual, seq_size, target_size);
  fast_path = cfg.allocateBlock();
  tc.emit<CondBranch>(is_equal, fast_path, deopt_path.block);
  tc.block = fast_path;

  Register* idx_reg = allocateTemp();
  if (needs_slow_path) {
    // Write to pre-allocated items[] registers shared with the slow path.
    for (int idx = count - 1; idx >= 0; --idx) {
      tc.emit<LoadConst>(idx_reg, Type::fromCInt(idx, TCInt64));
      tc.emit<LoadArrayItem>(
          items[idx], list_mem, idx_reg, fast_seq, 0, TObject);
    }
    tc.emit<Branch>(done_path);

    // Slow path: use the iterator protocol for arbitrary iterable types.
    // Allocate stack space for the items array and call the runtime helper
    // to fill it. Then load items from the stack array using LoadArrayItem.
    tc.block = slow_path;
    Register* stack_array = allocateTemp();
    tc.emit<ReserveStack>(stack_array, count);
    Register* result = allocateTemp();
    tc.emit<UnpackSequence>(result, seq, stack_array, count);
    tc.emit<CheckNeg>(result, result, tc.frame);
    Register* slow_idx = allocateTemp();
    for (int i = 0; i < count; i++) {
      tc.emit<LoadConst>(slow_idx, Type::fromCInt(i, TCInt64));
      // Items in the stack array are new references from PyIter_Next,
      // so we use borrowed=false to indicate the loaded values are owned.
      tc.emit<LoadArrayItem>(
          items[i], stack_array, slow_idx, seq, 0, TObject, false);
    }
    tc.emit<Branch>(done_path);

    // Both paths wrote to the same pre-allocated items[] registers.
    // Push them to the stack in reverse order (TOS = first element).
    tc.block = done_path;
    for (int i = count - 1; i >= 0; --i) {
      stack.push(items[i]);
    }
  } else {
    // No slow path: push items directly to the stack (original behavior).
    for (int idx = count - 1; idx >= 0; --idx) {
      Register* item = allocateTemp();
      tc.emit<LoadConst>(idx_reg, Type::fromCInt(idx, TCInt64));
      tc.emit<LoadArrayItem>(item, list_mem, idx_reg, seq, 0, TObject);
      stack.push(item);
    }
  }
}

void HIRBuilder::emitSetupFinally(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BCOffset handler_off =
      bc_instr.nextInstrOffset() + BCIndex{bc_instr.oparg()}.asOffset();
  int stack_level = tc.frame.stack.size();
  tc.frame.block_stack.push(
      ExecutionBlock{SETUP_FINALLY, handler_off, stack_level});
}

void HIRBuilder::emitAsyncForHeaderYieldFrom(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* out = allocateTemp();
  emitYieldFrom(cfg, tc, out, /*handle_stop_async_iteration=*/true);

  BasicBlock* yf_cont_block = getBlockAtOff(bc_instr.nextInstrOffset());
  BCOffset handler_off{tc.frame.block_stack.top().handler_off};
  BasicBlock* yf_done_block = getBlockAtOff(handler_off);
  tc.emit<CondBranchIterNotDone>(out, yf_cont_block, yf_done_block);
}

void HIRBuilder::emitReturn(
    TranslationContext& tc,
    Register* value,
    Type type) {
  if (code_->co_flags & kCoFlagsAnyGenerator) {
    // CPython releases a generator's locals from gen_clear_frame(), which runs
    // after gi_frame_state has been set, so a __del__ triggered by that
    // release always sees a closed generator.  Reproduce that ordering: mark
    // the frame finished, then keep every local alive across the mark with
    // UseObj so that refcount insertion puts their Decrefs after it rather
    // than at whatever point in the body each local happened to die.
    tc.emit<EndGeneratorFrame>();
    for (Register* local : tc.frame.localsplus) {
      tc.emit<UseObj>(local);
    }
  }
  tc.emit<Return>(value, type);
}

void HIRBuilder::emitEndAsyncFor(TranslationContext& tc) {
  // Pop finally block and discard exhausted async iterator.
  const ExecutionBlock& b = tc.frame.block_stack.top();
  JIT_CHECK(
      static_cast<int>(tc.frame.stack.size()) == b.stack_level,
      "Bad stack depth in END_ASYNC_FOR: block stack expects {}, stack is {}",
      b.stack_level,
      tc.frame.stack.size());
  tc.frame.block_stack.pop();
  tc.frame.stack.pop();
}

void HIRBuilder::emitGetAIter(TranslationContext& tc) {
  Register* obj = tc.frame.stack.pop();
  Register* out = allocateTemp();
  tc.emit<GetAIter>(out, obj, tc.frame);
  tc.frame.stack.push(out);
}

void HIRBuilder::emitGetANext(TranslationContext& tc) {
  Register* obj = tc.frame.stack.top();
  Register* out = allocateTemp();
  tc.emit<GetANext>(out, obj, tc.frame);
  tc.frame.stack.push(out);
  if constexpr (PY_VERSION_HEX >= 0x03100000) {
    // 3.16 GET_ANEXT pushes the SEND null/None slots itself.
    emitPushNull(tc);
    Register* none = allocateTemp();
    tc.emit<LoadConst>(none, Type::fromObject(Py_None));
    tc.frame.stack.push(none);
  }
}

Register* HIRBuilder::emitSetupWithCommon(
    TranslationContext& tc,
    PyObject* enter_id,
    PyObject* exit_id,
    bool is_async) {
  // Load the enter and exit attributes from the manager, push exit, and return
  // the result of calling enter().
  auto& stack = tc.frame.stack;
  Register* manager = stack.pop();
  Register* enter = allocateTemp();
  Register* exit = allocateTemp();
  tc.emit<LoadAttrSpecial>(
      enter,
      manager,
      enter_id,
      is_async
          ? "'%.200s' object does not support the asynchronous context manager "
            "protocol"
          : "'%.200s' object does not support the context manager protocol",
      tc.frame);
  tc.emit<LoadAttrSpecial>(
      exit,
      manager,
      exit_id,
      is_async
          ? "'%.200s' object does not support the asynchronous context manager "
            "protocol (missed __aexit__ method)"
          : "'%.200s' object does not support the context manager protocol "
            "(missed __exit__ method)",
      tc.frame);
  stack.push(exit);

  Register* enter_result = allocateTemp();
  auto call = tc.emit<VectorCall>(1, enter_result, CallFlags::None);
  call->setFrameState(tc.frame);
  call->setOperand(0, enter);
  return enter_result;
}

void HIRBuilder::emitBeforeWith(
    TranslationContext& tc,
    [[maybe_unused]] const jit::BytecodeInstruction& bc_instr) {
  if (bc_instr.opcode() == BEFORE_ASYNC_WITH) {
    tc.frame.stack.push(
        emitSetupWithCommon(tc, &_Py_ID(__aenter__), &_Py_ID(__aexit__), true));
  } else {
    tc.frame.stack.push(
        emitSetupWithCommon(tc, &_Py_ID(__enter__), &_Py_ID(__exit__), false));
  }
}

void HIRBuilder::emitSetupAsyncWith(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  // The finally block should be above the result of __aenter__.
  Register* top = tc.frame.stack.pop();
  emitSetupFinally(tc, bc_instr);
  tc.frame.stack.push(top);
}

void HIRBuilder::emitSetupWith(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  Register* enter_result =
      emitSetupWithCommon(tc, &_Py_ID(__aenter__), &_Py_ID(__aexit__), true);
  emitSetupFinally(tc, bc_instr);
  tc.frame.stack.push(enter_result);
}

void HIRBuilder::emitLoadField(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> descr = constArg(bc_instr);
  const FieldInfo* field = preloader_.fieldInfo(descr);
  if (field == nullptr) {
    BUILDER_THROW("LOAD_FIELD: Can't find field for descr {}", repr(descr));
  }

  Register* receiver = tc.frame.stack.pop();
  Register* result = allocateTemp();
  tc.emit<LoadField>(
      result, receiver, field->name_str, field->offset, field->type);
  if (field->type.couldBe(TNullptr)) {
    CheckField* cf = tc.emit<CheckField>(result, result, field->name, tc.frame);
    cf->setGuiltyReg(receiver);
  }
  tc.frame.stack.push(result);
}

void HIRBuilder::emitStoreField(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> descr = constArg(bc_instr);
  const FieldInfo* field = preloader_.fieldInfo(descr);
  if (field == nullptr) {
    BUILDER_THROW("STORE_FIELD: Can't find field for descr {}", repr(descr));
  }

  Register* receiver = tc.frame.stack.pop();
  Register* value = tc.frame.stack.pop();
  Register* previous = allocateTemp();
  if (field->type <= TPrimitive) {
    Register* converted = allocateTemp();
    tc.emit<LoadConst>(previous, TNullptr);
    tc.emit<PrimitiveConvert>(converted, value, field->type);
    value = converted;
  } else {
    tc.emit<LoadField>(
        previous, receiver, field->name_str, field->offset, field->type, false);
  }
  tc.emit<StoreField>(
      receiver, field->name_str, field->offset, value, field->type, previous);
}

void HIRBuilder::emitCast(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> descr = constArg(bc_instr);
  const OwnedType* preloaded_type = preloader_.preloadedType(descr);
  if (preloaded_type == nullptr) {
    BUILDER_THROW("CAST: Can't find type for type descr {}", repr(descr));
  }

  Register* value = tc.frame.stack.pop();
  Register* result = allocateTemp();
  tc.emit<Cast>(
      result,
      value,
      preloaded_type->type,
      preloaded_type->optional,
      preloaded_type->exact,
      tc.frame);
  tc.frame.stack.push(result);
}

void HIRBuilder::emitTpAlloc(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  BorrowedRef<> descr = constArg(bc_instr);
  const OwnedType* type = preloader_.preloadedType(descr);
  if (type == nullptr) {
    BUILDER_THROW("TP_ALLOC: Cannot find type for descr {}", repr(descr));
  }
  if (type->optional) {
    BUILDER_THROW(
        "Cannot use optional {} type for TP_ALLOC", type->type->tp_name);
  }

  Register* result = allocateTemp();
  tc.emit<TpAlloc>(result, type->type, tc.frame);
  tc.frame.stack.push(result);
}

void HIRBuilder::emitImportFrom(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* module = stack.top();
  Register* res = allocateTemp();
  auto import_it = preloaded_imports_.find(module);
  if (import_it == preloaded_imports_.end()) {
    tc.emit<ImportFrom>(res, module, bc_instr.oparg(), tc.frame);
    stack.push(res);
    return;
  }

  const PreloadedImport& import = *import_it->second;
  const PreloadedImportMember* member = nullptr;
  for (const auto& candidate : import.from_members) {
    if (candidate.name_idx == bc_instr.oparg()) {
      member = &candidate;
      break;
    }
  }
  if (member == nullptr) {
    tc.emit<ImportFrom>(res, module, bc_instr.oparg(), tc.frame);
    stack.push(res);
    return;
  }

  tc.emit<Snapshot>(tc.frame);
  auto module_guard =
      tc.emit<GuardIs>(module, import.returned_module.expected, module);
  module_guard->setDescr(
      DeoptDescr::kImportFromModule,
      PyTuple_GET_ITEM(code_->co_names, import.name_idx),
      *env_);
  tc.emit<LoadGlobalCached>(
      res,
      code_,
      import.source_module_dict,
      import.source_module_dict,
      static_cast<int>(member->name_idx),
      member->value.cache);
  BorrowedRef<PyUnicodeObject> member_name{
      PyTuple_GET_ITEM(code_->co_names, member->name_idx)};
  BorrowedRef<> value = member->value.expected;
  if (shouldPinGlobalValue(value)) {
    auto member_guard = tc.emit<GuardIs>(res, value, res);
    member_guard->setDescr(DeoptDescr::kImportFrom, member_name, *env_);
  } else {
    auto member_guard = tc.emit<Guard>(res, tc.frame);
    member_guard->setDescr(DeoptDescr::kImportFrom, member_name, *env_);
    tc.emit<RefineType>(res, TObject, res);
  }
  stack.push(res);
}

// Adjusts the oparg for import name to be the name index.
int importNameIdx(int oparg) {
  if constexpr (PY_VERSION_HEX >= 0x030F0000) {
    return oparg >> 2;
  } else {
    return oparg;
  }
}

void HIRBuilder::emitImportName(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  FrameState pre_op_frame{tc.frame};
  Register* fromlist = stack.pop();
  Register* level = stack.pop();
  Register* res = allocateTemp();
  const PreloadedImport* import =
      preloader_.preloadedImport(bc_instr.baseOffset());
  if (import == nullptr) {
    if (bc_instr.opcode() == EAGER_IMPORT_NAME) {
      tc.emit<EagerImportName>(
          res, bc_instr.oparg(), fromlist, level, tc.frame);
    } else {
      tc.emit<ImportName>(
          res, importNameIdx(bc_instr.oparg()), fromlist, level, tc.frame);
    }
    stack.push(res);
    return;
  }

  int name_idx = static_cast<int>(import->name_idx);
  Register* importer = allocateTemp();
  tc.emit<LoadGlobalCached>(
      importer,
      code_,
      preloader_.builtins(),
      preloader_.builtins(),
      name_idx,
      import->import_func.cache);

  Register* full_module = allocateTemp();
  tc.emit<LoadGlobalCached>(
      full_module,
      code_,
      import->modules,
      import->modules,
      name_idx,
      import->full_module.cache);

  bool returned_is_full =
      import->returned_module.cache == import->full_module.cache &&
      import->returned_module.expected == import->full_module.expected;
  Register* returned_module = full_module;
  if (!returned_is_full) {
    returned_module = res;
    tc.emit<LoadGlobalCached>(
        returned_module,
        code_,
        import->modules,
        import->modules,
        name_idx,
        import->returned_module.cache);
  }

  tc.emit<Snapshot>(pre_op_frame);
  auto importer_guard =
      tc.emit<GuardIs>(importer, import->import_func.expected, importer);
  importer_guard->setDescr(DeoptDescr::kImportName);
  auto full_module_guard =
      tc.emit<GuardIs>(full_module, import->full_module.expected, full_module);
  full_module_guard->setDescr(
      DeoptDescr::kImportNameFull,
      PyTuple_GET_ITEM(code_->co_names, import->name_idx),
      *env_);
  if (!returned_is_full) {
    auto returned_module_guard = tc.emit<GuardIs>(
        returned_module, import->returned_module.expected, returned_module);
    returned_module_guard->setDescr(
        DeoptDescr::kImportNameReturned,
        PyTuple_GET_ITEM(code_->co_names, import->name_idx),
        *env_);
  }

  if (returned_is_full) {
    tc.emit<Assign>(res, returned_module);
  }
  preloaded_imports_.emplace(res, import);
  stack.push(res);
}

void HIRBuilder::emitRaiseVarargs(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  int oparg = bc_instr.oparg();
  bool unhandled = oparg <= 2 && tc.frame.inlineDepth() == 0 &&
      (code_->co_flags & kCoFlagsAnyGenerator) == 0 &&
      tc.frame.block_stack.isEmpty() && preloader_.returnType() == TObject &&
      !bytecodeIndexInExceptionHandler(
                       code_.get(), bc_instr.opcodeIndex().value());
  if (!unhandled) {
    tc.emit<Raise>(tc.frame);
    return;
  }
  auto& stack = tc.frame.stack;
  Register* cause = nullptr;
  Register* exc = nullptr;
  if (oparg == 2) {
    cause = stack.top();
    exc = stack.top(1);
  } else if (oparg == 1) {
    exc = stack.top();
  }
  Register* nullp = allocateTemp();
  tc.emit<LoadConst>(nullp, TNullptr);
  if (exc == nullptr) {
    exc = nullp;
  }
  if (cause == nullptr) {
    cause = nullp;
  }
  auto* raise_call = tc.emit<CallStaticRetVoid>(
      2, reinterpret_cast<void*>(rt::doRaise), "doRaise");
  raise_call->setOperand(0, exc);
  raise_call->setOperand(1, cause);
  tc.emit<RaiseUnhandled>(tc.frame);
}

void HIRBuilder::emitYieldFrom(
    CFG& cfg,
    TranslationContext& tc,
    Register* out,
    bool handle_stop_async_iteration) {
  auto& stack = tc.frame.stack;
  // Stack: [..., iter, send_value]
  auto iter = stack.top(1);

  if (code_->co_flags & CO_COROUTINE) {
    tc.emit<SetCurrentAwaiter>(iter);
  }

  BasicBlock* send_bb = cfg.allocateBlock();
  BasicBlock* yield_bb = cfg.allocateBlock();
  BasicBlock* done_bb = cfg.allocateBlock();

  tc.emit<Branch>(send_bb);

  // --- send_block: merge point for initial entry and yield back-edge ---
  TranslationContext send_tc{send_bb, tc.frame};
  auto send_value = send_tc.frame.stack.pop();
  auto iter_reg = send_tc.frame.stack.top();
  // Reuse send_value as the output so SSAify creates a proper Phi at this
  // merge point (send_value is defined on both the initial and back-edge
  // paths).
  auto send = send_tc.emit<Send>(
      send_value,
      iter_reg,
      send_value,
      send_tc.frame,
      handle_stop_async_iteration);
  auto is_done = allocateTemp();
  send->setOutput(1, is_done);
  send_tc.frame.stack.push(send_value);
  send_tc.emit<CondBranch>(is_done, done_bb, yield_bb);

  // --- yield_block: yield the intermediate value, loop back ---
  TranslationContext yield_tc{yield_bb, send_tc.frame};
  yield_tc.frame.stack.pop();
  auto* yv = yield_tc.emit<YieldValue>(send_value, send_value, yield_tc.frame);
  yv->setYieldFromIter(yield_tc.frame.stack.top()); // iter
  yield_tc.frame.stack.push(send_value);
  yield_tc.emit<Branch>(send_bb);

  // --- done_block: pop result and iter, push final result ---
  TranslationContext done_tc{done_bb, send_tc.frame};
  auto final_result = done_tc.frame.stack.pop();
  done_tc.frame.stack.pop(); // pop iter

  if (out != final_result) {
    done_tc.emit<Assign>(out, final_result);
  }
  done_tc.frame.stack.push(out);

  // Continue from done_block
  tc.block = done_bb;
  tc.frame = done_tc.frame;
}

void HIRBuilder::emitYieldValue(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  auto in = stack.pop();
  auto out = allocateTemp();
  if (code_->co_flags & CO_ASYNC_GENERATOR) {
    tc.emitChecked<CallCFunc>(
        1,
        out,
        CallCFunc::Func::kCix_PyAsyncGenValueWrapperNew,
        std::vector<Register*>{in});
    in = out;
    out = allocateTemp();
  }
  if constexpr (PY_VERSION_HEX < 0x030E0000) {
    auto next_bc =
        BytecodeInstruction{code_, tc.frame.cur_instr_offs}.nextInstr();

    // This mirrors what _PyGen_yf() does. I assume the RESUME oparg exists
    // primarily for this check - values 2 and 3 indicate a "yield from" and
    // "await" respectively.
    if (next_bc.opcode() == RESUME && next_bc.oparg() >= 2) {
      auto* yv = tc.emit<YieldValue>(out, in, tc.frame);
      yv->setYieldFromIter(stack.top());
    } else {
      tc.emit<YieldValue>(out, in, tc.frame);
    }
  } else {
    if (bc_instr.oparg() == 1) {
      auto* yv = tc.emit<YieldValue>(out, in, tc.frame);
      // In 3.15, PUSH_NULL adds a loop index between the sub-iterator and
      // the yield value. The sub-iterator is one below the top.
      if constexpr (PY_VERSION_HEX >= 0x030F0000) {
        yv->setYieldFromIter(stack.top(1));
      } else {
        yv->setYieldFromIter(stack.top());
      }
    } else {
      JIT_THROW_IF(
          bc_instr.oparg() != 0,
          "Invalid YIELD_VALUE oparg {}",
          bc_instr.oparg());
      tc.emit<YieldValue>(out, in, tc.frame);
    }
  }
  stack.push(out);
}

void HIRBuilder::emitGetAwaitable(
    CFG& cfg,
    TranslationContext& tc,
    BytecodeInstruction bc_instr) {
  OperandStack& stack = tc.frame.stack;
  Register* iterable = stack.pop();
  Register* iter = allocateTemp();

  // Most work is done by existing JitPyCoro_GetAwaitableIter() utility.
  tc.emit<CallCFunc>(
      1,
      iter,
      CallCFunc::Func::kJitCoro_GetAwaitableIter,
      std::vector<Register*>{iterable});

  bool error_aenter = bc_instr.oparg() == 1;
  bool error_aexit = bc_instr.oparg() == 2;
  if (error_aenter || error_aexit) {
    BasicBlock* error_block = cfg.allocateBlock();
    BasicBlock* ok_block = cfg.allocateBlock();
    tc.emit<CondBranch>(iter, ok_block, error_block);
    tc.block = error_block;
    Register* type = allocateTemp();
    tc.emit<LoadField>(
        type, iterable, "ob_type", offsetof(PyObject, ob_type), TType);
    tc.emit<RaiseAwaitableError>(type, error_aenter, tc.frame);

    tc.block = ok_block;
    // TASK(T105038867): Remove once we have RefineTypeInsertion
    tc.emit<RefineType>(iter, TObject, iter);
  } else {
    tc.emit<CheckExc>(iter, iter, tc.frame);
  }

  // For coroutines only, runtime assert it isn't already awaiting by checking
  // if it has a sub-iterator using *Gen_yf().
  BasicBlock* block_assert_not_awaited_coro = cfg.allocateBlock();
  BasicBlock* block_done = cfg.allocateBlock();
  BasicBlock* block_check_coro = cfg.allocateBlock();

  auto our_coro_type =
      Type::fromTypeExact(cinderx::getModuleState()->coro_type);
  auto coro_type = Type::fromTypeExact(&PyCoro_Type);

  tc.emit<CondBranchCheckType>(
      iter, our_coro_type, block_assert_not_awaited_coro, block_check_coro);
  tc.block = block_check_coro;
  tc.emit<CondBranchCheckType>(
      iter, coro_type, block_assert_not_awaited_coro, block_done);
  Register* yf = allocateTemp();
  tc.block = block_assert_not_awaited_coro;
  Register* coro_iter = allocateTemp();
  tc.emit<RefineType>(coro_iter, our_coro_type | coro_type, iter);
  tc.emit<CallCFunc>(
      1, yf, CallCFunc::Func::kJitGen_yf, std::vector<Register*>{coro_iter});
  BasicBlock* block_coro_already_awaited = cfg.allocateBlock();
  tc.emit<CondBranch>(yf, block_coro_already_awaited, block_done);
  tc.block = block_coro_already_awaited;
  tc.emit<RaiseStatic>(
      0, PyExc_RuntimeError, "coroutine is being awaited already", tc.frame);

  stack.push(iter);

  tc.block = block_done;
  if constexpr (PY_VERSION_HEX >= 0x03100000) {
    // 3.16 GET_AWAITABLE pushes the SEND null/None slots itself.
    emitPushNull(tc);
    Register* none = allocateTemp();
    tc.emit<LoadConst>(none, Type::fromObject(Py_None));
    stack.push(none);
  }
}

void HIRBuilder::emitBuildString(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto num_operands = bc_instr.oparg();
  tc.emitVariadic<BuildString>(*env_, num_operands);
}

#if PY_VERSION_HEX < 0x03100000
// 3.16 removed `FORMAT_VALUE` and the `FVS_*` macros; f-strings are
// `CONVERT_VALUE` followed by `FORMAT_SIMPLE` / `FORMAT_WITH_SPEC`.
void HIRBuilder::emitFormatValue(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto oparg = bc_instr.oparg();

  int have_fmt_spec = (oparg & FVS_MASK) == FVS_HAVE_SPEC;
  Register* fmt_spec;
  if (have_fmt_spec) {
    fmt_spec = tc.frame.stack.pop();
  } else {
    fmt_spec = allocateTemp();
    tc.emit<LoadConst>(fmt_spec, TNullptr);
  }
  Register* value = tc.frame.stack.pop();
  Register* dst = allocateTemp();
  int which_conversion = oparg & FVC_MASK;

  tc.emit<FormatValue>(dst, fmt_spec, value, which_conversion, tc.frame);
  tc.frame.stack.push(dst);
}
#endif

void HIRBuilder::emitFormatWithSpec(TranslationContext& tc) {
  OperandStack& stack = tc.frame.stack;
  Register* fmt_spec = stack.pop();
  Register* value = stack.pop();
  Register* out = allocateTemp();
  tc.emit<FormatWithSpec>(out, value, fmt_spec, tc.frame);
  stack.push(out);
}

void HIRBuilder::emitMapAdd(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto oparg = bc_instr.oparg();
  auto& stack = tc.frame.stack;
  auto value = stack.pop();
  auto key = stack.pop();

  auto map = stack.peek(oparg);

  auto result = allocateTemp();
  tc.emit<SetDictItem>(result, map, key, value, tc.frame);
}

void HIRBuilder::emitSetAdd(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto oparg = bc_instr.oparg();
  auto& stack = tc.frame.stack;

  auto* v = stack.pop();
  auto* set = stack.peek(oparg);

  auto result = allocateTemp();
  tc.emit<SetSetItem>(result, set, v, tc.frame);
}

void HIRBuilder::emitSetUpdate(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto oparg = bc_instr.oparg();
  auto& stack = tc.frame.stack;
  auto* iterable = stack.pop();
  auto* set = stack.peek(oparg);
  auto result = allocateTemp();
  tc.emit<SetUpdate>(result, set, iterable, tc.frame);
}

void HIRBuilder::emitMatchMappingSequence(
    CFG& cfg,
    TranslationContext& tc,
    uint64_t tf_flag) {
  Register* top = tc.frame.stack.top();
  auto type = allocateTemp();
  tc.emit<LoadField>(type, top, "ob_type", offsetof(PyObject, ob_type), TType);
  auto tp_flags = allocateTemp();
  tc.emit<LoadField>(
      tp_flags, type, "tp_flags", offsetof(PyTypeObject, tp_flags), TCUInt64);
  auto flag = allocateTemp();
  tc.emit<LoadConst>(flag, Type::fromCUInt(tf_flag, TCUInt64));

  auto and_result = allocateTemp();
  tc.emit<IntBinaryOp>(and_result, BinaryOpKind::kAnd, tp_flags, flag);

  auto true_block = cfg.allocateBlock();
  auto false_block = cfg.allocateBlock();
  tc.emit<CondBranch>(and_result, true_block, false_block);

  auto result = allocateTemp();
  tc.block = true_block;
  tc.emit<LoadConst>(result, Type::fromObject(Py_True));
  auto done = cfg.allocateBlock();
  tc.emit<Branch>(done);

  tc.block = false_block;
  tc.emit<LoadConst>(result, Type::fromObject(Py_False));
  tc.emit<Branch>(done);

  tc.block = done;

  tc.frame.stack.push(result);
}

void HIRBuilder::emitMatchClass(
    CFG& cfg,
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* names = stack.pop();
  Register* type = stack.pop();
  Register* subject = stack.pop();
  auto oparg = bc_instr.oparg();

  auto nargs = allocateTemp();
  tc.emit<LoadConst>(nargs, Type::fromCUInt(oparg, TCUInt64));

  auto attrs_tuple = allocateTemp();
  tc.emit<MatchClass>(attrs_tuple, subject, type, nargs, names);
  tc.emit<RefineType>(attrs_tuple, TOptTupleExact, attrs_tuple);

  Register* tuple_or_none = allocateTemp();
  stack.push(tuple_or_none);

  auto true_block = cfg.allocateBlock();
  auto false_block = cfg.allocateBlock();
  auto done = cfg.allocateBlock();

  tc.emit<CondBranch>(attrs_tuple, true_block, false_block);
  tc.block = true_block;
  tc.emit<RefineType>(tuple_or_none, TTupleExact, attrs_tuple);
  tc.emit<Branch>(done);

  tc.block = false_block;
  tc.emit<CheckErrOccurred>(tc.frame);
  Register* none = allocateTemp();
  tc.emit<LoadConst>(none, Type::fromObject(Py_None));
  tc.emit<Assign>(tuple_or_none, none);
  tc.emit<Branch>(done);

  tc.block = done;
}

void HIRBuilder::emitMatchKeys(CFG& cfg, TranslationContext& tc) {
  auto& stack = tc.frame.stack;
  Register* keys = stack.top();
  Register* subject = stack.top(1);

  auto values_or_none = allocateTemp();
  tc.emit<MatchKeys>(values_or_none, subject, keys, tc.frame);
  stack.push(values_or_none);

  auto none = allocateTemp();
  tc.emit<LoadConst>(none, Type::fromObject(Py_None));
  auto is_none = allocateTemp();
  tc.emit<PrimitiveCompare>(
      is_none, PrimitiveCompareOp::kEqual, values_or_none, none);

  auto true_block = cfg.allocateBlock();
  auto false_block = cfg.allocateBlock();
  auto done = cfg.allocateBlock();

  tc.emit<CondBranch>(is_none, true_block, false_block);
  tc.block = true_block;
  tc.emit<RefineType>(values_or_none, TNoneType, values_or_none);
  tc.emit<Branch>(done);

  tc.block = false_block;
  tc.emit<RefineType>(values_or_none, TTupleExact, values_or_none);
  tc.emit<Branch>(done);
  tc.block = done;
}

void HIRBuilder::emitDictUpdate(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register* update = stack.pop();
  Register* dict = stack.top(bc_instr.oparg() - 1);
  Register* out = allocateTemp();
  tc.emit<DictUpdate>(out, dict, update, tc.frame);
}

void HIRBuilder::emitDictMerge(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  auto& stack = tc.frame.stack;
  Register *dict, *func;
  if constexpr (PY_VERSION_HEX < 0x030E0000) {
    dict = stack.top(bc_instr.oparg());
    func = stack.top(bc_instr.oparg() + 2);
  } else {
    // According to bytecodes.c, at this point on the stack we have:
    //  update (top of the stack)
    //  unused[oparg - 1]
    //  dict
    //  unused
    //  unused
    //  callable
    // codegen.c only emits oparg 1, but CPython accepts any oparg >= 1.
    JIT_THROW_IF(
        bc_instr.oparg() < 1 ||
            static_cast<size_t>(bc_instr.oparg()) + 3 >= stack.size(),
        "Invalid DICT_MERGE oparg {}",
        bc_instr.oparg());
    dict = stack.top(bc_instr.oparg());
    func = stack.top(bc_instr.oparg() + 3);
  }
  Register* update = stack.pop();
  Register* out = allocateTemp();
  tc.emit<DictMerge>(out, dict, update, func, tc.frame);
}

void HIRBuilder::emitSend(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  OperandStack& stack = tc.frame.stack;
  Register* value_out = stack.pop();
  Register* iter;
  if constexpr (PY_VERSION_HEX >= 0x030F0000) {
    iter = stack.top(1);
  } else {
    iter = stack.top();
  }
  Register* value_in = allocateTemp();
  Register* is_done = allocateTemp();
  tc.emit<Send>(value_in, iter, value_out, tc.frame)->setOutput(1, is_done);
  stack.push(value_in);
  BasicBlock* done_block = getBlockAtOff(bc_instr.getJumpTarget());
  BasicBlock* continue_block = getBlockAtOff(bc_instr.nextInstrOffset());
  tc.emit<CondBranch>(is_done, done_block, continue_block);
}

void HIRBuilder::emitBuildInterpolation(
    [[maybe_unused]] TranslationContext& tc,
    [[maybe_unused]] const jit::BytecodeInstruction& bc_instr) {
#if PY_VERSION_HEX >= 0x030E0000
  OperandStack& stack = tc.frame.stack;
  auto oparg = bc_instr.oparg();
  int conversion = oparg >> 2;

  Register* format;
  if (oparg & 1) {
    format = stack.pop();
  } else {
    PyObject* empty = &_Py_STR(empty);
    format = allocateTemp();
    tc.emit<LoadConst>(format, Type::fromObject(empty));
  }

  Register* str = stack.pop();
  Register* value = stack.pop();
  Register* out = allocateTemp();
  tc.emit<BuildInterpolation>(out, value, str, format, conversion, tc.frame);
  stack.push(out);
#endif
}

void HIRBuilder::emitBuildTemplate(TranslationContext& tc) {
  OperandStack& stack = tc.frame.stack;
  Register* interpolations = stack.pop();
  Register* strings = stack.pop();
  Register* out = allocateTemp();
  tc.emit<BuildTemplate>(out, strings, interpolations, tc.frame);
  stack.push(out);
}

void HIRBuilder::emitConvertValue(
    TranslationContext& tc,
    const jit::BytecodeInstruction& bc_instr) {
  OperandStack& stack = tc.frame.stack;
  Register* value = stack.pop();
  Register* out = allocateTemp();
  tc.emit<ConvertValue>(out, value, bc_instr.oparg(), tc.frame);
  stack.push(out);
}

void HIRBuilder::emitFormatSimple(CFG& cfg, TranslationContext& tc) {
  OperandStack& stack = tc.frame.stack;
  Register* value = stack.pop();

  BasicBlock* done_block = cfg.allocateBlock();
  BasicBlock* do_fmt_block = cfg.allocateBlock();
  BasicBlock* pass_through_block = cfg.allocateBlock();

  tc.emit<CondBranchCheckType>(
      value, TUnicodeExact, pass_through_block, do_fmt_block);
  Register* out = allocateTemp();

  tc.block = do_fmt_block;
  Register* fmt_spec = allocateTemp();
  tc.emit<LoadConst>(fmt_spec, TNullptr);
  tc.emit<FormatWithSpec>(out, value, fmt_spec, tc.frame);
  tc.emit<Branch>(done_block);

  tc.block = pass_through_block;
  tc.emit<RefineType>(out, TUnicodeExact, value);
  tc.emit<Branch>(done_block);

  tc.block = done_block;
  stack.push(out);
}

void HIRBuilder::emitLoadCommonConstant(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  Register* out = allocateTemp();
  tc.emit<LoadConst>(
      out, getContext()->typeForCommonConstant(bc_instr.oparg()));
  tc.frame.stack.push(out);
}

void HIRBuilder::emitLoadSpecial(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  OperandStack& stack = tc.frame.stack;
  Register* self = stack.pop();
  Register* method = allocateTemp();
  Register* null_or_self = allocateTemp();
  tc.emit<LoadSpecial>(method, self, bc_instr.oparg(), tc.frame)
      ->setOutput(1, null_or_self);
  stack.push(method);
  stack.push(null_or_self);
}

void HIRBuilder::emitSetFunctionAttribute(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  OperandStack& stack = tc.frame.stack;
  Register* func = stack.pop();
  Register* value = stack.pop();

  // Map the bytecode oparg to FunctionAttr enum
  FunctionAttr attr;
  switch (bc_instr.oparg()) {
    case MAKE_FUNCTION_DEFAULTS:
      attr = FunctionAttr::kDefaults;
      break;
    case MAKE_FUNCTION_KWDEFAULTS:
      attr = FunctionAttr::kKwDefaults;
      break;
    case MAKE_FUNCTION_ANNOTATIONS:
      attr = FunctionAttr::kAnnotations;
      break;
    case MAKE_FUNCTION_CLOSURE:
      attr = FunctionAttr::kClosure;
      break;
#if PY_VERSION_HEX >= 0x030E0000
    case MAKE_FUNCTION_ANNOTATE:
      attr = FunctionAttr::kAnnotate;
      break;
#endif
    default:
      BUILDER_THROW(
          "Unsupported SET_FUNCTION_ATTRIBUTE oparg: {}", bc_instr.oparg());
  }

  tc.emit<SetFunctionAttr>(value, func, attr);
#if PY_VERSION_HEX >= 0x030E0000
  if (attr == FunctionAttr::kAnnotate) {
    tc.emitChecked<CallCFunc>(
        1,
        allocateTemp(),
        CallCFunc::Func::kJitFunc_FixAnnotateQualname,
        std::vector<Register*>{func});
  }
#endif
  stack.push(func);
}

void HIRBuilder::emitLoadBuildClass(TranslationContext& tc) {
  Register* result = allocateTemp();
  Register* builtins = allocateTemp();
  Register* key = allocateTemp();
  tc.emit<LoadConst>(builtins, Type::fromObject(tc.frame.builtins));
  // Starting at the preloader the JIT seems to assume builtins will be a
  // dictionary, however I'm not sure there's any guarantee of this.
  Register* builtins_dict = allocateTemp();
  tc.emit<GuardType>(builtins_dict, TDictExact, builtins, tc.frame);
  tc.emit<LoadConst>(key, Type::fromObject(getContext()->strBuildClass()));
  tc.emit<DictSubscr>(result, builtins_dict, key, tc.frame);
  tc.frame.stack.push(result);
}

void HIRBuilder::emitStoreGlobal(
    TranslationContext& tc,
    const BytecodeInstruction& bc_instr) {
  Register* globals = allocateTemp();
  Register* key = allocateTemp();

  tc.emit<LoadConst>(globals, Type::fromObject(tc.frame.globals));
  // Starting at the preloader the JIT seems to assume globals will be a
  // dictionary, however I'm not sure there's any guarantee of this.
  Register* globals_dict = allocateTemp();
  tc.emit<GuardType>(globals_dict, TDictExact, globals, tc.frame);
  tc.emit<LoadConst>(
      key,
      Type::fromObject(PyTuple_GET_ITEM(code_->co_names, bc_instr.oparg())));
  Register* value = tc.frame.stack.pop();
  // Since 3.16 (gh-145855) `del name` is compiled as PUSH_NULL; STORE_GLOBAL,
  // where a NULL value performs the delete.
  if constexpr (PY_VERSION_HEX >= 0x03100000) {
    Instr* value_def = value->instr();
    if (value_def != nullptr && value_def->isLoadConst() &&
        static_cast<const LoadConst*>(value_def)->type() <= TNullptr) {
      tc.emit<DeleteGlobal>(globals_dict, key, tc.frame);
      return;
    }
  }
  Register* result = allocateTemp();
  tc.emit<SetDictItem>(result, globals_dict, key, value, tc.frame);
}

void HIRBuilder::insertRunPeriodicActivites(
    CFG& cfg,
    BasicBlock* check_block,
    BasicBlock* succ,
    const FrameState& frame) {
  TranslationContext check(check_block, frame);
  TranslationContext body(cfg.allocateBlock(), frame);
  if constexpr (kFreeThreadedBuild) {
    check.emit<AtQuiescentState>();
  }
  // Check if the eval breaker has been set
  Register* eval_breaker = allocateTemp();
  check.emit<LoadEvalBreaker>(eval_breaker);
  check.emit<CondBranch>(eval_breaker, body.block, succ);
  // If set, run periodic tasks
  body.emitSnapshot();
  body.emit<RunPeriodicTasks>(allocateTemp(), body.frame);
  body.emit<Branch>(succ);
}

void HIRBuilder::insertRunPeriodicActivitesForLoop(
    CFG& cfg,
    BasicBlock* loop_header) {
  auto snap = loop_header->entrySnapshot();
  JIT_CHECK(snap != nullptr, "block {} has no entry snapshot", loop_header->id);
  auto fs = snap->frameState();
  JIT_CHECK(
      fs != nullptr,
      "entry snapshot for block {} has no FrameState",
      loop_header->id);
  auto check_block = cfg.allocateBlock();
  loop_header->retargetPreds(check_block);
  insertRunPeriodicActivites(cfg, check_block, loop_header, *fs);
}

void HIRBuilder::insertRunPeriodicActivitesForExcept(
    CFG& cfg,
    TranslationContext& tc) {
  TranslationContext succ(cfg.allocateBlock(), tc.frame);
  succ.emitSnapshot();
  insertRunPeriodicActivites(cfg, tc.block, succ.block, tc.frame);
  tc.block = succ.block;
}

ExecutionBlock HIRBuilder::popBlock(CFG& cfg, TranslationContext& tc) {
  if (tc.frame.block_stack.top().opcode == SETUP_FINALLY) {
    insertRunPeriodicActivitesForExcept(cfg, tc);
  }
  return tc.frame.block_stack.pop();
}

BorrowedRef<> HIRBuilder::constArg(const BytecodeInstruction& bc_instr) {
  return PyTuple_GET_ITEM(code_->co_consts, bc_instr.oparg());
}

void HIRBuilder::checkTranslate(bool inlining) {
  const auto& names = preloader_.names();
  Py_ssize_t num_names = names.size();

  std::unordered_set<Py_ssize_t> banned_name_ids;
  for (Py_ssize_t i = 0; i < num_names; i++) {
    if (isBannedName(names[i]) || (inlining && isBannedInlineName(names[i]))) {
      banned_name_ids.insert(i);
    }
  }
  // Name index of a `LOAD_GLOBAL NULL + <name>` for a builtin banned when it
  // is called with no arguments, if the previous instruction was one.
  std::optional<Py_ssize_t> pending_zero_arg_call;
  // Zero-argument super() reads the class cell and first argument from the
  // current frame, which compiled code doesn't keep up to date, and which
  // isn't the function's own when its root frame is unlinked. Only loads of
  // super that feed a super attribute opcode, which take those operands
  // explicitly, are supported.
  int super_loads = 0;
  int super_attr_loads = 0;
  for (auto& bci : BytecodeInstructionBlock{code_}) {
    auto opcode = bci.opcode();
    int oparg = bci.oparg();
    if (opcode == LOAD_SUPER_ATTR || opcode == LOAD_ATTR_SUPER ||
        opcode == LOAD_METHOD_SUPER) {
      super_attr_loads++;
    }
    if (pending_zero_arg_call.has_value() && opcode == CALL && oparg == 0) {
      throw std::runtime_error{fmt::format(
          "Cannot compile {} to HIR because it calls '{}' without arguments",
          preloader_.fullname(),
          names[*pending_zero_arg_call])};
    }
    pending_zero_arg_call.reset();
    if (opcode == LOAD_GLOBAL && (oparg & 0x01) &&
        isBannedZeroArgCallName(names[oparg >> 1])) {
      pending_zero_arg_call = oparg >> 1;
    }
    if (!isSupportedOpcode(opcode)) {
      throw std::runtime_error{fmt::format(
          "Cannot compile {} to HIR because it contains unsupported opcode {} "
          "({})",
          preloader_.fullname(),
          opcode,
          opcodeName(opcode))};
    } else if (opcode == LOAD_GLOBAL) {
      oparg = oparg >> 1;
      if (names[oparg] == "super") {
        super_loads++;
      }
      if (banned_name_ids.contains(oparg)) {
        throw std::runtime_error{fmt::format(
            "Cannot compile {} to HIR because it uses banned global '{}'",
            preloader_.fullname(),
            names[oparg])};
      }
    }
  }
  if (super_loads > super_attr_loads) {
    throw std::runtime_error{fmt::format(
        "Cannot compile {} to HIR because it uses super() without an "
        "attribute or method after it",
        preloader_.fullname())};
  }
}

} // namespace cinderx::jit::hir
