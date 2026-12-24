// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/simplify.h"

#include "pycore_long.h"
#include "pycore_pyerrors.h"

#include "cinderx/Common/code.h"
#include "cinderx/Common/dict.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/property.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/type.h"
#include "cinderx/Interpreter/getattr.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/hir/analysis.h"
#include "cinderx/Jit/hir/clean_cfg.h"
#include "cinderx/Jit/hir/copy_propagation.h"
#include "cinderx/Jit/hir/printer.h"
#include "cinderx/Jit/hir/type.h"
#include "cinderx/Jit/jit_rt.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/StaticPython/strictmoduleobject.h"

#include <fmt/ostream.h>

#include <algorithm>
#include <array>
#include <optional>
#include <type_traits>
#include <vector>

#define PyObject_GetAttr _Cix_GetAttr

namespace cinderx::jit::hir {

// This file contains the Simplify pass, which is a collection of
// strength-reduction optimizations. An optimization should be added as a case
// in Simplify rather than a standalone pass if and only if it meets these
// criteria:
// - It operates on one instruction at a time, with no global analysis or
//   state.
// - Optimizable instructions are replaced with 0 or more new instructions that
//   define an equivalent value while doing less work.
//
// To add support for a new instruction Foo, add a function simplifyFoo(Env&
// env, const Foo* instr) (env can be left out if you don't need it) containing
// the optimization and call it from a new case in
// simplifyInstr(). simplifyFoo() should analyze the given instruction, then do
// one of the following:
// - If the instruction is not optimizable, return nullptr and do not call any
//   functions on env.
// - If the instruction is redundant and can be elided, return the existing
//   value that should replace its output (this is often one of the
//   instruction's inputs).
// - If the instruction can be replaced with a cheaper sequence of
//   instructions, emit those instructions using env.emit<T>(...). For
//   instructions that define an output, emit<T> will allocate and return an
//   appropriately-typed Register* for you, to ease chaining multiple
//   instructions. As with the previous case, return the Register* that should
//   replace the current output of the instruction.
// - If the instruction can be elided but does not produce an output, set
//   env.optimized = true and return nullptr.
//
// Do not modify, unlink, or delete the existing instruction; all of those
// details are handled by existing code outside of the individual optimization
// functions.

namespace {

struct Env {
  explicit Env(Function& f)
      : func{f},
        type_object(
            Type::fromObject(reinterpret_cast<PyObject*>(&PyType_Type))) {}

  // The current function.
  Function& func;

  // The current block being emitted into. Might not be the block originally
  // containing the instruction being optimized, if more blocks have been
  // inserted by the simplify function.
  BasicBlock* block{nullptr};

  // Insertion cursor for new instructions. Must belong to block's Instr::List,
  // and except for brief critical sections during emit functions on Env,
  // should always point to the original, unoptimized instruction.
  Instr::List::iterator cursor;

  // Bytecode instruction of the instruction being optimized, automatically set
  // on all replacement instructions.
  BCOffset bc_off{-1};

  // Set to true by emit<T>() to indicate that the original instruction should
  // be removed.
  bool optimized{false};

  // The object that corresponds to "type".
  Type type_object{TTop};

  // Number of new basic blocks added by the simplifier.
  size_t new_blocks{0};

  // When simplifying an instruction with multiple outputs, simplify functions
  // return the replacement for the primary output and store the replacements
  // for the remaining outputs here, in order.
  std::vector<Register*> extra_outputs;

  // Give instr a new output Register after its existing ones, returning it.
  Register* addOutput(Instr* instr) {
    std::size_t idx = instr->numOutputs();
    Register* output = func.env.allocateRegister();
    instr->setOutput(idx, output);
    output->setType(outputType(*instr, idx));
    return output;
  }

  // Create and insert the specified instruction. If the instruction has an
  // output, a new Register* will be created and returned.
  template <typename T, typename... Args>
  Register* emit(Args&&... args) {
    Instr* instr = emitInstr<T>(std::forward<Args>(args)...);
    return instr->numOutputs() > 0 ? instr->output() : nullptr;
  }

  // Similar to emit(), but returns the instruction itself. Useful for
  // instructions with no output, when you need to manipulate the instruction
  // after creation.
  template <typename T, typename... Args>
  T* emitInstr(Args&&... args) {
    if constexpr (hir::numOutputs(T::kOpcode) > 0) {
      return emitRawInstr<T>(
          func.env.allocateRegister(), std::forward<Args>(args)...);
    } else {
      return emitRawInstr<T>(std::forward<Args>(args)...);
    }
  }

  // Similar to emitRawInstr<T>(), but does not automatically create an output
  // Create and insert the specified instruction. If the instruction has an
  // output, a new Register* will be created and returned.
  template <typename T, typename... Args>
  Register* emitVariadic(std::size_t arity, Args&&... args) {
    if constexpr (hir::numOutputs(T::kOpcode) > 0) {
      return emitRawInstr<T>(
                 arity,
                 func.env.allocateRegister(),
                 std::forward<Args>(args)...)
          ->output();
    } else {
      emitRawInstr<T>(arity, std::forward<Args>(args)...);
      return nullptr;
    }
  }

  // Similar to emit<T>(), but does not automatically create an output
  // register.
  template <typename T, typename... Args>
  T* emitRawInstr(Args&&... args) {
    optimized = true;
    T* instr = T::create(std::forward<Args>(args)...);
    instr->setBytecodeOffset(bc_off);
    block->insert(instr, cursor);

    if (instr->numOutputs() > 0) {
      Register* output = instr->output();
      switch (instr->opcode()) {
        case Opcode::kVectorCall:
          // We don't know the exact output type until its operands are
          // populated.
          output->setType(TObject);
          break;
        default:
          output->setType(outputType(*instr));
          break;
      }
    }

    return instr;
  }

  // Create and return a conditional value. Expects three callables:
  // - do_branch is given two BasicBlock* and should emit a conditional branch
  //   instruction using them.
  // - do_bb1 should emit code for the first successor, returning the computed
  //   value.
  // - do_bb2 should do the same for the second successor.
  template <typename BranchFn, typename Bb1Fn, typename Bb2Fn>
  Register* emitCond(BranchFn do_branch, Bb1Fn do_bb1, Bb2Fn do_bb2) {
    return emitCondMulti(
        do_branch,
        [&] { return std::vector<Register*>{do_bb1()}; },
        [&] { return std::vector<Register*>{do_bb2()}; })[0];
  }

  // Like emitCond(), but do_bb1 and do_bb2 each return a vector of values, of
  // the same length.  Returns one Phi output per value.
  template <typename BranchFn, typename Bb1Fn, typename Bb2Fn>
  std::vector<Register*>
  emitCondMulti(BranchFn do_branch, Bb1Fn do_bb1, Bb2Fn do_bb2) {
    // bb1, bb2, and the new tail block that's split from the original.
    new_blocks += 3;

    BasicBlock* bb1 = func.cfg.allocateBlock();
    BasicBlock* bb2 = func.cfg.allocateBlock();
    do_branch(bb1, bb2);
    JIT_CHECK(
        cursor != block->begin(),
        "block should not be empty after calling do_branch()");
    BasicBlock* tail = func.cfg.splitAfter(*std::prev(cursor));

    block = bb1;
    cursor = bb1->end();
    std::vector<Register*> bb1_regs = do_bb1();
    // do_bb1() might have created more blocks, use the final one.
    BasicBlock* bb1_end = block;
    emit<Branch>(tail);

    block = bb2;
    cursor = bb2->end();
    std::vector<Register*> bb2_regs = do_bb2();
    BasicBlock* bb2_end = block;
    emit<Branch>(tail);

    JIT_CHECK(
        bb1_regs.size() == bb2_regs.size(),
        "Conditional paths produce {} and {} values",
        bb1_regs.size(),
        bb2_regs.size());
    block = tail;
    cursor = tail->begin();
    std::vector<Register*> phis;
    for (std::size_t i = 0; i < bb1_regs.size(); ++i) {
      std::unordered_map<BasicBlock*, Register*> phi_srcs{
          {bb1_end, bb1_regs[i]},
          {bb2_end, bb2_regs[i]},
      };
      phis.push_back(emit<Phi>(phi_srcs));
    }
    return phis;
  }

  // Create and return a conditional value that could go through a slow path if
  // it matches a certain condition. Expects two callables:
  //
  // - do_branch is given a BasicBlock* and it is expected that it will
  //   conditionally branch to that block if it needs to. The true_bb will be
  //   patched after the fast path is split. It should return the branch
  //   instruction so that it can be patched.
  // - do_slow_path should emit code for the slow path, returning the computed
  //   value.
  //
  // It is expected that the slow path will jump back to the default path at the
  // end of its block.
  template <typename BranchFn, typename SlowPathFn>
  Phi* emitCondSlowPath(
      Register* output,
      Register* previous_path_value,
      BranchFn do_branch,
      SlowPathFn do_slow_path) {
    new_blocks += 2;

    BasicBlock* previous_path = block;
    BasicBlock* slow_path = func.cfg.allocateBlock();

    auto branch = do_branch(slow_path);
    BasicBlock* fast_path = func.cfg.splitAfter(*branch);
    branch->setTrueBb(fast_path);

    block = slow_path;
    cursor = slow_path->begin();
    auto slow_path_value = do_slow_path();
    emit<Branch>(fast_path);

    block = fast_path;
    cursor = fast_path->begin();
    std::unordered_map<BasicBlock*, Register*> args{
        {previous_path, previous_path_value},
        {slow_path, slow_path_value},
    };

    return emitRawInstr<Phi>(output, args);
  }

  // Last-use information for the current function, computed lazily on first use
  // and cached for the remainder of the current Simplify iteration.
  // Recomputing liveness once per iteration keeps liveness-dependent rewrites
  // (e.g. the isinstance-if simplification) from being quadratic in function
  // size.  invalidateLastUses() must be called whenever the cache may have gone
  // stale, i.e. between iterations after the CopyPropagation/CleanCFG cleanup
  // runs.
  const LivenessAnalysis::LastUses& lastUses() {
    if (!last_uses_.has_value()) {
      LivenessAnalysis liveness{func};
      liveness.run();
      last_uses_ = liveness.getLastUses();
    }
    return *last_uses_;
  }

  void invalidateLastUses() {
    last_uses_.reset();
  }

 private:
  std::optional<LivenessAnalysis::LastUses> last_uses_;
};

Register* simplifyCheck(const CheckBase* instr) {
  // These all check their input for null.
  if (instr->getOperand(0)->isA(TObject)) {
    // No UseType is necessary because we never guard potentially-null values.
    return instr->getOperand(0);
  }
  return nullptr;
}

Register* simplifyCheckSequenceBounds(
    Env& env,
    const CheckSequenceBounds* instr) {
  Register* sequence = instr->getOperand(0);
  Register* idx = instr->getOperand(1);
  if (sequence->isA(TTupleExact) && sequence->instr()->isMakeTuple() &&
      idx->isA(TCInt) && idx->type().hasIntSpec()) {
    size_t length = static_cast<const MakeTuple*>(sequence->instr())->nvalues();
    intptr_t idx_value = idx->type().intSpec();
    bool adjusted = false;
    if (idx_value < 0) {
      idx_value += length;
      adjusted = true;
    }
    if (static_cast<size_t>(idx_value) < length) {
      env.emit<UseType>(sequence, sequence->type());
      env.emit<UseType>(idx, idx->type());
      if (adjusted) {
        return env.emit<LoadConst>(Type::fromCInt(idx_value, TCInt64));
      } else {
        return idx;
      }
    }
  }
  return nullptr;
}

Register* simplifyGuard(Env& env, const Guard* instr) {
  Register* input = instr->getOperand(0);
  // Guard that's guaranteed to succeed.
  if (input->type().hasIntSpec() && input->type().intSpec() != 0) {
    env.optimized = true;
  }
  // Don't bother optimizing the always-false case right now.
  return nullptr;
}

Register* simplifyGuardType(Env& env, const GuardType* instr) {
  Register* input = instr->getOperand(0);
  Type type = instr->target();
  if (input->isA(type)) {
    // We don't need a UseType: If an instruction cares about the type of this
    // guard's output, it will express that through its operand type
    // constraints. Once this guard is removed, those constraints will
    // apply to input's instruction rather than this guard, and any
    // downstream instructions will still be satisfied.
    return input;
  }
  if (type == TNoneType) {
    auto replacement = env.emitInstr<GuardIs>(Py_None, input);
    if (std::optional<BCIndex> cause = instr->profileCause()) {
      replacement->setProfileCause(*cause);
    }
    return replacement->output();
  }
  return nullptr;
}

Register* simplifyRefineType(const RefineType* instr) {
  Register* input = instr->getOperand(0);
  if (input->isA(instr->type())) {
    // No UseType for the same reason as GuardType above: RefineType itself
    // doesn't care about the input's type, only users of its output do, and
    // they're unchanged.
    return input;
  }
  return nullptr;
}

Register* simplifyCast(const Cast* instr) {
  Register* input = instr->getOperand(0);
  Type type = instr->exact() ? Type::fromTypeExact(instr->pytype())
                             : Type::fromType(instr->pytype());
  if (instr->optional()) {
    type |= TNoneType;
  }
  if (input->isA(type)) {
    // No UseType for the same reason as GuardType above: Cast itself
    // doesn't care about the input's type, only users of its output do, and
    // they're unchanged.
    return input;
  }
  return nullptr;
}

Register* emitGetLengthInt64(Env& env, Register* obj) {
  Type ty = obj->type();

  // Constant folding.
  if (ty.hasObjectSpec()) {
    PyObject* spec = ty.objectSpec();
    if (ty <= TTupleExact) {
      env.emit<UseType>(obj, ty);
      Py_ssize_t len = PyTuple_GET_SIZE(spec);
      return env.emit<LoadConst>(Type::fromCInt(len, TCInt64));
    }
    if (ty <= TUnicodeExact) {
      env.emit<UseType>(obj, ty);
      Py_ssize_t len = PyUnicode_GET_LENGTH(spec);
      return env.emit<LoadConst>(Type::fromCInt(len, TCInt64));
    }
  }

  if (ty <= TTupleExact ||
      // TODO(T255264007). Enable this again. See P2169677410.
      (!kFreeThreadedBuild && (ty <= TListExact || ty <= TArray))) {
    env.emit<UseType>(obj, ty.unspecialized());
    return env.emit<LoadField>(
        obj, "ob_size", offsetof(PyVarObject, ob_size), TCInt64);
  }
  if (ty <= TUnicodeExact ||
      // TODO(T255264007). Enable this again. See P2169677410.
      (!kFreeThreadedBuild && (ty <= TDictExact || ty <= TSetExact))) {
    std::size_t offset = 0;
    const char* name = nullptr;
    if (ty <= TDictExact) {
      offset = offsetof(PyDictObject, ma_used);
      name = "ma_used";
    } else if (ty <= TSetExact) {
      offset = offsetof(PySetObject, used);
      name = "used";
    } else if (ty <= TUnicodeExact) {
      // Note: In debug mode, the interpreter has an assert that ensures the
      // string is "ready", check PyUnicode_GET_LENGTH for strings.
      offset = offsetof(PyASCIIObject, length);
      name = "length";
    } else {
      JIT_ABORT("unexpected type");
    }
    env.emit<UseType>(obj, ty.unspecialized());
    return env.emit<LoadField>(obj, name, offset, TCInt64);
  }
  return nullptr;
}

Register* simplifyGetLength(Env& env, const GetLength* instr) {
  Register* obj = instr->getOperand(0);
  if (Register* size = emitGetLengthInt64(env, obj)) {
    return env.emit<PrimitiveBox>(size, TCInt64, *instr->frameState());
  }
  return nullptr;
}

Register* simplifyPrimitiveConvert(Env& env, const PrimitiveConvert* instr) {
  Register* src = instr->getOperand(0);
  // Source and dest types already match.
  if (src->isA(instr->type())) {
    // Intentionally widen the source to the destination type, theoretically
    // this could relax a guard.
    env.emit<UseType>(src, instr->type());
    return instr->getOperand(0);
  }
  // Constant CInt --> CDouble.
  if (instr->type() <= TCDouble && src->type().hasIntSpec()) {
    env.emit<UseType>(src, src->type());
    return env.emit<LoadConst>(
        Type::fromCDouble(static_cast<double>(src->type().intSpec())));
  }
  // Constant CInt --> CInt.
  if (src->type().hasIntSpec()) {
    int64_t val = src->type().intSpec();
    Type dst_type = instr->type();
    if (dst_type <= TCSigned) {
      env.emit<UseType>(src, src->type());
      return env.emit<LoadConst>(Type::truncatedCInt(val, dst_type));
    } else if (dst_type <= TCUnsigned) {
      env.emit<UseType>(src, src->type());
      return env.emit<LoadConst>(
          Type::truncatedCUInt(static_cast<uint64_t>(val), dst_type));
    }
    return nullptr;
  }
  return nullptr;
}

Register* simplifyCompare(Env& env, const Compare* instr) {
  Register* left = instr->getOperand(0);
  Register* right = instr->getOperand(1);
  CompareOp op = instr->op();

  if (left->isA(TNoneType) && right->isA(TNoneType)) {
    if (op == CompareOp::kEqual || op == CompareOp::kNotEqual) {
      env.emit<UseType>(left, TNoneType);
      env.emit<UseType>(right, TNoneType);
      return env.emit<LoadConst>(
          Type::fromObject(op == CompareOp::kEqual ? Py_True : Py_False));
    }
  }

  // Can compare booleans for equality with primitive operations.
  if (left->isA(TBool) && right->isA(TBool) &&
      (op == CompareOp::kEqual || op == CompareOp::kNotEqual)) {
    if (auto prim_op = toPrimitiveCompareOp(op)) {
      env.emit<UseType>(left, TBool);
      env.emit<UseType>(right, TBool);
      Register* result = env.emit<PrimitiveCompare>(*prim_op, left, right);
      return env.emit<PrimitiveBoxBool>(result);
    }
  }

  // Emit primitive comparisons for floats: unbox and compare as CDouble.  The
  // op is emitted naturally (PrimitiveCompare<LessThan> and friends). NaNs are
  // handled using Python's rules (`NaN == NaN` is false, `NaN != NaN` is true,
  // all other comparison types with NaN are false).
  if (left->isA(TFloatExact) && right->isA(TFloatExact) &&
      (op == CompareOp::kLessThan || op == CompareOp::kLessThanEqual ||
       op == CompareOp::kGreaterThan || op == CompareOp::kGreaterThanEqual ||
       op == CompareOp::kEqual || op == CompareOp::kNotEqual)) {
    std::optional<PrimitiveCompareOp> prim_op = toPrimitiveCompareOp(op);
    env.emit<UseType>(left, TFloatExact);
    env.emit<UseType>(right, TFloatExact);
    Register* unboxed_left = env.emit<PrimitiveUnbox>(left, TCDouble);
    Register* unboxed_right = env.emit<PrimitiveUnbox>(right, TCDouble);
    Register* result =
        env.emit<PrimitiveCompare>(*prim_op, unboxed_left, unboxed_right);
    return env.emit<PrimitiveBoxBool>(result);
  }

  // Emit LongCompare if both args are LongExact and the op is supported between
  // two longs.
  if (left->isA(TLongExact) && right->isA(TLongExact) &&
      !(op == CompareOp::kIn || op == CompareOp::kNotIn ||
        op == CompareOp::kExcMatch)) {
    return env.emit<LongCompare>(instr->op(), left, right);
  }

  // Emit UnicodeCompare if both args are UnicodeExact and the op is supported
  // between two strings.
  if (left->isA(TUnicodeExact) && right->isA(TUnicodeExact)) {
    // Special case for equality checks.
    if (op == CompareOp::kEqual) {
      auto result = env.emit<UnicodeEqual>(left, right);
      return env.emit<PrimitiveBoxBool>(result);
    }

    if (op != CompareOp::kIn && op != CompareOp::kNotIn &&
        op != CompareOp::kExcMatch) {
      return env.emit<UnicodeCompare>(instr->op(), left, right);
    }
  }

  // Membership tests on exact dicts and sets produce an unboxed result, which
  // lets a branch on the result skip the bool object.
  if ((op == CompareOp::kIn || op == CompareOp::kNotIn) &&
      (right->isA(TDictExact) || right->isA(TSetExact | TFrozenSetExact))) {
    env.emit<UseType>(right, right->type());
    Register* result = env.emit<CompareBool>(
        CompareOp::kIn, left, right, *instr->frameState());
    if (op == CompareOp::kNotIn) {
      result =
          env.emit<PrimitiveUnaryOp>(PrimitiveUnaryOpKind::kNotInt, result);
    }
    return env.emit<PrimitiveBoxBool>(result);
  }

  return nullptr;
}

const PrimitiveBox* asInt64Box(Register* reg) {
  reg = chaseAssignOperand(reg);
  if (!reg->instr()->isPrimitiveBox()) {
    return nullptr;
  }
  auto box = static_cast<const PrimitiveBox*>(reg->instr());
  return box->type() <= TCInt64 ? box : nullptr;
}

Register* maybeIsCompactLong(Env& env, Register* reg) {
  if (reg->type() <= TLongCompact) {
    return nullptr;
  }
  return env.emit<IsCompactLong>(reg);
}

void guardBothCompact(Env& env, Register* left, Register* right) {
  Register* is_compact;
  Register* is_left_compact = maybeIsCompactLong(env, left);
  Register* is_right_compact = maybeIsCompactLong(env, right);
  if (is_left_compact == nullptr) {
    is_compact = is_right_compact;
  } else if (is_right_compact == nullptr) {
    is_compact = is_left_compact;
  } else {
    is_compact = env.emit<IntBinaryOp>(
        BinaryOpKind::kAnd, is_left_compact, is_right_compact);
  }
  if (is_compact != nullptr) {
    env.emitInstr<Guard>(is_compact);
  }
}

std::optional<Py_ssize_t> getLongConstant(Type t) {
  if (!t.hasObjectSpec()) {
    return std::nullopt;
  }
  ThreadedCompileGILHolder lock;
  BorrowedRef<> obj = t.objectSpec();
  Py_ssize_t result = PyLong_AsSsize_t(obj);
  if (PyErr_Occurred()) {
    PyErr_Clear();
    return std::nullopt;
  }
  return result;
}

// Get the op that gives the same result when the operands are swapped, e.g.
// `a < b` is `b > a`.
PrimitiveCompareOp swapOperandsCompareOp(PrimitiveCompareOp op) {
  switch (op) {
    case PrimitiveCompareOp::kEqual:
    case PrimitiveCompareOp::kNotEqual:
      return op;
    case PrimitiveCompareOp::kLessThan:
      return PrimitiveCompareOp::kGreaterThan;
    case PrimitiveCompareOp::kLessThanEqual:
      return PrimitiveCompareOp::kGreaterThanEqual;
    case PrimitiveCompareOp::kGreaterThan:
      return PrimitiveCompareOp::kLessThan;
    case PrimitiveCompareOp::kGreaterThanEqual:
      return PrimitiveCompareOp::kLessThanEqual;
    case PrimitiveCompareOp::kLessThanUnsigned:
      return PrimitiveCompareOp::kGreaterThanUnsigned;
    case PrimitiveCompareOp::kLessThanEqualUnsigned:
      return PrimitiveCompareOp::kGreaterThanEqualUnsigned;
    case PrimitiveCompareOp::kGreaterThanUnsigned:
      return PrimitiveCompareOp::kLessThanUnsigned;
    case PrimitiveCompareOp::kGreaterThanEqualUnsigned:
      return PrimitiveCompareOp::kLessThanEqualUnsigned;
  }
  JIT_ABORT("Unknown PrimitiveCompareOp {}", static_cast<int>(op));
}

// Get the op that gives the opposite result for the same integer operands, e.g.
// `!(a < b)` is `a >= b`.  Only == and != are complements of each other for
// floats, since every ordered comparison involving a NaN is false.
PrimitiveCompareOp negateCompareOp(PrimitiveCompareOp op) {
  switch (op) {
    case PrimitiveCompareOp::kEqual:
      return PrimitiveCompareOp::kNotEqual;
    case PrimitiveCompareOp::kNotEqual:
      return PrimitiveCompareOp::kEqual;
    case PrimitiveCompareOp::kLessThan:
      return PrimitiveCompareOp::kGreaterThanEqual;
    case PrimitiveCompareOp::kLessThanEqual:
      return PrimitiveCompareOp::kGreaterThan;
    case PrimitiveCompareOp::kGreaterThan:
      return PrimitiveCompareOp::kLessThanEqual;
    case PrimitiveCompareOp::kGreaterThanEqual:
      return PrimitiveCompareOp::kLessThan;
    case PrimitiveCompareOp::kLessThanUnsigned:
      return PrimitiveCompareOp::kGreaterThanEqualUnsigned;
    case PrimitiveCompareOp::kLessThanEqualUnsigned:
      return PrimitiveCompareOp::kGreaterThanUnsigned;
    case PrimitiveCompareOp::kGreaterThanUnsigned:
      return PrimitiveCompareOp::kLessThanEqualUnsigned;
    case PrimitiveCompareOp::kGreaterThanEqualUnsigned:
      return PrimitiveCompareOp::kLessThanUnsigned;
  }
  JIT_ABORT("Unknown PrimitiveCompareOp {}", static_cast<int>(op));
}

Register* simplifyLongCompare(Env& env, const LongCompare* instr) {
  Register* left = instr->getOperand(0);
  Register* right = instr->getOperand(1);
  CompareOp op = instr->op();

  // TODO: Constant folding.

  auto prim_op = toPrimitiveCompareOp(op);
  if (!prim_op.has_value()) {
    return nullptr;
  }

  // Normalize constants to the right.
  if (left->type().hasObjectSpec() && !right->type().hasObjectSpec()) {
    std::swap(left, right);
    prim_op = swapOperandsCompareOp(*prim_op);
  }

  // box(n) CMP LoadConst[k] --> n CMP k.
  if (const PrimitiveBox* box = asInt64Box(left)) {
    if (right->type().hasObjectSpec()) {
      auto right_res = getLongConstant(right->type());
      if (right_res.has_value()) {
        env.emit<UseType>(right, right->type());
        Register* right_obj =
            env.emit<LoadConst>(Type::fromCInt(*right_res, TCInt64));
        Register* unboxed_result =
            env.emit<PrimitiveCompare>(*prim_op, box->value(), right_obj);
        return env.emit<PrimitiveBoxBool>(unboxed_result);
      }
    }
  }

  // box(m) CMP box(n) --> m CMP n.
  if (const PrimitiveBox* left_box = asInt64Box(left)) {
    if (const PrimitiveBox* right_box = asInt64Box(right)) {
      Register* unboxed_result = env.emit<PrimitiveCompare>(
          *prim_op, left_box->value(), right_box->value());
      return env.emit<PrimitiveBoxBool>(unboxed_result);
    }
  }

  // A compactness guard on a known non-compact integer always deopts.
  // Keep the full-width LongCompare in that case.
  for (Register* operand : {left, right}) {
    Type type = operand->type();
    if (type.hasObjectSpec() &&
        !_PyLong_IsCompact(
            reinterpret_cast<PyLongObject*>(type.objectSpec()))) {
      return nullptr;
    }
  }

  guardBothCompact(env, left, right);

  Register* compact_left = env.emit<PrimitiveUnbox>(
      env.emit<RefineType>(TLongCompact, left), TCInt64);
  Register* compact_right = env.emit<PrimitiveUnbox>(
      env.emit<RefineType>(TLongCompact, right), TCInt64);
  Register* unboxed_result =
      env.emit<PrimitiveCompare>(*prim_op, compact_left, compact_right);
  return env.emit<PrimitiveBoxBool>(unboxed_result);
}

Register* simplifyUnicodeCompare(Env& env, const UnicodeCompare* instr) {
  Register* left = instr->getOperand(0);
  Register* right = instr->getOperand(1);
  CompareOp op = instr->op();

  // Constant fold.
  if (left->type().hasObjectSpec() && right->type().hasObjectSpec()) {
    BorrowedRef<> left_obj = left->type().objectSpec();
    BorrowedRef<> right_obj = right->type().objectSpec();
    auto result =
        PyUnicode_RichCompare(left_obj, right_obj, static_cast<int>(op));
    if (result == nullptr) {
      PyErr_Clear();
      return nullptr;
    }
    // Technically PyUnicode_RichCompare() can return Py_NotImplemented, don't
    // handle that case.
    if (!PyBool_Check(result)) {
      return nullptr;
    }
    env.emit<UseType>(left, left->type());
    env.emit<UseType>(right, right->type());
    return env.emit<LoadConst>(Type::fromObject(result));
  }

  // Special case for equality checks.
  if (op == CompareOp::kEqual || op == CompareOp::kNotEqual) {
    auto result = env.emit<UnicodeEqual>(left, right);
    if (op == CompareOp::kNotEqual) {
      result =
          env.emit<PrimitiveUnaryOp>(PrimitiveUnaryOpKind::kNotInt, result);
    }
    return env.emit<PrimitiveBoxBool>(result);
  }

  return nullptr;
}

Register* simplifyUnicodeEqual(Env& env, const UnicodeEqual* instr) {
  Register* left = instr->getOperand(0);
  Register* right = instr->getOperand(1);

  // Constant fold.
  if (left->type().hasObjectSpec() && right->type().hasObjectSpec()) {
    BorrowedRef<> left_obj = left->type().objectSpec();
    BorrowedRef<> right_obj = right->type().objectSpec();
    auto result = PyUnicode_Equal(left_obj, right_obj);
    if (result == -1) {
      PyErr_Clear();
      return nullptr;
    }
    env.emit<UseType>(left, left->type());
    env.emit<UseType>(right, right->type());
    return env.emit<LoadConst>(Type::fromCBool(result == 1));
  }

  return nullptr;
}

Register* simplifyCondBranch(Env& env, const CondBranch* instr) {
  Register* cond = instr->getOperand(0);
  Type cond_type = cond->type();
  // Constant condition folds into an unconditional jump.
  if (cond_type.hasIntSpec()) {
    auto spec = cond_type.intSpec();
    return env.emit<Branch>(spec ? instr->true_bb() : instr->false_bb());
  }
  // Common pattern of CondBranch getting its condition from a PrimitiveConvert,
  // which had been simplified down from an IsTruthy.  Can forward the value
  // only if it's being widened.  Narrowing an integer might change it from
  // non-zero to zero.
  if (cond->instr()->isPrimitiveConvert()) {
    auto convert = static_cast<PrimitiveConvert*>(cond->instr());
    Register* src = convert->src();
    if (convert->type().sizeInBytes() >= src->type().sizeInBytes()) {
      return env.emit<CondBranch>(src, instr->true_bb(), instr->false_bb());
    }
  }
  // CIntToCBool only normalizes a non-zero integer to 1, which CondBranch
  // doesn't need.
  if (cond->instr()->isCIntToCBool()) {
    return env.emit<CondBranch>(
        cond->instr()->getOperand(0), instr->true_bb(), instr->false_bb());
  }
  if (cond->instr()->isPrimitiveUnaryOp()) {
    auto unary = static_cast<PrimitiveUnaryOp*>(cond->instr());
    auto unary_op = unary->op();
    if (unary_op == PrimitiveUnaryOpKind::kNotInt) {
      return env.emit<CondBranch>(
          unary->getOperand(0), instr->false_bb(), instr->true_bb());
    }
  }
  return nullptr;
}

Register* simplifyCondBranchCheckType(
    Env& env,
    const CondBranchCheckType* instr) {
  Register* value = instr->getOperand(0);
  Type actual_type = value->type();
  Type expected_type = instr->type();
  if (actual_type <= expected_type) {
    env.emit<UseType>(value, actual_type);
    return env.emit<Branch>(instr->true_bb());
  }
  if (!actual_type.couldBe(expected_type)) {
    env.emit<UseType>(value, actual_type);
    return env.emit<Branch>(instr->false_bb());
  }
  return nullptr;
}

Register* simplifyIsTruthy(Env& env, const IsTruthy* instr) {
  Type ty = instr->getOperand(0)->type();
  PyObject* obj = ty.asObject();
  if (obj != nullptr) {
    // Should only consider immutable Objects
    static const std::array kTrustedTypes{
        &PyBool_Type,
        &PyFloat_Type,
        &PyLong_Type,
        &PyFrozenSet_Type,
        &PySlice_Type,
        &PyTuple_Type,
        &PyUnicode_Type,
        Py_TYPE(Py_None),
    };
    if (std::ranges::find(kTrustedTypes, Py_TYPE(obj)) != kTrustedTypes.end()) {
      int res = PyObject_IsTrue(obj);
      JIT_CHECK(res >= 0, "PyObject_IsTrue failed on trusted type");
      // Since we no longer use instr->getOperand(0), we need to make sure that
      // we don't lose any associated type checks
      env.emit<UseType>(instr->getOperand(0), ty);
      return env.emit<LoadConst>(Type::fromCBool(res));
    }
  }
  if (ty <= TBool) {
    Register* left = instr->getOperand(0);
    env.emit<UseType>(left, TBool);
    Register* right = env.emit<LoadConst>(Type::fromObject(Py_True));
    Register* result =
        env.emit<PrimitiveCompare>(PrimitiveCompareOp::kEqual, left, right);
    return result;
  }
  if (Register* size = emitGetLengthInt64(env, instr->getOperand(0))) {
    return env.emit<CIntToCBool>(size);
  }
  if (const PrimitiveBox* box = asInt64Box(instr->getOperand(0))) {
    return env.emit<CIntToCBool>(box->value());
  }
  if (ty <= TLongExact) {
    Register* left = instr->getOperand(0);
    env.emit<UseType>(left, ty);
    Register* right = env.emit<LoadConst>(Type::fromObject(_PyLong_GetZero()));
    Register* result =
        env.emit<PrimitiveCompare>(PrimitiveCompareOp::kNotEqual, left, right);
    return result;
  }
  return nullptr;
}

Register* simplifyIsCompactLong(Env& env, const IsCompactLong* instr) {
  Type ty = instr->getOperand(0)->type();
  JIT_CHECK(
      ty <= TLongExact || ty <= TCInt64,
      "IsCompactLong generated for invalid type '{}'",
      ty);
  if (ty.hasObjectSpec()) {
    env.emit<UseType>(instr->getOperand(0), ty);
    bool compact =
        _PyLong_IsCompact(reinterpret_cast<PyLongObject*>(ty.objectSpec()));
    return env.emit<LoadConst>(Type::fromCBool(compact));
  } else if (ty <= TLongCompact) {
    return env.emit<LoadConst>(Type::fromCBool(true));
  }

  // IsCompactLong(box(n)) --> IsCompactLong(n).
  Register* operand = instr->getOperand(0);
  if (const PrimitiveBox* box = asInt64Box(operand)) {
    return env.emit<IsCompactLong>(box->value());
  }

  return nullptr;
}

Register* simplifyLoadTupleItem(Env& env, const LoadTupleItem* instr) {
  Register* src = instr->getOperand(0);
  Type src_ty = src->type();
  if (!src_ty.hasValueSpec(TTuple)) {
    return nullptr;
  }
  env.emit<UseType>(src, src_ty);
  BorrowedRef<> item = PyTuple_GET_ITEM(src_ty.objectSpec(), instr->idx());
  return env.emit<LoadConst>(Type::fromObject(env.func.env.addReference(item)));
}

Register* simplifyLoadArrayItem(Env& env, const LoadArrayItem* instr) {
  Register* src = instr->seq();
  if (!instr->idx()->type().hasIntSpec()) {
    return nullptr;
  }
  intptr_t idx_signed = instr->idx()->type().intSpec();
  JIT_CHECK(idx_signed >= 0, "LoadArrayItem should not have negative index");
  uintptr_t idx = static_cast<uintptr_t>(idx_signed);
  // We can only do this for tuples because lists and arrays, the other
  // sequence types, are mutable. A more general LoadElimination pass could
  // accomplish that, though.
  if (src->instr()->isMakeTuple()) {
    size_t length = static_cast<const MakeTuple*>(src->instr())->nvalues();
    if (idx < length) {
      // Find the InitTupleElements that fills this tuple.
      auto* block = src->instr()->block();
      for (auto it = block->iterator_to(*src->instr()); it != block->end();
           ++it) {
        if (it->isInitTupleElements() && it->getOperand(0) == src) {
          env.emit<UseType>(src, TTupleExact);
          env.emit<UseType>(instr->idx(), instr->idx()->type());
          return it->getOperand(idx + 1);
        }
      }
    }
  }
  if (src->type().hasValueSpec(TTupleExact)) {
    if (idx_signed < PyTuple_GET_SIZE(src->type().objectSpec())) {
      env.emit<UseType>(src, src->type());
      env.emit<UseType>(instr->idx(), instr->idx()->type());
      BorrowedRef<> item = PyTuple_GET_ITEM(src->type().objectSpec(), idx);
      return env.emit<LoadConst>(
          Type::fromObject(env.func.env.addReference(item)));
    }
  }
  return nullptr;
}

Register* simplifyLoadVarObjectSize(Env& env, const LoadVarObjectSize* instr) {
  Register* obj_reg = instr->getOperand(0);
  Type type = obj_reg->type();
  // We can only do this for tuples because lists and arrays, the other
  // sequence types, are mutable. A more general LoadElimination pass could
  // accomplish that, though.
  if (obj_reg->instr()->isMakeTuple()) {
    env.emit<UseType>(obj_reg, type);
    size_t size = static_cast<const MakeTuple*>(obj_reg->instr())->nvalues();
    Type output_type = instr->output()->type();
    return env.emit<LoadConst>(Type::fromCInt(size, output_type));
  }
  if (type.hasValueSpec(TTupleExact) || type.hasValueSpec(TBytesExact)) {
    PyVarObject* obj = reinterpret_cast<PyVarObject*>(type.asObject());
    Py_ssize_t size = obj->ob_size;
    env.emit<UseType>(obj_reg, type);
    Type output_type = instr->output()->type();
    return env.emit<LoadConst>(Type::fromCInt(size, output_type));
  }
  return nullptr;
}

// Give replacement as many outputs as load_meth has, returning all of them.
std::vector<Register*> matchLoadMethodOutputs(
    Env& env,
    const LoadMethod* load_meth,
    Instr* replacement) {
  while (replacement->numOutputs() < load_meth->numOutputs()) {
    env.addOutput(replacement);
  }
  auto outputs = replacement->outputs();
  return {outputs.begin(), outputs.end()};
}

// Return the replacement for load_meth's primary output, recording the
// replacements for its other outputs in env.extra_outputs.
Register* replaceLoadMethodOutputs(
    Env& env,
    const std::vector<Register*>& outputs) {
  env.extra_outputs.assign(outputs.begin() + 1, outputs.end());
  return outputs[0];
}

Register* simplifyLoadModuleMethodCached(
    Env& env,
    const LoadMethod* load_meth) {
  Register* receiver = load_meth->getOperand(0);
  int name_idx = load_meth->nameIdx();
  auto load = env.emitInstr<LoadModuleMethodCached>(
      receiver, name_idx, *load_meth->frameState());
  return replaceLoadMethodOutputs(
      env, matchLoadMethodOutputs(env, load_meth, load));
}

Register* simplifyLoadTypeMethodCached(Env& env, const LoadMethod* load_meth) {
  Register* receiver = load_meth->getOperand(0);
  const int cache_id = env.func.env.allocateLoadTypeMethodCache();
  env.emit<UseType>(receiver, TType);
  Register* guard = env.emit<LoadTypeMethodCacheEntryType>(cache_id);
  Register* type_matches =
      env.emit<PrimitiveCompare>(PrimitiveCompareOp::kEqual, guard, receiver);
  std::vector<Register*> outputs = env.emitCondMulti(
      [&](BasicBlock* fast_path, BasicBlock* slow_path) {
        env.emit<CondBranch>(type_matches, fast_path, slow_path);
      },
      [&] { // Fast path
        auto load =
            env.emitInstr<LoadTypeMethodCacheEntryValue>(cache_id, receiver);
        return matchLoadMethodOutputs(env, load_meth, load);
      },
      [&] { // Slow path
        int name_idx = load_meth->nameIdx();
        auto fill = env.emitInstr<FillTypeMethodCache>(
            receiver, name_idx, cache_id, *load_meth->frameState());
        return matchLoadMethodOutputs(env, load_meth, fill);
      });
  return replaceLoadMethodOutputs(env, outputs);
}

Register* simplifyLoadMethod(Env& env, const LoadMethod* load_meth) {
  if (!getConfig().attr_caches) {
    return nullptr;
  }
  Register* receiver = load_meth->getOperand(0);
  Type ty = receiver->type();
  if (receiver->isA(TType)) {
    return simplifyLoadTypeMethodCached(env, load_meth);
  }
  BorrowedRef<PyTypeObject> type{ty.runtimePyType()};
  if (type == &PyModule_Type || type == Ci_GetStrictModuleType()) {
    return simplifyLoadModuleMethodCached(env, load_meth);
  }
  return nullptr;
}

Register*
checkConstantListOrTupleIndex(Env& env, Register* container, Register* index) {
  int overflow;
  Py_ssize_t index_val =
      PyLong_AsLongAndOverflow(index->type().objectSpec(), &overflow);
  if (overflow) {
    return nullptr;
  }

  if (container->isA(TTupleExact) && container->instr()->isMakeTuple()) {
    size_t length =
        static_cast<const MakeTuple*>(container->instr())->nvalues();
    if (index_val < 0) {
      index_val += length;
    }
    if (static_cast<size_t>(index_val) < length) {
      env.emit<UseType>(container, container->type());
      env.emit<UseType>(index, index->type());
      return env.emit<LoadConst>(Type::fromCInt(index_val, TCInt64));
    } else {
      return nullptr;
    }
  }

  env.emit<UseType>(container, container->type());
  env.emit<UseType>(index, index->type());

  Register* length = emitGetLengthInt64(env, container);
  if (index_val < 0) {
    Register* tmp = env.emit<LoadConst>(Type::fromCInt(index_val, TCInt64));
    index = env.emit<IntBinaryOp>(BinaryOpKind::kAdd, tmp, length);
  } else {
    index = env.emit<LoadConst>(Type::fromCInt(index_val, TCInt64));
  }
  Register* in_bounds = env.emit<PrimitiveCompare>(
      PrimitiveCompareOp::kLessThanUnsigned, index, length);
  env.emit<Guard>(in_bounds);
  return index;
}

Register* unboxAndCheckListOrTupleIndex(
    Env& env,
    const DeoptBase* instr,
    Register* lhs,
    Register* rhs) {
  // TASK(T93509109): Replace TCInt64 with a less platform-specific
  // representation of the type, which should be analagous to Py_ssize_t.
  JIT_CHECK(
      lhs->isA(TListExact) || lhs->isA(TTupleExact),
      "lhs must be a TListExact or TTupleExact, not a {}",
      lhs->type());
  JIT_CHECK(
      rhs->isA(TLongExact), "rhs must be a TLongExact, not a {}", rhs->type());
  // A free-threaded build must not hand out a borrowed reference to a list
  // slot; another thread can overwrite it at any time.  Exact tuples are
  // immutable once published, so their items stay valid while the tuple is
  // alive.
  JIT_CHECK(
      !kFreeThreadedBuild || lhs->isA(TTupleExact),
      "only valid for exact tuples in a free-threaded build, not a {}",
      lhs->type());

  if (rhs->type().hasObjectSpec()) {
    return checkConstantListOrTupleIndex(env, lhs, rhs);
  }

  env.emit<UseType>(lhs, lhs->isA(TListExact) ? TListExact : TTupleExact);
  env.emit<UseType>(rhs, TLongExact);

  // Unbox.  Optimize for the common case where the value is compact.
  Register* unboxed_index;
  if (const PrimitiveBox* box = asInt64Box(rhs)) {
    unboxed_index = box->value();
  } else {
    Register* is_compact_long = env.emit<IsCompactLong>(rhs);
    env.emit<Guard>(is_compact_long);

    unboxed_index = env.emit<PrimitiveUnbox>(
        env.emit<RefineType>(TLongCompact, rhs), TCInt64);
  }

  // Normalize
  Register* length = emitGetLengthInt64(env, lhs);
  Register* zero = env.emit<LoadConst>(Type::fromCInt(0, TCInt64));
  Register* is_negative = env.emit<PrimitiveCompare>(
      PrimitiveCompareOp::kLessThan, unboxed_index, zero);
  // Capture the dominating FrameState before emitCond splits the block.
  // The dominating Snapshot has the operands on the stack, matching what the
  // interpreter expects when re-executing the bytecode on deopt.
  const FrameState* dominating_fs = instr->getDominatingFrameState();
  JIT_CHECK(
      dominating_fs != nullptr,
      "no dominating FrameState for index bounds check");
  Register* normalized_index = env.emitCond(
      [&](BasicBlock* true_bb, BasicBlock* false_bb) {
        env.emit<CondBranch>(is_negative, true_bb, false_bb);
      },
      [&] {
        return env.emit<IntBinaryOp>(BinaryOpKind::kAdd, unboxed_index, length);
      },
      [&] { return unboxed_index; });

  // Check bounds
  env.emit<Snapshot>(*dominating_fs);
  Register* in_bounds = env.emit<PrimitiveCompare>(
      PrimitiveCompareOp::kLessThanUnsigned, normalized_index, length);
  env.emit<Guard>(in_bounds);

  return normalized_index;
}

Register* simplifySubscript(Env& env, const BinaryOp* instr) {
  BinaryOpKind op = instr->op();
  Register* lhs = instr->left();
  Register* rhs = instr->right();
  JIT_CHECK(
      op == BinaryOpKind::kSubscript,
      "simplifySubscript trying to optimize {}",
      op);

  if (lhs->isA(TDictExact)) {
    return env.emit<DictSubscr>(lhs, rhs, *instr->frameState());
  }
  if (!rhs->isA(TLongExact)) {
    return nullptr;
  }

  Type lhs_type = lhs->type();
  Type rhs_type = rhs->type();

  // Constant tuple subscripted by constant long.
  if (lhs_type <= TTupleExact && lhs_type.hasObjectSpec() &&
      rhs_type.hasObjectSpec()) {
    int overflow;
    Py_ssize_t index =
        PyLong_AsLongAndOverflow(rhs_type.objectSpec(), &overflow);
    if (!overflow) {
      BorrowedRef<> lhs_obj = lhs_type.objectSpec();
      if (index >= 0 && index < PyTuple_GET_SIZE(lhs_obj)) {
        BorrowedRef<> item = PyTuple_GET_ITEM(lhs_obj.get(), index);
        env.emit<UseType>(lhs, lhs_type);
        env.emit<UseType>(rhs, rhs_type);
        return env.emit<LoadConst>(
            Type::fromObject(env.func.env.addReference(item)));
      }
    }
  }

  // In free-threaded builds we can't use the borrowed LoadArrayItem path for
  // lists because another thread may overwrite the slot at any time.  With an
  // exact list, we can still skip PyObject_GetItem's generic dispatch by
  // emitting ListSubscr, which returns an owned reference via
  // PyList_GetItemRef.  Exact tuples are immutable once published, so their
  // items stay alive as long as the tuple does and keep the direct path.
  if (kFreeThreadedBuild && lhs->isA(TListExact)) {
    return env.emit<ListSubscr>(lhs, rhs, *instr->frameState());
  }

  if (lhs->isA(TListExact) || lhs->isA(TTupleExact)) {
    Register* adjusted_idx =
        unboxAndCheckListOrTupleIndex(env, instr, lhs, rhs);
    if (adjusted_idx == nullptr) {
      return nullptr;
    }
    Py_ssize_t offset = offsetof(PyTupleObject, ob_item);
    Register* array = lhs;
    // Lists carry a nested array of ob_item whereas tuples are variable-sized
    // structs.
    if (lhs->isA(TListExact)) {
      array = env.emit<LoadField>(
          lhs, "ob_item", offsetof(PyListObject, ob_item), TCPtr);
      offset = 0;
    }
    return env.emit<LoadArrayItem>(array, adjusted_idx, lhs, offset, TObject);
  }

  // Unicode subscript.
  if (lhs_type <= TUnicodeExact && rhs_type <= TLongExact) {
    // Constant fold.  Every Python C-API call below needs the GIL, both to read
    // the error indicator (PyErr_Occurred) and to create the new interned
    // string.
    if (lhs_type.hasObjectSpec() && rhs_type.hasObjectSpec()) {
      ThreadedCompileGILHolder lock;
      Py_ssize_t idx = PyLong_AsSsize_t(rhs_type.objectSpec());
      if (idx == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return nullptr;
      }
      Py_ssize_t n = PyUnicode_GetLength(lhs_type.objectSpec());
      if (idx < -n || idx >= n) {
        return nullptr;
      }

      if (idx < 0) {
        idx += n;
      }

      Py_UCS4 c = PyUnicode_ReadChar(lhs_type.objectSpec(), idx);
      PyObject* substr = PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, &c, 1);
      if (substr == nullptr) {
        return nullptr;
      }
      PyUnicode_InternInPlace(&substr);
      Ref<> result = Ref<>::steal(substr);

      // Use exact types since we're relying on the object specializations.
      env.emit<UseType>(lhs, lhs_type);
      env.emit<UseType>(rhs, rhs_type);
      return env.emit<LoadConst>(
          Type::fromObject(env.func.env.addReference(std::move(result))));
    }

    env.emit<UseType>(lhs, TUnicodeExact);
    env.emit<UseType>(rhs, TLongExact);
    Register* unboxed_idx = env.emit<IndexUnbox>(rhs);
    env.emit<IsNegativeAndErrOccurred>(unboxed_idx, *instr->frameState());
    Register* adjusted_idx =
        env.emit<CheckSequenceBounds>(lhs, unboxed_idx, *instr->frameState());
    return env.emit<UnicodeSubscr>(lhs, adjusted_idx, *instr->frameState());
  }

  return nullptr;
}

Register* simplifyBinaryOp(Env& env, const BinaryOp* instr) {
  BinaryOpKind op = instr->op();
  Register* lhs = instr->left();
  Register* rhs = instr->right();

  if (op == BinaryOpKind::kSubscript) {
    return simplifySubscript(env, instr);
  }

  if (lhs->isA(TLongExact) && rhs->isA(TLongExact)) {
    // All binary ops on TLong's return mutable so can be freely simplified with
    // no explicit check.
    if (op == BinaryOpKind::kMatrixMultiply) {
      // This will generate an error at runtime.
      return nullptr;
    }
    env.emit<UseType>(lhs, TLongExact);
    env.emit<UseType>(rhs, TLongExact);
    return env.emit<LongBinaryOp>(op, lhs, rhs, *instr->frameState());
  }

  if (lhs->isA(TFloatExact) && rhs->isA(TFloatExact) &&
      ((instr->op() == BinaryOpKind::kPower) ||
       FloatBinaryOp::slotMethod(instr->op()))) {
    env.emit<UseType>(lhs, TFloatExact);
    env.emit<UseType>(rhs, TFloatExact);
    return env.emit<FloatBinaryOp>(instr->op(), lhs, rhs, *instr->frameState());
  }

  // Mixed float/int binary ops where the int is a known constant: convert the
  // int to a double at compile time and emit an unboxed DoubleBinaryOp.  This
  // avoids going through CPython's generic binary op dispatch which would do
  // the int-to-float conversion at runtime.
  if ((op == BinaryOpKind::kAdd || op == BinaryOpKind::kSubtract ||
       op == BinaryOpKind::kMultiply || op == BinaryOpKind::kTrueDivide ||
       op == BinaryOpKind::kPower)) {
    Register* float_reg = nullptr;
    Register* int_reg = nullptr;
    bool int_on_right = false;

    if (lhs->isA(TFloatExact) && rhs->isA(TLongExact) &&
        rhs->type().hasObjectSpec()) {
      float_reg = lhs;
      int_reg = rhs;
      int_on_right = true;
    } else if (
        lhs->isA(TLongExact) && rhs->isA(TFloatExact) &&
        lhs->type().hasObjectSpec()) {
      float_reg = rhs;
      int_reg = lhs;
      int_on_right = false;
    }

    if (float_reg != nullptr) {
      int overflow;
      long long_val =
          PyLong_AsLongAndOverflow(int_reg->type().objectSpec(), &overflow);
      if (!overflow) {
        auto double_val = static_cast<double>(long_val);
        env.emit<UseType>(float_reg, TFloatExact);
        env.emit<UseType>(int_reg, int_reg->type());
        Register* unbox_float = env.emit<PrimitiveUnbox>(float_reg, TCDouble);
        Register* const_double =
            env.emit<LoadConst>(Type::fromCDouble(double_val));
        Register* unbox_left = int_on_right ? unbox_float : const_double;
        Register* unbox_right = int_on_right ? const_double : unbox_float;
        // Need to guard against division by zero.
        if (op == BinaryOpKind::kTrueDivide) {
          Register* zero = env.emit<LoadConst>(Type::fromCDouble(0.0));
          Register* is_nonzero = env.emit<PrimitiveCompare>(
              PrimitiveCompareOp::kNotEqual, unbox_right, zero);
          env.emitInstr<Guard>(is_nonzero);
        }
        Register* result =
            env.emit<DoubleBinaryOp>(op, unbox_left, unbox_right);
        return env.emit<PrimitiveBox>(result, TCDouble, *instr->frameState());
      }
    }
  }

  // Mixed float/int binary ops where the int is NOT a known constant: guard
  // that the int is compact (fits in a single 30-bit digit, thus losslessly
  // convertible to double), unbox both to CDouble, and emit DoubleBinaryOp.
  if ((op == BinaryOpKind::kAdd || op == BinaryOpKind::kSubtract ||
       op == BinaryOpKind::kMultiply || op == BinaryOpKind::kTrueDivide ||
       op == BinaryOpKind::kPower)) {
    Register* float_reg = nullptr;
    Register* int_reg = nullptr;
    bool int_on_right = false;

    if (lhs->isA(TFloatExact) && rhs->isA(TLongExact) &&
        !rhs->type().hasObjectSpec()) {
      float_reg = lhs;
      int_reg = rhs;
      int_on_right = true;
    } else if (
        lhs->isA(TLongExact) && rhs->isA(TFloatExact) &&
        !lhs->type().hasObjectSpec()) {
      float_reg = rhs;
      int_reg = lhs;
      int_on_right = false;
    }

    if (float_reg != nullptr) {
      env.emit<UseType>(float_reg, TFloatExact);
      env.emit<UseType>(int_reg, TLongExact);
      // Guard that the long is compact (at most one digit, fits in double).
      Register* compact_int =
          env.emit<GuardType>(TLongCompact, int_reg, *instr->frameState());
      // Unbox the compact long to CInt64 and convert to CDouble.
      Register* unbox_int = env.emit<PrimitiveUnbox>(compact_int, TCInt64);
      Register* int_as_double = env.emit<PrimitiveConvert>(unbox_int, TCDouble);
      // Unbox the float to CDouble.
      Register* unbox_float = env.emit<PrimitiveUnbox>(float_reg, TCDouble);
      Register* unbox_left = int_on_right ? unbox_float : int_as_double;
      Register* unbox_right = int_on_right ? int_as_double : unbox_float;
      // Need to guard against division by zero.
      if (op == BinaryOpKind::kTrueDivide) {
        Register* zero = env.emit<LoadConst>(Type::fromCDouble(0.0));
        Register* is_nonzero = env.emit<PrimitiveCompare>(
            PrimitiveCompareOp::kNotEqual, unbox_right, zero);
        env.emitInstr<Guard>(is_nonzero);
      }
      Register* result = env.emit<DoubleBinaryOp>(op, unbox_left, unbox_right);
      return env.emit<PrimitiveBox>(result, TCDouble, *instr->frameState());
    }
  }

  if ((lhs->isA(TUnicodeExact) && rhs->isA(TLongExact)) &&
      (op == BinaryOpKind::kMultiply)) {
    Register* unboxed_rhs = env.emit<IndexUnbox>(rhs, PyExc_OverflowError);
    env.emit<IsNegativeAndErrOccurred>(unboxed_rhs, *instr->frameState());
    return env.emit<UnicodeRepeat>(lhs, unboxed_rhs, *instr->frameState());
  }

  if ((lhs->isA(TUnicodeExact) && rhs->isA(TUnicodeExact)) &&
      (op == BinaryOpKind::kAdd)) {
    return env.emit<UnicodeConcat>(lhs, rhs, *instr->frameState());
  }

  // Unsupported case.
  return nullptr;
}

// Convert `x op= y` into `x = x op y`.  Ints and floats are immutable, so the
// two are equivalent, and the binary forms have further simplification cases.
Register* simplifyInPlaceOp(Env& env, const InPlaceOp* instr) {
  Register* lhs = instr->left();
  Register* rhs = instr->right();
  BinaryOpKind op = toBinaryOpKind(instr->op());

  if (lhs->isA(TLongExact) && rhs->isA(TLongExact)) {
    if (op == BinaryOpKind::kMatrixMultiply) {
      // This will generate an error at runtime.
      return nullptr;
    }
    env.emit<UseType>(lhs, TLongExact);
    env.emit<UseType>(rhs, TLongExact);
    return env.emit<LongBinaryOp>(op, lhs, rhs, *instr->frameState());
  }

  if (lhs->isA(TFloatExact) && rhs->isA(TFloatExact) &&
      (op == BinaryOpKind::kPower || FloatBinaryOp::slotMethod(op))) {
    env.emit<UseType>(lhs, TFloatExact);
    env.emit<UseType>(rhs, TFloatExact);
    return env.emit<FloatBinaryOp>(op, lhs, rhs, *instr->frameState());
  }
  return nullptr;
}

Register* simplifyLongBinaryOp(Env& env, const LongBinaryOp* instr) {
  Register* left = instr->left();
  Register* right = instr->right();
  Type left_type = left->type();
  Type right_type = right->type();
  const BinaryOpKind op = instr->op();

  // Constant folding.
  if (left_type.hasObjectSpec() && right_type.hasObjectSpec()) {
    ThreadedCompileGILHolder lock;
    Ref<> result;
    if (op == BinaryOpKind::kPower) {
      result = Ref<>::steal(PyLong_Type.tp_as_number->nb_power(
          left_type.objectSpec(), right_type.objectSpec(), Py_None));
    } else {
      binaryfunc helper = instr->slotMethod();
      result = Ref<>::steal(
          (*helper)(left_type.objectSpec(), right_type.objectSpec()));
    }
    if (result == nullptr) {
      PyErr_Clear();
      return nullptr;
    }
    env.emit<UseType>(instr->left(), left_type);
    env.emit<UseType>(instr->right(), right_type);
    return env.emit<LoadConst>(
        Type::fromObject(env.func.env.addReference(std::move(result))));
  }

  // Normalize constants to the right for commutative ops.
  if ((op == BinaryOpKind::kAdd || op == BinaryOpKind::kMultiply) &&
      left_type.hasObjectSpec() && !right_type.hasObjectSpec()) {
    std::swap(left, right);
    std::swap(left_type, right_type);
  }

  auto right_res = getLongConstant(right_type);
  if (!right_res.has_value()) {
    return nullptr;
  }
  Py_ssize_t right_v = *right_res;

  // Identities.
  if ((op == BinaryOpKind::kAdd && right_v == 0) ||
      (op == BinaryOpKind::kSubtract && right_v == 0) ||
      (op == BinaryOpKind::kMultiply && right_v == 1)) {
    env.emit<UseType>(right, right_type);
    return left;
  }

  // X * 2 --> X + X.
  if (op == BinaryOpKind::kMultiply && right_v == 2) {
    env.emit<UseType>(right, right_type);
    return env.emit<LongBinaryOp>(
        BinaryOpKind::kAdd, left, left, *instr->frameState());
  }

  // Not many more optimizations we can do, as each operation is a call to a
  // runtime helper.  Doesn't make sense to turn something like `X * 4` into a
  // series of additions as that'll be more expensive.

  return nullptr;
}

Register* simplifyFloatBinaryOp(Env& env, const FloatBinaryOp* instr) {
  BinaryOpKind op = instr->op();

  // Transform add/sub/mul to unboxed double operations.  These never raise
  // exceptions for any double inputs, guards aren't needed.
  if (op == BinaryOpKind::kAdd || op == BinaryOpKind::kSubtract ||
      op == BinaryOpKind::kMultiply) {
    Register* unbox_left = env.emit<PrimitiveUnbox>(instr->left(), TCDouble);
    Register* unbox_right = env.emit<PrimitiveUnbox>(instr->right(), TCDouble);
    Register* result = env.emit<DoubleBinaryOp>(op, unbox_left, unbox_right);
    return env.emit<PrimitiveBox>(result, TCDouble, *instr->frameState());
  }

  // True-divide is similar to add/sub/mul, but needs to guard against division
  // by zero as that would raise a ZeroDivisionError in the interpreter.
  if (op == BinaryOpKind::kTrueDivide) {
    Register* unbox_left = env.emit<PrimitiveUnbox>(instr->left(), TCDouble);
    Register* unbox_right = env.emit<PrimitiveUnbox>(instr->right(), TCDouble);
    Register* zero = env.emit<LoadConst>(Type::fromCDouble(0.0));
    Register* is_nonzero = env.emit<PrimitiveCompare>(
        PrimitiveCompareOp::kNotEqual, unbox_right, zero);
    env.emitInstr<Guard>(is_nonzero);
    Register* result = env.emit<DoubleBinaryOp>(op, unbox_left, unbox_right);
    return env.emit<PrimitiveBox>(result, TCDouble, *instr->frameState());
  }

  // `x ** 0.5`, convert to the unboxed path.  The LIR generator can lower this
  // into a call to sqrt().
  if (op == BinaryOpKind::kPower) {
    Type right_type = instr->right()->type();
    if (right_type.hasObjectSpec() && PyFloat_Check(right_type.objectSpec()) &&
        PyFloat_AS_DOUBLE(right_type.objectSpec()) == 0.5) {
      Register* unbox_left = env.emit<PrimitiveUnbox>(instr->left(), TCDouble);
      Register* half = env.emit<LoadConst>(Type::fromCDouble(0.5));
      Register* result =
          env.emit<DoubleBinaryOp>(BinaryOpKind::kPower, unbox_left, half);
      return env.emit<PrimitiveBox>(result, TCDouble, *instr->frameState());
    }
  }

  Type left_type = instr->left()->type();
  Type right_type = instr->right()->type();

  if (!left_type.hasObjectSpec() || !right_type.hasObjectSpec()) {
    return nullptr;
  }

  ThreadedCompileGILHolder lock;
  Ref<> result;

  if (instr->op() == BinaryOpKind::kPower) {
    result = Ref<>::steal(PyFloat_Type.tp_as_number->nb_power(
        left_type.objectSpec(), right_type.objectSpec(), Py_None));
  } else {
    binaryfunc helper = instr->slotMethod();
    result = Ref<>::steal(
        (*helper)(left_type.objectSpec(), right_type.objectSpec()));
  }

  if (result == nullptr) {
    PyErr_Clear();
    return nullptr;
  }

  env.emit<UseType>(instr->left(), left_type);
  env.emit<UseType>(instr->right(), right_type);
  return env.emit<LoadConst>(
      Type::fromObject(env.func.env.addReference(std::move(result))));
}

Register* simplifyUnaryOp(Env& env, const UnaryOp* instr) {
  Register* operand = instr->operand();

  if (instr->op() == UnaryOpKind::kNot && operand->isA(TBool)) {
    if (operand->type().hasObjectSpec()) {
      env.emit<UseType>(operand, operand->type());
      return env.emit<LoadConst>(Type::fromObject(
          Py_IsTrue(operand->type().objectSpec()) ? Py_False : Py_True));
    }

    env.emit<UseType>(operand, TBool);
    return env.emit<UnaryNot>(operand);
  }

  return nullptr;
}

// Truncate a 64-bit result to the width of the `CInt` type `type`.
Type truncateToIntType(uint64_t value, Type type) {
  return type <= TCSigned
      ? Type::truncatedCInt(static_cast<int64_t>(value), type)
      : Type::truncatedCUInt(value, type);
}

// `IntBinaryOp` works on fixed-width integers and wraps on overflow.  Only ops
// whose low bits depend on nothing but the low bits of their inputs are
// folded, so computing at 64 bits and truncating to the operand width gives
// what the generated code computes.  Shifts and divisions are not folded, as
// that would mean replicating how the generated code handles out-of-range
// shift counts and zero divisors.
std::optional<Type> foldIntBinaryOp(BinaryOpKind op, Type left, Type right) {
  Type type = left.unspecialized();
  if (!left.hasIntSpec() || !right.hasIntSpec() || !(type <= TCInt)) {
    return std::nullopt;
  }
  auto l = static_cast<uint64_t>(left.intSpec());
  auto r = static_cast<uint64_t>(right.intSpec());
  uint64_t result = 0;
  switch (op) {
    case BinaryOpKind::kAdd:
      result = l + r;
      break;
    case BinaryOpKind::kSubtract:
      result = l - r;
      break;
    case BinaryOpKind::kMultiply:
      result = l * r;
      break;
    case BinaryOpKind::kAnd:
      result = l & r;
      break;
    case BinaryOpKind::kOr:
      result = l | r;
      break;
    case BinaryOpKind::kXor:
      result = l ^ r;
      break;
    default:
      return std::nullopt;
  }
  return truncateToIntType(result, type);
}

// Whether every value bit of an int-specialized `CInt` or `CBool` type is set.
bool isAllOnes(Type type) {
  if (type <= TCBool) {
    return type.intSpec() == 1;
  }
  Type unspecialized = type.unspecialized();
  if (unspecialized <= TCSigned) {
    return type.intSpec() == -1;
  }
  return type.intSpec() ==
      Type::truncatedCUInt(~uint64_t{0}, unspecialized).intSpec();
}

Register* simplifyIntBinaryOp(Env& env, const IntBinaryOp* instr) {
  Register* lhs = instr->left();
  Register* rhs = instr->right();
  BinaryOpKind op = instr->op();

  if (auto folded = foldIntBinaryOp(op, lhs->type(), rhs->type())) {
    env.emit<UseType>(lhs, lhs->type());
    env.emit<UseType>(rhs, rhs->type());
    return env.emit<LoadConst>(*folded);
  }

  // Both operands have the same type, so either one can stand in for the
  // result.  Normalize constants to the right for commutative ops.
  bool commutative = op == BinaryOpKind::kAdd ||
      op == BinaryOpKind::kMultiply || op == BinaryOpKind::kAnd ||
      op == BinaryOpKind::kOr || op == BinaryOpKind::kXor;
  if (commutative && lhs->type().hasIntSpec()) {
    std::swap(lhs, rhs);
  }
  Type rhs_type = rhs->type();
  if (!rhs_type.hasIntSpec()) {
    return nullptr;
  }
  intptr_t value = rhs_type.intSpec();

  // Identity and absorbing elements.
  Register* result = nullptr;
  switch (op) {
    case BinaryOpKind::kAdd:
    case BinaryOpKind::kSubtract:
    case BinaryOpKind::kXor:
    case BinaryOpKind::kLShift:
    case BinaryOpKind::kRShift:
    case BinaryOpKind::kRShiftUnsigned:
      result = value == 0 ? lhs : nullptr;
      break;
    case BinaryOpKind::kMultiply:
      result = value == 0 ? rhs : value == 1 ? lhs : nullptr;
      break;
    case BinaryOpKind::kFloorDivide:
    case BinaryOpKind::kFloorDivideUnsigned:
      result = value == 1 ? lhs : nullptr;
      break;
    case BinaryOpKind::kAnd:
      result = value == 0 ? rhs : isAllOnes(rhs_type) ? lhs : nullptr;
      break;
    case BinaryOpKind::kOr:
      result = value == 0 ? lhs : isAllOnes(rhs_type) ? rhs : nullptr;
      break;
    default:
      break;
  }
  if (result != nullptr) {
    env.emit<UseType>(rhs, rhs_type);
  }
  return result;
}

// Negation and bitwise inversion wrap like `IntBinaryOp`, so they are computed
// at 64 bits and truncated to the operand width.
std::optional<Type> foldIntUnaryOp(PrimitiveUnaryOpKind op, Type value) {
  Type type = value.unspecialized();
  if (!value.hasIntSpec() || !(type <= TCInt)) {
    return std::nullopt;
  }
  auto v = static_cast<uint64_t>(value.intSpec());
  switch (op) {
    case PrimitiveUnaryOpKind::kNegateInt:
      return truncateToIntType(0 - v, type);
    case PrimitiveUnaryOpKind::kInvertInt:
      return truncateToIntType(~v, type);
    case PrimitiveUnaryOpKind::kNotInt:
      break;
  }
  return std::nullopt;
}

Register* simplifyPrimitiveUnaryOp(Env& env, const PrimitiveUnaryOp* instr) {
  PrimitiveUnaryOpKind op = instr->op();
  Register* value = instr->value();
  Type value_type = value->type();
  const Instr* value_instr = value->instr();
  std::optional<PrimitiveUnaryOpKind> inner_op;
  if (value_instr->isPrimitiveUnaryOp()) {
    inner_op = static_cast<const PrimitiveUnaryOp*>(value_instr)->op();
  }

  if (op != PrimitiveUnaryOpKind::kNotInt) {
    if (auto folded = foldIntUnaryOp(op, value_type)) {
      env.emit<UseType>(value, value_type);
      return env.emit<LoadConst>(*folded);
    }
    // -(-x) --> x and ~(~x) --> x.  Both ops produce a value of the operand's
    // width, so this holds for every input, including the minimum signed value.
    if (inner_op == op) {
      return value_instr->getOperand(0);
    }
    return nullptr;
  }

  if (value_type.hasIntSpec()) {
    env.emit<UseType>(value, value_type);
    return env.emit<LoadConst>(Type::fromCBool(value_type.intSpec() == 0));
  }

  // !!b --> b, when b is already a CBool.
  if (inner_op == PrimitiveUnaryOpKind::kNotInt) {
    Register* inner = value_instr->getOperand(0);
    if (inner->isA(TCBool)) {
      return inner;
    }
  }

  // !(a CMP b) --> a !CMP b.
  if (value_instr->isPrimitiveCompare()) {
    auto compare = static_cast<const PrimitiveCompare*>(value_instr);
    PrimitiveCompareOp compare_op = compare->op();
    bool is_equality = compare_op == PrimitiveCompareOp::kEqual ||
        compare_op == PrimitiveCompareOp::kNotEqual;
    if (is_equality ||
        (!compare->left()->type().couldBe(TCDouble) &&
         !compare->right()->type().couldBe(TCDouble))) {
      return env.emit<PrimitiveCompare>(
          negateCompareOp(compare_op), compare->left(), compare->right());
    }
  }

  return nullptr;
}

// Signed comparisons require signed operands to avoid reinterpreting unsigned
// values as negative.  Sign extension preserves unsigned ordering at any width.
std::optional<bool>
foldOrderedIntCompare(PrimitiveCompareOp op, Type left, Type right) {
  if (!left.hasIntSpec() || !right.hasIntSpec() ||
      left.unspecialized() != right.unspecialized()) {
    return std::nullopt;
  }
  bool is_signed = left <= TCSigned;
  intptr_t l = left.intSpec();
  intptr_t r = right.intSpec();
  auto ul = static_cast<uintptr_t>(l);
  auto ur = static_cast<uintptr_t>(r);
  switch (op) {
    case PrimitiveCompareOp::kEqual:
    case PrimitiveCompareOp::kNotEqual:
      break;
    case PrimitiveCompareOp::kLessThan:
      return is_signed ? std::optional{l < r} : std::nullopt;
    case PrimitiveCompareOp::kLessThanEqual:
      return is_signed ? std::optional{l <= r} : std::nullopt;
    case PrimitiveCompareOp::kGreaterThan:
      return is_signed ? std::optional{l > r} : std::nullopt;
    case PrimitiveCompareOp::kGreaterThanEqual:
      return is_signed ? std::optional{l >= r} : std::nullopt;
    case PrimitiveCompareOp::kLessThanUnsigned:
      return ul < ur;
    case PrimitiveCompareOp::kLessThanEqualUnsigned:
      return ul <= ur;
    case PrimitiveCompareOp::kGreaterThanUnsigned:
      return ul > ur;
    case PrimitiveCompareOp::kGreaterThanEqualUnsigned:
      return ul >= ur;
  }
  return std::nullopt;
}

// C++ comparisons follow IEEE 754, as does the generated code.  Every
// comparison involving a NaN is false except !=.
std::optional<bool>
foldDoubleCompare(PrimitiveCompareOp op, Type left, Type right) {
  if (!left.hasDoubleSpec() || !right.hasDoubleSpec()) {
    return std::nullopt;
  }
  double l = left.doubleSpec();
  double r = right.doubleSpec();
  switch (op) {
    case PrimitiveCompareOp::kEqual:
      return l == r;
    case PrimitiveCompareOp::kNotEqual:
      return l != r;
    case PrimitiveCompareOp::kLessThan:
    case PrimitiveCompareOp::kLessThanUnsigned:
      return l < r;
    case PrimitiveCompareOp::kLessThanEqual:
    case PrimitiveCompareOp::kLessThanEqualUnsigned:
      return l <= r;
    case PrimitiveCompareOp::kGreaterThan:
    case PrimitiveCompareOp::kGreaterThanUnsigned:
      return l > r;
    case PrimitiveCompareOp::kGreaterThanEqual:
    case PrimitiveCompareOp::kGreaterThanEqualUnsigned:
      return l >= r;
  }
  return std::nullopt;
}

Register* simplifyPrimitiveCompare(Env& env, const PrimitiveCompare* instr) {
  Register* left = instr->getOperand(0);
  Register* right = instr->getOperand(1);
  PrimitiveCompareOp op = instr->op();
  bool commutative =
      op == PrimitiveCompareOp::kEqual || op == PrimitiveCompareOp::kNotEqual;

  // Constant fold for ints and doubles.
  std::optional<bool> result =
      foldOrderedIntCompare(op, left->type(), right->type());
  if (!result.has_value()) {
    result = foldDoubleCompare(op, left->type(), right->type());
  }
  if (result.has_value()) {
    env.emit<UseType>(left, left->type());
    env.emit<UseType>(right, right->type());
    return env.emit<LoadConst>(Type::fromCBool(*result));
  }

  if (commutative) {
    auto do_cbool = [&](bool value) {
      env.emit<UseType>(left, left->type());
      env.emit<UseType>(right, right->type());
      return env.emit<LoadConst>(Type::fromCBool(
          op == PrimitiveCompareOp::kNotEqual ? !value : value));
    };
    if (!left->type().couldBe(right->type())) {
      return do_cbool(false);
    }
    if (left->type().hasIntSpec() && right->type().hasIntSpec()) {
      return do_cbool(left->type().intSpec() == right->type().intSpec());
    }
    if (left->type().hasObjectSpec() && right->type().hasObjectSpec()) {
      return do_cbool(left->type().objectSpec() == right->type().objectSpec());
    }
  }

  // Canonicalize constants to the right for == and !=.
  if (commutative &&
      ((left->type().hasObjectSpec() && !right->type().hasObjectSpec()) ||
       (left->type().hasIntSpec() && !right->type().hasIntSpec()))) {
    std::swap(left, right);
  }

  // Note: PrimitiveCompare for boxed objects only applies for == and !=, which
  // are pointer comparisons.  == means `is` and != means `not is`.

  // box(b) == True --> b
  if (op == PrimitiveCompareOp::kEqual && left->instr()->isPrimitiveBoxBool() &&
      right->type().asObject() == Py_True) {
    env.emit<UseType>(right, right->type());
    return left->instr()->getOperand(0);
  }
  // box(b) == False --> !b
  if (op == PrimitiveCompareOp::kEqual && left->instr()->isPrimitiveBoxBool() &&
      right->type().asObject() == Py_False) {
    env.emit<UseType>(right, right->type());
    return env.emit<PrimitiveUnaryOp>(
        PrimitiveUnaryOpKind::kNotInt, left->instr()->getOperand(0));
  }
  // box(b1) CMP box(b2) --> b1 CMP b2
  if (left->instr()->isPrimitiveBoxBool() &&
      right->instr()->isPrimitiveBoxBool()) {
    return env.emit<PrimitiveCompare>(
        op, left->instr()->getOperand(0), right->instr()->getOperand(0));
  }

  // box(n) CMP 0 --> n CMP 0, special case as boxing or constructing a 0 will
  // always result in the same cached Python object.
  if (const PrimitiveBox* box = asInt64Box(left)) {
    if (commutative && right->type().asObject() == _PyLong_GetZero()) {
      env.emit<UseType>(right, right->type());
      Register* zero = env.emit<LoadConst>(Type::fromCInt(0, TCInt64));
      return env.emit<PrimitiveCompare>(op, box->value(), zero);
    }
  }

  return nullptr;
}

Register* simplifyPrimitiveBox(Env& env, const PrimitiveBox* instr) {
  Register* input = instr->value();
  // Like the generated code, pick the conversion from the value's type rather
  // than the instruction's declared type.
  Type ty = input->type();
  bool is_int = ty.hasIntSpec() && (ty <= TCSigned || ty <= TCUnsigned);
  if (!is_int && !ty.hasDoubleSpec()) {
    return nullptr;
  }

  ThreadedCompileGILHolder lock;
  Ref<> boxed;
  if (is_int) {
    boxed = Ref<>::steal(
        ty <= TCSigned ? PyLong_FromSsize_t(ty.intSpec())
                       : PyLong_FromSize_t(static_cast<size_t>(ty.intSpec())));
  } else {
    boxed = Ref<>::steal(PyFloat_FromDouble(ty.doubleSpec()));
  }

  if (boxed == nullptr) {
    PyErr_Clear();
    return nullptr;
  }

  env.emit<UseType>(input, ty);
  return env.emit<LoadConst>(
      Type::fromObject(env.func.env.addReference(std::move(boxed))));
}

Register* simplifyPrimitiveBoxBool(Env& env, const PrimitiveBoxBool* instr) {
  Register* input = instr->getOperand(0);
  if (input->type().hasIntSpec()) {
    env.emit<UseType>(input, input->type());
    auto bool_obj = input->type().intSpec() ? Py_True : Py_False;
    return env.emit<LoadConst>(Type::fromObject(bool_obj));
  }
  return nullptr;
}

Register* simplifyUnbox(Env& env, const Instr* instr) {
  Register* input_value = instr->getOperand(0);
  Type output_type = instr->output()->type();
  if (input_value->instr()->isPrimitiveBox()) {
    // Simplify unbox(box(x)) -> x
    const auto box = static_cast<PrimitiveBox*>(input_value->instr());
    if (box->type() == output_type) {
      // We can't optimize away the potential overflow in unboxing.
      return box->getOperand(0);
    }
  }
  // Ensure that we are dealing with either a integer or a double.
  Type input_value_type = input_value->type();
  if (!(input_value_type.hasObjectSpec())) {
    return nullptr;
  }
  PyObject* value = input_value_type.objectSpec();
  if (output_type <= (TCSigned | TCUnsigned)) {
    if (!PyLong_Check(value)) {
      return nullptr;
    }
    int overflow = 0;
    long number =
        PyLong_AsLongAndOverflow(input_value_type.objectSpec(), &overflow);
    if (overflow != 0) {
      return nullptr;
    }
    if (output_type <= TCSigned) {
      if (!Type::cIntFitsType(number, output_type)) {
        return nullptr;
      }
      return env.emit<LoadConst>(Type::fromCInt(number, output_type));
    } else {
      if (!Type::cuIntFitsType(number, output_type)) {
        return nullptr;
      }
      return env.emit<LoadConst>(Type::fromCUInt(number, output_type));
    }
  } else if (output_type <= TCDouble) {
    if (!PyFloat_Check(value)) {
      return nullptr;
    }
    double number = PyFloat_AS_DOUBLE(input_value_type.objectSpec());
    return env.emit<LoadConst>(Type::fromCDouble(number));
  }
  return nullptr;
}

#if PY_VERSION_HEX >= 0x030E0000

Register* simplifyLoadAttrSplitDict(
    Env& env,
    const LoadAttr* load_attr,
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<PyUnicodeObject> name) {
  if constexpr (kFreeThreadedBuild) {
    // See T255055907.
    return nullptr;
  }

  if (!PyType_HasFeature(type, Py_TPFLAGS_INLINE_VALUES)) {
    return nullptr;
  }
  BorrowedRef<PyHeapTypeObject> heap_type{type};
  if (heap_type->ht_cached_keys == nullptr) {
    return nullptr;
  }
  PyDictKeysObject* keys = heap_type->ht_cached_keys;
  Py_ssize_t attr_idx = getDictKeysIndex(keys, name);
  if (attr_idx == -1) {
    return nullptr;
  }
  // T244151823: For now we deopt on the type keys changing and in that case,
  // de-opt the whole function. Ideally we'd just skip to the slow-path in this
  // case.
  Register* receiver = load_attr->getOperand(0);
  auto patchpoint = env.emitInstr<DeoptPatchpoint>(
      env.func.allocateCodePatcher<SplitDictDeoptPatcher>(type, name, keys));
  env.func.env.addReference(name);
  patchpoint->setGuiltyReg(receiver);
  patchpoint->setDescr(DeoptDescr::kSplitDictDeoptPatcher);
  env.emit<UseType>(receiver, receiver->type());

  Register* inline_values_valid = env.emit<LoadField>(
      receiver,
      "inline_values.valid",
      type->tp_basicsize + offsetof(PyDictValues, valid),
      TCUInt8);

  return env.emitCond(
      [&](BasicBlock* bb1, BasicBlock* bb2) {
        env.emit<CondBranch>(inline_values_valid, bb1, bb2);
      },
      [&] { // Inline values are valid.
        Register* maybe_attr = env.emit<LoadField>(
            receiver,
            unicodeAsString(name),
            attr_idx * sizeof(PyObject*) + type->tp_basicsize +
                offsetof(PyDictValues, values),
            TOptObject);
        Register* attr =
            env.emit<CheckField>(maybe_attr, name, *load_attr->frameState());
        static_cast<CheckField*>(attr->instr())->setGuiltyReg(receiver);
        return attr;
      },
      [&] { // Not valid - slow-path, call getattr.
        return env.emitVariadic<LoadAttr>(
            1,
            receiver,
            load_attr->name(),
            *load_attr->frameState(),
            /* already_optimized= */ true);
      });
}

#else

// Attempt to simplify the given LoadAttr to a split dict load. Assumes various
// sanity checks have already passed:
// - The receiver has a known, exact type.
// - The type has a valid version tag.
// - The type doesn't have a descriptor at the attribute name.
Register* simplifyLoadAttrSplitDict(
    Env& env,
    const LoadAttr* load_attr,
    BorrowedRef<PyTypeObject> type,
    BorrowedRef<PyUnicodeObject> name) {
  if (!PyType_HasFeature(type, Py_TPFLAGS_MANAGED_DICT)) {
    return nullptr;
  }
  BorrowedRef<PyHeapTypeObject> ht(type);
  if (ht->ht_cached_keys == nullptr) {
    return nullptr;
  }
  PyDictKeysObject* keys = ht->ht_cached_keys;
  Py_ssize_t attr_idx = getDictKeysIndex(keys, name);
  if (attr_idx == -1) {
    return nullptr;
  }

  Register* receiver = load_attr->getOperand(0);
  auto patchpoint = env.emitInstr<DeoptPatchpoint>(
      env.func.allocateCodePatcher<SplitDictDeoptPatcher>(type, name, keys));
  env.func.env.addReference(name);
  patchpoint->setGuiltyReg(receiver);
  patchpoint->setDescr(DeoptDescr::kSplitDictDeoptPatcher);
  env.emit<UseType>(receiver, receiver->type());

  // PyDictOrValues is stored at -3 per _PyObject_DictOrValuesPointer
  Register* obj_dict = env.emit<LoadField>(
      receiver, "__dict__", -3 * sizeof(PyObject*), TOptDict);
  // We pass the attribute's name to this CheckField (not "__dict__") because
  // ultimately it means that the attribute we're trying to load is missing,
  // and the AttributeError to be raised should contain the attribute's name.
  Register* checked_dict =
      env.emit<CheckField>(obj_dict, name, *load_attr->frameState());
  static_cast<CheckField*>(checked_dict->instr())->setGuiltyReg(receiver);

  Register* one = env.emit<LoadConst>(Type::fromCUInt(1, TCUInt64));
  Register* dict_ptr = env.emit<BitCast>(checked_dict, TCUInt64);
  Register* is_values =
      env.emit<IntBinaryOp>(BinaryOpKind::kAnd, dict_ptr, one);
  auto guard = env.emitInstr<Guard>(is_values);
  guard->setGuiltyReg(receiver);
  guard->setDescr(DeoptDescr::kDictValuesCheck);
  Register* values = env.emit<IntBinaryOp>(BinaryOpKind::kAdd, dict_ptr, one);
  Register* values_obj = env.emit<BitCast>(values, TOptObject);
  Register* attr = env.emit<LoadField>(
      values_obj, "attr", attr_idx * sizeof(PyObject*), TOptObject);

  Register* checked_attr =
      env.emit<CheckField>(attr, name, *load_attr->frameState());
  static_cast<CheckField*>(checked_attr->instr())->setGuiltyReg(receiver);

  return checked_attr;
}
#endif

// For LoadAttr instructions that resolve to a descriptor, DescrInfo holds
// unpacked state that's used by a number of different simplification cases.
struct DescrInfo {
  FrameState* frame_state;
  Register* receiver;
  Type type;
  BorrowedRef<PyTypeObject> py_type;
  BorrowedRef<PyUnicodeObject> attr_name;
  BorrowedRef<> descr;
};

void emitTypeAttrDeoptPatcher(
    Env& env,
    const DescrInfo& info,
    DeoptDescr description) {
  if (_PyClassLoader_IsImmutable(info.py_type)) {
    return;
  }

  // The descriptor could be from a base type, but PyType_Modified() also
  // notifies subtypes of the modified type, so we only have to watch the
  // object's type.
  auto patchpoint = env.emitInstr<DeoptPatchpoint>(
      env.func.allocateCodePatcher<TypeAttrDeoptPatcher>(
          info.py_type, info.attr_name, info.descr));
  env.func.env.addReference(info.attr_name);
  env.func.env.addReference(info.descr);
  patchpoint->setGuiltyReg(info.receiver);
  patchpoint->setDescr(description);
}

Register* simplifyLoadAttrMemberDescr(Env& env, const DescrInfo& info) {
  if (Py_TYPE(info.descr) != &PyMemberDescr_Type) {
    return nullptr;
  }

  // PyMemberDescrs are data descriptors, so we don't need to check if the
  // instance dictionary overrides the descriptor.
  PyMemberDef* def =
      reinterpret_cast<PyMemberDescrObject*>(info.descr.get())->d_member;
  if (def->flags & READ_RESTRICTED) {
    // This should be rare and requires raising an audit event; see
    // Objects/descrobject.c:member_get().
    return nullptr;
  }

  if (def->type == T_OBJECT || def->type == T_OBJECT_EX) {
    const char* name_cstr = PyUnicode_AsUTF8(info.attr_name);
    if (name_cstr == nullptr) {
      PyErr_Clear();
      name_cstr = "<unknown>";
    }
    emitTypeAttrDeoptPatcher(env, info, DeoptDescr::kMemberDescriptorAttribute);
    env.emit<UseType>(info.receiver, info.type);
    Register* field =
        env.emit<LoadField>(info.receiver, name_cstr, def->offset, TOptObject);
    if (def->type == T_OBJECT_EX) {
      auto check_field =
          env.emitInstr<CheckField>(field, info.attr_name, *info.frame_state);
      check_field->setGuiltyReg(info.receiver);
      return check_field->output();
    }

    return env.emitCond(
        [&](BasicBlock* bb1, BasicBlock* bb2) {
          env.emit<CondBranch>(field, bb1, bb2);
        },
        [&] { // Field is set
          return env.emit<RefineType>(TObject, field);
        },
        [&] { // Field is nullptr
          return env.emit<LoadConst>(TNoneType);
        });
  }
  return nullptr;
}

Register* simplifyLoadAttrProperty(Env& env, const DescrInfo& info) {
  if (Py_TYPE(info.descr) != &PyProperty_Type) {
    return nullptr;
  }
  auto property = reinterpret_cast<Ci_propertyobject*>(info.descr.get());
  // property.__init__() can replace and free the getter at any point, so read
  // and own it under one lock rather than borrowing it for the compile.
  BorrowedRef<> getter{env.func.env.addReference([&] {
    ThreadedCompileGILHolder guard;
    return Ref<>::create(property->prop_get);
  }())};
  if (getter == nullptr) {
    return nullptr;
  }

  emitTypeAttrDeoptPatcher(env, info, DeoptDescr::kPropertyAttribute);
  env.emit<UseType>(info.receiver, info.type);
  // property.__init__() replaces the getter without modifying the type, so the
  // type watch doesn't cover it: re-read the getter and guard its identity.
  Register* property_obj = env.emit<LoadConst>(
      Type::fromObject(env.func.env.addReference(info.descr)));
  Register* current_getter = env.emit<LoadField>(
      property_obj,
      "prop_get",
      offsetof(Ci_propertyobject, prop_get),
      TOptObject);
  auto guard = env.emitInstr<GuardIs>(getter, current_getter);
  guard->setGuiltyReg(info.receiver);
  guard->setDescr(DeoptDescr::kPropertyAttribute);
  auto call = env.emitRawInstr<VectorCall>(
      2, env.func.env.allocateRegister(), CallFlags::None, *info.frame_state);
  call->setOperand(0, guard->output());
  call->setOperand(1, info.receiver);
  return call->output();
}

Register* simplifyLoadAttrGenericDescriptor(Env& env, const DescrInfo& info) {
  BorrowedRef<PyTypeObject> descr_type = Py_TYPE(info.descr);
  descrgetfunc descr_get = descr_type->tp_descr_get;
  descrsetfunc descr_set = descr_type->tp_descr_set;
  if (descr_get == nullptr || descr_set == nullptr) {
    return nullptr;
  }

  emitTypeAttrDeoptPatcher(env, info, DeoptDescr::kGenericDescriptorAttribute);
  if (!_PyClassLoader_IsImmutable(descr_type)) {
    // We unfortunately have to use a generic TypeDeoptPatcher here that
    // patches on any changes to the type, since type_setattro() calls
    // PyType_Modified() before updating tp_descr_{get,set}.
    auto patcher = env.func.allocateCodePatcher<TypeDeoptPatcher>(descr_type);
    // The slot values cannot be re-derived from the patcher, so capture them
    // for re-validation: a threaded compile installs its watch after the
    // GIL was released, and a change in between would otherwise go unnoticed.
    env.func.env.setWatchValidator(patcher, [descr_type, descr_get, descr_set] {
      return descr_type->tp_descr_get == descr_get &&
          descr_type->tp_descr_set == descr_set;
    });
    auto patchpoint = env.emitInstr<DeoptPatchpoint>(patcher);
    patchpoint->setGuiltyReg(info.receiver);
    patchpoint->setDescr(DeoptDescr::kTpDescrGetSet);
  }
  env.emit<UseType>(info.receiver, info.type);
  Register* descr_reg = env.emit<LoadConst>(Type::fromObject(info.descr));
  Register* type_reg = env.emit<LoadConst>(Type::fromObject(info.py_type));
  auto call = env.emitRawInstr<CallStatic>(
      3,
      env.func.env.allocateRegister(),
      reinterpret_cast<void*>(descr_get),
      TOptObject,
      "descr_get");
  call->setOperand(0, descr_reg);
  call->setOperand(1, info.receiver);
  call->setOperand(2, type_reg);
  return env.emit<CheckExc>(call->output(), *info.frame_state);
}

// Attempt to handle LOAD_ATTR cases where the load is a common case for object
// instances (not types).
Register* simplifyLoadAttrInstanceReceiver(
    Env& env,
    const LoadAttr* load_attr) {
  Register* receiver = load_attr->getOperand(0);
  Type type = receiver->type();
  BorrowedRef<PyTypeObject> py_type{type.runtimePyType()};

  if (!type.isExact() || py_type == nullptr ||
      !PyType_HasFeature(py_type, Py_TPFLAGS_READY) ||
      py_type->tp_getattro != PyObject_GenericGetAttr) {
    return nullptr;
  }
  if (!ensureVersionTag(py_type)) {
    return nullptr;
  }

  BorrowedRef<PyUnicodeObject> attr_name{load_attr->name()};
  if (!PyUnicode_CheckExact(attr_name)) {
    return nullptr;
  }

  // Owned by the compile: a concurrent type mutation can drop the type's
  // reference while the passes below still read the descriptor.
  BorrowedRef<> descr{
      env.func.env.addReference(typeLookupSafe(py_type, attr_name))};
  if (descr == nullptr) {
    return simplifyLoadAttrSplitDict(env, load_attr, py_type, attr_name);
  }

  DescrInfo info{
      load_attr->frameState(), receiver, type, py_type, attr_name, descr};
  auto descr_funcs = {
      simplifyLoadAttrMemberDescr,
      simplifyLoadAttrProperty,
      simplifyLoadAttrGenericDescriptor,
  };
  for (auto func : descr_funcs) {
    if (Register* reg = func(env, info)) {
      return reg;
    }
  }
  return nullptr;
}

Register* simplifyLoadAttrTypeReceiver(Env& env, const LoadAttr* load_attr) {
  Register* receiver = load_attr->getOperand(0);
  if (!receiver->isA(TType)) {
    return nullptr;
  }

  const int cache_id = env.func.env.allocateLoadTypeAttrCache();
  env.emit<UseType>(receiver, TType);
  Register* guard = env.emit<LoadTypeAttrCacheEntryType>(cache_id);
  Register* type_matches =
      env.emit<PrimitiveCompare>(PrimitiveCompareOp::kEqual, guard, receiver);
  return env.emitCond(
      [&](BasicBlock* fast_path, BasicBlock* slow_path) {
        env.emit<CondBranch>(type_matches, fast_path, slow_path);
      },
      [&] { // Fast path
        return env.emit<LoadTypeAttrCacheEntryValue>(cache_id);
      },
      [&] { // Slow path
        return env.emit<FillTypeAttrCache>(
            receiver, load_attr->name(), cache_id, *load_attr->frameState());
      });
}

// Resolve a module attribute at compile time, mirroring the safety checks in
// LoadModuleAttrCache::lookup(): the module must use the stock attribute lookup
// and nothing on its type may shadow the name. Returns nullptr if the attribute
// can't be safely resolved. A GuardIs on the result keeps this correct even if
// these checks are imprecise (the worst case is a deopt, never a wrong result).
Ref<> loadModuleAttrSafe(BorrowedRef<> mod, BorrowedRef<PyUnicodeObject> name) {
  BorrowedRef<PyTypeObject> tp{Py_TYPE(mod)};
  JIT_DCHECK(
      tp->tp_getattro == PyModule_Type.tp_getattro ||
          tp->tp_getattro == Ci_GetStrictModuleType()->tp_getattro,
      "should be module");

  if constexpr (kFreeThreadedBuild) {
    // In free-threaded builds, we can't cache module attributes safely, so we
    // skip this optimization.
    return nullptr;
  }

  Ref<> type_attr = typeLookupSafe(tp, name);
  const bool shadowed_by_type = type_attr != nullptr;
  releaseDuringCompile(std::move(type_attr));
  if (shadowed_by_type) {
    return nullptr;
  }

  BorrowedRef<PyDictObject> dict{Ci_MaybeStrictModule_Dict(mod)};
  if (dict == nullptr || !hasOnlyUnicodeKeys(dict)) {
    return nullptr;
  }

  ThreadedCompileGILHolder lock;
  Ref<> value;
#ifdef META_PYTHON
// Lazy import support
#if PY_VERSION_HEX >= 0x030E0000
#if PY_VERSION_HEX < 0x030F0000
  PyObject* tmp;
  if (_PyDict_GetItemRefKeepLazy(dict, name, &tmp) < 0) {
    PyErr_Clear();
    return nullptr;
  }
  value = Ref<>::steal(tmp);
#else
  value = Ref<>::create(PyDict_GetItemWithError(dict, name));
#endif
#else
  value = Ref<>::create(_PyDict_GetItemKeepLazy(dict, name));
#endif
#else
  // No lazy imports
  value = Ref<>::create(PyDict_GetItemWithError(dict, name));
#endif
  JIT_DCHECK(
      !_PyErr_Occurred(ThreadedCompileContext::tstate()),
      "should have no errors on lookup, it's not multi-thread compile safe");

  return value;
}

// Return the module object that the given register statically refers to, or
// nullptr if it doesn't refer to a statically-known module. A module chain like
// `pkg.submod.attr` resolves because simplifyLoadAttr pins each intermediate
// module with a GuardIs whose output carries the module's object
// specialization, so the next level's receiver is already statically known.
BorrowedRef<> staticModuleForReceiver(Register* reg) {
  // Trace through passthrough copies (e.g. the transient Assign the simplifier
  // inserts when it rewrites an instruction) to reach the GuardIs that carries
  // the object specialization.
  Type ty = modelReg(reg)->type();
  if (ty.hasObjectSpec()) {
    BorrowedRef<> obj{ty.objectSpec()};
    if (PyModule_CheckExact(obj) || Ci_StrictModule_CheckExact(obj)) {
      return obj;
    }
  }
  return nullptr;
}

// Given a LoadModuleAttrCached (cached) that reads `load_attr`'s attribute from
// the statically-known module `mod`, resolve the attribute at compile time and,
// if it is itself a module or a stable callable, pin its identity with a
// GuardIs. Returns the pinned register, or nullptr if nothing was pinned
// (leaving `cached` as-is).
//
// Pinning modules lets a chain like `pkg.submod.attr` recognize each level as a
// module; pinning callables exposes the concrete target to call optimizations.
// Arbitrary callable instances are excluded because their type, and therefore
// their callability, can change without changing their identity.
// The GuardIs deopts if the attribute is later rebound to a different object,
// and the runtime LoadModuleAttrCached is retained for correctness.
Register* pinModuleAttr(
    Env& env,
    BorrowedRef<> mod,
    const LoadAttr* load_attr,
    Register* cached) {
  if (mod == nullptr) {
    return nullptr;
  }
  BorrowedRef<PyUnicodeObject> name{load_attr->name()};
  JIT_DCHECK(PyUnicode_CheckExact(name), "should only have unicode names");

  // Dropping or storing the owned value changes its refcount, which needs the
  // GIL.
  BorrowedRef<> pinned;
  {
    ThreadedCompileGILHolder lock;
    Ref<> value = loadModuleAttrSafe(mod, name);
    if (value == nullptr ||
        !(PyModule_Check(value) || Ci_StrictModule_Check(value) ||
          PyFunction_Check(value) || PyCFunction_Check(value) ||
          PyType_Check(value))) {
      return nullptr;
    }
    pinned = env.func.env.addReference(std::move(value));
  }

  // Unlike LoadGlobalCached, LoadModuleAttrCached is not replayable (its slow
  // path can run arbitrary code), so it resets the guard-binding pass's notion
  // of the dominating FrameState. Emit a Snapshot with the load's FrameState so
  // the following GuardIs deopts back to re-executing this load. The load's
  // FrameState was captured after the receiver was popped off the operand
  // stack, so push it back on: re-executing LOAD_ATTR reads the receiver from
  // the top of the interpreter's stack.
  FrameState frame{*load_attr->frameState()};
  frame.stack.push(load_attr->getOperand(0));
  env.emit<Snapshot>(frame);
  return env.emit<GuardIs>(pinned, cached);
}

Register* simplifyLoadAttr(Env& env, const LoadAttr* load_attr) {
  if (load_attr->alreadyOptimized() || load_attr->hasDefault()) {
    return nullptr;
  }

  if (Register* reg = simplifyLoadAttrInstanceReceiver(env, load_attr)) {
    return reg;
  }
  if (getConfig().attr_caches) {
    Register* receiver = load_attr->getOperand(0);
    Type ty = receiver->type();
    BorrowedRef<PyTypeObject> type{ty.runtimePyType()};

    if (type == &PyModule_Type || type == Ci_GetStrictModuleType()) {
      Register* cached = env.emit<LoadModuleAttrCached>(
          load_attr->getOperand(0),
          load_attr->name(),
          *load_attr->frameState());
      Register* reg;
      BorrowedRef<> mod = staticModuleForReceiver(receiver);
      if (mod != nullptr &&
          (reg = pinModuleAttr(env, mod, load_attr, cached))) {
        return reg;
      }
      return cached;
    }

    if (Register* reg = simplifyLoadAttrTypeReceiver(env, load_attr)) {
      return reg;
    }
  }
  return nullptr;
}

// If we're loading ob_fval from a known float into a double, this can be
// simplified into a LoadConst.
Register* simplifyLoadField(Env& env, const LoadField* instr) {
  Register* loadee = instr->getOperand(0);
  Type load_output_type = instr->output()->type();
  // Ensure that we are dealing with either a integer or a double.
  Type loadee_type = loadee->type();
  if (!loadee_type.hasObjectSpec()) {
    return nullptr;
  }
  PyObject* value = loadee_type.objectSpec();
  if (PyFloat_Check(value) && load_output_type <= TCDouble &&
      instr->offset() == offsetof(PyFloatObject, ob_fval)) {
    double number = PyFloat_AS_DOUBLE(loadee_type.objectSpec());
    env.emit<UseType>(loadee, loadee_type);
    return env.emit<LoadConst>(Type::fromCDouble(number));
  }
  return nullptr;
}

Register* simplifyIsNegativeAndErrOccurred(
    Env& env,
    const IsNegativeAndErrOccurred* instr) {
  if (!instr->getOperand(0)->instr()->isLoadConst()) {
    return nullptr;
  }
  // Other optimizations might reduce the strength of global loads, etc. to load
  // consts. If this is the case, we know that there can't be an active
  // exception. In this case, the IsNegativeAndErrOccurred instruction has a
  // known result. Instead of deleting it, we replace it with load of false -
  // the idea is that if there are other downstream consumers of it, they will
  // still have access to the result. Otherwise, DCE will take care of this.
  Type output_type = instr->output()->type();
  return env.emit<LoadConst>(Type::fromCInt(0, output_type));
}

static bool isBuiltin(PyMethodDef* meth, const char* name) {
  // To make sure we have the right function, look up the PyMethodDef in the
  // fixed builtins. Any joker can make a new C method called "len", for
  // example.
  const Builtins& builtins = getContext()->builtins();
  return builtins.find(meth) == name;
}

static bool isBuiltin(Register* callable, const char* name) {
  Type callable_type = callable->type();
  if (!callable_type.hasObjectSpec()) {
    return false;
  }
  PyObject* callable_obj = callable_type.objectSpec();
  if (Py_TYPE(callable_obj) == &PyCFunction_Type) {
    PyCFunctionObject* func =
        reinterpret_cast<PyCFunctionObject*>(callable_obj);
    return isBuiltin(func->m_ml, name);
  }
  if (Py_TYPE(callable_obj) == &PyMethodDescr_Type) {
    PyMethodDescrObject* meth =
        reinterpret_cast<PyMethodDescrObject*>(callable_obj);
    return isBuiltin(meth->d_method, name);
  }
  return false;
}

// Keyword names match parameter names by value, mirroring bindKeywords in
// jit_rt.cpp and mapCallArgs in inliner.cpp. Parameter names are usually
// interned, so the pointer comparison hits; fall back to a full compare.
static bool keywordNameEquals(PyObject* a, PyObject* b) {
  return a == b || PyUnicode_Compare(a, b) == 0;
}

// This is inspired by _PyEval_EvalCodeWithName in 3.8's Python/ceval.c
// We have a vector of Register* (resolved_args) that gets populated with
// already-provided arguments from call instructions alongside the function's
// default arguments, when such defaults are needed. Keyword arguments are
// bound to named parameters; the rest stay as keywords for a **kwargs
// callee, under a new kwnames tuple holding just their names, or the call
// is left alone when there is no **kwargs callee to hold them.
static Register* resolveArgs(
    Env& env,
    const VectorCall* instr,
    BorrowedRef<PyFunctionObject> target) {
  BorrowedRef<PyCodeObject> code{target->func_code};
  // number of positional args (including args with default values)
  const size_t co_argcount = static_cast<size_t>(code->co_argcount);
  const size_t co_kwonly = static_cast<size_t>(code->co_kwonlyargcount);
  const size_t posonly = static_cast<size_t>(code->co_posonlyargcount);
  const bool has_varargs = code->co_flags & CO_VARARGS;
  const bool has_varkw = code->co_flags & CO_VARKEYWORDS;
  const bool has_kwargs_call = instr->flags() & CallFlags::KwArgs;

  // Split a kwargs call into positional values, keyword values, and the
  // kwnames tuple. The kwnames tuple must be a compile-time constant for
  // keywords to be bound here.
  size_t num_pos = instr->numArgs();
  size_t num_kw = 0;
  PyObject* kwnames = nullptr;
  if (has_kwargs_call) {
    if (instr->numArgs() < 1) {
      return nullptr;
    }
    Type kwnames_type = instr->arg(instr->numArgs() - 1)->type();
    if (!kwnames_type.hasObjectSpec()) {
      return nullptr;
    }
    kwnames = kwnames_type.objectSpec();
    if (!PyTuple_Check(kwnames)) {
      return nullptr;
    }
    num_kw = static_cast<size_t>(PyTuple_GET_SIZE(kwnames));
    if (instr->numArgs() < num_kw + 1) {
      return nullptr;
    }
    num_pos = instr->numArgs() - 1 - num_kw;
  }

  if (num_pos > co_argcount && !has_varargs) {
    // A callee without *args cannot accept surplus positional arguments.
    return nullptr;
  }
  if (co_argcount + co_kwonly > static_cast<size_t>(code->co_nlocalsplus)) {
    return nullptr;
  }

  std::vector<Register*> resolved_args(co_argcount, nullptr);
  for (size_t i = 0; i < std::min(co_argcount, num_pos); i++) {
    resolved_args[i] = instr->arg(i);
  }
  std::vector<Register*> kwonly_regs(co_kwonly, nullptr);
  // Keywords that stay keywords, in call order: keyword-only matches and
  // excess keywords for **kwargs.
  struct RemainingKw {
    BorrowedRef<PyObject> name;
    Register* value;
  };
  std::vector<RemainingKw> remaining;
  bool moved_keyword = false;
  bool has_excess_keyword = false;
  if (has_kwargs_call) {
    for (size_t j = 0; j < num_kw; j++) {
      BorrowedRef<PyObject> name{PyTuple_GET_ITEM(kwnames, j)};
      if (!PyUnicode_Check(name.get())) {
        return nullptr;
      }
      Register* value = instr->arg(num_pos + j);
      std::optional<size_t> param_idx;
      for (size_t idx = posonly; idx < co_argcount + co_kwonly; idx++) {
        BorrowedRef<PyObject> param_name{
            getVarname(code, static_cast<int>(idx))};
        if (keywordNameEquals(name.get(), param_name.get())) {
          param_idx = idx;
          break;
        }
      }
      if (!param_idx.has_value()) {
        has_excess_keyword = true;
        remaining.push_back({name, value});
        continue;
      }
      size_t idx = *param_idx;
      if (idx < co_argcount) {
        if (resolved_args[idx] != nullptr) {
          // Duplicate argument: also provided positionally or by an
          // earlier keyword.
          return nullptr;
        }
        resolved_args[idx] = value;
        moved_keyword = true;
      } else {
        size_t kw_idx = idx - co_argcount;
        if (kwonly_regs[kw_idx] != nullptr) {
          return nullptr;
        }
        kwonly_regs[kw_idx] = value;
        remaining.push_back({name, value});
      }
    }
    for (Register* reg : kwonly_regs) {
      if (reg == nullptr) {
        // Keyword-only arguments are never filled from kwdefaults here;
        // the generic path handles missing ones.
        return nullptr;
      }
    }
  } else if (co_kwonly > 0) {
    // Without keywords, keyword-only arguments cannot be provided.
    return nullptr;
  }
  if (has_excess_keyword && !has_varkw) {
    // Without **kwargs there is nowhere for excess keywords to go.
    return nullptr;
  }

  // grab default positional arguments
  BorrowedRef<PyTupleObject> defaults{target->func_defaults};

  // TASK(T143644350): support kwargs and kwdefaults
  size_t num_defaults =
      defaults == nullptr ? 0 : static_cast<size_t>(PyTuple_GET_SIZE(defaults));
  // Leading defaults beyond co_argcount are ignored by CPython; the rest
  // right-align against the positional parameters (mirroring the inliner).
  const size_t num_non_defaults =
      num_defaults > co_argcount ? 0 : co_argcount - num_defaults;
  const size_t default_offset =
      num_defaults > co_argcount ? num_defaults - co_argcount : 0;
  // Defaults right-align, so only slots at or after num_non_defaults
  // can be filled from them. Every earlier slot must already be filled:
  // a keyword can fill a later slot while an earlier required slot
  // stays empty, so a total count cannot tell too-few apart.
  for (size_t i = 0; i < num_non_defaults; i++) {
    if (resolved_args[i] == nullptr) {
      // function was called with too few arguments
      return nullptr;
    }
  }
  // Build the new kwnames tuple before emitting anything: keywords bound
  // to positional parameters are dropped from it, the rest keep their
  // order. The tuple is a constant so later passes (including the
  // inliner) can still map the remaining keywords. Creating it needs the
  // GIL; ownership passes to the compilation via a strong reference.
  Ref<> new_kwnames;
  if (moved_keyword && !remaining.empty()) {
    ThreadedCompileGILHolder lock;
    new_kwnames =
        Ref<>::steal(PyTuple_New(static_cast<Py_ssize_t>(remaining.size())));
    if (new_kwnames == nullptr) {
      PyErr_Clear();
      return nullptr;
    }
    for (size_t i = 0; i < remaining.size(); i++) {
      PyObject* name = remaining[i].name.get();
      Py_INCREF(name);
      PyTuple_SET_ITEM(new_kwnames.get(), i, name);
    }
  }

  bool used_defaults = false;
  for (size_t i = 0; i < co_argcount; i++) {
    if (resolved_args[i] != nullptr) {
      continue;
    }
    size_t default_idx = i - num_non_defaults + default_offset;
    auto def = PyTuple_GET_ITEM(defaults, default_idx);
    JIT_CHECK(def != nullptr, "expected non-null default");
    auto type = Type::fromObject(env.func.env.addReference(def));
    resolved_args[i] = env.emit<LoadConst>(type);
    used_defaults = true;
    JIT_CHECK(resolved_args.at(i) != nullptr, "expected non-null arg");
  }
  // Surplus positional arguments pass through flat; the callee binds them
  // into the *args tuple.
  for (size_t i = co_argcount; i < num_pos; i++) {
    resolved_args.push_back(instr->arg(i));
  }
  // If nothing changed (no default materialized, no keyword moved into a
  // positional slot), the original call already is the resolved call.
  // Rewriting it would keep Simplify iterating without reaching a
  // fixpoint.
  if (!used_defaults && !moved_keyword) {
    return nullptr;
  }

  // Only guard func_defaults when a default was materialized above;
  // a null target would crash outputType's GuardIs handling.
  if (used_defaults) {
    Register* defaults_obj = env.emit<LoadField>(
        instr->getOperand(0),
        "func_defaults",
        offsetof(PyFunctionObject, func_defaults),
        TTuple);
    env.emit<GuardIs>(defaults, defaults_obj);
  }

  // Remaining keywords stay keywords, under the new kwnames tuple when a
  // keyword was bound, or the original tuple when none was.
  CallFlags new_flags = (instr->flags() & CallFlags::NoInline)
      ? CallFlags::NoInline
      : CallFlags::None;
  Register* new_kwnames_reg = nullptr;
  if (!remaining.empty()) {
    for (auto& kw : remaining) {
      resolved_args.push_back(kw.value);
    }
    if (moved_keyword) {
      new_kwnames_reg = env.emit<LoadConst>(
          Type::fromObject(env.func.env.addReference(std::move(new_kwnames))));
    } else {
      new_kwnames_reg = instr->arg(instr->numArgs() - 1);
    }
    new_flags |= CallFlags::KwArgs;
  }

  // creates an instruction VectorCall(arg_size, dest_reg, frame_state)
  // and inserts it to the current block. Returns the output of vectorcall
  auto new_instr = env.emitRawInstr<VectorCall>(
      resolved_args.size() + 1 + (new_kwnames_reg != nullptr ? 1 : 0),
      env.func.env.allocateRegister(), // output register
      new_flags,
      *instr->frameState());
  Register* result = new_instr->output();

  // populate the call arguments of the newly created VectorCall
  // the first arg is the function to call
  new_instr->setOperand(0, instr->func());
  for (size_t i = 0; i < resolved_args.size(); i++) {
    new_instr->setOperand(i + 1, resolved_args.at(i));
  }
  if (new_kwnames_reg != nullptr) {
    new_instr->setOperand(resolved_args.size() + 1, new_kwnames_reg);
  }
  result->setType(outputType(*new_instr));
  return result;
}

Register* simplifyCallMethod(Env& env, const CallMethod* instr) {
  // If this is statically known to be trying to call a function, update to
  // using a VectorCall directly.
  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
    if (instr->self()->type() <= TNullptr) {
      auto call = env.emitRawInstr<VectorCall>(
          instr->numOperands() - 1,
          env.func.env.allocateRegister(),
          instr->flags(),
          *instr->frameState());
      call->setOperand(0, instr->getOperand(0));
      for (size_t i = 2; i < instr->numOperands(); ++i) {
        call->setOperand(i - 1, instr->getOperand(i));
      }
      call->output()->setType(instr->output()->type());
      return call->output();
    }
  } else {
    if (instr->func()->type() <= TNullptr) {
      auto call = env.emitRawInstr<VectorCall>(
          instr->numOperands() - 1,
          env.func.env.allocateRegister(),
          instr->flags(),
          *instr->frameState());
      for (size_t i = 1; i < instr->numOperands(); ++i) {
        call->setOperand(i - 1, instr->getOperand(i));
      }
      return call->output();
    }
  }

  return nullptr;
}

Register* simplifyVectorCallStatic(Env& env, const VectorCall* instr) {
  if (!(instr->flags() & CallFlags::Static)) {
    return nullptr;
  }
  Register* func = instr->func();
  if (isBuiltin(func, "list.append") && instr->numArgs() == 2) {
    env.emit<UseType>(func, func->type());
    env.emit<ListAppend>(instr->arg(0), instr->arg(1), *instr->frameState());
    return env.emit<LoadConst>(TNoneType);
  }

  return nullptr;
}

// Special case here where we are testing `if isinstance`. In that case we do
// not want to go through the boxing and then unboxing that we are about to do.
// Instead, we want to directly provide the result of the unboxed comparison.
std::optional<std::pair<Instr*, std::vector<Instr*>>> isVectorCallIfIsInstance(
    Env& env,
    const VectorCall* instr) {
  std::vector<Instr*> snapshots;

  Register* output = nullptr;

  enum state { kInitial, kCondBranch, kIsTruthy, kFailed };
  auto state = kInitial;

  auto block = instr->block();
  for (auto current = block->rbegin();
       current != block->rend() && state != kFailed;
       ++current) {
    switch (state) {
      case kInitial: {
        if (!current->isCondBranch()) {
          state = kFailed;
          break;
        }

        const auto& last_uses = env.lastUses();
        auto lu_at_condbranch = last_uses.find(&*current);
        if (lu_at_condbranch == last_uses.end() ||
            lu_at_condbranch->second.size() != 1) {
          // If the CondBranch instruction is not the last use of the
          // IsTruthy output, then we cannot perform this optimization.
          state = kFailed;
          break;
        }

        state = kCondBranch;
        output = current->getOperand(0);
        break;
      }
      case kCondBranch: {
        if (current->isIsTruthy() && output == current->output() &&
            current->getOperand(0) == instr->output()) {
          const auto& last_uses = env.lastUses();
          auto lu_at_istruthy = last_uses.find(&*current);
          if (lu_at_istruthy == last_uses.end() ||
              lu_at_istruthy->second.size() != 1) {
            // If the IsTruthy instruction is not the last use of the VectorCall
            // output, then we cannot perform this optimization.
            state = kFailed;
          } else {
            state = kIsTruthy;
          }
          break;
        }

        if (current->isSnapshot()) {
          snapshots.push_back(&*current);
          break;
        }

        state = kFailed;
        break;
      }
      case kIsTruthy: {
        if (&*current == instr) {
          JIT_CHECK(output != nullptr, "output should have been set");
          return std::make_optional(std::make_pair(output->instr(), snapshots));
        }

        if (current->isSnapshot()) {
          // Leave these snapshots in place.
          break;
        }

        state = kFailed;
        break;
      }
      case kFailed:
        JIT_ABORT("Hit kFailed state but it should not be reachable");
    }
  }

  // If we found anything else between the VectorCall, IsTruthy, and CondBranch
  // besides the expected instructions and some snapshots, then we cannot
  // perform this optimization.
  return std::nullopt;
}

Register* simplifyGetAttrStr(Env& env, const VectorCall* instr) {
  Register* target = instr->getOperand(0);
  Register* name = instr->arg(1);
  env.emit<UseType>(target, target->type());
  const bool has_default = instr->numArgs() == 3;
  Register* result;
  if (name->type().hasObjectSpec()) {
    env.emit<UseType>(name, name->type());
    BorrowedRef<PyUnicodeObject> attr_name{
        env.func.env.addReference(name->type().objectSpec())};
    if (!has_default) {
      return env.emitVariadic<LoadAttr>(
          1, instr->arg(0), attr_name, *instr->frameState());
    }
    result = env.emitVariadic<LoadAttr>(
        2, instr->arg(0), instr->arg(2), attr_name, *instr->frameState());
  } else {
    result = env.emitVariadic<CallStatic>(
        2,
        reinterpret_cast<void*>(
            has_default ? rt::getOptionalAttr : PyObject_GetAttr),
        instr->output()->type() | TNullptr,
        "PyObject_GetAttr",
        instr->arg(0),
        name);
  }
  if (!has_default) {
    return env.emit<CheckExc>(result, *instr->frameState());
  }
  return env.emitCond(
      [&](BasicBlock* found, BasicBlock* missing) {
        env.emit<CondBranch>(result, found, missing);
      },
      [&] { return env.emit<RefineType>(TObject, result); },
      [&] {
        env.emit<CheckErrOccurred>(*instr->frameState());
        return instr->arg(2);
      });
}

// Emits a DeoptPatchpoint that deopts if the type is modified after
// compilation, e.g. gains an overriding __new__ or __init__, has its
// __init__ replaced, or becomes abstract. PyType_Modified() also notifies
// subclasses, so this covers changes to base classes too. Immutable types
// cannot change and need no patchpoint. When `attr_name` is set, the
// compiled code also relies on looking it up on the type resolving to
// `attr_value`.
void emitTypeCallPatchpoint(
    Env& env,
    Register* target,
    BorrowedRef<PyTypeObject> type,
    newfunc tp_new,
    initproc tp_init,
    BorrowedRef<> attr_name = nullptr,
    BorrowedRef<> attr_value = nullptr) {
  if (_PyClassLoader_IsImmutable(type)) {
    return;
  }
  if (attr_value != nullptr) {
    env.func.env.addReference(attr_value);
  }
  auto* patcher = env.func.allocateCodePatcher<TypeDeoptPatcher>(type);
  auto* patchpoint = env.emitInstr<DeoptPatchpoint>(patcher);
  // The slot values cannot be re-derived from the patcher, so capture
  // them for re-validation: a threaded compile installs its watch after
  // the GIL was released, and a change in between would otherwise go
  // unnoticed. Watchers are only notified for types with a version tag,
  // so the tag is re-assigned as well.
  env.func.env.setWatchValidator(
      patcher, [type, tp_new, tp_init, attr_name, attr_value] {
        return type->tp_new == tp_new && type->tp_init == tp_init &&
            !(type->tp_flags & Py_TPFLAGS_IS_ABSTRACT) &&
            (attr_name == nullptr ||
             _PyType_Lookup(type, attr_name) == attr_value) &&
            PyUnstable_Type_AssignVersionTag(type);
      });
  patchpoint->setGuiltyReg(target);
  patchpoint->setDescr(DeoptDescr::kTypeCall);
}

// Allocate an instance of `type` with TpAlloc. On Python versions before
// 3.14 this is only equivalent to object.__new__() for types without an
// instance dictionary: allocation does not initialize inline values
// itself there, so a later attribute store would create a plain dict
// instead of inline values, and method loads specialized on inline
// values would deopt. simplifyTypeCall gates on tp_dictoffset for those
// versions.
Register* emitTypeCallAlloc(
    Env& env,
    const VectorCall* instr,
    BorrowedRef<PyTypeObject> type) {
  return env.emit<TpAlloc>(type.get(), *instr->frameState());
}

// Calling a type whose tp_new is object's allocates an instance with
// TpAlloc. If tp_init is also object's, the call takes no arguments and
// the allocation is the whole call. If tp_init dispatches to a Python
// __init__ function, the instance is passed to that function directly.
Register* simplifyTypeCall(Env& env, const VectorCall* instr) {
  Register* target = instr->func();
  PyObject* callee = target->type().asObject();
  if (callee == nullptr || !PyType_Check(callee)) {
    return nullptr;
  }
  BorrowedRef<PyTypeObject> type{reinterpret_cast<PyTypeObject*>(callee)};
  if (!PyType_HasFeature(type, Py_TPFLAGS_READY) ||
      (type->tp_flags & Py_TPFLAGS_IS_ABSTRACT) ||
      Py_TYPE(callee) != &PyType_Type) {
    return nullptr;
  }
  newfunc tp_new = type->tp_new;
  initproc tp_init = type->tp_init;
  if (tp_new != PyBaseObject_Type.tp_new || tp_init == nullptr) {
    return nullptr;
  }
#if PY_VERSION_HEX < 0x030E0000
  // _PyObject_InitializeDict() has complex initializing semantics
  // on 3.12 that includes reducing the number of remaining keys.
  if (type->tp_dictoffset != 0) {
    return nullptr;
  }
#endif
  // Type watchers are only notified for types with a version tag.
  if (!_PyClassLoader_IsImmutable(type) && !ensureVersionTag(type)) {
    return nullptr;
  }
  // The replacement sequence below contains instructions that are not
  // replayable (TpAlloc, VectorCall, CallStatic), which reset the
  // guard-binding pass's notion of the dominating FrameState. Re-emit a
  // Snapshot with the call's dominating FrameState at the end of the
  // sequence so that guard-like instructions later in the block still
  // have one to bind to. The state is captured before emitting anything:
  // walking backwards past the replacement itself finds no Snapshot.
  const FrameState* dominating_fs = instr->getDominatingFrameState();
  auto emit_snapshot = [&] {
    if (dominating_fs != nullptr) {
      env.emit<Snapshot>(*dominating_fs);
    }
  };

  if (tp_init == PyBaseObject_Type.tp_init) {
    // object.__init__ does nothing, and object.__new__ rejects arguments
    // when it is in effect, so only a no-argument, keyword-free call can
    // be just an allocation.
    if ((instr->flags() & CallFlags::KwArgs) || instr->numArgs() != 0) {
      return nullptr;
    }
    emitTypeCallPatchpoint(env, target, type, tp_new, tp_init);
    env.emit<UseType>(target, target->type());
    env.func.env.addReference(
        BorrowedRef<>{reinterpret_cast<PyObject*>(type.get())});
    Register* alloc = emitTypeCallAlloc(env, instr, type);
    emit_snapshot();
    return alloc;
  }

  // slot_tp_init() calls the __init__ found by looking the name up on the
  // type, with the instance prepended to the call's arguments, and
  // requires it to return None. Only a plain Python function found that
  // way can be called directly; other callables stay on the generic path.
  // Static calls stay there too: the static compiler already lowers class
  // construction, and a dynamic __init__ call has not been validated for
  // static frames.
  if (instr->flags() & CallFlags::Static) {
    return nullptr;
  }
  BorrowedRef<> init_name{&_Py_ID(__init__)};
  BorrowedRef<> init_func{
      env.func.env.addReference(typeLookupSafe(type, init_name))};
  if (init_func == nullptr || !PyFunction_Check(init_func)) {
    return nullptr;
  }
  emitTypeCallPatchpoint(
      env, target, type, tp_new, tp_init, init_name, init_func);
  env.emit<UseType>(target, target->type());
  env.func.env.addReference(
      BorrowedRef<>{reinterpret_cast<PyObject*>(type.get())});
  Register* alloc = emitTypeCallAlloc(env, instr, type);
  // Emit before the __init__ call, not just at the end: guards inserted
  // for that call itself (e.g. resolveArgs' defaults GuardIs) go before
  // it, and must still have a dominating Snapshot.
  emit_snapshot();
  Register* init_reg = env.emit<LoadConst>(Type::fromObject(init_func));
  auto* init_call = env.emitRawInstr<VectorCall>(
      instr->numOperands() + 1,
      env.func.env.allocateRegister(),
      instr->flags() | CallFlags::NoInline,
      *instr->frameState());
  init_call->setOperand(0, init_reg);
  init_call->setOperand(1, alloc);
  for (std::size_t i = 1; i < instr->numOperands(); ++i) {
    init_call->setOperand(i + 1, instr->getOperand(i));
  }
  Register* init_result = init_call->output();
  init_result->setType(outputType(*init_call));
  // Compare the result against None in HIR and only call the checker
  // to raise the error on the failure path, instead of calling into C
  // on every construction. The checker only runs when the result is
  // not None, so CheckNeg deopts to the exception handler there; the
  // fast path has no call.
  Register* none = env.emit<LoadConst>(TNoneType);
  Register* is_none =
      env.emit<PrimitiveCompare>(PrimitiveCompareOp::kEqual, init_result, none);
  return env.emitCond(
      [&](BasicBlock* is_none_bb, BasicBlock* raise_bb) {
        env.emit<CondBranch>(is_none, is_none_bb, raise_bb);
      },
      [&] { return alloc; },
      [&] {
        Register* check = env.emitVariadic<CallStatic>(
            1,
            reinterpret_cast<void*>(rt::failedInitResult),
            TCInt32,
            "failedInitResult",
            init_result);
        env.emit<CheckNeg>(check, *instr->frameState());
        return alloc;
      });
}

Register* simplifyVectorCall(Env& env, const VectorCall* instr) {
  if (Register* result = simplifyVectorCallStatic(env, instr)) {
    return result;
  }
  if (Register* result = simplifyTypeCall(env, instr)) {
    return result;
  }
  Register* target = instr->getOperand(0);
  Type target_type = target->type();
  if (instr->flags() & CallFlags::KwArgs) {
    // Keyword calls are resolved for known functions when every keyword
    // binds to a named parameter; resolveArgs bails otherwise, and the
    // folds below assume positional layout.
    if (target_type.hasValueSpec(TFunc)) {
      BorrowedRef<PyFunctionObject> func{target_type.objectSpec()};
      BorrowedRef<PyCodeObject> code{func->func_code};
      JIT_CHECK(
          code->co_argcount >= 0,
          "argcount must be greater than or equal to zero");
      return resolveArgs(env, instr, func);
    }
    return nullptr;
  }
  if (target_type == env.type_object && instr->numOperands() == 2) {
    env.emit<UseType>(target, env.type_object);
    return env.emit<LoadField>(
        instr->getOperand(1), "ob_type", offsetof(PyObject, ob_type), TType);
  }
  if (isBuiltin(target, "len") && instr->numArgs() == 1) {
    env.emit<UseType>(target, target->type());
    return env.emit<GetLength>(instr->arg(0), *instr->frameState());
  }
  if (isBuiltin(target, "isinstance") && instr->numArgs() == 2 &&
      instr->getOperand(2)->type() <= TType &&
      !(instr->getOperand(2)->type() <= TTuple)) {
    auto obj_op = instr->getOperand(1);
    auto type_op = instr->getOperand(2);

    auto obj_type = env.emit<LoadField>(
        obj_op, "ob_type", offsetof(PyObject, ob_type), TType);

    auto compare_type = env.emit<PrimitiveCompare>(
        PrimitiveCompareOp::kEqual, obj_type, type_op);

    // If this is a VectorCall to isinstance and it's being used as the
    // predicate of an if statement, it will look like:
    //
    //     o1 = VectorCall
    //     o2 = IsTruthy o1
    //     CondBranch o2
    //
    // Below, this would then expand into boxing the bool on both sides of the
    // conditional, then unboxing it again to do another comparison. Instead, we
    // can circumvent that by directly using the result of the primitive
    // compare.
    auto data = isVectorCallIfIsInstance(env, instr);
    if (data.has_value()) {
      auto& [is_truthy, snapshots] = data.value();
      auto result = is_truthy->output();

      // We no longer need the IsTruthy instruction.
      is_truthy->unlink();
      delete is_truthy;

      // We also no longer need the Snapshot instructions contained between the
      // IsTruthy instruction and the CondBranch instruction.
      for (auto snapshot : snapshots) {
        snapshot->unlink();
        delete snapshot;
      }

      env.emitCondSlowPath(
          result,
          compare_type,
          [&](auto slow_path) {
            return env.emitInstr<CondBranch>(compare_type, nullptr, slow_path);
          },
          [&] {
            return env.emit<IsInstance>(obj_op, type_op, *instr->frameState());
          });

      // The output of the VectorCall instruction was previously a TBool, but we
      // are replacing it with a TCBool since we are now doing a primitive
      // compare instead. This works, but requires that we change the
      // instruction's output type to match in order to pass the assertions that
      // come after the call to simplifyInstr.
      instr->output()->setType(TCBool);

      return result;
    }

    Register* cbool_res = env.emitCond(
        [&](BasicBlock* fast_path, BasicBlock* slow_path) {
          env.emit<CondBranch>(compare_type, fast_path, slow_path);
        },
        [&] { // Fast path
          return compare_type;
        },
        [&] { // Slow path
          return env.emit<IsInstance>(obj_op, type_op, *instr->frameState());
        });
    return env.emit<PrimitiveBoxBool>(cbool_res);
  } else if (
      isBuiltin(target, "getattr") &&
      (instr->numArgs() == 2 || instr->numArgs() == 3)) {
    if (instr->arg(1)->type() <= TUnicodeExact) {
      return simplifyGetAttrStr(env, instr);
    }
  }
  if (target_type.hasValueSpec(TFunc)) {
    BorrowedRef<PyFunctionObject> func{target_type.objectSpec()};
    BorrowedRef<PyCodeObject> code{func->func_code};
    if (code->co_kwonlyargcount > 0) {
      // TASK(T143644854): full argument resolution for kwonly args without
      // kwargs
      return nullptr;
    }

    JIT_CHECK(
        code->co_argcount >= 0,
        "argcount must be greater than or equal to zero");
    if (instr->numArgs() < static_cast<size_t>(code->co_argcount)) {
      return resolveArgs(env, instr, func);
    }
  }
  return nullptr;
}

Register* simplifyStoreSubscr(Env& env, const StoreSubscr* instr) {
  if (instr->getOperand(0)->isA(TDictExact)) {
    env.emit<UseType>(instr->getOperand(0), TDictExact);
    auto output = env.func.env.allocateRegister();
    env.emitRawInstr<CallStatic>(
        3,
        output,
        reinterpret_cast<void*>(PyDict_Type.tp_as_mapping->mp_ass_subscript),
        TCInt32,
        "dict_ass_sub",
        instr->getOperand(0),
        instr->getOperand(1),
        instr->getOperand(2));

    env.emit<CheckNeg>(output, *instr->frameState());
    return nullptr;
  }

  // TODO(T255264263). Enable this for FT builds. See P2169673256.
  if (!kFreeThreadedBuild && instr->getOperand(0)->isA(TListExact) &&
      instr->getOperand(1)->isA(TLongExact)) {
    Register* container = instr->getOperand(0);
    Register* raw_idx = instr->getOperand(1);
    Register* value = instr->getOperand(2);
    Register* adjusted_idx =
        unboxAndCheckListOrTupleIndex(env, instr, container, raw_idx);
    if (adjusted_idx == nullptr) {
      return nullptr;
    }
    Register* ob_item = env.emit<LoadField>(
        container, "ob_item", offsetof(PyListObject, ob_item), TCPtr);
    Register* old_value = env.emit<LoadArrayItem>(
        ob_item, adjusted_idx, container, 0, TObject, false);
    env.emit<StoreArrayItem>(ob_item, adjusted_idx, value, container, TObject);
    env.emit<UseObj>(old_value);
    env.optimized = true;
    return nullptr;
  }

  return nullptr;
}

Register* simplifyCIntToCBool(Env& env, const CIntToCBool* instr) {
  Type input_type = instr->getOperand(0)->type();
  if (input_type.hasIntSpec()) {
    return env.emit<LoadConst>(Type::fromCBool(input_type.intSpec()));
  }
  return nullptr;
}

Register* simplifyInstr(Env& env, const Instr* instr) {
  switch (instr->opcode()) {
    case Opcode::kCheckVar:
    case Opcode::kCheckExc:
    case Opcode::kCheckField:
      return simplifyCheck(static_cast<const CheckBase*>(instr));
    case Opcode::kCheckSequenceBounds:
      return simplifyCheckSequenceBounds(
          env, static_cast<const CheckSequenceBounds*>(instr));
    case Opcode::kGuard:
      return simplifyGuard(env, static_cast<const Guard*>(instr));
    case Opcode::kGuardType:
      return simplifyGuardType(env, static_cast<const GuardType*>(instr));
    case Opcode::kRefineType:
      return simplifyRefineType(static_cast<const RefineType*>(instr));
    case Opcode::kCast:
      return simplifyCast(static_cast<const Cast*>(instr));

    case Opcode::kCompare:
      return simplifyCompare(env, static_cast<const Compare*>(instr));
    case Opcode::kLongCompare:
      return simplifyLongCompare(env, static_cast<const LongCompare*>(instr));
    case Opcode::kUnicodeCompare:
      return simplifyUnicodeCompare(
          env, static_cast<const UnicodeCompare*>(instr));
    case Opcode::kUnicodeEqual:
      return simplifyUnicodeEqual(env, static_cast<const UnicodeEqual*>(instr));

    case Opcode::kCondBranch:
      return simplifyCondBranch(env, static_cast<const CondBranch*>(instr));
    case Opcode::kCondBranchCheckType:
      return simplifyCondBranchCheckType(
          env, static_cast<const CondBranchCheckType*>(instr));

    case Opcode::kGetLength:
      return simplifyGetLength(env, static_cast<const GetLength*>(instr));

    case Opcode::kPrimitiveConvert:
      return simplifyPrimitiveConvert(
          env, static_cast<const PrimitiveConvert*>(instr));

    case Opcode::kIsTruthy:
      return simplifyIsTruthy(env, static_cast<const IsTruthy*>(instr));
    case Opcode::kIsCompactLong:
      return simplifyIsCompactLong(
          env, static_cast<const IsCompactLong*>(instr));

    case Opcode::kLoadAttr:
      // TODO(T255262756) - Enable this again. See P2169675076 and
      // P2184559031 (same pattern but applied to
      // simplifyLoadAttrTypeReceiver).
      if constexpr (kFreeThreadedBuild) {
        return nullptr;
      }
      return simplifyLoadAttr(env, static_cast<const LoadAttr*>(instr));
    case Opcode::kLoadMethod:
      // TODO(T255263721) - Enable this again. See P2169673579 and P2184559031.
      if constexpr (kFreeThreadedBuild) {
        return nullptr;
      }
      return simplifyLoadMethod(env, static_cast<const LoadMethod*>(instr));
    case Opcode::kLoadField:
      return simplifyLoadField(env, static_cast<const LoadField*>(instr));
    case Opcode::kLoadTupleItem:
      return simplifyLoadTupleItem(
          env, static_cast<const LoadTupleItem*>(instr));
    case Opcode::kLoadArrayItem:
      return simplifyLoadArrayItem(
          env, static_cast<const LoadArrayItem*>(instr));
    case Opcode::kLoadVarObjectSize:
      return simplifyLoadVarObjectSize(
          env, static_cast<const LoadVarObjectSize*>(instr));

    case Opcode::kBinaryOp:
      return simplifyBinaryOp(env, static_cast<const BinaryOp*>(instr));
    case Opcode::kInPlaceOp:
      return simplifyInPlaceOp(env, static_cast<const InPlaceOp*>(instr));
    case Opcode::kLongBinaryOp:
      return simplifyLongBinaryOp(env, static_cast<const LongBinaryOp*>(instr));
    case Opcode::kFloatBinaryOp:
      return simplifyFloatBinaryOp(
          env, static_cast<const FloatBinaryOp*>(instr));
    case Opcode::kUnaryOp:
      return simplifyUnaryOp(env, static_cast<const UnaryOp*>(instr));
    case Opcode::kIntBinaryOp:
      return simplifyIntBinaryOp(env, static_cast<const IntBinaryOp*>(instr));

    case Opcode::kPrimitiveUnaryOp:
      return simplifyPrimitiveUnaryOp(
          env, static_cast<const PrimitiveUnaryOp*>(instr));
    case Opcode::kPrimitiveCompare:
      return simplifyPrimitiveCompare(
          env, static_cast<const PrimitiveCompare*>(instr));
    case Opcode::kPrimitiveBox:
      return simplifyPrimitiveBox(env, static_cast<const PrimitiveBox*>(instr));
    case Opcode::kPrimitiveBoxBool:
      return simplifyPrimitiveBoxBool(
          env, static_cast<const PrimitiveBoxBool*>(instr));
    case Opcode::kIndexUnbox:
    case Opcode::kPrimitiveUnbox:
      return simplifyUnbox(env, instr);

    case Opcode::kIsNegativeAndErrOccurred:
      return simplifyIsNegativeAndErrOccurred(
          env, static_cast<const IsNegativeAndErrOccurred*>(instr));

    case Opcode::kCallMethod:
      return simplifyCallMethod(env, static_cast<const CallMethod*>(instr));

    case Opcode::kVectorCall:
      return simplifyVectorCall(env, static_cast<const VectorCall*>(instr));

    case Opcode::kStoreSubscr:
      return simplifyStoreSubscr(env, static_cast<const StoreSubscr*>(instr));

    case Opcode::kCIntToCBool:
      return simplifyCIntToCBool(env, static_cast<const CIntToCBool*>(instr));

    default:
      return nullptr;
  }
}

// Assign the replacements in env.extra_outputs to the non-primary outputs of
// instr.
void replaceExtraOutputs(Env& env, const Instr& instr) {
  JIT_CHECK(
      env.extra_outputs.size() + 1 == instr.numOutputs(),
      "Simplify function replaced {} of the {} outputs of {}",
      env.extra_outputs.size() + 1,
      instr.numOutputs(),
      instr);
  for (std::size_t i = 1; i < instr.numOutputs(); ++i) {
    Register* new_output = env.extra_outputs[i - 1];
    Register* old_output = instr.output(i);
    JIT_CHECK(
        new_output->type() <= old_output->type(),
        "New output type {} isn't compatible with old output type {}",
        new_output->type(),
        old_output->type());
    env.emitRawInstr<Assign>(old_output, new_output);
  }
}

} // namespace

bool Simplify::run(Function& irfunc) {
  Env env{irfunc};

  const SimplifierConfig& config = getConfig().simplifier;
  size_t new_block_limit = config.new_block_limit;
  size_t iteration_limit = config.iteration_limit;

  // Iterate the simplifier until the CFG stops changing, or we hit limits on
  // total number of iterations or the number of new blocks added.
  bool changed = true;
  bool changed_ever = false;
  for (size_t i = 0;
       changed && i < iteration_limit && env.new_blocks < new_block_limit;
       ++i) {
    changed = false;
    // The previous iteration's cleanup passes (below) may have invalidated
    // liveness; recompute it lazily on next use this iteration.
    env.invalidateLastUses();
    for (auto& block : irfunc.cfg.blocks) {
      env.block = &block;

      for (auto blk_it = block.begin(); blk_it != block.end();) {
        Instr& instr = *blk_it;
        ++blk_it;

        env.optimized = false;
        env.extra_outputs.clear();
        env.cursor = block.iterator_to(instr);
        env.bc_off = instr.bytecodeOffset();
        Register* new_output = simplifyInstr(env, &instr);
        JIT_CHECK(
            env.cursor == env.block->iterator_to(instr),
            "Simplify functions are expected to leave env.cursor pointing to "
            "the original instruction, with new instructions inserted before "
            "it.");
        if (new_output == nullptr && !env.optimized) {
          continue;
        }

        changed = true;
        JIT_CHECK(
            (new_output == nullptr) == (instr.numOutputs() == 0),
            "Simplify function should return a new output if and only if the "
            "existing instruction has an output");
        if (new_output != nullptr) {
          JIT_CHECK(
              new_output->type() <= instr.output()->type(),
              "New output type {} isn't compatible with old output type {}",
              new_output->type(),
              instr.output()->type());
          env.emitRawInstr<Assign>(instr.output(), new_output);
          replaceExtraOutputs(env, instr);
        } else {
          JIT_CHECK(
              env.extra_outputs.empty(),
              "Extra outputs replaced without replacing the primary output");
        }

        if (instr.isCondBranch() || instr.isCondBranchIterNotDone() ||
            instr.isCondBranchCheckType()) {
          JIT_CHECK(env.cursor != env.block->begin(), "Unexpected empty block");
          Instr& prev_instr = *std::prev(env.cursor);
          JIT_CHECK(
              instr.opcode() == prev_instr.opcode() || prev_instr.isBranch(),
              "The only supported simplification for CondBranch* is to a "
              "Branch or a different CondBranch, got unexpected '{}'",
              prev_instr);

          // If we've optimized a CondBranchBase into a Branch, we also need to
          // remove any Phi references to the current block from the block that
          // we no longer visit.
          if (prev_instr.isBranch()) {
            auto cond = static_cast<CondBranchBase*>(&instr);
            BasicBlock* new_dst = prev_instr.successor(0);
            BasicBlock* old_branch_block = cond->false_bb() == new_dst
                ? cond->true_bb()
                : cond->false_bb();
            old_branch_block->removePhiPredecessor(cond->block());
          }
        }

        instr.unlink();
        delete &instr;

        if (env.block != &block) {
          // If we're now in a different block, `block' should only contain the
          // newly-emitted instructions, with no more old instructions to
          // process. Continue to the next block in the list; any newly-created
          // blocks were added to the end of the list and will be processed
          // later.
          break;
        }
      }

      // Check for going past the new block limit only upon leaving a block.  We
      // might go past the limit, but not by too much.
      if (env.new_blocks > new_block_limit) {
        break;
      }
    }

    if (changed) {
      changed_ever = true;

      // This iteration may have split blocks or folded CondBranches into
      // Branches, so any cached dominance is stale before we run CleanCFG
      // (which consults the dominator tree).  This is conservative, `changed`
      // also covers instruction-only rewrites that preserve dominance.
      irfunc.invalidateDomTree();

      // Perform some simple cleanup between each pass.
      CopyPropagation{}.run(irfunc);
      reflowTypes(irfunc);
      CleanCFG{}.run(irfunc);
    }
  }

  return changed_ever;
}

} // namespace cinderx::jit::hir
