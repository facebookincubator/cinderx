// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/ref.h"
#include "cinderx/Jit/bytecode_offsets.h"
#include "cinderx/Jit/code_patcher.h"
#include "cinderx/Jit/hir/frame_state.h"
#include "cinderx/Jit/hir/ops.h"
#include "cinderx/Jit/hir/register.h"
#include "cinderx/Jit/hir/type.h"
#include "cinderx/Jit/intrusive_list.h"
#include "cinderx/Jit/profile.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cinderx::jit::hir {

/*
 * This file defines the high-level intermediate representation (HIR) used by
 * the JIT.
 *
 * The main goals for the IR are:
 * 1. Stay close to Python. The HIR is machine independent and tries to stay
 *    close to Python in order to enable optimizations that are easier to
 *    perform at a higher level of abstraction. For example, null checks for
 *    variable accesses are represented explicitly so that they may be
 *    optimized away when it can be statically determined that a variable is
 *    defined.
 * 2. Be as explicit as possible. The CPython bytecode has a large amount of
 *    implicit logic (e.g. refcounting, null checks). Making that logic
 *    explicit in the IR makes it possible to optimize away.
 * 3. Be easy to lower into a lower-level IR for code generation. It should be
 *    possible to lower the HIR into C or LLVM IR mechanically.
 *
 * Functions are converted into HIR by performing an abstract interpretation
 * over the function's bytecode.
 *
 * Functions are represented as a control flow graph of basic blocks. Each
 * basic block contains a list of instructions that ends in a
 * terminator. Instructions operate on an arbitrary set of variables and are
 * not in SSA form.
 */

class BasicBlock;

// Every control flow instruction has one or more Edges. BasicBlocks that
// contain or are targets of these instructions hold pointers to their Edges in
// sets of in- and out-edges.
class Edge {
 public:
  Edge() = default;
  Edge(const Edge& other);
  ~Edge();

  Edge& operator=(const Edge&) = delete;

  BasicBlock* from() const;
  BasicBlock* to() const;

  void setFrom(BasicBlock* from);
  void setTo(BasicBlock* to);

 private:
  BasicBlock* from_{nullptr};
  BasicBlock* to_{nullptr};
};

// Used to represent that a type must be a subclass of one of the types
// specified in the constraint. This is done to prevent accepting a register
// that's typed as the union of the types in the Constraint
enum class Constraint {
  kType,
  kMatchAllAsCInt,
  kMatchAllAsCIntOrCBool,
  kMatchAllAsPrimitive,
  kTupleExactOrCPtr,
  kListOrChkList,
  kDictOrChkDict,
  kOptObjectOrCInt,
  kOptObjectOrCIntOrCBool,
};

struct OperandType {
  // Only needed so that std::array<OperandType, 0> compiles: the MSVC STL
  // gives its zero-length specialization a one-element dummy array, which it
  // then has to be able to value-initialize.  libstdc++ and libc++ do not.
  OperandType() : kind{Constraint::kType}, type{TBottom} {}

  /* implicit */ OperandType(Type ty) : kind{Constraint::kType}, type{ty} {}
  /* implicit */ OperandType(Constraint c) : kind{c}, type{TBottom} {}

  Constraint kind;
  Type type;
};

std::ostream& operator<<(std::ostream& os, OperandType kind);

// Sentinel used in place of an operand-type list for instructions whose
// operand types depend on instruction-specific state (e.g. Return's `type_`
// member) and so must define their own `getOperandTypeImpl()`.
struct DynamicOperandTypes {};
constexpr DynamicOperandTypes kDynamicOperandTypes{};

constexpr DynamicOperandTypes makeTypeArray(DynamicOperandTypes) {
  return {};
}

template <typename... Args>
inline auto makeTypeArray(Args&&... args) {
  return std::array<OperandType, sizeof...(Args)>{
      OperandType{std::forward<Args>(args)}...,
  };
}

class LiveValuesBase;
class DeoptBase;
class CallSiteLiveValuesBase;
class Environment;

// Base class that all concrete HIR instructions must derive from.
//
// Instructions have variable sized instances; the operands are stored
// **before** the instruction. The memory layout for an instruction looks
// like:
//
//   +--------------+
//   | Operand 0    |
//   | Operand 1    |
//   | ...          |
//   | Num operands |
//   | Vtable ptr   | <--- Where `this` points
//   | ....         |
//   +--------------+
//
// Given that instructions have variable sized instances, they must be
// allocated using the `create` methods that are defined on concrete
// subclasses. Attempting to heap allocate instructions should result
// in a compiler error, however, automatic allocation will still compile.
// Don't do that.
class Instr : public IntrusiveListNode<Instr> {
 public:
  using BaseNode = IntrusiveListNode<Instr>;
  using List = IntrusiveList<Instr>;

  static void operator delete(void* ptr);

  virtual ~Instr() = default;

  // This defines a predicate per opcode that can be used to determine
  // if an instance of an instruction is a particular subclass
  // (e.g. `instr->isBranch()`)
#define DEFINE_OP_PREDICATE(opname)       \
  bool is##opname() const {               \
    return opcode() == Opcode::k##opname; \
  }
  FOREACH_OPCODE(DEFINE_OP_PREDICATE)
#undef DEFINE_OP_PREDICATE

  constexpr Opcode opcode() const {
    return opcode_;
  }

  // Get the name of the instruction's HIR opcode.
  std::string_view opname() const;

  // Return the number of operands that the instruction takes
  std::size_t numOperands() const;

  // Return the i-th operand
  Register* getOperand(std::size_t i) const;

  // Update the i-th operand
  void setOperand(std::size_t i, Register* reg);

  // Get all operands for this instruction.
  std::span<Register* const> getOperands() const;

  // Return the i-th operand type
  virtual OperandType getOperandType(std::size_t /* i */) const = 0;

  // Visit all Registers used by the instruction, whether they're normal
  // operands or other data. Iteration can be stopped early by returning false
  // from the callback.
  virtual bool visitUses(const std::function<bool(Register*&)>& func);

  // Visit all Registers used by the instruction, without allowing mutation of
  // the uses.
  bool visitUses(const std::function<bool(Register*)>& func) const;

  // Return whether or not the instruction uses the supplied register as an
  // input
  bool uses(Register* needle) const;

  // Replace uses of orig with replacement.
  void replaceUsesOf(Register* orig, Register* replacement);

  // The most outputs any instruction can define.
  static constexpr std::size_t kMaxOutputs = 2;

  // Return the number of outputs that this instruction defines.  Outputs are
  // always defined contiguously, starting at index 0.
  std::size_t numOutputs() const;

  // If this instruction produces a value(s), return where it will be stored.
  Register* output(std::size_t i = 0) const;

  // Set where the output from this instruction will be stored
  void setOutput(Register* dst);
  // Set the i-th output.  Output i-1 must already be set.
  void setOutput(std::size_t i, Register* dst);

  // Get all outputs defined by this instruction.
  std::span<Register*> outputs();
  std::span<Register* const> outputs() const;

  // Basic blocks must be terminated with control flow ops
  bool isTerminator() const;

  // If this is a control instruction, return the number of outgoing edges
  std::size_t numEdges() const;

  // If this is a control instruction, return the i-th edge
  Edge* edge(std::size_t i);
  const Edge* edge(std::size_t i) const;

  // Get a list of all outgoing edges from this instruction.
  virtual std::span<const Edge> edges() const;

  virtual Instr* clone() const = 0;

  // Get or set the i-th successor.
  BasicBlock* successor(std::size_t i) const;
  void setSuccessor(std::size_t i, BasicBlock* to);

  void insertBefore(Instr& instr);
  void insertAfter(Instr& instr);

  // Unlink this Instr from its block.
  void unlink();

  // Get the basic block that this instruction is part of.
  BasicBlock* block() const;

  void replaceWith(Instr& instr);
  void expandInto(const std::vector<Instr*>& expansion);

  // Returns the `FrameState` that dominates this instruction, if one exists
  // and there are no non-replayable instructions between it and the
  // instruction.
  const FrameState* getDominatingFrameState() const;

  // Returns whether or not this instruction can be safely re-executed.
  bool isReplayable() const;

  // Set/get the bytecode offset that this instruction is associated with
  BCOffset bytecodeOffset() const;
  void setBytecodeOffset(BCOffset off);

  // Inherit the same bytecode offset as another instruction.
  void copyBytecodeOffset(const Instr& instr);

  // Downcast this instruction to one of its subclasses, e.g.
  // `instr.as<Branch>()`.  T can be a concrete instruction class or one of the
  // abstract bases like `DeoptBase`.  Debug builds check that the cast is
  // valid.
  template <typename T>
  T& as() {
    JIT_DCHECK(
        dynamic_cast<T*>(this) != nullptr,
        "Cannot cast {} instruction to a {}",
        opname(),
        typeid(T).name());
    return static_cast<T&>(*this);
  }

  template <typename T>
  const T& as() const {
    return const_cast<Instr&>(*this).as<T>();
  }

  // Downcast the Instr to a DeoptBase, returning nullptr if it isn't one.
  virtual DeoptBase* asDeoptBase();
  virtual const DeoptBase* asDeoptBase() const;

  // Downcast the Instr to a CallSiteLiveValuesBase, returning nullptr if it
  // isn't one.
  virtual CallSiteLiveValuesBase* asCallSiteLiveValuesBase();
  virtual const CallSiteLiveValuesBase* asCallSiteLiveValuesBase() const;

 protected:
  // Allocate a block of memory suitable to house an `Instr`. This function is
  // intended to be used by the various `create` functions that are defined on
  // concrete `Instr` subclasses.
  static void* allocate(std::size_t fixed_size, std::size_t num_operands);

  explicit Instr(Opcode opcode);
  Instr(const Instr& other);

  Instr& operator=(const Instr&) = delete;
  Instr(Instr&&) = delete;
  Instr& operator=(Instr&&) = delete;

  void* operator new(std::size_t count, void* ptr);

  // Get the base allocated address of this structure.  This is a smaller
  // address than `this` because of the variable length array of operands that's
  // allocated inline with the Instr object.
  void* base();

  Register** operands();
  Register* const* operands() const;

  Register*& operandAt(std::size_t i);

  friend class BasicBlock;

  // Link this Instr into its block. Meant to be called after inserting it into
  // the appropriate position in the block.
  void link(BasicBlock* block);

  // Set this Instr's block, updating any edges as appropriate.
  void setBlock(BasicBlock* block);

 protected:
  Opcode opcode_;
  BCOffset bytecode_offset_{-1};
  std::array<Register*, kMaxOutputs> outputs_{};
  BasicBlock* block_{nullptr};
};

using InstrPredicate = std::function<bool(const Instr&)>;

// Subclass of Instr for instructions that carry logical live-value metadata.
class LiveValuesBase : public Instr {
 public:
  explicit LiveValuesBase(Opcode op);
  LiveValuesBase(const LiveValuesBase& other);

  template <typename... Args>
  void emplaceLiveReg(Args&&... args) {
    live_regs_.emplace_back(std::forward<Args>(args)...);
  }

  const std::vector<RegState>& liveRegs() const;
  std::vector<RegState>& liveRegs();

  void sortLiveRegs();

  bool visitUses(const std::function<bool(Register*&)>& func) override;

 private:
  std::vector<RegState> live_regs_;
};

// Opcodes whose instructions can produce DeoptMetadata: every
// DeoptBase opcode, plus the CallSiteLiveValuesBase opcodes handled by
// the LiveValuesBase overload of DeoptMetadata::fromInstr. Keep this in
// sync with the DeoptBase/CallSiteLiveValuesBase class definitions below;
// deoptDescrForOpcode() aborts for any opcode missing from the list.
#define FOREACH_DEOPT_DESCR_OPCODE(X) \
  X(BinaryOp)                         \
  X(BuildInterpolation)               \
  X(BuildSlice)                       \
  X(BuildString)                      \
  X(BuildTemplate)                    \
  X(CallEx)                           \
  X(CallInd)                          \
  X(CallMethod)                       \
  X(Cast)                             \
  X(CheckErrOccurred)                 \
  X(CheckExc)                         \
  X(CheckField)                       \
  X(CheckFreevar)                     \
  X(CheckNeg)                         \
  X(CheckSequenceBounds)              \
  X(CheckVar)                         \
  X(Compare)                          \
  X(CompareBool)                      \
  X(ConvertValue)                     \
  X(CopyDictWithoutKeys)              \
  X(DeleteAttr)                       \
  X(DeleteGlobal)                     \
  X(DeleteSubscr)                     \
  X(Deopt)                            \
  X(DeoptPatchpoint)                  \
  X(DictMerge)                        \
  X(DictSubscr)                       \
  X(LoadMappingArg)                   \
  X(DictUpdate)                       \
  X(EagerImportName)                  \
  X(FillTypeAttrCache)                \
  X(FillTypeMethodCache)              \
  X(FloatBinaryOp)                    \
  X(FormatValue)                      \
  X(FormatWithSpec)                   \
  X(GetAIter)                         \
  X(GetANext)                         \
  X(GetIter)                          \
  X(GetLength)                        \
  X(GetTuple)                         \
  X(Guard)                            \
  X(GuardIs)                          \
  X(GuardType)                        \
  X(ImportFrom)                       \
  X(ImportName)                       \
  X(InPlaceOp)                        \
  X(InitialYield)                     \
  X(InvokeIterNext)                   \
  X(InvokeStaticFunction)             \
  X(IsInstance)                       \
  X(IsNegativeAndErrOccurred)         \
  X(IsTruthy)                         \
  X(ListAppend)                       \
  X(ListExtend)                       \
  X(ListSubscr)                       \
  X(LoadAttr)                         \
  X(LoadAttrSpecial)                  \
  X(LoadAttrSuper)                    \
  X(LoadFunctionIndirect)             \
  X(LoadGlobal)                       \
  X(LoadMethod)                       \
  X(LoadMethodSuper)                  \
  X(LoadModuleAttrCached)             \
  X(LoadModuleMethodCached)           \
  X(LoadSpecial)                      \
  X(LongBinaryOp)                     \
  X(MakeCell)                         \
  X(MakeCheckedDict)                  \
  X(MakeCheckedList)                  \
  X(MakeDict)                         \
  X(MakeFunction)                     \
  X(MakeList)                         \
  X(MakeSet)                          \
  X(MakeTuple)                        \
  X(MakeTupleFromList)                \
  X(MatchKeys)                        \
  X(MergeSetUnpack)                   \
  X(PrimitiveBox)                     \
  X(Raise)                            \
  X(RaiseUnhandled)                   \
  X(RaiseAwaitableError)              \
  X(RaiseStatic)                      \
  X(RunPeriodicTasks)                 \
  X(Send)                             \
  X(SetDictItem)                      \
  X(SetSetItem)                       \
  X(SetUpdate)                        \
  X(StoreAttr)                        \
  X(StoreSubscr)                      \
  X(ToBool)                           \
  X(TpAlloc)                          \
  X(UnaryOp)                          \
  X(UnicodeConcat)                    \
  X(UnicodeRepeat)                    \
  X(UnicodeSubscr)                    \
  X(UnpackExToTuple)                  \
  X(VectorCall)                       \
  X(YieldValue)                       \
  X(BatchDecref)                      \
  X(Decref)                           \
  X(XDecref)

// Kinds of human-readable deopt descriptions carried by DeoptBase
// instructions and, in packed form, by DeoptMetadata. The kOpcode*
// kinds render as the opcode name and are the default for every
// deopt-capable instruction: DeoptBase's constructors set the kind for
// the opcode, and setDescr() only overrides it with one of the plain
// constant-string kinds below. The ones for which deoptDescrHasName()
// is true are followed by the name object returned by
// DeoptBase::descrName(). kNone only occurs for default-constructed
// DeoptMetadata, which has no instruction to describe.
enum class DeoptDescr : char {
  kNone,
  kLoadGlobal,
  kUnpackSequence,
  kImportFromModule,
  kImportFrom,
  kImportName,
  kImportNameFull,
  kImportNameReturned,
  kFuncCodeSwap,
  kSplitDictDeoptPatcher,
  kDictValuesCheck,
  kMemberDescriptorAttribute,
  kPropertyAttribute,
  kGenericDescriptorAttribute,
  kTpDescrGetSet,
  kPythonMethod,
  kInlineValuesValid,
  kTypeCall,
#define DESCR_OPCODE(name) kOpcode##name,
  FOREACH_DEOPT_DESCR_OPCODE(DESCR_OPCODE)
#undef DESCR_OPCODE
};

// The description kind for an opcode. Aborts for opcodes without one,
// which can only happen for an opcode missing from
// FOREACH_DEOPT_DESCR_OPCODE above.
DeoptDescr deoptDescrForOpcode(Opcode op);

// The constant prefix for a description kind, including the trailing ": "
// for kinds followed by a name. For kOpcode* kinds this is the opcode
// name.
std::string_view deoptDescrPrefix(DeoptDescr descr);

// Whether a description kind is followed by a name.
bool deoptDescrHasName(DeoptDescr descr);

// Whether a description kind renders as an opcode name.
bool deoptDescrIsOpcode(DeoptDescr descr);

// Format a description kind and its name object. `descr` must not be kNone.
std::string deoptDescrString(DeoptDescr descr, BorrowedRef<> name);

// Subclass of Instr that is able to deopt back to the interpreter.
class DeoptBase : public LiveValuesBase {
 public:
  explicit DeoptBase(Opcode op);
  DeoptBase(Opcode op, const FrameState& frame);
  DeoptBase(const DeoptBase& other);

  // Set/get the metadata needed to reconstruct the state of the interpreter
  // after this instruction executes.
  void setFrameState(std::unique_ptr<FrameState> state);
  void setFrameState(const FrameState& state);
  FrameState* frameState() const;
  std::unique_ptr<FrameState> takeFrameState();

  bool visitUses(const std::function<bool(Register*&)>& func) override;

  DeoptBase* asDeoptBase() override;
  const DeoptBase* asDeoptBase() const override;

  int nonce() const;
  void setNonce(int nonce);

  // Get or set the kind of human-readable description of why this
  // instruction might deopt, and the name object that follows the
  // description for kinds where deoptDescrHasName() is true. The
  // constructors set the kind for the opcode; setDescr() overrides it.
  DeoptDescr descr() const;
  BorrowedRef<> descrName() const;
  void setDescr(DeoptDescr descr);
  // Record `name` in `env` so the CodeRuntime keeps the name object
  // alive for as long as the compiled code (and its DeoptMetadata) can
  // render it. Only for kinds where deoptDescrHasName() is true.
  void setDescr(DeoptDescr descr, BorrowedRef<> name, Environment& env);

  // The formatted description: the constant string for the kind,
  // followed by the name object when the kind takes one, or the opcode
  // name for kOpcode* kinds.
  std::string descrString() const;

  // Get or set the optional value that is responsible for this deopt
  // event. Its exact meaning depends on the opcode of this instruction.
  Register* guiltyReg() const;
  void setGuiltyReg(Register* reg);

 private:
  std::unique_ptr<FrameState> frame_state_{nullptr};
  // If set and this instruction deopts at runtime, this value is made
  // conveniently available in the deopt machinery.
  Register* guilty_reg_{nullptr};
  int nonce_{-1};
  DeoptDescr descr_{DeoptDescr::kNone};
  BorrowedRef<> descr_name_{nullptr};
};

// Subclass of Instr for instructions that may lower to helper calls capable of
// arbitrary Python execution. Carries logical live-value metadata so codegen
// can record physical locations for GC-visible values at the callsite.
class CallSiteLiveValuesBase : public LiveValuesBase {
 public:
  explicit CallSiteLiveValuesBase(Opcode op);
  CallSiteLiveValuesBase(const CallSiteLiveValuesBase& other);

  CallSiteLiveValuesBase* asCallSiteLiveValuesBase() override;
  const CallSiteLiveValuesBase* asCallSiteLiveValuesBase() const override;
};

// This pile of template metaprogramming provides a convenient way to define
// concrete subclasses of `Instr`. It allows users to
//
// - Derive whether the instruction takes a destination from its opcode.
// - Specify the number of operands via the `Operands` tag type. Variadic
//   instructions are defined using `Operands<>`.
// - Specify an optional different base class. If given, it must derive from
//   `Instr` and appear as the last template argument. It's constructor must
//   accept an `Opcode` as the first argument.
template <class T, Opcode opcode, typename... Tys>
class InstrBaseT;

// Base classes.
template <class T, Opcode opc, class Base, typename... Tys>
class InstrBaseT<T, opc, Base, Tys...> : public Base {
 public:
  OperandType getOperandType(std::size_t i) const override {
    JIT_DCHECK(
        i < this->numOperands(),
        "operand {} out of range (max is {})",
        i,
        this->numOperands() - 1);
    return static_cast<const T*>(this)->getOperandTypeImpl(i);
  }

  static_assert(
      std::is_base_of<Instr, Base>::value,
      "base type must derive from Instr");
  static_assert(
      sizeof...(Tys) == 0,
      "base type must appear as last template parameter");

  InstrBaseT(const InstrBaseT& other) : Base(other) {
    for (size_t i = 0; i < other.numOperands(); i++) {
      this->setOperand(i, other.getOperand(i));
    }
  }

  Instr* clone() const override {
    auto ptr = Instr::allocate(sizeof(T), this->numOperands());
    return new (ptr) T(*static_cast<const T*>(this));
  }

  template <typename... Args>
  InstrBaseT(Args&&... args) : Base(opc, std::forward<Args>(args)...) {}
};

template <class T, Opcode opc>
class InstrBaseT<T, opc> : public InstrBaseT<T, opc, Instr> {
 public:
  using InstrBaseT<T, opc, Instr>::InstrBaseT;
};

// Support for specifying the number of operands expected by the instruction.
//
// Caveats:
//
// - Custom constructors must be public in order to be accessible by the
//   `create` methods defined below.
// - Constructors are provided for common arities that expect operands to be
//   provided and handle setting them on the instruction.
constexpr int kVariadic = -1;

template <int n = kVariadic>
struct Operands;

template <class T, Opcode opcode, int arity, typename... Tys>
class InstrBaseT<T, opcode, Operands<arity>, Tys...>
    : public InstrBaseT<T, opcode, Tys...> {
 public:
  // Define a `create` method for non-variadic `T`.
  //
  // Usage:
  //   auto instr = T::create(<args for T's constructor>);
  template <typename... Args, class T1 = T>
    requires(arity >= 0)
  static T1* create(Args&&... args) {
    auto ptr = Instr::allocate(sizeof(T1), arity);
    return new (ptr) T1(std::forward<Args>(args)...);
  }

  // Define a `create` method for variadic `T`.
  //
  // Usage:
  //   auto instr = T::create(<num_operands>, <args for T's constructor>);
  template <typename... Args, class T1 = T>
    requires(arity == kVariadic)
  static T1* create(std::size_t num_ops, Args&&... args) {
    auto ptr = Instr::allocate(sizeof(T1), num_ops);
    return new (ptr) T1(std::forward<Args>(args)...);
  }

  // Forwarding constructor for variadic `T`.
  template <typename... Args, int a = arity>
    requires(a <= 0)
  explicit InstrBaseT(Args&&... args)
      : InstrBaseT<T, opcode, Tys...>(std::forward<Args>(args)...) {}

  // Constructor for unary `T`.
  template <typename... Args, int a = arity>
    requires(a == 1)
  explicit InstrBaseT(Register* reg, Args&&... args)
      : InstrBaseT<T, opcode, Tys...>(std::forward<Args>(args)...) {
    this->operandAt(0) = reg;
  }

  template <int a = arity>
    requires(a == 1)
  Register* reg() const {
    return this->getOperand(0);
  }

  // Constructor for binary `T`.
  template <typename... Args, int a = arity>
    requires(a == 2)
  InstrBaseT(Register* lhs, Register* rhs, Args&&... args)
      : InstrBaseT<T, opcode, Tys...>(std::forward<Args>(args)...) {
    this->operandAt(0) = lhs;
    this->operandAt(1) = rhs;
  }

  // Constructor for trinary `T`.
  template <typename... Args, int x = arity>
    requires(x == 3)
  InstrBaseT(Register* a, Register* b, Register* c, Args&&... args)
      : InstrBaseT<T, opcode, Tys...>(std::forward<Args>(args)...) {
    this->operandAt(0) = a;
    this->operandAt(1) = b;
    this->operandAt(2) = c;
  }

  // Constructor for 4 operand `T`.
  template <typename... Args, int x = arity>
    requires(x == 4)
  InstrBaseT(Register* a, Register* b, Register* c, Register* d, Args&&... args)
      : InstrBaseT<T, opcode, Tys...>(std::forward<Args>(args)...) {
    this->operandAt(0) = a;
    this->operandAt(1) = b;
    this->operandAt(2) = c;
    this->operandAt(3) = d;
  }
};

template <class T, Opcode opcode, typename... Tys>
class InstrT : public InstrBaseT<T, opcode, Tys...> {
 public:
  static constexpr Opcode kOpcode = opcode;

  template <typename... Args>
    requires(hir::numOutputs(opcode) > 0)
  explicit InstrT(Register* dst, Args&&... args)
      : InstrBaseT<T, opcode, Tys...>(std::forward<Args>(args)...) {
    this->setOutput(dst);
  }

  template <typename... Args>
    requires(hir::numOutputs(opcode) == 0)
  explicit InstrT(Args&&... args)
      : InstrBaseT<T, opcode, Tys...>(std::forward<Args>(args)...) {}
};

template <typename... Ts>
struct OperandArity : std::integral_constant<int, 0> {};

template <int N, typename... Ts>
struct OperandArity<Operands<N>, Ts...> : std::integral_constant<int, N> {};

template <typename T, typename... Ts>
struct OperandArity<T, Ts...> : OperandArity<Ts...> {};

template <auto GetOperandTypes, typename... Args>
struct OperandTypes {
  using Types = decltype(GetOperandTypes());
  static constexpr int kArity = OperandArity<Args...>::value;
  static constexpr bool kDynamic = std::is_same_v<Types, DynamicOperandTypes>;
  static constexpr std::size_t kNumTypes = [] {
    if constexpr (kDynamic) {
      return std::size_t{0};
    } else {
      return std::tuple_size_v<Types>;
    }
  }();

  static_assert(
      kDynamic || (kArity == kVariadic ? kNumTypes >= 1 : kArity == kNumTypes),
      "INSTR_CLASS operand type count does not match Operands<N>. TYPES "
      "describes input operands, not outputs. Use kDynamicOperandTypes for "
      "instruction-specific getOperandTypeImpl() logic.");

  // If operand types are dynamic, the instruction class must define its own
  // getOperandTypeImpl().
  OperandType getOperandTypeImpl(std::size_t i) const
    requires(!kDynamic)
  {
    static const auto op_types = GetOperandTypes();
    return i < op_types.size() ? op_types[i] : op_types.back();
  }
};

#define INSTR_CLASS(NAME, TYPES, ...)                      \
  NAME final                                               \
      : public InstrT<NAME, Opcode::k##NAME, __VA_ARGS__>, \
        public OperandTypes<[] { return makeTypeArray TYPES; }, __VA_ARGS__>

#define DEFINE_SIMPLE_INSTR(NAME, TYPES, ...)   \
  class INSTR_CLASS(NAME, TYPES, __VA_ARGS__) { \
   private:                                     \
    friend InstrBaseT;                          \
    using InstrT::InstrT;                       \
  }

#define FOREACH_BINARY_OP_KIND(V) \
  V(Add)                          \
  V(And)                          \
  V(FloorDivide)                  \
  V(LShift)                       \
  V(MatrixMultiply)               \
  V(Modulo)                       \
  V(Multiply)                     \
  V(Or)                           \
  V(Power)                        \
  V(RShift)                       \
  V(Subscript)                    \
  V(Subtract)                     \
  V(TrueDivide)                   \
  V(Xor)                          \
  V(FloorDivideUnsigned)          \
  V(ModuloUnsigned)               \
  V(RShiftUnsigned)               \
  V(PowerUnsigned)

enum class BinaryOpKind {
#define DEFINE_OP(NAME) k##NAME,
  FOREACH_BINARY_OP_KIND(DEFINE_OP)
#undef DEFINE_OP
};

inline auto format_as(BinaryOpKind kind) {
  return fmt::underlying(kind);
}

#define COUNT_OP(NAME) +1
constexpr size_t kNumBinaryOpKinds = FOREACH_BINARY_OP_KIND(COUNT_OP);
#undef COUNT_OP

std::string_view GetBinaryOpName(BinaryOpKind op);
BinaryOpKind ParseBinaryOpName(std::string_view name);

// Perform a binary operation (e.g. '+', '-')
class INSTR_CLASS(BinaryOp, (TObject, TObject), Operands<2>, DeoptBase) {
 public:
  BinaryOp(
      Register* dst,
      BinaryOpKind op,
      Register* left,
      Register* right,
      const FrameState& frame)
      : InstrT(dst, left, right, frame), op_(op) {}

  BinaryOpKind op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

 private:
  BinaryOpKind op_;
};

#define FOREACH_UNARY_OP_KIND(V) \
  V(Not)                         \
  V(Negate)                      \
  V(Positive)                    \
  V(Invert)

enum class UnaryOpKind {
#define DEFINE_OP(NAME) k##NAME,
  FOREACH_UNARY_OP_KIND(DEFINE_OP)
#undef DEFINE_OP
};

#define COUNT_OP(NAME) +1
constexpr size_t kNumUnaryOpKinds = FOREACH_UNARY_OP_KIND(COUNT_OP);
#undef COUNT_OP

std::string_view GetUnaryOpName(UnaryOpKind op);
UnaryOpKind ParseUnaryOpName(std::string_view name);

// Perform a unary operator (-x, ~x, etc...)
class INSTR_CLASS(UnaryOp, (TObject), Operands<1>, DeoptBase) {
 public:
  UnaryOp(
      Register* dst,
      UnaryOpKind op,
      Register* operand,
      const FrameState& frame)
      : InstrT(dst, operand, frame), op_(op) {}

  UnaryOpKind op() const {
    return op_;
  }

  Register* operand() const {
    return getOperand(0);
  }

 private:
  UnaryOpKind op_;
};

// Logical negation of a boolean, producing Py_True or Py_False. This is the
// deopt-free, typed counterpart to UnaryOp<Not>, analogous to how
// PrimitiveBoxBool relates to PrimitiveBox.
DEFINE_SIMPLE_INSTR(UnaryNot, (TBool), Operands<1>);

#define FOREACH_INPLACE_OP_KIND(V) \
  V(Add)                           \
  V(And)                           \
  V(FloorDivide)                   \
  V(LShift)                        \
  V(MatrixMultiply)                \
  V(Modulo)                        \
  V(Multiply)                      \
  V(Or)                            \
  V(Power)                         \
  V(RShift)                        \
  V(Subtract)                      \
  V(TrueDivide)                    \
  V(Xor)

enum class InPlaceOpKind {
#define DEFINE_OP(NAME) k##NAME,
  FOREACH_INPLACE_OP_KIND(DEFINE_OP)
#undef DEFINE_OP
};

#define COUNT_OP(NAME) +1
constexpr size_t kNumInPlaceOpKinds = FOREACH_INPLACE_OP_KIND(COUNT_OP);
#undef COUNT_OP

std::string_view GetInPlaceOpName(InPlaceOpKind op);
InPlaceOpKind ParseInPlaceOpName(std::string_view name);

// Convert an in-place operator to its matching binary operator counterpart.
BinaryOpKind toBinaryOpKind(InPlaceOpKind op);

// Perform a in place operator x += 2
class INSTR_CLASS(InPlaceOp, (TObject, TObject), Operands<2>, DeoptBase) {
 public:
  InPlaceOp(
      Register* dst,
      InPlaceOpKind op,
      Register* left,
      Register* right,
      const FrameState& frame)
      : InstrT(dst, left, right, frame), op_(op) {}

  InPlaceOpKind op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

 private:
  InPlaceOpKind op_;
};

// Builds a slice object, with 2 or 3 operands from the stack
class INSTR_CLASS(BuildSlice, (TObject), Operands<>, DeoptBase) {
 public:
  using InstrT::InstrT;

  Register* start() const {
    return getOperand(0);
  }

  Register* stop() const {
    return getOperand(1);
  }

  Register* step() const {
    return numOperands() == 2 ? nullptr : getOperand(2);
  }
};

// Builds a new Function object, with the given code object and optionally a
// qualified name.
DEFINE_SIMPLE_INSTR(MakeFunction, (TCode, TOptObject), Operands<2>, DeoptBase);

// Takes a list as operand 0
// Takes an item as operand 1
DEFINE_SIMPLE_INSTR(
    ListAppend,
    (Constraint::kListOrChkList, TOptObject),
    Operands<2>,
    DeoptBase);

// extend the list with the elements in iterable
// Takes a list as operand 0
// Takes an iterable as operand 1
DEFINE_SIMPLE_INSTR(
    ListExtend,
    (Constraint::kListOrChkList, TObject),
    Operands<2>,
    DeoptBase);

// Gets a tuple representation from a sequence.
DEFINE_SIMPLE_INSTR(GetTuple, (TObject), Operands<1>, DeoptBase);

// Load a named argument from **kwargs, using the third operand as its default
// (nullptr for a required argument). Dict-key equality can reenter Python, so
// the lookup carries deoptimization state.
DEFINE_SIMPLE_INSTR(
    LoadMappingArg,
    (TObject, TUnicode, TOptObject),
    Operands<3>,
    DeoptBase);

// An unconditional branch
class INSTR_CLASS(Branch, (), Operands<0>) {
 public:
  explicit Branch(BasicBlock* target) : InstrT() {
    setTarget(target);
  }

  BasicBlock* target() const {
    return edge_.to();
  }

  void setTarget(BasicBlock* target) {
    edge_.setTo(target);
  }

  std::span<const Edge> edges() const override;

 private:
  Edge edge_;
};

enum class FunctionAttr {
  kClosure,
  kAnnotations,
  kKwDefaults,
  kDefaults,
  kAnnotate,
};

const char* functionFieldName(FunctionAttr field);

class INSTR_CLASS(SetFunctionAttr, (TObject, TFunc), Operands<2>) {
 public:
  SetFunctionAttr(Register* value, Register* base, FunctionAttr field)
      : InstrT(value, base), field_(field) {}

  Register* value() const {
    return getOperand(0);
  }

  Register* base() const {
    return getOperand(1);
  }

  FunctionAttr field() const {
    return field_;
  }

  uint64_t offset() const {
    switch (field_) {
      case FunctionAttr::kClosure:
        return offsetof(PyFunctionObject, func_closure);
      case FunctionAttr::kAnnotations:
        return offsetof(PyFunctionObject, func_annotations);
      case FunctionAttr::kKwDefaults:
        return offsetof(PyFunctionObject, func_kwdefaults);
      case FunctionAttr::kDefaults:
        return offsetof(PyFunctionObject, func_defaults);
      case FunctionAttr::kAnnotate:
#if PY_VERSION_HEX >= 0x030E0000
        return offsetof(PyFunctionObject, func_annotate);
#else
        JIT_ABORT("FunctionAttr::kAnnotate not supported before 3.14");
#endif
    }
    JIT_ABORT("Invalid field {}", static_cast<int>(field_));
  }

 private:
  FunctionAttr field_;
};

enum class CallFlags : uint32_t {
  None = 0,

  KwArgs = 1 << 0,
  Static = 1 << 1,
  NoInline = 1 << 2,
  // Don't handle eval breaker events when a call to a non-Python function
  // returns.
  SkipPeriodicCheck = 1 << 3,
};

constexpr uint32_t raw(CallFlags flags) {
  return static_cast<uint32_t>(flags);
}

constexpr CallFlags operator|(const CallFlags& a, const CallFlags& b) {
  return static_cast<CallFlags>(raw(a) | raw(b));
}

constexpr CallFlags& operator|=(CallFlags& a, const CallFlags& b) {
  a = a | b;
  return a;
}

// Common case is to test for flags so this returns a bool.
constexpr bool operator&(const CallFlags& a, const CallFlags& b) {
  return static_cast<bool>(raw(a) & raw(b));
}

class INSTR_CLASS(VectorCall, (TOptObject), Operands<>, DeoptBase) {
 public:
  VectorCall(Register* dst, CallFlags flags) : InstrT{dst}, flags_{flags} {}

  VectorCall(Register* dst, CallFlags flags, const FrameState& frame)
      : VectorCall{dst, flags} {
    setFrameState(frame);
  }

  // The function to call
  Register* func() const {
    return getOperand(0);
  }

  std::size_t numArgs() const {
    return numOperands() - 1;
  }

  Register* arg(std::size_t i) const {
    return getOperand(i + 1);
  }

  CallFlags flags() const {
    return flags_;
  }

 private:
  CallFlags flags_;
};

class INSTR_CLASS(
    CallEx,
    (TObject, TObject, TOptObject),
    Operands<3>,
    DeoptBase) {
 public:
  CallEx(
      Register* dst,
      Register* func,
      Register* pargs,
      Register* kwargs,
      CallFlags flags)
      : InstrT{dst, func, pargs, kwargs}, flags_{flags} {
    JIT_CHECK(
        !(flags_ & CallFlags::Static), "CallEx doesn't support Static Python");
  }

  CallEx(
      Register* dst,
      Register* func,
      Register* pargs,
      Register* kwargs,
      CallFlags flags,
      const FrameState& frame)
      : CallEx{dst, func, pargs, kwargs, flags} {
    setFrameState(frame);
  }

  // The function to call
  Register* func() const {
    return getOperand(0);
  }

  Register* pargs() const {
    return getOperand(1);
  }

  Register* kwargs() const {
    return getOperand(2);
  }

  CallFlags flags() const {
    return flags_;
  }

 private:
  CallFlags flags_;
};

// Call to one of the C functions defined by CallCFunc_FUNCS. We have a static
// set of functions so we can (one day) safely (de)serialize HIR fully.
class INSTR_CLASS(CallCFunc, (TOptObject | TCUInt64), Operands<>) {
 public:
#define CallCFunc_FUNCS(X)         \
  X(Cix_PyAsyncGenValueWrapperNew) \
  X(JitCoro_GetAwaitableIter)      \
  X(JitFunc_FixAnnotateQualname)   \
  X(JitGen_yf)

  enum class Func {
#define ENUM_FUNC(name, ...) k##name,
    CallCFunc_FUNCS(ENUM_FUNC)
#undef ENUM_FUNC
  };

  CallCFunc(Register* dst, Func func, const std::vector<Register*>& args)
      : InstrT(dst), func_(func) {
    size_t i = 0;
    for (Register* arg : args) {
      setOperand(i++, arg);
    }
  }

  std::string_view funcName() const;

  Func func() const {
    return func_;
  }

 private:
  const Func func_;
};

inline std::ostream& operator<<(std::ostream& os, CallCFunc::Func func) {
  switch (func) {
#define CALL_CFUNC_STR(X, ...) \
  case CallCFunc::Func::k##X:  \
    return os << #X;
    CallCFunc_FUNCS(CALL_CFUNC_STR)
#undef CALL_CFUNC_STR
        default : break;
  }
  return os << "<unknown CallCFunc>";
}

// Call to a C function pointer. For object returns, NULL indicates an error.
// For primitive returns, the second output is a success flag, zero on error.
class INSTR_CLASS(CallInd, (TTop), Operands<>, DeoptBase) {
 public:
  CallInd(Register* dst, const char* name, Type ret_type)
      : InstrT(dst), name_(name), ret_type_(ret_type) {}

  template <typename... Args>
  CallInd(Register* dst, const char* name, Type ret_type, Args&&... args)
      : InstrT(dst), name_(name), ret_type_(ret_type) {
    std::array<Register*, sizeof...(Args)> operands{args...};
    JIT_CHECK(
        operands.size() == numOperands(),
        "Expected {} arguments, got {}",
        numOperands(),
        operands.size());
    size_t i = 0;
    for (Register* operand : operands) {
      setOperand(i++, operand);
    }
  }

  const char* name() const {
    return name_;
  }

  Register* func() const {
    return getOperand(0);
  }

  Type retType() const {
    return ret_type_;
  }

  int argCount() const {
    return numOperands() - 1;
  }

  Register* arg(int arg) const {
    return getOperand(arg + 1);
  }

  bool returnsPrimitive() const {
    return retType() <= TPrimitive;
  }

  // Whether the second output holds a struct field rather than a success flag.
  bool returnsStruct() const {
    return numOutputs() > 1 && !returnsPrimitive();
  }

 private:
  const char* name_;
  Type ret_type_;
};

class INSTR_CLASS(CallIntrinsic, (TOptObject | TCUInt64), Operands<>) {
 public:
  CallIntrinsic(Register* dst, size_t index, const std::vector<Register*>& args)
      : InstrT(dst), index_(index) {
    size_t i = 0;
    for (Register* arg : args) {
      setOperand(i++, arg);
    }
  }

  size_t index() const {
    return index_;
  }

 private:
  const size_t index_;
};

// Phi instruction
class INSTR_CLASS(Phi, (TTop), Operands<>) {
 public:
  explicit Phi(Register* dst) : InstrT(dst) {}

  template <typename PhiArgs>
  static Phi* create(Register* dst, PhiArgs&& args) {
    void* ptr = Instr::allocate(sizeof(Phi), args.size());
    auto phi = new (ptr) Phi(dst);
    phi->setArgs(std::forward<PhiArgs>(args));
    return phi;
  }

  // A trivial phi merges its output with only one other value.
  Register* isTrivial() const {
    Register* out = output();
    Register* val = nullptr;
    for (std::size_t i = 0; i < numOperands(); i++) {
      Register* reg = getOperand(i);
      if (reg != out && reg != val) {
        if (val != nullptr) {
          return nullptr;
        }
        val = reg;
      }
    }
    return val;
  }

  // Return the index of the given predecessor in basic_blocks.
  std::size_t blockIndex(const BasicBlock* block) const;

  // Replace a predecessor block with a new block in the phi, keeping the same
  // associated value.
  void replacePredecessor(BasicBlock* old_pred, BasicBlock* new_pred);

  const std::vector<BasicBlock*> basicBlocks() const {
    return basic_blocks_;
  }

 private:
  // Set a phi's arguments through a block -> value map.
  void setArgs(const std::unordered_map<BasicBlock*, Register*>& args);

  // Set a phi's arguments through a (block, value) list.  The list must already
  // be sorted by the block's ID.
  void setArgs(std::span<std::tuple<BasicBlock*, Register*>> args);

  // List of incoming blocks, sorted by ascending block ID.
  std::vector<BasicBlock*> basic_blocks_;
};

// The first operand is the receiver that was used for the corresponding
// LoadMethod. The second operand is the callable to call. The remaining
// operands are arguments to the call.
class INSTR_CLASS(CallMethod, (TOptObject), Operands<>, DeoptBase) {
 public:
  CallMethod(Register* dst, CallFlags flags) : InstrT{dst}, flags_{flags} {
    JIT_CHECK(
        !(flags_ & CallFlags::Static),
        "CallMethod doesn't support Static Python");
  }

  CallMethod(Register* dst, CallFlags flags, const FrameState& frame)
      : CallMethod{dst, flags} {
    setFrameState(frame);
  }

  // The function to call
  Register* func() const {
    return getOperand(0);
  }

  // The register containing the receiver used to perform the method lookup
  Register* self() const {
    return getOperand(1);
  }

  std::size_t numArgs() const {
    return numOperands() - 2;
  }

  Register* arg(std::size_t i) const {
    return getOperand(i + 2);
  }

  CallFlags flags() const {
    return flags_;
  }

 private:
  CallFlags flags_;
};

// A call to a function at a known address
class INSTR_CLASS(CallStatic, (TTop), Operands<>) {
 public:
  CallStatic(Register* out, void* addr, Type ret_type, std::string name)
      : InstrT(out), addr_(addr), ret_type_(ret_type), name_(std::move(name)) {}

  template <typename... Args>
  CallStatic(
      Register* out,
      void* addr,
      Type ret_type,
      std::string name,
      Args&&... args)
      : InstrT(out), addr_(addr), ret_type_(ret_type), name_(std::move(name)) {
    std::array<Register*, sizeof...(Args)> operands{args...};
    JIT_CHECK(
        operands.size() == numOperands(),
        "Expected {} arguments, got {}",
        numOperands(),
        operands.size());
    size_t i = 0;
    for (Register* operand : operands) {
      setOperand(i++, operand);
    }
  }

  std::size_t numArgs() const {
    return numOperands();
  }

  Register* arg(std::size_t i) const {
    return getOperand(i);
  }

  void* addr() const {
    return addr_;
  }

  Type retType() const {
    return ret_type_;
  }

  // Name of the callee, as the compiler knew it when this was built.  Empty if
  // it wasn't known.  Recorded here rather than recovered by symbolizing addr()
  // when printing: the symbolizer reads an ELF symbol table, so it yields
  // nothing on Windows, and nothing at all for callees that are static.
  const std::string& name() const {
    return name_;
  }

 private:
  void* addr_;
  Type ret_type_;
  std::string name_;
};

// A call to a function at a known address
class INSTR_CLASS(CallStaticRetVoid, (TTop), Operands<>) {
 public:
  CallStaticRetVoid(void* addr, std::string name)
      : InstrT(), addr_(addr), name_(std::move(name)) {}

  std::size_t numArgs() const {
    return numOperands();
  }

  Register* arg(std::size_t i) const {
    return getOperand(i);
  }

  void* addr() const {
    return addr_;
  }

  // See CallStatic::name().
  const std::string& name() const {
    return name_;
  }

 private:
  void* addr_;
  std::string name_;
};

// Invokes a function with a static entry point, where we can
// directly provide the arguments using the x64 calling convention.
class INSTR_CLASS(InvokeStaticFunction, (TTop), Operands<>, DeoptBase) {
 public:
  // Would be better not to have this constructor, we shouldn't use it, but
  // currently newInstr in the parser requires it, T85605140
  InvokeStaticFunction(
      Register* dst,
      PyFunctionObject* func,
      Type ret_type,
      const FrameState& frame)
      : InstrT(dst, frame), func_(func), ret_type_(ret_type) {}

  InvokeStaticFunction(Register* dst, PyFunctionObject* func, Type ret_type)
      : InstrT(dst), func_(func), ret_type_(ret_type) {}

  std::size_t numArgs() const {
    return numOperands();
  }

  Register* arg(std::size_t i) const {
    return getOperand(i);
  }

  PyFunctionObject* func() const {
    return func_;
  }

  Type retType() const {
    return ret_type_;
  }

 private:
  PyFunctionObject* func_;
  Type ret_type_;
};

class CheckBase : public DeoptBase {
 protected:
  // Used only for tests.
  explicit CheckBase(Opcode op) : DeoptBase(op) {
    auto new_frame = std::make_unique<FrameState>();
    setFrameState(std::move(new_frame));
  }

  CheckBase(Opcode op, const FrameState& frame) : DeoptBase(op, frame) {}

 public:
  Register* reg() const {
    return getOperand(0);
  }
};

// Check if an error has occurred (_PyErr_Occurred() is true).
// If so, transfer control to the exception handler for the block.
DEFINE_SIMPLE_INSTR(CheckErrOccurred, (), Operands<0>, CheckBase);

// Check if an exception has occurred (implied by var being NULL).
// If so, transfer control to the exception handler for the block.
DEFINE_SIMPLE_INSTR(
    CheckExc,
    (Constraint::kOptObjectOrCInt),
    Operands<1>,
    CheckBase);

// Check if an exception has occurred as indicated by a negative
// return code.
DEFINE_SIMPLE_INSTR(CheckNeg, (TCInt), Operands<1>, CheckBase);

class CheckBaseWithName : public CheckBase {
 protected:
  // Used only for tests.
  CheckBaseWithName(Opcode op, BorrowedRef<> name)
      : CheckBase(op), name_(name) {}

  CheckBaseWithName(Opcode op, BorrowedRef<> name, const FrameState& frame)
      : CheckBase(op, frame), name_(name) {}

 public:
  BorrowedRef<> name() const {
    return name_;
  }

 private:
  BorrowedRef<> name_;
};

// If the operand is Nullptr, raise an UnboundLocalError referencing the
// given local variable name.
DEFINE_SIMPLE_INSTR(CheckVar, (TOptObject), Operands<1>, CheckBaseWithName);

// If the operand is Nullptr, raise a NameError referencing the given free
// variable name.
DEFINE_SIMPLE_INSTR(CheckFreevar, (TOptObject), Operands<1>, CheckBaseWithName);

// If the operand is Nullptr, raise an AttributeError referencing the given
// attribute/field name.
DEFINE_SIMPLE_INSTR(CheckField, (TOptObject), Operands<1>, CheckBaseWithName);

DEFINE_SIMPLE_INSTR(IsNegativeAndErrOccurred, (TCInt), Operands<1>, DeoptBase);

class INSTR_CLASS(LoadField, (TOptObject | TCPtr), Operands<1>) {
 public:
  LoadField(
      Register* dst,
      Register* receiver,
      const std::string& name,
      std::size_t offset,
      Type type,
      bool borrowed = true)
      : InstrT(dst, receiver),
        name_(name),
        offset_(offset),
        type_(type),
        borrowed_(borrowed) {}

  // The object we're loading the attribute from
  Register* receiver() const {
    return reg();
  }

  std::string name() const {
    return name_;
  }

  // Offset where the field is stored
  std::size_t offset() const {
    return offset_;
  }

  Type type() const {
    return type_;
  }

  bool borrowed() const {
    return borrowed_;
  }

 private:
  std::string name_;
  std::size_t offset_;
  Type type_;
  bool borrowed_;
};

// Load the value of type `type` stored at the absolute address `addr`.
// Unlike LoadField, the address is a compile-time constant rather than
// derived from a register, so the load can read memory the JIT does not
// own (for example a runtime-global slot). The loaded value carries no
// reference, so `type` must not be a PyObject* type unless the result
// is treated as borrowed by the caller.
class INSTR_CLASS(LoadInd, (), Operands<0>) {
 public:
  LoadInd(Register* dst, const void* addr, Type type)
      : InstrT(dst), addr_(addr), type_(type) {}

  // Absolute address the value is loaded from.
  const void* addr() const {
    return addr_;
  }

  Type type() const {
    return type_;
  }

 private:
  const void* addr_;
  Type type_;
};

class INSTR_CLASS(
    StoreField,
    (TObject | TCPtr, TTop, TOptObject),
    Operands<3>) {
 public:
  StoreField(
      Register* receiver,
      const std::string& name,
      std::size_t offset,
      Register* value,
      Type type,
      Register* previous // for keeping the prevous value of the field alive
                         // (for refcount insertion) until after the store.
      )
      : InstrT(receiver, value, previous),
        name_(name),
        offset_(offset),
        type_(type) {}

  // The object we're loading the attribute from
  Register* receiver() const {
    return getOperand(0);
  }

  void setReceiver(Register* receiver) {
    setOperand(0, receiver);
  }

  // The value being stored
  Register* value() const {
    return getOperand(1);
  }

  void setValue(Register* value) {
    setOperand(1, value);
  }

  std::string name() const {
    return name_;
  }

  // Offset where the field is stored
  std::size_t offset() const {
    return offset_;
  }

  Type type() const {
    return type_;
  }

 private:
  std::string name_;
  std::size_t offset_;
  Type type_;
};

class INSTR_CLASS(Cast, (TObject), Operands<1>, DeoptBase) {
 public:
  Cast(
      Register* dst,
      Register* receiver,
      PyTypeObject* pytype,
      bool optional,
      bool exact,
      const FrameState& frame)
      : InstrT(dst, receiver, frame),
        pytype_(pytype),
        optional_(optional),
        exact_(exact) {}

  Register* value() const {
    return reg();
  }

  PyTypeObject* pytype() const {
    return pytype_;
  }

  bool optional() const {
    return optional_;
  }

  bool exact() const {
    return exact_;
  }

 private:
  PyTypeObject* pytype_;
  bool optional_;
  bool exact_;
};

class INSTR_CLASS(TpAlloc, (), Operands<0>, DeoptBase) {
 public:
  TpAlloc(Register* dst, PyTypeObject* pytype, const FrameState& frame)
      : InstrT(dst, frame), pytype_(pytype) {}

  PyTypeObject* pytype() const {
    return pytype_;
  }

 private:
  PyTypeObject* pytype_;
};

// Perform a binary operation (e.g. '+', '-') on primitive int operands
class INSTR_CLASS(
    IntBinaryOp,
    (Constraint::kMatchAllAsCIntOrCBool, Constraint::kMatchAllAsCIntOrCBool),
    Operands<2>) {
 public:
  IntBinaryOp(Register* dst, BinaryOpKind op, Register* left, Register* right)
      : InstrT(dst, left, right), op_(op) {}

  BinaryOpKind op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

 private:
  BinaryOpKind op_;
};

// Perform a binary operation (e.g. '+', '-') on primitive double operands
class INSTR_CLASS(DoubleBinaryOp, (TCDouble, TCDouble), Operands<2>) {
 public:
  DoubleBinaryOp(
      Register* dst,
      BinaryOpKind op,
      Register* left,
      Register* right)
      : InstrT(dst, left, right), op_(op) {}

  BinaryOpKind op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

 private:
  BinaryOpKind op_;
};

class InlineBase {
 public:
  virtual ~InlineBase() = default;
  virtual int inlineDepth() const = 0;
};

// Owns a FrameState that all inlined FrameState-owning instructions will point
// to via FrameState's `parent' pointer.
class INSTR_CLASS(BeginInlinedFunction, (), Operands<0>), public InlineBase {
 public:
  BeginInlinedFunction(
      BorrowedRef<PyFunctionObject> func,
      BorrowedRef<PyCodeObject> code,
      BorrowedRef<PyDictObject> builtins,
      BorrowedRef<PyDictObject> globals,
      std::unique_ptr<FrameState> caller_state,
      const std::string& fullname,
      BorrowedRef<> reifier)
      : InstrT(),
        func_(func),
        code_(code),
        builtins_(builtins),
        globals_(globals),
        reifier_(reifier),
        fullname_(fullname) {
    caller_state_ = std::move(caller_state);
  }

  // Note: The copy constructor creates a new FrameState - this means that
  // inlined FrameStates will not point to the copied FrameState as their parent
  BeginInlinedFunction(const BeginInlinedFunction& other)
      : InstrT(),
        func_(other.func()),
        code_(other.code()),
        builtins_(other.builtins()),
        globals_(other.globals()),
        reifier_(other.reifier()),
        fullname_(other.fullname()),
        executable_immortal_(other.executableImmortal()) {
    caller_state_ = std::make_unique<FrameState>(*other.callerFrameState());
  }

  const FrameState* callerFrameState() const {
    return caller_state_.get();
  }

  BorrowedRef<PyFunctionObject> func() const {
    return func_;
  }

  BorrowedRef<PyCodeObject> code() const {
    return code_;
  }

  std::string fullname() const {
    return fullname_;
  }

  BorrowedRef<> builtins() const {
    return builtins_;
  }

  BorrowedRef<PyObject> globals() const {
    return globals_;
  }

  BorrowedRef<> reifier() const {
    return reifier_;
  }

  int inlineDepth() const override {
    return caller_state_->inlineDepth() + 1;
  }

  // Whether the inlined frames between this and the matching
  // EndInlinedFunction are lazy: the region can deopt but never runs
  // arbitrary code, so codegen only initializes f_funcobj and the frames are
  // fully materialized only if a deopt actually fires.
  bool lazyFrames() const {
    return lazy_frames_;
  }

  void setLazyFrames(bool lazy_frames) {
    lazy_frames_ = lazy_frames;
  }

  // Whether the callee frame's executable (code object or reifier) is
  // immortal, as recorded by the callee's preloader.
  bool executableImmortal() const {
    return executable_immortal_;
  }

  void setExecutableImmortal(bool executable_immortal) {
    executable_immortal_ = executable_immortal;
  }

 private:
  // BeginInlinedFunction must own the FrameState that is used for building the
  // linked list of FrameStates as well as its parent FrameState. The parent is
  // originally owned by the Call instruction, but that gets destroyed.
  // Used for printing.
  BorrowedRef<PyFunctionObject> func_;
  BorrowedRef<PyCodeObject> code_;
  BorrowedRef<PyDictObject> builtins_;
  BorrowedRef<PyDictObject> globals_;
  BorrowedRef<> reifier_;
  std::unique_ptr<FrameState> caller_state_{nullptr};
  std::string fullname_;
  bool lazy_frames_{false};
  bool executable_immortal_{false};
};

class INSTR_CLASS(EndInlinedFunction, (), Operands<0>), public InlineBase {
 public:
  explicit EndInlinedFunction(BeginInlinedFunction * begin)
      : InstrT(), begin_(begin), inline_depth_(begin->inlineDepth()) {}

  BeginInlinedFunction* matchingBegin() const {
    return begin_;
  }

  int inlineDepth() const override {
    return inline_depth_;
  }

  // Mirrors BeginInlinedFunction::lazyFrames() for the matching begin; set
  // together with it by the inliner.
  bool lazyFrames() const {
    return lazy_frames_;
  }

  void setLazyFrames(bool lazy_frames) {
    lazy_frames_ = lazy_frames;
  }

 private:
  BeginInlinedFunction* begin_{nullptr};
  int inline_depth_{-1};
  bool lazy_frames_{false};
};

#define FOREACH_PRIMITIVE_UNARY_OP_KIND(V) \
  V(NegateInt)                             \
  V(InvertInt)                             \
  V(NotInt)

enum class PrimitiveUnaryOpKind {
#define DEFINE_OP(NAME) k##NAME,
  FOREACH_PRIMITIVE_UNARY_OP_KIND(DEFINE_OP)
#undef DEFINE_OP
};

#define COUNT_OP(NAME) +1
constexpr size_t kNumPrimitiveUnaryOpKinds =
    FOREACH_PRIMITIVE_UNARY_OP_KIND(COUNT_OP);
#undef COUNT_OP

std::string_view GetPrimitiveUnaryOpName(PrimitiveUnaryOpKind op);
PrimitiveUnaryOpKind ParsePrimitiveUnaryOpName(std::string_view name);

// Perform a unary operation (e.g. '~', '-') on primitive operands
class INSTR_CLASS(PrimitiveUnaryOp, (TPrimitive), Operands<1>) {
 public:
  PrimitiveUnaryOp(Register* dst, PrimitiveUnaryOpKind op, Register* value)
      : InstrT(dst, value), op_(op) {}

  PrimitiveUnaryOpKind op() const {
    return op_;
  }

  Register* value() const {
    return getOperand(0);
  }

 private:
  PrimitiveUnaryOpKind op_;
};

#define FOREACH_COMPARE_OP(V)                               \
  /* Begin rich comparison opcodes. */                      \
  V(LessThan)                                               \
  V(LessThanEqual)                                          \
  V(Equal)                                                  \
  V(NotEqual)                                               \
  V(GreaterThan)                                            \
  V(GreaterThanEqual)                                       \
  /* End rich comparison opcodes. */                        \
  V(In)                                                     \
  V(NotIn)                                                  \
  /* Note: Is and IsNot are handled by PrimitiveCompare. */ \
  V(ExcMatch)                                               \
  V(GreaterThanUnsigned)                                    \
  V(GreaterThanEqualUnsigned)                               \
  V(LessThanUnsigned)                                       \
  V(LessThanEqualUnsigned)

enum class CompareOp {
#define DEFINE_OP(NAME) k##NAME,
  FOREACH_COMPARE_OP(DEFINE_OP)
#undef DEFINE_OP
};

#define COUNT_OP(NAME) +1
constexpr size_t kNumCompareOps = FOREACH_COMPARE_OP(COUNT_OP);
#undef COUNT_OP

std::string_view GetCompareOpName(CompareOp op);
CompareOp ParseCompareOpName(std::string_view name);

// Perform the comparison indicated by op
class INSTR_CLASS(Compare, (TOptObject, TOptObject), Operands<2>, DeoptBase) {
 public:
  Compare(
      Register* dst,
      CompareOp op,
      Register* left,
      Register* right,
      const FrameState& frame)
      : InstrT(dst, left, right, frame), op_(op) {}

  CompareOp op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

 private:
  CompareOp op_;
};

// Perform the comparison indicated by op between two longs
class INSTR_CLASS(LongCompare, (TLongExact, TLongExact), Operands<2>) {
 public:
  LongCompare(Register* dst, CompareOp op, Register* left, Register* right)
      : InstrT(dst, left, right), op_(op) {}

  CompareOp op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

 private:
  CompareOp op_;
};

// Check two strings for equality.
class INSTR_CLASS(UnicodeEqual, (TUnicodeExact, TUnicodeExact), Operands<2>) {
 public:
  UnicodeEqual(Register* dst, Register* left, Register* right)
      : InstrT{dst, left, right} {}

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }
};

// Perform the comparison indicated by op between two strings
class INSTR_CLASS(UnicodeCompare, (TUnicodeExact, TUnicodeExact), Operands<2>) {
 public:
  UnicodeCompare(Register* dst, CompareOp op, Register* left, Register* right)
      : InstrT(dst, left, right), op_(op) {}

  CompareOp op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

 private:
  CompareOp op_;
};

// Perform BinaryOp<Add> with two strings
DEFINE_SIMPLE_INSTR(
    UnicodeConcat,
    (TUnicodeExact, TUnicodeExact),
    Operands<2>,
    DeoptBase);

DEFINE_SIMPLE_INSTR(
    CopyDictWithoutKeys,
    (TObject, TTupleExact),
    Operands<2>,
    DeoptBase);

DEFINE_SIMPLE_INSTR(
    UnicodeRepeat,
    (TUnicodeExact, TCInt64),
    Operands<2>,
    DeoptBase);

DEFINE_SIMPLE_INSTR(
    UnicodeSubscr,
    (TUnicodeExact, TCInt64),
    Operands<2>,
    DeoptBase);

// NB: This needs to be in the order that the values appear in the
// BinaryOpKind enum
const std::array<binaryfunc, kNumBinaryOpKinds> kLongBinaryOpSlotMethods = {
    /* kAdd                 */ PyLong_Type.tp_as_number->nb_add,
    /* kAnd                 */ PyLong_Type.tp_as_number->nb_and,
    /* kFloorDivide         */ PyLong_Type.tp_as_number->nb_floor_divide,
    /* kLShift              */ PyLong_Type.tp_as_number->nb_lshift,
    /* kMatrixMultiply      */ nullptr, // unsupported: matrix multiply
    /* kModulo              */ PyLong_Type.tp_as_number->nb_remainder,
    /* kMultiply            */ PyLong_Type.tp_as_number->nb_multiply,
    /* kOr                  */ PyLong_Type.tp_as_number->nb_or,
    /* kPower               */ nullptr, // power is ternary, handled specially
    /* kRShift              */ PyLong_Type.tp_as_number->nb_rshift,
    /* kSubscript           */ nullptr, // unsupported: getitem
    /* kSubtract            */ PyLong_Type.tp_as_number->nb_subtract,
    /* kTrueDivide          */ PyLong_Type.tp_as_number->nb_true_divide,
    /* kXor                 */ PyLong_Type.tp_as_number->nb_xor,
    /* kFloorDivideUnsigned */ nullptr,
    /* kModuloUnsigned      */ nullptr,
    /* kRShiftUnsigned      */ nullptr,
    /* kPowerUnsigned       */ nullptr,
};

// Perform the operation indicated by op
class INSTR_CLASS(
    LongBinaryOp,
    (TLongExact, TLongExact),
    Operands<2>,
    DeoptBase) {
 public:
  LongBinaryOp(
      Register* dst,
      BinaryOpKind op,
      Register* left,
      Register* right,
      const FrameState& frame)
      : InstrT(dst, left, right, frame), op_(op) {}

  BinaryOpKind op() const {
    return op_;
  }

  binaryfunc slotMethod() const {
    auto op_kind = static_cast<unsigned long>(op());
    JIT_CHECK(op_kind < kLongBinaryOpSlotMethods.size(), "unsupported binop");
    binaryfunc helper = kLongBinaryOpSlotMethods[op_kind];
    JIT_DCHECK(helper != nullptr, "unsupported slot method");
    return helper;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

 private:
  BinaryOpKind op_;
};

const std::array<binaryfunc, kNumBinaryOpKinds> kFloatBinaryOpSlotMethods = {
    /* kAdd                 */ PyFloat_Type.tp_as_number->nb_add,
    /* kAnd                 */ nullptr,
    /* kFloorDivide         */ PyFloat_Type.tp_as_number->nb_floor_divide,
    /* kLShift              */ nullptr,
    /* kMatrixMultiply      */ nullptr,
    /* kModulo              */ PyFloat_Type.tp_as_number->nb_remainder,
    /* kMultiply            */ PyFloat_Type.tp_as_number->nb_multiply,
    /* kOr                  */ nullptr,
    /* kPower               */ nullptr,
    /* kRShift              */ nullptr,
    /* kSubscript           */ nullptr,
    /* kSubtract            */ PyFloat_Type.tp_as_number->nb_subtract,
    /* kTrueDivide          */ PyFloat_Type.tp_as_number->nb_true_divide,
    /* kXor                 */ nullptr,
    /* kFloorDivideUnsigned */ nullptr,
    /* kModuloUnsigned      */ nullptr,
    /* kRShiftUnsigned      */ nullptr,
    /* kPowerUnsigned       */ nullptr,
};

// Perform the operation indicated by op
class INSTR_CLASS(
    FloatBinaryOp,
    (TFloatExact, TFloatExact),
    Operands<2>,
    DeoptBase) {
 public:
  FloatBinaryOp(
      Register* dst,
      BinaryOpKind op,
      Register* left,
      Register* right,
      const FrameState& frame)
      : InstrT(dst, left, right, frame), op_(op) {}

  BinaryOpKind op() const {
    return op_;
  }

  binaryfunc slotMethod() const {
    auto helper = FloatBinaryOp::slotMethod(op());
    JIT_DCHECK(helper != std::nullopt, "unsupported slot method");
    return helper.value();
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

  static std::optional<binaryfunc> slotMethod(BinaryOpKind op) {
    auto op_kind = static_cast<unsigned long>(op);
    JIT_CHECK(op_kind < kFloatBinaryOpSlotMethods.size(), "unsupported binop");

    binaryfunc func = kFloatBinaryOpSlotMethods[op_kind];
    return func == nullptr ? std::nullopt : std::make_optional(func);
  }

 private:
  BinaryOpKind op_;
};

// Like Compare but has an Int32 output so it can be used to replace
// a Compare + IsTruthy.
class INSTR_CLASS(CompareBool, (kDynamicOperandTypes), Operands<2>, DeoptBase) {
 public:
  CompareBool(
      Register* dst,
      CompareOp op,
      Register* left,
      Register* right,
      const FrameState& frame)
      : InstrT(dst, left, right, frame), op_(op) {}

  CompareOp op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

  OperandType getOperandTypeImpl(std::size_t i) const {
    // Lowering selects the helper from the right operand's static type,
    // so a guard narrowing it is load-bearing even though any container
    // is accepted. Demanding the type it currently has makes widening
    // it fail the demand check in GuardTypeRemoval.
    if (i == 1) {
      Register* container = right();
      return container != nullptr ? container->type() : TObject;
    }
    return TObject;
  }

 private:
  CompareOp op_;
};

class INSTR_CLASS(PrimitiveConvert, (TPrimitive), Operands<1>) {
 public:
  PrimitiveConvert(Register* dst, Register* src, Type type)
      : InstrT(dst, src), type_(type) {}

  Register* src() const {
    return getOperand(0);
  }

  Type type() const {
    return type_;
  }

 private:
  Type type_;
};

#define FOREACH_PRIMITIVE_COMPARE_OP(V) \
  V(LessThan)                           \
  V(LessThanEqual)                      \
  V(Equal)                              \
  V(NotEqual)                           \
  V(GreaterThan)                        \
  V(GreaterThanEqual)                   \
  V(GreaterThanUnsigned)                \
  V(GreaterThanEqualUnsigned)           \
  V(LessThanUnsigned)                   \
  V(LessThanEqualUnsigned)

enum class PrimitiveCompareOp {
#define DEFINE_OP(NAME) k##NAME,
  FOREACH_PRIMITIVE_COMPARE_OP(DEFINE_OP)
#undef DEFINE_OP
};

#define COUNT_OP(NAME) +1
constexpr size_t kNumPrimitiveCompareOps =
    FOREACH_PRIMITIVE_COMPARE_OP(COUNT_OP);
#undef COUNT_OP

std::string_view GetPrimitiveCompareOpName(PrimitiveCompareOp op);
PrimitiveCompareOp ParsePrimitiveCompareOpName(std::string_view name);

// Convert a CompareOp into an equivalent PrimitiveCompareOp, if it exists.
std::optional<PrimitiveCompareOp> toPrimitiveCompareOp(CompareOp op);

class INSTR_CLASS(PrimitiveCompare, (kDynamicOperandTypes), Operands<2>) {
 public:
  PrimitiveCompare(
      Register* dst,
      PrimitiveCompareOp op,
      Register* left,
      Register* right)
      : InstrT(dst, left, right), op_(op) {}

  PrimitiveCompareOp op() const {
    return op_;
  }

  Register* left() const {
    return getOperand(0);
  }

  Register* right() const {
    return getOperand(1);
  }

  OperandType getOperandTypeImpl(std::size_t /* i */) const {
    // `is` gets treated as a PrimtiveCompare and can hold anything
    if (op_ == PrimitiveCompareOp::kEqual ||
        op_ == PrimitiveCompareOp::kNotEqual) {
      return TTop;
    } else {
      return {Constraint::kMatchAllAsPrimitive};
    }
  }

 private:
  PrimitiveCompareOp op_;
};

DEFINE_SIMPLE_INSTR(PrimitiveBoxBool, (TCBool), Operands<1>);

class INSTR_CLASS(
    PrimitiveBox,
    (kDynamicOperandTypes),
    Operands<1>,
    DeoptBase) {
 public:
  PrimitiveBox(
      Register* dst,
      Register* value,
      Type type,
      const FrameState& frame)
      : InstrT(dst, value, frame), type_(type) {
    JIT_CHECK(
        !(type <= TCBool),
        "PrimitiveBox does not support TCBool; use PrimitiveBoxBool instead.");
  }

  Register* value() const {
    return getOperand(0);
  }

  Type type() const {
    return type_;
  }

  OperandType getOperandTypeImpl(std::size_t /* i */) const {
    return type_;
  }

 private:
  Type type_;
};

class INSTR_CLASS(PrimitiveUnbox, (kDynamicOperandTypes), Operands<1>) {
 public:
  PrimitiveUnbox(Register* dst, Register* value, Type type)
      : InstrT(dst, value), type_(type) {}

  Register* value() const {
    return getOperand(0);
  }

  Type type() const {
    return type_;
  }

  OperandType getOperandTypeImpl(std::size_t /* i */) const {
    return type_.asBoxed();
  }

 private:
  Type type_;
};

// Similar to PrimitiveUnbox, but uses PyNumber_AsSsize_t() instead of
// PyLong_AsSize_t() for a different exception and message on overflow.
class INSTR_CLASS(IndexUnbox, (TLong), Operands<1>) {
 public:
  IndexUnbox(Register* dst, Register* value, PyObject* exc = PyExc_IndexError)
      : InstrT(dst, value), exc_(exc) {}

  PyObject* exception() const {
    return exc_;
  }

 private:
  PyObject* exc_;
};

class CondBranchBase : public Instr {
 public:
  CondBranchBase(Opcode opcode, BasicBlock* true_bb, BasicBlock* false_bb)
      : Instr(opcode) {
    setTrueBb(true_bb);
    setFalseBb(false_bb);
  }

  BasicBlock* true_bb() const {
    return true_edge_.to();
  }

  void setTrueBb(BasicBlock* block) {
    true_edge_.setTo(block);
  }

  BasicBlock* false_bb() const {
    return false_edge_.to();
  }

  void setFalseBb(BasicBlock* block) {
    false_edge_.setTo(block);
  }

  std::span<const Edge> edges() const override;

 private:
  Edge true_edge_;
  Edge false_edge_;
};

// Transfer control to `true_bb` if `reg` is nonzero, otherwise `false_bb`.
DEFINE_SIMPLE_INSTR(
    CondBranch,
    (Constraint::kOptObjectOrCIntOrCBool),
    Operands<1>,
    CondBranchBase);

// Branch to `true_bb` if the operand is not the sentinel value that indicates
// an iterator is exhausted, or `false_bb` otherwise.
DEFINE_SIMPLE_INSTR(
    CondBranchIterNotDone,
    (TObject),
    Operands<1>,
    CondBranchBase);

// Branch to `true_bb` if the operand matches the supplied type specification,
// or `false_bb` otherwise.
class INSTR_CLASS(CondBranchCheckType, (TObject), Operands<1>, CondBranchBase) {
 public:
  CondBranchCheckType(
      Register* target,
      const Type& type,
      BasicBlock* true_bb,
      BasicBlock* false_bb)
      : InstrT(target, true_bb, false_bb), type_(type) {}

  const Type& type() const {
    return type_;
  }

 private:
  const Type type_;
};

// Decrement the reference count of `reg`
DEFINE_SIMPLE_INSTR(Decref, (TObject), Operands<1>, CallSiteLiveValuesBase);

// Decrement the reference count of `reg`, if `reg` is not NULL
DEFINE_SIMPLE_INSTR(XDecref, (TOptObject), Operands<1>, CallSiteLiveValuesBase);

// Increment the reference count of `reg`
DEFINE_SIMPLE_INSTR(Incref, (TObject), Operands<1>);

// Increment the refrence count of `reg`, if `reg` is not NULL
DEFINE_SIMPLE_INSTR(XIncref, (TOptObject), Operands<1>);

// Convert a potentially-tagged deferred-RC reference into a materialized one.
DEFINE_SIMPLE_INSTR(MaterializeRef, (TOptObject), Operands<1>);

// batch decrement references
DEFINE_SIMPLE_INSTR(
    BatchDecref,
    (TOptObject),
    Operands<>,
    CallSiteLiveValuesBase);

class DeoptBaseWithNameIdx : public DeoptBase {
 public:
  DeoptBaseWithNameIdx(Opcode op, int name_idx)
      : DeoptBase(op), name_idx_(name_idx) {}

  DeoptBaseWithNameIdx(Opcode op, int name_idx, const FrameState& frame)
      : DeoptBase(op, frame), name_idx_(name_idx) {}

  // Index of the attribute name in the code object's co_names tuple.
  int nameIdx() const {
    return name_idx_;
  }

  // The name object, retrieved from the code object's co_names tuple.
  BorrowedRef<PyUnicodeObject> name() const {
    return PyTuple_GET_ITEM(frameState()->code->co_names, nameIdx());
  }

 private:
  int name_idx_;
};

// Load an attribute from an object. The already_optimized option is for use
// when this instruction is used as part of the slow-path in optimization for an
// initial LoadAttr.
class INSTR_CLASS(LoadAttr, (TObject), Operands<>, DeoptBase) {
 public:
  LoadAttr(
      Register* dst,
      Register* receiver,
      BorrowedRef<PyUnicodeObject> name,
      const FrameState& frame,
      bool already_optimized = false)
      : InstrT(dst, frame), name_(name), already_optimized_(already_optimized) {
    JIT_CHECK(numOperands() == 1, "LoadAttr expects one operand");
    setOperand(0, receiver);
  }

  LoadAttr(
      Register* dst,
      Register* receiver,
      Register* default_value,
      BorrowedRef<PyUnicodeObject> name,
      const FrameState& frame)
      : InstrT(dst, frame), name_(name), already_optimized_(false) {
    JIT_CHECK(numOperands() == 2, "LoadAttr with default expects two operands");
    setOperand(0, receiver);
    setOperand(1, default_value);
  }

  BorrowedRef<PyUnicodeObject> name() const {
    return name_;
  }

  bool alreadyOptimized() const {
    return already_optimized_;
  }

  bool hasDefault() const {
    return numOperands() == 2;
  }

  Register* defaultValue() const {
    JIT_DCHECK(hasDefault(), "LoadAttr does not have a default value");
    return getOperand(1);
  }

 private:
  BorrowedRef<PyUnicodeObject> name_;
  bool already_optimized_;
};

// Set the attribute of an object.
DEFINE_SIMPLE_INSTR(
    StoreAttr,
    (TObject, TObject),
    Operands<2>,
    DeoptBaseWithNameIdx);

// Delete an attribute from an object
DEFINE_SIMPLE_INSTR(DeleteAttr, (TObject), Operands<1>, DeoptBaseWithNameIdx);

// Load an attribute from an object, skipping the instance dictionary but still
// calling descriptors as appropriate (to create bound methods, for example).
// Note the lifetime of failure_fmt_str needs to outlive the JIT function.
class INSTR_CLASS(LoadAttrSpecial, (TObject), Operands<1>, DeoptBase) {
  using IDType = PyObject;

 public:
  LoadAttrSpecial(
      Register* dst,
      Register* receiver,
      IDType* id,
      const char* failure_fmt_str,
      const FrameState& frame)
      : InstrT(dst, receiver, frame),
        id_(id),
        failure_fmt_str_(failure_fmt_str) {}

  IDType* id() const {
    return id_;
  }

  const char* failureFmtStr() const {
    return failure_fmt_str_;
  }

 private:
  IDType* id_;
  const char* failure_fmt_str_;
};

// Format and raise an error after failing to get an iterator for 'async with'.
class INSTR_CLASS(RaiseAwaitableError, (TType), Operands<1>, DeoptBase) {
 public:
  RaiseAwaitableError(Register* type, bool is_aenter, const FrameState& frame)
      : InstrT{type, frame}, is_aenter_{is_aenter} {}

  bool isAEnter() const {
    return is_aenter_;
  }

 private:
  bool is_aenter_;
};

// Load a type object guard from a cache specialized for loading attributes from
// type receivers.
class INSTR_CLASS(LoadTypeAttrCacheEntryType, (), Operands<0>) {
 public:
  LoadTypeAttrCacheEntryType(Register* dst, int cache_id)
      : InstrT{dst}, cache_id_{cache_id} {}

  int cacheId() const {
    return cache_id_;
  }

 private:
  int cache_id_;
};

// Load a value from a cache specialized for loading attributes from type
// receivers.
class INSTR_CLASS(LoadTypeAttrCacheEntryValue, (), Operands<0>) {
 public:
  LoadTypeAttrCacheEntryValue(Register* dst, int cache_id)
      : InstrT{dst}, cache_id_{cache_id} {}

  int cacheId() const {
    return cache_id_;
  }

 private:
  int cache_id_;
};

// Perform a full attribute lookup. Fill the cache if the receiver is a type
// object.
class INSTR_CLASS(FillTypeAttrCache, (TType), Operands<1>, DeoptBase) {
 public:
  FillTypeAttrCache(
      Register* dst,
      Register* receiver,
      BorrowedRef<PyUnicodeObject> name,
      int cache_id,
      const FrameState& frame)
      : InstrT(dst, receiver, frame), name_(name), cache_id_(cache_id) {}
  FillTypeAttrCache(
      Register* dst,
      Register* receiver,
      BorrowedRef<PyUnicodeObject> name,
      int cache_id,
      std::unique_ptr<FrameState> frame)
      : InstrT(dst, receiver), name_(name), cache_id_(cache_id) {
    setFrameState(std::move(frame));
  }

  // The object we're loading the attribute from
  Register* receiver() const {
    return reg();
  }

  int cacheId() const {
    return cache_id_;
  }

  BorrowedRef<PyUnicodeObject> name() const {
    return name_;
  }

 private:
  BorrowedRef<PyUnicodeObject> name_;
  int cache_id_;
};

class LoadMethodBase : public DeoptBaseWithNameIdx {
 protected:
  LoadMethodBase(Opcode op, int name_idx, const FrameState& frame)
      : DeoptBaseWithNameIdx(op, name_idx, frame) {}

 public:
  // The object we're loading the attribute from
  Register* receiver() const {
    return getOperand(0);
  }
};

// Like LoadAttr, but when we know that we're loading an attribute that will be
// used for a method call.
DEFINE_SIMPLE_INSTR(LoadMethod, (TObject), Operands<1>, LoadMethodBase);

// Like LoadMethod, but specialized for loading an attribute from a module.
class INSTR_CLASS(LoadModuleAttrCached, (TObject), Operands<1>, DeoptBase) {
 public:
  LoadModuleAttrCached(
      Register* dst,
      Register* receiver,
      BorrowedRef<PyUnicodeObject> name,
      const FrameState& frame)
      : InstrT(dst, receiver, frame), name_(name) {}

  LoadModuleAttrCached(
      Register* dst,
      Register* receiver,
      BorrowedRef<PyUnicodeObject> name,
      std::unique_ptr<FrameState> frame)
      : InstrT(dst, receiver), name_(name) {
    setFrameState(std::move(frame));
  }

  BorrowedRef<PyUnicodeObject> name() const {
    return name_;
  }

 private:
  BorrowedRef<PyUnicodeObject> name_;
};

// Like LoadMethod, but specialized for loading a method from a module
DEFINE_SIMPLE_INSTR(
    LoadModuleMethodCached,
    (TObject),
    Operands<1>,
    LoadMethodBase);

// Return true if the instruction is an instance of LoadMethodBase.
bool isLoadMethodBase(const Instr& instr);

// Return true if the given register holds the callable loaded by a subclass of
// LoadMethodBase or by LoadMethodSuper, or by a Phi joining the callables
// loaded by a FillTypeMethodCache and a LoadTypeMethodCacheEntryValue.  Only
// the primary output of those instructions holds the callable.
bool isAnyLoadMethod(const Register& reg);

class LoadSuperBase : public DeoptBaseWithNameIdx {
 protected:
  LoadSuperBase(Opcode op, int name_idx, bool no_args_in_super_call)
      : DeoptBaseWithNameIdx(op, name_idx),
        no_args_in_super_call_(no_args_in_super_call) {}

  LoadSuperBase(
      Opcode op,
      int name_idx,
      bool no_args_in_super_call,
      const FrameState& frame)
      : DeoptBaseWithNameIdx(op, name_idx, frame),
        no_args_in_super_call_(no_args_in_super_call) {}

 public:
  // Global 'super' value
  Register* globalSuper() const {
    return getOperand(0);
  }

  // See comment for 'receiver'
  Register* type() const {
    return getOperand(1);
  }

  // The object that determines mro to be searched.
  // Search will be started from the class right after the 'type'
  Register* receiver() const {
    return getOperand(2);
  }

  bool noArgsInSuperCall() const {
    return no_args_in_super_call_;
  }

 private:
  bool no_args_in_super_call_;
};

DEFINE_SIMPLE_INSTR(
    LoadMethodSuper,
    (TObject, TType, TObject),
    Operands<3>,
    LoadSuperBase);
DEFINE_SIMPLE_INSTR(
    LoadAttrSuper,
    (TObject, TType, TObject),
    Operands<3>,
    LoadSuperBase);

// Perform a full method lookup. Fill the cache if the receiver does not match
// the type cached
class INSTR_CLASS(
    FillTypeMethodCache,
    (TType),
    Operands<1>,
    DeoptBaseWithNameIdx) {
 public:
  FillTypeMethodCache(
      Register* dst,
      Register* receiver,
      int name_idx,
      int cache_id,
      const FrameState& frame)
      : InstrT(dst, receiver, name_idx, frame), cache_id_(cache_id) {}
  FillTypeMethodCache(
      Register* dst,
      Register* receiver,
      int name_idx,
      int cache_id,
      std::unique_ptr<FrameState> frame)
      : InstrT(dst, receiver, name_idx), cache_id_(cache_id) {
    setFrameState(std::move(frame));
  }

  // The object we're loading the method from
  Register* receiver() const {
    return reg();
  }

  int cacheId() const {
    return cache_id_;
  }

 private:
  int cache_id_;
};

// Load the type from a cache specialized for loading methods from type
// receivers
class INSTR_CLASS(LoadTypeMethodCacheEntryType, (), Operands<0>) {
 public:
  LoadTypeMethodCacheEntryType(Register* dst, int cache_id)
      : InstrT(dst), cache_id_(cache_id) {}

  int cacheId() const {
    return cache_id_;
  }

 private:
  int cache_id_;
};

// Load the value from a cache specialized for loading methods from type
// receivers
class INSTR_CLASS(LoadTypeMethodCacheEntryValue, (TType), Operands<1>) {
 public:
  LoadTypeMethodCacheEntryValue(Register* dst, int cache_id, Register* receiver)
      : InstrT(dst, receiver), cache_id_(cache_id) {}

  int cacheId() const {
    return cache_id_;
  }

  // The type object we're loading the method from
  Register* receiver() const {
    return reg();
  }

 private:
  int cache_id_;
};
// Load the current PyFunctionObject* into a Register. Must not appear after
// any non-LoadArg instructions.
DEFINE_SIMPLE_INSTR(LoadCurrentFunc, (), Operands<0>);

// Load the current interpreter frame pointer from thread state. Must appear
// in the prologue section alongside LoadArg/LoadCurrentFunc.
DEFINE_SIMPLE_INSTR(LoadFrame, (), Operands<0>);

// Mark a generator's frame as finished.  Emitted for generators only,
// immediately before each Return.
//
// CPython releases a generator's locals from gen_clear_frame(), after
// gi_frame_state has been set, so a __del__ running during teardown always
// observes a closed generator.  The JIT drops each local at its last use,
// which for an unused local is the top of the body, so without this the
// destructor would see the generator as still executing.  UseObj markers
// emitted after this hold the locals live until here, putting their Decrefs
// after the store.
DEFINE_SIMPLE_INSTR(EndGeneratorFrame, (), Operands<0>);

// Load the value from the cell in operand
DEFINE_SIMPLE_INSTR(LoadCellItem, (TOptObject), Operands<1>);

// Load the value from the cell in src, stealing the reference to it. This is
// used only as the precursor to SetCellItem, so that we can decref the old item
// in the cell that the cell is about to lose its reference to.
DEFINE_SIMPLE_INSTR(StealCellItem, (TObject), Operands<1>);

// Atomically swap the cell value, returning the old value. Used in FT-Python
// for thread-safe STORE_DEREF. Takes cell as operand 0 and new value as
// operand 1. Returns the old value (owned reference for decref).
DEFINE_SIMPLE_INSTR(SwapCellItem, (TObject, TOptObject), Operands<2>);

// Store a value to the cell in dst. The `old` arg is unused but exists in order
// to ensure that the previous cell contents are not decref-ed until after the
// new cell contents are in place.
// Takes a cell as operand 0
// Takes a src as operand 1
// Takes in anything as operand 2
DEFINE_SIMPLE_INSTR(
    SetCellItem,
    (TObject, TOptObject, TOptObject),
    Operands<3>);

// Store the current values of the frame's locals and cells into the frame, for
// a following call to a builtin that reads the frame's namespace, such as
// exec() or eval() without explicit globals and locals. Null operands mark dead
// slots. The frame holds new references to the values until they're released
// by a ClearFrameLocals, a deopt, or the frame exiting.
class INSTR_CLASS(MaterializeFrameLocals, (TOptObject), Operands<>) {
 public:
  explicit MaterializeFrameLocals(const std::vector<Register*>& locals) {
    JIT_CHECK(
        locals.size() == numOperands(),
        "Expected {} locals, got {}",
        numOperands(),
        locals.size());
    size_t i = 0;
    for (Register* local : locals) {
      setOperand(i++, local);
    }
  }
};

// Release the values stored into the frame by a MaterializeFrameLocals, along
// with any locals dict created from them.
class INSTR_CLASS(ClearFrameLocals, (), Operands<0>) {
 public:
  explicit ClearFrameLocals(std::size_t num_locals) : num_locals_{num_locals} {}

  std::size_t numLocals() const {
    return num_locals_;
  }

 private:
  std::size_t num_locals_;
};

class INSTR_CLASS(InitFrameCellVars, (TObject), Operands<1>) {
 public:
  using InstrT::InstrT;
  InitFrameCellVars(Register* func, int cells) : InstrT(func), cells_(cells) {}

  Register* func() const {
    return getOperand(0);
  }

  int numCellVars() const {
    return cells_;
  }

  BeginInlinedFunction* parent() const {
    return parent_;
  }

  void setParent(BeginInlinedFunction* parent) {
    parent_ = parent;
  }

 private:
  BeginInlinedFunction* parent_{};
  int cells_;
};

// Load a constant value (given as a Type) into a register.
class INSTR_CLASS(LoadConst, (), Operands<0>) {
 public:
  LoadConst(Register* dst, Type type) : InstrT(dst), type_(type) {
    JIT_DCHECK(
        type.isSingleValue(), "Given Type must represent a single value");
  }

  Type type() const {
    return type_;
  }

 private:
  Type type_;
};

class INSTR_CLASS(LoadFunctionIndirect, (), Operands<0>, DeoptBase) {
 public:
  LoadFunctionIndirect(
      PyObject** funcptr,
      PyObject* descr,
      Register* dst,
      const FrameState& frame)
      : InstrT(dst, frame), funcptr_(funcptr), descr_(descr) {}

  PyObject** funcptr() const {
    return funcptr_;
  }
  PyObject* descr() const {
    return descr_;
  }

 private:
  PyObject** funcptr_;
  PyObject* descr_;
};

// Load a global.
//
// The name is specified by the name_idx in the co_names tuple of the code
// object.
class INSTR_CLASS(LoadGlobalCached, (), Operands<0>) {
 public:
  LoadGlobalCached(
      Register* dst,
      BorrowedRef<PyCodeObject> code,
      BorrowedRef<PyDictObject> builtins,
      BorrowedRef<PyDictObject> globals,
      int name_idx,
      PyObject** cache)
      : InstrT(dst),
        code_(code),
        builtins_(builtins),
        globals_(globals),
        name_idx_(name_idx),
        cache_(cache) {}

  BorrowedRef<PyCodeObject> code() const {
    return code_;
  }

  BorrowedRef<PyDictObject> builtins() const {
    return builtins_;
  }

  BorrowedRef<PyDictObject> globals() const {
    return globals_;
  }

  PyObject** cache() const {
    return cache_;
  }

  int nameIdx() const {
    return name_idx_;
  }

 private:
  BorrowedRef<PyCodeObject> code_;
  BorrowedRef<PyDictObject> builtins_;
  BorrowedRef<PyDictObject> globals_;
  int name_idx_;
  PyObject** cache_;
};

DEFINE_SIMPLE_INSTR(LoadGlobal, (), Operands<0>, DeoptBaseWithNameIdx);

// Return a copy of the input with a refined Type. The output Type is the
// intersection of the given Type and the input's Type.
class INSTR_CLASS(RefineType, (TTop), Operands<1>) {
 public:
  RefineType(Register* dst, Type type, Register* src)
      : InstrT(dst, src), type_(type) {}

  Type type() const {
    return type_;
  }

 private:
  Type type_;
};

//  Return from the function
class INSTR_CLASS(Return, (kDynamicOperandTypes), Operands<1>) {
 public:
  explicit Return(Register* val) : InstrT(val), type_(TObject) {}
  Return(Register* val, Type type) : InstrT(val), type_(type) {}

  Type type() const {
    return type_;
  }

  OperandType getOperandTypeImpl(std::size_t /* i */) const {
    return type_;
  }

 private:
  Type type_;
};

// Should be generated whenever an optimization removes the usage of a register
// but still relies on that register being of a certain type
// (see simplifyIsTruthy)
//
// Ensures that we don't accidentally remove a type check (such as in GuardType)
// despite a register not having any explicit users
class INSTR_CLASS(UseType, (kDynamicOperandTypes), Operands<1>) {
 public:
  UseType(Register* val, Type type) : InstrT(val), type_(type) {}

  Type type() const {
    return type_;
  }

  OperandType getOperandTypeImpl(std::size_t /* i */) const {
    return type_;
  }

 private:
  Type type_;
};

// Keep an object alive; use this to prevent the refcount insertion pass from
// inserting a decref prematurely (e.g in between a load/store from an array).
DEFINE_SIMPLE_INSTR(UseObj, (TTop), Operands<1>);

// Assign one register to another
DEFINE_SIMPLE_INSTR(Assign, (TTop), Operands<1>);

// Return the same object with the deferred-RC tag applied when needed.
DEFINE_SIMPLE_INSTR(TagIfDeferred, (TObject), Operands<1>);

// Assign one register to another with a new type (unchecked!)
class INSTR_CLASS(BitCast, (TTop), Operands<1>) {
 public:
  BitCast(Register* dst, Register* src, Type type)
      : InstrT(dst, src), type_(type) {}

  Type type() const {
    return type_;
  }

 private:
  Type type_;
};

// Load the value of an argument to the current function. Reads from implicit
// state set up by the function prologue and must not appear after any
// non-LoadArg instruction.
class INSTR_CLASS(LoadArg, (), Operands<0>) {
 public:
  LoadArg(Register* dst, uint32_t arg_idx)
      : InstrT(dst), arg_idx_(arg_idx), type_(TObject) {}

  LoadArg(Register* dst, uint32_t arg_idx, Type type)
      : InstrT(dst), arg_idx_(arg_idx), type_(type) {}

  uint32_t argIdx() const {
    return arg_idx_;
  }

  Type type() const {
    return type_;
  }

 private:
  uint32_t arg_idx_;
  Type type_;
};

// Allocate an empty list object
class INSTR_CLASS(MakeList, (), Operands<0>, DeoptBase) {
 public:
  MakeList(Register* dst, size_t nvalues, const FrameState& frame)
      : InstrT(dst, frame), nvalues_(nvalues) {}

  size_t nvalues() const {
    return nvalues_;
  }

 private:
  size_t nvalues_;
};

// Allocate an empty tuple object
class INSTR_CLASS(MakeTuple, (), Operands<0>, DeoptBase) {
 public:
  MakeTuple(Register* dst, size_t nvalues, const FrameState& frame)
      : InstrT(dst, frame), nvalues_(nvalues) {}

  size_t nvalues() const {
    return nvalues_;
  }

 private:
  size_t nvalues_;
};

// Fill an already-allocated list's ob_item array.
// Operand 0 is the list; operands 1..N are the values to store.
class INSTR_CLASS(InitListElements, (TObject), Operands<>) {
 public:
  InitListElements() : InstrT() {}

  Register* list() const {
    return getOperand(0);
  }

  size_t nvalues() const {
    return numOperands() - 1;
  }
};

// Fill an already-allocated tuple's ob_item array.
// Operand 0 is the tuple; operands 1..N are the values to store.
class INSTR_CLASS(InitTupleElements, (TObject), Operands<>) {
 public:
  InitTupleElements() : InstrT() {}

  Register* tuple() const {
    return getOperand(0);
  }

  size_t nvalues() const {
    return numOperands() - 1;
  }
};

// Initialize a tuple from a list
DEFINE_SIMPLE_INSTR(MakeTupleFromList, (TList), Operands<1>, DeoptBase);

// Load an element from a tuple at a known index, with no bounds checking.
class INSTR_CLASS(LoadTupleItem, (TTuple), Operands<1>) {
 public:
  LoadTupleItem(Register* dst, Register* tuple, size_t idx)
      : InstrT(dst, tuple), idx_(idx) {}

  Register* tuple() const {
    return getOperand(0);
  }

  size_t idx() const {
    return idx_;
  }

 private:
  size_t idx_;
};

// Load an element from an array at a known index and offset, with no bounds
// checking. Equivalent to ((type*)(((char*)ob_item)+offset))[idx]
class INSTR_CLASS(
    LoadArrayItem,
    (Constraint::kTupleExactOrCPtr, TCInt, TOptObject),
    Operands<3>) {
 public:
  LoadArrayItem(
      Register* dst,
      Register* ob_item,
      Register* idx,
      // This operand is never actually used, but it's an input for this because
      // we need to keep a reference to the container alive. The refcount
      // insertion pass handles this for us if the container is an input for
      // this instruction.
      Register* array_unused,
      intptr_t offset,
      Type type,
      bool borrowed = true)
      : InstrT(dst, ob_item, idx, array_unused),
        offset_(offset),
        type_(type),
        borrowed_(borrowed) {}

  Register* ob_item() const {
    return getOperand(0);
  }

  Register* idx() const {
    return getOperand(1);
  }

  Register* seq() const {
    return getOperand(2);
  }

  intptr_t offset() const {
    return offset_;
  }

  Type type() const {
    return type_;
  }

  bool borrowed() const {
    return borrowed_;
  }

 private:
  intptr_t offset_;
  Type type_;
  bool borrowed_;
};

// Load an item from dict->ma_values[item_idx]. Users must ensure that the
// given dict has a split table and that item_idx is the result of
// _PyDictKeys_GetSplitIndex(dict->ma_keys).
class INSTR_CLASS(LoadSplitDictItem, (TDict), Operands<1>) {
 public:
  LoadSplitDictItem(Register* dst, Register* dict, Py_ssize_t item_idx)
      : InstrT{dst, dict}, item_idx_{item_idx} {}

  Py_ssize_t itemIdx() const {
    return item_idx_;
  }

 private:
  Py_ssize_t item_idx_{0};
};

class INSTR_CLASS(LoadFieldAddress, (TOptObject, TCInt64), Operands<2>) {
 public:
  LoadFieldAddress(Register* dst, Register* object, Register* offset)
      : InstrT(dst, object, offset) {}

  Register* object() const {
    return getOperand(0);
  }

  Register* offset() const {
    return getOperand(1);
  }
};

// Store an element to an array at a known index, with no bounds checking.
class INSTR_CLASS(StoreArrayItem, (TCPtr, TCInt, TTop, TObject), Operands<4>) {
 public:
  StoreArrayItem(
      Register* ob_item,
      Register* idx,
      Register* value,
      // This operand is never actually used, but it's an input for this because
      // we need to keep a reference to the container alive. The refcount
      // insertion pass handles this for us if the container is an input for
      // this instruction.
      Register* container_unused,
      Type type)
      : InstrT(ob_item, idx, value, container_unused), type_(type) {}

  Register* ob_item() const {
    return getOperand(0);
  }

  Register* idx() const {
    return getOperand(1);
  }

  Register* value() const {
    return getOperand(2);
  }

  Type type() const {
    return type_;
  }

 private:
  Type type_;
};

// Check whether the given index lies within the array boundary.
// Returns the actual index between [0, len(array)) into the array (in case it's
// negative). Returns -1 if the given index is not within bounds.
// Takes an array as operand 0
// Takes an idx as operand 1
DEFINE_SIMPLE_INSTR(
    CheckSequenceBounds,
    (TObject, TCInt),
    Operands<2>,
    DeoptBase);

// Create a cell holding given value and place the cell in dst.
// Calls PyCell_New, so it implicitly increfs the value placed in the cell.
DEFINE_SIMPLE_INSTR(MakeCell, (TOptObject), Operands<1>, DeoptBase);

// Allocate an empty dict with the given capacity, or the default capacity if 0
// is given.
class INSTR_CLASS(MakeDict, (), Operands<0>, DeoptBase) {
 public:
  MakeDict(Register* dst, size_t capacity, const FrameState& frame)
      : InstrT(dst, frame), capacity_(capacity) {}

  size_t getCapacity() const {
    return capacity_;
  }

 private:
  size_t capacity_;
};

// Allocate an empty checked dict with the given capacity, or the default
// capacity if 0 is given.
class INSTR_CLASS(MakeCheckedDict, (), Operands<0>, DeoptBase) {
 public:
  MakeCheckedDict(
      Register* dst,
      size_t capacity,
      Type dict_type,
      const FrameState& frame)
      : InstrT(dst, frame), capacity_(capacity), type_(dict_type) {}

  size_t getCapacity() const {
    return capacity_;
  }

  Type type() const {
    return type_;
  }

 private:
  size_t capacity_;
  Type type_;
};

// Allocate and fill a CheckedList object with the given operands
class INSTR_CLASS(MakeCheckedList, (), Operands<0>, DeoptBase) {
 public:
  MakeCheckedList(
      Register* dst,
      size_t nvalues,
      Type list_type,
      const FrameState& frame)
      : InstrT(dst, frame), nvalues_(nvalues), type_(list_type) {}

  size_t nvalues() const {
    return nvalues_;
  }

  Type type() const {
    return type_;
  }

 private:
  size_t nvalues_;
  Type type_;
};

// Merge two maps by (ultimately) calling PyDict_Update
DEFINE_SIMPLE_INSTR(DictUpdate, (TDict, TObject), Operands<2>, DeoptBase);

// Merge two maps by (ultimately) calling _PyDict_MergeEx
DEFINE_SIMPLE_INSTR(
    DictMerge,
    (TDict, TObject, TObject),
    Operands<3>,
    DeoptBase);

// Allocate an empty set
DEFINE_SIMPLE_INSTR(MakeSet, (), Operands<0>, DeoptBase);

// merge two sets by calling _PySet_Update
DEFINE_SIMPLE_INSTR(MergeSetUnpack, (TSet, TObject), Operands<2>, DeoptBase);

// the main step in MATCH_CLASS opcode, where match_class() is called
// takes subject as operand 0
// takes type as operand 1
// takes nargs as operand 2
// takes kwargs as operand 3
DEFINE_SIMPLE_INSTR(
    MatchClass,
    (TObject, TObject, TCUInt64, TObject),
    Operands<4>);

// Takes a dict as operand 0
// Takes a key as operand 1
// Takes a value as operand 2
DEFINE_SIMPLE_INSTR(
    SetDictItem,
    (Constraint::kDictOrChkDict, TObject, TOptObject),
    Operands<3>,
    DeoptBase);

// Takes a set as operand 0
// Takes a key as operand 1
DEFINE_SIMPLE_INSTR(SetSetItem, (TSet, TObject), Operands<2>, DeoptBase);

// Takes a set as operand 0
// Takes an iterable as operand 1
DEFINE_SIMPLE_INSTR(SetUpdate, (TSet, TObject), Operands<2>, DeoptBase);

// Load the size of a PyVarObject as a CInt64.
DEFINE_SIMPLE_INSTR(LoadVarObjectSize, (TOptObject), Operands<1>);

// Stores into an index
//
// Places NULL in dst if an error occurred or a non-NULL value otherwise
DEFINE_SIMPLE_INSTR(
    StoreSubscr,
    (TObject, TObject, TOptObject),
    Operands<3>,
    DeoptBase);

class INSTR_CLASS(DictSubscr, (TDictExact, TObject), Operands<2>, DeoptBase) {
 public:
  DictSubscr(
      Register* dst,
      Register* left,
      Register* right,
      const FrameState& frame)
      : InstrT(dst, left, right, frame) {}
};

// FT-only specialized list subscript. This is the free-threaded counterpart
// to the GIL-build `LoadArrayItem` fast path, but returns an owned reference.
class INSTR_CLASS(
    ListSubscr,
    (TListExact, TLongExact),
    Operands<2>,
    DeoptBase) {
 public:
  ListSubscr(
      Register* dst,
      Register* left,
      Register* right,
      const FrameState& frame)
      : InstrT(dst, left, right, frame) {}
};

// Return a new iterator for the object, or return it if it's an iterator
class INSTR_CLASS(GetIter, (TObject), Operands<1>, DeoptBase) {
 public:
  GetIter(Register* dst, Register* iterable, const FrameState& frame)
      : InstrT(dst, iterable, frame) {}

  Register* iterable() const {
    return getOperand(0);
  }
};

DEFINE_SIMPLE_INSTR(GetAIter, (TObject), Operands<1>, DeoptBase);
DEFINE_SIMPLE_INSTR(GetANext, (TObject), Operands<1>, DeoptBase);

// Get the length of an object by calling __len__.
DEFINE_SIMPLE_INSTR(GetLength, (TObject), Operands<1>, DeoptBase);

// Invoke next() on the iterator.
//
// The output is one of three values:
//
//   1. A sentinel value that indicates the iterator is exhausted.
//   2. NULL to indicate an error has occurred.
//   3. Any other value is the output of the iterator.
class INSTR_CLASS(InvokeIterNext, (TObject), Operands<1>, DeoptBase) {
 public:
  InvokeIterNext(Register* dst, Register* iter, const FrameState& frame)
      : InstrT(dst, iter, frame) {}

  Register* iterator() const {
    return getOperand(0);
  }
};

// Returns a non-zero value if we need to release the GIL or run pending calls
// (e.g. signal handlers).  Returns 0 otherwise. This is intended to be
// followed immediately by a CondBranch.
DEFINE_SIMPLE_INSTR(LoadEvalBreaker, (), Operands<0>);

// Address of the counter shared by this compiled generation.
DEFINE_SIMPLE_INSTR(LoadRecompileCounterAddr, (), Operands<0>);

// Called when reaching a quiescent state for free-threading QSBR.
DEFINE_SIMPLE_INSTR(AtQuiescentState, (), Operands<0>);

// Let other threads run, run signal handlers, etc.
DEFINE_SIMPLE_INSTR(RunPeriodicTasks, (), Operands<0>, DeoptBase);

class INSTR_CLASS(Snapshot, (), Operands<0>) {
 public:
  explicit Snapshot(const FrameState& frame_state) : InstrT() {
    setFrameState(frame_state);
  }
  Snapshot() : InstrT() {}

  // Make sure we call InstrT's copy constructor and not InstrT's Args
  // constructor
  Snapshot(const Snapshot& other) : InstrT(static_cast<const InstrT&>(other)) {
    if (FrameState* copy_fs = other.frameState()) {
      setFrameState(std::make_unique<FrameState>(*copy_fs));
    }
  }

  // Set/get the metadata needed to reconstruct the state of the interpreter
  // after this instruction executes.
  void setFrameState(std::unique_ptr<FrameState> state) {
    frame_state_ = std::move(state);
  }

  void setFrameState(const FrameState& state) {
    frame_state_ = std::make_unique<FrameState>(state);
  }

  FrameState* frameState() const {
    return frame_state_.get();
  }

  bool visitUses(const std::function<bool(Register*&)>& func) override {
    if (auto fs = frameState()) {
      return fs->visitUses(func);
    }
    return true;
  }

 private:
  std::unique_ptr<FrameState> frame_state_{nullptr};
};

// Used to indicate a control flow path that is statically known to be
// unreachable. Executing an Unreachable at runtime can only happen due
// to bugs in the compiler.
DEFINE_SIMPLE_INSTR(Unreachable, (), Operands<0>);

// Always deopt.
DEFINE_SIMPLE_INSTR(Deopt, (), Operands<0>, DeoptBase);

// A DeoptPatchpoint reserves space in the instruction stream that may be
// overwritten at runtime with a Deopt instruction.
//
// These are typically used by optimizations that want to invalidate compiled
// code at runtime when an invariant that the code depends on is violated.
//
// See the comment in Jit/code_patcher.h for a description of how to use
// these.
class INSTR_CLASS(DeoptPatchpoint, (), Operands<0>, DeoptBase) {
 public:
  explicit DeoptPatchpoint(JumpPatcher* patcher)
      : InstrT(), patcher_(patcher) {}

  JumpPatcher* patcher() const {
    return patcher_;
  }

 private:
  JumpPatcher* patcher_;
};

// A guard verifies that the operand is nonzero. When it's not, control is
// transferred to the interpreter at the point specified by the attached
// FrameState.
DEFINE_SIMPLE_INSTR(
    Guard,
    (Constraint::kOptObjectOrCIntOrCBool),
    Operands<1>,
    DeoptBase);

// A guard that verifies that its src is the same object as the target, or
// deopts if not. Guards emitted from profile feedback additionally record
// the profile entry that produced them: guard frame states are rebound to
// dominating snapshots by later passes, so if the guard deopts, the recorded
// cause identifies the stale profile entry to drop.
class INSTR_CLASS(GuardIs, (TOptObject), Operands<1>, DeoptBase) {
 public:
  GuardIs(Register* dst, PyObject* target, Register* src)
      : InstrT(dst, src), target_(target) {}

  PyObject* target() const {
    return target_;
  }

  std::optional<BCIndex> profileCause() const {
    return profile_cause_;
  }
  void setProfileCause(BCIndex cause) {
    profile_cause_ = cause;
  }

 private:
  PyObject* target_;
  std::optional<BCIndex> profile_cause_;
};

// Return a copy of the input with a refined Type. The output Type is the
// intersection of the source's type with the target Type. Records the
// profile cause as GuardIs does when emitted from profile feedback.
class INSTR_CLASS(GuardType, (TObject), Operands<1>, DeoptBase) {
 public:
  GuardType(Register* dst, Type target, Register* src)
      : InstrT(dst, src), target_(target) {}

  GuardType(Register* dst, Type target, Register* src, const FrameState& fs)
      : InstrT(dst, src, fs), target_(target) {}

  Type target() const {
    return target_;
  }

  std::optional<BCIndex> profileCause() const {
    return profile_cause_;
  }
  void setProfileCause(BCIndex cause) {
    profile_cause_ = cause;
  }

 private:
  Type target_;
  std::optional<BCIndex> profile_cause_;
};

using ProfiledTypes = std::vector<std::vector<Type>>;

// Stores all profiled types for a set of operands at a bytecode location.
//
// The top-level vector represents the different profiles seen (sorted by
// frequency), and each inner vector represents the type of each operand for
// that profile.
// Used informatively - has no output and does not compile down to LIR.
class INSTR_CLASS(HintType, (TObject), Operands<>) {
 public:
  HintType(ProfiledTypes op_types, const std::vector<Register*>& args)
      : InstrT(), types_(op_types) {
    size_t i = 0;
    for (Register* arg : args) {
      setOperand(i++, arg);
    }
  }

  ProfiledTypes seenTypes() const {
    return types_;
  }

 private:
  ProfiledTypes types_;
};

// Records that a profile payload was used to specialize the code at
// the given inline-cache location. Has no runtime effect and no output;
// codegen re-sends the payload to the new compilation's
// ProfileCollector so the profile survives repeated recompiles, even
// for sites whose caches were specialized away.
class INSTR_CLASS(ProfileUseTypes, (), Operands<0>) {
 public:
  ProfileUseTypes(ProfileLocation location, ProfileEntry entry)
      : InstrT(), location_(std::move(location)), entry_(std::move(entry)) {}

  const ProfileLocation& location() const {
    return location_;
  }

  const ProfileEntry& entry() const {
    return entry_;
  }

 private:
  ProfileLocation location_;
  ProfileEntry entry_;
};

// Check if a LongExact is compact (has at most one 30-bit digit).
DEFINE_SIMPLE_INSTR(IsCompactLong, (TLongExact | TCInt64), Operands<1>);

// Output 1, 0, if `value` is truthy or not truthy.
DEFINE_SIMPLE_INSTR(IsTruthy, (TObject), Operands<1>, DeoptBase);

// Coerce `value` to a bool object via a ToBoolCache inline cache, which
// profiles the operand type for recompilation. Unlike IsTruthy, whose
// output is a C bool, this returns Py_True/Py_False.
class INSTR_CLASS(ToBool, (TObject), Operands<1>, DeoptBase) {
 public:
  ToBool(Register* dst, Register* operand, const FrameState& frame)
      : InstrT(dst, operand, frame) {}

  Register* operand() const {
    return getOperand(0);
  }
};

DEFINE_SIMPLE_INSTR(IsInstance, (TObject, TType), Operands<2>, DeoptBase);

class INSTR_CLASS(ImportFrom, (TObject), Operands<1>, DeoptBaseWithNameIdx) {
 public:
  ImportFrom(
      Register* dst,
      Register* module,
      int name_idx,
      const FrameState& frame)
      : InstrT(dst, module, name_idx, frame) {}

  Register* module() const {
    return getOperand(0);
  }
};

class INSTR_CLASS(
    EagerImportName,
    (TObject, TLong),
    Operands<2>,
    DeoptBaseWithNameIdx) {
 public:
  EagerImportName(
      Register* dst,
      int name_idx,
      Register* fromlist,
      Register* level,
      const FrameState& frame)
      : InstrT(dst, fromlist, level, name_idx, frame) {}

  Register* getFromList() const {
    return getOperand(0);
  }

  Register* getLevel() const {
    return getOperand(1);
  }
};

class INSTR_CLASS(
    ImportName,
    (TObject, TLong),
    Operands<2>,
    DeoptBaseWithNameIdx) {
 public:
  ImportName(
      Register* dst,
      int name_idx,
      Register* fromlist,
      Register* level,
      const FrameState& frame)
      : InstrT(dst, fromlist, level, name_idx, frame) {}

  Register* getFromList() const {
    return getOperand(0);
  }

  Register* getLevel() const {
    return getOperand(1);
  }
};

DEFINE_SIMPLE_INSTR(Raise, (), Operands<0>, DeoptBase);
DEFINE_SIMPLE_INSTR(RaiseUnhandled, (), Operands<0>, DeoptBase);

// Set an error by calling PyErr_Format() and then raising. This is typically
// used when a runtime assertion implemented as part of a Python opcode is hit.
class INSTR_CLASS(RaiseStatic, (TObject), Operands<>, DeoptBase) {
 public:
  RaiseStatic(PyObject* exc_type, const char* fmt, const FrameState& frame)
      : InstrT(frame), fmt_(fmt), exc_type_(exc_type) {
    JIT_CHECK(PyExceptionClass_Check(exc_type), "Expecting exception type");
  }

  const char* fmt() const {
    return fmt_;
  }

  PyObject* excType() const {
    return exc_type_;
  }

 private:
  const char* fmt_;
  PyObject* exc_type_;
};

DEFINE_SIMPLE_INSTR(SetCurrentAwaiter, (TOptObject), Operands<1>);

class INSTR_CLASS(YieldValue, (TObject), Operands<1>, DeoptBase) {
 public:
  YieldValue(Register* dst, Register* value, const FrameState& frame)
      : InstrT(dst, value, frame) {}
  Register* reg() const {
    return getOperand(0);
  }
  Register* yieldFromIter() const {
    return yieldFromIter_;
  }
  void setYieldFromIter(Register* iter) {
    yieldFromIter_ = iter;
  }
  bool isYieldFrom() const {
    return yieldFromIter_ != nullptr;
  }

  bool visitUses(const std::function<bool(Register*&)>& func) override {
    if (!DeoptBase::visitUses(func)) {
      return false;
    }
    if (yieldFromIter_ != nullptr) {
      if (!func(yieldFromIter_)) {
        return false;
      }
    }
    return true;
  }

 private:
  Register* yieldFromIter_{nullptr};
};

// InitialYield causes a generator function to suspend and return a new
// 'PyGenObject' object holding its state. This should only appear in generator
// functions and in them should be exactly one instance, which is generated by
// RETURN_GENERATOR.
DEFINE_SIMPLE_INSTR(InitialYield, (), Operands<0>, DeoptBase);

// Implements BUILD_STRING opcode.
DEFINE_SIMPLE_INSTR(BuildString, (TUnicode), Operands<>, DeoptBase);

// Implements FORMAT_VALUE opcode, which handles f-string value formatting.
class INSTR_CLASS(FormatValue, (TOptUnicode, TObject), Operands<2>, DeoptBase) {
 public:
  FormatValue(
      Register* dst,
      Register* fmt_spec,
      Register* value,
      int conversion,
      const FrameState& frame)
      : InstrT(dst, fmt_spec, value, frame), conversion_(conversion) {}
  int conversion() const {
    return conversion_;
  }

 private:
  int conversion_;
};

// Implements FORMAT_WITH_SPEC opcode, which handles f-string value formatting
// with spec.
DEFINE_SIMPLE_INSTR(
    FormatWithSpec,
    (TObject, TOptObject),
    Operands<2>,
    DeoptBase);

// Implements `del container[sub]`
// Takes a container as operand 0
// Takes a sub as operand 1
DEFINE_SIMPLE_INSTR(DeleteSubscr, (TObject, TObject), Operands<2>, DeoptBase);

// Implements `del name` for a global name.
// Takes the globals dict as operand 0 and the name as operand 1.
DEFINE_SIMPLE_INSTR(
    DeleteGlobal,
    (TDictExact, TUnicode),
    Operands<2>,
    DeoptBase);

// Unpack a sequence as UNPACK_EX opcode and save the results
// to a tuple
class INSTR_CLASS(UnpackExToTuple, (TObject), Operands<1>, DeoptBase) {
 public:
  UnpackExToTuple(
      Register* dst,
      Register* seq,
      int before,
      int after,
      const FrameState& frame)
      : InstrT(dst, seq, frame), before_(before), after_(after) {}

  Register* seq() const {
    return getOperand(0);
  }

  int before() const {
    return before_;
  }
  int after() const {
    return after_;
  }

 private:
  int before_;
  int after_;
};

// Reserve stack space for a temporary array of pointer-sized elements.
// The output is a pointer (CPtr) to the start of the reserved space.
// The reserved space is placed at SP+0, below the call argument buffer area,
// so that function calls cannot clobber the reserved data. Call arguments
// are placed at SP+reserve_stack_size and above.
class INSTR_CLASS(ReserveStack, (), Operands<0>) {
 public:
  ReserveStack(Register* dst, int num_words)
      : InstrT(dst), num_words_(num_words) {}

  int numWords() const {
    return num_words_;
  }

 private:
  int num_words_;
};

// Unpack a sequence of exactly 'count' items via the iterator protocol
// (UNPACK_SEQUENCE slow path for non-list/non-tuple types).
// Fills the items array (pointed to by items_ptr) with the unpacked values.
// Returns 0 on success, -1 on error (with Python exception set).
class INSTR_CLASS(UnpackSequence, (TObject, TCPtr), Operands<2>) {
 public:
  UnpackSequence(Register* dst, Register* seq, Register* items_ptr, int count)
      : InstrT(dst, seq, items_ptr), count_(count) {}

  Register* seq() const {
    return getOperand(0);
  }

  Register* itemsPtr() const {
    return getOperand(1);
  }

  int count() const {
    return count_;
  }

 private:
  int count_;
};

// MatchKeys calls CPython's match_keys interpreter function. It takes two
// arguments, subject and keys. Returns null on error, None if no match, and a
// tuple of values on match.
DEFINE_SIMPLE_INSTR(MatchKeys, (TObject, TObject), Operands<2>, DeoptBase);

class INSTR_CLASS(UpdatePrevInstr, (), Operands<0>) {
 public:
  explicit UpdatePrevInstr(int line_no, BeginInlinedFunction* parent)
      : line_no_(line_no), parent_(parent) {}

  int lineNo() const {
    return line_no_;
  }

  void setLineNo(int line_no) {
    line_no_ = line_no;
  }

  // The inlined function which this update belongs to or nullptr if not in an
  // inlined function.
  BeginInlinedFunction* parent() const {
    return parent_;
  }

 private:
  int line_no_;
  BeginInlinedFunction* parent_{};
};

class INSTR_CLASS(Send, (TObject, TObject), Operands<2>, DeoptBase) {
 public:
  Send(
      Register* dst,
      Register* iter,
      Register* send_value,
      const FrameState& frame,
      bool handle_sai = false)
      : InstrT(dst, iter, send_value, frame),
        handleStopAsyncIteration_(handle_sai) {}
  Register* iter() const {
    return getOperand(0);
  }
  Register* sendValue() const {
    return getOperand(1);
  }
  bool handleStopAsyncIteration() const {
    return handleStopAsyncIteration_;
  }

 private:
  bool handleStopAsyncIteration_{false};
};

class INSTR_CLASS(
    BuildInterpolation,
    (TObject, TObject, TObject),
    Operands<3>,
    DeoptBase) {
 public:
  BuildInterpolation(
      Register* dst,
      Register* value,
      Register* str,
      Register* format,
      int conversion,
      const FrameState& frame)
      : InstrT(dst, value, str, format, frame), conversion_(conversion) {}

  int conversion() const {
    return conversion_;
  }

 private:
  int conversion_;
};

DEFINE_SIMPLE_INSTR(BuildTemplate, (TObject, TObject), Operands<2>, DeoptBase);

class INSTR_CLASS(ConvertValue, (TObject), Operands<1>, DeoptBase) {
 public:
  ConvertValue(
      Register* dst,
      Register* value,
      int converter_idx,
      const FrameState& frame)
      : InstrT(dst, value, frame), converter_idx_(converter_idx) {}

  int converterIdx() const {
    return converter_idx_;
  }

 private:
  int converter_idx_;
};

class INSTR_CLASS(LoadSpecial, (TObject), Operands<1>, DeoptBase) {
 public:
  LoadSpecial(
      Register* method_and_self_o,
      Register* self,
      int special_idx,
      const FrameState& frame)
      : InstrT(method_and_self_o, self, frame), special_idx_(special_idx) {}

  int specialIdx() const {
    return special_idx_;
  }

 private:
  int special_idx_;
};

DEFINE_SIMPLE_INSTR(CIntToCBool, (TCInt64), Operands<1>);

// Return true if the given instruction returns an exact copy of its input "at
// runtime" (most passthrough instructions will be copy-propagated away in
// LIR). The output differs only in some HIR-level property that is erased in
// the generated code, usually its Type.
//
// This is used by modelReg() and optimizations that want to treat all
// HIR-level copies of a value as one combined entity (see the 'Value copies'
// section of Jit/hir/refcount_insertion.md for a concrete example).
bool isPassthrough(const Instr& instr);

// Trace through any passthrough instructions in the definition chain of the
// given value, returning the original source of the value.
Register* modelReg(Register* reg);

class BasicBlock : public IntrusiveListNode<BasicBlock> {
 public:
  BasicBlock() = default;
  explicit BasicBlock(int id);
  ~BasicBlock();

  // Append or prepend an instruction to the instructions in the basic block.
  //
  // NB: The block takes ownership of the insruction and frees it when the block
  //     is deleted.
  Instr* append(Instr* instr);
  void push_front(Instr* instr);
  Instr* pop_front();

  void insertBefore(Instr& existing, Instr& new_instr);
  void insertAfter(Instr& existing, Instr& new_instr);

  void replace(Instr& existing, Instr& new_instr);

  void expand(Instr& existing, std::span<Instr* const> expansion);

  // Insert the given Instr before `it'.
  void insert(Instr* instr, Instr::List::iterator it);

  // Remove an instruction from this block, but don't free it.
  void remove(Instr& instr);

  template <typename T, typename... Args>
  T* append(Args&&... args) {
    T* instr = T::create(std::forward<Args>(args)...);
    append(instr);
    return instr;
  }

  template <typename T, typename... Args>
  T* appendWithOff(BCOffset bc_off, Args&&... args) {
    auto instr = append<T>(std::forward<Args>(args)...);
    instr->setBytecodeOffset(bc_off);
    return instr;
  }

  template <typename T, typename... Args>
  T* push_front(Args&&... args) {
    T* instr = T::create(std::forward<Args>(args)...);
    push_front(instr);
    return instr;
  }

  void retargetPreds(BasicBlock* target);

  // Tell all predecessors that this block is no longer reachable, and update
  // their terminator instructions.
  void becomeUnreachable();

  BasicBlock* successor(std::size_t i) const;
  void setSuccessor(std::size_t i, BasicBlock* succ);

  // Remove and delete all contained instructions, leaving the block empty.
  void clear();

  // BasicBlock holds a list of instructions, delegating most operations
  // directly to its IntrusiveList.
  bool empty() const;

  // Number of instructions in the block.
  size_t size() const;

  // Accessors for the first and last instructions in the block.

  Instr& front();
  const Instr& front() const;

  Instr& back();
  const Instr& back() const;

  // Instruction iterators.

  Instr::List::iterator iterator_to(Instr& instr);
  Instr::List::const_iterator const_iterator_to(const Instr& instr) const;

  Instr::List::iterator begin();
  Instr::List::const_iterator begin() const;

  Instr::List::iterator end();
  Instr::List::const_iterator end() const;

  Instr::List::reverse_iterator reverse_iterator_to(Instr& instr);
  Instr::List::const_reverse_iterator const_reverse_iterator_to(
      const Instr& instr) const;

  Instr::List::reverse_iterator rbegin();
  Instr::List::const_reverse_iterator rbegin() const;

  Instr::List::reverse_iterator rend();
  Instr::List::const_reverse_iterator rend() const;
  Instr::List::const_reverse_iterator crend() const;

  // Read-only access to the incoming and outgoing edges.
  const std::unordered_set<const Edge*>& inEdges() const;
  const std::unordered_set<const Edge*>& outEdges() const;

  // Return the snapshot on entry to this block
  Snapshot* entrySnapshot();

  // Return the last instruction in the block
  Instr* getTerminator();
  const Instr* getTerminator() const;

  // A trampoline block consists of a single direct jump to another block
  bool isTrampoline();

  // Replace any references to old_pred in this block's Phis with new_pred.
  void fixupPhis(BasicBlock* old_pred, BasicBlock* new_pred);

  // Removes any references to old_pred in this block's Phis.
  void removePhiPredecessor(BasicBlock* old_pred);

  // Call f with each Phi instruction at the beginning of this block.
  template <typename F>
  void forEachPhi(F f) {
    for (auto& instr : *this) {
      if (!instr.isPhi()) {
        break;
      }
      f(static_cast<Phi&>(instr));
    }
  }

  int id{0};

  BasicBlock(const BasicBlock&) = delete;
  BasicBlock& operator=(const BasicBlock&) = delete;
  BasicBlock(BasicBlock&&) = delete;
  BasicBlock& operator=(BasicBlock&&) = delete;

 private:
  friend class Edge;

  // Instructions for this basic block.
  //
  // The last instruction is guaranteed to be a terminator.
  Instr::List instrs_;

  // Outgoing edges.
  std::unordered_set<const Edge*> out_edges_;

  // Incoming edges.
  std::unordered_set<const Edge*> in_edges_;
};

class Environment {
 public:
  using RegisterMap = std::unordered_map<int, std::unique_ptr<Register>>;
  using ReferenceSet = std::unordered_set<BorrowedRef<>>;
  using StrongReferenceSet = std::unordered_set<Ref<>>;

  Environment() = default;
  ~Environment();

  Register* allocateRegister();

  const RegisterMap& getRegisters() const;

  // Only intended to be used in tests and parsing code.
  Register* addRegister(std::unique_ptr<Register> reg);

  // Only intended to be used in tests and parsing code. Ensure that this
  // Environment owns a reference to the given borrowed object, keeping it
  // alive for use by the compiled code. Make Environment a new owner of the
  // object.
  BorrowedRef<> addReference(BorrowedRef<> obj);
  BorrowedRef<> addReference(Ref<>&& obj);

  const ReferenceSet& references() const;
  StrongReferenceSet&& stealStrongReferences();

  // Attach a validator for a type watch deferred during threaded/background
  // compilation, re-checking the assumptions the patchpoint was created with.
  // Keyed by the patchpoint's patcher; consumed by linkDeoptPatchers() during
  // codegen. Dies with the compilation, so no validator outlives the compile.
  void setWatchValidator(
      JumpPatcher* patcher,
      std::function<bool()> validator) {
    if (watch_validators_ == nullptr) {
      watch_validators_ = std::make_unique<WatchValidatorMap>();
    }
    (*watch_validators_)[patcher] = std::move(validator);
  }
  // Returns the attached validator, or null if there isn't one.
  std::function<bool()> watchValidator(JumpPatcher* patcher) const {
    if (watch_validators_ == nullptr) {
      return nullptr;
    }
    auto it = watch_validators_->find(patcher);
    return it == watch_validators_->end() ? nullptr : it->second;
  }

  // Returns nullptr if a register with the given `id` isn't found
  Register* getRegister(int id);

  int nextRegisterId() const {
    return next_register_id_;
  }

  void setNextRegisterId(int id) {
    next_register_id_ = id;
  }

  int allocateLoadTypeAttrCache() {
    return next_load_type_attr_cache_++;
  }

  int numLoadTypeAttrCaches() const {
    return next_load_type_attr_cache_;
  }

  int allocateLoadTypeMethodCache() {
    return next_load_type_method_cache_++;
  }

  int numLoadTypeMethodCaches() const {
    return next_load_type_method_cache_;
  }

  // The functions reifier when lightweight frames are used, kept alive by the
  // preloader until transferred to the CodeRuntime at the end of compilation.
  BorrowedRef<> reifier;

  Environment(const Environment&) = delete;
  Environment& operator=(const Environment&) = delete;

 private:
  using WatchValidatorMap =
      std::unordered_map<JumpPatcher*, std::function<bool()>>;
  RegisterMap registers_;
  ReferenceSet references_;
  StrongReferenceSet strong_references_;
  // Lazily allocated so compiles without validated patchpoints pay only one
  // pointer.
  std::unique_ptr<WatchValidatorMap> watch_validators_;
  int next_register_id_{0};
  int next_load_type_attr_cache_{0};
  int next_load_type_method_cache_{0};
};

constexpr unsigned long kThreadSafeFlagsMask = Py_TPFLAGS_BASETYPE;

struct TypedArgument {
  TypedArgument(
      long locals_idx,
      BorrowedRef<PyTypeObject> pytype,
      int optional,
      int exact,
      Type jit_type);

  ~TypedArgument() = default;

  TypedArgument(const TypedArgument& other) = default;
  TypedArgument& operator=(const TypedArgument& other) = default;
  TypedArgument(TypedArgument&& other) = default;
  TypedArgument& operator=(TypedArgument&& other) = default;

  // Returns type flags which should not change between concurrent compilation
  // threads.
  unsigned long threadSafeTpFlags() const;

  long locals_idx;
  // Kept alive by the Preloader
  BorrowedRef<PyTypeObject> pytype;
  int optional;
  int exact;
  Type jit_type;
  unsigned long thread_safe_flags;
};

#define FOREACH_FAILURE_TYPE(V)                                            \
  V(HasDefaults, "it has defaults")                                        \
  V(HasKwdefaults, "it has kwdefaults")                                    \
  V(HasKwOnlyArgs, "it has keyword-only args")                             \
  V(HasVarkwargs, "it has varkwargs")                                      \
  V(CalledWithMismatchedArgs, "it is called with mismatched arguments")    \
  V(IsGenerator, "it is a generator")                                      \
  V(HasCellvars, "it has cellvars")                                        \
  V(HasFreevars, "it has freevars")                                        \
  V(NeedsRuntimeAccess, "it needs runtime access to its PyFunctionObject") \
  V(NeedsPreload, "the function is not preloaded")                         \
  V(IsVectorCallWithPrimitives,                                            \
    "it is a vectorcalled static function with pimitive args")             \
  V(GlobalsNotDict, "globals is not a dict")                               \
  V(BuiltinsNotDict, "builtins is not a dict")                             \
  V(HasEagerImportName, "has an eager import name instruction")            \
  V(IsRecursive, "it is directly or mutually recursive")                   \
  V(ExceedsDepthLimit, "it exceeds the transitive inlining depth limit")

enum class InlineFailureType {
#define DECLARE_FAILURE_TYPE(failure, msg) k##failure,
  FOREACH_FAILURE_TYPE(DECLARE_FAILURE_TYPE)
#undef DECLARE_FAILURE_TYPE
};

const char* getInlineFailureMessage(InlineFailureType failure_type);
const char* getInlineFailureName(InlineFailureType failure_type);

FrameState* get_frame_state(Instr& instr);
const FrameState* get_frame_state(const Instr& instr);

} // namespace cinderx::jit::hir

template <>
struct fmt::formatter<cinderx::jit::hir::OperandType> : fmt::ostream_formatter {
};

template <>
struct fmt::formatter<cinderx::jit::hir::CallCFunc::Func>
    : fmt::ostream_formatter {};
