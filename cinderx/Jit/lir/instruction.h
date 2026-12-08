// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/bounded_vector.h"
#include "cinderx/Common/define.h"
#include "cinderx/Jit/lir/operand.h"
#include "cinderx/Jit/lir/ops.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace cinderx::jit {
namespace hir {
class Instr;
}

namespace lir {

constexpr uint32_t kInvalidId = UINT32_MAX;

class BasicBlock;
class IncomingEdge;

// Instruction class defines instructions in LIR.
// Every instruction can have no more than one output, but arbitrary
// number of inputs. The instruction logically has no output also
// has an output data member with the type kNone.
class Instruction {
 public:
#define DECL_OPCODE_TEST(v, ...)     \
  bool is##v() const {               \
    return opcode() == Opcode::k##v; \
  }
  FOREACH_LIR_OPCODE(DECL_OPCODE_TEST)
#undef DECL_OPCODE_TEST

  static std::unique_ptr<Instruction> makePhi(
      BasicBlock* basic_block,
      const hir::Instr* origin);
  static std::unique_ptr<Instruction> makePhi(
      BasicBlock* basic_block,
      Instruction* instruction,
      const hir::Instr* origin);

  Instruction(BasicBlock* basic_block, Opcode opcode, const hir::Instr* origin);

  // Copies another instruction's opcode and simple fields from its output.
  // The operand values are not copied.
  Instruction(BasicBlock* block, Instruction* instr, const hir::Instr* origin);

  // Get the unique ID representing this instruction within its function.
  uint32_t id() const;

  // Change the instruction's ID.  This is only meant to be used by the LIR
  // parser.  LIR strongly expects unique instruction IDs.
  void setId(uint32_t id);

  // Get the output of this function.
  //
  // All functions have an output object, even if they don't use it.
  Operand* output();
  const Operand* output() const;

  // Get the HIR instruction that this LIR instruction was lowered from.
  const hir::Instr* origin() const;

  // Get the number of inputs passed into this instruction.
  uint32_t getNumInputs() const;

  uint32_t numPhiInputs() const;
  BasicBlock* phiPredecessor(size_t index) const;
  Operand* phiInput(size_t index);
  const Operand* phiInput(size_t index) const;
  void addPhiInput(IncomingEdge edge, Instruction* value);
  void addPhiInput(IncomingEdge edge, std::unique_ptr<Operand> value);
  void setPhiInput(size_t index, std::unique_ptr<Operand> value);

  // Change the number of inputs passed into this instruction.  Will add nullptr
  // Operand objects if the number increases.
  void setNumInputs(size_t n);

  // Get the number of outputs set by this instruction.
  size_t getNumOutputs() const;

  // Get an input by index.
  Operand* getInput(size_t i);
  const Operand* getInput(size_t i) const;

  Operand* allocateImmediateInput(
      uint64_t n,
      DataType data_type = DataType::k64bit);
  Operand* allocateFPImmediateInput(double n);
  Operand* allocateLinkedInput(Instruction* def_instr);
  Operand* allocatePhyRegisterInput(PhyLocation loc);
  Operand* allocateStackInput(PhyLocation stack);
  Operand* allocatePhyRegOrStackInput(PhyLocation loc);
  Operand* allocateAddressInput(void* address);
  Operand* allocateLabelInput(BasicBlock* block);
  Operand* allocateAsmLabelInput(const asmjit::Label& label);

  template <typename... Args>
  Operand* allocateMemoryIndirectInput(Args&&... args) {
    auto operand = std::make_unique<Operand>(this);
    auto operand_ptr = operand.get();
    operand->setMemoryIndirect(std::forward<Args>(args)...);
    inputs_.push_back(std::move(operand));
    return operand_ptr;
  }

  // add operands to the instruction. The arguments can be one
  // of the following:
  // - [Out]PhyReg(phyreg, size): a physical register
  // - [Out]Imm(imm, size): an immediate
  // - [Out]Stack(slot, size): a stack slot
  // - [Out]Lbl(Basicblock): a non-phi basic block target; phi predecessors
  //   come from the containing block's CFG
  // - VReg(instr), OutVReg(size): a virtual register
  // the arguments with the names prefixed with `Out` are output operands.
  // the output operand must be the first argument of this function.
  template <typename... Args>
  Instruction* addOperands(const Args&... args) {
    static_assert(
        validOperandOrder<Args...>(), "output must be the first argument.");

    (addOperand(args), ...);
    return this;
  }

  void setBasicBlock(BasicBlock* bb);

  BasicBlock* basicBlock();
  const BasicBlock* basicBlock() const;

  Opcode opcode() const;
  void setOpcode(Opcode opcode);

  // The condition a BranchCC branches on, or that a Compare materialises.
  Condition condition() const;
  void setCondition(Condition cond);

  // The memory order a Load or Store accesses memory with.
  MemoryOrder memoryOrder() const;
  void setMemoryOrder(MemoryOrder order);

  // Get the name of this instruction's opcode.  This is a null-terminated
  // literal value.
  std::string_view opname() const;

  template <typename Func>
  void foreachInputOperand(const Func& f) const {
    for (size_t i = 0; i < this->getNumInputs(); i++) {
      auto operand = getInput(i);
      f(operand);
    }
  }

  template <typename Func>
  void foreachInputOperand(const Func& f) {
    for (size_t i = 0; i < this->getNumInputs(); i++) {
      auto operand = getInput(i);
      f(operand);
    }
  }

  // Set an input by index, deleting the previous input. Phi inputs must be
  // values; other instructions may also use labels. Does not resize the list.
  void setInput(size_t index, std::unique_ptr<Operand> input);

  // Remove an input by index, shifting all other inputs to the left.
  std::unique_ptr<Operand> removeInput(size_t index);

  // Release the input operand at index from the instruction without
  // deallocating it.  The original input slot will be left with a nullptr,
  // which is meant be removed afterwards.
  std::unique_ptr<Operand> releaseInput(size_t index);

  // Add a new input to the end of this instruction's input list.
  Operand* appendInput(std::unique_ptr<Operand> operand);

  // Add a new input to the beginning of this instruction's input list.
  Operand* prependInput(std::unique_ptr<Operand> operand);

  // Accessors for some of the instruction's attributes.
  bool getOutputPhyRegUse() const;
  bool getInputPhyRegUse(size_t i) const;
  bool inputsLiveAcross() const;

 private:
  friend class BasicBlock;

  void erasePhiInput(size_t index);
  void compactPhiInputs(const std::vector<bool>& keep);

  template <typename FType, typename... AType>
  Operand* allocateOperand(FType&& set_func, AType&&... arg) {
    auto operand = std::make_unique<Operand>(this);
    auto operand_ptr = operand.get();
    (operand_ptr->*set_func)(std::forward<AType>(arg)...);
    inputs_.push_back(std::move(operand));
    return operand_ptr;
  }

  template <typename... Args>
  static constexpr bool validOperandOrder() {
    [[maybe_unused]] bool saw_non_condition_arg = false;
    bool valid = true;

    (
        [&] {
          using Arg = std::decay_t<Args>;
          // A Condition or MemoryOrder is not an operand, so it doesn't count
          // as coming "before" the output.
          if constexpr (
              !std::is_same_v<Arg, Condition> &&
              !std::is_same_v<Arg, MemoryOrder>) {
            if (isOutputArg<Arg>() && saw_non_condition_arg) {
              valid = false;
            }
            saw_non_condition_arg = true;
          }
        }(),
        ...);

    return valid;
  }

  template <typename T>
  void addOperand(const T& arg) {
    using ArgType = std::decay_t<T>;

    if constexpr (std::is_same_v<ArgType, PhyReg>) {
      allocatePhyRegisterInput(arg.value)->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, Stk>) {
      allocateStackInput(arg.value)->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, Imm>) {
      allocateImmediateInput(arg.value)->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, FPImm>) {
      allocateFPImmediateInput(arg.value)->setDataType(Operand::kDouble);
    } else if constexpr (std::is_same_v<ArgType, MemImm>) {
      allocateAddressInput(arg.value)->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, Lbl>) {
      allocateLabelInput(arg.value);
    } else if constexpr (std::is_same_v<ArgType, Condition>) {
      setCondition(arg);
    } else if constexpr (std::is_same_v<ArgType, MemoryOrder>) {
      setMemoryOrder(arg);
    } else if constexpr (std::is_same_v<ArgType, AsmLbl>) {
      allocateAsmLabelInput(arg.value);
    } else if constexpr (std::is_same_v<ArgType, VReg>) {
      allocateLinkedInput(arg.value);
    } else if constexpr (std::is_same_v<ArgType, Ind>) {
      allocateMemoryIndirectInput(
          arg.base, arg.index, arg.multiplier, arg.offset, arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, OutPhyReg>) {
      output()->setPhyRegister(arg.value);
      output()->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, OutStk>) {
      output()->setStackSlot(arg.value);
      output()->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, OutImm>) {
      output()->setConstant(arg.value);
      output()->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, OutFPImm>) {
      output()->setFPConstant(arg.value);
      output()->setDataType(Operand::kDouble);
    } else if constexpr (std::is_same_v<ArgType, OutMemImm>) {
      output()->setMemoryAddress(arg.value);
      output()->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, OutLbl>) {
      output()->setBasicBlock(arg.value);
    } else if constexpr (std::is_same_v<ArgType, OutVReg>) {
      output()->setVirtualRegister();
      output()->setDataType(arg.data_type);
    } else if constexpr (std::is_same_v<ArgType, OutInd>) {
      output()->setMemoryIndirect(
          arg.base, arg.index, arg.multiplier, arg.offset, arg.data_type);
    } else {
      static_assert(!sizeof(ArgType*), "Bad argument type.");
    }
  }

  uint32_t id_;
  Opcode opcode_;
  Condition cond_{Condition::kInvalid};
  MemoryOrder mem_order_{MemoryOrder::kNone};
  Operand output_;
  BasicBlock* basic_block_;
  const hir::Instr* origin_;
  BoundedVector<std::unique_ptr<Operand>> inputs_;
};

// Kind of condition that a Guard instruction will execute.
enum InstrGuardKind {
  kAlwaysFail,
  kHasType,
  kIs,
  kNotNegative,
  kNotZero,
  kZero,
};

} // namespace lir
} // namespace cinderx::jit
