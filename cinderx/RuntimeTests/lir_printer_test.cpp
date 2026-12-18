// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/lir/block.h"
#include "cinderx/Jit/lir/function.h"
#include "cinderx/Jit/lir/instruction.h"
#include "cinderx/Jit/lir/operand.h"
#include "cinderx/Jit/lir/ops.h"
#include "cinderx/Jit/lir/printer.h"

#include <fmt/format.h>

#include <string>
#include <utility>

namespace cinderx::jit::lir {

TEST(LIRPrinterTest, ConditionNames) {
  EXPECT_EQ(branchCCName(Condition::kUnsignedGT), "BranchA");
  EXPECT_EQ(branchCCName(Condition::kUnsignedGE), "BranchAE");
  EXPECT_EQ(branchCCName(Condition::kUnsignedLT), "BranchB");
  EXPECT_EQ(branchCCName(Condition::kUnsignedLE), "BranchBE");
  EXPECT_EQ(branchCCName(Condition::kSignedGT), "BranchG");
  EXPECT_EQ(branchCCName(Condition::kSignedGE), "BranchGE");
  EXPECT_EQ(branchCCName(Condition::kSignedLT), "BranchL");
  EXPECT_EQ(branchCCName(Condition::kSignedLE), "BranchLE");
  EXPECT_EQ(branchCCName(Condition::kZero), "BranchZ");
  EXPECT_EQ(branchCCName(Condition::kNotZero), "BranchNZ");
  EXPECT_EQ(branchCCName(Condition::kEqual), "BranchE");
  EXPECT_EQ(branchCCName(Condition::kSign), "BranchS");

  EXPECT_EQ(compareName(Condition::kUnsignedGT), "GreaterThanUnsigned");
  EXPECT_EQ(compareName(Condition::kSignedGT), "GreaterThanSigned");
  EXPECT_EQ(compareName(Condition::kUnsignedLE), "LessThanEqualUnsigned");
  EXPECT_EQ(compareName(Condition::kSignedLE), "LessThanEqualSigned");
  EXPECT_EQ(compareName(Condition::kEqual), "Equal");
}

TEST(LIRPrinterTest, SparsePhiInputs) {
  Function function;
  BasicBlock* first = function.allocateBasicBlock();
  BasicBlock* second = function.allocateBasicBlock();
  BasicBlock* join = function.allocateBasicBlock();
  first->addSuccessor(join);
  IncomingEdge second_edge = second->addSuccessor(join);
  Instruction* value =
      second->allocateInstr(Opcode::kMove, nullptr, OutVReg{}, Imm{20});
  Instruction* phi = join->allocateInstr(Opcode::kPhi, nullptr, OutVReg{});
  phi->addPhiInput(second_edge, value);

  EXPECT_EQ(
      fmt::format("{}", *phi),
      fmt::format(
          "{:>16} = Phi (BB%{}, <unset>), (BB%{}, %{}:Object)",
          fmt::format("%{}:Object", phi->id()),
          first->id(),
          second->id(),
          value->id()));
}

template <typename... Args>
std::string formatMemoryIndirect(Args&&... args) {
  Function function;
  MemoryIndirect im;
  im.setMemoryIndirect(&function, std::forward<Args>(args)...);
  return fmt::format("{}", im);
}

TEST(LIRPrinterTest, MemoryIndirect) {
  auto base = codegen::ARGUMENT_REGS[3];
  auto index = codegen::ARGUMENT_REGS[2];

  ASSERT_EQ(fmt::format("[{}:Object]", base), formatMemoryIndirect(base.loc));
  ASSERT_EQ(
      fmt::format("[{}:Object + 0x7fff]", base),
      formatMemoryIndirect(base.loc, 0x7fff));
  ASSERT_EQ(
      fmt::format("[{}:Object - 0x7fff]", base),
      formatMemoryIndirect(base.loc, -0x7fff));
  ASSERT_EQ(
      fmt::format("[{}:Object + {}:Object]", base, index),
      formatMemoryIndirect(base.loc, index.loc, 0));
  ASSERT_EQ(
      fmt::format("[{}:Object + {}:Object * 4]", base, index),
      formatMemoryIndirect(base.loc, index.loc, 2));
  ASSERT_EQ(
      fmt::format("[{}:Object + {}:Object + 0x100]", base, index),
      formatMemoryIndirect(base.loc, index.loc, 0, 0x100));
  ASSERT_EQ(
      fmt::format("[{}:Object + {}:Object * 2 + 0x1000]", base, index),
      formatMemoryIndirect(base.loc, index.loc, 1, 0x1000));
  ASSERT_EQ(
      fmt::format("[{}:Object + {}:Object * 2 - 0x1000]", base, index),
      formatMemoryIndirect(base.loc, index.loc, 1, -0x1000));
}

} // namespace cinderx::jit::lir
