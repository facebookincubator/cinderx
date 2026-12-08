// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/codegen/autogen.h"
#include "cinderx/Jit/codegen/environ.h"
#include "cinderx/Jit/lir/block.h"
#include "cinderx/Jit/lir/function.h"
#include "cinderx/Jit/lir/instruction.h"
#include "cinderx/Jit/lir/operand.h"
#include "cinderx/Jit/lir/postalloc.h"
#include "cinderx/Jit/lir/verify.h"
#include "cinderx/RuntimeTests/fixtures.h"
#include "cinderx/RuntimeTests/lir_query.h"

#include <algorithm>
#include <iostream>
#include <limits>

using namespace cinderx::jit;
using namespace cinderx::jit::codegen;

namespace cinderx::jit::lir {

class LIRPostAllocRewriteTest : public RuntimeTest {
 protected:
  void expectConditionalBranch(
      const Instruction* branch,
      Condition condition,
      const BasicBlock* target) {
    if constexpr (kBuildArch == Arch::kX86_64) {
      ASSERT_TRUE(branch->isBranchCC());
      EXPECT_EQ(branch->condition(), condition);
      ASSERT_EQ(branch->getNumInputs(), 1);
    } else {
      ASSERT_EQ(
          branch->opcode(),
          condition == Condition::kZero ? Opcode::kCmpBranchZero
                                        : Opcode::kCmpBranchNonZero);
      ASSERT_EQ(branch->getNumInputs(), 2);
    }
    EXPECT_EQ(
        branch->getInput(branch->getNumInputs() - 1)->getBasicBlock(), target);
  }
};

TEST(LastUsesTest, TransfersPreserveMaximumInputIndex) {
  constexpr auto instruction = kInvalidId - 1;
  constexpr auto input = std::numeric_limits<uint32_t>::max() - 1;
  LastUses uses{{{instruction, input}}};

  uses.transfer({instruction, input}, {0, input});

  EXPECT_FALSE(uses.contains({instruction, input}));
  EXPECT_TRUE(uses.contains({0, input}));
  EXPECT_FALSE(uses.contains({0, 0}));
}

TEST(LastUsesTest, TransfersFollowCurrentInputSite) {
  LastUses uses{{{10, 0}, {10, 1}}};

  uses.transfer({10, 1}, {20, 2});
  uses.transfer({20, 2}, {30, 0});
  uses.transfer({30, 0}, {30, 1});
  uses.transfer({10, 2}, {40, 0});

  EXPECT_TRUE(uses.contains({10, 0}));
  EXPECT_FALSE(uses.contains({10, 1}));
  EXPECT_FALSE(uses.contains({20, 2}));
  EXPECT_FALSE(uses.contains({30, 0}));
  EXPECT_TRUE(uses.contains({30, 1}));
  EXPECT_FALSE(uses.contains({40, 0}));
}

TEST(LastUsesTest, TransfersHandleUnsortedDuplicatesAndExistingDestination) {
  LastUses uses{{{30, 1}, {10, 2}, {30, 1}, {20, 0}}};

  uses.transfer({30, 1}, {30, 1});
  uses.transfer({30, 1}, {10, 2});
  uses.transfer({10, 2}, {40, 0});

  EXPECT_FALSE(uses.contains({10, 2}));
  EXPECT_TRUE(uses.contains({20, 0}));
  EXPECT_FALSE(uses.contains({30, 1}));
  EXPECT_TRUE(uses.contains({40, 0}));
}

TEST(LastUsesTest, TransfersPreserveOtherSitesInBothDirections) {
  LastUses uses{{{10, 0}, {20, 0}, {30, 0}}};

  uses.transfer({30, 0}, {5, 1});
  uses.transfer({5, 1}, {40, 2});

  EXPECT_FALSE(uses.contains({5, 1}));
  EXPECT_TRUE(uses.contains({10, 0}));
  EXPECT_TRUE(uses.contains({20, 0}));
  EXPECT_FALSE(uses.contains({30, 0}));
  EXPECT_TRUE(uses.contains({40, 2}));
}

TEST(LastUsesTest, SwapsPreserveEachInputLastUse) {
  for (bool first_is_last : {false, true}) {
    for (bool second_is_last : {false, true}) {
      std::vector<UseSite> sites;
      if (first_is_last) {
        sites.push_back({10, 0});
      }
      if (second_is_last) {
        sites.push_back({10, 1});
      }
      LastUses uses{std::move(sites)};

      uses.swapInputs(10, 0, 1);

      EXPECT_EQ(uses.contains({10, 0}), second_is_last);
      EXPECT_EQ(uses.contains({10, 1}), first_is_last);
    }
  }
}

TEST_F(LIRPostAllocRewriteTest, TestInsertBranchForSuccessorsInCondBranch) {
  Function function;
  BasicBlock* entry = function.allocateBasicBlock();
  BasicBlock* left = function.allocateBasicBlock();
  BasicBlock* right = function.allocateBasicBlock();
  BasicBlock* first_exit = function.allocateBasicBlock();
  BasicBlock* second_exit = function.allocateBasicBlock();
  entry->addSuccessor(left);
  entry->addSuccessor(right);
  left->addSuccessor(first_exit);
  left->addSuccessor(second_exit);
  right->addSuccessor(first_exit);
  right->addSuccessor(second_exit);
  Instruction* entry_branch = entry->allocateInstr(
      Opcode::kCondBranch,
      nullptr,
      PhyReg{PhyLocation{0}},
      Lbl{left},
      Lbl{right});
  Instruction* left_branch = left->allocateInstr(
      Opcode::kCondBranch,
      nullptr,
      PhyReg{PhyLocation{0}},
      Lbl{first_exit},
      Lbl{second_exit});
  Instruction* right_branch = right->allocateInstr(
      Opcode::kCondBranch,
      nullptr,
      PhyReg{PhyLocation{0}},
      Lbl{first_exit},
      Lbl{second_exit});
  first_exit->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{PhyLocation{0}},
      PhyReg{PhyLocation{5}});
  second_exit->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{PhyLocation{0}},
      PhyReg{PhyLocation{13}});
  function.sortBasicBlocks();

  jit::codegen::Environ env_;
  PostRegAllocRewrite post_rewrite(&function, &env_);
  post_rewrite.run();

  EXPECT_EQ(entry->getLastInstr(), entry_branch);
  EXPECT_EQ(left->getLastInstr(), left_branch);
  expectConditionalBranch(entry_branch, Condition::kNotZero, left);
  expectConditionalBranch(left_branch, Condition::kZero, second_exit);
  expectConditionalBranch(right_branch, Condition::kNotZero, first_exit);
  Instruction* fallthrough_branch = right->getLastInstr();
  ASSERT_TRUE(fallthrough_branch->isBranch());
  ASSERT_EQ(fallthrough_branch->getNumInputs(), 1);
  EXPECT_EQ(fallthrough_branch->getInput(0)->getBasicBlock(), second_exit);
  ASSERT_TRUE(verifyPostRegAllocInvariants(&function, std::cout));
}

TEST_F(
    LIRPostAllocRewriteTest,
    TestInsertBranchForSuccessorsInCondBranchDifferentSection) {
  Function function;
  BasicBlock* entry = function.allocateBasicBlock();
  BasicBlock* cold_block = function.allocateBasicBlock();
  BasicBlock* hot_block = function.allocateBasicBlock();
  cold_block->setSection(CodeSection::kCold);
  entry->addSuccessor(cold_block);
  entry->addSuccessor(hot_block);
  Instruction* cond_branch = entry->allocateInstr(
      Opcode::kCondBranch,
      nullptr,
      PhyReg{PhyLocation{0}},
      Lbl{cold_block},
      Lbl{hot_block});
  cold_block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{PhyLocation{0}},
      PhyReg{PhyLocation{13}});
  hot_block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{PhyLocation{0}},
      PhyReg{PhyLocation{5}});
  function.sortBasicBlocks();

  jit::codegen::Environ env_;
  PostRegAllocRewrite post_rewrite(&function, &env_);
  post_rewrite.run();

  expectConditionalBranch(cond_branch, Condition::kZero, hot_block);
  Instruction* fallthrough_branch = entry->getLastInstr();
  ASSERT_TRUE(fallthrough_branch->isBranch());
  ASSERT_EQ(fallthrough_branch->getNumInputs(), 1);
  EXPECT_EQ(fallthrough_branch->getInput(0)->getBasicBlock(), cold_block);
  ASSERT_TRUE(verifyPostRegAllocInvariants(&function, std::cout));
}

TEST_F(LIRPostAllocRewriteTest, TestInsertBranchInDifferentSection) {
  Function function;
  BasicBlock* hot_block = function.allocateBasicBlock();
  BasicBlock* cold_block = function.allocateBasicBlock();
  cold_block->setSection(CodeSection::kCold);
  hot_block->addSuccessor(cold_block);
  hot_block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{PhyLocation{0}},
      PhyReg{PhyLocation{13}});
  cold_block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{PhyLocation{0}},
      PhyReg{PhyLocation{7}});
  function.sortBasicBlocks();

  jit::codegen::Environ env_;
  PostRegAllocRewrite post_rewrite(&function, &env_);
  post_rewrite.run();

  ASSERT_EQ(hot_block->getNumInstrs(), 2);
  Instruction* branch = hot_block->getLastInstr();
  ASSERT_TRUE(branch->isBranch());
  ASSERT_EQ(branch->getNumInputs(), 1);
  EXPECT_EQ(branch->getInput(0)->getBasicBlock(), cold_block);
  ASSERT_TRUE(verifyPostRegAllocInvariants(&function, std::cout));
}

// Helper to collect instructions from a block into a vector for easy indexing.
static std::vector<Instruction*> collectInstrs(BasicBlock& bb) {
  std::vector<Instruction*> result;
  for (auto& instr : bb.instructions()) {
    result.push_back(instr.get());
  }
  return result;
}

#if defined(CINDER_AARCH64)
TEST_F(LIRPostAllocRewriteTest, RewriteCmpBranchLayout) {
  struct {
    bool true_succ_is_next;
    CodeSection next_section;
    Opcode expected_opcode;
    bool has_fallthrough_branch;
  } cases[] = {
      // True successor is next block: invert opcode, target false successor.
      {true, CodeSection::kHot, Opcode::kCmpBranchZero, false},
      // False successor is next block: keep opcode, target true successor.
      {false, CodeSection::kHot, Opcode::kCmpBranchNonZero, false},
      // True successor in different section: invert opcode and insert
      // fallthrough branch.
      {true, CodeSection::kCold, Opcode::kCmpBranchZero, true},
  };

  for (const auto& test_case : cases) {
    Function function;
    BasicBlock* entry = function.allocateBasicBlock();
    BasicBlock* next = function.allocateBasicBlock();
    BasicBlock* other = function.allocateBasicBlock();
    next->setSection(test_case.next_section);
    entry->addSuccessor(test_case.true_succ_is_next ? next : other);
    entry->addSuccessor(test_case.true_succ_is_next ? other : next);
    entry->allocateInstr(
        Opcode::kCmpBranchNonZero, nullptr, PhyReg{W0, DataType::k32bit});
    function.sortBasicBlocks();
    Environ env;
    PostRegAllocRewrite(&function, &env).run();

    auto instrs = collectInstrs(*entry);
    ASSERT_EQ(instrs.size(), test_case.has_fallthrough_branch ? 2 : 1);
    EXPECT_EQ(instrs[0]->opcode(), test_case.expected_opcode);
    ASSERT_EQ(instrs[0]->getNumInputs(), 2);
    EXPECT_EQ(instrs[0]->getInput(1)->getBasicBlock(), other);
    if (test_case.has_fallthrough_branch) {
      EXPECT_TRUE(instrs[1]->isBranch());
      EXPECT_EQ(instrs[1]->getInput(0)->getBasicBlock(), next);
    }
  }
}

TEST_F(LIRPostAllocRewriteTest, ZeroImmediateMoveUsesSizedZeroRegister) {
  Function func;
  auto* bb = func.allocateBasicBlock();
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{X0, DataType::k64bit},
      Imm{0, DataType::k64bit});
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{W1, DataType::k32bit},
      Imm{0, DataType::k64bit});

  Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 2);
  EXPECT_TRUE(instrs[0]->isMove());
  ASSERT_TRUE(instrs[0]->getInput(0)->isReg());
  EXPECT_EQ(instrs[0]->getInput(0)->getPhyRegister(), XZR);
  EXPECT_EQ(instrs[0]->getInput(0)->getPhyRegister().bitSize, XZR.bitSize);
  EXPECT_EQ(instrs[0]->getInput(0)->dataType(), DataType::k64bit);
  EXPECT_TRUE(
      codegen::autogen::AutoTranslator::getGp(instrs[0]->getInput(0)).isZR());
  EXPECT_TRUE(instrs[1]->isMove());
  ASSERT_TRUE(instrs[1]->getInput(0)->isReg());
  EXPECT_EQ(instrs[1]->getInput(0)->getPhyRegister(), WZR);
  EXPECT_EQ(instrs[1]->getInput(0)->getPhyRegister().bitSize, WZR.bitSize);
  EXPECT_EQ(instrs[1]->getInput(0)->dataType(), DataType::k32bit);
  EXPECT_TRUE(
      codegen::autogen::AutoTranslator::getGp(instrs[1]->getInput(0)).isZR());
}

TEST_F(LIRPostAllocRewriteTest, CVarArgCallUsesPlatformCallingConvention) {
  Function func;
  auto* bb = func.allocateBasicBlock();
  bb->allocateInstr(
      Opcode::kCVarArgCall,
      nullptr,
      Imm{123456789},
      Imm{2},
      PhyReg{X4},
      PhyReg{X5},
      PhyReg{X6},
      PhyReg{X7});

  Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 5);
  if constexpr (kOS == OS::kMacOS) {
    EXPECT_EQ(instrs[0]->output()->getPhyRegister(), X0);
    EXPECT_EQ(instrs[1]->output()->getPhyRegister(), X1);
    ASSERT_TRUE(instrs[2]->isStore());
    ASSERT_TRUE(instrs[3]->isStore());
    EXPECT_EQ(instrs[2]->output()->getMemoryIndirect()->getOffset(), 0);
    EXPECT_EQ(instrs[3]->output()->getMemoryIndirect()->getOffset(), 8);
    EXPECT_EQ(env.max_arg_buffer_size, 16);
  } else {
    for (size_t i = 0; i < 4; i++) {
      ASSERT_TRUE(instrs[i]->isMove());
      EXPECT_EQ(instrs[i]->output()->getPhyRegister(), ARGUMENT_REGS[i]);
    }
    EXPECT_EQ(env.max_arg_buffer_size, 0);
  }
  EXPECT_TRUE(instrs.back()->isCall());
}
#endif

#if defined(CINDER_X86_64)

// A Compare feeding a CondBranch is normally fused into cmp/jcc, reading the
// flags the compare left behind.  Materializing zero in between becomes an Xor,
// which clobbers them, so the fusion has to be given up.
TEST_F(LIRPostAllocRewriteTest, CondBranchDoesNotFuseAcrossZeroMove) {
  Function func;
  auto* bb = func.allocateBasicBlock();
  auto* true_bb = func.allocateBasicBlock();
  auto* false_bb = func.allocateBasicBlock();
  bb->addSuccessor(true_bb);
  bb->addSuccessor(false_bb);

  bb->allocateInstr(
      Opcode::kCompare,
      nullptr,
      Condition::kSignedGT,
      OutPhyReg{RAX, DataType::k8bit},
      PhyReg{RCX, DataType::k64bit},
      Imm{0, DataType::k64bit});
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{RDX, DataType::k64bit},
      Imm{0, DataType::k64bit});
  bb->allocateInstr(Opcode::kCondBranch, nullptr, PhyReg{RAX, DataType::k8bit});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  auto has = [&](auto pred) {
    return std::any_of(instrs.begin(), instrs.end(), pred);
  };

  // The Move became the flag-clobbering Xor.
  EXPECT_TRUE(has([](const Instruction* i) { return i->isXor(); }));
  // So the branch has to re-derive the condition by testing the compare's
  // materialized result, rather than branching on the compare's own condition.
  EXPECT_TRUE(has([](const Instruction* i) { return i->isTest(); }));
  EXPECT_FALSE(has([](const Instruction* i) {
    return i->isBranchCC() && i->condition() == Condition::kSignedGT;
  }));
}

#endif

#if defined(CINDER_X86_64) && !defined(_WIN32)
TEST_F(LIRPostAllocRewriteTest, CVarArgCallSetsVectorArgumentCount) {
  Function func;
  auto* bb = func.allocateBasicBlock();
  bb->allocateInstr(
      Opcode::kCVarArgCall,
      nullptr,
      Imm{123456789},
      Imm{2},
      PhyReg{ARGUMENT_REGS[2]},
      PhyReg{ARGUMENT_REGS[3]},
      PhyReg{FP_ARGUMENT_REGS[1], DataType::kDouble});

  Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  auto vector_arg_count =
      std::ranges::find_if(instrs, [](const Instruction* instr) {
        return instr->isMove() && instr->output()->isReg() &&
            instr->output()->getPhyRegister() == AL &&
            instr->output()->dataType() == DataType::k8bit &&
            instr->getInput(0)->isImm();
      });
  ASSERT_NE(vector_arg_count, instrs.end());
  EXPECT_EQ((*vector_arg_count)->getInput(0)->getConstant(), 1);
  EXPECT_TRUE(instrs.back()->isCall());
}
#endif

#if defined(CINDER_X86_64) && defined(_WIN32)
TEST_F(
    LIRPostAllocRewriteTest,
    CVarArgCallDuplicatesNamedAndUnnamedFloatingPointArguments) {
  Function func;
  auto* bb = func.allocateBasicBlock();
  bb->allocateInstr(
      Opcode::kCVarArgCall,
      nullptr,
      Imm{123456789},
      Imm{2},
      PhyReg{FP_ARGUMENT_REGS[3], DataType::kDouble},
      PhyReg{ARGUMENT_REGS[3]},
      PhyReg{FP_ARGUMENT_REGS[1], DataType::kDouble});

  Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  auto has_duplicate = [&instrs](size_t arg_pos) {
    return std::ranges::find_if(instrs, [arg_pos](const Instruction* instr) {
             return instr->isMove() && instr->output()->isReg() &&
                 instr->output()->getPhyRegister() == ARGUMENT_REGS[arg_pos] &&
                 instr->getInput(0)->isReg() &&
                 instr->getInput(0)->getPhyRegister() ==
                 FP_ARGUMENT_REGS[arg_pos];
           }) != instrs.end();
  };
  EXPECT_TRUE(has_duplicate(0));
  EXPECT_TRUE(has_duplicate(2));
  EXPECT_TRUE(instrs.back()->isCall());
}
#endif

// optimizeMoveSequence forwards a spill slot back to the register it was
// copied from.  A widening move in between only writes its own output, so it
// must not throw away the rest of what the pass knows.
TEST_F(LIRPostAllocRewriteTest, MoveSequenceLooksPastWideningMoves) {
  constexpr PhyLocation kSpilled = ARGUMENT_REGS[0];
  constexpr PhyLocation kWidenOut = ARGUMENT_REGS[1];
  constexpr PhyLocation kReloaded = ARGUMENT_REGS[2];
  constexpr PhyLocation kWidenIn = ARGUMENT_REGS[3];
  constexpr PhyLocation kSlot{-16, 64};

  Function func;
  auto* bb = func.allocateBasicBlock();

  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk{kSlot, DataType::k64bit},
      PhyReg{kSpilled, DataType::k64bit});
  bb->allocateInstr(
      Opcode::kZext,
      nullptr,
      OutPhyReg{kWidenOut, DataType::k64bit},
      PhyReg{kWidenIn, DataType::k32bit});
  bb->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{kReloaded, DataType::k64bit},
      Stk{kSlot, DataType::k64bit});

  Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 3);

  // The reload reads the register the spill came from rather than the slot.
  EXPECT_TRUE(instrs[2]->isMove());
  EXPECT_TRUE(instrs[2]->getInput(0)->isReg());
  EXPECT_EQ(instrs[2]->getInput(0)->getPhyRegister(), kSpilled);
}

// A reverse move between the same registers is a no-op when both are 64-bit
// because the source register already holds the destination value.
TEST_F(LIRPostAllocRewriteTest, ReverseBackToBackMoveRemoved) {
  constexpr PhyLocation kRegA = ARGUMENT_REGS[0];
  constexpr PhyLocation kRegB = ARGUMENT_REGS[1];

  Function func;
  auto* bb = func.allocateBasicBlock();
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kRegA, DataType::k64bit},
      PhyReg{kRegB, DataType::k64bit});
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kRegB, DataType::k64bit},
      PhyReg{kRegA, DataType::k64bit});

  Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 1);
  EXPECT_TRUE(instrs[0]->isMove());
  EXPECT_EQ(instrs[0]->output()->getPhyRegister(), kRegA);
  EXPECT_EQ(instrs[0]->getInput(0)->getPhyRegister(), kRegB);
}

TEST_F(LIRPostAllocRewriteTest, DuplicateBackToBackMoveRemoved) {
  constexpr PhyLocation kRegA = ARGUMENT_REGS[0];
  constexpr PhyLocation kRegB = ARGUMENT_REGS[1];

  Function func;
  auto* bb = func.allocateBasicBlock();
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kRegA, DataType::k64bit},
      PhyReg{kRegB, DataType::k64bit});
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kRegA, DataType::k64bit},
      PhyReg{kRegB, DataType::k64bit});

  Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 1);
  EXPECT_TRUE(instrs[0]->isMove());
  EXPECT_EQ(instrs[0]->output()->getPhyRegister(), kRegA);
  EXPECT_EQ(instrs[0]->getInput(0)->getPhyRegister(), kRegB);
}

// The second 32-bit move must remain because it clears the destination's upper
// bits.
TEST_F(LIRPostAllocRewriteTest, Reverse32BitMoveNotRemoved) {
  constexpr PhyLocation kRegA = ARGUMENT_REGS[0];
  constexpr PhyLocation kRegB = ARGUMENT_REGS[1];

  Function func;
  auto* bb = func.allocateBasicBlock();
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kRegA, DataType::k32bit},
      PhyReg{kRegB, DataType::k32bit});
  bb->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{kRegB, DataType::k32bit},
      PhyReg{kRegA, DataType::k32bit});

  Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 2);
  EXPECT_TRUE(instrs[0]->isMove());
  EXPECT_EQ(instrs[0]->output()->getPhyRegister(), kRegA);
  EXPECT_TRUE(instrs[1]->isMove());
  EXPECT_EQ(instrs[1]->output()->getPhyRegister(), kRegB);
}

#if defined(CINDER_AARCH64)
// kAdd with one register input and one stack input should insert a Load from
// stack to GP scratch register before the Add, then rewrite the Add's stack
// input to use the scratch register.
TEST_F(LIRPostAllocRewriteTest, MemoryInputRewriteAddWithStackInput) {
  Function func;
  auto* bb = func.allocateBasicBlock();

  // Add X0:64bit, [X29(-16)]:64bit
  bb->allocateInstr(
      Opcode::kAdd,
      nullptr,
      OutPhyReg{X0, DataType::k64bit},
      PhyReg{X0, DataType::k64bit},
      Stk{PhyLocation(-16, 64), DataType::k64bit});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  // Should now have: Load (stack→scratch), Add (reg, scratch)
  ASSERT_EQ(instrs.size(), 2);

  // First instruction: Load from stack to scratch
  EXPECT_TRUE(instrs[0]->isLoad());
  EXPECT_TRUE(instrs[0]->output()->isReg());
  EXPECT_EQ(instrs[0]->output()->getPhyRegister(), arch::reg_scratch_0_loc);
  EXPECT_TRUE(instrs[0]->getInput(0)->isStack());

  // Second instruction: Add with scratch register input
  EXPECT_TRUE(instrs[1]->isAdd());
  EXPECT_TRUE(instrs[1]->getInput(1)->isReg());
  EXPECT_EQ(instrs[1]->getInput(1)->getPhyRegister(), arch::reg_scratch_0_loc);
}

// kInc with a stack input should produce:
//   Load stack→scratch, Inc scratch, Store scratch→stack
TEST_F(LIRPostAllocRewriteTest, MemoryInputRewriteIncWithStackInput) {
  Function func;
  auto* bb = func.allocateBasicBlock();

  // Inc [X29(-24)]:Object
  bb->allocateInstr(
      Opcode::kInc,
      nullptr,
      OutStk{PhyLocation(-24, 64), DataType::kObject},
      Stk{PhyLocation(-24, 64), DataType::kObject});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  // Should now have: Load (stack→scratch), Inc (scratch), Store (scratch→stack)
  ASSERT_EQ(instrs.size(), 3);

  // Load from stack to scratch
  EXPECT_TRUE(instrs[0]->isLoad());
  EXPECT_TRUE(instrs[0]->output()->isReg());
  EXPECT_EQ(instrs[0]->output()->getPhyRegister(), arch::reg_scratch_0_loc);

  // Inc on scratch
  EXPECT_TRUE(instrs[1]->isInc());
  EXPECT_TRUE(instrs[1]->getInput(0)->isReg());
  EXPECT_EQ(instrs[1]->getInput(0)->getPhyRegister(), arch::reg_scratch_0_loc);

  // Store from scratch back to stack
  EXPECT_TRUE(instrs[2]->isStore());
  EXPECT_TRUE(instrs[2]->output()->isStack());
  EXPECT_TRUE(instrs[2]->getInput(0)->isReg());
  EXPECT_EQ(instrs[2]->getInput(0)->getPhyRegister(), arch::reg_scratch_0_loc);
}

// kFadd with a FP stack input should use FP scratch register (D16), not GP
// scratch (X13).
TEST_F(LIRPostAllocRewriteTest, MemoryInputRewriteFaddWithFPStackInput) {
  Function func;
  auto* bb = func.allocateBasicBlock();

  // Fadd D0:Double, [X29(-32)]:Double
  bb->allocateInstr(
      Opcode::kFadd,
      nullptr,
      OutPhyReg{D0, DataType::kDouble},
      PhyReg{D0, DataType::kDouble},
      Stk{PhyLocation(-32, 64), DataType::kDouble});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 2);

  // Load from stack to FP scratch (D16)
  EXPECT_TRUE(instrs[0]->isLoad());
  EXPECT_TRUE(instrs[0]->output()->isReg());
  EXPECT_EQ(instrs[0]->output()->getPhyRegister(), arch::reg_fp_scratch_0_loc);
  EXPECT_EQ(instrs[0]->output()->dataType(), DataType::kDouble);

  // Fadd with FP scratch register input
  EXPECT_TRUE(instrs[1]->isFadd());
  EXPECT_TRUE(instrs[1]->getInput(1)->isReg());
  EXPECT_EQ(
      instrs[1]->getInput(1)->getPhyRegister(), arch::reg_fp_scratch_0_loc);
}

// A signed compare with a k8bit stack input should widen the load to k32bit to
// preserve the sign-extended value stored by rewriteSignedSubWordOps.
TEST_F(LIRPostAllocRewriteTest, MemoryInputRewriteSignedCmpWidensSubWordToK32) {
  Function func;
  auto* bb = func.allocateBasicBlock();

  // LessThanSigned X0:8bit, [X29(-8)]:8bit
  bb->allocateInstr(
      Opcode::kCompare,
      nullptr,
      Condition::kSignedLT,
      OutPhyReg{X0, DataType::k8bit},
      PhyReg{X0, DataType::k8bit},
      Stk{PhyLocation(-8, 8), DataType::k8bit});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 2);

  // Load from stack to scratch — should be widened to k32bit
  EXPECT_TRUE(instrs[0]->isLoad());
  EXPECT_EQ(instrs[0]->output()->dataType(), DataType::k32bit);
  EXPECT_EQ(instrs[0]->getInput(0)->dataType(), DataType::k32bit);

  // The comparison input should also be k32bit
  EXPECT_TRUE(instrs[1]->isCompare());
  EXPECT_EQ(instrs[1]->getInput(1)->dataType(), DataType::k32bit);
}

// Vectorcall arguments are stored into a reserved array through one base
// register at consecutive offsets. Adjacent stores into that base must
// still pair up into a StorePair in the post-allocation peephole.
TEST_F(LIRPostAllocRewriteTest, ArgsArrayStoresBecomeStorePair) {
  Function function;
  BasicBlock* block = function.allocateBasicBlock();
  block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd{X0, 0, DataType::k64bit},
      PhyReg{X1, DataType::k64bit});
  block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd{X0, 8, DataType::k64bit},
      PhyReg{X2, DataType::k64bit});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&function, &env);
  rewrite.run();
  runPostRegAllocPeephole(&function);

  auto instrs = collectInstrs(*block);
  ASSERT_EQ(instrs.size(), 1);
  ASSERT_TRUE(instrs[0]->isStorePair());
  EXPECT_EQ(static_cast<int32_t>(instrs[0]->getInput(0)->getConstant()), 0);
  EXPECT_EQ(instrs[0]->getInput(1)->getPhyRegister(), X0);
  EXPECT_EQ(instrs[0]->getInput(2)->getPhyRegister(), X1);
  EXPECT_EQ(instrs[0]->getInput(3)->getPhyRegister(), X2);

  ASSERT_TRUE(verifyPostRegAllocInvariants(&function, std::cout));
}

TEST_F(LIRPostAllocRewriteTest, RegularCallArgsUseStorePairForRegisterPairs) {
  Function function;
  BasicBlock* block = function.allocateBasicBlock();
  block->allocateInstr(
      Opcode::kCall,
      nullptr,
      Imm{123456789},
      PhyReg{X0},
      PhyReg{X1},
      PhyReg{X2},
      PhyReg{X3},
      PhyReg{X4},
      PhyReg{X5},
      PhyReg{X6},
      PhyReg{X7},
      PhyReg{X8},
      PhyReg{X9});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&function, &env);
  rewrite.run();

  const Instruction* store_pair = nullptr;
  for (auto& instr : block->instructions()) {
    if (instr->isStorePair()) {
      ASSERT_EQ(store_pair, nullptr);
      store_pair = instr.get();
    }
  }

  ASSERT_NE(store_pair, nullptr);
  EXPECT_EQ(
      store_pair->getInput(1)->getPhyRegister(), arch::reg_stack_pointer_loc);
  ASSERT_TRUE(verifyPostRegAllocInvariants(&function, std::cout));
}

TEST_F(LIRPostAllocRewriteTest, AdjacentFrameSlotStoresBecomeStorePair) {
  Function func;
  auto* bb = func.allocateBasicBlock();

  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk{PhyLocation(-24, 64), DataType::k64bit},
      PhyReg{X0, DataType::k64bit});
  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutStk{PhyLocation(-16, 64), DataType::k64bit},
      PhyReg{X1, DataType::k64bit});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();
  runPostRegAllocPeephole(&func);

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 1);
  ASSERT_TRUE(instrs[0]->isStorePair());
  // The lower address comes first, so the slot at -24 supplies the offset.
  EXPECT_EQ(static_cast<int32_t>(instrs[0]->getInput(0)->getConstant()), -24);
  EXPECT_EQ(
      instrs[0]->getInput(1)->getPhyRegister(), arch::reg_frame_pointer_loc);
  EXPECT_EQ(instrs[0]->getInput(2)->getPhyRegister(), X0);
  EXPECT_EQ(instrs[0]->getInput(3)->getPhyRegister(), X1);
}

TEST_F(LIRPostAllocRewriteTest, DescendingFrameSlotLoadsBecomeLoadPair) {
  Function func;
  auto* bb = func.allocateBasicBlock();

  // Written high address first, so the pair has to swap the register order.
  bb->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{X0, DataType::k64bit},
      Stk{PhyLocation(-16, 64), DataType::k64bit});
  bb->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{X1, DataType::k64bit},
      Stk{PhyLocation(-24, 64), DataType::k64bit});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();
  runPostRegAllocPeephole(&func);

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 1);
  ASSERT_TRUE(instrs[0]->isLoadPair());
  EXPECT_EQ(static_cast<int32_t>(instrs[0]->getInput(0)->getConstant()), -24);
  EXPECT_EQ(instrs[0]->output()->getPhyRegister(), X1);
  EXPECT_EQ(instrs[0]->getInput(2)->getPhyRegister(), X0);
}

// ldp with a destination that is also its base is unpredictable, and the
// unmerged form would have fed the first load's result into the second's
// address, so this pair has to be left alone.
TEST_F(LIRPostAllocRewriteTest, LoadPairSkippedWhenDestinationIsBase) {
  Function func;
  auto* bb = func.allocateBasicBlock();

  bb->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{X2, DataType::k64bit},
      Ind(X2, static_cast<int32_t>(0)));
  bb->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{X3, DataType::k64bit},
      Ind(X2, static_cast<int32_t>(8)));

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();
  runPostRegAllocPeephole(&func);

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 2);
  EXPECT_FALSE(instrs[0]->isLoadPair());
  EXPECT_FALSE(instrs[1]->isLoadPair());
}

// Mirrors the profiled-frame update CurrentFrameAccessor::store emits: the
// seq store (higher address) comes first, then the frame store. The pair
// still forms with the lower address first.
TEST_F(LIRPostAllocRewriteTest, AdjacentIndirectStoresBecomeStorePair) {
  Function func;
  auto* bb = func.allocateBasicBlock();

  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd{X19, 0x60, DataType::k64bit},
      PhyReg{X0, DataType::k64bit});
  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd{X19, 0x58, DataType::k64bit},
      PhyReg{X1, DataType::k64bit});

  jit::codegen::Environ env;
  PostRegAllocRewrite rewrite(&func, &env);
  rewrite.run();
  runPostRegAllocPeephole(&func);

  auto instrs = collectInstrs(*bb);
  ASSERT_EQ(instrs.size(), 1);
  ASSERT_TRUE(instrs[0]->isStorePair());
  EXPECT_EQ(static_cast<int32_t>(instrs[0]->getInput(0)->getConstant()), 0x58);
  EXPECT_EQ(instrs[0]->getInput(1)->getPhyRegister(), X19);
  EXPECT_EQ(instrs[0]->getInput(2)->getPhyRegister(), X1);
  EXPECT_EQ(instrs[0]->getInput(3)->getPhyRegister(), X0);
}

#endif // CINDER_AARCH64

#if defined(CINDER_AARCH64)
TEST_F(LIRPostAllocRewriteTest, PairedSpillsUseSelectedFrameBase) {
  for (bool is_generator : {false, true}) {
    SCOPED_TRACE(is_generator);
    Function function;
    BasicBlock* block = function.allocateBasicBlock();
    block->allocateInstr(
        Opcode::kLoad, nullptr, OutPhyReg{X0}, Stk{PhyLocation{-16}});
    block->allocateInstr(
        Opcode::kLoad, nullptr, OutPhyReg{X1}, Stk{PhyLocation{-8}});

    runPostRegAllocPeephole(
        &function, FrameBaseConfig::getConfig(is_generator ? CO_GENERATOR : 0));
    ASSERT_EQ(block->instructions().size(), 1);
    const Instruction* pair = block->instructions().front().get();
    ASSERT_TRUE(pair->isLoadPair());
    EXPECT_EQ(pair->getInput(1)->getPhyRegister(), is_generator ? X27 : X29);
  }
}
#endif

} // namespace cinderx::jit::lir
