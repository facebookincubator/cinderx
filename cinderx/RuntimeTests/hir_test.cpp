// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/python.h"

#include <gtest/gtest.h>

#include "cinderx/Common/ref.h"
#include "cinderx/Common/util.h"
#include "cinderx/Interpreter/cinder_opcode.h"
#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/hir/builder.h"
#include "cinderx/Jit/hir/clean_cfg.h"
#include "cinderx/Jit/hir/dominance.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/hir/inliner.h"
#include "cinderx/Jit/hir/parser.h"
#include "cinderx/Jit/hir/phi_elimination.h"
#include "cinderx/Jit/hir/printer.h"
#include "cinderx/Jit/hir/refcount_insertion.h"
#include "cinderx/Jit/hir/simplify.h"
#include "cinderx/Jit/hir/ssa.h"
#include "cinderx/Jit/jit_rt.h"
#include "cinderx/Jit/pyjit.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <fmt/format.h>

#include <array>
#include <thread>

extern "C" {

#include "internal/pycore_intrinsics.h"

} // extern "C"

namespace cinderx {

using namespace cinderx::jit;
using namespace cinderx::jit::hir;

HIRPrinter fullPrinter() {
  return HIRPrinter{}.setFullSnapshots(true).setPointerFormat(
      PointerFormat::kStable);
}

using HIRPrinterTest = RuntimeTest;

TEST_F(HIRPrinterTest, PointerFormatIsLocalToPrinter) {
  int value = 0;
  auto type = Type::fromCPtr(&value);
  Environment env;
  auto dst = env.allocateRegister();
  dst->setType(type);
  BasicBlock block;
  auto instr = block.append<LoadConst>(dst, type);
  HIRPrinter stable_printer;
  stable_printer.setPointerFormat(PointerFormat::kStable);

  EXPECT_EQ(
      stable_printer.toString(*instr),
      "v0:CPtr[0xdeadbeef] = LoadConst<CPtr[0xdeadbeef]>");
  auto expected = fmt::format(
      "v0:CPtr[{0}] = LoadConst<CPtr[{0}]>", static_cast<const void*>(&value));
  EXPECT_EQ(HIRPrinter{}.toString(*instr), expected);
  EXPECT_EQ(
      type.toString(),
      fmt::format("CPtr[{}]", static_cast<const void*>(&value)));
  EXPECT_EQ(type, Type::fromCPtr(&value));

  stable_printer.setPointerFormat(PointerFormat::kAddress);
  EXPECT_EQ(stable_printer.toString(*instr), expected);
}

TEST_F(HIRPrinterTest, GuardTargetUsesSelectedPointerFormat) {
  auto target = Ref<>::steal(PyList_New(0));
  ASSERT_NE(target, nullptr);
  Environment env;
  auto src = env.allocateRegister();
  auto dst = env.allocateRegister();
  BasicBlock block;
  auto guard = block.append<GuardIs>(dst, target.get(), src);

  EXPECT_EQ(
      HIRPrinter{}.setPointerFormat(PointerFormat::kStable).toString(*guard),
      "v1 = GuardIs<0xdeadbeef> v0 {\n}");
  EXPECT_EQ(
      HIRPrinter{}.toString(*guard),
      fmt::format(
          "v1 = GuardIs<{}> v0 {{\n}}",
          static_cast<const void*>(target.get())));
  EXPECT_EQ(guard->target(), target.get());
}

TEST(BasicBlockTest, CanAppendInstrs) {
  Environment env;
  BasicBlock block;
  auto v0 = env.allocateRegister();
  block.append<LoadConst>(v0, TNoneType);
  block.append<Return>(v0);
  ASSERT_TRUE(block.getTerminator()->isReturn());
}

TEST(BasicBlockTest, CanIterateInstrs) {
  Environment env;
  BasicBlock block;
  auto v0 = env.allocateRegister();
  block.append<LoadConst>(v0, TNoneType);
  block.append<Return>(v0);

  auto it = block.begin();
  ASSERT_TRUE(it->isLoadConst());
  it++;
  ASSERT_TRUE(it->isReturn());
  it++;
  ASSERT_EQ(it, block.end());
}

TEST(BasicBlockTest, SplitAfterSplitsBlockAfterInstruction) {
  Environment env;
  CFG cfg;
  BasicBlock* head = cfg.allocateBlock();
  auto v0 = env.allocateRegister();
  head->append<LoadConst>(v0, TNoneType);
  Instr* load_const = head->getTerminator();
  head->append<Return>(v0);
  BasicBlock* tail = cfg.splitAfter(*load_const);
  ASSERT_NE(nullptr, head->getTerminator());
  EXPECT_TRUE(head->getTerminator()->isLoadConst());
  ASSERT_NE(nullptr, tail->getTerminator());
  EXPECT_TRUE(tail->getTerminator()->isReturn());
}

TEST(CFGIterTest, IteratingEmptyCFGReturnsEmptyTraversal) {
  CFG cfg;
  std::vector<BasicBlock*> traversal = cfg.getRPOTraversal();
  ASSERT_EQ(traversal.size(), 0);
}

TEST(CFGIterTest, IteratingSingleBlockCFGReturnsOneBlock) {
  Environment env;
  CFG cfg;
  BasicBlock* block = cfg.allocateBlock();
  cfg.entry_block = block;

  // Add a single instuction to the block
  block->append<Return>(env.allocateRegister());

  std::vector<BasicBlock*> traversal = cfg.getRPOTraversal();
  ASSERT_EQ(traversal.size(), 1) << "Incorrect number of blocks returned";
  ASSERT_EQ(traversal[0], block) << "Incorrect block returned";
}

TEST(CFGIterTest, VisitsBlocksOnlyOnce) {
  CFG cfg;
  BasicBlock* block = cfg.allocateBlock();
  cfg.entry_block = block;

  // The block loops on itself
  block->append<Branch>(block);

  std::vector<BasicBlock*> traversal = cfg.getRPOTraversal();
  ASSERT_EQ(traversal.size(), 1) << "Incorrect number of blocks returned";
  ASSERT_EQ(traversal[0], block) << "Incorrect block returned";
}

TEST(CFGIterTest, VisitsAllBranches) {
  Environment env;
  CFG cfg;
  BasicBlock* cond = cfg.allocateBlock();
  cfg.entry_block = cond;

  BasicBlock* true_block = cfg.allocateBlock();
  true_block->append<Return>(env.allocateRegister());

  BasicBlock* false_block = cfg.allocateBlock();
  false_block->append<Return>(env.allocateRegister());

  cond->append<CondBranch>(env.allocateRegister(), true_block, false_block);

  std::vector<BasicBlock*> traversal = cfg.getRPOTraversal();
  ASSERT_EQ(traversal.size(), 3) << "Incorrect number of blocks returned";
  ASSERT_EQ(traversal[0], cond) << "Should have visited cond block first";
  ASSERT_EQ(traversal[1], true_block)
      << "Should have visited true block second";
  ASSERT_EQ(traversal[2], false_block)
      << "Should have visited false block last";
}

TEST(CFGIterTest, VisitsLoops) {
  Environment env;
  CFG cfg;

  // Create the else block
  BasicBlock* outer_else = cfg.allocateBlock();
  outer_else->append<Return>(env.allocateRegister());

  // Create the inner loop
  BasicBlock* loop_cond = cfg.allocateBlock();
  BasicBlock* loop_body = cfg.allocateBlock();
  loop_body->append<Branch>(loop_cond);
  loop_cond->append<CondBranch>(env.allocateRegister(), loop_body, outer_else);

  // Create the outer conditional
  BasicBlock* outer_cond = cfg.allocateBlock();
  outer_cond->append<CondBranch>(env.allocateRegister(), loop_cond, outer_else);
  cfg.entry_block = outer_cond;

  std::vector<BasicBlock*> traversal = cfg.getRPOTraversal();
  ASSERT_EQ(traversal.size(), 4) << "Incorrect number of blocks returned";
  ASSERT_EQ(traversal[0], outer_cond) << "Should have visited outer cond first";
  ASSERT_EQ(traversal[1], loop_cond) << "Should have visited loop cond second";
  ASSERT_EQ(traversal[2], loop_body) << "Should have visited loop body third";
  ASSERT_EQ(traversal[3], outer_else) << "Should have visited else block last";
}

TEST(SplitCriticalEdgesTest, SplitsCriticalEdges) {
  auto hir_source = R"(
fun test {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 2> v0
  }
  bb 1 {
    v1 = LoadConst<NoneType>
    Branch<2>
  }
  bb 2 {
    v2 = Phi<0, 1> v0 v1
    CondBranch<3, 5> v2
  }
  bb 3 {
    Branch<5>
  }
  bb 5 {
    Return v2
  }
}
)";
  auto func = HIRParser{}.parseHIR(hir_source);
  ASSERT_NE(func, nullptr);
  ASSERT_TRUE(checkFunc(*func, std::cout));

  func->cfg.splitCriticalEdges();
  const char* expected_hir = R"(fun test {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 5> v0
  }

  bb 1 (preds 0) {
    v1 = LoadConst<NoneType>
    Branch<2>
  }

  bb 5 (preds 0) {
    Branch<2>
  }

  bb 2 (preds 1, 5) {
    v2 = Phi<1, 5> v1 v0
    CondBranch<3, 6> v2
  }

  bb 3 (preds 2) {
    Branch<5>
  }

  bb 6 (preds 2) {
    Branch<5>
  }

  bb 5 (preds 3, 6) {
    Return v2
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected_hir);
}

TEST(MergeLinearBlocksTest, DoesntModifySingleBlockLoops) {
  Function func;
  auto& cfg = func.cfg;

  cfg.entry_block = cfg.allocateBlock();
  cfg.entry_block->append<Branch>(cfg.entry_block);

  EXPECT_FALSE(mergeLinearBlocks(func));

  auto s = HIRPrinter().toString(cfg);
  const char* expected = R"(bb 0 (preds 0) {
  Branch<0>
}
)";
  ASSERT_EQ(s, expected);
}

TEST(MergeLinearBlocksTest, ReducesSimpleLoops) {
  Function func;
  auto& cfg = func.cfg;

  auto t1 = cfg.allocateBlock();
  cfg.entry_block = cfg.allocateBlock();
  cfg.entry_block->append<Branch>(t1);
  t1->append<Branch>(cfg.entry_block);

  EXPECT_TRUE(mergeLinearBlocks(func));

  auto s = HIRPrinter().toString(cfg);
  const char* expected = R"(bb 1 (preds 1) {
  Branch<1>
}
)";
  ASSERT_EQ(s, expected);
}

TEST(MergeLinearBlocksTest, MergesSimpleChain) {
  Function func;
  auto& cfg = func.cfg;
  auto& env = func.env;

  // This constructs a CFG that looks like
  //
  // entry -> t2 -> t1 -> exit
  //
  // Every block is linear, so they all collapse into the entry block.
  auto exit_block = cfg.allocateBlock();
  exit_block->append<Return>(env.allocateRegister());

  auto t1 = cfg.allocateBlock();
  t1->append<Branch>(exit_block);

  auto t2 = cfg.allocateBlock();
  t2->append<Branch>(t1);

  cfg.entry_block = cfg.allocateBlock();
  cfg.entry_block->append<Branch>(t2);

  EXPECT_EQ(func.domTree().immediateDominator(exit_block), t1);
  EXPECT_TRUE(mergeLinearBlocks(func));
  // The merged-away blocks are gone, so the cached dominator tree has to have
  // been invalidated.  Debug builds verify that when it's recomputed here.
  EXPECT_EQ(func.domTree().immediateDominator(cfg.entry_block), nullptr);

  auto s = HIRPrinter().toString(cfg);
  auto expected = R"(bb 3 {
  Return v0
}
)";
  ASSERT_EQ(s, expected);
}

TEST(MergeLinearBlocksTest, MergesChainsInsideLoops) {
  Function func;
  auto& cfg = func.cfg;
  auto& env = func.env;

  // This constructs a CFG that look like
  //
  //              entry
  //                |
  //   +--- true ---+--- false ---+
  //   |                          |
  //  exit                        1->2->3->4-+
  //                                 ^       |
  //                                 |       |
  //                                 +-------+
  //
  // Blocks 2, 3, and 4 form a linear chain and collapse into a single block
  // that loops back on itself.  Block 1 is a trampoline into that loop and
  // gets spliced out:
  //
  //              entry
  //                |
  //   +--- true ---+--- false ---+
  //   |                          |
  //  exit                        2--+
  //                              ^  |
  //                              |  |
  //                              +--+
  Register* v0 = env.allocateRegister();
  auto exit_block = cfg.allocateBlock();
  exit_block->append<Return>(v0);

  auto t1 = cfg.allocateBlock();
  auto t2 = cfg.allocateBlock();
  auto t3 = cfg.allocateBlock();
  auto t4 = cfg.allocateBlock();
  t1->append<Branch>(t2);
  t2->append<Branch>(t3);
  t3->append<Branch>(t4);
  t4->append<Branch>(t2);

  cfg.entry_block = cfg.allocateBlock();
  cfg.entry_block->append<CondBranch>(v0, exit_block, t1);

  EXPECT_TRUE(mergeLinearBlocks(func));

  auto after = HIRPrinter().toString(cfg);
  const char* expected = R"(bb 5 {
  CondBranch<0, 2> v0
}

bb 0 (preds 5) {
  Return v0
}

bb 2 (preds 2, 5) {
  Branch<2>
}
)";
  ASSERT_EQ(after, expected);
}

TEST(MergeLinearBlocksTest, UpdatesAllPredecessors) {
  Function func;
  auto& cfg = func.cfg;
  auto& env = func.env;

  // This constructs a CFG that look like
  //
  //              entry
  //                |
  //   +--- true ---+--- false ---+
  //   |                          |
  //   4                          3
  //   |                          |
  //   +----------->2<------------+
  //                |
  //                v
  //                1
  //                |
  //                v
  //               exit
  //
  // The 2 -> 1 -> exit chain collapses into block 2, and blocks 3 and 4 are
  // trampolines into it.  Splicing them out leaves entry with both sides of
  // its CondBranch going to block 2, so that folds down to a single block:
  //
  //              entry
  Register* v0 = env.allocateRegister();
  auto exit_block = cfg.allocateBlock();
  exit_block->append<Return>(v0);

  auto t1 = cfg.allocateBlock();
  t1->append<Branch>(exit_block);

  auto t2 = cfg.allocateBlock();
  t2->append<Branch>(t1);

  auto t3 = cfg.allocateBlock();
  t3->append<Branch>(t2);

  auto t4 = cfg.allocateBlock();
  t4->append<Branch>(t2);

  cfg.entry_block = cfg.allocateBlock();
  cfg.entry_block->append<CondBranch>(v0, t4, t3);

  EXPECT_TRUE(mergeLinearBlocks(func));

  auto after = HIRPrinter().toString(cfg);
  const char* expected = R"(bb 5 {
  Return v0
}
)";
  ASSERT_EQ(after, expected);
}

TEST(MergeLinearBlocksTest, MergesNonEmptyBlocks) {
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    Branch<1>
  }

  bb 1 {
    v1 = LoadConst<NoneType>
    Branch<2>
  }

  bb 2 {
    Return v1
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  EXPECT_TRUE(mergeLinearBlocks(*func));

  const char* expected = R"(fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    v1 = LoadConst<NoneType>
    Return v1
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

TEST(MergeLinearBlocksTest, CollapsesTrivialPhis) {
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    Branch<1>
  }

  bb 1 {
    v1 = Phi<0> v0
    Return v1
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  EXPECT_TRUE(mergeLinearBlocks(*func));

  // Phis can't live in the middle of a block, so the trivial Phi has to become
  // an Assign.
  const char* expected = R"(fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    v1 = Assign v0
    Return v1
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

TEST(MergeLinearBlocksTest, LeavesEntryBlockAlone) {
  // The entry block has a single predecessor here, but its instructions have
  // to run first so it can't be absorbed into that predecessor.
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 2> v0
  }

  bb 1 {
    v1 = LoadConst<NoneType>
    Branch<0>
  }

  bb 2 {
    Return v0
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);
  BasicBlock* entry = func->cfg.entry_block;

  EXPECT_FALSE(mergeLinearBlocks(*func));
  EXPECT_EQ(func->cfg.entry_block, entry);
}

TEST(MergeLinearBlocksTest, SplicesOutTrampolines) {
  // Block 1 can't absorb block 3 because block 2 jumps to it as well, but it
  // does nothing besides jump there so it can be spliced out.
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 2> v0
  }

  bb 1 {
    Branch<3>
  }

  bb 2 {
    v1 = LoadConst<NoneType>
    Branch<3>
  }

  bb 3 {
    Return v0
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  EXPECT_TRUE(mergeLinearBlocks(*func));

  const char* expected = R"(fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<3, 2> v0
  }

  bb 2 (preds 0) {
    v1 = LoadConst<NoneType>
    Branch<3>
  }

  bb 3 (preds 0, 2) {
    Return v0
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

TEST(MergeLinearBlocksTest, KeepsTrampolinesThatFeedPhis) {
  // Block 1 has to stay, it's what tells the Phi in block 3 to pick v1.
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 2> v0
  }

  bb 1 {
    Branch<3>
  }

  bb 2 {
    v1 = LoadConst<NoneType>
    Branch<3>
  }

  bb 3 {
    v2 = Phi<1, 2> v0 v1
    Return v2
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  EXPECT_FALSE(mergeLinearBlocks(*func));
}

TEST(MergeLinearBlocksTest, MergesThroughRedundantCondBranches) {
  // Both sides of the CondBranch go to the same block, which makes the two
  // blocks linear once the branch is folded.
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 1> v0
  }

  bb 1 {
    Return v0
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  EXPECT_TRUE(mergeLinearBlocks(*func));

  const char* expected = R"(fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    Return v0
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

TEST(MergeLinearBlocksTest, ReportsFoldedRedundantCondBranch) {
  // Block 3 has two predecessors, so folding the CondBranch in block 1 doesn't
  // let any blocks merge, but it still changes the CFG.
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 2> v0
  }

  bb 1 {
    v1 = LoadConst<NoneType>
    CondBranch<3, 3> v1
  }

  bb 2 {
    v2 = LoadConst<NoneType>
    Branch<3>
  }

  bb 3 {
    Return v0
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  EXPECT_TRUE(mergeLinearBlocks(*func));

  const char* expected = R"(fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 2> v0
  }

  bb 1 (preds 0) {
    v1 = LoadConst<NoneType>
    Branch<3>
  }

  bb 2 (preds 0) {
    v2 = LoadConst<NoneType>
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Return v0
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

TEST(RemoveUnreachableBlocks, RemovesTransitivelyUnreachableBlocks) {
  const char* hir = R"(
fun foo {
  bb 0 {
    Branch<1>
  }

  bb 2 {
    Branch<2>
  }

  bb 3 {
    Branch<2>
  }

  bb 1 {
    v0 = LoadConst<NoneType>
    Return v0
  }

  bb 12 {
    Branch<11>
  }

  bb 11 {
    v1 = LoadConst<NoneType>
    Return v1
  }

  bb 4 {
    Branch<2>
  }

  bb 10 {
    Branch<1>
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  removeUnreachableBlocks(*func);

  const char* expected = R"(fun foo {
  bb 0 {
    Branch<1>
  }

  bb 1 (preds 0) {
    v0 = LoadConst<NoneType>
    Return v0
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

TEST(RemoveUnreachableBlocks, FixesPhisOfReachableBlocks) {
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 3> v0
  }

  bb 1 {
    v1 = LoadConst<NoneType>
    Branch<3>
  }

  bb 2 {
    v2 = LoadConst<NoneType>
    Branch<3>
  }

  bb 3 {
    v3 = Phi<0, 1, 2> v0 v1 v2
    Return v3
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  removeUnreachableBlocks(*func);

  const char* expected = R"(fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    CondBranch<1, 3> v0
  }

  bb 1 (preds 0) {
    v1 = LoadConst<NoneType>
    Branch<3>
  }

  bb 3 (preds 0, 1) {
    v3 = Phi<0, 1> v0 v1
    Return v3
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

// Named apart from the CleanCFGTest suite that hir_tests/clean_cfg_test.txt
// registers, which uses its own fixture.
TEST(CleanCFGRunTest, ReportsRemovedUnreachableInstructions) {
  // Replacing the instructions with Unreachable leaves a single block, so
  // there are no blocks to merge or remove.
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<Bottom>
    Return v0
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);
  reflowTypes(*func);

  EXPECT_TRUE(CleanCFG{}.run(*func));

  const char* expected = R"(fun foo {
  bb 0 {
    Unreachable
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

// Named apart from the PhiEliminationTest suite that
// hir_tests/phi_elimination_test.txt registers, which uses its own fixture.
TEST(PhiEliminationRunTest, ReportsMergedBlocks) {
  // There are no Phis to eliminate, but the pass still merges the two blocks.
  const char* hir = R"(
fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    Branch<1>
  }

  bb 1 {
    Return v0
  }
}
)";

  std::unique_ptr<Function> func = HIRParser{}.parseHIR(hir);
  ASSERT_NE(func, nullptr);

  EXPECT_TRUE(PhiElimination{}.run(*func));

  const char* expected = R"(fun foo {
  bb 0 {
    v0 = LoadConst<NoneType>
    Return v0
  }
}
)";
  EXPECT_EQ(HIRPrinter{}.toString(*func), expected);
}

template <class T>
Ref<> toByteString(T&& data) {
  auto sp = std::span{data};
  return Ref<>::steal(PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(sp.data()), sp.size_bytes()));
}

class HIRBuildTest : public RuntimeTest {
 public:
  template <class T>
  std::unique_ptr<Function> build_test(
      T&& bc,
      const std::vector<PyObject*>& locals /* borrowed */) {
    Ref<> bytecode = toByteString(std::span{std::forward<T>(bc)});
    assert(bytecode.get());
    const int nlocals = locals.size();

    auto filename = Ref<>::steal(PyUnicode_FromString("filename"));
    auto funcname = Ref<>::steal(PyUnicode_FromString("funcname"));
    auto consts = Ref<>::steal(PyTuple_New(nlocals));
    auto varnames = Ref<>::steal(PyTuple_New(nlocals));
    for (int i = 0; i < nlocals; i++) {
      PyObject* local = locals.at(i);
      Py_INCREF(local);
      PyTuple_SET_ITEM(consts.get(), i, local);
      PyTuple_SET_ITEM(
          varnames.get(),
          i,
          PyUnicode_FromString(fmt::format("param{}", i).c_str()));
    }

    auto empty_tuple = Ref<>::steal(PyTuple_New(0));
    auto empty_bytes = Ref<>::steal(PyBytes_FromString(""));
    auto code = Ref<PyCodeObject>::steal(PyUnstable_Code_New(
        /*argcount=*/1,
        /*kwonlyargcount*/ 0,
        /*nlocals=*/nlocals,
        /*stacksize=*/0,
        /*flags=*/0,
        bytecode,
        consts,
        /*names=*/empty_tuple,
        varnames,
        /*freevars=*/empty_tuple,
        /*cellvars=*/empty_tuple,
        filename,
        funcname,
        /*_unused_qualname=*/funcname,
        /*firstlineno=*/0,
        /*linetable=*/empty_bytes,
        /*_unused_exceptiontable=*/empty_bytes));
    assert(code != nullptr);

    auto func =
        Ref<PyFunctionObject>::steal(PyFunction_New(code, MakeGlobals()));
    assert(func != nullptr);

    return buildHIR(func);
  }
};

TEST_F(HIRBuildTest, GetLength) {
  //  0 LOAD_FAST  0
  //  2 GET_LENGTH
  //  4 RETURN_VALUE
  uint8_t bc[] = {LOAD_FAST, 0, GET_LEN, 0, RETURN_VALUE, 0};
  std::unique_ptr<Function> irfunc = build_test(bc, {Py_None});

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    v2 = TagIfDeferred v0
    Snapshot {
      CurInstrOffset 0
      Locals<1> v2
    }
    v3 = GetLength v2 {
      FrameState {
        CurInstrOffset 2
        Locals<1> v2
        Stack<1> v2
      }
    }
    Snapshot {
      CurInstrOffset 4
      Locals<1> v2
      Stack<2> v2 v3
    }
    v4 = Assign v2
    Return v3
  }
}
)";
#else
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<1> v0
    }
    v2 = GetLength v0 {
      FrameState {
        CurInstrOffset 2
        Locals<1> v0
        Stack<1> v0
      }
    }
    Snapshot {
      CurInstrOffset 4
      Locals<1> v0
      Stack<2> v0 v2
    }
    v3 = Assign v0
    Return v2
  }
}
)";
#endif
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

#if PY_VERSION_HEX < 0x030E0000
TEST_F(HIRBuildTest, LoadAssertionError) {
  // No LOAD_ASSERTION_ERROR on 3.14 and later
  //  0 LOAD_ASSERTION_ERROR
  //  2 RETURN_VALUE
  uint8_t bc[] = {LOAD_ASSERTION_ERROR, 0, RETURN_VALUE, 0};
  Ref<> bytecode = toByteString(bc);
  ASSERT_NE(bytecode.get(), nullptr);
  auto filename = Ref<>::steal(PyUnicode_FromString("filename"));
  auto funcname = Ref<>::steal(PyUnicode_FromString("funcname"));
  auto empty_tuple = Ref<>::steal(PyTuple_New(0));
  auto empty_bytes = Ref<>::steal(PyBytes_FromString(""));
  auto code = Ref<PyCodeObject>::steal(PyUnstable_Code_New(
      /*argcount=*/0,
      /*kwonlyargcount=*/0,
      /*nlocals=*/0,
      /*stacksize=*/0,
      /*flags=*/0,
      bytecode,
      /*consts=*/empty_tuple,
      /*names=*/empty_tuple,
      /*varnames=*/empty_tuple,
      /*freevars=*/empty_tuple,
      /*cellvars=*/empty_tuple,
      filename,
      funcname,
      /*_unused_qualname=*/funcname,
      /*firstlineno=*/0,
      /*linetable=*/empty_bytes,
      /*_unused_exceptiontable=*/empty_bytes));
  ASSERT_NE(code.get(), nullptr);

  auto func = Ref<PyFunctionObject>::steal(PyFunction_New(code, MakeGlobals()));
  ASSERT_NE(func.get(), nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(func));

  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
    }
    v1 = LoadConst<ImmortalTypeExact[AssertionError:obj]>
    Return v1
  }
}
)";
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}
#endif

TEST_F(HIRBuildTest, SetUpdate) {
  //  0 LOAD_FAST    0
  //  2 LOAD_FAST    1
  //  4 LOAD_FAST    2
  //  6 SET_UPDATE   1
  //  8 ROT_TWO
  //  10 POP_TOP
  //  12 RETURN_VALUE
  uint8_t bc[] = {
      LOAD_FAST,
      0,
      LOAD_FAST,
      1,
      LOAD_FAST,
      2,
      SET_UPDATE,
      1,

      SWAP,
      2,
      POP_TOP,
      0,
      RETURN_VALUE,
      0,
  };
  Ref<> bytecode = toByteString(bc);
  ASSERT_NE(bytecode.get(), nullptr);
  auto filename = Ref<>::steal(PyUnicode_FromString("filename"));
  auto funcname = Ref<>::steal(PyUnicode_FromString("funcname"));
  auto empty_tuple = Ref<>::steal(PyTuple_New(0));
  auto param0 = Ref<>::steal(PyUnicode_FromString("param0"));
  auto param1 = Ref<>::steal(PyUnicode_FromString("param1"));
  auto param2 = Ref<>::steal(PyUnicode_FromString("param2"));
  auto varnames =
      Ref<>::steal(PyTuple_Pack(3, param0.get(), param1.get(), param2.get()));
  auto empty_bytes = Ref<>::steal(PyBytes_FromString(""));
  auto code = Ref<PyCodeObject>::steal(PyUnstable_Code_New(
      /*argcount=*/3,
      /*kwonlyargcount=*/0,
      /*nlocals=*/3,
      /*stacksize=*/0,
      /*flags=*/0,
      bytecode,
      /*consts=*/empty_tuple,
      /*names=*/empty_tuple,
      varnames,
      /*freevars=*/empty_tuple,
      /*cellvars=*/empty_tuple,
      filename,
      funcname,
      /*_unused_qualname=*/funcname,
      /*firstlineno=*/0,
      /*linetable=*/empty_bytes,
      /*_unused_exceptiontable=*/empty_bytes));
  ASSERT_NE(code.get(), nullptr);

  auto func = Ref<PyFunctionObject>::steal(PyFunction_New(code, MakeGlobals()));
  ASSERT_NE(func.get(), nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(func));

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadArg<1; "param1">
    v2 = LoadArg<2; "param2">
    v3 = LoadCurrentFunc
    LoadFrame
    v4 = TagIfDeferred v0
    v5 = TagIfDeferred v1
    v6 = TagIfDeferred v2
    Snapshot {
      CurInstrOffset 0
      Locals<3> v4 v5 v6
    }
    v7 = SetUpdate v5 v6 {
      FrameState {
        CurInstrOffset 6
        Locals<3> v4 v5 v6
        Stack<2> v4 v5
      }
    }
    Snapshot {
      CurInstrOffset 8
      Locals<3> v4 v5 v6
      Stack<2> v4 v5
    }
    Return v5
  }
}
)";
#else
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadArg<1; "param1">
    v2 = LoadArg<2; "param2">
    v3 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<3> v0 v1 v2
    }
    v4 = SetUpdate v1 v2 {
      FrameState {
        CurInstrOffset 6
        Locals<3> v0 v1 v2
        Stack<2> v0 v1
      }
    }
    Snapshot {
      CurInstrOffset 8
      Locals<3> v0 v1 v2
      Stack<2> v0 v1
    }
    Return v1
  }
}
)";
#endif
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

class EdgeCaseTest : public RuntimeTest {};

TEST_F(EdgeCaseTest, IgnoreUnreachableLoops) {
  //  0 LOAD_CONST    0
  //  2 RETURN_VALUE
  //
  //  4 LOAD_CONST    0
  //  6 RETURN_VALUE
  //  8 JUMP_ABSOLUTE 4
  uint8_t bc[] = {
      LOAD_CONST,
      0,
      RETURN_VALUE,
      0,
      LOAD_CONST,
      0,
      RETURN_VALUE,
      0,
      JUMP_BACKWARD,
      2,
#if PY_VERSION_HEX >= 0x030E0000
      // inline-cache slot for 3.14+
      0,
      0
#endif
  };
  Ref<> bytecode = toByteString(bc);
  ASSERT_NE(bytecode.get(), nullptr);
  auto filename = Ref<>::steal(PyUnicode_FromString("filename"));
  auto funcname = Ref<>::steal(PyUnicode_FromString("funcname"));
  auto consts = Ref<>::steal(PyTuple_New(1));
  Py_INCREF(Py_None);
  PyTuple_SET_ITEM(consts.get(), 0, Py_None);
  auto empty_tuple = Ref<>::steal(PyTuple_New(0));
  auto empty_bytes = Ref<>::steal(PyBytes_FromString(""));
  auto code = Ref<PyCodeObject>::steal(PyUnstable_Code_New(
      /*argcount=*/0,
      /*kwonlyargcount=*/0,
      /*nlocals=*/0,
      /*stacksize=*/0,
      /*flags=*/0,
      bytecode,
      consts,
      /*names=*/empty_tuple,
      /*varnames=*/empty_tuple,
      /*freevars=*/empty_tuple,
      /*cellvars=*/empty_tuple,
      filename,
      funcname,
      /*_unused_qualname=*/funcname,
      /*firstlineno=*/0,
      /*linetable=*/empty_bytes,
      /*_unused_exceptiontable=*/empty_bytes));
  ASSERT_NE(code.get(), nullptr);

  auto func = Ref<PyFunctionObject>::steal(PyFunction_New(code, MakeGlobals()));
  ASSERT_NE(func.get(), nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(func));
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
    }
    v1 = LoadConst<ImmortalNoneType>
    Return v1
  }
}
)";
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

TEST_F(EdgeCaseTest, JumpBackwardNoInterrupt) {
  //  0 LOAD_CONST    0
  //  2 RETURN_VALUE
  //
  //  4 LOAD_CONST    0
  //  6 RETURN_VALUE
  //  8 JUMP_ABSOLUTE 4
  uint8_t bc[] = {
      LOAD_CONST,
      0,
      RETURN_VALUE,
      0,
      LOAD_CONST,
      0,
      RETURN_VALUE,
      0,
      JUMP_BACKWARD_NO_INTERRUPT,
      2,
  };
  Ref<> bytecode = toByteString(bc);
  ASSERT_NE(bytecode.get(), nullptr);
  auto filename = Ref<>::steal(PyUnicode_FromString("filename"));
  auto funcname = Ref<>::steal(PyUnicode_FromString("funcname"));
  auto consts = Ref<>::steal(PyTuple_New(1));
  Py_INCREF(Py_None);
  PyTuple_SET_ITEM(consts.get(), 0, Py_None);
  auto empty_tuple = Ref<>::steal(PyTuple_New(0));
  auto empty_bytes = Ref<>::steal(PyBytes_FromString(""));
  auto code = Ref<PyCodeObject>::steal(PyUnstable_Code_New(
      /*argcount=*/0,
      /*kwonlyargcount=*/0,
      /*nlocals=*/0,
      /*stacksize=*/0,
      /*flags=*/0,
      bytecode,
      consts,
      /*names=*/empty_tuple,
      /*varnames=*/empty_tuple,
      /*freevars=*/empty_tuple,
      /*cellvars=*/empty_tuple,
      filename,
      funcname,
      /*_unused_qualname=*/funcname,
      /*firstlineno=*/0,
      /*linetable=*/empty_bytes,
      /*_unused_exceptiontable=*/empty_bytes));
  ASSERT_NE(code.get(), nullptr);

  auto func = Ref<PyFunctionObject>::steal(PyFunction_New(code, MakeGlobals()));
  ASSERT_NE(func.get(), nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(func));
  ASSERT_NE(irfunc.get(), nullptr);
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
    }
    v1 = LoadConst<ImmortalNoneType>
    Return v1
  }
}
)";
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

class CppInlinerTest : public RuntimeTest {};

TEST_F(CppInlinerTest, ConstructorInitializerIsNotInlined) {
  const char* pycode = R"(
class C:
  __slots__ = ("value",)

  def __init__(self, *, value):
    self.value = value

def test(value):
  return C(value=value)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
  ASSERT_NE(irfunc, nullptr);
  Compiler::runPasses(*irfunc, PassConfig::kAll);

  bool has_alloc = false;
  bool has_initializer_call = false;
  for (const BasicBlock& block : irfunc->cfg.blocks) {
    for (const Instr& instr : block) {
      has_alloc |= instr.isTpAlloc();
      if (instr.isVectorCall()) {
        const auto& call = instr.as<VectorCall>();
        has_initializer_call |= (call.flags() & CallFlags::NoInline) &&
            (call.flags() & CallFlags::KwArgs);
      }
    }
  }
  EXPECT_TRUE(has_alloc);
  EXPECT_TRUE(has_initializer_call);
  EXPECT_EQ(irfunc->inline_function_stats.num_inlined_functions, 0);
}

TEST_F(CppInlinerTest, ConstructorInitializerWithDefaultsIsNotInlined) {
  const char* pycode = R"(
class C:
  __slots__ = ("value",)

  def __init__(self, value=1):
    self.value = value

def test():
  return C()
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
  ASSERT_NE(irfunc, nullptr);
  Compiler::runPasses(*irfunc, PassConfig::kAll);

  bool has_alloc = false;
  bool has_initializer_call = false;
  for (const BasicBlock& block : irfunc->cfg.blocks) {
    for (const Instr& instr : block) {
      has_alloc |= instr.isTpAlloc();
      if (instr.isVectorCall()) {
        has_initializer_call |=
            instr.as<VectorCall>().flags() & CallFlags::NoInline;
      }
    }
  }
  EXPECT_TRUE(has_alloc);
  EXPECT_TRUE(has_initializer_call);
  EXPECT_EQ(irfunc->inline_function_stats.num_inlined_functions, 0);
}

TEST_F(HIRPrinterTest, VectorCallNoInlineRoundTrip) {
  const char* source = R"(fun test {
  bb 0 {
    v0 = LoadArg<0>
    v1 = LoadArg<1>
    v2 = VectorCall<1, kwnames, static, noinline> v0 v1 {
      FrameState {
        CurInstrOffset 0
      }
    }
    Return v2
  }
}
)";
  std::unique_ptr<Function> irfunc = HIRParser{}.parseHIR(source);
  ASSERT_NE(irfunc, nullptr);
  EXPECT_EQ(fullPrinter().toString(*irfunc), source);
}

class CppInlinerAnnotationTest : public CppInlinerTest {
 public:
  void SetUp() override {
    CppInlinerTest::SetUp();
    saved_config_ = getConfig();
    getMutableConfig().emit_type_annotation_guards = true;
  }

  void TearDown() override {
    getMutableConfig() = saved_config_;
    CppInlinerTest::TearDown();
  }

 private:
  Config saved_config_;
};

class LoadAttrSimplifyTest : public RuntimeTest {};

TEST_F(LoadAttrSimplifyTest, SlowPathLoadAttrPreservesName) {
#if PY_VERSION_HEX >= 0x030E0000 && !defined(Py_GIL_DISABLED)
  const char* pycode = R"(
class C:
  def __init__(self):
    self.foo = 42

INSTANCE = C()

def test():
  return INSTANCE.foo
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr) << "Failed compiling func";
  std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
  ASSERT_NE(irfunc, nullptr);

  SSAify{}.run(*irfunc);
  Simplify{}.run(*irfunc);

  const LoadAttr* slow_load = nullptr;
  for (BasicBlock* block : irfunc->cfg.getRPOTraversal()) {
    for (Instr& instr : *block) {
      if (instr.isLoadAttr() && instr.as<LoadAttr>().alreadyOptimized()) {
        ASSERT_EQ(slow_load, nullptr);
        slow_load = &instr.as<LoadAttr>();
      }
    }
  }

  ASSERT_NE(slow_load, nullptr);
  EXPECT_STREQ(PyUnicode_AsUTF8(slow_load->name()), "foo");
#else
  SKIP("Split-dict slow-path LoadAttr is only emitted on GIL 3.14+");
#endif
}

class PrimitiveBoxSimplifyTest : public RuntimeTest {};

TEST_F(PrimitiveBoxSimplifyTest, BoxOfMaxUInt64ConstantHasUnsignedValue) {
  const char* hir_source = R"(fun test {
  bb 0 {
    v0 = LoadConst<CUInt64[-1]>
    v1 = PrimitiveBox<CUInt64> v0
    Return v1
  }
}
)";
  std::unique_ptr<Function> irfunc = HIRParser{}.parseHIR(hir_source);
  ASSERT_NE(irfunc, nullptr);
  reflowTypes(*irfunc);
  Simplify{}.run(*irfunc);

  Type result_type = TBottom;
  for (const Instr& instr : *irfunc->cfg.entry_block) {
    if (instr.isReturn()) {
      result_type = instr.getOperand(0)->type();
    }
  }
  ASSERT_TRUE(result_type.hasObjectSpec()) << result_type;
  auto expected = Ref<>::steal(PyLong_FromUnsignedLongLong(UINT64_MAX));
  ASSERT_NE(expected, nullptr);
  EXPECT_EQ(
      PyObject_RichCompareBool(result_type.objectSpec(), expected, Py_EQ), 1);
}

void expectInlinedMethodRewrite(
    const Function& irfunc,
    bool has_instance_dict_guard = false) {
  // In prefork-model builds ensurePreloader() cannot create preloaders on
  // demand, so the LoadMethod is eliminated to a direct VectorCall but the
  // callee is never inlined.
  EXPECT_EQ(
      irfunc.inline_function_stats.num_inlined_functions,
      kPreforkModel ? 0 : 1);
  bool has_direct_vector_call = false;
  bool has_exact_type_guard = false;
  bool has_inline_values_check = false;
  bool has_combined_dict_check = false;
  for (const BasicBlock& block : irfunc.cfg.blocks) {
    for (const Instr& instr : block) {
      EXPECT_FALSE(instr.isLoadMethod());
      EXPECT_FALSE(instr.isCallMethod());
      if (instr.isVectorCall()) {
        const auto& call = static_cast<const VectorCall&>(instr);
        has_direct_vector_call = call.func()->instr()->isLoadConst() &&
            call.func()->type().hasValueSpec(TFunc);
      } else if (instr.isGuardType()) {
        Type target = static_cast<const GuardType&>(instr).target();
        if (target != TDictExact) {
          has_exact_type_guard = target.isExact();
        }
      } else if (instr.isCompareBool()) {
        has_combined_dict_check =
            static_cast<const CompareBool&>(instr).op() == CompareOp::kNotIn;
      } else if (instr.isLoadField()) {
        const std::string name = static_cast<const LoadField&>(instr).name();
        has_inline_values_check |=
            name == "inline_values.valid" || name == "__dict__";
      }
    }
  }
  EXPECT_EQ(has_direct_vector_call, kPreforkModel);
  EXPECT_TRUE(has_exact_type_guard);
  EXPECT_EQ(has_inline_values_check, has_instance_dict_guard);
  EXPECT_FALSE(has_combined_dict_check);
}

void expectMethodCallRemainsGeneric(const Function& irfunc) {
  bool has_load_method = false;
  bool has_call_method = false;
  for (const BasicBlock& block : irfunc.cfg.blocks) {
    for (const Instr& instr : block) {
      has_load_method |= instr.isLoadMethod();
      has_call_method |= instr.isCallMethod();
    }
  }
  EXPECT_TRUE(has_load_method);
  EXPECT_TRUE(has_call_method);
}

TEST_F(CppInlinerTest, RewriteMethodOnExactGlobalInstance) {
  if constexpr (kFreeThreadedBuild) {
    SKIP(
        "Mutable-type LoadMethod elimination is disabled in free-threaded "
        "builds");
  }

  const char* pycode = R"(
class C:
  __slots__ = ()

  def method(self, x):
    return x + 1

INSTANCE = C()

def test(x):
  return INSTANCE.method(x)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr) << "Failed compiling func";
  std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAll);

  expectInlinedMethodRewrite(*irfunc);
}

TEST_F(CppInlinerTest, RewriteMethodOnExactGlobalInstanceWithSharedKeys) {
#if defined(ENABLE_SHARED_KEYS_TYPE_MODIFIED) || PY_VERSION_HEX >= 0x03100000
  if constexpr (kFreeThreadedBuild) {
    SKIP(
        "Mutable-type LoadMethod elimination is disabled in free-threaded "
        "builds");
  }

  const char* pycode = R"(
class C:
  def method(self, x):
    return x + 1

INSTANCE = C()

def test(x):
  return INSTANCE.method(x)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr) << "Failed compiling func";
  std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAll);

  expectInlinedMethodRewrite(*irfunc, true);
#else
  SKIP("Shared-key changes do not notify type watchers");
#endif
}

TEST_F(CppInlinerTest, DoNotRewriteMethodWithFullSharedKeys) {
#if PY_VERSION_HEX >= 0x030E0000
  const char* pycode = R"(
class C:
  def fill(self):
    self.attr_00 = 0
    self.attr_01 = 1
    self.attr_02 = 2
    self.attr_03 = 3
    self.attr_04 = 4
    self.attr_05 = 5
    self.attr_06 = 6
    self.attr_07 = 7
    self.attr_08 = 8
    self.attr_09 = 9
    self.attr_10 = 10
    self.attr_11 = 11
    self.attr_12 = 12
    self.attr_13 = 13
    self.attr_14 = 14
    self.attr_15 = 15
    self.attr_16 = 16
    self.attr_17 = 17
    self.attr_18 = 18
    self.attr_19 = 19
    self.attr_20 = 20
    self.attr_21 = 21
    self.attr_22 = 22
    self.attr_23 = 23
    self.attr_24 = 24
    self.attr_25 = 25
    self.attr_26 = 26
    self.attr_27 = 27
    self.attr_28 = 28
    self.attr_29 = 29

  def method(self, x):
    return x + 1

INSTANCE = C()

def test(x):
  return INSTANCE.method(x)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr) << "Failed compiling func";
  std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAll);

  expectMethodCallRemainsGeneric(*irfunc);
#else
  SKIP("Static instance attributes do not prefill shared keys");
#endif
}

TEST_F(CppInlinerTest, DoNotRewriteMutableMethodDuringThreadedCompile) {
  const char* pycode = R"(
class C:
  __slots__ = ()

  def method(self, x):
    return x + 1

INSTANCE = C()

def test(x):
  return INSTANCE.method(x)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr) << "Failed compiling func";
  std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
  ASSERT_NE(irfunc, nullptr);

  {
    ThreadedCompileContext threaded_compile;
    threaded_compile.releaseGil();
    Compiler::runPasses(*irfunc, PassConfig::kAll);
  }

  expectMethodCallRemainsGeneric(*irfunc);
}

TEST_F(
    CppInlinerAnnotationTest,
    CodeChangedReentrantlyDuringThreadedPreloadIsNotInlined) {
#if PY_VERSION_HEX >= 0x030E0000
  const char* pycode = R"(
swaps = 0

def replacement(x, y):
  return x + y

def change_code():
  global swaps
  swaps += 1
  callee.__code__ = replacement.__code__
  return int

def callee(x: change_code()):
  return x + 1

def test(x):
  return callee(x)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  BorrowedRef<PyFunctionObject> callee{getGlobal("callee")};
  Ref<PyCodeObject> original_code =
      Ref<PyCodeObject>::create(callee->func_code);
  std::unique_ptr<Preloader> preloader = Preloader::make(
      hir::PreloadUnit{pyfunc}, makeFrameReifier(pyfunc->func_code));
  ASSERT_NE(preloader, nullptr);
  std::unique_ptr<Function> irfunc = hir::buildHIR(*preloader);
  ASSERT_NE(irfunc, nullptr);

  {
    ThreadedCompileContext threaded_compile;
    threaded_compile.releaseGil();
    Compiler::runPasses(*irfunc, PassConfig::kAll);
  }

  EXPECT_EQ(irfunc->inline_function_stats.num_inlined_functions, 1);
  EXPECT_TRUE(isIntEquals(getGlobal("swaps"), 1));
  BorrowedRef<PyFunctionObject> replacement{getGlobal("replacement")};
  EXPECT_EQ(callee->func_code, replacement->func_code);
  Preloader* original_preloader = preloaderManager().find(
      CompilationKey{
          original_code, callee->func_builtins, callee->func_globals});
  ASSERT_NE(original_preloader, nullptr);
  EXPECT_EQ(original_preloader->code(), original_code);
  EXPECT_EQ(preloaderManager().find(CompilationKey{callee}), nullptr);
#else
  SKIP("Deferred annotations require Python 3.14+");
#endif
}

TEST_F(
    CppInlinerAnnotationTest,
    MethodChangedReentrantlyDuringPreloadInvalidatesRewrite) {
#if PY_VERSION_HEX >= 0x030E0000
  if constexpr (kFreeThreadedBuild) {
    SKIP(
        "Mutable-type LoadMethod elimination is disabled in "
        "free-threaded builds");
  }

  const char* pycode = R"(
swaps = 0

class C:
  __slots__ = ()

def replacement(self, x):
  return x + 100

def change_method():
  global swaps
  swaps += 1
  C.method = replacement
  return int

def original(self, x: change_method()):
  return x + 1

C.method = original
INSTANCE = C()

def test(x):
  return INSTANCE.method(x)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  std::unique_ptr<Preloader> preloader = Preloader::make(
      hir::PreloadUnit{pyfunc}, makeFrameReifier(pyfunc->func_code));
  ASSERT_NE(preloader, nullptr);
  std::unique_ptr<Function> irfunc = hir::buildHIR(*preloader);
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAll);

  EXPECT_EQ(irfunc->inline_function_stats.num_inlined_functions, 1);
  EXPECT_TRUE(isIntEquals(getGlobal("swaps"), 1));
  Ref<> current_method =
      Ref<>::steal(PyObject_GetAttrString(getGlobal("C"), "method"));
  EXPECT_EQ(current_method, getGlobal("replacement"));
#else
  SKIP("Deferred annotations require Python 3.14+");
#endif
}

TEST_F(
    CppInlinerAnnotationTest,
    MethodProofInvalidatedWhenPreloadCallbackRaises) {
#if PY_VERSION_HEX >= 0x030E0000
  if constexpr (kFreeThreadedBuild) {
    SKIP(
        "Mutable-type LoadMethod elimination is disabled in "
        "free-threaded builds");
  }

  const char* pycode = R"(
class C:
  __slots__ = ()

def replacement(self, x):
  return x + 100

def change_method_and_raise():
  C.method = replacement
  raise RuntimeError("annotation failed")

def original(self, x: change_method_and_raise()):
  return x + 1

C.method = original
INSTANCE = C()

def test(x):
  return INSTANCE.method(x)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  std::unique_ptr<Preloader> preloader = Preloader::make(
      hir::PreloadUnit{pyfunc}, makeFrameReifier(pyfunc->func_code));
  ASSERT_NE(preloader, nullptr);
  std::unique_ptr<Function> irfunc = hir::buildHIR(*preloader);
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAll);

  EXPECT_EQ(irfunc->inline_function_stats.num_inlined_functions, 0);
  Ref<> current_method =
      Ref<>::steal(PyObject_GetAttrString(getGlobal("C"), "method"));
  EXPECT_EQ(current_method, getGlobal("replacement"));
#else
  SKIP("Deferred annotations require Python 3.14+");
#endif
}

TEST_F(
    CppInlinerAnnotationTest,
    MethodProofInvalidatedWhenPreloadChangesMethodAndCode) {
#if PY_VERSION_HEX >= 0x030E0000
  if constexpr (kFreeThreadedBuild) {
    SKIP(
        "Mutable-type LoadMethod elimination is disabled in "
        "free-threaded builds");
  }

  const char* pycode = R"(
class C:
  __slots__ = ()

def replacement(self, x, y):
  return x + y

def change_method_and_code():
  C.method = replacement
  original.__code__ = replacement.__code__
  return int

def original(self, x: change_method_and_code()):
  return x + 1

C.method = original
INSTANCE = C()

def test(x):
  return INSTANCE.method(x)
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  std::unique_ptr<Preloader> preloader = Preloader::make(
      hir::PreloadUnit{pyfunc}, makeFrameReifier(pyfunc->func_code));
  ASSERT_NE(preloader, nullptr);
  std::unique_ptr<Function> irfunc = hir::buildHIR(*preloader);
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAll);

  EXPECT_EQ(irfunc->inline_function_stats.num_inlined_functions, 1);
  Ref<> current_method =
      Ref<>::steal(PyObject_GetAttrString(getGlobal("C"), "method"));
  EXPECT_EQ(current_method, getGlobal("replacement"));
#else
  SKIP("Deferred annotations require Python 3.14+");
#endif
}

TEST_F(CppInlinerTest, ScheduleJitCompileDefersDuringThreadedCompile) {
  const char* pycode = R"(
def helper():
  return 1
)";
  Ref<PyFunctionObject> func(compileAndGet(pycode, "helper"));
  ASSERT_NE(func, nullptr);

  auto saved_calls = getConfig().compile_after_n_calls;
  getMutableConfig().compile_after_n_calls = 0;
  bool scheduled;
  {
    ThreadedCompileContext threaded_compile;
    scheduled = scheduleJitCompile(*moduleState(), func);
  }
  getMutableConfig().compile_after_n_calls = saved_calls;
  EXPECT_FALSE(scheduled);
}

TEST_F(CppInlinerTest, ChangingCalleeFunctionCodeCausesDeopt) {
  const char* pycode = R"(
def other():
  return 2

other_code = other.__code__

def g():
  return 1

def f():
  return g()
)";
  // Compile f
  Ref<PyObject> pyfunc(compileAndGet(pycode, "f"));
  ASSERT_NE(pyfunc, nullptr) << "Failed compiling func";
  // Call f
  auto empty_tuple = Ref<>::steal(PyTuple_New(0));
  auto call_result1 =
      Ref<>::steal(PyObject_Call(pyfunc, empty_tuple, /*kwargs=*/nullptr));
  EXPECT_TRUE(isIntEquals(call_result1, 1));
  // Set __code__
  Ref<PyObject> other_code(getGlobal("other_code"));
  ASSERT_NE(other_code, nullptr) << "Failed to get other_code global";
  int result = PyObject_SetAttrString(pyfunc, "__code__", other_code);
  ASSERT_NE(result, -1) << "Failed to set __code__";
  // Call f again
  auto call_result2 =
      Ref<>::steal(PyObject_Call(pyfunc, empty_tuple, /*kwargs=*/nullptr));
  EXPECT_TRUE(isIntEquals(call_result2, 2));
}

class Pep523InlinerTest : public CppInlinerTest {
 public:
  void SetUp() override {
    CppInlinerTest::SetUp();
    saved_config_ = getConfig();
  }

  void TearDown() override {
    getMutableConfig() = saved_config_;
    CppInlinerTest::TearDown();
  }

 private:
  Config saved_config_;
};

TEST_F(Pep523InlinerTest, InlinedCallIsGuardedOnEvalFrameHook) {
  if constexpr (kPreforkModel) {
    SKIP(
        "Prefork builds cannot preload the callee on demand, so nothing "
        "is inlined");
  }

  const char* pycode = R"(
def callee(x):
  return x + 1

def test(x):
  return callee(x)
)";

  for (bool pep523_only : {false, true}) {
    getMutableConfig().pep523_only = pep523_only;

    Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
    ASSERT_NE(pyfunc, nullptr) << "Failed compiling func";
    std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
    ASSERT_NE(irfunc, nullptr);

    Compiler::runPasses(*irfunc, PassConfig::kAll);

    ASSERT_EQ(irfunc->inline_function_stats.num_inlined_functions, 1);

    const LoadInd* guard_load = nullptr;
    const PrimitiveCompare* guard_compare = nullptr;
    const CondBranch* guard_branch = nullptr;
    const VectorCall* preserved_call = nullptr;
    size_t phi_count = 0;
    for (const BasicBlock& block : irfunc->cfg.blocks) {
      for (const Instr& instr : block) {
        if (instr.isLoadInd()) {
          const auto& load = static_cast<const LoadInd&>(instr);
          if (load.addr() == rt::evalFrameFuncSlot()) {
            EXPECT_EQ(guard_load, nullptr);
            guard_load = &load;
            EXPECT_EQ(load.type(), TCPtr);
          }
        } else if (instr.isPrimitiveCompare()) {
          const auto& compare = static_cast<const PrimitiveCompare&>(instr);
          if (guard_load != nullptr &&
              compare.op() == PrimitiveCompareOp::kNotEqual &&
              compare.left() == guard_load->output()) {
            EXPECT_EQ(guard_compare, nullptr);
            guard_compare = &compare;
            const Instr* rhs_def = compare.right()->instr();
            ASSERT_NE(rhs_def, nullptr);
            ASSERT_TRUE(rhs_def->isLoadConst());
            EXPECT_EQ(
                static_cast<const LoadConst*>(rhs_def)->type(),
                Type::fromCPtr(rt::unhookedEvalFrameFunc()));
          }
        } else if (instr.isCondBranch()) {
          const auto& branch = static_cast<const CondBranch&>(instr);
          if (guard_compare != nullptr &&
              branch.getOperand(0) == guard_compare->output()) {
            EXPECT_EQ(guard_branch, nullptr);
            guard_branch = &branch;
          }
        } else if (instr.isVectorCall()) {
          EXPECT_EQ(preserved_call, nullptr);
          preserved_call = static_cast<const VectorCall*>(&instr);
        } else if (instr.isPhi()) {
          phi_count++;
        }
      }
    }

    if (pep523_only) {
      ASSERT_NE(guard_load, nullptr)
          << "PEP 523-only mode should check the eval frame hook";
      ASSERT_NE(guard_compare, nullptr);
      ASSERT_NE(guard_branch, nullptr);
      ASSERT_NE(preserved_call, nullptr)
          << "The original call should be kept for the hooked path";
      EXPECT_GE(phi_count, 1u);
      // The hooked (true) branch must execute the original call, not the
      // inlined body.
      bool slow_branch_calls = false;
      for (const Instr& instr : *guard_branch->true_bb()) {
        slow_branch_calls |= instr.isVectorCall();
      }
      EXPECT_TRUE(slow_branch_calls);
    } else {
      EXPECT_EQ(guard_load, nullptr);
      EXPECT_EQ(preserved_call, nullptr)
          << "Without PEP 523-only mode the call should be fully inlined";
    }
  }
}

class LoadGlobalGuardTest : public RuntimeTest {
 public:
  std::unordered_map<Opcode, int> opcodeCounts(const Function& irfunc) {
    std::unordered_map<Opcode, int> counts;
    for (BasicBlock* block :
         irfunc.cfg.getPostOrderTraversal(irfunc.cfg.entry_block)) {
      for (Instr& instr : *block) {
        counts[instr.opcode()]++;
      }
    }
    return counts;
  }
};

// A global holding a function is pinned to its exact value, because that is
// what lets the compiler inline through it.
TEST_F(LoadGlobalGuardTest, FunctionGlobalIsPinnedToItsValue) {
  const char* pycode = R"(
def callee():
  return 1

def test():
  return callee()
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  auto irfunc = buildHIR(pyfunc);
  ASSERT_NE(irfunc, nullptr);

  auto counts = opcodeCounts(*irfunc);
  EXPECT_EQ(counts[Opcode::kLoadGlobalCached], 1);
  EXPECT_EQ(counts[Opcode::kGuardIs], 1);
  EXPECT_EQ(counts[Opcode::kGuardType], 0);
  EXPECT_EQ(counts[Opcode::kGuard], 0);
}

// The name following a LOAD_GLOBAL description is a borrowed co_names
// element; setDescr() must record it in the Environment so the
// CodeRuntime keeps it alive for as long as the compiled code can render
// the description.
TEST_F(LoadGlobalGuardTest, PinnedGlobalDescrNameIsKeptAliveByEnv) {
  const char* pycode = R"(
def callee():
  return 1

def test():
  return callee()
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  auto irfunc = buildHIR(pyfunc);
  ASSERT_NE(irfunc, nullptr);

  const DeoptBase* guard = nullptr;
  for (const BasicBlock& block : irfunc->cfg.blocks) {
    for (const Instr& instr : block) {
      if (instr.isGuardIs()) {
        guard = instr.asDeoptBase();
      }
    }
  }
  ASSERT_NE(guard, nullptr);
  EXPECT_EQ(guard->descr(), DeoptDescr::kLoadGlobal);
  EXPECT_EQ(guard->descrString(), "LOAD_GLOBAL: callee");
  BorrowedRef<> name = guard->descrName();
  ASSERT_NE(name, nullptr);
  EXPECT_TRUE(irfunc->env.references().contains(name));
}

// A guard with no explicit description still carries the kind for its
// opcode, so DeoptMetadata never needs the opcode to render it.
TEST_F(LoadGlobalGuardTest, UndescribedGuardCarriesOpcodeDescr) {
  const char* pycode = R"(
FLAG = False

def test():
  return FLAG
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  auto irfunc = buildHIR(pyfunc);
  ASSERT_NE(irfunc, nullptr);

  const DeoptBase* guard = nullptr;
  const DeoptBase* guard_type = nullptr;
  for (const BasicBlock& block : irfunc->cfg.blocks) {
    for (const Instr& instr : block) {
      if (instr.isGuard()) {
        guard = instr.asDeoptBase();
      } else if (instr.isGuardType()) {
        guard_type = instr.asDeoptBase();
      }
    }
  }
  ASSERT_NE(guard, nullptr);
  EXPECT_EQ(guard->descr(), DeoptDescr::kOpcodeGuard);
  EXPECT_EQ(guard->descrString(), "Guard");
  ASSERT_NE(guard_type, nullptr);
  EXPECT_EQ(guard_type->descr(), DeoptDescr::kOpcodeGuardType);
  EXPECT_EQ(guard_type->descrString(), "GuardType");
}

// A global holding data is not pinned: rebinding it is ordinary Python and
// must not deopt. Its type is still guarded, so type-driven rewrites keep
// working.
TEST_F(LoadGlobalGuardTest, DataGlobalGuardsTypeNotValue) {
  const char* pycode = R"(
FLAG = False

def test():
  return FLAG
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  auto irfunc = buildHIR(pyfunc);
  ASSERT_NE(irfunc, nullptr);

  auto counts = opcodeCounts(*irfunc);
  EXPECT_EQ(counts[Opcode::kLoadGlobalCached], 1);
  EXPECT_EQ(counts[Opcode::kGuardIs], 0);
  // Guard, not CheckVar: an unbound global must deopt so the interpreter
  // raises NameError rather than UnboundLocalError.
  EXPECT_EQ(counts[Opcode::kGuard], 1);
  EXPECT_EQ(counts[Opcode::kCheckVar], 0);
  EXPECT_EQ(counts[Opcode::kGuardType], 1);
}

class ImportCacheHIRTest : public LoadGlobalGuardTest {
 public:
  // How the single `from` member of an import, if any, is guarded.
  enum class FromMember {
    kNone,
    // Identity-pinned with a GuardIs.
    kPinned,
    // Only checked for being bound, with a Guard.
    kGuarded,
  };

  void expectCachedImportShape(
      BorrowedRef<PyFunctionObject> pyfunc,
      int expected_loads,
      int expected_import_name_guards,
      FromMember from_member) {
    std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
    ASSERT_NE(irfunc, nullptr);

    bool has_from_member = from_member != FromMember::kNone;
    bool pinned = from_member == FromMember::kPinned;
    auto counts = opcodeCounts(*irfunc);
    EXPECT_EQ(counts[Opcode::kLoadGlobalCached], expected_loads);
    EXPECT_EQ(
        counts[Opcode::kGuardIs],
        expected_import_name_guards + (has_from_member ? 1 : 0) +
            (pinned ? 1 : 0));
    EXPECT_EQ(counts[Opcode::kGuard], has_from_member && !pinned ? 1 : 0);
    EXPECT_EQ(counts[Opcode::kImportName], 0);
    EXPECT_EQ(counts[Opcode::kEagerImportName], 0);
    EXPECT_EQ(counts[Opcode::kImportFrom], 0);

    int import_name_guards = 0;
    int import_from_module_guards = 0;
    int import_from_member_pins = 0;
    int import_from_member_guards = 0;
    for (const BasicBlock& block : irfunc->cfg.blocks) {
      const FrameState* snapshot = nullptr;
      for (const Instr& instr : block) {
        if (instr.isSnapshot()) {
          snapshot = static_cast<const Snapshot&>(instr).frameState();
          continue;
        }
        const DeoptBase* deopt = instr.asDeoptBase();
        if (deopt == nullptr) {
          continue;
        }
        if (instr.isGuardIs() &&
            (deopt->descr() == DeoptDescr::kImportName ||
             deopt->descr() == DeoptDescr::kImportNameFull ||
             deopt->descr() == DeoptDescr::kImportNameReturned)) {
          ASSERT_NE(snapshot, nullptr);
          EXPECT_EQ(snapshot->stack.size(), 2);
          import_name_guards++;
        } else if (
            instr.isGuardIs() &&
            deopt->descr() == DeoptDescr::kImportFromModule) {
          ASSERT_NE(snapshot, nullptr);
          EXPECT_EQ(snapshot->stack.size(), 1);
          import_from_module_guards++;
        } else if (
            instr.isGuardIs() && deopt->descr() == DeoptDescr::kImportFrom) {
          ASSERT_NE(snapshot, nullptr);
          EXPECT_EQ(snapshot->stack.size(), 1);
          import_from_member_pins++;
        } else if (
            instr.isGuard() && deopt->descr() == DeoptDescr::kImportFrom) {
          ASSERT_NE(deopt->frameState(), nullptr);
          EXPECT_EQ(deopt->frameState()->stack.size(), 1);
          import_from_member_guards++;
        }
      }
    }
    EXPECT_EQ(import_name_guards, expected_import_name_guards);
    EXPECT_EQ(import_from_module_guards, has_from_member ? 1 : 0);
    EXPECT_EQ(import_from_member_pins, pinned ? 1 : 0);
    EXPECT_EQ(import_from_member_guards, has_from_member && !pinned ? 1 : 0);
  }

  void expectGenericImport(BorrowedRef<PyFunctionObject> pyfunc) {
    std::unique_ptr<Function> irfunc(buildHIR(pyfunc));
    ASSERT_NE(irfunc, nullptr);

    auto counts = opcodeCounts(*irfunc);
    EXPECT_EQ(counts[Opcode::kLoadGlobalCached], 0);
    EXPECT_EQ(counts[Opcode::kGuardIs], 0);
    EXPECT_EQ(
        counts[Opcode::kImportName] + counts[Opcode::kEagerImportName], 1);
  }

  bool hasBytecodeOpcode(BorrowedRef<PyFunctionObject> pyfunc, int opcode) {
    for (const auto& instr : BytecodeInstructionBlock{pyfunc->func_code}) {
      if (instr.opcode() == opcode) {
        return true;
      }
    }
    return false;
  }
};

TEST_F(ImportCacheHIRTest, EligibleImportNameUsesCachedGuardsAndSnapshot) {
  const char* pycode = R"(
import dis
import types

def template():
  import types
  return types

code = bytearray(template.__code__.co_code)
for instr in dis.get_instructions(template):
  if instr.opname in ("IMPORT_NAME", "EAGER_IMPORT_NAME"):
    code[instr.offset] = dis.opmap["IMPORT_NAME"]
test = type(template)(template.__code__.replace(co_code=bytes(code)), globals())
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);
  ASSERT_TRUE(hasBytecodeOpcode(pyfunc, IMPORT_NAME));

  expectCachedImportShape(pyfunc, 2, 2, FromMember::kNone);
}

TEST_F(ImportCacheHIRTest, DottedImportGuardsFullAndReturnedModules) {
  const char* pycode = R"(
import xml.etree

def test():
  import xml.etree
  return xml
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);

  expectCachedImportShape(pyfunc, 3, 3, FromMember::kNone);
}

TEST_F(ImportCacheHIRTest, ImportFromPinsTypeMember) {
  const char* pycode = R"(
import types

def test():
  from types import SimpleNamespace
  return SimpleNamespace
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);

  expectCachedImportShape(pyfunc, 3, 2, FromMember::kPinned);
}

TEST_F(ImportCacheHIRTest, ImportFromPinsFunctionMember) {
  const char* pycode = R"(
import types

def test():
  from types import new_class
  return new_class
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);

  expectCachedImportShape(pyfunc, 3, 2, FromMember::kPinned);
}

TEST_F(ImportCacheHIRTest, ImportFromGuardsDataMember) {
  const char* pycode = R"(
import os

def test():
  from os import sep
  return sep
)";
  Ref<PyFunctionObject> pyfunc(compileAndGet(pycode, "test"));
  ASSERT_NE(pyfunc, nullptr);

  expectCachedImportShape(pyfunc, 3, 2, FromMember::kGuarded);
}

#if PY_VERSION_HEX < 0x030F0000
TEST_F(ImportCacheHIRTest, EagerImportNameAndFromUseCachedGuardsAndSnapshots) {
  const char* pycode = R"(
import dis
import types

def import_template():
  import types
  return types

def from_template():
  from types import SimpleNamespace
  return SimpleNamespace

def make_eager(func):
  code = bytearray(func.__code__.co_code)
  for instr in dis.get_instructions(func):
    if instr.opname == "IMPORT_NAME":
      code[instr.offset] = dis.opmap["EAGER_IMPORT_NAME"]
  return type(func)(func.__code__.replace(co_code=bytes(code)), globals())

has_eager_import_name = "EAGER_IMPORT_NAME" in dis.opmap
if has_eager_import_name:
  eager_import = make_eager(import_template)
  eager_from = make_eager(from_template)
)";
  runCode(pycode);
  if (getGlobal("has_eager_import_name") != Py_True) {
    SKIP("Requires EAGER_IMPORT_NAME");
  }
  Ref<PyFunctionObject> eager_import(getGlobal("eager_import"));
  Ref<PyFunctionObject> eager_from(getGlobal("eager_from"));
  ASSERT_TRUE(hasBytecodeOpcode(eager_import, EAGER_IMPORT_NAME));
  ASSERT_TRUE(hasBytecodeOpcode(eager_from, EAGER_IMPORT_NAME));

  expectCachedImportShape(eager_import, 2, 2, FromMember::kNone);
  expectCachedImportShape(eager_from, 3, 2, FromMember::kPinned);
}
#endif

TEST_F(ImportCacheHIRTest, CustomAndRelativeImportsRemainGeneric) {
  const char* pycode = R"(
def replacement_import(*args, **kwargs):
  return None

def template():
  import types

custom = type(template)(
    template.__code__,
    {"__builtins__": {"__import__": replacement_import}},
)

def relative():
  from . import missing
)";
  runCode(pycode);
  Ref<PyFunctionObject> custom(getGlobal("custom"));
  Ref<PyFunctionObject> relative(getGlobal("relative"));

  expectGenericImport(custom);
  expectGenericImport(relative);
}

#if PY_VERSION_HEX >= 0x030F0000
TEST_F(ImportCacheHIRTest, LazyImportRemainsGeneric) {
  const char* pycode = R"(
import dis

def template():
  import types

code = bytearray(template.__code__.co_code)
for instr in dis.get_instructions(template):
  if instr.opname == "IMPORT_NAME":
    code[instr.offset + 1] = (instr.arg & ~3) | 1
lazy = type(template)(template.__code__.replace(co_code=bytes(code)), globals())
)";
  runCode(pycode);
  Ref<PyFunctionObject> lazy(getGlobal("lazy"));

  expectGenericImport(lazy);
}
#endif

class HIRCloneTest : public RuntimeTest {};

TEST_F(HIRCloneTest, CanCloneInstrs) {
  Environment env;
  auto v0 = env.allocateRegister();
  std::unique_ptr<Instr> load_const(
      LoadConst::create(v0, Type::fromObject(Py_False)));
  std::unique_ptr<Instr> new_load(load_const->clone());
  ASSERT_TRUE(new_load->isLoadConst());
  EXPECT_TRUE(
      static_cast<LoadConst*>(new_load.get())->type() ==
      static_cast<LoadConst*>(load_const.get())->type());
  EXPECT_NE(load_const, new_load);
  EXPECT_EQ(load_const->output()->instr(), load_const.get());
  EXPECT_EQ(new_load->output()->instr(), load_const.get());
}

TEST_F(HIRCloneTest, CanCloneBranches) {
  Environment env;
  CFG cfg;
  BasicBlock* from = cfg.allocateBlock();
  BasicBlock* to = cfg.allocateBlock();
  cfg.entry_block = from;
  from->append<Branch>(to);
  Instr* branch = from->getTerminator();
  std::unique_ptr<Instr> new_branch(branch->clone());
  ASSERT_TRUE(new_branch->isBranch());
  EXPECT_EQ(branch->block(), from);
  EXPECT_EQ(new_branch->block(), nullptr);

  Edge* orig_edge = static_cast<Branch*>(branch)->edge(0);
  // Make sure that the two edges are different pointers with the same fields
  Edge* dup_edge = static_cast<Branch*>(new_branch.get())->edge(0);
  EXPECT_NE(orig_edge, dup_edge);

  EXPECT_EQ(orig_edge->from(), dup_edge->from());
  EXPECT_TRUE(from->outEdges().contains(orig_edge));
  EXPECT_TRUE(from->outEdges().contains(dup_edge));

  EXPECT_EQ(orig_edge->to(), dup_edge->to());
  EXPECT_TRUE(to->inEdges().contains(orig_edge));
  EXPECT_TRUE(to->inEdges().contains(dup_edge));
}

TEST_F(HIRCloneTest, CanCloneBorrwedRefFields) {
  Environment env;
  auto v0 = env.allocateRegister();
  auto name = Ref<>::steal(PyUnicode_FromString("test"));
  std::unique_ptr<Instr> check(CheckVar::create(v0, v0, name));
  std::unique_ptr<Instr> new_check(check->clone());
  ASSERT_TRUE(new_check->isCheckVar());
  BorrowedRef<> orig_name = static_cast<CheckVar*>(check.get())->name();
  BorrowedRef<> dup_name = static_cast<CheckVar*>(new_check.get())->name();
  EXPECT_EQ(orig_name, dup_name);
}

TEST_F(HIRCloneTest, CanCloneVariadicOpInstr) {
  Environment env;
  auto out = env.allocateRegister();
  auto v0 = env.allocateRegister();

  // Create a CallStatic with no arguments
  std::unique_ptr<Instr> call_static_no_args(
      CallStatic::create(0, out, nullptr, Type::fromObject(Py_None), "f"));
  std::unique_ptr<Instr> new_call_static_no_args(call_static_no_args->clone());
  ASSERT_NE(call_static_no_args.get(), new_call_static_no_args.get());
  ASSERT_TRUE(new_call_static_no_args->isCallStatic());

  CallStatic* orig_call = static_cast<CallStatic*>(call_static_no_args.get());
  CallStatic* dup_call =
      static_cast<CallStatic*>(new_call_static_no_args.get());
  EXPECT_EQ(orig_call->addr(), dup_call->addr());
  EXPECT_EQ(orig_call->retType(), dup_call->retType());

  // Create a CallStatic with one argument
  std::unique_ptr<Instr> call_static_one_arg(
      CallStatic::create(1, out, nullptr, Type::fromObject(Py_None), "f", v0));
  std::unique_ptr<Instr> new_call_static_one_arg(call_static_one_arg->clone());
  ASSERT_NE(call_static_one_arg.get(), new_call_static_one_arg.get());
  ASSERT_TRUE(new_call_static_one_arg->isCallStatic());

  orig_call = static_cast<CallStatic*>(call_static_one_arg.get());
  dup_call = static_cast<CallStatic*>(new_call_static_one_arg.get());
  EXPECT_EQ(orig_call->addr(), dup_call->addr());
  EXPECT_EQ(orig_call->retType(), dup_call->retType());
  EXPECT_EQ(orig_call->getOperand(0), dup_call->getOperand(0));

  // Create a CallStatic with two arguments
  std::unique_ptr<Instr> call_static_two_args(
      CallStatic::create(
          2, out, nullptr, Type::fromObject(Py_None), "f", v0, v0));
  std::unique_ptr<Instr> new_call_static_two_args(
      call_static_two_args->clone());
  ASSERT_NE(call_static_two_args.get(), new_call_static_two_args.get());
  ASSERT_TRUE(new_call_static_two_args->isCallStatic());

  orig_call = static_cast<CallStatic*>(call_static_two_args.get());
  dup_call = static_cast<CallStatic*>(new_call_static_two_args.get());
  EXPECT_EQ(orig_call->addr(), dup_call->addr());
  EXPECT_EQ(orig_call->retType(), dup_call->retType());
  EXPECT_EQ(orig_call->getOperand(0), dup_call->getOperand(0));
  EXPECT_EQ(orig_call->getOperand(1), dup_call->getOperand(1));
}

TEST_F(HIRCloneTest, CanCloneDeoptBase) {
  const char* hir = R"(fun jittestmodule:test {
  bb 0 {
    Snapshot {
      CurInstrOffset 0
      Locals<1> v0
    }
    v1 = LoadConst<ImmortalLongExact[1]>
    v0 = Assign v1
    v2 = LoadGlobal<0; "foo"> {
      FrameState {
        CurInstrOffset 6
        Locals<1> v0
      }
    }
    Snapshot {
      CurInstrOffset 6
      Locals<1> v0
      Stack<1> v2
    }
    Return v2
  }
}
)";
  auto irfunc = HIRParser().parseHIR(hir);
  ASSERT_NE(irfunc, nullptr);
  ASSERT_TRUE(checkFunc(*irfunc, std::cout));
  reflowTypes(*irfunc);
  RefcountInsertion().run(*irfunc);
  const char* expected = R"(fun jittestmodule:test {
  bb 0 {
    v1:ImmortalLongExact[1] = LoadConst<ImmortalLongExact[1]>
    v2:Object = LoadGlobal<0> {
      LiveValues<1> unc:v1
      FrameState {
        CurInstrOffset 6
        Locals<1> v1
      }
    }
    Return v2
  }
}
)";
  ASSERT_EQ(fullPrinter().toString(*irfunc), expected);
  BasicBlock* bb0 = irfunc->cfg.entry_block;
  Instr& load_global = *(++(bb0->rbegin()));
  ASSERT_TRUE(load_global.isLoadGlobal());

  std::unique_ptr<Instr> dup_load(load_global.clone());
  ASSERT_TRUE(dup_load->isLoadGlobal());

  LoadGlobal* orig = static_cast<LoadGlobal*>(&load_global);
  LoadGlobal* dup = static_cast<LoadGlobal*>(dup_load.get());

  EXPECT_EQ(orig->output(), dup->output());
  EXPECT_EQ(orig->nameIdx(), dup->nameIdx());

  FrameState* orig_fs = orig->frameState();
  FrameState* dup_fs = dup->frameState();
  // Should not be pointer equal, but have equal contents
  EXPECT_NE(orig_fs, dup_fs);
  EXPECT_EQ(*orig_fs, *dup_fs);

  // Should have equal contents
  EXPECT_EQ(orig->liveRegs(), dup->liveRegs());
}

TEST_F(HIRBuildTest, MatchMapping) {
  uint8_t bc[] = {LOAD_FAST, 0, MATCH_MAPPING, 0, RETURN_VALUE, 0};
  std::unique_ptr<Function> irfunc = build_test(bc, {Py_None});

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    v2 = TagIfDeferred v0
    Snapshot {
      CurInstrOffset 0
      Locals<1> v2
    }
    v3 = LoadField<ob_type@24, Type, borrowed> v2
    v4 = LoadField<tp_flags@184, CUInt64, borrowed> v3
    v5 = LoadConst<CUInt64[64]>
    v6 = IntBinaryOp<And> v4 v5
    CondBranch<1, 2> v6
  }

  bb 1 (preds 0) {
    v7 = LoadConst<ImmortalBool[True]>
    Branch<3>
  }

  bb 2 (preds 0) {
    v7 = LoadConst<ImmortalBool[False]>
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Snapshot {
      CurInstrOffset 4
      Locals<1> v2
      Stack<2> v2 v7
    }
    v8 = Assign v2
    Return v7
  }
}
)";
#elif PY_VERSION_HEX >= 0x030E0000
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<1> v0
    }
    v2 = LoadField<ob_type@8, Type, borrowed> v0
    v3 = LoadField<tp_flags@168, CUInt64, borrowed> v2
    v4 = LoadConst<CUInt64[64]>
    v5 = IntBinaryOp<And> v3 v4
    CondBranch<1, 2> v5
  }

  bb 1 (preds 0) {
    v6 = LoadConst<ImmortalBool[True]>
    Branch<3>
  }

  bb 2 (preds 0) {
    v6 = LoadConst<ImmortalBool[False]>
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Snapshot {
      CurInstrOffset 4
      Locals<1> v0
      Stack<2> v0 v6
    }
    v7 = Assign v0
    Return v6
  }
}
)";
#elif PY_VERSION_HEX >= 0x030C0000
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<1> v0
    }
    v2 = LoadField<ob_type@8, Type, borrowed> v0
    v3 = LoadField<tp_flags@168, CUInt64, borrowed> v2
    v4 = LoadConst<CUInt64[64]>
    v5 = IntBinaryOp<And> v3 v4
    CondBranch<1, 2> v5
  }

  bb 1 (preds 0) {
    v6 = LoadConst<ImmortalBool[True]>
    Branch<3>
  }

  bb 2 (preds 0) {
    v6 = LoadConst<ImmortalBool[False]>
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Snapshot {
      CurInstrOffset 4
      Locals<1> v0
      Stack<2> v0 v6
    }
    v7 = Assign v0
    Return v6
  }
}
)";
#endif
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

TEST_F(HIRBuildTest, MatchSequence) {
  uint8_t bc[] = {LOAD_FAST, 0, MATCH_SEQUENCE, 0, RETURN_VALUE, 0};
  std::unique_ptr<Function> irfunc = build_test(bc, {Py_None});

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    v2 = TagIfDeferred v0
    Snapshot {
      CurInstrOffset 0
      Locals<1> v2
    }
    v3 = LoadField<ob_type@24, Type, borrowed> v2
    v4 = LoadField<tp_flags@184, CUInt64, borrowed> v3
    v5 = LoadConst<CUInt64[32]>
    v6 = IntBinaryOp<And> v4 v5
    CondBranch<1, 2> v6
  }

  bb 1 (preds 0) {
    v7 = LoadConst<ImmortalBool[True]>
    Branch<3>
  }

  bb 2 (preds 0) {
    v7 = LoadConst<ImmortalBool[False]>
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Snapshot {
      CurInstrOffset 4
      Locals<1> v2
      Stack<2> v2 v7
    }
    v8 = Assign v2
    Return v7
  }
}
)";
#elif PY_VERSION_HEX >= 0x030E0000
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<1> v0
    }
    v2 = LoadField<ob_type@8, Type, borrowed> v0
    v3 = LoadField<tp_flags@168, CUInt64, borrowed> v2
    v4 = LoadConst<CUInt64[32]>
    v5 = IntBinaryOp<And> v3 v4
    CondBranch<1, 2> v5
  }

  bb 1 (preds 0) {
    v6 = LoadConst<ImmortalBool[True]>
    Branch<3>
  }

  bb 2 (preds 0) {
    v6 = LoadConst<ImmortalBool[False]>
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Snapshot {
      CurInstrOffset 4
      Locals<1> v0
      Stack<2> v0 v6
    }
    v7 = Assign v0
    Return v6
  }
}
)";
#elif PY_VERSION_HEX >= 0x030C0000
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<1> v0
    }
    v2 = LoadField<ob_type@8, Type, borrowed> v0
    v3 = LoadField<tp_flags@168, CUInt64, borrowed> v2
    v4 = LoadConst<CUInt64[32]>
    v5 = IntBinaryOp<And> v3 v4
    CondBranch<1, 2> v5
  }

  bb 1 (preds 0) {
    v6 = LoadConst<ImmortalBool[True]>
    Branch<3>
  }

  bb 2 (preds 0) {
    v6 = LoadConst<ImmortalBool[False]>
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Snapshot {
      CurInstrOffset 4
      Locals<1> v0
      Stack<2> v0 v6
    }
    v7 = Assign v0
    Return v6
  }
}
)";
#endif
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

TEST_F(HIRBuildTest, MatchKeys) {
  uint8_t bc[] = {LOAD_FAST, 0, LOAD_FAST, 1, MATCH_KEYS, 0, RETURN_VALUE, 0};
  std::unique_ptr<Function> irfunc = build_test(bc, {Py_None, Py_None});

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v2 = LoadCurrentFunc
    LoadFrame
    v3 = TagIfDeferred v0
    Snapshot {
      CurInstrOffset 0
      Locals<2> v3 v1
    }
    v4 = MatchKeys v3 v1 {
      FrameState {
        CurInstrOffset 4
        Locals<2> v3 v1
        Stack<2> v3 v1
      }
    }
    v5 = LoadConst<ImmortalNoneType>
    v6 = PrimitiveCompare<Equal> v4 v5
    CondBranch<1, 2> v6
  }

  bb 1 (preds 0) {
    v4 = RefineType<NoneType> v4
    Branch<3>
  }

  bb 2 (preds 0) {
    v4 = RefineType<TupleExact> v4
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Snapshot {
      CurInstrOffset 6
      Locals<2> v3 v1
      Stack<3> v3 v1 v4
    }
    v7 = Assign v3
    v8 = Assign v1
    Return v4
  }
}
)";
#else
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v2 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<2> v0 v1
    }
    v3 = MatchKeys v0 v1 {
      FrameState {
        CurInstrOffset 4
        Locals<2> v0 v1
        Stack<2> v0 v1
      }
    }
    v4 = LoadConst<ImmortalNoneType>
    v5 = PrimitiveCompare<Equal> v3 v4
    CondBranch<1, 2> v5
  }

  bb 1 (preds 0) {
    v3 = RefineType<NoneType> v3
    Branch<3>
  }

  bb 2 (preds 0) {
    v3 = RefineType<TupleExact> v3
    Branch<3>
  }

  bb 3 (preds 1, 2) {
    Snapshot {
      CurInstrOffset 6
      Locals<2> v0 v1
      Stack<3> v0 v1 v3
    }
    v6 = Assign v0
    v7 = Assign v1
    Return v3
  }
}
)";
#endif
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

TEST_F(HIRBuildTest, ListExtend) {
  uint8_t bc[] = {LOAD_FAST, 0, LOAD_FAST, 1, LIST_EXTEND, 1, RETURN_VALUE, 0};
  std::unique_ptr<Function> irfunc = build_test(bc, {Py_None, Py_None});

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v2 = LoadCurrentFunc
    LoadFrame
    v3 = TagIfDeferred v0
    Snapshot {
      CurInstrOffset 0
      Locals<2> v3 v1
    }
    v4 = ListExtend v3 v1 {
      FrameState {
        CurInstrOffset 4
        Locals<2> v3 v1
        Stack<1> v3
      }
    }
    Snapshot {
      CurInstrOffset 6
      Locals<2> v3 v1
      Stack<1> v3
    }
    Return v3
  }
}
)";
#else
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v2 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<2> v0 v1
    }
    v3 = ListExtend v0 v1 {
      FrameState {
        CurInstrOffset 4
        Locals<2> v0 v1
        Stack<1> v0
      }
    }
    Snapshot {
      CurInstrOffset 6
      Locals<2> v0 v1
      Stack<1> v0
    }
    Return v0
  }
}
)";
#endif
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

TEST_F(HIRBuildTest, ListToTuple) {
  uint8_t bc[] = {
      LOAD_FAST, 0, CALL_INTRINSIC_1, INTRINSIC_LIST_TO_TUPLE, RETURN_VALUE, 0};
  std::unique_ptr<Function> irfunc = build_test(bc, {Py_None});

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    v2 = TagIfDeferred v0
    Snapshot {
      CurInstrOffset 0
      Locals<1> v2
    }
    v3 = CallIntrinsic<INTRINSIC_LIST_TO_TUPLE> v2
    v3 = CheckExc v3 {
      FrameState {
        CurInstrOffset 2
        Locals<1> v2
      }
    }
    Snapshot {
      CurInstrOffset 4
      Locals<1> v2
      Stack<1> v3
    }
    Return v3
  }
}
)";
#elif PY_VERSION_HEX >= 0x030E0000
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<1> v0
    }
    v2 = CallIntrinsic<INTRINSIC_LIST_TO_TUPLE> v0
    v2 = CheckExc v2 {
      FrameState {
        CurInstrOffset 2
        Locals<1> v0
      }
    }
    Snapshot {
      CurInstrOffset 4
      Locals<1> v0
      Stack<1> v2
    }
    Return v2
  }
}
)";
#else
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v1 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<1> v0
    }
    v2 = CallIntrinsic<6> v0
    v2 = CheckExc v2 {
      FrameState {
        CurInstrOffset 2
        Locals<1> v0
      }
    }
    Snapshot {
      CurInstrOffset 4
      Locals<1> v0
      Stack<1> v2
    }
    Return v2
  }
}
)";
#endif
  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

TEST_F(HIRBuildTest, LoadFastAndClear) {
  uint8_t bc[] = {
      LOAD_FAST_AND_CLEAR, 1, LOAD_FAST_CHECK, 0, POP_TOP, 0, RETURN_VALUE, 0};

  std::unique_ptr<Function> irfunc = build_test(bc, {Py_None, Py_None});

#if PY_VERSION_HEX >= 0x030E0000 && defined(Py_GIL_DISABLED)
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v2 = LoadCurrentFunc
    LoadFrame
    v3 = TagIfDeferred v0
    Snapshot {
      CurInstrOffset 0
      Locals<2> v3 v1
    }
    v4 = Assign v1
    v1 = LoadConst<Nullptr>
    v3 = CheckVar<"param0"> v3 {
      FrameState {
        CurInstrOffset 2
        Locals<2> v3 v1
        Stack<1> v4
      }
    }
    Return v4
  }
}
)";
#else
  const char* expected = R"(fun jittestmodule:funcname {
  bb 0 {
    v0 = LoadArg<0; "param0">
    v2 = LoadCurrentFunc
    LoadFrame
    Snapshot {
      CurInstrOffset 0
      Locals<2> v0 v1
    }
    v3 = Assign v1
    v1 = LoadConst<Nullptr>
    v0 = CheckVar<"param0"> v0 {
      FrameState {
        CurInstrOffset 2
        Locals<2> v0 v1
        Stack<1> v3
      }
    }
    Return v3
  }
}
)";
#endif

  EXPECT_EQ(fullPrinter().toString(*(irfunc)), expected);
}

TEST_F(HIRBuildTest, AtQuiescentStateInEvalBreakerCheck) {
  const char* src = R"(
def test():
    return 1
)";
  Ref<PyFunctionObject> funcobj(compileAndGet(src, "test"));
  ASSERT_NE(funcobj, nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(funcobj));
  ASSERT_NE(irfunc, nullptr);

  bool found_at_quiescent_state = false;
  for (auto& block : irfunc->cfg.blocks) {
    for (auto& instr : block) {
      if (instr.isAtQuiescentState()) {
        found_at_quiescent_state = true;
        break;
      }
    }
    if (found_at_quiescent_state) {
      break;
    }
  }

  EXPECT_EQ(found_at_quiescent_state, kFreeThreadedBuild)
      << "AtQuiescentState presence should match the build mode";
}

} // namespace cinderx
