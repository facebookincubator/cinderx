// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/hir/insert_update_prev_instr.h"
#include "cinderx/Jit/hir/instr_effects.h"
#include "cinderx/Jit/hir/phi_elimination.h"
#include "cinderx/Jit/hir/simplify.h"
#include "cinderx/Jit/hir/ssa.h"
#include "cinderx/RuntimeTests/fixtures.h"

namespace cinderx {

using namespace cinderx::jit::hir;

class InsertUpdatePrevInstrTest : public RuntimeTest {};

namespace {

int countIf(const Function& func, auto pred) {
  int count = 0;
  for (const auto& block : func.cfg.blocks) {
    for (const auto& instr : block) {
      if (pred(instr)) {
        count++;
      }
    }
  }
  return count;
}

std::unique_ptr<Function> compileAndRunPass(
    RuntimeTest* test,
    const char* src) {
  std::unique_ptr<Function> irfunc;
  test->CompileToHIR(src, "test", irfunc);
  if (irfunc == nullptr) {
    return nullptr;
  }
  SSAify{}.run(*irfunc);
  Simplify{}.run(*irfunc);
  PhiElimination{}.run(*irfunc);
  InsertUpdatePrevInstr{}.run(*irfunc);
  return irfunc;
}

} // namespace

TEST_F(InsertUpdatePrevInstrTest, RedundantStoresEliminated) {
  // Four len() calls produce four arbitrary-execution points. The calls are
  // paired on shared lines so the stores collapse deterministically on every
  // version. (The additions operate on exact ints, so they no longer count
  // as arbitrary execution.) Without dead store elimination, each
  // arbitrary-execution point emits its own UpdatePrevInstr. With the
  // optimization, consecutive UpdatePrevInstr stores separated only by
  // non-arbitrary-execution instructions are collapsed.
  const char* src = R"(
def test(a):
  w = len(a); x = len(a)
  y = len(a); z = len(a)
  return w + x + y + z
)";
  auto irfunc = compileAndRunPass(this, src);
  ASSERT_NE(irfunc, nullptr);

  int update_count =
      countIf(*irfunc, [](const Instr& i) { return i.isUpdatePrevInstr(); });
  int arbitrary_count = countIf(*irfunc, hasArbitraryExecution);

  // There must be at least one UpdatePrevInstr.
  ASSERT_GT(update_count, 0);
  // There must be multiple arbitrary-execution points (the len calls).
  ASSERT_GE(arbitrary_count, 4);
  // The optimization must eliminate at least one redundant store: each
  // consecutive pair of arbitrary-execution instructions on different lines
  // with nothing observable between them has its first store removed.
  EXPECT_LT(update_count, arbitrary_count);
}

TEST_F(InsertUpdatePrevInstrTest, SingleCallPreservesStore) {
  const char* src = R"(
def test(a):
  return len(a)
)";
  auto irfunc = compileAndRunPass(this, src);
  ASSERT_NE(irfunc, nullptr);

  int update_count =
      countIf(*irfunc, [](const Instr& i) { return i.isUpdatePrevInstr(); });
  EXPECT_GT(update_count, 0);
}

TEST_F(InsertUpdatePrevInstrTest, AllocationOnNewLineUpdatesLine) {
  if constexpr (kLightweightFrames) {
    GTEST_SKIP() << "Lightweight frames compute the line lazily";
  }
  // `b"x" * n` allocates but cannot run arbitrary code. tracemalloc records
  // the frame's line on that allocation, so it must be updated first.
  const char* src = R"(
def test():
  n = 1000
  return b"x" * n
)";
  auto irfunc = compileAndRunPass(this, src);
  ASSERT_NE(irfunc, nullptr);

  const Instr* multiply = nullptr;
  const Instr* before_multiply = nullptr;
  for (const auto& block : irfunc->cfg.blocks) {
    const Instr* prev = nullptr;
    for (const auto& instr : block) {
      if (instr.isBinaryOp()) {
        multiply = &instr;
        before_multiply = prev;
      }
      prev = &instr;
    }
  }
  ASSERT_NE(multiply, nullptr);
  ASSERT_FALSE(hasArbitraryExecution(*multiply));
  ASSERT_NE(before_multiply, nullptr);
  ASSERT_TRUE(before_multiply->isUpdatePrevInstr());
  EXPECT_EQ(static_cast<const UpdatePrevInstr*>(before_multiply)->lineNo(), 4);
}

TEST_F(InsertUpdatePrevInstrTest, RunReportsInsertedInstrs) {
  const char* src = R"(
def test(a):
  return len(a)
)";
  std::unique_ptr<Function> irfunc;
  CompileToHIR(src, "test", irfunc);
  ASSERT_NE(irfunc, nullptr);
  SSAify{}.run(*irfunc);

  EXPECT_TRUE(InsertUpdatePrevInstr{}.run(*irfunc));
  EXPECT_GT(
      countIf(*irfunc, [](const Instr& i) { return i.isUpdatePrevInstr(); }),
      0);
}

} // namespace cinderx
