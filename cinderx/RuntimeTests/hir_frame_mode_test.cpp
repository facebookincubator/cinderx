// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/hir/frame_mode.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <optional>
#include <string>

namespace cinderx {

using namespace cinderx::jit;
using namespace cinderx::jit::hir;

class LazyRootFrameBlockerTest : public RuntimeTest {
 protected:
  // Compile `test` from `src` through the full optimization pipeline and
  // report what, if anything, keeps it from skipping root frame setup.
  std::optional<std::string> blockerFor(
      const char* src,
      int expected_inlined = 0) {
    std::unique_ptr<Function> irfunc;
    CompileToHIR(src, "test", irfunc);
    if (irfunc == nullptr) {
      ADD_FAILURE() << "failed to compile";
      return "compile failure";
    }
    Compiler::runPasses(*irfunc, PassConfig::kAll);
    EXPECT_EQ(
        irfunc->inline_function_stats.num_inlined_functions, expected_inlined);
    return lazyRootFrameBlocker(*irfunc);
  }
};

TEST_F(LazyRootFrameBlockerTest, ReturningAnArgumentNeedsNoFrame) {
  const char* src = R"(
def test(a, b):
  return b
)";
  EXPECT_EQ(blockerFor(src), std::nullopt);
}

TEST_F(LazyRootFrameBlockerTest, CallNeedsFrame) {
  const char* src = R"(
def test(a):
  return len(a)
)";
  auto blocker = blockerFor(src);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("can run arbitrary code"), std::string::npos)
      << *blocker;
}

TEST_F(LazyRootFrameBlockerTest, InlinedCalleeWithoutCallsDoesNotNeedFrame) {
  // Bytecode containing a call keeps the entry eval-breaker check even once
  // the call is inlined, so only the periodic tasks need the frame.
  const char* src = R"(
def callee(a, b):
  return b

def test(a, b):
  return callee(a, b)
)";
  auto blocker = blockerFor(src, 1);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("periodic tasks"), std::string::npos) << *blocker;
}

TEST_F(LazyRootFrameBlockerTest, InlinedCalleeWithCallNeedsFrame) {
  const char* src = R"(
def callee(a):
  return len(a)

def test(a):
  return callee(a)
)";
  EXPECT_TRUE(blockerFor(src, 1).has_value());
}

TEST_F(LazyRootFrameBlockerTest, GeneratorNeedsFrame) {
  const char* src = R"(
def test():
  yield 1
)";
  auto blocker = blockerFor(src);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("generators"), std::string::npos) << *blocker;
}

TEST_F(LazyRootFrameBlockerTest, CellVariableNeedsFrame) {
  const char* src = R"(
def test():
  x = 1
  def inner():
    return x
  return inner
)";
  auto blocker = blockerFor(src);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("cell"), std::string::npos) << *blocker;
}

TEST_F(LazyRootFrameBlockerTest, LoopNeedsFrame) {
  const char* src = R"(
def test(a):
  while a is not None:
    a = None
  return a
)";
  auto blocker = blockerFor(src);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("periodic tasks"), std::string::npos) << *blocker;
}

} // namespace cinderx
