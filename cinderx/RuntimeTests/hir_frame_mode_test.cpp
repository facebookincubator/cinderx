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
  std::optional<std::string>
  blockerFor(const char* src, int expected_inlined = 0, bool unlinked = false) {
    std::unique_ptr<Function> irfunc;
    CompileToHIR(src, "test", irfunc);
    if (irfunc == nullptr) {
      ADD_FAILURE() << "failed to compile";
      return "compile failure";
    }
    Compiler::runPasses(*irfunc, PassConfig::kAll);
    EXPECT_EQ(
        irfunc->inline_function_stats.num_inlined_functions, expected_inlined);
    if (unlinked) {
      return unlinkedRootFrameBlocker(*irfunc);
    }
    return hidden_ ? hiddenRootFrameBlocker(*irfunc)
                   : lazyRootFrameBlocker(*irfunc);
  }

  std::optional<std::string> unlinkedBlockerFor(
      const char* src,
      int expected_inlined = 0) {
    return blockerFor(src, expected_inlined, /*unlinked=*/true);
  }

  // Report blockers for FrameMode::kHiddenRoot instead.
  bool hidden_{false};
};

class HiddenRootFrameBlockerTest : public LazyRootFrameBlockerTest {
 protected:
  HiddenRootFrameBlockerTest() {
    hidden_ = true;
  }

  void expectBlocker(const char* src, const char* reason) {
    auto blocker = blockerFor(src);
    ASSERT_TRUE(blocker.has_value());
    EXPECT_NE(blocker->find(reason), std::string::npos) << *blocker;
  }
};

TEST_F(HiddenRootFrameBlockerTest, CallNeedsNoFrame) {
  const char* src = R"(
def test(a):
  return len(a)
)";
  EXPECT_EQ(blockerFor(src), std::nullopt);
}

TEST_F(HiddenRootFrameBlockerTest, AttributeAccessNeedsNoFrame) {
  const char* src = R"(
def test(a):
  a.x = a.y
  return a.method()
)";
  EXPECT_EQ(blockerFor(src), std::nullopt);
}

TEST_F(HiddenRootFrameBlockerTest, CellsNeedFrame) {
  const char* src = R"(
def test(a):
  def inner():
    return a
  return inner
)";
  expectBlocker(src, "cell");
}

TEST_F(HiddenRootFrameBlockerTest, GeneratorNeedsFrame) {
  const char* src = R"(
def test(a):
  yield a
)";
  expectBlocker(src, "generators");
}

TEST_F(HiddenRootFrameBlockerTest, InlinedCalleeWithCallNeedsFrame) {
  const char* src = R"(
def callee(a):
  return len(a)

def test(a):
  return callee(a)
)";
  auto blocker = blockerFor(src, 1);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("inlined function"), std::string::npos) << *blocker;
}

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

TEST_F(LazyRootFrameBlockerTest, InlinedCalleeWithoutCallsNeedsNoFrame) {
  const char* src = R"(
def callee(a, b):
  return b

def test(a, b):
  return callee(a, b)
)";
  EXPECT_EQ(blockerFor(src, 1), std::nullopt);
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

TEST_F(LazyRootFrameBlockerTest, UnlinkedAllowsCellVariable) {
  const char* src = R"(
def test():
  x = 1
  def inner():
    return x
  return inner
)";
  EXPECT_EQ(unlinkedBlockerFor(src), std::nullopt);
}

TEST_F(LazyRootFrameBlockerTest, LoopNeedsNoFrame) {
  // The loop's eval-breaker checks run pending work with the root frame
  // linked, so they don't need it set up on entry.
  const char* src = R"(
def test(a):
  while a is not None:
    a = None
  return a
)";
  EXPECT_EQ(blockerFor(src), std::nullopt);
}

TEST_F(LazyRootFrameBlockerTest, UnlinkedAllowsCall) {
  const char* src = R"(
def test(a):
  return len(a)
)";
  EXPECT_EQ(unlinkedBlockerFor(src), std::nullopt);
}

TEST_F(LazyRootFrameBlockerTest, UnlinkedAllowsAttributeAccess) {
  const char* src = R"(
def test(a):
  a.x = a.y
  return a.method()
)";
  EXPECT_EQ(unlinkedBlockerFor(src), std::nullopt);
}

TEST_F(LazyRootFrameBlockerTest, UnlinkedPreloadedImportNeedsNoFrame) {
  // A module that's already imported when the function is compiled is loaded
  // from sys.modules, without running the import machinery.
  const char* src = R"(
def test():
  import sys
  return sys
)";
  EXPECT_EQ(unlinkedBlockerFor(src), std::nullopt);
}

TEST_F(LazyRootFrameBlockerTest, UnlinkedImportNeedsFrame) {
  const char* src = R"(
def test():
  import cinderx_test_module_that_does_not_exist
  return cinderx_test_module_that_does_not_exist
)";
  auto blocker = unlinkedBlockerFor(src);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("imports"), std::string::npos) << *blocker;
}

TEST_F(LazyRootFrameBlockerTest, UnlinkedFrameReadingBuiltinNeedsFrame) {
  const char* src = R"(
def test():
  return globals()
)";
  auto blocker = unlinkedBlockerFor(src);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("globals()"), std::string::npos) << *blocker;
}

TEST_F(
    LazyRootFrameBlockerTest,
    UnlinkedUncalledFrameReadingBuiltinNeedsNoFrame) {
  // Nothing outside the body runs, so the builtin can't be called while the
  // frame is unlinked, as without unlinked frames.
  const char* src = R"(
def test():
  return globals
)";
  EXPECT_EQ(blockerFor(src), std::nullopt);
  EXPECT_EQ(unlinkedBlockerFor(src), std::nullopt);
}

TEST_F(LazyRootFrameBlockerTest, UnlinkedInlinedCalleeWithCallNeedsFrame) {
  const char* src = R"(
def callee(a):
  return len(a)

def test(a):
  return callee(a)
)";
  auto blocker = unlinkedBlockerFor(src, 1);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("inlined"), std::string::npos) << *blocker;
}

TEST_F(LazyRootFrameBlockerTest, UnlinkedGeneratorNeedsFrame) {
  const char* src = R"(
def test(a):
  yield len(a)
)";
  auto blocker = unlinkedBlockerFor(src);
  ASSERT_TRUE(blocker.has_value());
  EXPECT_NE(blocker->find("generators"), std::string::npos) << *blocker;
}

} // namespace cinderx
