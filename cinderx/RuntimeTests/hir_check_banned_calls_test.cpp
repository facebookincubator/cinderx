// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include "cinderx/Common/ref.h"
#include "cinderx/Jit/pyjit.h"
#include "cinderx/RuntimeTests/fixtures.h"

namespace cinderx {

using namespace cinderx::jit;

class CheckBannedCallsTest : public RuntimeTest {
 public:
  Result compile(const char* src) {
    Ref<PyFunctionObject> func{compileAndGet(src, "test")};
    return compileFunction(*moduleState(), func);
  }

  Ref<> callTest() {
    return Ref<>::steal(PyObject_CallNoArgs(getGlobal("test")));
  }
};

TEST_F(CheckBannedCallsTest, ExecWithoutGlobalsCompiled) {
  const char* src = R"(
def test():
  x = 40
  exec("global res; res = x + 2")
  return res
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, EvalWithoutLocalsCompiled) {
  const char* src = R"(
def test():
  x = 40
  return eval("x + 2")
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, EvalWithGlobalsCompiled) {
  const char* src = R"(
def test():
  return eval("y + 2", {"y": 40})
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, EvalWithNoneGlobalsAndLocalsCompiled) {
  // eval() reads the calling frame's locals when globals and locals are None.
  const char* src = R"(
def test():
  x = 40
  return eval("x + 2", None, None)
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, EvalWithMaybeNoneGlobalsAndLocalsCompiled) {
  const char* src = R"(
def test(g=None, l=None):
  x = 40
  return eval("x + 2", g, l)
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, EvalWithMaybeNoneKeywordLocalsCompiled) {
  if (PY_VERSION_HEX < 0x030D0000) {
    GTEST_SKIP() << "eval() takes keyword arguments from 3.13";
  }
  const char* src = R"(
def test(l=None):
  x = 40
  return eval("x + 2", None, locals=l)
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, ExecWithClosureAndNoNamespacesCompiled) {
  // `closure` isn't a namespace, so exec() still reads the frame's locals.
  const char* src = R"(
def test():
  x = 40
  exec("global res; res = x + 2", closure=None)
  return res
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, EvalWithDictGlobalsAndMaybeNoneLocalsCompiled) {
  // A non-None globals dict is also used as locals when locals is None.
  const char* src = R"(
def test(l=None):
  return eval("y", {"y": 1}, l)
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 1);
}

TEST_F(CheckBannedCallsTest, ExecWithStarArgsNotCompiled) {
  const char* src = R"(
def test(args):
  exec(*args)
)";
  EXPECT_NE(compile(src), Result::OK);
}

TEST_F(CheckBannedCallsTest, AliasedExecCompiled) {
  const char* src = R"(
run = exec
def test():
  x = 40
  run("global res; res = x + 2")
  return res
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, ExecWithGlobalsAndLocalsCompiled) {
  const char* src = R"(
def test():
  ns = {}
  exec("x = 1", {}, ns)
  return ns["x"]
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 1);
}

TEST_F(CheckBannedCallsTest, EvalWithKeywordGlobalsAndLocalsCompiled) {
  const char* src = R"(
def test():
  return eval("y", globals={}, locals={"y": 1})
)";
  EXPECT_EQ(compile(src), Result::OK);
}

TEST_F(CheckBannedCallsTest, ShadowedExecCompiled) {
  const char* src = R"(
def exec(s):
  return s
def test():
  return exec("x")
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyUnicode_CompareWithASCIIString(result, "x"), 0);
}

TEST_F(CheckBannedCallsTest, ExecDoesNotWriteBackLocals) {
  const char* src = R"(
def test():
  x = 40
  exec("x = 1")
  return x
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  // Matches the interpreter: assigning to a local through exec() is lost.
  EXPECT_EQ(PyLong_AsLong(result), 40);
}

TEST_F(CheckBannedCallsTest, ExecReadsCellVar) {
  const char* src = R"(
def test():
  x = 40
  def inner():
    return x
  exec("global res; res = x + 2")
  return res
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, EvalReadsFreeVar) {
  const char* src = R"(
def test():
  x = 40
  def inner():
    y = x
    return eval("x + 2")
  return inner
)";
  Ref<> test = compileAndGet(src, "test");
  Ref<> inner = Ref<>::steal(PyObject_CallNoArgs(test.get()));
  ASSERT_NE(inner, nullptr);
  BorrowedRef<PyFunctionObject> inner_func{
      reinterpret_cast<PyFunctionObject*>(inner.get())};
  ASSERT_EQ(compileFunction(*moduleState(), inner_func), Result::OK);
  Ref<> result = Ref<>::steal(PyObject_CallNoArgs(inner.get()));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 42);
}

TEST_F(CheckBannedCallsTest, EvalErrorPropagates) {
  const char* src = R"(
def test():
  return eval("1 // 0")
)";
  ASSERT_EQ(compile(src), Result::OK);
  Ref<> result = callTest();
  EXPECT_EQ(result, nullptr);
  EXPECT_TRUE(PyErr_ExceptionMatches(PyExc_ZeroDivisionError));
  PyErr_Clear();
}

} // namespace cinderx
