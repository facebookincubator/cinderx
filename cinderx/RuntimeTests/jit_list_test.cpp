// Copyright (c) Meta Platforms, Inc. and affiliates.
#include <gtest/gtest.h>

#include "cinderx/Jit/jit_list.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <stdexcept>

namespace cinderx {

using JITListTest = RuntimeTest;
using WildcardJITListTest = RuntimeTest;

using cinderx::jit::JITList;
using cinderx::jit::WildcardJITList;

namespace {

class FailingJITList : public JITList {
 public:
  FailingJITList()
      : JITList(Ref<>::steal(PyDict_New()), Ref<>::steal(PyDict_New())) {}

  int lookupFunc(BorrowedRef<PyFunctionObject>) const override {
    throw std::runtime_error("batch discovery failed");
  }
};

} // namespace

TEST_F(JITListTest, PrecompileAllOnlyCompilesRequestedFunctions) {
  runCode(R"(
import cinderx.jit

for workers in (1, 2):
    namespace = {"__name__": __name__}
    exec('''
def wanted():
    return 1

def outer():
    def inner():
        return 42
    return inner
''', namespace)
    wanted = namespace["wanted"]
    outer = namespace["outer"]
    cinderx.jit.lazy_compile(wanted)
    assert cinderx.jit.precompile_all(workers=workers)
    assert cinderx.jit.is_jit_compiled(wanted)
    assert wanted() == 1
    assert not cinderx.jit.is_jit_compiled(outer)
    assert not cinderx.jit.is_jit_compiled(outer())
)");
}

TEST_F(JITListTest, PrecompileAllSkipsNestedCodeOfUnlistedParent) {
  runCode(R"(
import cinderx.jit

def wanted():
    return 1

def outer():
    def inner():
        return 42
    return inner

cinderx.jit.append_jit_list(f"{__name__}:wanted")
cinderx.jit.append_jit_list(f"{__name__}:outer.<locals>.inner")
cinderx.jit.lazy_compile(wanted)
assert cinderx.jit.precompile_all(workers=2)
assert cinderx.jit.is_jit_compiled(wanted)
assert not cinderx.jit.is_jit_compiled(outer)
assert not cinderx.jit.is_jit_compiled(outer())
)");
}

TEST_F(JITListTest, PrecompileAllRaisesDiscoveryError) {
  runCode(R"(
import cinderx.jit

def func():
    return 42

cinderx.jit.lazy_compile(func)
)");
  auto jit_mod = Ref<>::steal(PyImport_ImportModule("cinderx.jit"));
  ASSERT_NE(jit_mod, nullptr);
  auto precompile =
      Ref<>::steal(PyObject_GetAttrString(jit_mod, "precompile_all"));
  ASSERT_NE(precompile, nullptr);

  auto* mod_state = getModuleState();
  auto original_list = std::move(mod_state->jit_list);
  mod_state->jit_list = std::make_unique<FailingJITList>();
  Ref<> result;
  EXPECT_NO_THROW(result = Ref<>::steal(PyObject_CallNoArgs(precompile)));
  mod_state->jit_list = std::move(original_list);

  EXPECT_EQ(result, nullptr);
  EXPECT_TRUE(PyErr_ExceptionMatches(PyExc_RuntimeError));
  auto error = Ref<>::steal(PyErr_GetRaisedException());
  ASSERT_NE(error, nullptr);
  auto message = Ref<>::steal(PyObject_Str(error));
  ASSERT_NE(message, nullptr);
  EXPECT_STREQ(PyUnicode_AsUTF8(message), "batch discovery failed");

  runCode(R"(
assert cinderx.jit.precompile_all(workers=2)
assert cinderx.jit.is_jit_compiled(func)
assert func() == 42
)");
}

TEST_F(JITListTest, ParseLine) {
  auto jitlist = JITList::create();
  ASSERT_NE(jitlist, nullptr);

  // Valid
  EXPECT_TRUE(jitlist->parseLine("foo:bar"));
  EXPECT_TRUE(jitlist->parseLine(""));
  EXPECT_TRUE(jitlist->parseLine("# foo"));
  EXPECT_TRUE(jitlist->parseLine("    foo:bar"));
  EXPECT_TRUE(jitlist->parseLine("foo:bar   "));
  EXPECT_TRUE(jitlist->parseLine("    foo:bar   "));

  // Invalid
  EXPECT_FALSE(jitlist->parseLine("foo"));
}

TEST_F(JITListTest, ParseLineTrimsWhitespace) {
  auto jitlist = JITList::create();
  ASSERT_NE(jitlist, nullptr);

  // Leading/trailing whitespace is ignored, so the stored entry must match
  // the unpadded names on lookup, not padded copies of them.
  EXPECT_TRUE(jitlist->parseLine("    foo:bar   "));
  EXPECT_TRUE(jitlist->parseLine("\t# indented comment"));

  auto foo = Ref<>::steal(PyUnicode_FromString("foo"));
  ASSERT_NE(foo, nullptr);
  auto bar = Ref<>::steal(PyUnicode_FromString("bar"));
  ASSERT_NE(bar, nullptr);
  EXPECT_TRUE(jitlist->lookupName(foo, bar));
}

TEST_F(JITListTest, LookupName) {
  auto jitlist = JITList::create();
  ASSERT_NE(jitlist, nullptr);

  ASSERT_TRUE(jitlist->parseLine("foo:bar"));
  ASSERT_TRUE(jitlist->parseLine("foo:baz"));

  auto foo = Ref<>::steal(PyUnicode_FromString("foo"));
  ASSERT_NE(foo, nullptr);
  auto bar = Ref<>::steal(PyUnicode_FromString("bar"));
  ASSERT_NE(bar, nullptr);
  auto baz = Ref<>::steal(PyUnicode_FromString("baz"));
  ASSERT_NE(baz, nullptr);
  auto quux = Ref<>::steal(PyUnicode_FromString("quux"));
  ASSERT_NE(quux, nullptr);

  EXPECT_TRUE(jitlist->lookupName(foo, bar));
  EXPECT_TRUE(jitlist->lookupName(foo, baz));
  EXPECT_FALSE(jitlist->lookupName(foo, quux));
  EXPECT_FALSE(jitlist->lookupName(quux, bar));
}

TEST_F(JITListTest, LookupFuncCode) {
  auto jitlist = JITList::create();
  ASSERT_NE(jitlist, nullptr);

  auto obj = compileAndGet("def f(): pass", "f");

  BorrowedRef<PyFunctionObject> func =
      reinterpret_cast<PyFunctionObject*>(obj.get());
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(jitlist->lookupFunc(func), 0);

  BorrowedRef<PyCodeObject> code =
      reinterpret_cast<PyCodeObject*>(func->func_code);
  ASSERT_NE(code, nullptr);
  ASSERT_EQ(jitlist->lookupCode(code), 0);
}

TEST_F(JITListTest, LookupCodeFromAttachedThreadedCompile) {
  auto jitlist = JITList::create();
  ASSERT_NE(jitlist, nullptr);
  auto obj = compileAndGet("def f(): pass", "f");
  ASSERT_NE(obj, nullptr);
  BorrowedRef<PyFunctionObject> func{obj};
  BorrowedRef<PyCodeObject> code{func->func_code};
  ASSERT_TRUE(jitlist->parseLine("f@fake_runtime_tests_filename.py:1"));
  ASSERT_EQ(jitlist->lookupCode(code), 1);

  jit::ThreadedCompileContext compile;
  EXPECT_TRUE(jit::ThreadedCompileContext::compileRunning());
  EXPECT_TRUE(jit::ThreadedCompileContext::canAccessSharedData());
  EXPECT_EQ(jitlist->lookupCode(code), 1);
  EXPECT_EQ(jitlist->lookupFunc(func), 1);
  auto entries = jitlist->getList();
  ASSERT_NE(entries, nullptr);
  EXPECT_EQ(PyTuple_Size(entries), 2);
}

TEST_F(JITListTest, LookupCodeWithThreadedCompileGilHolder) {
  auto jitlist = JITList::create();
  ASSERT_NE(jitlist, nullptr);
  auto obj = compileAndGet("def f(): pass", "f");
  ASSERT_NE(obj, nullptr);
  BorrowedRef<PyFunctionObject> func{obj};
  BorrowedRef<PyCodeObject> code{func->func_code};
  ASSERT_TRUE(jitlist->parseLine("f@fake_runtime_tests_filename.py:1"));

  jit::ThreadedCompileContext compile;
  compile.releaseGil();
  EXPECT_FALSE(jit::ThreadedCompileContext::canAccessSharedData());
  {
    jit::ThreadedCompileGILHolder guard;
    EXPECT_TRUE(jit::ThreadedCompileContext::compileRunning());
    EXPECT_TRUE(jit::ThreadedCompileContext::canAccessSharedData());
    EXPECT_EQ(jitlist->lookupCode(code), 1);
  }
  EXPECT_FALSE(jit::ThreadedCompileContext::canAccessSharedData());
  EXPECT_TRUE(compile.endCompile());
}

TEST_F(JITListTest, ParseLineWithWindowsPath) {
  auto jitlist = JITList::create();
  ASSERT_NE(jitlist, nullptr);

  // Windows-style path with drive letter colon — parser must split on the
  // last colon (before the line number), not the drive letter colon.
  EXPECT_TRUE(jitlist->parseLine("func@D:/a/cinderx/test.py:42"));
  EXPECT_TRUE(jitlist->parseLine("func@D:\\a\\cinderx\\test.py:42"));
}

TEST_F(WildcardJITListTest, LookupNameFromAttachedThreadedCompile) {
  auto jitlist = WildcardJITList::create();
  ASSERT_NE(jitlist, nullptr);
  ASSERT_TRUE(jitlist->parseLine("*:*.method"));
  auto module = Ref<>::steal(PyUnicode_FromString("test_module"));
  auto qualname = Ref<>::steal(PyUnicode_FromString("Cls.method"));
  ASSERT_NE(module, nullptr);
  ASSERT_NE(qualname, nullptr);
  ASSERT_EQ(jitlist->lookupName(module, qualname), 1);

  jit::ThreadedCompileContext compile;
  EXPECT_TRUE(jit::ThreadedCompileContext::canAccessSharedData());
  EXPECT_EQ(jitlist->lookupName(module, qualname), 1);
}

TEST_F(WildcardJITListTest, ParseLine) {
  auto jitlist = WildcardJITList::create();
  ASSERT_NE(jitlist, nullptr);
  ASSERT_FALSE(jitlist->parseLine("*:*"));
}

TEST_F(WildcardJITListTest, Lookup) {
  auto jitlist = WildcardJITList::create();
  ASSERT_NE(jitlist, nullptr);

  ASSERT_TRUE(jitlist->parseLine("foo:*"));
  ASSERT_TRUE(jitlist->parseLine("*:baz"));
  ASSERT_TRUE(jitlist->parseLine("bar:quux"));
  ASSERT_TRUE(jitlist->parseLine("*:*.__init__"));
  ASSERT_TRUE(jitlist->parseLine("foo:*.evaluate"));

  auto foo = Ref<>::steal(PyUnicode_FromString("foo"));
  ASSERT_NE(foo, nullptr);
  auto bar = Ref<>::steal(PyUnicode_FromString("bar"));
  ASSERT_NE(bar, nullptr);
  auto baz = Ref<>::steal(PyUnicode_FromString("baz"));
  ASSERT_NE(baz, nullptr);
  auto quux = Ref<>::steal(PyUnicode_FromString("quux"));
  ASSERT_NE(quux, nullptr);
  auto foo_init = Ref<>::steal(PyUnicode_FromString("Foo.__init__"));
  ASSERT_NE(foo_init, nullptr);
  auto foo_evaluate = Ref<>::steal(PyUnicode_FromString("Foo.evaluate"));
  ASSERT_NE(foo_evaluate, nullptr);
  auto foo_bar_evaluate =
      Ref<>::steal(PyUnicode_FromString("Foo.Bar.evaluate"));
  ASSERT_NE(foo_bar_evaluate, nullptr);

  // All funcs in foo are enabled
  EXPECT_TRUE(jitlist->lookupName(foo, bar));
  EXPECT_TRUE(jitlist->lookupName(foo, baz));
  EXPECT_TRUE(jitlist->lookupName(foo, quux));

  // All qualnames of baz are enabled
  EXPECT_TRUE(jitlist->lookupName(quux, baz));

  // Can't wildcard everything
  EXPECT_FALSE(jitlist->lookupName(bar, foo));

  // Exact lookups should still work
  EXPECT_TRUE(jitlist->lookupName(bar, quux));

  // Unconditionally wildcarded instance methods
  EXPECT_TRUE(jitlist->lookupName(bar, foo_init));
  EXPECT_TRUE(jitlist->lookupName(quux, foo_init));

  // Per-module wildcarded instance methods
  EXPECT_TRUE(jitlist->lookupName(foo, foo_evaluate));
  EXPECT_TRUE(jitlist->lookupName(foo, foo_bar_evaluate));
  EXPECT_FALSE(jitlist->lookupName(bar, foo_evaluate));
}

} // namespace cinderx
