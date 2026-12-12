// Copyright (c) Meta Platforms, Inc. and affiliates.
#include <gtest/gtest.h>

#include "cinderx/Common/string.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/symbolizer.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <thread>
#include <vector>

namespace cinderx {

using UtilTest = RuntimeTest;

#ifdef Py_GIL_DISABLED
using TaggedPyObjectTest = RuntimeTest;

TEST_F(TaggedPyObjectTest, MatchesStackRef) {
  auto obj = Ref<>::steal(PyDict_New());
  ASSERT_NE(obj, nullptr);
  const _PyStackRef owned = PyStackRef_FromPyObjectSteal(obj.get());
  const _PyStackRef borrowed = PyStackRef_Borrow(owned);

  EXPECT_EQ(jit::untaggedPyObjectRef(obj.get()).bits, owned.bits);
  EXPECT_EQ(jit::addDeferredRcTag(obj.get()).bits, borrowed.bits);
  EXPECT_FALSE(jit::isDeferredRcTagged(owned));
  EXPECT_TRUE(jit::isDeferredRcTagged(borrowed));
  EXPECT_EQ(jit::untaggedPyObject(borrowed), obj.get());
}
#endif

TEST(UtilTestNoFixture, Worklist) {
  Worklist<int> wl;
  ASSERT_TRUE(wl.empty());
  wl.push(5);
  wl.push(12);
  wl.push(5);
  wl.push(14);
  wl.push(14);
  ASSERT_FALSE(wl.empty());
  EXPECT_EQ(wl.front(), 5);
  wl.pop();
  wl.push(5);
  wl.push(5);
  ASSERT_FALSE(wl.empty());
  EXPECT_EQ(wl.front(), 12);
  wl.pop();
  ASSERT_FALSE(wl.empty());
  EXPECT_EQ(wl.front(), 14);
  wl.pop();
  ASSERT_FALSE(wl.empty());
  EXPECT_EQ(wl.front(), 5);
  wl.pop();
  EXPECT_TRUE(wl.empty());
}

TEST(UtilTestNoFixture, RoundUpRejectsOverflow) {
  EXPECT_EQ(roundUp(size_t{13}, size_t{8}), size_t{16});
  EXPECT_DEATH(
      roundUp(std::numeric_limits<size_t>::max(), size_t{2}),
      "roundUp overflow");
  EXPECT_DEATH(
      roundUp(std::numeric_limits<int>::max(), size_t{2}), "roundUp overflow");
  EXPECT_DEATH(roundUp(uint8_t{1}, size_t{512}), "roundUp overflow");
}

TEST(UtilTestNoFixture, ParseNumberRequiresFullConsumption) {
  EXPECT_EQ(parseNumber<int>("42"), std::optional{42});
  EXPECT_EQ(parseNumber<int>("-7"), std::optional{-7});
  EXPECT_EQ(parseNumber<double>("1.5"), std::optional{1.5});

  // Trailing junk must not be silently ignored.
  EXPECT_FALSE(parseNumber<int>("42x").has_value());
  EXPECT_FALSE(parseNumber<int>("4x2").has_value());
  EXPECT_FALSE(parseNumber<double>("1.5x").has_value());
  EXPECT_FALSE(parseNumber<int>("").has_value());
  EXPECT_FALSE(parseNumber<int>("x").has_value());
}

using StaticStringTest = RuntimeTest;

TEST_F(StaticStringTest, LeavesSharedStringsAlone) {
  // Empty and one-character names give the runtime's shared strings.
  for (const char* name : {"", "a"}) {
    auto shared = Ref<>::steal(PyUnicode_FromString(name));
    ASSERT_NE(shared, nullptr);
    ASSERT_TRUE(_Py_IsImmortal(shared));
    const auto state = _PyASCIIObject_CAST(shared.get())->state;

    EXPECT_EQ(Ci_InitStaticStringImpl(name), shared);
    EXPECT_TRUE(_Py_IsImmortal(shared));
    EXPECT_EQ(
        _PyASCIIObject_CAST(shared.get())->state.statically_allocated,
        state.statically_allocated);
  }
}

TEST(UtilTest, CombineHash) {
  EXPECT_EQ(combineHash(123, 456), 0x9e379a24);
  EXPECT_EQ(combineHash(123, 456, 789), 0x28cd9c7673);

  // Hash combining is left-associative, not right-associative.
  EXPECT_EQ(
      combineHash(123, 456, 789), combineHash(combineHash(123, 456), 789));
  EXPECT_NE(
      combineHash(123, 456, 789), combineHash(123, combineHash(456, 789)));
}

TEST(UtilTest, ScopeExitRunsAtScopeEnd) {
  int value = 0;
  {
    EXPECT_EQ(value, 0);
    SCOPE_EXIT(value++);
    EXPECT_EQ(value, 0);
  }
  EXPECT_EQ(value, 1);
}

TEST(UtilTest, SymbolizerWithNonexistentSymbolReturnsNull) {
  jit::Symbolizer symbolizer;
  std::optional<std::string_view> result =
      symbolizer.symbolize(reinterpret_cast<void*>(0xffffffffffffffff));
  EXPECT_FALSE(result.has_value());
}

#ifdef ENABLE_SYMBOLIZER
TEST(UtilTest, SymbolizerResolvesDynamicSymbol) {
  jit::Symbolizer symbolizer;
  std::optional<std::string_view> result =
      symbolizer.symbolize(reinterpret_cast<void*>(std::labs));
  ASSERT_TRUE(result.has_value());
  // imaxabs aliases labs in glibc and may come first in dynamic symbol lookup.
  EXPECT_TRUE(*result == "labs" || *result == "imaxabs") << "got: " << *result;
}

TEST(UtilTest, SymbolizerResolvesStaticSymbol) {
  jit::Symbolizer symbolizer;
  std::optional<std::string_view> result =
      symbolizer.symbolize(reinterpret_cast<void*>(PyObject_Size));
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, "PyObject_Size");
}

TEST(UtilTest, ConcurrentSymbolize) {
  jit::Symbolizer symbolizer;
  std::vector<std::jthread> threads;
  constexpr int kNumThreads = 8;
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&] {
      for (int j = 0; j < 50; ++j) {
        auto res = symbolizer.symbolize(reinterpret_cast<void*>(PyObject_Size));
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(*res, "PyObject_Size");
      }
    });
  }
}
#endif

// demangle() decodes Itanium ABI names via __cxa_demangle().  Windows has
// neither -- clang-cl mangles the MSVC way -- so the implementation is a stub
// returning nullopt there and these have nothing to check.
#ifndef _WIN32

TEST(UtilTest, DemangleWithCNameReturnsName) {
  jit::Symbolizer symbolizer;
  std::optional<std::string> result = jit::demangle("PyObject_Size");
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, "PyObject_Size");
}

TEST(UtilTest, DemangleWithCXXNameReturnsDemangledName) {
  jit::Symbolizer symbolizer;
  std::optional<std::string> result = jit::demangle("_ZN3jit7Runtime3getEv");
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, "jit::Runtime::get()");
}

TEST(UtilTest, DemangleWithInvalidCXXNameReturnsInput) {
  jit::Symbolizer symbolizer;
  std::optional<std::string> result = jit::demangle("_ZWTFBBQ");
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(*result, "_ZWTFBBQ");
}

#endif // !_WIN32

TEST(UtilTest, FitsSignedInt) {
  int16_t i8min = std::numeric_limits<int8_t>::min();
  int16_t i8max = std::numeric_limits<int8_t>::max();

  EXPECT_TRUE(fitsSignedInt<8>(i8min));
  EXPECT_TRUE(fitsSignedInt<8>(i8max));
  EXPECT_FALSE(fitsSignedInt<8>(i8min - 1));
  EXPECT_FALSE(fitsSignedInt<8>(i8max + 1));

  EXPECT_TRUE(fitsSignedInt<64>(std::numeric_limits<int64_t>::min()));
  EXPECT_TRUE(fitsSignedInt<64>(std::numeric_limits<int64_t>::max()));
  EXPECT_FALSE(fitsSignedInt<64>(std::numeric_limits<uint64_t>::max()));
}

} // namespace cinderx
