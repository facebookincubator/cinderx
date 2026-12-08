// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#include <gtest/gtest.h>

#include <gmock/gmock.h>

// clang-format off
#include "cinderx/UpstreamBorrow/borrowed.h" // @donotremove
// clang-format on

#include "cinderx/Common/ref.h"
#include "cinderx/Jit/bytecode.h"
#include "cinderx/Jit/codegen/gen_asm.h"
#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/hir/builder.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/hir/printer.h"
#include "cinderx/Jit/profile.h"
#include "cinderx/Jit/pyjit.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/RuntimeTests/fixtures.h"

#include <algorithm>
#include <optional>
#include <vector>

#ifdef Py_GIL_DISABLED
#include <barrier>
#include <thread>
#endif

namespace cinderx {

using namespace cinderx::jit;
using namespace cinderx::jit::hir;
using namespace cinderx::jit::codegen;

// End-to-end test of the cached BinaryOp codegen path: enables the binary-op
// inline cache, JIT-compiles a function that does `a + b`, and exercises the
// cache's runtime state machine (cold -> int-specialized -> generic fallback).
class BinaryOpCacheCodegenTest : public RuntimeTest {
 protected:
  void SetUp() override {
    RuntimeTest::SetUp();
    saved_config_ = getConfig();
    getMutableConfig().binary_op_caches = true;
  }

  void TearDown() override {
    getMutableConfig() = saved_config_;
    RuntimeTest::TearDown();
  }

#if defined(Py_GIL_DISABLED) && !defined(ENABLE_PREFORK_MODEL)
  template <typename CacheT, typename ProfileT, typename OpKind>
  void checkConcurrentSnapshots(
      OpKind kind,
      PyObject* (*invoke)(PyObject*, PyObject*, CacheT*),
      double expected,
      std::optional<Type> result_type = std::nullopt) {
    auto six = Ref<>::steal(PyLong_FromLong(6));
    auto two = Ref<>::steal(PyLong_FromLong(2));
    auto six_float = Ref<>::steal(PyFloat_FromDouble(6.0));
    auto two_float = Ref<>::steal(PyFloat_FromDouble(2.0));
    ASSERT_NE(six, nullptr);
    ASSERT_NE(two, nullptr);
    ASSERT_NE(six_float, nullptr);
    ASSERT_NE(two_float, nullptr);
    ProfileCollector collector;
    std::vector<std::unique_ptr<CacheT>> caches;
    for (int i = 0; i < 32; ++i) {
      caches.push_back(std::make_unique<CacheT>(kind));
      collector.add(nullptr, BCOffset{i * 2}, caches.back().get());
    }
    std::barrier start{3};
    std::atomic<bool> correct{true};
    auto work = [&](PyObject* left, PyObject* right) {
      const PyGILState_STATE state = PyGILState_Ensure();
      PyThreadState* tstate = PyEval_SaveThread();
      start.arrive_and_wait();
      PyEval_RestoreThread(tstate);
      for (const auto& cache : caches) {
        for (int i = 0; i < 32; ++i) {
          auto result = Ref<>::steal(invoke(left, right, cache.get()));
          if (result == nullptr || PyFloat_AsDouble(result) != expected) {
            correct.store(false, std::memory_order_relaxed);
            PyErr_Clear();
          }
        }
      }
      PyGILState_Release(state);
    };
    std::thread ints(work, six.get(), two.get());
    std::thread floats(work, six_float.get(), two_float.get());
    PyThreadState* tstate = PyEval_SaveThread();
    start.arrive_and_wait();
    PyEval_RestoreThread(tstate);
    for (int i = 0; i < 128; ++i) {
      Profile profile = collector.snapshot();
      for (const auto& [location, entry] : profile.entries()) {
        const auto& observed = std::get<ProfileT>(entry);
        EXPECT_EQ(observed.left_type, observed.right_type);
        EXPECT_TRUE(
            observed.left_type == TLongCompact ||
            observed.left_type == TLongExact ||
            observed.left_type == TFloatExact);
        if (!result_type.has_value() && observed.left_type == TLongCompact) {
          EXPECT_TRUE(
              observed.res_type == TLongCompact ||
              observed.res_type == TLongExact);
        } else {
          EXPECT_EQ(
              observed.res_type, result_type.value_or(observed.left_type));
        }
      }
    }
    tstate = PyEval_SaveThread();
    ints.join();
    floats.join();
    PyEval_RestoreThread(tstate);
    EXPECT_TRUE(correct.load(std::memory_order_relaxed));
    using Specialization = decltype(caches.front()->specializedTypes());
    std::vector<Specialization> observed;
    for (const auto& cache : caches) {
      observed.push_back(cache->specializedTypes());
    }
    const std::vector<Specialization> generic(
        caches.size(),
        {SpecializedType::kGeneric,
         SpecializedType::kGeneric,
         SpecializedType::kGeneric});
    EXPECT_EQ(observed, generic);
    EXPECT_TRUE(collector.snapshot().entries().empty());
  }
#endif

  Config saved_config_;
};

#ifdef ENABLE_PREFORK_MODEL
TEST_F(BinaryOpCacheCodegenTest, ProfileCollectionDisabled) {
  ProfileCollector collector;
  const BCOffset offset{24};
  collector.add(
      ProfileLocation{nullptr, offset}, BinaryOpProfile{TLong, TLong, TLong});
  collector.recordGuardFailure(ProfileLocation{nullptr, BCOffset{48}});
  Profile profile = collector.snapshot();
  EXPECT_TRUE(profile.entries().empty());
  EXPECT_FALSE(profile.isDeopted(ProfileLocation{nullptr, BCOffset{48}}));
}
#else
TEST_F(BinaryOpCacheCodegenTest, ProfileIndexesBinaryOpsByLocation) {
  PerCompilationStableStorage storage;
  ProfileCollector collector;
  const BCOffset long_offset{24};
  BinaryOpCache* long_cache = storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(nullptr, long_offset, long_cache);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  Ref<> long_result = Ref<>::steal(BinaryOpCache::add(one, two, long_cache));
  ASSERT_NE(long_result, nullptr);

  const BCOffset list_offset{48};
  BinaryOpCache* list_cache = storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(nullptr, list_offset, list_cache);
  auto left = Ref<>::steal(PyList_New(0));
  auto right = Ref<>::steal(PyList_New(0));
  Ref<> list_result = Ref<>::steal(BinaryOpCache::add(left, right, list_cache));
  ASSERT_NE(list_result, nullptr);

  const BCOffset cold_offset{60};
  BinaryOpCache* cold_cache = storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(nullptr, cold_offset, cold_cache);

  const BCOffset float_offset{12};
  BinaryOpCache* float_cache =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(nullptr, float_offset, float_cache);
  auto one_float = Ref<>::steal(PyFloat_FromDouble(1.0));
  auto two_float = Ref<>::steal(PyFloat_FromDouble(2.0));
  Ref<> float_result =
      Ref<>::steal(BinaryOpCache::add(one_float, two_float, float_cache));
  ASSERT_NE(float_result, nullptr);

  const BCOffset unicode_offset{6};
  BinaryOpCache* unicode_cache =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(nullptr, unicode_offset, unicode_cache);
  auto left_unicode = Ref<>::steal(PyUnicode_FromString("left"));
  auto right_unicode = Ref<>::steal(PyUnicode_FromString("right"));
  Ref<> unicode_result = Ref<>::steal(
      BinaryOpCache::add(left_unicode, right_unicode, unicode_cache));
  ASSERT_NE(unicode_result, nullptr);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 4);

  const BinaryOpProfile* long_profile =
      profile.find<BinaryOpProfile>(nullptr, long_offset);
  ASSERT_NE(long_profile, nullptr);
  EXPECT_EQ(long_profile->left_type, TLongCompact);
  EXPECT_EQ(long_profile->right_type, TLongCompact);

  const BinaryOpProfile* float_profile =
      profile.find<BinaryOpProfile>(nullptr, float_offset);
  ASSERT_NE(float_profile, nullptr);
  EXPECT_EQ(float_profile->left_type, TFloatExact);
  EXPECT_EQ(float_profile->right_type, TFloatExact);

  const BinaryOpProfile* unicode_profile =
      profile.find<BinaryOpProfile>(nullptr, unicode_offset);
  ASSERT_NE(unicode_profile, nullptr);
  EXPECT_EQ(unicode_profile->left_type, TUnicodeExact);
  EXPECT_EQ(unicode_profile->right_type, TUnicodeExact);

  const BinaryOpProfile* list_profile =
      profile.find<BinaryOpProfile>(nullptr, list_offset);
  ASSERT_NE(list_profile, nullptr);
  EXPECT_EQ(list_profile->left_type, TListExact);
  EXPECT_EQ(list_profile->right_type, TListExact);

  // A cache that was never called produces no profile entry.
  EXPECT_EQ(profile.find<BinaryOpProfile>(nullptr, cold_offset), nullptr);

  EXPECT_NE(profile.find<BinaryOpProfile>(nullptr, list_offset), nullptr);
}

TEST_F(BinaryOpCacheCodegenTest, ProfileMergesDuplicateCaches) {
  // Inlining the same callee at two call sites (or recursively into itself)
  // registers two caches under one location. Agreeing observations merge
  // into a single entry; disagreeing ones drop the entry, including any
  // carried payload; a cold duplicate contributes no observation.
  PerCompilationStableStorage storage;
  ProfileCollector collector;

  const ProfileLocation agreeing_location{nullptr, BCOffset{8}};
  BinaryOpCache* first_agreeing =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  BinaryOpCache* second_agreeing =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(
      agreeing_location.code,
      agreeing_location.bytecode_offset,
      first_agreeing);
  collector.add(
      agreeing_location.code,
      agreeing_location.bytecode_offset,
      second_agreeing);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  Ref<> first_result =
      Ref<>::steal(BinaryOpCache::add(one, two, first_agreeing));
  ASSERT_NE(first_result, nullptr);
  Ref<> second_result =
      Ref<>::steal(BinaryOpCache::add(one, two, second_agreeing));
  ASSERT_NE(second_result, nullptr);

  const ProfileLocation disagreeing_location{nullptr, BCOffset{16}};
  BinaryOpCache* long_cache = storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  BinaryOpCache* float_cache =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(
      disagreeing_location.code,
      disagreeing_location.bytecode_offset,
      long_cache);
  collector.add(
      disagreeing_location.code,
      disagreeing_location.bytecode_offset,
      float_cache);
  collector.add(
      disagreeing_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});
  Ref<> long_result = Ref<>::steal(BinaryOpCache::add(one, two, long_cache));
  ASSERT_NE(long_result, nullptr);
  auto one_float = Ref<>::steal(PyFloat_FromDouble(1.0));
  auto two_float = Ref<>::steal(PyFloat_FromDouble(2.0));
  Ref<> float_result =
      Ref<>::steal(BinaryOpCache::add(one_float, two_float, float_cache));
  ASSERT_NE(float_result, nullptr);

  const ProfileLocation cold_location{nullptr, BCOffset{24}};
  BinaryOpCache* warm_cache = storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  BinaryOpCache* cold_cache = storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(cold_location.code, cold_location.bytecode_offset, warm_cache);
  collector.add(cold_location.code, cold_location.bytecode_offset, cold_cache);
  Ref<> warm_result = Ref<>::steal(BinaryOpCache::add(one, two, warm_cache));
  ASSERT_NE(warm_result, nullptr);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 2);

  const BinaryOpProfile* agreeing =
      profile.find<BinaryOpProfile>(agreeing_location);
  ASSERT_NE(agreeing, nullptr);
  EXPECT_EQ(agreeing->left_type, TLongCompact);
  EXPECT_EQ(agreeing->right_type, TLongCompact);

  EXPECT_EQ(profile.find<BinaryOpProfile>(disagreeing_location), nullptr);

  const BinaryOpProfile* cold = profile.find<BinaryOpProfile>(cold_location);
  ASSERT_NE(cold, nullptr);
  EXPECT_EQ(cold->left_type, TLongCompact);
  EXPECT_EQ(cold->right_type, TLongCompact);
}

TEST_F(BinaryOpCacheCodegenTest, ProfileMergesDuplicateCarriedUses) {
  // The same location reached via multiple inlined ProfileUseTypes records
  // one carried payload per use. Agreeing payloads merge into a single
  // entry; disagreeing ones drop the entry instead of last-write-wins.
  ProfileCollector collector;

  const ProfileLocation agreeing_location{nullptr, BCOffset{8}};
  collector.add(
      agreeing_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});
  collector.add(
      agreeing_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});

  const ProfileLocation disagreeing_location{nullptr, BCOffset{16}};
  collector.add(
      disagreeing_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});
  collector.add(
      disagreeing_location,
      ProfileEntry{BinaryOpProfile{TFloatExact, TFloatExact, TFloatExact}});

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 1);

  const BinaryOpProfile* agreeing =
      profile.find<BinaryOpProfile>(agreeing_location);
  ASSERT_NE(agreeing, nullptr);
  EXPECT_EQ(agreeing->left_type, TLong);
  EXPECT_EQ(agreeing->right_type, TLong);

  EXPECT_EQ(profile.find<BinaryOpProfile>(disagreeing_location), nullptr);
}

TEST_F(BinaryOpCacheCodegenTest, ProfileCollectorRecordsGuardFailures) {
  // Removing a location whose profile guard deopted drops both its live
  // caches and its carried uses; other locations are unaffected.
  PerCompilationStableStorage storage;
  ProfileCollector collector;

  const BCOffset stale_offset{8};
  BinaryOpCache* stale_cache =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(nullptr, stale_offset, stale_cache);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  Ref<> stale_result = Ref<>::steal(BinaryOpCache::add(one, two, stale_cache));
  ASSERT_NE(stale_result, nullptr);
  const ProfileLocation stale_location{nullptr, stale_offset};
  collector.add(
      stale_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});

  const BCOffset fresh_offset{16};
  BinaryOpCache* fresh_cache =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(nullptr, fresh_offset, fresh_cache);
  Ref<> fresh_result = Ref<>::steal(BinaryOpCache::add(one, two, fresh_cache));
  ASSERT_NE(fresh_result, nullptr);

  collector.recordGuardFailure(stale_location);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 1);
  EXPECT_EQ(collector.guardFailureCount(stale_location), 1);
  EXPECT_EQ(
      collector.guardFailureCount(ProfileLocation{nullptr, fresh_offset}), 0);
  EXPECT_EQ(profile.find<BinaryOpProfile>(stale_location), nullptr);
  EXPECT_NE(profile.find<BinaryOpProfile>(nullptr, fresh_offset), nullptr);

  collector.recordGuardFailure(stale_location);
  EXPECT_EQ(collector.guardFailureCount(stale_location), 2);

  collector.recordGuardFailure(ProfileLocation{nullptr, BCOffset{24}});
  EXPECT_EQ(
      collector.guardFailureCount(ProfileLocation{nullptr, BCOffset{24}}), 1);
}

TEST_F(BinaryOpCacheCodegenTest, ProfileDeoptedLocationsSuppressFindAndMerge) {
  // A removed location stays dead: re-adding it (live caches repopulating,
  // carried uses, or a callee profile merged back in) must not resurrect it
  // via find().
  PerCompilationStableStorage storage;
  ProfileCollector collector;

  const BCOffset stale_offset{8};
  BinaryOpCache* stale_cache =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(nullptr, stale_offset, stale_cache);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  Ref<> stale_result = Ref<>::steal(BinaryOpCache::add(one, two, stale_cache));
  ASSERT_NE(stale_result, nullptr);
  const ProfileLocation stale_location{nullptr, stale_offset};
  collector.add(
      stale_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});

  collector.recordGuardFailure(stale_location);

  Profile profile = collector.snapshot();
  EXPECT_TRUE(profile.isDeopted(stale_location));
  EXPECT_EQ(profile.find<BinaryOpProfile>(stale_location), nullptr);

  // Re-adding the same location after the deopt stays suppressed.
  collector.add(
      stale_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});
  Profile resnapshot = collector.snapshot();
  EXPECT_TRUE(resnapshot.isDeopted(stale_location));
  EXPECT_EQ(resnapshot.find<BinaryOpProfile>(stale_location), nullptr);
  EXPECT_TRUE(
      resnapshot.entries().find(stale_location) == resnapshot.entries().end());

  // Merging a callee profile that still holds the stale entry must not
  // resurrect it either (inlined-guard case).
  ProfileCollector callee;
  callee.add(
      stale_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});
  Profile callee_profile = callee.snapshot();
  ASSERT_NE(callee_profile.find<BinaryOpProfile>(stale_location), nullptr);
  profile.merge(std::move(callee_profile));
  EXPECT_TRUE(profile.isDeopted(stale_location));
  EXPECT_EQ(profile.find<BinaryOpProfile>(stale_location), nullptr);
  EXPECT_TRUE(
      profile.entries().find(stale_location) == profile.entries().end());
}

TEST_F(BinaryOpCacheCodegenTest, ProfileIndexesComparesByLocation) {
  ProfileCollector collector;
  const BCOffset long_offset{24};
  CompareCache long_cache{CompareOp::kEqual};
  collector.add(nullptr, long_offset, &long_cache);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  Ref<> long_result = Ref<>::steal(CompareCache::equal(one, two, &long_cache));
  ASSERT_NE(long_result, nullptr);
  EXPECT_EQ(long_result.get(), Py_False);

  const BCOffset mixed_offset{48};
  CompareCache mixed_cache{CompareOp::kEqual};
  collector.add(nullptr, mixed_offset, &mixed_cache);
  auto mixed_str = Ref<>::steal(PyUnicode_FromString("x"));
  Ref<> mixed_result =
      Ref<>::steal(CompareCache::equal(one, mixed_str, &mixed_cache));
  ASSERT_NE(mixed_result, nullptr);
  EXPECT_EQ(mixed_result.get(), Py_False);

  const BCOffset float_offset{12};
  CompareCache float_cache{CompareOp::kEqual};
  collector.add(nullptr, float_offset, &float_cache);
  auto one_float = Ref<>::steal(PyFloat_FromDouble(1.0));
  auto two_float = Ref<>::steal(PyFloat_FromDouble(2.0));
  Ref<> float_result =
      Ref<>::steal(CompareCache::equal(one_float, two_float, &float_cache));
  ASSERT_NE(float_result, nullptr);
  EXPECT_EQ(float_result.get(), Py_False);

  const BCOffset unicode_offset{6};
  CompareCache unicode_cache{CompareOp::kEqual};
  collector.add(nullptr, unicode_offset, &unicode_cache);
  auto left_unicode = Ref<>::steal(PyUnicode_FromString("left"));
  auto right_unicode = Ref<>::steal(PyUnicode_FromString("right"));
  Ref<> unicode_result = Ref<>::steal(
      CompareCache::equal(left_unicode, right_unicode, &unicode_cache));
  ASSERT_NE(unicode_result, nullptr);
  EXPECT_EQ(unicode_result.get(), Py_False);

  const BCOffset cold_offset{60};
  CompareCache cold_cache{CompareOp::kEqual};
  collector.add(nullptr, cold_offset, &cold_cache);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 3);

  const CompareProfile* long_profile =
      profile.find<CompareProfile>(nullptr, long_offset);
  ASSERT_NE(long_profile, nullptr);
  EXPECT_EQ(long_profile->left_type, TLongCompact);
  EXPECT_EQ(long_profile->right_type, TLongCompact);
  EXPECT_EQ(long_profile->res_type, TBool);

  const CompareProfile* float_profile =
      profile.find<CompareProfile>(nullptr, float_offset);
  ASSERT_NE(float_profile, nullptr);
  EXPECT_EQ(float_profile->left_type, TFloatExact);
  EXPECT_EQ(float_profile->right_type, TFloatExact);
  EXPECT_EQ(float_profile->res_type, TBool);

  const CompareProfile* unicode_profile =
      profile.find<CompareProfile>(nullptr, unicode_offset);
  ASSERT_NE(unicode_profile, nullptr);
  EXPECT_EQ(unicode_profile->left_type, TUnicodeExact);
  EXPECT_EQ(unicode_profile->right_type, TUnicodeExact);
  EXPECT_EQ(unicode_profile->res_type, TBool);

  // Mixed operand types go generic, so the site produces no profile entry.
  EXPECT_EQ(profile.find<CompareProfile>(nullptr, mixed_offset), nullptr);
  // A cache that was never called produces no profile entry either.
  EXPECT_EQ(profile.find<CompareProfile>(nullptr, cold_offset), nullptr);
}

TEST_F(BinaryOpCacheCodegenTest, ProfileIndexesToBoolByLocation) {
  ProfileCollector collector;
  const BCOffset list_offset{24};
  ToBoolCache list_cache;
  collector.add(nullptr, list_offset, &list_cache);
  auto list = Ref<>::steal(PyList_New(0));
  Ref<> list_result = Ref<>::steal(ToBoolCache::invoke(list, &list_cache));
  ASSERT_NE(list_result, nullptr);
  EXPECT_EQ(list_result.get(), Py_False);

  const BCOffset none_offset{48};
  ToBoolCache none_cache;
  collector.add(nullptr, none_offset, &none_cache);
  Ref<> none_result = Ref<>::steal(ToBoolCache::invoke(Py_None, &none_cache));
  ASSERT_NE(none_result, nullptr);
  EXPECT_EQ(none_result.get(), Py_False);

  const BCOffset generic_offset{16};
  ToBoolCache generic_cache;
  collector.add(nullptr, generic_offset, &generic_cache);
  auto dict = Ref<>::steal(PyDict_New());
  Ref<> generic_result =
      Ref<>::steal(ToBoolCache::invoke(dict, &generic_cache));
  ASSERT_NE(generic_result, nullptr);

  const BCOffset cold_offset{60};
  ToBoolCache cold_cache;
  collector.add(nullptr, cold_offset, &cold_cache);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 3);

  const ToBoolProfile* list_profile =
      profile.find<ToBoolProfile>(nullptr, list_offset);
  ASSERT_NE(list_profile, nullptr);
  EXPECT_EQ(list_profile->operand_type, TListExact);
  EXPECT_EQ(list_profile->res_type, TBool);
  EXPECT_FALSE(list_profile->generic);

  const ToBoolProfile* none_profile =
      profile.find<ToBoolProfile>(nullptr, none_offset);
  ASSERT_NE(none_profile, nullptr);
  EXPECT_EQ(none_profile->operand_type, TNoneType);
  EXPECT_EQ(none_profile->res_type, TBool);
  EXPECT_FALSE(none_profile->generic);

  // A cache that fell back to generic produces an explicitly generic
  // profile entry, not no entry: the recompile must know not to use the
  // interpreter's specialized opcode.
  const ToBoolProfile* generic_profile =
      profile.find<ToBoolProfile>(nullptr, generic_offset);
  ASSERT_NE(generic_profile, nullptr);
  EXPECT_EQ(generic_profile->operand_type, TObject);
  EXPECT_EQ(generic_profile->res_type, TBool);
  EXPECT_TRUE(generic_profile->generic);
  // A cache that was never called produces no profile entry either.
  EXPECT_EQ(profile.find<ToBoolProfile>(nullptr, cold_offset), nullptr);
}

TEST_F(BinaryOpCacheCodegenTest, ProfileMergesToBoolGenericOverSpecific) {
  ProfileCollector collector;
  const BCOffset offset{8};
  ToBoolCache specific_cache;
  collector.add(nullptr, offset, &specific_cache);
  auto list = Ref<>::steal(PyList_New(0));
  ASSERT_NE(Ref<>::steal(ToBoolCache::invoke(list, &specific_cache)), nullptr);
  ToBoolCache generic_cache;
  collector.add(nullptr, offset, &generic_cache);
  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(Ref<>::steal(ToBoolCache::invoke(dict, &generic_cache)), nullptr);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 1);
  const ToBoolProfile* merged = profile.find<ToBoolProfile>(nullptr, offset);
  ASSERT_NE(merged, nullptr);
  EXPECT_TRUE(merged->generic);
}

#endif

#if defined(Py_GIL_DISABLED) && !defined(ENABLE_PREFORK_MODEL)
TEST_F(BinaryOpCacheCodegenTest, ProfileExcludesAttributeCacheKinds) {
  ProfileCollector collector;
  const ProfileLocation binary_location{nullptr, BCOffset{8}};
  collector.add(binary_location, BinaryOpProfile{TLong, TLong, TLong});

  CompareCache compare_cache{CompareOp::kEqual};
  auto one = Ref<>::steal(PyLong_FromLong(1));
  ASSERT_NE(
      Ref<>::steal(CompareCache::equal(one, one, &compare_cache)), nullptr);
  collector.add(nullptr, BCOffset{16}, &compare_cache);
  collector.add(
      ProfileLocation{nullptr, BCOffset{24}},
      CompareProfile{TLong, TLong, TBool});
  collector.add(
      ProfileLocation{nullptr, BCOffset{32}},
      LoadAttrProfile{&PyLong_Type, std::nullopt, false});
  collector.add(
      ProfileLocation{nullptr, BCOffset{40}},
      StoreAttrProfile{&PyLong_Type, std::nullopt, false});

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 3);
  EXPECT_NE(profile.find<BinaryOpProfile>(binary_location), nullptr);
  EXPECT_NE(profile.find<CompareProfile>(nullptr, BCOffset{16}), nullptr);
  EXPECT_NE(profile.find<CompareProfile>(nullptr, BCOffset{24}), nullptr);
}

TEST_F(BinaryOpCacheCodegenTest, ConcurrentSnapshotsPreserveGenericFallback) {
  struct Operation {
    BinaryOpKind kind;
    PyObject* (*invoke)(PyObject*, PyObject*, BinaryOpCache*);
    double expected;
  };
  const Operation operations[] = {
      {BinaryOpKind::kAdd, BinaryOpCache::add, 8.0},
      {BinaryOpKind::kMultiply, BinaryOpCache::multiply, 12.0},
      {BinaryOpKind::kSubtract, BinaryOpCache::subtract, 4.0},
      {BinaryOpKind::kTrueDivide, BinaryOpCache::trueDivide, 3.0}};
  for (const Operation& op : operations) {
    checkConcurrentSnapshots<BinaryOpCache, BinaryOpProfile>(
        op.kind,
        op.invoke,
        op.expected,
        op.kind == BinaryOpKind::kTrueDivide ? std::optional<Type>{TFloatExact}
                                             : std::nullopt);
  }
}

TEST_F(
    BinaryOpCacheCodegenTest,
    ConcurrentCompareSnapshotsPreserveGenericFallback) {
  struct Operation {
    CompareOp kind;
    PyObject* (*invoke)(PyObject*, PyObject*, CompareCache*);
    bool expected;
  };
  const Operation operations[] = {
      {CompareOp::kEqual, CompareCache::equal, false},
      {CompareOp::kNotEqual, CompareCache::notEqual, true},
      {CompareOp::kLessThan, CompareCache::lessThan, false},
      {CompareOp::kLessThanEqual, CompareCache::lessThanEqual, false},
      {CompareOp::kGreaterThan, CompareCache::greaterThan, true},
      {CompareOp::kGreaterThanEqual, CompareCache::greaterThanEqual, true}};
  for (const Operation& op : operations) {
    checkConcurrentSnapshots<CompareCache, CompareProfile>(
        op.kind, op.invoke, op.expected, TBool);
  }
}
#endif

#if !defined(ENABLE_PREFORK_MODEL) && defined(ENABLE_LIGHTWEIGHT_FRAMES) && \
    (defined(__APPLE__) || defined(__linux__))
TEST_F(BinaryOpCacheCodegenTest, RecompileSpecializesFromBinaryOpProfile) {
  const char* src = R"(
def test(a, b):
  return a + b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto lhs = Ref<>::steal(PyLong_FromLong(1));
  auto rhs = Ref<>::steal(PyLong_FromLong(2));
  PyObject* args[] = {lhs, rhs};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 3);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);
  const BinaryOpProfile* binary_op_profile =
      profile.find<BinaryOpProfile>(profile.entries().begin()->first);
  ASSERT_NE(binary_op_profile, nullptr);
  EXPECT_EQ(binary_op_profile->left_type, TLongCompact);
  EXPECT_EQ(binary_op_profile->right_type, TLongCompact);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = recompiled.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kBinaryOp)], 0);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kLongBinaryOp)], 1);

  auto recompiled_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(recompiled_result, nullptr);
  EXPECT_EQ(PyLong_AsLong(recompiled_result), 3);
}

TEST_F(BinaryOpCacheCodegenTest, RecompileSpecializesFromCompareProfile) {
  const char* src = R"(
def test(a, b):
  return a == b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto lhs = Ref<>::steal(PyLong_FromLong(1));
  auto rhs = Ref<>::steal(PyLong_FromLong(2));
  PyObject* args[] = {lhs, rhs};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result.get(), Py_False);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);
  const CompareProfile* compare_profile =
      profile.find<CompareProfile>(profile.entries().begin()->first);
  ASSERT_NE(compare_profile, nullptr);
  EXPECT_EQ(compare_profile->left_type, TLongCompact);
  EXPECT_EQ(compare_profile->right_type, TLongCompact);
  EXPECT_EQ(compare_profile->res_type, TBool);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = recompiled.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kCompare)], 0);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kLongCompare)], 0);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kPrimitiveCompare)], 1);

  auto recompiled_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(recompiled_result, nullptr);
  EXPECT_EQ(recompiled_result.get(), Py_False);
}

#if PY_VERSION_HEX >= 0x030E0000
TEST_F(BinaryOpCacheCodegenTest, RecompileSpecializesFromToBoolProfile) {
  // With a recompile threshold set, the initial compile must not use the
  // interpreter's TO_BOOL specialization; it emits a ToBool cache whose
  // profile the recompile then turns into a type guard.
  // High enough that the single call below does not trigger a background
  // recompile before the profile is snapshotted.
  getMutableConfig().recompile_threshold = 100;
  const char* src = R"(
def test(a):
  return "y" if a else "n"
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  auto initial = Compiler().compile(func);
  ASSERT_TRUE(initial.has_value());
  EXPECT_EQ(
      initial->hir_opcode_counts[static_cast<size_t>(Opcode::kToBool)], 1);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto list = Ref<>::steal(PyList_New(0));
  PyObject* args[] = {list};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 1, nullptr));
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(PyUnicode_CompareWithASCIIString(result, "n"), 0);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);
  const ToBoolProfile* to_bool_profile =
      profile.find<ToBoolProfile>(profile.entries().begin()->first);
  ASSERT_NE(to_bool_profile, nullptr);
  EXPECT_EQ(to_bool_profile->operand_type, TListExact);
  EXPECT_EQ(to_bool_profile->res_type, TBool);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = recompiled.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kToBool)], 0);
  // The profile use survives on every build; on free-threaded builds the
  // guard itself is rewritten by later passes, so only check its count
  // where it is preserved verbatim.
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);
#ifndef Py_GIL_DISABLED
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kGuardType)], 1);
#endif

  auto empty_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 1, nullptr));
  ASSERT_NE(empty_result, nullptr);
  ASSERT_EQ(PyUnicode_CompareWithASCIIString(empty_result, "n"), 0);

  auto one_list = Ref<>::steal(PyList_New(1));
  ASSERT_NE(one_list, nullptr);
  PyList_SET_ITEM(one_list.get(), 0, PyLong_FromLong(1));
  PyObject* full_args[] = {one_list};
  auto full_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), full_args, 1, nullptr));
  ASSERT_NE(full_result, nullptr);
  ASSERT_EQ(PyUnicode_CompareWithASCIIString(full_result, "y"), 0);

  // A non-list operand deopts the guard and still answers correctly.
  auto num = Ref<>::steal(PyLong_FromLong(5));
  PyObject* num_args[] = {num};
  auto num_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), num_args, 1, nullptr));
  ASSERT_NE(num_result, nullptr);
  ASSERT_EQ(PyUnicode_CompareWithASCIIString(num_result, "y"), 0);
}

TEST_F(
    BinaryOpCacheCodegenTest,
    RecompileEmitsGenericToBoolFromGenericProfile) {
  // Warm the interpreter so TO_BOOL specializes to TO_BOOL_LIST before
  // the JIT compile: without an explicit generic profile entry, the
  // recompile would reuse that specialization and guard on lists. With
  // one, it must emit a generic, non-cached truthiness operation with no
  // guard at all.
  const char* src = R"(
def test(a):
  return "y" if a else "n"
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  auto warm_list = Ref<>::steal(PyList_New(0));
  for (int i = 0; i < 20; ++i) {
    ASSERT_NE(Ref<>::steal(PyObject_CallOneArg(func, warm_list)), nullptr);
  }

  getMutableConfig().recompile_threshold = 100;
  auto initial = Compiler().compile(func);
  ASSERT_TRUE(initial.has_value());
  EXPECT_EQ(
      initial->hir_opcode_counts[static_cast<size_t>(Opcode::kToBool)], 1);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto dict = Ref<>::steal(PyDict_New());
  PyObject* args[] = {dict};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 1, nullptr));
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(PyUnicode_CompareWithASCIIString(result, "n"), 0);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);
  const ToBoolProfile* to_bool_profile =
      profile.find<ToBoolProfile>(profile.entries().begin()->first);
  ASSERT_NE(to_bool_profile, nullptr);
  EXPECT_TRUE(to_bool_profile->generic);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = recompiled.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kToBool)], 0);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kGuardType)], 0);
  // The generic entry is carried forward for later recompiles.
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);

  auto dict_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 1, nullptr));
  ASSERT_NE(dict_result, nullptr);
  ASSERT_EQ(PyUnicode_CompareWithASCIIString(dict_result, "n"), 0);

  auto one_list = Ref<>::steal(PyList_New(1));
  ASSERT_NE(one_list, nullptr);
  PyList_SET_ITEM(one_list.get(), 0, PyLong_FromLong(1));
  PyObject* full_args[] = {one_list};
  auto full_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), full_args, 1, nullptr));
  ASSERT_NE(full_result, nullptr);
  ASSERT_EQ(PyUnicode_CompareWithASCIIString(full_result, "y"), 0);

  auto num = Ref<>::steal(PyLong_FromLong(5));
  PyObject* num_args[] = {num};
  auto num_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), num_args, 1, nullptr));
  ASSERT_NE(num_result, nullptr);
  ASSERT_EQ(PyUnicode_CompareWithASCIIString(num_result, "y"), 0);
}
#endif

TEST_F(BinaryOpCacheCodegenTest, ProfileMergesCarriedPayloads) {
  PerCompilationStableStorage storage;
  ProfileCollector collector;

  // A carried-only location is emitted as-is.
  const ProfileLocation carried_location{nullptr, BCOffset{8}};
  collector.add(
      carried_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});

  // A carried payload agreeing with a live cache collapses to one entry.
  const ProfileLocation agreeing_location{nullptr, BCOffset{16}};
  BinaryOpCache* agreeing_cache =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(
      agreeing_location.code,
      agreeing_location.bytecode_offset,
      agreeing_cache);
  collector.add(
      agreeing_location,
      ProfileEntry{BinaryOpProfile{TLongCompact, TLongCompact, TLongCompact}});
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  Ref<> agreeing_result =
      Ref<>::steal(BinaryOpCache::add(one, two, agreeing_cache));
  ASSERT_NE(agreeing_result, nullptr);

  // A live cache overwrites a conflicting carried payload.
  const ProfileLocation conflicting_location{nullptr, BCOffset{24}};
  BinaryOpCache* conflicting_cache =
      storage.allocateBinaryOpCache(BinaryOpKind::kAdd);
  collector.add(
      conflicting_location.code,
      conflicting_location.bytecode_offset,
      conflicting_cache);
  collector.add(
      conflicting_location, ProfileEntry{BinaryOpProfile{TLong, TLong, TLong}});
  auto one_float = Ref<>::steal(PyFloat_FromDouble(1.0));
  auto two_float = Ref<>::steal(PyFloat_FromDouble(2.0));
  Ref<> conflicting_result =
      Ref<>::steal(BinaryOpCache::add(one_float, two_float, conflicting_cache));
  ASSERT_NE(conflicting_result, nullptr);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 3);

  const BinaryOpProfile* carried =
      profile.find<BinaryOpProfile>(carried_location);
  ASSERT_NE(carried, nullptr);
  EXPECT_EQ(carried->left_type, TLong);
  EXPECT_EQ(carried->right_type, TLong);

  const BinaryOpProfile* agreeing =
      profile.find<BinaryOpProfile>(agreeing_location);
  ASSERT_NE(agreeing, nullptr);
  EXPECT_EQ(agreeing->left_type, TLongCompact);
  EXPECT_EQ(agreeing->right_type, TLongCompact);

  const BinaryOpProfile* conflicting =
      profile.find<BinaryOpProfile>(conflicting_location);
  ASSERT_NE(conflicting, nullptr);
  EXPECT_EQ(conflicting->left_type, TFloatExact);
  EXPECT_EQ(conflicting->right_type, TFloatExact);
}

TEST_F(BinaryOpCacheCodegenTest, ProfileMergesCarriedComparePayloads) {
  ProfileCollector collector;

  // A carried-only location is emitted as-is.
  const ProfileLocation carried_location{nullptr, BCOffset{8}};
  collector.add(
      carried_location, ProfileEntry{CompareProfile{TLong, TLong, TBool}});

  // A carried payload agreeing with a live cache collapses to one entry.
  const ProfileLocation agreeing_location{nullptr, BCOffset{16}};
  CompareCache agreeing_cache{CompareOp::kEqual};
  collector.add(
      agreeing_location.code,
      agreeing_location.bytecode_offset,
      &agreeing_cache);
  collector.add(
      agreeing_location,
      ProfileEntry{CompareProfile{TLongCompact, TLongCompact, TBool}});
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  Ref<> agreeing_result =
      Ref<>::steal(CompareCache::equal(one, two, &agreeing_cache));
  ASSERT_NE(agreeing_result, nullptr);

  // A live cache overwrites a conflicting carried payload.
  const ProfileLocation conflicting_location{nullptr, BCOffset{24}};
  CompareCache conflicting_cache{CompareOp::kEqual};
  collector.add(
      conflicting_location.code,
      conflicting_location.bytecode_offset,
      &conflicting_cache);
  collector.add(
      conflicting_location, ProfileEntry{CompareProfile{TLong, TLong, TBool}});
  auto one_float = Ref<>::steal(PyFloat_FromDouble(1.0));
  auto two_float = Ref<>::steal(PyFloat_FromDouble(2.0));
  Ref<> conflicting_result = Ref<>::steal(
      CompareCache::equal(one_float, two_float, &conflicting_cache));
  ASSERT_NE(conflicting_result, nullptr);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 3);

  const CompareProfile* carried =
      profile.find<CompareProfile>(carried_location);
  ASSERT_NE(carried, nullptr);
  EXPECT_EQ(carried->left_type, TLong);
  EXPECT_EQ(carried->right_type, TLong);
  EXPECT_EQ(carried->res_type, TBool);

  const CompareProfile* agreeing =
      profile.find<CompareProfile>(agreeing_location);
  ASSERT_NE(agreeing, nullptr);
  EXPECT_EQ(agreeing->left_type, TLongCompact);
  EXPECT_EQ(agreeing->right_type, TLongCompact);
  EXPECT_EQ(agreeing->res_type, TBool);

  const CompareProfile* conflicting =
      profile.find<CompareProfile>(conflicting_location);
  ASSERT_NE(conflicting, nullptr);
  EXPECT_EQ(conflicting->left_type, TFloatExact);
  EXPECT_EQ(conflicting->right_type, TFloatExact);
  EXPECT_EQ(conflicting->res_type, TBool);
}

TEST_F(BinaryOpCacheCodegenTest, RecompilePersistsProfileAcrossRecompiles) {
  const char* src = R"(
def test(a, b):
  return a + b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto lhs = Ref<>::steal(PyLong_FromLong(1));
  auto rhs = Ref<>::steal(PyLong_FromLong(2));
  PyObject* args[] = {lhs, rhs};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 3);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  const hir::OpcodeCounts& first_counts = first->hirOpcodeCounts();
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kBinaryOp)], 1);
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 0);

  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);

  CompiledFunctionData second = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = second.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kBinaryOp)], 0);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kLongBinaryOp)], 1);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);

  auto recompiled_result = Ref<>::steal(second.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(recompiled_result, nullptr);
  EXPECT_EQ(PyLong_AsLong(recompiled_result), 3);

  // The recompiled code has no BinaryOp cache left, so this entry can only
  // come from the carried payload.
  ASSERT_NE(second.profile_collector, nullptr);
  Profile carried_profile = second.profile_collector->snapshot();
  ASSERT_EQ(carried_profile.entries().size(), 1);
  const BinaryOpProfile* carried = carried_profile.find<BinaryOpProfile>(
      carried_profile.entries().begin()->first);
  ASSERT_NE(carried, nullptr);
  EXPECT_EQ(carried->left_type, TLongCompact);
  EXPECT_EQ(carried->right_type, TLongCompact);

  CompiledFunctionData third = recompileWithProfile(func, carried_profile);
  const hir::OpcodeCounts& third_counts = third.hir_opcode_counts;
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kBinaryOp)], 0);
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kLongBinaryOp)], 1);
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);

  auto rerecompiled_result = Ref<>::steal(third.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(rerecompiled_result, nullptr);
  EXPECT_EQ(PyLong_AsLong(rerecompiled_result), 3);
}

TEST_F(
    BinaryOpCacheCodegenTest,
    RecompilePersistsCompareProfileAcrossRecompiles) {
  const char* src = R"(
def test(a, b):
  return a == b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto lhs = Ref<>::steal(PyLong_FromLong(1));
  auto rhs = Ref<>::steal(PyLong_FromLong(2));
  PyObject* args[] = {lhs, rhs};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result.get(), Py_False);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  const hir::OpcodeCounts& first_counts = first->hirOpcodeCounts();
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kCompare)], 1);
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 0);

  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);

  CompiledFunctionData second = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = second.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kCompare)], 0);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kLongCompare)], 0);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kPrimitiveCompare)], 1);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);

  auto recompiled_result = Ref<>::steal(second.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(recompiled_result, nullptr);
  EXPECT_EQ(recompiled_result.get(), Py_False);

  // The recompiled code has no Compare cache left, so this entry can only
  // come from the carried payload.
  ASSERT_NE(second.profile_collector, nullptr);
  Profile carried_profile = second.profile_collector->snapshot();
  ASSERT_EQ(carried_profile.entries().size(), 1);
  const CompareProfile* carried = carried_profile.find<CompareProfile>(
      carried_profile.entries().begin()->first);
  ASSERT_NE(carried, nullptr);
  EXPECT_EQ(carried->left_type, TLongCompact);
  EXPECT_EQ(carried->right_type, TLongCompact);
  EXPECT_EQ(carried->res_type, TBool);

  CompiledFunctionData third = recompileWithProfile(func, carried_profile);
  const hir::OpcodeCounts& third_counts = third.hir_opcode_counts;
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kCompare)], 0);
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kLongCompare)], 0);
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kPrimitiveCompare)], 1);
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);

  auto rerecompiled_result = Ref<>::steal(third.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(rerecompiled_result, nullptr);
  EXPECT_EQ(rerecompiled_result.get(), Py_False);
}

TEST_F(BinaryOpCacheCodegenTest, ContainsCacheSpecializesOnContainerTypes) {
  ContainsCache cache;
  EXPECT_EQ(
      cache.specializedTypes(),
      (ContainsCache::ContainsSpecialization{
          SpecializedType::kUninitialized, SpecializedType::kUninitialized}));

  auto expect_container_type = [](const ContainsCache& cache,
                                  SpecializedType container_type) {
    EXPECT_EQ(
        cache.specializedTypes(),
        (ContainsCache::ContainsSpecialization{
            container_type, SpecializedType::kBool}));
  };

  // Unicode containers specialize on the container type; the needle is
  // never specialized.
  auto hello = Ref<>::steal(PyUnicode_FromString("hello"));
  auto needle = Ref<>::steal(PyUnicode_FromString("ell"));
  EXPECT_EQ(ContainsCache::contains(needle, hello, &cache), 1);
  expect_container_type(cache, SpecializedType::kUnicode);
  auto missing = Ref<>::steal(PyUnicode_FromString("z"));
  EXPECT_EQ(ContainsCache::contains(missing, hello, &cache), 0);
  expect_container_type(cache, SpecializedType::kUnicode);

  // A container of a different specialized type steps the cache down to
  // the generic path, which still answers correctly.
  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  EXPECT_EQ(ContainsCache::contains(one, dict, &cache), 1);
  EXPECT_EQ(
      cache.specializedTypes(),
      (ContainsCache::ContainsSpecialization{
          SpecializedType::kGeneric, SpecializedType::kGeneric}));

  // Dict containers specialize, and an unhashable needle is an error
  // (from PyDict_Contains) rather than a step-down.
  ContainsCache dict_cache;
  EXPECT_EQ(ContainsCache::contains(one, dict, &dict_cache), 1);
  EXPECT_EQ(
      dict_cache.specializedTypes(),
      (ContainsCache::ContainsSpecialization{
          SpecializedType::kDict, SpecializedType::kBool}));
  auto unhashable = Ref<>::steal(PyList_New(0));
  EXPECT_EQ(ContainsCache::contains(unhashable, dict, &dict_cache), -1);
  EXPECT_TRUE(PyErr_Occurred());
  PyErr_Clear();
  EXPECT_EQ(
      dict_cache.specializedTypes(),
      (ContainsCache::ContainsSpecialization{
          SpecializedType::kDict, SpecializedType::kBool}));

  // notContains negates, preserves errors, and shares the specialization.
  EXPECT_EQ(ContainsCache::notContains(one, dict, &dict_cache), 0);
  EXPECT_EQ(ContainsCache::notContains(two, dict, &dict_cache), 1);
  EXPECT_EQ(ContainsCache::notContains(unhashable, dict, &dict_cache), -1);
  EXPECT_TRUE(PyErr_Occurred());
  PyErr_Clear();

  // Set containers specialize.
  ContainsCache set_cache;
  auto set = Ref<>::steal(PySet_New(nullptr));
  ASSERT_NE(set, nullptr);
  ASSERT_EQ(PySet_Add(set.get(), one.get()), 0);
  EXPECT_EQ(ContainsCache::contains(one, set, &set_cache), 1);
  expect_container_type(set_cache, SpecializedType::kSet);
  EXPECT_EQ(ContainsCache::contains(two, set, &set_cache), 0);
  EXPECT_EQ(
      set_cache.specializedTypes(),
      (ContainsCache::ContainsSpecialization{
          SpecializedType::kSet, SpecializedType::kBool}));

  // Frozenset containers specialize separately from sets, and the set
  // sequence slot's fallback answers set-key membership.
  ContainsCache frozenset_cache;
  auto inner = Ref<>::steal(PyFrozenSet_New(set.get()));
  ASSERT_NE(inner, nullptr);
  auto outer_items = Ref<>::steal(PyTuple_Pack(1, inner.get()));
  auto outer = Ref<>::steal(PyFrozenSet_New(outer_items.get()));
  ASSERT_NE(outer, nullptr);
  EXPECT_EQ(ContainsCache::contains(inner, outer, &frozenset_cache), 1);
  EXPECT_EQ(
      frozenset_cache.specializedTypes(),
      (ContainsCache::ContainsSpecialization{
          SpecializedType::kFrozenSet, SpecializedType::kBool}));

  // Anything else (here, a list) goes generic.
  ContainsCache generic_cache;
  auto list = Ref<>::steal(PyList_New(2));
  ASSERT_NE(list, nullptr);
  PyList_SET_ITEM(list.get(), 0, Ref<>::steal(PyLong_FromLong(1)).release());
  PyList_SET_ITEM(list.get(), 1, Ref<>::steal(PyLong_FromLong(2)).release());
  EXPECT_EQ(ContainsCache::contains(one, list, &generic_cache), 1);
  EXPECT_EQ(ContainsCache::contains(two, list, &generic_cache), 1);
  EXPECT_EQ(
      generic_cache.specializedTypes(),
      (ContainsCache::ContainsSpecialization{
          SpecializedType::kGeneric, SpecializedType::kGeneric}));
}

TEST_F(BinaryOpCacheCodegenTest, ProfileIndexesContainsCachesByLocation) {
  PerCompilationStableStorage storage;
  ProfileCollector collector;

  const BCOffset dict_offset{24};
  ContainsCache* dict_cache = storage.allocateContainsCache();
  collector.add(nullptr, dict_offset, dict_cache);
  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  EXPECT_EQ(ContainsCache::contains(one, dict, dict_cache), 1);

  const BCOffset set_offset{48};
  ContainsCache* set_cache = storage.allocateContainsCache();
  collector.add(nullptr, set_offset, set_cache);
  auto set = Ref<>::steal(PySet_New(nullptr));
  ASSERT_NE(set, nullptr);
  ASSERT_EQ(PySet_Add(set.get(), one.get()), 0);
  EXPECT_EQ(ContainsCache::contains(one, set, set_cache), 1);

  const BCOffset unicode_offset{12};
  ContainsCache* unicode_cache = storage.allocateContainsCache();
  collector.add(nullptr, unicode_offset, unicode_cache);
  auto hello = Ref<>::steal(PyUnicode_FromString("hello"));
  auto needle = Ref<>::steal(PyUnicode_FromString("ell"));
  EXPECT_EQ(ContainsCache::contains(needle, hello, unicode_cache), 1);

  const BCOffset frozenset_offset{6};
  ContainsCache* frozenset_cache = storage.allocateContainsCache();
  collector.add(nullptr, frozenset_offset, frozenset_cache);
  auto frozenset = Ref<>::steal(PyFrozenSet_New(set.get()));
  ASSERT_NE(frozenset, nullptr);
  EXPECT_EQ(ContainsCache::contains(one, frozenset, frozenset_cache), 1);

  const BCOffset generic_offset{60};
  ContainsCache* generic_cache = storage.allocateContainsCache();
  collector.add(nullptr, generic_offset, generic_cache);
  auto list = Ref<>::steal(PyList_New(1));
  ASSERT_NE(list, nullptr);
  PyList_SET_ITEM(list.get(), 0, Ref<>::steal(PyLong_FromLong(1)).release());
  EXPECT_EQ(ContainsCache::contains(one, list, generic_cache), 1);

  const BCOffset cold_offset{72};
  ContainsCache* cold_cache = storage.allocateContainsCache();
  collector.add(nullptr, cold_offset, cold_cache);

  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 5);

  const CompareProfile* dict_profile =
      profile.find<CompareProfile>(nullptr, dict_offset);
  ASSERT_NE(dict_profile, nullptr);
  EXPECT_EQ(dict_profile->left_type, TObject);
  EXPECT_EQ(dict_profile->right_type, TDictExact);
  EXPECT_EQ(dict_profile->res_type, TBool);

  const CompareProfile* set_profile =
      profile.find<CompareProfile>(nullptr, set_offset);
  ASSERT_NE(set_profile, nullptr);
  EXPECT_EQ(set_profile->left_type, TObject);
  EXPECT_EQ(set_profile->right_type, TSetExact);
  EXPECT_EQ(set_profile->res_type, TBool);

  const CompareProfile* unicode_profile =
      profile.find<CompareProfile>(nullptr, unicode_offset);
  ASSERT_NE(unicode_profile, nullptr);
  EXPECT_EQ(unicode_profile->left_type, TObject);
  EXPECT_EQ(unicode_profile->right_type, TUnicodeExact);
  EXPECT_EQ(unicode_profile->res_type, TBool);

  const CompareProfile* frozenset_profile =
      profile.find<CompareProfile>(nullptr, frozenset_offset);
  ASSERT_NE(frozenset_profile, nullptr);
  EXPECT_EQ(frozenset_profile->left_type, TObject);
  EXPECT_EQ(frozenset_profile->right_type, TFrozenSetExact);
  EXPECT_EQ(frozenset_profile->res_type, TBool);

  // Generic containers produce an unspecialized entry so a recompile knows the
  // site is polymorphic. Caches that were never called produce no entry.
  const CompareProfile* generic_profile =
      profile.find<CompareProfile>(nullptr, generic_offset);
  ASSERT_NE(generic_profile, nullptr);
  EXPECT_EQ(generic_profile->left_type, TObject);
  EXPECT_EQ(generic_profile->right_type, TObject);
  EXPECT_EQ(generic_profile->res_type, TBool);
  EXPECT_EQ(profile.find<CompareProfile>(nullptr, cold_offset), nullptr);
}

TEST_F(BinaryOpCacheCodegenTest, RecompileSpecializesFromContainsProfile) {
  const char* src = R"(
def test(a, b):
  return a in b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  PyObject* args[] = {one.get(), dict.get()};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result.get(), Py_True);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  const hir::OpcodeCounts& first_counts = first->hirOpcodeCounts();
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kCompareBool)], 1);
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 0);

  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);
  const CompareProfile* contains_profile =
      profile.find<CompareProfile>(profile.entries().begin()->first);
  ASSERT_NE(contains_profile, nullptr);
  EXPECT_EQ(contains_profile->left_type, TObject);
  EXPECT_EQ(contains_profile->right_type, TDictExact);
  EXPECT_EQ(contains_profile->res_type, TBool);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = recompiled.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kCompareBool)], 1);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);
  // The container guard from the profile survives GuardTypeRemoval: it is
  // what enforces the specialization the recompile was built from.
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kGuardType)], 1);

  auto recompiled_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(recompiled_result, nullptr);
  EXPECT_EQ(recompiled_result.get(), Py_True);

  // A container of a different type still answers correctly: the profile
  // guard deopts to the interpreter rather than mis-answering.
  auto list = Ref<>::steal(PyList_New(2));
  ASSERT_NE(list, nullptr);
  PyList_SET_ITEM(list.get(), 0, Ref<>::steal(PyLong_FromLong(1)).release());
  PyList_SET_ITEM(list.get(), 1, Ref<>::steal(PyLong_FromLong(2)).release());
  auto three = Ref<>::steal(PyLong_FromLong(3));
  PyObject* list_args[] = {three.get(), list.get()};
  auto list_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), list_args, 2, nullptr));
  ASSERT_NE(list_result, nullptr);
  EXPECT_EQ(list_result.get(), Py_False);
}

TEST_F(BinaryOpCacheCodegenTest, RecompileSpecializesNotInFromContainsProfile) {
  const char* src = R"(
def test(a, b):
  return a not in b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  PyObject* args[] = {one.get(), dict.get()};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result.get(), Py_False);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  const hir::OpcodeCounts& first_counts = first->hirOpcodeCounts();
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kCompareBool)], 1);
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 0);

  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);
  const CompareProfile* contains_profile =
      profile.find<CompareProfile>(profile.entries().begin()->first);
  ASSERT_NE(contains_profile, nullptr);
  EXPECT_EQ(contains_profile->left_type, TObject);
  EXPECT_EQ(contains_profile->right_type, TDictExact);
  EXPECT_EQ(contains_profile->res_type, TBool);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = recompiled.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kCompareBool)], 1);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kGuardType)], 1);

  // The recompile's container type is statically known from the profile
  // guard, so it uses the dict fast path with the result negated.
  auto recompiled_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(recompiled_result, nullptr);
  EXPECT_EQ(recompiled_result.get(), Py_False);

  // A container of a different type still answers correctly: the profile
  // guard deopts to the interpreter rather than mis-answering.
  auto list = Ref<>::steal(PyList_New(2));
  ASSERT_NE(list, nullptr);
  PyList_SET_ITEM(list.get(), 0, Ref<>::steal(PyLong_FromLong(1)).release());
  PyList_SET_ITEM(list.get(), 1, Ref<>::steal(PyLong_FromLong(2)).release());
  auto three = Ref<>::steal(PyLong_FromLong(3));
  PyObject* list_args[] = {three.get(), list.get()};
  auto list_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), list_args, 2, nullptr));
  ASSERT_NE(list_result, nullptr);
  EXPECT_EQ(list_result.get(), Py_True);
}

TEST_F(
    BinaryOpCacheCodegenTest,
    RecompilePersistsContainsProfileAcrossRecompiles) {
  const char* src = R"(
def test(a, b):
  return a in b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  PyObject* args[] = {one.get(), dict.get()};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result.get(), Py_True);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  const hir::OpcodeCounts& first_counts = first->hirOpcodeCounts();
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kCompareBool)], 1);
  EXPECT_EQ(first_counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 0);

  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);

  CompiledFunctionData second = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = second.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kCompareBool)], 1);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kGuardType)], 1);

  auto recompiled_result = Ref<>::steal(second.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(recompiled_result, nullptr);
  EXPECT_EQ(recompiled_result.get(), Py_True);

  // The profile is carried forward, whether from the recompiled code's
  // own ContainsCache or from the ProfileUseTypes the recompile emitted.
  ASSERT_NE(second.profile_collector, nullptr);
  Profile carried_profile = second.profile_collector->snapshot();
  ASSERT_EQ(carried_profile.entries().size(), 1);
  const CompareProfile* carried = carried_profile.find<CompareProfile>(
      carried_profile.entries().begin()->first);
  ASSERT_NE(carried, nullptr);
  EXPECT_EQ(carried->left_type, TObject);
  EXPECT_EQ(carried->right_type, TDictExact);
  EXPECT_EQ(carried->res_type, TBool);

  CompiledFunctionData third = recompileWithProfile(func, carried_profile);
  const hir::OpcodeCounts& third_counts = third.hir_opcode_counts;
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kCompareBool)], 1);
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kProfileUseTypes)], 1);
  EXPECT_EQ(third_counts[static_cast<size_t>(Opcode::kGuardType)], 1);

  auto rerecompiled_result = Ref<>::steal(third.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(rerecompiled_result, nullptr);
  EXPECT_EQ(rerecompiled_result.get(), Py_True);
}

TEST_F(BinaryOpCacheCodegenTest, ContainsCacheCodegenExecutesCorrectly) {
  const char* src = R"(
def test(a, b):
  return a in b
)";
  Ref<PyFunctionObject> funcobj(compileAndGet(src, "test"));
  ASSERT_NE(funcobj, nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(funcobj));
  ASSERT_NE(irfunc, nullptr);
  Compiler::runPasses(*irfunc, PassConfig::kAllExceptInliner);
  ASSERT_THAT(
      HIRPrinter{}.toString(*irfunc), ::testing::HasSubstr("CompareBool<In>"));

  NativeGeneratorFactory factory;
  NativeGenerator gen(irfunc.get(), factory);
  auto jitfunc = reinterpret_cast<vectorcallfunc>(gen.getVectorcallEntry());
  ASSERT_NE(jitfunc, nullptr);
  PyObject* self = reinterpret_cast<PyObject*>(funcobj.get());

  auto run = [&](PyObject* needle, PyObject* container) {
    PyObject* args[] = {needle, container};
    return Ref<>::steal(jitfunc(self, args, 2, nullptr));
  };

  // Dict: cold cache specializes to the dict fast path.
  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  ASSERT_EQ(run(one, dict).get(), Py_True);
  ASSERT_EQ(run(two, dict).get(), Py_False);

  // Str and frozenset fast paths answer correctly on the same cache.
  // (The cache is dict-specialized, so these go through the generic
  // fallback after the step-down; correctness is what matters here.)
  auto hello = Ref<>::steal(PyUnicode_FromString("hello"));
  auto ell = Ref<>::steal(PyUnicode_FromString("ell"));
  ASSERT_EQ(run(ell, hello).get(), Py_True);
  auto set = Ref<>::steal(PySet_New(nullptr));
  ASSERT_NE(set, nullptr);
  ASSERT_EQ(PySet_Add(set.get(), one.get()), 0);
  auto frozenset = Ref<>::steal(PyFrozenSet_New(set.get()));
  ASSERT_NE(frozenset, nullptr);
  ASSERT_EQ(run(one, frozenset).get(), Py_True);
  ASSERT_EQ(run(two, frozenset).get(), Py_False);

  // A list steps the cache down to generic and still answers correctly,
  // as do later dict calls through the generic path.
  auto list = Ref<>::steal(PyList_New(2));
  ASSERT_NE(list, nullptr);
  PyList_SET_ITEM(list.get(), 0, Ref<>::steal(PyLong_FromLong(1)).release());
  PyList_SET_ITEM(list.get(), 1, Ref<>::steal(PyLong_FromLong(2)).release());
  ASSERT_EQ(run(one, list).get(), Py_True);
  auto three = Ref<>::steal(PyLong_FromLong(3));
  ASSERT_EQ(run(three, list).get(), Py_False);
  ASSERT_EQ(run(one, dict).get(), Py_True);
}

#if PY_VERSION_HEX >= 0x030E0000
TEST_F(
    BinaryOpCacheCodegenTest,
    ContainsOpSkipsInterpreterSpecializationWithRecompileThreshold) {
  const char* src = R"(
def test(a, b):
  return a in b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);

  // Warm up the specializing interpreter so CONTAINS_OP becomes
  // CONTAINS_OP_DICT, as it would be for a hot function.
  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  for (int i = 0; i < 8; ++i) {
    PyObject* args[] = {one.get(), dict.get()};
    auto result = Ref<>::steal(func->vectorcall(
        reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result.get(), Py_True);
  }

  auto funcs =
      jit::preloadFuncAndDeps(*moduleState(), func, true /* forcePreload */);
  ASSERT_FALSE(funcs.empty());
  const jit::hir::Preloader* preloader = nullptr;
  for (const auto& unit : funcs) {
    if (unit.func == func) {
      preloader = unit.preloader;
    }
  }
  ASSERT_NE(preloader, nullptr);

  auto count_specialization_guards = [](const Function& irfunc) {
    int count = 0;
    for (const auto& block : irfunc.cfg.blocks) {
      for (const auto& instr : block) {
        if (instr.isGuardType() || instr.isCondBranchCheckType()) {
          ++count;
        }
      }
    }
    return count;
  };

  // Without a recompilation threshold, the interpreter's specialization
  // is locked in with a guard.
  std::unique_ptr<Function> unthresholded(
      jit::hir::buildHIR(*preloader, 0, nullptr));
  ASSERT_NE(unthresholded, nullptr);
  EXPECT_GT(count_specialization_guards(*unthresholded), 0);

  // With a recompilation threshold, no guard is emitted: the ContainsCache
  // gathers the container type and the recompile specializes from it.
  std::unique_ptr<Function> thresholded(
      jit::hir::buildHIR(*preloader, 2, nullptr));
  ASSERT_NE(thresholded, nullptr);
  EXPECT_EQ(count_specialization_guards(*thresholded), 0);
}

TEST_F(
    BinaryOpCacheCodegenTest,
    RecompileWithGenericContainsProfileSkipsInterpreterSpecialization) {
  const char* src = R"(
def test(a, b):
  return a in b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);

  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  for (int i = 0; i < 8; ++i) {
    PyObject* args[] = {one.get(), dict.get()};
    auto result = Ref<>::steal(func->vectorcall(
        reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result.get(), Py_True);
  }

  auto funcs =
      jit::preloadFuncAndDeps(*moduleState(), func, true /* forcePreload */);
  ASSERT_FALSE(funcs.empty());
  const jit::hir::Preloader* preloader = nullptr;
  for (const auto& unit : funcs) {
    if (unit.func == func) {
      preloader = unit.preloader;
    }
  }
  ASSERT_NE(preloader, nullptr);

  std::optional<BCOffset> contains_offset;
  for (const auto& instr : BytecodeInstructionBlock{preloader->code()}) {
    if (instr.opcode() == CONTAINS_OP) {
      contains_offset = instr.baseOffset();
    }
  }
  ASSERT_TRUE(contains_offset.has_value());

  // A cache that saw both a dict and a list goes generic.
  PerCompilationStableStorage storage;
  ProfileCollector collector;
  ContainsCache* cache = storage.allocateContainsCache();
  collector.add(preloader->code(), *contains_offset, cache);
  EXPECT_EQ(ContainsCache::contains(one, dict, cache), 1);
  auto list = Ref<>::steal(PyList_New(1));
  ASSERT_NE(list, nullptr);
  PyList_SET_ITEM(list.get(), 0, Ref<>::steal(PyLong_FromLong(1)).release());
  EXPECT_EQ(ContainsCache::contains(one, list, cache), 1);
  Profile profile = collector.snapshot();
  ASSERT_EQ(profile.entries().size(), 1);

  auto count_specialization_guards = [](const Function& irfunc) {
    int count = 0;
    for (const auto& block : irfunc.cfg.blocks) {
      for (const auto& instr : block) {
        if (instr.isGuardType() || instr.isCondBranchCheckType()) {
          ++count;
        }
      }
    }
    return count;
  };

  std::unique_ptr<Function> unprofiled(
      jit::hir::buildHIR(*preloader, 0, nullptr));
  ASSERT_NE(unprofiled, nullptr);
  EXPECT_GT(count_specialization_guards(*unprofiled), 0);

  // The recompile has no threshold, but the generic profile shows the site is
  // polymorphic, so the interpreter's dict specialization is not locked in.
  std::unique_ptr<Function> recompiled(jit::hir::buildHIR(*preloader, profile));
  ASSERT_NE(recompiled, nullptr);
  EXPECT_EQ(count_specialization_guards(*recompiled), 0);
}
#endif

TEST_F(BinaryOpCacheCodegenTest, ProfileDropsEntryOnGuardFailure) {
  const char* src = R"(
def test(a, b):
  return a + b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto lhs = Ref<>::steal(PyLong_FromLong(1));
  auto rhs = Ref<>::steal(PyLong_FromLong(2));
  PyObject* args[] = {lhs, rhs};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 3);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  auto first = Ref<CompiledFunction>::create(ctx->lookupFunc(func));
  ASSERT_NE(first, nullptr);
  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  auto replacement =
      CompiledFunction::create(std::move(recompiled), *ctx, false);
  ASSERT_NE(replacement, nullptr);
  ctx->adoptRecompile(func, first, replacement);

  auto left_float = Ref<>::steal(PyFloat_FromDouble(1.5));
  auto right_float = Ref<>::steal(PyFloat_FromDouble(2.5));
  PyObject* float_args[] = {left_float.get(), right_float.get()};
  auto float_result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), float_args, 2, nullptr));
  ASSERT_NE(float_result, nullptr);
  EXPECT_EQ(PyFloat_AsDouble(float_result), 4.0);

  Profile after = replacement->snapshotProfile();
  EXPECT_TRUE(after.entries().empty());
  EXPECT_EQ(first->snapshotProfile().entries().size(), 1);
  const ProfileLocation location = profile.entries().begin()->first;
  EXPECT_EQ(
      replacement->data()->profile_collector->guardFailureCount(location), 1);
  EXPECT_EQ(first->data()->profile_collector->guardFailureCount(location), 0);
}

TEST_F(BinaryOpCacheCodegenTest, ProfileDropsContainsEntryOnGuardFailure) {
  const char* src = R"(
def test(a, b):
  return a in b
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto dict = Ref<>::steal(PyDict_New());
  ASSERT_NE(dict, nullptr);
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  ASSERT_EQ(PyDict_SetItem(dict.get(), one.get(), two.get()), 0);
  PyObject* args[] = {one.get(), dict.get()};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result.get(), Py_True);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  auto first = Ref<CompiledFunction>::create(ctx->lookupFunc(func));
  ASSERT_NE(first, nullptr);
  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  auto replacement =
      CompiledFunction::create(std::move(recompiled), *ctx, false);
  ASSERT_NE(replacement, nullptr);
  ctx->adoptRecompile(func, first, replacement);

  auto list = Ref<>::steal(PyList_New(2));
  ASSERT_NE(list, nullptr);
  PyList_SET_ITEM(list.get(), 0, Ref<>::steal(PyLong_FromLong(1)).release());
  PyList_SET_ITEM(list.get(), 1, Ref<>::steal(PyLong_FromLong(2)).release());
  auto three = Ref<>::steal(PyLong_FromLong(3));
  PyObject* list_args[] = {three.get(), list.get()};
  auto list_result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), list_args, 2, nullptr));
  ASSERT_NE(list_result, nullptr);
  EXPECT_EQ(list_result.get(), Py_False);

  Profile after = replacement->snapshotProfile();
  EXPECT_TRUE(after.entries().empty());
}

namespace {

const char* kSameLocalGuardsSrc = R"(
def test(a, b, c, flag):
  if flag:
    return a + b
  x = a - b
  return c * c
)";

// Runs both branches of kSameLocalGuardsSrc's `test` with ints, so the
// installed compilation profiles all three binary ops.
void warmSameLocalGuards(BorrowedRef<PyFunctionObject> func) {
  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  auto three = Ref<>::steal(PyLong_FromLong(3));
  for (PyObject* flag : {Py_True, Py_False}) {
    PyObject* args[] = {one.get(), two.get(), three.get(), flag};
    auto result = Ref<>::steal(func->vectorcall(
        reinterpret_cast<PyObject*>(func.get()), args, 4, nullptr));
    ASSERT_NE(result, nullptr);
  }
}

// Calls the `flag` branch with a float `a`, failing the profile guard on `a`
// at `a + b`.
void failAddGuard(
    CompiledFunctionData& recompiled,
    BorrowedRef<PyFunctionObject> func) {
  auto a = Ref<>::steal(PyFloat_FromDouble(1.5));
  auto b = Ref<>::steal(PyLong_FromLong(2));
  auto c = Ref<>::steal(PyLong_FromLong(3));
  PyObject* args[] = {a.get(), b.get(), c.get(), Py_True};
  auto result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 4, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyFloat_AsDouble(result), 3.5);
}

// The profiled locations in bytecode order: `a + b`, `a - b`, `c * c`.
std::vector<ProfileLocation> sortedLocations(const Profile& profile) {
  std::vector<ProfileLocation> locations;
  for (const auto& [location, entry] : profile.entries()) {
    locations.push_back(location);
  }
  std::sort(locations.begin(), locations.end());
  return locations;
}

} // namespace

TEST_F(BinaryOpCacheCodegenTest, ProfileGuardFailureDropsGuardsOnSameLocal) {
  Ref<PyFunctionObject> func(compileAndGet(kSameLocalGuardsSrc, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  warmSameLocalGuards(func);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  auto first = Ref<CompiledFunction>::create(ctx->lookupFunc(func));
  ASSERT_NE(first, nullptr);
  Profile profile = first->snapshotProfile();
  std::vector<ProfileLocation> locations = sortedLocations(profile);
  ASSERT_EQ(locations.size(), 3);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  auto replacement =
      CompiledFunction::create(std::move(recompiled), *ctx, false);
  ASSERT_NE(replacement, nullptr);
  ctx->adoptRecompile(func, first, replacement);
  failAddGuard(*replacement->data(), func);

  // The failure at `a + b` also drops `a - b`, which guards `a` on the other
  // branch, but keeps `c * c`, which only guards `c`.
  Profile after = replacement->snapshotProfile();
  EXPECT_TRUE(after.isDeopted(locations[0]));
  EXPECT_TRUE(after.isDeopted(locations[1]));
  EXPECT_FALSE(after.isDeopted(locations[2]));
  ASSERT_EQ(after.entries().size(), 1);
  EXPECT_EQ(after.entries().begin()->first, locations[2]);
  EXPECT_EQ(first->snapshotProfile().entries().size(), 3);
  EXPECT_EQ(
      replacement->data()->profile_collector->guardFailureCount(locations[0]),
      1);
  EXPECT_EQ(
      replacement->data()->profile_collector->guardFailureCount(locations[1]),
      0);
}

TEST_F(
    BinaryOpCacheCodegenTest,
    ProfileGuardFailureOnRemovedEntryKeepsOtherGuards) {
  Ref<PyFunctionObject> func(compileAndGet(kSameLocalGuardsSrc, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);
  warmSameLocalGuards(func);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  auto first = Ref<CompiledFunction>::create(ctx->lookupFunc(func));
  ASSERT_NE(first, nullptr);
  Profile profile = first->snapshotProfile();
  std::vector<ProfileLocation> locations = sortedLocations(profile);
  ASSERT_EQ(locations.size(), 3);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  auto replacement =
      CompiledFunction::create(std::move(recompiled), *ctx, false);
  ASSERT_NE(replacement, nullptr);
  ctx->adoptRecompile(func, first, replacement);
  replacement->removeProfileEntry(locations[0]);
  failAddGuard(*replacement->data(), func);

  // The failing guard's entry was already gone, so the failure drops nothing
  // else.
  Profile after = replacement->snapshotProfile();
  EXPECT_TRUE(after.isDeopted(locations[0]));
  EXPECT_FALSE(after.isDeopted(locations[1]));
  EXPECT_FALSE(after.isDeopted(locations[2]));
  EXPECT_EQ(after.entries().size(), 2);
  EXPECT_EQ(first->snapshotProfile().entries().size(), 3);
}

TEST_F(BinaryOpCacheCodegenTest, RecompileSpecializesInlinedBinaryOp) {
  // Locations are (code, offset) pairs, so only a single inlined call site is
  // exercised here: two copies of the same inlined BinaryOp would register
  // the same location twice.
  const char* src = R"(
def add(a, b):
  return a + b

def test(a, b):
  return add(a, b)
)";
  Ref<PyFunctionObject> func(compileAndGet(src, "test"));
  ASSERT_NE(func, nullptr);
  ASSERT_EQ(compileFunction(*moduleState(), func), Result::OK);

  auto one = Ref<>::steal(PyLong_FromLong(1));
  auto two = Ref<>::steal(PyLong_FromLong(2));
  PyObject* args[] = {one, two};
  auto result = Ref<>::steal(func->vectorcall(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(PyLong_AsLong(result), 3);

  Context* ctx = getContext();
  ASSERT_NE(ctx, nullptr);
  BorrowedRef<CompiledFunction> first = ctx->lookupFunc(func);
  ASSERT_NE(first, nullptr);
  ASSERT_EQ(first->inlinedFunctionsStats().num_inlined_functions, 1);

  Profile profile = first->snapshotProfile();
  ASSERT_EQ(profile.entries().size(), 1);
  const BinaryOpProfile* binary_op_profile =
      profile.find<BinaryOpProfile>(profile.entries().begin()->first);
  ASSERT_NE(binary_op_profile, nullptr);
  EXPECT_EQ(binary_op_profile->left_type, TLongCompact);
  EXPECT_EQ(binary_op_profile->right_type, TLongCompact);

  CompiledFunctionData recompiled = recompileWithProfile(func, profile);
  const hir::OpcodeCounts& counts = recompiled.hir_opcode_counts;
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kBinaryOp)], 0);
  EXPECT_EQ(counts[static_cast<size_t>(Opcode::kLongBinaryOp)], 1);

  auto recompiled_result = Ref<>::steal(recompiled.vectorcall_entry(
      reinterpret_cast<PyObject*>(func.get()), args, 2, nullptr));
  ASSERT_NE(recompiled_result, nullptr);
  EXPECT_EQ(PyLong_AsLong(recompiled_result), 3);
}
#endif

TEST_F(BinaryOpCacheCodegenTest, IntThenStrAddExecuteCorrectly) {
  const char* src = R"(
def test(a, b):
  return a + b
)";
  Ref<PyFunctionObject> funcobj(compileAndGet(src, "test"));
  ASSERT_NE(funcobj, nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(funcobj));
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAllExceptInliner);

  // The cache option is handled during LIR generation, so HIR stays generic.
  ASSERT_THAT(
      HIRPrinter{}.toString(*irfunc), ::testing::HasSubstr("BinaryOp<Add>"));

  NativeGeneratorFactory factory;
  NativeGenerator gen(irfunc.get(), factory);
  auto jitfunc = reinterpret_cast<vectorcallfunc>(gen.getVectorcallEntry());
  ASSERT_NE(jitfunc, nullptr);

  PyObject* self = reinterpret_cast<PyObject*>(funcobj.get());

  // int + int: cold cache specializes to the int fast path (_PyLong_Add).
  {
    auto a = Ref<>::steal(PyLong_FromLong(1));
    auto b = Ref<>::steal(PyLong_FromLong(2));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    auto expected = Ref<>::steal(PyLong_FromLong(3));
    EXPECT_EQ(PyObject_RichCompareBool(res, expected, Py_EQ), 1);
  }

  // str + str on the same compiled function: the int guard sees non-ints and
  // permanently falls back to the generic PyNumber_Add path (concatenation).
  {
    auto a = Ref<>::steal(PyUnicode_FromString("x"));
    auto b = Ref<>::steal(PyUnicode_FromString("y"));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    auto expected = Ref<>::steal(PyUnicode_FromString("xy"));
    EXPECT_EQ(PyObject_RichCompareBool(res, expected, Py_EQ), 1);
  }

  // int + int again: still correct after the fallback transition.
  {
    auto a = Ref<>::steal(PyLong_FromLong(40));
    auto b = Ref<>::steal(PyLong_FromLong(2));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    auto expected = Ref<>::steal(PyLong_FromLong(42));
    EXPECT_EQ(PyObject_RichCompareBool(res, expected, Py_EQ), 1);
  }
}

TEST_F(BinaryOpCacheCodegenTest, IntThenSetSubtractExecuteCorrectly) {
  const char* src = R"(
def test(a, b):
  return a - b
)";
  Ref<PyFunctionObject> funcobj(compileAndGet(src, "test"));
  ASSERT_NE(funcobj, nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(funcobj));
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAllExceptInliner);

  // The cache option is handled during LIR generation, so HIR stays generic.
  ASSERT_THAT(
      HIRPrinter{}.toString(*irfunc),
      ::testing::HasSubstr("BinaryOp<Subtract>"));

  NativeGeneratorFactory factory;
  NativeGenerator gen(irfunc.get(), factory);
  auto jitfunc = reinterpret_cast<vectorcallfunc>(gen.getVectorcallEntry());
  ASSERT_NE(jitfunc, nullptr);

  PyObject* self = reinterpret_cast<PyObject*>(funcobj.get());

  // int - int: cold cache specializes to the compact-int fast path.
  {
    auto a = Ref<>::steal(PyLong_FromLong(10));
    auto b = Ref<>::steal(PyLong_FromLong(4));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    auto expected = Ref<>::steal(PyLong_FromLong(6));
    EXPECT_EQ(PyObject_RichCompareBool(res, expected, Py_EQ), 1);
  }

  // set - set on the same compiled function: the int guard sees non-ints and
  // permanently falls back to the generic PyNumber_Subtract path (difference).
  {
    auto a = Ref<>::steal(PySet_New(nullptr));
    auto b = Ref<>::steal(PySet_New(nullptr));
    auto expected = Ref<>::steal(PySet_New(nullptr));
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(expected, nullptr);
    for (long value : {1, 2, 3}) {
      auto item = Ref<>::steal(PyLong_FromLong(value));
      ASSERT_EQ(PySet_Add(a, item), 0);
    }
    auto two = Ref<>::steal(PyLong_FromLong(2));
    ASSERT_EQ(PySet_Add(b, two), 0);
    for (long value : {1, 3}) {
      auto item = Ref<>::steal(PyLong_FromLong(value));
      ASSERT_EQ(PySet_Add(expected, item), 0);
    }

    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(PyObject_RichCompareBool(res, expected, Py_EQ), 1);
  }

  // int - int again: still correct after the fallback transition.
  {
    auto a = Ref<>::steal(PyLong_FromLong(44));
    auto b = Ref<>::steal(PyLong_FromLong(2));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    auto expected = Ref<>::steal(PyLong_FromLong(42));
    EXPECT_EQ(PyObject_RichCompareBool(res, expected, Py_EQ), 1);
  }
}

TEST_F(BinaryOpCacheCodegenTest, FloatThenIntTrueDivideExecuteCorrectly) {
  const char* src = R"(
def test(a, b):
  return a / b
)";
  Ref<PyFunctionObject> funcobj(compileAndGet(src, "test"));
  ASSERT_NE(funcobj, nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(funcobj));
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAllExceptInliner);

  // CPython has no BINARY_OP_TRUE_DIVIDE specialization, so nothing upstream
  // types these operands and the op reaches LIR generation still generic.
  ASSERT_THAT(
      HIRPrinter{}.toString(*irfunc),
      ::testing::HasSubstr("BinaryOp<TrueDivide>"));

  NativeGeneratorFactory factory;
  NativeGenerator gen(irfunc.get(), factory);
  auto jitfunc = reinterpret_cast<vectorcallfunc>(gen.getVectorcallEntry());
  ASSERT_NE(jitfunc, nullptr);

  PyObject* self = reinterpret_cast<PyObject*>(funcobj.get());

  // float / float: cold cache specializes to the float fast path.
  {
    auto a = Ref<>::steal(PyFloat_FromDouble(1.0));
    auto b = Ref<>::steal(PyFloat_FromDouble(4.0));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    ASSERT_TRUE(PyFloat_CheckExact(res));
    EXPECT_EQ(PyFloat_AsDouble(res), 0.25);
  }

  // int / int on the same compiled function: the float guard fails, the cache
  // falls back to generic, and the result is still a float.
  {
    auto a = Ref<>::steal(PyLong_FromLong(7));
    auto b = Ref<>::steal(PyLong_FromLong(2));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    ASSERT_TRUE(PyFloat_CheckExact(res));
    EXPECT_EQ(PyFloat_AsDouble(res), 3.5);
  }

  // Division by zero raises rather than returning inf.
  {
    auto a = Ref<>::steal(PyLong_FromLong(1));
    auto b = Ref<>::steal(PyLong_FromLong(0));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    EXPECT_EQ(res, nullptr);
    EXPECT_TRUE(PyErr_ExceptionMatches(PyExc_ZeroDivisionError));
    PyErr_Clear();
  }

  // float / float again: still correct after the fallback transition.
  {
    auto a = Ref<>::steal(PyFloat_FromDouble(9.0));
    auto b = Ref<>::steal(PyFloat_FromDouble(2.0));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(PyFloat_AsDouble(res), 4.5);
  }
}

TEST_F(BinaryOpCacheCodegenTest, IntThenStrEqualExecuteCorrectly) {
  const char* src = R"(
def test(a, b):
  return a == b
)";
  Ref<PyFunctionObject> funcobj(compileAndGet(src, "test"));
  ASSERT_NE(funcobj, nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(funcobj));
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAllExceptInliner);

  // The cache option is handled during LIR generation, so HIR stays generic.
  ASSERT_THAT(
      HIRPrinter{}.toString(*irfunc), ::testing::HasSubstr("Compare<Equal>"));

  NativeGeneratorFactory factory;
  NativeGenerator gen(irfunc.get(), factory);
  auto jitfunc = reinterpret_cast<vectorcallfunc>(gen.getVectorcallEntry());
  ASSERT_NE(jitfunc, nullptr);

  PyObject* self = reinterpret_cast<PyObject*>(funcobj.get());

  // int == int: cold cache specializes to the compact-int fast path.
  {
    auto a = Ref<>::steal(PyLong_FromLong(1));
    auto b = Ref<>::steal(PyLong_FromLong(1));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res.get(), Py_True);
  }
  {
    auto a = Ref<>::steal(PyLong_FromLong(1));
    auto b = Ref<>::steal(PyLong_FromLong(2));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res.get(), Py_False);
  }

  // str == str on the same compiled function: the int guard fails and the
  // cache falls back to the generic PyObject_RichCompare path.
  {
    auto a = Ref<>::steal(PyUnicode_FromString("x"));
    auto b = Ref<>::steal(PyUnicode_FromString("x"));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res.get(), Py_True);
  }

  // int == int again: still correct after the fallback transition.
  {
    auto a = Ref<>::steal(PyLong_FromLong(42));
    auto b = Ref<>::steal(PyLong_FromLong(42));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res.get(), Py_True);
  }
}

TEST_F(BinaryOpCacheCodegenTest, IntLessThanExecutesCorrectly) {
  const char* src = R"(
def test(a, b):
  return a < b
)";
  Ref<PyFunctionObject> funcobj(compileAndGet(src, "test"));
  ASSERT_NE(funcobj, nullptr);

  std::unique_ptr<Function> irfunc(buildHIR(funcobj));
  ASSERT_NE(irfunc, nullptr);

  Compiler::runPasses(*irfunc, PassConfig::kAllExceptInliner);

  ASSERT_THAT(
      HIRPrinter{}.toString(*irfunc),
      ::testing::HasSubstr("Compare<LessThan>"));

  NativeGeneratorFactory factory;
  NativeGenerator gen(irfunc.get(), factory);
  auto jitfunc = reinterpret_cast<vectorcallfunc>(gen.getVectorcallEntry());
  ASSERT_NE(jitfunc, nullptr);

  PyObject* self = reinterpret_cast<PyObject*>(funcobj.get());

  {
    auto a = Ref<>::steal(PyLong_FromLong(1));
    auto b = Ref<>::steal(PyLong_FromLong(2));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res.get(), Py_True);
  }
  {
    auto a = Ref<>::steal(PyLong_FromLong(2));
    auto b = Ref<>::steal(PyLong_FromLong(1));
    PyObject* args[] = {a, b};
    auto res = Ref<>::steal(jitfunc(self, args, 2, nullptr));
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res.get(), Py_False);
  }
}

} // namespace cinderx
