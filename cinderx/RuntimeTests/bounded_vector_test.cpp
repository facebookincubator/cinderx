// Copyright (c) Meta Platforms, Inc. and affiliates.

#include <gtest/gtest.h>

#include "cinderx/Common/bounded_vector.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

using cinderx::BoundedVector;

TEST(BoundedVectorTest, RejectsOversizedReserveBeforeAllocation) {
  BoundedVector<int> values;
  values.push_back(42);
  const size_t capacity = values.capacity();

  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    EXPECT_THROW(values.reserve(uint64_t{1} << 32), std::length_error);
    EXPECT_EQ(values.capacity(), capacity);
    ASSERT_EQ(values.size(), 1);
    EXPECT_EQ(values[0], 42);
  }
}

TEST(BoundedVectorTest, RejectsReserveBeyondSizeTypeLimit) {
  BoundedVector<int, uint8_t> values;
  values.resize(255, 42);
  values.front() = 7;
  const BoundedVector<int, uint8_t> expected = values;
  const size_t capacity = values.capacity();

  EXPECT_EQ(values.max_size(), 255);
  EXPECT_THROW(values.reserve(256), std::length_error);
  EXPECT_EQ(values.capacity(), capacity);
  EXPECT_EQ(values, expected);
}
