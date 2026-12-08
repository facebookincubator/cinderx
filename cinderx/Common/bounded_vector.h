// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace cinderx {

template <typename T, typename Size>
struct BoundedVectorAllocator : std::allocator<T> {
  static_assert(std::is_integral_v<Size> && std::is_unsigned_v<Size>);

  constexpr size_t max_size() const noexcept {
    return std::numeric_limits<Size>::max();
  }
};

// A vector whose size and capacity fit in Size.
template <typename T, typename Size = uint32_t>
using BoundedVector = std::vector<T, BoundedVectorAllocator<T, Size>>;

} // namespace cinderx
