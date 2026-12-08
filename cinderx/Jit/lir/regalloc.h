// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Jit/codegen/arch.h"

#include <cstdint>
#include <type_traits>
#include <vector>

namespace cinderx::jit::lir {

struct UseSite {
  uint32_t instruction;
  uint32_t input;
};

static_assert(sizeof(UseSite) == 8);
static_assert(std::is_trivial_v<UseSite>);

// Abstract interface for a register allocator.
//
// A register allocator consumes an LIR function that is using virtual
// registers, assigns each value to a physical register or stack slot, and
// rewrites the LIR in place so that it only refers to physical locations.
class RegisterAllocator {
 public:
  virtual ~RegisterAllocator();

  // Run register allocation, rewriting the function's LIR in place.
  virtual void run() = 0;

  virtual std::vector<UseSite> takeLastUses() {
    return {};
  }

  // The set of physical registers modified by the allocated function.
  virtual codegen::PhyRegisterSet getChangedRegs() const = 0;

  // The number of bytes that should be allocated below the base pointer.
  virtual int getFrameSize() const = 0;
};

} // namespace cinderx::jit::lir
