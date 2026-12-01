// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/define.h"

#include <asmjit/asmjit.h>
#include <fmt/ostream.h>

#include <iosfwd>
#include <optional>

#if defined(CINDER_X86_64)

#include "cinderx/Jit/codegen/arch/x86_64.h"

#include <asmjit/x86/x86builder.h>
#include <asmjit/x86/x86emitter.h>
#include <asmjit/x86/x86operand.h>

namespace cinderx::jit::codegen::arch {

using Builder = asmjit::x86::Builder;
using Emitter = asmjit::x86::Emitter;
using Gp = asmjit::x86::Gp;
using Mem = asmjit::x86::Mem;
using Reg = asmjit::x86::Reg;
using VecD = asmjit::x86::Xmm;

template <typename T>
using EmitterExplicitT = asmjit::x86::EmitterExplicitT<T>;

// If you change this register you'll also need to change the deopt
// trampoline code that saves all registers.
constexpr auto reg_scratch_deopt = asmjit::x86::r15;
constexpr auto reg_scratch_deopt_loc = R15;

constexpr auto reg_scratch_0_loc = RAX;

constexpr auto reg_general_return_loc = RAX;
constexpr auto reg_general_auxilary_return_loc = RDX;
constexpr auto reg_double_return_loc = XMM0;
constexpr auto reg_double_auxilary_return_loc = XMM1;
constexpr auto reg_frame_pointer_loc = RBP;
constexpr auto reg_stack_pointer_loc = RSP;

constexpr auto fp = asmjit::x86::rbp;

} // namespace cinderx::jit::codegen::arch

#elif defined(CINDER_AARCH64)

#include "cinderx/Jit/codegen/arch/aarch64.h"

#include <asmjit/arm/a64builder.h>
#include <asmjit/arm/a64emitter.h>
#include <asmjit/arm/a64operand.h>
#include <asmjit/arm/armutils.h>

namespace cinderx::jit::codegen::arch {

using Builder = asmjit::a64::Builder;
using Emitter = asmjit::a64::Emitter;
using Gp = asmjit::a64::Gp;
using Mem = asmjit::a64::Mem;
using Reg = asmjit::a64::Reg;
using VecD = asmjit::a64::Vec;

template <typename T>
using EmitterExplicitT = asmjit::a64::EmitterExplicitT<T>;

// If you change this register you'll also need to change the deopt
// trampoline code that saves all registers.
constexpr auto reg_scratch_deopt = asmjit::a64::x28;
constexpr auto reg_scratch_deopt_loc = X28;

constexpr auto reg_scratch_0 = asmjit::a64::x13;
constexpr auto reg_scratch_1 = asmjit::a64::x14;
constexpr auto reg_scratch_br = asmjit::a64::x16;
constexpr auto reg_scratch_br_loc = X16;

constexpr auto reg_scratch_0_loc = X13;
constexpr auto reg_scratch_1_loc = X14;

constexpr auto reg_fp_scratch_0 = asmjit::a64::d16;
constexpr auto reg_fp_scratch_1 = asmjit::a64::d17;

constexpr auto reg_fp_scratch_0_loc = D16;
constexpr auto reg_fp_scratch_1_loc = D17;

constexpr auto reg_general_return_loc = X0;
constexpr auto reg_general_auxilary_return_loc = X1;
constexpr auto reg_double_return_loc = D0;
constexpr auto reg_double_auxilary_return_loc = D1;
constexpr auto reg_frame_pointer_loc = X29;
constexpr auto reg_stack_pointer_loc = SP;

constexpr auto fp = asmjit::a64::x29;
constexpr auto lr = asmjit::a64::x30;

// Size of the AArch64 frame record: saved FP + LR (two 64-bit registers).
constexpr int kFrameRecordSize = 2 * sizeof(void*);

} // namespace cinderx::jit::codegen::arch

#else

#include "cinderx/Jit/codegen/arch/unknown.h"

namespace cinderx::jit::codegen::arch {

class Builder : public asmjit::BaseBuilder {
 public:
  explicit Builder(asmjit::CodeHolder* code = nullptr) noexcept {
    if (code) {
      code->attach(this);
    }
  }
};

using Emitter = asmjit::BaseEmitter;
using Gp = asmjit::BaseReg;
using Mem = asmjit::BaseMem;
using Reg = asmjit::BaseReg;
using VecD = asmjit::BaseReg;

template <typename T>
struct EmitterExplicitT {};

constexpr auto reg_scratch_deopt = asmjit::BaseReg();

constexpr auto reg_scratch_0_loc = R3;

constexpr auto reg_general_return_loc = R0;
constexpr auto reg_general_auxilary_return_loc = R1;
constexpr auto reg_double_return_loc = D0;
constexpr auto reg_double_auxilary_return_loc = D1;
constexpr auto reg_frame_pointer_loc = R3;
constexpr auto reg_stack_pointer_loc = SP;

} // namespace cinderx::jit::codegen::arch

#endif

#if defined(CINDER_AARCH64)

namespace cinderx::jit::codegen::arch {

enum class AccessSize : int32_t { k8 = 1, k16 = 2, k32 = 4, k64 = 8 };

// Sentinel for Environ::sp_to_fp_delta meaning SP is not at its frame
// position, so frame slots can only be reached through FP.
constexpr int32_t kSpPositionUnknown = -1;

std::optional<asmjit::a64::Mem> ptr_offset_try(
    const asmjit::a64::Gp& base,
    int32_t offset,
    AccessSize access_size);

asmjit::a64::Mem ptr_offset(
    const asmjit::a64::Gp& base,
    int32_t offset,
    AccessSize access_size = AccessSize::k64);

asmjit::a64::Mem ptr_resolve(
    asmjit::a64::Builder* as,
    const asmjit::a64::Gp& base,
    int32_t offset,
    const asmjit::a64::Gp& scratch,
    AccessSize access_size = AccessSize::k64);

} // namespace cinderx::jit::codegen::arch

namespace cinderx::jit::codegen::arch {

void cmp_immediate(
    asmjit::a64::Builder* as,
    const asmjit::a64::Gp& reg,
    uint64_t imm);

void add_immediate(
    asmjit::a64::Builder* as,
    const asmjit::a64::Gp& res,
    const asmjit::a64::Gp& lhs,
    uint64_t rhsi);

void sub_immediate(
    asmjit::a64::Builder* as,
    const asmjit::a64::Gp& res,
    const asmjit::a64::Gp& lhs,
    uint64_t rhsi);

void add_signed_immediate(
    asmjit::a64::Builder* as,
    const asmjit::a64::Gp& res,
    const asmjit::a64::Gp& lhs,
    int64_t rhsi);

} // namespace cinderx::jit::codegen::arch

#endif

namespace cinderx::jit::codegen {

// Selects the register that stack slots and generator footer fields are
// addressed from. A default-constructed config uses the native frame pointer.
class FrameBaseConfig {
 public:
  constexpr FrameBaseConfig() = default;

  // Returns the config for code with the given `co_flags`. ARM64 generators
  // and coroutines use X27 so that X29 remains a native stack frame pointer;
  // all other code uses the native frame pointer.
  static FrameBaseConfig getConfig(int code_flags);

  constexpr PhyLocation frameBase() const {
    return frame_base_;
  }

  constexpr PhyRegisterSet reservedRegs() const {
    return frame_base_ == arch::reg_frame_pointer_loc
        ? PhyRegisterSet{}
        : PhyRegisterSet{frame_base_};
  }

 private:
  explicit constexpr FrameBaseConfig(PhyLocation frame_base)
      : frame_base_{frame_base} {}

  PhyLocation frame_base_{arch::reg_frame_pointer_loc};
};

std::ostream& operator<<(std::ostream& out, const PhyLocation& loc);

} // namespace cinderx::jit::codegen

inline auto format_as(cinderx::jit::codegen::RegId reg) {
  return fmt::underlying(reg);
}

namespace std {

template <>
struct hash<cinderx::jit::codegen::PhyLocation> {
  std::size_t operator()(
      cinderx::jit::codegen::PhyLocation const& s) const noexcept {
    return s.loc;
  }
};

} // namespace std

template <>
struct fmt::formatter<cinderx::jit::codegen::PhyLocation>
    : fmt::ostream_formatter {};
