// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <cstdint>

namespace cinderx::jit::codegen {

// Decode the x86-64 initial-exec / local-exec forms of
// _PyThreadState_GetCurrent:
//   push %rbp; mov %rsp,%rbp
//   mov %fs:OFFSET,%rax
//   pop %rbp; ret
// or, with the thread pointer loaded first:
//   push %rbp; mov %rsp,%rbp
//   mov %fs:0x0,%rax
//   mov OFFSET(%rax),%rax
//   pop %rbp; ret
// Returns the %fs-relative OFFSET, or -1 if `code` doesn't match. Pure byte
// matching, so it is testable on any host.
int32_t decodeInitialExecOffset(const uint8_t* code);

// Decode the frameless initial-exec form of _PyThreadState_GetCurrent:
//   mrs x?, tpidr_el0
//   add x?, x?, #hi, lsl #12   (optional)
//   add x?, x?, #lo            (optional)
//   ldr x0, [x?]
//   ret
// Returns the TPIDR_EL0-relative offset ((hi << 12) + lo), or -1 if `code`
// doesn't match. Pure word matching, so it is testable on any host.
int32_t decodeFramelessInitialExecOffset(const uint32_t* code);

// Decode the x86-64 frameless initial-exec form of _PyThreadState_GetCurrent:
//   movq %fs:disp32, %rax
//   ret
// Returns the %fs-relative offset (disp32), or -1 if `code` doesn't match.
// Pure byte matching, so it is testable on any host.
int32_t decodeX86FramelessInitialExecOffset(const uint8_t* code);

// Decoded fields of an x86-64 gnu2 TLSDESC _PyThreadState_GetCurrent sequence:
//   <prologue>                    # push %rbp; mov %rsp,%rbp | push %rax | ...
//   lea  disp32(%rip), %rax       # &tlsdesc (pair of [resolver, arg])
//   call *(%rax)
//   mov  %fs:[disp](%rax), %rax
//   <matching epilogue>; ret
struct X86TlsdescCall {
  const uintptr_t* desc{nullptr};
  int32_t member_disp{0};
};

// Pure byte matching for x86-64 gnu2 TLSDESC _PyThreadState_GetCurrent;
// testable on any host.
bool decodeX86TlsdescCall(const uint8_t* code, X86TlsdescCall* out);

// Whether `resolver` matches glibc's x86-64 _dl_tlsdesc_return
// ([endbr64;] mov 0x8(%rax), %rax; ret), meaning `desc[1]` is a static,
// thread-invariant %fs offset rather than a dynamic DTV argument pointer.
bool isX86StaticTlsdescResolver(const uint8_t* resolver);

void initThreadStateOffset();

// Whether compiled code should read the thread state through the TLS offset
// found by initThreadStateOffset(), rather than calling
// _PyThreadState_GetCurrent().
bool canLoadThreadStateFromTls();

} // namespace cinderx::jit::codegen
