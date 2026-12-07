// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/codegen/tls.h"

#include "cinderx/python.h"

#include "internal/pycore_pystate.h"

#include "cinderx/Common/define.h"
#include "cinderx/Common/log.h"
#include "cinderx/Jit/config.h"
#include "cinderx/module_state.h"

#include <cstring>

namespace cinderx::jit::codegen {

namespace {

#if defined(CINDER_X86_64) && defined(__linux__)
// __tls_get_addr is provided by the dynamic loader and has no public header.
extern "C" void* __tls_get_addr(void* tls_index);

// Whether the thread-pointer-relative `offset` holds the current thread state.
bool readsCurrentThreadState(int32_t offset) {
  PyThreadState* current = _PyThreadState_GetCurrent();
  if (current == nullptr) {
    return false;
  }
  // On x86-64 the %fs base is the thread pointer, and %fs:0 holds its value.
  uintptr_t thread_ptr;
  asm volatile("mov %%fs:0, %0" : "=r"(thread_ptr));
  return *reinterpret_cast<PyThreadState**>(thread_ptr + offset) == current;
}

// When libpython is a shared library, `_PyThreadState_GetCurrent` is compiled
// with the general-dynamic TLS model and looks like:
//   push %rbp; mov %rsp,%rbp
//   lea  disp32(%rip), %rdi        # &tls_index
//   call __tls_get_addr
//   mov  disp32(%rax), %rax        # tstate = *(tls_block + disp)
// __tls_get_addr returns the per-thread address of libpython's TLS block. For a
// module loaded at startup that block sits at a fixed offset from the thread
// pointer, so we resolve a thread-pointer-relative offset once here and let the
// JIT emit direct %fs loads instead of calling __tls_get_addr on every tstate
// access. Returns the offset, or -1 if the function doesn't match the expected
// shape or the resolved offset fails verification.
int32_t decodeGeneralDynamicTstateOffset(const uint8_t* ts_func) {
  const bool matches = ts_func[0] == 0x55 && // push %rbp
      ts_func[1] == 0x48 && ts_func[2] == 0x89 &&
      ts_func[3] == 0xe5 && // mov %rsp,%rbp
      ts_func[4] == 0x48 && ts_func[5] == 0x8d &&
      ts_func[6] == 0x3d && // lea disp32(%rip),%rdi (bytes 4-10)
      ts_func[11] == 0xe8 && // call rel32 (bytes 11-15)
      ts_func[16] == 0x48 && ts_func[17] == 0x8b &&
      ts_func[18] == 0x80; // mov disp32(%rax),%rax (bytes 16-22)
  if (!matches) {
    return -1;
  }

  // The lea is RIP-relative to the following instruction, the call at
  // ts_func + 11.
  const int32_t lea_disp = *reinterpret_cast<const int32_t*>(ts_func + 7);
  void* tls_index = const_cast<uint8_t*>(ts_func) + 11 + lea_disp;
  const int32_t member_disp = *reinterpret_cast<const int32_t*>(ts_func + 19);

  const uintptr_t tls_block =
      reinterpret_cast<uintptr_t>(__tls_get_addr(tls_index));

  uintptr_t thread_ptr;
  asm volatile("mov %%fs:0, %0" : "=r"(thread_ptr));

  const int32_t offset =
      static_cast<int32_t>(tls_block - thread_ptr) + member_disp;
  return readsCurrentThreadState(offset) ? offset : -1;
}

// When libpython is compiled with -mtls-dialect=gnu2 (TLSDESC),
// `_PyThreadState_GetCurrent` resolves a two-word GOT descriptor [resolver,
// arg]. For a library whose TLS was placed in the static TLS block (DT_NEEDED
// at startup, or dlopen while surplus remained), glibc sets resolver to
// `_dl_tlsdesc_return`, which simply returns `desc[1]` — the module's static
// %fs base offset. Verify the resolver is `_dl_tlsdesc_return` before reading
// `desc[1]` so we never dereference or cache a dynamic DTV descriptor.
int32_t decodeTlsdescTstateOffset(const uint8_t* ts_func) {
  X86TlsdescCall call;
  if (!decodeX86TlsdescCall(ts_func, &call)) {
    return -1;
  }
  const auto* resolver = reinterpret_cast<const uint8_t*>(call.desc[0]);
  if (!isX86StaticTlsdescResolver(resolver)) {
    return -1;
  }
  const int64_t full_offset =
      static_cast<int64_t>(call.desc[1]) + call.member_disp;
  const auto offset = static_cast<int32_t>(full_offset);
  if (static_cast<int64_t>(offset) != full_offset) {
    return -1;
  }
  return readsCurrentThreadState(offset) ? offset : -1;
}
#endif

} // namespace

int32_t decodeInitialExecOffset(const uint8_t* code) {
  // Checked a byte at a time so a mismatch never reads past the function.
  if (!(code[0] == 0x55 && // push %rbp
        code[1] == 0x48 && code[2] == 0x89 &&
        code[3] == 0xe5 && // mov %rsp,%rbp
        code[4] == 0x64 && code[5] == 0x48 && code[6] == 0x8b &&
        code[7] == 0x04 && code[8] == 0x25)) { // mov %fs:disp32,%rax
    return -1;
  }
  int32_t fs_disp;
  std::memcpy(&fs_disp, code + 9, sizeof(fs_disp));

  const uint8_t* next = code + 13;
  if (next[0] == 0x5d && next[1] == 0xc3) { // pop %rbp; ret
    return fs_disp;
  }
  if (fs_disp == 0 && next[0] == 0x48 && next[1] == 0x8b &&
      next[2] == 0x80 && // mov disp32(%rax),%rax
      next[7] == 0x5d && next[8] == 0xc3) { // pop %rbp; ret
    int32_t disp;
    std::memcpy(&disp, next + 3, sizeof(disp));
    return disp;
  }
  return -1;
}

// Decode the frameless initial-exec form of _PyThreadState_GetCurrent (see
// tls.h). Some ARM builds omit the frame-pointer prologue, leaving just an
// mrs/add/ldr/ret leaf.
int32_t decodeFramelessInitialExecOffset(const uint32_t* code) {
  if ((code[0] & ~0x1fu) != 0xd53bd040) { // mrs x?, tpidr_el0
    return -1;
  }
  uint32_t reg = code[0] & 0x1f;
  // add x?, x?, #<imm>{, lsl #12}, with the imm12 field masked off.
  auto is_add = [reg](uint32_t insn, bool shifted) {
    uint32_t expected =
        0x91000000u | (shifted ? (1u << 22) : 0) | (reg << 5) | reg;
    return (insn & ~0x3ffc00u) == expected;
  };
  int32_t offset = 0;

  size_t index = 1;
  if (is_add(code[index], true)) { // add x?, x?, #hi, lsl #12
    offset += ((code[index] >> 10) & 0xfff) << 12;
    index++;
  }
  if (is_add(code[index], false)) { // add x?, x?, #lo
    offset += (code[index] >> 10) & 0xfff;
    index++;
  }

  // The trailing ret pins the match to the whole leaf function rather than
  // a mere prefix of a longer one.
  if (code[index] != (0xf9400000u | (reg << 5)) || // ldr x0, [x?]
      code[index + 1] != 0xd65f03c0) { // ret
    return -1;
  }
  return offset;
}

int32_t decodeX86FramelessInitialExecOffset(const uint8_t* code) {
  const bool matches = code[0] == 0x64 && // %fs segment override
      code[1] == 0x48 && code[2] == 0x8b && code[3] == 0x04 &&
      code[4] == 0x25 && // movq disp32, %rax (bytes 0-8)
      code[9] == 0xc3; // ret
  if (!matches) {
    return -1;
  }
  int32_t offset;
  memcpy(&offset, code + 5, sizeof(offset));
  return offset;
}

bool decodeX86TlsdescCall(const uint8_t* code, X86TlsdescCall* out) {
  enum class PrologueKind {
    kFramePointer, // push %rbp; mov %rsp,%rbp ... pop %rbp; ret
    kPushRax, // push %rax ... pop %rcx; ret
    kSubRsp8, // sub $0x8,%rsp ... add $0x8,%rsp; ret
  };

  size_t pos = 0;
  PrologueKind prologue = PrologueKind::kFramePointer;
  if (code[0] == 0x55 && code[1] == 0x48 && code[2] == 0x89 &&
      code[3] == 0xe5) {
    prologue = PrologueKind::kFramePointer;
    pos = 4;
  } else if (code[0] == 0x50) {
    prologue = PrologueKind::kPushRax;
    pos = 1;
  } else if (
      code[0] == 0x48 && code[1] == 0x83 && code[2] == 0xec &&
      code[3] == 0x08) {
    prologue = PrologueKind::kSubRsp8;
    pos = 4;
  } else {
    return false;
  }

  // lea disp32(%rip), %rax (48 8d 05 <disp32>)
  // call *(%rax)           (ff 10)
  if (!(code[pos] == 0x48 && code[pos + 1] == 0x8d && code[pos + 2] == 0x05 &&
        code[pos + 7] == 0xff && code[pos + 8] == 0x10)) {
    return false;
  }
  int32_t lea_disp = 0;
  std::memcpy(&lea_disp, code + pos + 3, sizeof(lea_disp));
  const uint8_t* desc_bytes = code + pos + 7 + lea_disp;
  pos += 9;

  // %fs-relative load through %rax:
  //   64 48 8b 80 <disp32>  mov %fs:disp32(%rax), %rax
  //   64 48 8b 40 <disp8>   mov %fs:disp8(%rax), %rax
  //   64 48 8b 00           mov %fs:(%rax), %rax
  if (!(code[pos] == 0x64 && code[pos + 1] == 0x48 && code[pos + 2] == 0x8b)) {
    return false;
  }
  int32_t member_disp = 0;
  if (code[pos + 3] == 0x80) {
    std::memcpy(&member_disp, code + pos + 4, sizeof(member_disp));
    pos += 8;
  } else if (code[pos + 3] == 0x40) {
    member_disp = static_cast<int8_t>(code[pos + 4]);
    pos += 5;
  } else if (code[pos + 3] == 0x00) {
    member_disp = 0;
    pos += 4;
  } else {
    return false;
  }

  bool epilogue_ok = false;
  switch (prologue) {
    case PrologueKind::kFramePointer:
      epilogue_ok = code[pos] == 0x5d && code[pos + 1] == 0xc3;
      break;
    case PrologueKind::kPushRax:
      epilogue_ok = code[pos] == 0x59 && code[pos + 1] == 0xc3;
      break;
    case PrologueKind::kSubRsp8:
      epilogue_ok = code[pos] == 0x48 && code[pos + 1] == 0x83 &&
          code[pos + 2] == 0xc4 && code[pos + 3] == 0x08 &&
          code[pos + 4] == 0xc3;
      break;
  }
  if (!epilogue_ok) {
    return false;
  }

  out->desc = reinterpret_cast<const uintptr_t*>(desc_bytes);
  out->member_disp = member_disp;
  return true;
}

bool isX86StaticTlsdescResolver(const uint8_t* resolver) {
  if (resolver == nullptr) {
    return false;
  }
  // Skip optional CET endbr64 (f3 0f 1e fa).
  if (resolver[0] == 0xf3 && resolver[1] == 0x0f && resolver[2] == 0x1e &&
      resolver[3] == 0xfa) {
    resolver += 4;
  }
  // mov 0x8(%rax), %rax (48 8b 40 08); ret (c3).
  return resolver[0] == 0x48 && resolver[1] == 0x8b && resolver[2] == 0x40 &&
      resolver[3] == 0x08 && resolver[4] == 0xc3;
}

void initThreadStateOffset() {
  auto module_state = cinderx::getModuleState();
  if (module_state->tstate_offset_inited) {
    return;
  }

  // The repetitive single byte checks here are ugly but they guarantee
  // that we're not reading unsafe memory. If we just tried to do a big
  // comparison we might encounter assembly that ends, but as long as
  // we keep seeing our pattern we know that the function is correct.
#if defined(CINDER_X86_64)
  uint8_t* ts_func = reinterpret_cast<uint8_t*>(&_PyThreadState_GetCurrent);

  module_state->tstate_offset = decodeInitialExecOffset(ts_func);
  // Frameless initial-exec fallback: same TLS model as above but the getter
  // was compiled without a frame-pointer prologue, as in optimized builds.
  if (module_state->tstate_offset == -1) {
    int32_t current_offset = decodeX86FramelessInitialExecOffset(ts_func);
    if (current_offset != -1) {
      // Verify the offset is correct by comparing against the actual function.
      uintptr_t thread_ptr;
      asm volatile("mov %%fs:0, %0" : "=r"(thread_ptr));
      auto* from_offset =
          *reinterpret_cast<PyThreadState**>(thread_ptr + current_offset);
      if (from_offset == _PyThreadState_GetCurrent()) {
        module_state->tstate_offset = current_offset;
      }
    }
  }
#ifdef __linux__
  if (module_state->tstate_offset != -1 &&
      !readsCurrentThreadState(module_state->tstate_offset)) {
    module_state->tstate_offset = -1;
  }
  // General-dynamic / TLSDESC fallbacks (the forms used when libpython is a
  // shared library), so JIT code can load tstate with a direct %fs access
  // rather than calling _PyThreadState_GetCurrent on every use.
  if (module_state->tstate_offset == -1) {
    module_state->tstate_offset = decodeGeneralDynamicTstateOffset(ts_func);
  }
  if (module_state->tstate_offset == -1) {
    module_state->tstate_offset = decodeTlsdescTstateOffset(ts_func);
  }
#endif
#elif defined(CINDER_AARCH64)
  uint32_t* ts_func = reinterpret_cast<uint32_t*>(&_PyThreadState_GetCurrent);

  if (ts_func[0] == 0xa9bf7bfd && // stp x29, x30, [sp, #-16]!
      ts_func[1] == 0x910003fd && // mov x29, sp
      ((ts_func[2] & ~0x1f) == 0xd53bd040) // mrs x?, tpidr_el0
  ) {
    uint32_t reg = ts_func[2] & 0x1f;
    int32_t current_offset = 0;

    for (size_t index = 3;; index++) {
      if (ts_func[index] == (0xf9400000 | (reg << 5))) {
        // ldr x0, [x?] - done
        break;
      } else if (
          (ts_func[index] & ~0x7ffc00) == (0x91000000 | (reg << 5) | reg)) {
        // add x?, x?, #<imm>{, <shift>}
        uint32_t imm = (ts_func[index] >> 10) & 0xfff;
        if (ts_func[index] & (1 << 22)) {
          imm <<= 12;
        }
        current_offset += imm;
      } else {
        current_offset = -1;
        break;
      }
    }

    module_state->tstate_offset = current_offset;
  }

  // Frameless initial-exec fallback: same TLS model as above but the getter
  // was compiled without a frame-pointer prologue.
  if (module_state->tstate_offset == -1) {
    int32_t current_offset = decodeFramelessInitialExecOffset(ts_func);
    if (current_offset != -1) {
      // Verify the offset is correct by comparing against the actual function.
      uintptr_t tp;
      asm volatile("mrs %0, tpidr_el0" : "=r"(tp));
      auto* from_offset =
          *reinterpret_cast<PyThreadState**>(tp + current_offset);
      if (from_offset == _PyThreadState_GetCurrent()) {
        module_state->tstate_offset = current_offset;
      }
    }
  }

#ifdef __linux__
  // TLSDESC fallback: if the initial-exec pattern didn't match, check for
  // a TLSDESC sequence. When the descriptor is already resolved its
  // resolver is _dl_tlsdesc_return which just returns desc[1] — the TLS
  // offset we need.
  if (module_state->tstate_offset == -1 &&
      ts_func[0] == 0xa9bf7bfd && // stp x29, x30, [sp, #-16]!
      ts_func[1] == 0x910003fd && // mov x29, sp
      (ts_func[2] & 0x9f00001f) == 0x90000000 && // adrp x0, #imm
      (ts_func[3] & 0xffc003ff) == 0xf9400001 && // ldr x1, [x0, #imm]
      (ts_func[4] & 0xffc003ff) == 0x91000000 && // add x0, x0, #imm
      ts_func[5] == 0xd63f0020) // blr x1
  {
    // Decode adrp x0, #imm → page address
    uint32_t adrp = ts_func[2];
    int64_t immlo = (adrp >> 29) & 0x3;
    int64_t immhi = (adrp >> 5) & 0x7ffff;
    int64_t page_off = ((immhi << 2) | immlo) << 12;
    // Sign-extend from 33 bits (21-bit imm << 12)
    if (page_off & (1LL << 32)) {
      page_off |= ~((1LL << 33) - 1);
    }
    uintptr_t adrp_pc = reinterpret_cast<uintptr_t>(&ts_func[2]);
    uintptr_t page_base = (adrp_pc & ~0xfffULL) + page_off;

    // Decode add x0, x0, #imm → lo12 byte offset
    uint32_t add_insn = ts_func[4];
    uint32_t lo12 = (add_insn >> 10) & 0xfff;
    if (add_insn & (1 << 22)) {
      lo12 <<= 12;
    }

    // descriptor[0] = resolver, descriptor[1] = arg (the TLS offset)
    auto* desc = reinterpret_cast<uintptr_t*>(page_base + lo12);
    int32_t current_offset = static_cast<int32_t>(desc[1]);

    // Verify the offset is correct by comparing against the actual function.
    uintptr_t tp;
    asm volatile("mrs %0, tpidr_el0" : "=r"(tp));
    auto* from_offset = *reinterpret_cast<PyThreadState**>(tp + current_offset);
    if (from_offset == _PyThreadState_GetCurrent()) {
      module_state->tstate_offset = current_offset;
    }
  }
#endif

#else
  CINDER_UNSUPPORTED
#endif

  module_state->tstate_offset_inited = true;
}

bool canLoadThreadStateFromTls() {
  return getConfig().tls_thread_state &&
      cinderx::getModuleState()->tstate_offset != -1;
}

} // namespace cinderx::jit::codegen
