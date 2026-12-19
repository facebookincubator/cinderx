// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/code_allocator.h"

#include "cinderx/Common/fork_support.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/codegen/code_section.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/jit_unwind.h"
#include "cinderx/Jit/write_protect.h"

#ifdef WIN32
#include <Windows.h>
#include <memoryapi.h>
#else
#include <sys/mman.h>
#endif

#include <algorithm>
#include <cstring>

namespace cinderx::jit {

using codegen::CodeSection;
using codegen::codeSectionFromName;

namespace {

#define PROPAGATE_ERROR(EXPR)                                \
  if (asmjit::Error err = (EXPR); err != asmjit::kErrorOk) { \
    return AllocateResult{nullptr, err};                     \
  }

// 2MiB to match Linux's huge-page size.
constexpr size_t kAllocSize = 1024 * 1024 * 2;

bool setHugePages([[maybe_unused]] void* ptr, [[maybe_unused]] size_t size) {
#ifdef MADV_HUGEPAGE
  if (madvise(ptr, size, MADV_HUGEPAGE) == 0) {
    return true;
  }

  auto end = static_cast<void*>(static_cast<uint8_t*>(ptr) + size);
  JIT_LOG(
      "Failed to madvise [{}, {}) with MADV_HUGEPAGE, errno={}",
      ptr,
      end,
      errno);
#endif

  return false;
}

#if defined(__linux__)
// The linker script (instagram/server/native_python/linker_script.ld) reserves
// a region of address space immediately after .text for JIT code, delimited by
// these symbols. They are declared weak so that binaries built without the
// linker script (where the region doesn't exist) still link, with both symbols
// resolving to nullptr.
extern "C" {
extern char __cinder_jit_start[] __attribute__((weak));
extern char __cinder_jit_end[] __attribute__((weak));
}

// Bump-allocator state for the linker-reserved __cinder_jit region. It's global
// process data so it's protected by cinder_jit_region_mutex_.
bool s_cinder_jit_region_checked = false;
std::atomic<uint8_t*> s_cinder_jit_cur = nullptr;
size_t s_cinder_jit_free = 0;
std::mutex cinder_jit_region_mutex_;

// Prepare the linker-reserved __cinder_jit region for use. Called once on the
// first allocation. On success s_cinder_jit_cur points at the region with
// s_cinder_jit_free bytes remaining; on failure s_cinder_jit_cur stays nullptr
// and callers fall back to hinted allocation.
//
// The region comes from a `.cinder_jit (NOLOAD)` section in the linker script.
// Because that section is allocatable (SHF_ALLOC), the linker places it in a
// PT_LOAD segment, so the dynamic loader has *already mapped* this address
// range (as demand-zero anonymous pages) by the time we get here -- typically
// read-only, since the section carries no write/execute flags. We need to
// we upgrade the existing mapping's protection to RWX with mprotect.
void initCinderJitRegion() {
  // Read the weak symbols into locals so the nullptr checks are on a pointer
  // value (a weak undefined symbol resolves to nullptr) rather than the address
  // of an array, which compilers would otherwise fold to always-true.
  char* start = __cinder_jit_start;
  char* end = __cinder_jit_end;
  if (start == nullptr || end == nullptr || end <= start) {
    // Binary wasn't linked with the linker script that reserves the region.
    return;
  }

  size_t region_size = static_cast<size_t>(end - start);

  // The loader maps the region's PT_LOAD segment; make it writable and
  // executable so we can emit and run JIT code from it.
  if (mprotect(start, region_size, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
    JIT_LOG(
        "Failed to mprotect cinder_jit region [{}, {}) as RWX, errno={}; "
        "falling back to hinted allocation",
        static_cast<void*>(start),
        static_cast<void*>(end),
        errno);
    return;
  }

  setHugePages(start, region_size);

  s_cinder_jit_cur.store(
      reinterpret_cast<uint8_t*>(start), std::memory_order_relaxed);
  s_cinder_jit_free = region_size;
}

// Bump-allocate `size` bytes from the linker-reserved __cinder_jit region.
// Returns nullptr if the region is unavailable or exhausted, in which case the
// caller falls back to hinted allocation. The returned memory is already mapped
// PROT_READ | PROT_WRITE | PROT_EXEC.
uint8_t* allocFromCinderJitRegion(size_t size) {
  if (s_cinder_jit_cur.load(std::memory_order_relaxed) == nullptr) {
    return nullptr;
  }

  std::lock_guard lock{cinder_jit_region_mutex_};
  if (size > s_cinder_jit_free) {
    return nullptr;
  }
  uint8_t* res = s_cinder_jit_cur;
  s_cinder_jit_cur.fetch_add(size, std::memory_order_relaxed);
  s_cinder_jit_free -= size;
  return res;
}

uint8_t* reserveAddressSpace(void* hint, size_t size) {
  void* res = mmap(
      hint,
      size,
      PROT_NONE,
      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
      -1,
      0);
  if (res == MAP_FAILED) {
    JIT_LOG(
        "Failed to reserve {} bytes of address space for code, errno={}",
        size,
        errno);
    return nullptr;
  }
  return static_cast<uint8_t*>(res);
}

// Make sure `reservation` has at least `size` bytes left, reserving another
// mem.code_reservation_size bytes of address space if it doesn't.  Returns
// false if the address space couldn't be reserved.
bool ensureReserved(CodeReservation& reservation, size_t size) {
  if (reservation.remaining() >= size) {
    return true;
  }

  // One extra chunk of slack so the start can be aligned to kAllocSize.
  size_t reserve_size =
      std::max(getConfig().mem.code_reservation_size, size) + kAllocSize;
  // Ask for the space right after the current reservation so the two join up;
  // the kernel picks somewhere else if it's taken.
  uint8_t* res = reserveAddressSpace(reservation.end, reserve_size);
  if (res == nullptr) {
    return false;
  }
  if (reservation.end != nullptr && res == reservation.end) {
    reservation.end += reserve_size;
  } else {
    if (reservation.remaining() > 0) {
      munmap(reservation.cur, reservation.remaining());
    }
    auto aligned = reinterpret_cast<uint8_t*>(
        roundUp(reinterpret_cast<uintptr_t>(res), kAllocSize));
    if (aligned != res) {
      munmap(res, aligned - res);
    }
    reservation.cur = aligned;
    reservation.end = res + reserve_size;
  }
  JIT_DLOG(
      "Reserved code address space, now [{}, {})",
      static_cast<void*>(reservation.cur),
      static_cast<void*>(reservation.end));
  return true;
}

// Stop using `reservation` after a failure, so that every later chunk doesn't
// retry (and log) the same failure.
void abandonReservation(CodeReservation& reservation) {
  JIT_LOG("Mapping JIT code chunks independently from now on");
  if (reservation.remaining() > 0) {
    munmap(reservation.cur, reservation.remaining());
  }
  reservation.cur = reservation.end;
  reservation.failed = true;
}

// Allocate `size` bytes (a multiple of kAllocSize) from `reservation`.  The
// returned memory is mapped PROT_READ | PROT_WRITE | PROT_EXEC and aligned to
// kAllocSize so it can be backed by huge pages.  Returns nullptr if the memory
// couldn't be reserved or made accessible, in which case the caller falls back
// to mapping the chunk on its own.
uint8_t* allocFromReservation(CodeReservation& reservation, size_t size) {
  JIT_DCHECK(size % kAllocSize == 0, "Unaligned code chunk size {}", size);

  if (getConfig().mem.code_reservation_size == 0 || reservation.failed) {
    return nullptr;
  }
  if (!ensureReserved(reservation, size)) {
    abandonReservation(reservation);
    return nullptr;
  }

  uint8_t* res = reservation.cur;
  if (mprotect(res, size, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
    JIT_LOG(
        "Failed to make {} bytes of reserved code memory at {} accessible, "
        "errno={}",
        size,
        static_cast<void*>(res),
        errno);
    abandonReservation(reservation);
    return nullptr;
  }
  reservation.cur += size;
  return res;
}
#endif // __linux__

// Allocate memory for JIT'd code.  `reservation` is null when the code
// reservation feature is not used.
uint8_t* allocPages(
    [[maybe_unused]] CodeReservation* reservation,
    size_t size) {
#if defined(__linux__)
  if (getConfig().mem.hinted_code_allocation) {
    // Prefer the linker-reserved region near .text when it is
    // present. This region was reserved by the linker and it's up to the
    // build system to reserve this near hot code.
    if (uint8_t* region = allocFromCinderJitRegion(size); region != nullptr) {
      return region;
    }
  }
  if (reservation != nullptr) {
    if (uint8_t* res = allocFromReservation(*reservation, size);
        res != nullptr) {
      return res;
    }
  }
#endif

#ifndef WIN32
  int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef __APPLE__
  flags |= MAP_JIT;
#endif
  void* res =
      mmap(nullptr, size, PROT_EXEC | PROT_READ | PROT_WRITE, flags, -1, 0);
  if (res == MAP_FAILED) {
    return nullptr;
  }
#else
  void* res = VirtualAlloc(
      nullptr, size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
#endif
  return static_cast<uint8_t*>(res);
}

// Every code allocation starts on this boundary.  On free-threaded x86-64 a
// deopt patchpoint is replaced by a single atomic 8-byte store, and
// TranslateDeoptPatchpoint() can only align it within the buffer it emits --
// which means nothing unless the buffer's own base is aligned too.  The bump
// pointers below therefore move in whole multiples of this rather than by the
// exact size of the code, which would leave every later allocation skewed by
// however much the previous one was short of a boundary.
constexpr size_t kCodeAlignment = 16;

// Bytes left unused at the start of every chunk, so that no code begins at the
// very start of a mapping.  Indirect calls built with -fsanitize=function read
// the 8 bytes in front of their target, which would otherwise be unmapped for
// the first function in a chunk.
constexpr size_t kChunkHeaderSize = kCodeAlignment;

// Step a bump pointer up to the next boundary, charging the padding to the
// same free counter the allocation was taken from.  Callers reserve the
// rounded-up size, so the counter always has room for it.
void alignBump(uint8_t*& alloc, size_t& alloc_free) {
  auto addr = reinterpret_cast<uintptr_t>(alloc);
  size_t padding = roundUp(addr, kCodeAlignment) - addr;
  alloc += padding;
  alloc_free -= padding;
}

} // namespace

CodeAllocator::CodeAllocator() {
#if defined(__linux__)
  std::lock_guard lock{cinder_jit_region_mutex_};
  if (!s_cinder_jit_region_checked) {
    s_cinder_jit_region_checked = true;
    initCinderJitRegion();
  }
#endif
}

CodeAllocator* CodeAllocator::make(
    std::unique_ptr<CodeReservation> reservation) {
  if (getConfig().mem.huge_pages) {
    return new CodeAllocatorCinder{std::move(reservation)};
  }
  return new CodeAllocator{};
}

CodeAllocator::~CodeAllocator() {
  std::lock_guard lock{runtime_mutex_};
  for (auto& [addr, registrations] : unwind_registrations_) {
    for (std::unique_ptr<JitUnwindRegistration>& registration : registrations) {
      unregisterJitUnwindInfo(std::move(registration));
    }
  }
  unwind_registrations_.clear();
}

void CodeAllocator::registerUnwindInfo(asmjit::CodeHolder* code, void* addr) {
  std::vector<std::pair<void*, std::size_t>> sections;
  codegen::populateCodeSections(sections, *code, addr);
  std::vector<std::unique_ptr<JitUnwindRegistration>> registrations;
  for (auto& [section_addr, size] : sections) {
    std::unique_ptr<JitUnwindRegistration> registration =
        registerJitUnwindInfo(section_addr, size);
    if (registration != nullptr) {
      registrations.push_back(std::move(registration));
    }
  }
  if (!registrations.empty()) {
    unwind_registrations_.emplace(addr, std::move(registrations));
  }
}

AllocateResult CodeAllocator::addCode(asmjit::CodeHolder* code) {
  std::lock_guard lock{runtime_mutex_};

  void* addr = nullptr;
  asmjit::Error error = runtime_.add(&addr, code);

  if (addr != nullptr && error == asmjit::kErrorOk) {
    used_bytes_.fetch_add(code->codeSize(), std::memory_order_relaxed);
    // This allocator frees each allocation individually in
    // `releaseCode`, so register this allocation's sections now;
    // `CodeAllocatorCinder` instead registers each chunk once.
    registerUnwindInfo(code, addr);
  }

  return AllocateResult{addr, error};
}

asmjit::Error CodeAllocator::releaseCode(void* code) {
  std::lock_guard lock{runtime_mutex_};

  // Find the size of the allocated region.
  asmjit::JitAllocator* inner = runtime_.allocator();
  asmjit::JitAllocator::Span span;
  if (auto error = inner->query(span, code); error != asmjit::kErrorOk) {
    return error;
  }

  // Deregister unwind info before the memory is freed: unwinders must
  // never resolve a reused address through a stale frame.
  auto it = unwind_registrations_.find(code);
  if (it != unwind_registrations_.end()) {
    for (std::unique_ptr<JitUnwindRegistration>& registration : it->second) {
      unregisterJitUnwindInfo(std::move(registration));
    }
    unwind_registrations_.erase(it);
  }

  // The allocator may not actually free the code.  Zero it out in debug builds
  // so we know the memory is freed.
  if constexpr (kDebug) {
    auto rw = span.rw();
    if (rw != nullptr) {
      memset(rw, 0, span.size());
    }
  }

  if (auto error = runtime_.release(code); error != asmjit::kErrorOk) {
    return error;
  }

  used_bytes_.fetch_sub(span.size(), std::memory_order_relaxed);
  return asmjit::kErrorOk;
}

bool CodeAllocator::contains(const void* ptr) const {
  // query() is internally thread-safe, but it takes asmjit's own lock, which
  // can't be recovered in a forked child.  Going through runtime_mutex_ keeps
  // that lock free whenever a fork can happen.
  std::lock_guard lock{runtime_mutex_};

  asmjit::JitAllocator::Span unused;
  return runtime_.allocator()->query(unused, const_cast<void*>(ptr)) ==
      asmjit::kErrorOk;
}

size_t CodeAllocator::usedBytes() const {
  return used_bytes_.load(std::memory_order_relaxed);
}

const asmjit::Environment& CodeAllocator::asmJitEnvironment() const {
  return runtime_.environment();
}

void CodeAllocator::atForkPrepare() {
  runtime_mutex_.lock();
}

void CodeAllocator::atForkParent() {
  runtime_mutex_.unlock();
}

void CodeAllocator::atForkChild() {
  resetMutexAfterFork(runtime_mutex_);
}

CodeReservation::~CodeReservation() {
#if defined(__linux__)
  if (remaining() > 0) {
    munmap(cur, remaining());
  }
#endif
}

CodeAllocatorCinder::CodeAllocatorCinder(
    std::unique_ptr<CodeReservation> reservation)
    : reservation_{std::move(reservation)} {}

uint8_t* CodeAllocatorCinder::allocChunk(size_t size) {
  return allocPages(reservation_.get(), size);
}

CodeAllocatorCinder::~CodeAllocatorCinder() {
  // Deregister every chunk frame before any chunk is unmapped: after
  // this, no unwinder may observe a registration whose code is gone.
  for (std::unique_ptr<JitUnwindRegistration>& registration :
       chunk_unwind_registrations_) {
    unregisterJitUnwindInfo(std::move(registration));
  }
  chunk_unwind_registrations_.clear();
  for (std::span<uint8_t> alloc : allocations_) {
#ifndef WIN32
    JIT_CHECK(
        munmap(alloc.data(), alloc.size()) == 0, "Freeing code memory failed");
#else
    VirtualFree(alloc.data(), 0, MEM_RELEASE);
#endif
  }
}

asmjit::Error CodeAllocatorCinder::ensureSpace(
    uint8_t*& alloc,
    size_t& alloc_free,
    size_t size,
    bool use_huge_pages) {
  if (alloc_free >= size) {
    return asmjit::kErrorOk;
  }

  size_t chunk_size =
      (((size + kChunkHeaderSize) / kAllocSize) + 1) * kAllocSize;
  uint8_t* res = allocChunk(chunk_size);
  if (res == nullptr) {
    return asmjit::kErrorOutOfMemory;
  }
  lost_bytes_.fetch_add(alloc_free, std::memory_order_relaxed);
  if (use_huge_pages && setHugePages(res, chunk_size)) {
    huge_allocs_.fetch_add(1, std::memory_order_relaxed);
  } else {
    fragmented_allocs_.fetch_add(1, std::memory_order_relaxed);
  }
  allocations_.emplace_back(res, chunk_size);
  lost_bytes_.fetch_add(kChunkHeaderSize, std::memory_order_relaxed);
  alloc = res + kChunkHeaderSize;
  alloc_free = chunk_size - kChunkHeaderSize;
  registerChunkUnwindInfo(res, chunk_size);
  return asmjit::kErrorOk;
}

void CodeAllocatorCinder::registerChunkUnwindInfo(
    void* chunk_addr,
    size_t chunk_size) {
  std::unique_ptr<JitUnwindRegistration> registration =
      registerJitUnwindInfo(chunk_addr, chunk_size);
  if (registration != nullptr) {
    chunk_unwind_registrations_.push_back(std::move(registration));
  }
}

asmjit::Error CodeAllocatorCinder::ensureSplitSpace(
    size_t hot_needed,
    size_t cold_needed) {
  if (hot_alloc_free_ >= hot_needed && cold_alloc_free_ >= cold_needed) {
    return asmjit::kErrorOk;
  }

  // When either side needs a new allocation, allocate a single contiguous
  // region and split it. This guarantees hot and cold code are always within
  // the same mmap region, so cross-section jumps stay within ARM64's relative
  // branch range (±128MB for B/BL, ±1MB for B.cond). Without this,
  // independent mmap() calls could place hot and cold regions too far apart,
  // causing asmjit's relocateToBase()/resolveUnresolvedLinks() to fail with
  // kErrorInvalidDisplacement.
  size_t total_needed = hot_needed + cold_needed;
  size_t chunk_size =
      (((total_needed + kChunkHeaderSize) / kAllocSize) + 1) * kAllocSize;
  uint8_t* res = allocChunk(chunk_size);
  if (res == nullptr) {
    return asmjit::kErrorOutOfMemory;
  }
  lost_bytes_.fetch_add(
      hot_alloc_free_ + cold_alloc_free_, std::memory_order_relaxed);
  if (setHugePages(res, chunk_size)) {
    huge_allocs_.fetch_add(1, std::memory_order_relaxed);
  } else {
    fragmented_allocs_.fetch_add(1, std::memory_order_relaxed);
  }
  allocations_.emplace_back(res, chunk_size);
  lost_bytes_.fetch_add(kChunkHeaderSize, std::memory_order_relaxed);

  // Hot code grows forward from the start, cold code grows forward from a
  // split point. Split proportionally so each side gets at least what it
  // requested, distributing any surplus evenly.
  size_t usable_size = chunk_size - kChunkHeaderSize;
  size_t surplus = usable_size - total_needed;
  size_t hot_share = hot_needed + surplus / 2;
  hot_alloc_ = res + kChunkHeaderSize;
  hot_alloc_free_ = hot_share;
  cold_alloc_ = hot_alloc_ + hot_share;
  cold_alloc_free_ = usable_size - hot_share;
  registerChunkUnwindInfo(res, chunk_size);
  return asmjit::kErrorOk;
}

AllocateResult CodeAllocatorCinder::addSplitCode(asmjit::CodeHolder* code) {
  size_t hot_size = 0;
  size_t cold_size = 0;

  for (;;) {
    // Compute how much space each section type needs.
    hot_size = 0;
    cold_size = 0;
    for (asmjit::Section* section : code->sections()) {
      CodeSection cs = codeSectionFromName(section->name());
      if (cs == CodeSection::kCold) {
        cold_size += section->realSize();
      } else {
        hot_size += section->realSize();
      }
    }

    // Ensure we have enough space for both hot and cold code.
#if defined(__aarch64__)
    // On ARM64, branch displacements are limited (±128MB for B/BL, ±1MB for
    // B.cond). Allocate hot and cold from a single contiguous region so
    // cross-section jumps are always in range.
    PROPAGATE_ERROR(ensureSplitSpace(
        roundUp(hot_size, kCodeAlignment), roundUp(cold_size, kCodeAlignment)));
#else
    // On x86-64, RIP-relative addressing has a ±2GB range, and on Linux hot
    // and cold chunks are carved out of the same address space reservation.
    PROPAGATE_ERROR(ensureSpace(
        hot_alloc_, hot_alloc_free_, roundUp(hot_size, kCodeAlignment), true));
    PROPAGATE_ERROR(ensureSpace(
        cold_alloc_,
        cold_alloc_free_,
        roundUp(cold_size, kCodeAlignment),
        getConfig().mem.cold_code_huge_pages));
#endif

    // Fix up offsets for each code section before resolving links.
    // All offsets are relative to the hot allocation base so that asmjit can
    // resolve cross-section jumps correctly.
    size_t hot_offset = 0;
    size_t cold_offset = static_cast<size_t>(cold_alloc_ - hot_alloc_);
    for (asmjit::Section* section : code->sections()) {
      CodeSection cs = codeSectionFromName(section->name());
      if (cs == CodeSection::kCold) {
        section->setOffset(cold_offset);
        cold_offset += section->realSize();
      } else {
        section->setOffset(hot_offset);
        hot_offset += section->realSize();
      }
    }

    bool changed = false;
    PROPAGATE_ERROR(code->ensureBranchStubIslands(&changed));
    if (!changed) {
      break;
    }
  }

  PROPAGATE_ERROR(code->resolveUnresolvedLinks());
  PROPAGATE_ERROR(code->relocateToBase(uintptr_t(hot_alloc_)));

  void* addr = hot_alloc_;
  void* cold_addr = cold_alloc_;

  // Copy each section's data to the appropriate allocation.
  size_t total_size = 0;
  jitEnableWriting();
  for (asmjit::Section* section : code->_sections) {
    size_t buffer_size = section->bufferSize();
    if (buffer_size == 0) {
      continue;
    }
    CodeSection cs = codeSectionFromName(section->name());
    if (cs == CodeSection::kCold) {
      std::memcpy(cold_alloc_, section->data(), buffer_size);
      cold_alloc_ += buffer_size;
      cold_alloc_free_ -= buffer_size;
    } else {
      std::memcpy(hot_alloc_, section->data(), buffer_size);
      hot_alloc_ += buffer_size;
      hot_alloc_free_ -= buffer_size;
    }
    total_size += buffer_size;
  }
  alignBump(hot_alloc_, hot_alloc_free_);
  alignBump(cold_alloc_, cold_alloc_free_);

  jitEnableExecuting(addr, hot_size);
  if (cold_size > 0) {
    jitEnableExecuting(cold_addr, cold_size);
  }

  used_bytes_.fetch_add(total_size, std::memory_order_relaxed);
  return AllocateResult{addr, asmjit::kErrorOk};
}

AllocateResult CodeAllocatorCinder::addCode(asmjit::CodeHolder* code) {
  std::lock_guard lock{allocator_mutex_};

  if (getConfig().mem.multiple_code_sections) {
    return addSplitCode(code);
  }

  PROPAGATE_ERROR(code->flatten());
  PROPAGATE_ERROR(code->resolveUnresolvedLinks());

  size_t max_code_size = code->codeSize();
  PROPAGATE_ERROR(ensureSpace(
      hot_alloc_,
      hot_alloc_free_,
      roundUp(max_code_size, kCodeAlignment),
      true));

  PROPAGATE_ERROR(code->relocateToBase(uintptr_t(hot_alloc_)));

  size_t actual_code_size = code->codeSize();
  JIT_CHECK(actual_code_size <= max_code_size, "Code grew during relocation");

  jitEnableWriting();
  for (asmjit::Section* section : code->_sections) {
    size_t offset = section->offset();
    size_t buffer_size = section->bufferSize();
    size_t virtual_size = section->virtualSize();

    JIT_CHECK(
        offset + buffer_size <= actual_code_size, "Inconsistent code size");
    std::memcpy(hot_alloc_ + offset, section->data(), buffer_size);

    if (virtual_size > buffer_size) {
      JIT_CHECK(
          offset + virtual_size <= actual_code_size, "Inconsistent code size");
      std::memset(
          hot_alloc_ + offset + buffer_size, 0, virtual_size - buffer_size);
    }
  }

  void* addr = hot_alloc_;
  jitEnableExecuting(addr, actual_code_size);

  hot_alloc_ += actual_code_size;
  hot_alloc_free_ -= actual_code_size;
  alignBump(hot_alloc_, hot_alloc_free_);
  used_bytes_.fetch_add(actual_code_size, std::memory_order_relaxed);

  return AllocateResult{addr, asmjit::kErrorOk};
}

asmjit::Error CodeAllocatorCinder::releaseCode([[maybe_unused]] void* code) {
  // TODO(T233607793): Actually implement deallocating memory.
  return asmjit::kErrorOk;
}

bool CodeAllocatorCinder::contains(const void* ptr) const {
  std::lock_guard lock{allocator_mutex_};
  for (std::span<uint8_t> alloc : allocations_) {
    if (alloc.data() <= ptr && ptr < alloc.data() + alloc.size()) {
      return true;
    }
  }
  return false;
}

void CodeAllocatorCinder::atForkPrepare() {
  CodeAllocator::atForkPrepare();
  allocator_mutex_.lock();
}

void CodeAllocatorCinder::atForkParent() {
  allocator_mutex_.unlock();
  CodeAllocator::atForkParent();
}

void CodeAllocatorCinder::atForkChild() {
  resetMutexAfterFork(allocator_mutex_);
  CodeAllocator::atForkChild();
}

void codeAllocatorRegionAtForkPrepare() {
#if defined(__linux__)
  // Innermost: ensureSpace() reaches this while holding allocator_mutex_.
  cinder_jit_region_mutex_.lock();
#endif
}

void codeAllocatorRegionAtForkParent() {
#if defined(__linux__)
  cinder_jit_region_mutex_.unlock();
#endif
}

void codeAllocatorRegionAtForkChild() {
#if defined(__linux__)
  resetMutexAfterFork(cinder_jit_region_mutex_);
#endif
}

} // namespace cinderx::jit
