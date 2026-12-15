// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/frozen_list.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Common/sorted_vec_map.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/debug_info.h"
#include "cinderx/Jit/deopt.h"
#include "cinderx/Jit/threaded_compile.h"

#include <deque>
#include <limits>
#include <optional>
#include <unordered_set>
#include <vector>

namespace cinderx::jit {

struct CompiledFunctionData;

constexpr ptrdiff_t kInvalidYieldFromOffset =
    std::numeric_limits<ptrdiff_t>::max();

// Information about how a specific yield instruction should resume.
class GenYieldPoint {
 public:
  static constexpr int resumeTargetOffset() {
    return offsetof(GenYieldPoint, resume_target_);
  }

  GenYieldPoint(std::size_t deopt_idx, ptrdiff_t yield_from_offset);

  // Get and set what address the yield should resume from.
  uintptr_t resumeTarget() const;
  void setResumeTarget(uintptr_t resume_target);

  std::size_t deoptIdx() const;
  bool isYieldFrom() const;
  ptrdiff_t yieldFromOffset() const;

 private:
  uintptr_t resume_target_{0};
  const std::size_t deopt_idx_;
  const ptrdiff_t yield_from_offset_;
};

// Runtime data for a PyCodeObject object, containing caches and any other data
// associated with a JIT-compiled function.
class alignas(16) CodeRuntime {
 public:
  struct References {
    References() = default;
    References(const References&) = delete;
    References& operator=(const References&) = delete;
    References(References&&) = default;
    References& operator=(References&&) = default;
    ~References() = default;

    std::unordered_set<Ref<>> objects;
    Ref<> reifier;

    int traverse(visitproc visit, void* arg) const;
  };

  explicit CodeRuntime(BorrowedRef<PyFunctionObject> func);
  CodeRuntime(
      BorrowedRef<PyCodeObject> code,
      BorrowedRef<PyDictObject> builtins,
      BorrowedRef<PyDictObject> globals);

  // Ensure that this CodeRuntime owns a reference to the given borrowed
  // object, keeping it alive for use by the compiled code. Make CodeRuntime a
  // new owner of the object.
  void addReference(BorrowedRef<> obj);

  // Transfer references to be owned by the CodeRuntime.
  void transferReferences(std::unordered_set<Ref<>>&& refs);

  // Hand over every Python reference this CodeRuntime holds. The caller
  // owns them from here and decides when they can be destroyed.
  References releaseReferences();

  // Store meta-data about generator yield point.
  GenYieldPoint* addGenYieldPoint(GenYieldPoint&& gen_yield_point);

  // Initialize the deopt metadata collected during LIR generation.
  void setDeoptMetadatas(std::vector<DeoptMetadata>&& deopt_metadatas);

  // Get a reference to the DeoptMetadata with the given ID.
  DeoptMetadata& getDeoptMetadata(std::size_t id);
  const DeoptMetadata& getDeoptMetadata(std::size_t id) const;

  // Get all deopt metadatas for the given CodeRuntime.
  const FrozenList<DeoptMetadata>& deoptMetadatas() const;

  // Check if this is a generator/coroutine/async generator.
  bool isGen() const;

  BorrowedRef<PyCodeObject> code() const;
  BorrowedRef<PyDictObject> builtins() const;
  BorrowedRef<PyDictObject> globals() const;

  // Get and set the total size of a stack frame for this compiled code object.
  int frameSize() const;
  void setFrameSize(int16_t size);

  // Get and set the kind of value the compiled code returns to native callers.
  hir::ValueKind returnKind() const;
  void setReturnKind(hir::ValueKind kind);

  // Get and set how the compiled code manages its root interpreter frame.
  FrameMode frameMode() const;
  void setFrameMode(FrameMode mode);

  // Get and set the number of spill bytes for generators.
  uint32_t spillSize() const;
  void setSpillSize(uint32_t size);

  // Get and set the address a generator resumes execution at.  Only meaningful
  // for generators, and only resolvable once code generation has bound the
  // resume entry label to an address.
  GenResumeFunc genResumeEntry() const;
  void setGenResumeEntry(GenResumeFunc resume_entry);

  DebugInfo* debugInfo();

  // Allocate a jump table for static type check dispatch.
  // Returns a pointer to the table data (valid for the lifetime of this
  // CodeRuntime).
  void** allocateTypeCheckJumpTable(size_t num_entries);

  // Traverse all GC-reachable objects held by this CodeRuntime.
  int traverse(visitproc visit, void* arg);

  // True if the references have been cleared
  bool isCleared() const;

  std::optional<uintptr_t> getCallsiteDeoptExit(uintptr_t return_addr) const;

  void addCallsiteDeoptExit(uintptr_t return_addr, uintptr_t deopt_exit_addr);

  void setReifier(Ref<>&& reifier);

  BorrowedRef<> reifier();

  void setCompilationData(BorrowedRef<CompiledFunctionData> data);

  // Borrowed compilation data; survives wrapper retirement.
  // Null for standalone native generators.
  BorrowedRef<CompiledFunctionData> compilationData() const;

 private:
  BorrowedRef<PyCodeObject> code_;
  BorrowedRef<PyDictObject> builtins_;
  BorrowedRef<PyDictObject> globals_;

  // References owned by this CodeRuntime.
  std::unordered_set<Ref<>> references_;

  // Metadata about yield points. Deque so we can have raw pointers to content.
  std::deque<GenYieldPoint> gen_yield_points_;

  // Metadata about deopt points, accessed by index.
  FrozenList<DeoptMetadata> deopt_metadatas_;

#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
  Ref<> reifier_;
#endif

  // Jump table for static type check dispatch (indexed by defaulted_arg_count).
  // Entries are resolved to code addresses after code generation.
  std::unique_ptr<void*[]> type_check_jump_table_;

  // Map from call return addresses to post-call guard deopt exits.
  // Built during codegen, used by deoptAllJitFramesOnStack().
  SortedVecMap<uintptr_t, uintptr_t> callsite_deopt_exits_;

  // Fixed before entrypoint publication; survives CompiledFunction retirement.
  BorrowedRef<CompiledFunctionData> compilation_data_;

  GenResumeFunc gen_resume_entry_{nullptr};

  bool is_cleared_{false};
  FrameMode frame_mode_{FrameMode::kFramed};
  int16_t frame_size_{-1};
  hir::ValueKind return_kind_{hir::ValueKind::kObject};
  uint32_t spill_size_{0};
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  DebugInfo debug_info_;
#endif
};

} // namespace cinderx::jit
