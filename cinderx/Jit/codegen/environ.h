// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/containers.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Jit/codegen/annotations.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/debug_info.h"
#include "cinderx/Jit/profile.h"
#include "cinderx/Jit/stable_storage.h"

#include <asmjit/asmjit.h>

#include <memory>
#include <vector>

namespace cinderx::jit::codegen {

struct Environ {
  // Metadata for annotated disassembly.
  Annotations annotations;

  // Assembler builder.
  arch::Builder* as{nullptr};

  // Modified registers. Set by VariableManager and read by generatePrologue()
  // and generateEpilogue().
  PhyRegisterSet changed_regs{};

  // The size of all data stored on the C stack: shadow frames, spilled values,
  // saved callee-saved registers, and space for stack arguments to called
  // functions.
  int stack_frame_size{-1};

  // A subset of stack_frame_size: only the shadow frames and spilled values.
  int shadow_frames_and_spill_size{0};

  // Offset from the base of the frame to the last callee-saved register stored
  // on the stack.
  int last_callee_saved_reg_off{-1};

#if defined(CINDER_AARCH64)
  // Distance from SP to FP at the point autogen has emitted code up to, or
  // arch::kSpPositionUnknown outside of an established frame. Frame slots are
  // named by their (negative) FP offset but are much cheaper to address
  // through SP, so translators consult this to pick a base.
  //
  // Always kSpPositionUnknown for generators: their frame base addresses the
  // heap-allocated GenDataFooter rather than the native stack.
  int32_t sp_to_fp_delta{arch::kSpPositionUnknown};
#endif

  // Various Labels that span major sections of the function.
  asmjit::Label static_arg_typecheck_failed_label;
  asmjit::Label hard_exit_label;
  asmjit::Label exit_label;
  asmjit::Label gen_resume_entry_label;
  asmjit::Label finish_frame_setup;
  asmjit::Label correct_arg_count;
  asmjit::Label prologue_exit;
  asmjit::Label wrapper_exit;

  // Static type check jump table, resolved after code generation.
  void** static_typecheck_table{nullptr};
  std::vector<std::pair<int, jit::lir::BasicBlock*>>
      static_typecheck_jt_entries;

  // Resume label shared between StoreGenYieldPoint and ResumeGenYield.
  // Created by translateStoreGenYieldPoint, bound by
  // translateResumeGenYield.
  asmjit::Label pending_yield_resume_label;

  // Map from deopt metadata index to the stage 1 deopt exit LIR block.
  // Populated by GenerateDeoptExitBlocks (post-regalloc), used by
  // TranslateGuard/TranslateDeoptPatchpoint to branch to the correct block.
  UnorderedMap<size_t, jit::lir::BasicBlock*> deopt_exit_blocks;

  // Address of the global deopt trampoline for this function.
  // Set by NativeGenerator before code generation.
  void* deopt_trampoline{nullptr};

  struct PendingDeoptPatcher {
    PendingDeoptPatcher(JumpPatcher* p, asmjit::Label pp, asmjit::Label de)
        : patcher(p), patchpoint(pp), deopt_exit(de) {}
    JumpPatcher* patcher;

    // Location of the patchpoint
    asmjit::Label patchpoint;

    // Location to jump to when the patchpoint is overwritten
    asmjit::Label deopt_exit;
  };
  std::vector<PendingDeoptPatcher> pending_deopt_patchers;

  std::vector<PendingDebugLoc> pending_debug_locs;

  // Call return-address -> post-call guard deopt-exit pairings, resolved to
  // addresses after code finalization.
  struct CallsiteDeoptPending {
    asmjit::Label return_addr_label;
    asmjit::Label deopt_exit_label;
  };
  std::vector<CallsiteDeoptPending> callsite_deopt_pending;

  // The kCall LIR instructions that are JIT-to-JIT call sites.  Marked by the
  // LIR generator and recognized during assembly so they can be aligned and
  // have a call-site label bound.
  bool publishable_compile{false};
  UnorderedMap<const jit::lir::Instruction*, JitToJitCallSite>
      jit_to_jit_call_instrs;

  // Labels and immutable call shapes, resolved after code finalization.
  std::vector<std::pair<asmjit::Label, JitToJitCallSite>>
      jit_to_jit_call_site_labels;

  std::vector<JitToJitCallSite> jit_to_jit_call_sites;

  // Location of incoming arguments
  std::vector<PhyLocation> arg_locations;

  struct IndirectInfo {
    explicit IndirectInfo(void** indirect_ptr) : indirect(indirect_ptr) {}

    void** indirect;
  };
  UnorderedMap<PyFunctionObject*, IndirectInfo> function_indirections;

  UnorderedMap<PyFunctionObject*, std::unique_ptr<_PyTypedArgsInfo>>
      function_typed_args;

  // Global runtime data.
  jit::Context* ctx{nullptr};

  // Runtime data for this function.
  jit::CodeRuntime* code_rt{nullptr};

  template <typename... Args>
  CodeRuntime* allocateCodeRuntime(Args&&... args) {
    return stableStorage().allocateCodeRuntime(std::forward<Args>(args)...);
  }

  StableStorage& stableStorage() {
#ifdef ENABLE_PREFORK_MODEL
    return ctx->stableStorage();
#else
    JIT_DCHECK(
        stable_storage_ != nullptr,
        "stable storage has already been transferred");
    return *stable_storage_;
#endif
  }

#ifndef ENABLE_PREFORK_MODEL
  std::unique_ptr<PerCompilationStableStorage> takeStableStorage() {
    JIT_DCHECK(
        stable_storage_ != nullptr,
        "stable storage has already been transferred");
    return std::move(stable_storage_);
  }
#endif

  ProfileCollector& profileCollector() {
    JIT_THROW_IF(
        profile_collector_ == nullptr,
        "profile collector has already been transferred");
    return *profile_collector_;
  }

  std::unique_ptr<ProfileCollector> takeProfileCollector() {
    JIT_THROW_IF(
        profile_collector_ == nullptr,
        "profile collector has already been transferred");
    return std::move(profile_collector_);
  }

  // Pending references to be added to CodeRuntime at end of compilation.
  // During threaded compilation, we record borrowed references here without
  // acquiring GIL, then flush them in batch to CodeRuntime with GIL held.
  // This avoids GIL contention during codegen while keeping CodeRuntime simple.
  std::vector<BorrowedRef<>> pending_references_;

  void addReference(BorrowedRef<> obj) {
    JIT_DCHECK(obj != nullptr, "no nulls allowed");
    pending_references_.push_back(obj);
  }

  // Transfer the environments owned references into the CodeRuntime
  void transferReferences() {
    JIT_DCHECK(
        ThreadedCompileContext::canAccessSharedData(), "lock should be held");
    code_rt->setReifier(Ref<>::create(reifier));
    auto pending = std::move(pending_references_);
    for (BorrowedRef<> obj : pending) {
      code_rt->addReference(obj);
    }
  }

  // References collected during codegen, not yet owned by the CodeRuntime.
  // Handed out so a threaded compile can defer the owning transfer to a
  // GIL-held publication point; the objects stay alive until then through
  // the preloader, as for all references in hir::Function.
  struct PendingReferences {
    std::vector<BorrowedRef<>> refs;
    BorrowedRef<> reifier;
  };

  PendingReferences takePendingReferences() {
    return {std::move(pending_references_), reifier};
  }

  // Codegen-lifetime cache mapping live-value instructions to their deopt
  // metadata index. Avoids duplicate CodeRuntime entries when multiple passes
  // register the same instruction.
  UnorderedMap<const hir::LiveValuesBase*, std::size_t> deopt_instr_cache;

  std::vector<DeoptMetadata> deopt_metadatas;

  // Add metadata without using the instruction-based dedup cache.
  std::size_t addRawDeoptMetadata(DeoptMetadata&& deopt_meta) {
    deopt_metadatas.emplace_back(std::move(deopt_meta));
    return deopt_metadatas.size() - 1;
  }

  template <typename InstrT>
  std::size_t addDeoptMetadata(const InstrT& instr) {
    auto [it, inserted] = deopt_instr_cache.emplace(&instr, 0);
    if (!inserted) {
      return it->second;
    }
    it->second = addRawDeoptMetadata(DeoptMetadata::fromInstr(instr));
    return it->second;
  }

  template <typename T>
  void addAnnotation(T&& item, asmjit::BaseNode* start_cursor) {
    if (suppress_annotations) {
      return;
    }
    annotations.add(std::forward<T>(item), as, start_cursor);
  }

#if defined(CINDER_AARCH64)
  void adjustSp(int32_t delta) {
    if (sp_to_fp_delta != arch::kSpPositionUnknown) {
      sp_to_fp_delta += delta;
    }
  }
#endif

  // When true, addAnnotation() calls are suppressed. Set by
  // generateAssemblyBody() while a text annotation is active so that
  // translator-internal annotations (e.g. "Set up frame pointer") don't
  // conflict with the higher-level text annotation.
  bool suppress_annotations{false};

  // Map of GenYieldPoints which need their resume_target_ setting after code-
  // gen is complete.
  UnorderedMap<GenYieldPoint*, asmjit::Label> unresolved_gen_entry_labels;

  // Maps HIR values to the LIR instruction that defines them.
  UnorderedMap<const hir::Register*, jit::lir::Instruction*> output_map;

  // Instruction definitions that are pinned to physical registers.
  jit::lir::Instruction* asm_tstate{nullptr};
  jit::lir::Instruction* asm_extra_args{nullptr};
  jit::lir::Instruction* asm_func{nullptr};
  jit::lir::Instruction* asm_interpreter_frame{nullptr};

  // Maps HIR values to the HIR values they were copied from. Used for LIR
  // generation purposes.
  //
  // This is a hack. Need to do the real copy propagation after LIR cleanup is
  // done. Related to jit::lir::LIRGenerator::analyzeCopies().
  UnorderedMap<const hir::Register*, hir::Register*> copy_propagation_map;

  UnorderedMap<jit::lir::BasicBlock*, asmjit::Label> block_label_map;

  UnorderedMap<const hir::BeginInlinedFunction*, lir::Instruction*>
      inline_frame_map;

  struct CallSiteLiveValueMetadata {
    std::size_t deopt_meta_index{};
    jit::lir::Instruction* live_values_instr{nullptr};
  };
  UnorderedMap<const jit::lir::Instruction*, CallSiteLiveValueMetadata>
      callsite_live_value_metadata;

  int max_arg_buffer_size{0};

  // Sizes of the two regions of stack space reserved by ReserveStack
  // instructions, one per lir::StackRegion.  Both sit above the call
  // argument buffer, so that call args remain at SP+0 where the callee
  // expects them per the ABI, and calls don't clobber the reserved data:
  //
  //   SP+0                                      call argument buffer
  //   SP+max_arg_buffer_size                    kLongLived region
  //   SP+max_arg_buffer_size+reserve_stack_size kCallArray region
  //
  // The LIR ReserveStack instruction is lowered to a LEA in autogen using
  // the base of its region, and both sizes are added to the frame's arg
  // buffer in computeFrameInfo.
  int reserve_stack_size{0};
  int call_array_size{0};

  bool has_inlined_functions{false};

#if defined(CINDER_X86_64) && defined(_WIN32)
  // Offset from RBP to a 16-byte buffer used for receiving struct return
  // values from C++ helper functions via the Windows x64 hidden-pointer ABI.
  // Computed before LIR generation and reserved in the register allocator's
  // frame so it doesn't conflict with spill slots.
  int win_struct_ret_offset{0};
#endif

  // True if the function has any DeoptBase instructions in its final HIR.
  // When false, the interpreter frame can never be materialized, enabling a
  // cheaper inline frame unlink at exit.
  bool can_deopt{true};

  // True if the function being compiled is a generator or coroutine.
  bool is_generator{false};

  // Register that stack slots and the generator data footer are addressed
  // from.
  FrameBaseConfig frame_base;

#if defined(CINDER_AARCH64)
  // Constant pool for large immediate values. translateMovConstPool populates
  // these; gen_asm.cpp emits the pool data after deopt exits.
  UnorderedMap<uint64_t, asmjit::Label> const_pool_labels;
#endif

  // Frame layout computed after register allocation. Read by the kSetupFrame
  // autogen translator for both the normal entry and generator resume entry.
  int resume_frame_total_size{0};
  int resume_header_and_spill_size{0};
  PhyRegisterSet resume_saved_regs{};

  // Byte offset of gi_jit_data within a generator object, computed per
  // function. Read by the resume entry block builder.
  Py_ssize_t gi_jit_data_offset{0};

  BorrowedRef<> reifier;

#ifndef ENABLE_PREFORK_MODEL
  std::unique_ptr<PerCompilationStableStorage> stable_storage_{
      std::make_unique<PerCompilationStableStorage>()};
#endif
  std::unique_ptr<ProfileCollector> profile_collector_{
      std::make_unique<ProfileCollector>()};
};

} // namespace cinderx::jit::codegen
