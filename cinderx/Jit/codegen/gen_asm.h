// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/ref.h"
#include "cinderx/Common/util.h"
#include "cinderx/Interpreter/cinder_opcode.h"
#include "cinderx/Jit/bitvector.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/codegen/environ.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/lir/function.h"

#include <asmjit/asmjit.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <list>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cinderx::jit::codegen {

// Returns a cached trampoline (Windows x64 only) that bridges the Microsoft x64
// sret ABI used by the struct-returning C++ reentry helpers (e.g.
// rt::callWithIncorrectArgcount) to the JIT reentry point's plain-vectorcall
// + RAX:RDX convention.  |fp| selects the variant that captures XMM0:XMM1 for
// functions returning a primitive double.  Aborts if called on other platforms.
void* getStaticReentryTrampoline(bool fp);

class NativeGeneratorFactory;
class NativeGenerator {
 public:
  NativeGenerator(const hir::Function* func, NativeGeneratorFactory& factory);

  ~NativeGenerator();

  std::string getFunctionName() const;

  // Get the buffer containing the compiled machine code.  The start of this
  // buffer is not guaranteed to be a valid entry point.
  //
  // Note: getVectorcallEntry() **must** be called before this is called.
  std::span<const std::byte> getCodeBuffer() const;

  // Get the entry point of the compiled function if it is called via a
  // vectorcall.
  //
  // Note: This is where the function is actually compiled, it is done the first
  // time this method is called.
  void* getVectorcallEntry();

  // Get the entry point of the compiled function if it is called via a Static
  // Python call.
  void* getStaticEntry();

  // Whether the compiled function was emitted with a register (native ABI)
  // entry point.  Valid after getVectorcallEntry() has run.
  bool emittedRegisterEntry() const {
    return hasRegisterEntry();
  }

  // Absolute addresses of JIT-to-JIT call sites emitted in this function.
  // Valid after getVectorcallEntry() has run.
  const std::vector<JitToJitCallSite>& jitToJitCallSites() const {
    return env_.jit_to_jit_call_sites;
  }

  // The far-relink stub for this function's JIT-to-JIT register entry, or
  // nullptr if it has none.  The relink patch branches here.  Valid after
  // getVectorcallEntry() has run.
  void* jitToJitFarRelinkStub() const {
    return jit_to_jit_far_relink_stub_;
  }

  int getCompiledFunctionStackSize() const;
  int getCompiledFunctionSpillStackSize() const;
  const hir::Function* getFunction() const {
    return func_;
  }

  CodeRuntime* codeRuntime() const {
    return env_.code_rt;
  }

  void transferReferences() {
    env_.transferReferences();
  }

  Environ::PendingReferences takePendingReferences() {
    return env_.takePendingReferences();
  }

#ifndef ENABLE_PREFORK_MODEL
  std::unique_ptr<PerCompilationStableStorage> takeStableStorage() {
    return env_.takeStableStorage();
  }
#endif

  std::unique_ptr<ProfileCollector> takeProfileCollector() {
    return env_.takeProfileCollector();
  }

  bool isGen() const {
    return func_->code->co_flags & kCoFlagsAnyGenerator;
  }

#ifdef __ASM_DEBUG
  const char* getPyFunctionName() const;
#endif
 private:
  const hir::Function* func_;
  void* code_start_{nullptr};
  void* vectorcall_entry_{nullptr};
  void* jit_to_jit_far_relink_stub_{nullptr};
  arch::Builder* as_{nullptr};
  CodeHolderMetadata metadata_{CodeSection::kHot};

  size_t compiled_size_{0};
  int spill_stack_size_{-1};
  int inline_stack_size_;

  bool hasStaticEntry() const;
  // Whether this function should be given a register (native ABI) entry point.
  // True for Static Python functions (which always have one) and, when the
  // JIT-to-JIT calling convention is enabled, for ordinary functions a compiled
  // caller could dispatch to directly.
  bool hasRegisterEntry() const;
  // Whether the vectorcall entry must check for a foreign PEP 523 frame
  // evaluator before running the compiled code.
  bool needsFrameEvaluatorCheck() const;
  int calcInlineStackSize(const hir::Function* func);
  void generatePrologueBlocks(lir::BasicBlock* frameSetupBlock);
  void generateCode(asmjit::CodeHolder& code, lir::BasicBlock* frameSetupBlock);
  void generateFunctionEntry();
  void generateFunctionExit();
  struct FrameInfo {
    int header_and_spill_size{};
    PhyRegisterSet saved_regs;
    int arg_buffer_size{};

    int saved_regs_size() const {
#if defined(CINDER_X86_64)
      if constexpr (kOS == OS::kWindows) {
        // On Windows, callee-saved XMM registers need 16 bytes each (movaps),
        // while GP registers need 8 bytes each (push/pop).
        auto gp_count = (saved_regs & ALL_GP_REGISTERS).count();
        auto vecd_count = (saved_regs & ALL_VECD_REGISTERS).count();
        int size = gp_count * kPointerSize + vecd_count * kVecDSize;
        // Ensure stack alignment for XMM stores.
        if (vecd_count > 0 && size % kStackAlign != 0) {
          size += kPointerSize;
        }
        return size;
      }
      return saved_regs.count() * kPointerSize;
#elif defined(CINDER_AARCH64)
      // GP and VecD registers cannot be paired in the same stp/ldp
      // instruction, so each group must be independently rounded up to
      // a pair count.
      auto gp_count = (saved_regs & ALL_GP_REGISTERS).count();
      auto vecd_count = (saved_regs & ALL_VECD_REGISTERS).count();
      return (((gp_count + 1) / 2) + ((vecd_count + 1) / 2)) * kStackAlign;
#else
      CINDER_UNSUPPORTED
      return saved_regs.count() * kPointerSize;
#endif
    }

    int size() const {
      return header_and_spill_size + saved_regs_size() + arg_buffer_size;
    }
  };
  FrameInfo computeFrameInfo();
  void saveCallerRegisters(const FrameInfo& frame_info);

  int maxInlineStackSize();
  void linkDeoptPatchers(const asmjit::CodeHolder& code);
  Py_ssize_t giJITDataOffset();
  void generateStaticEntryPoint(
      asmjit::Label finish_frame_setup,
      asmjit::Label static_jmp_location,
      bool jit_to_jit);

  FRIEND_TEST(LinearScanAllocatorTest, RegAllocation);
  friend class BackendTest;

  void generateAssemblyBody(const asmjit::CodeHolder& code);

  std::unique_ptr<lir::Function> lir_func_;
  Environ env_;
  NativeGeneratorFactory& factory_;
};

// factory class for creating instances of NativeGenerator that reuse the same
// trampolines.
class NativeGeneratorFactory {
 public:
  explicit NativeGeneratorFactory(bool publishable_compiles = false);

  bool publishableCompiles() const {
    return publishable_compiles_;
  }

  std::unique_ptr<NativeGenerator> operator()(const hir::Function* func);

  NativeGeneratorFactory(const NativeGeneratorFactory&) = delete;
  NativeGeneratorFactory& operator=(const NativeGeneratorFactory&) = delete;

  void* deoptTrampoline();
  void* deoptTrampolineGenerators();
  void* failedDeferredCompileTrampoline();

  // Lazily generate and globally publish the JIT-to-JIT link/relink
  // trampolines.  Must be called before lowering any function that may emit a
  // JIT-to-JIT call site.
  void ensureJitToJitTrampolines();

 private:
  bool publishable_compiles_{false};
  std::atomic<void*> deopt_trampoline_{nullptr};
  std::atomic<void*> deopt_trampoline_generators_{nullptr};
  std::atomic<void*> failed_deferred_compile_trampoline_{nullptr};
  void* jit_to_jit_link_trampoline_{nullptr};
  void* jit_to_jit_relink_trampoline_{nullptr};
  std::once_flag jit_to_jit_trampolines_once_;
};

} // namespace cinderx::jit::codegen
