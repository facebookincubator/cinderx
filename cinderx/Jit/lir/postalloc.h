// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Jit/lir/regalloc.h"
#include "cinderx/Jit/lir/rewrite.h"

#include <optional>
#include <utility>

namespace cinderx::jit::lir {

class LastUses {
 public:
  explicit LastUses(std::vector<UseSite> uses = {});
  bool contains(UseSite use) const;
  void transfer(UseSite source, UseSite dest);
  void swapInputs(uint32_t instruction, uint32_t first, uint32_t second);

 private:
  std::vector<UseSite> uses_;
};

// Rewrites after register allocation
class PostRegAllocRewrite : public Rewrite {
 public:
  PostRegAllocRewrite(
      Function* func,
      codegen::Environ* env,
      std::vector<UseSite> last_uses = {})
      : Rewrite(func, env), last_uses_(std::move(last_uses)) {
    registerRewrites();
  }

  void run();

 private:
  LastUses last_uses_;
  void registerRewrites();

  void transferLastUse(
      Instruction* source,
      uint32_t source_input,
      Instruction* dest,
      uint32_t dest_input);
  void moveInput(Instruction* dest, Instruction* source, uint32_t input);
  int rewriteRegularFunction(
      instr_iter_t instr_iter,
      int base_offset,
      std::optional<size_t> first_variadic_input = std::nullopt);
  int rewriteCVarArgCall(instr_iter_t instr_iter, int base_offset);
  RewriteResult rewriteCallInstrs(instr_iter_t instr_iter);
  RewriteResult rewriteBinaryOpInstrs(instr_iter_t instr_iter);
  RewriteResult optimizeMoveSequence(BasicBlock* basicblock);

#if defined(CINDER_X86_64)
  RewriteResult rewriteDivide(instr_iter_t instr_iter);
#endif
};

#if defined(CINDER_AARCH64)

// Peephole rewrites run once the instruction stream is otherwise final.
void runPostRegAllocPeephole(
    Function* func,
    codegen::FrameBaseConfig frame_base = {});

#endif

} // namespace cinderx::jit::lir
