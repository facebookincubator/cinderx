// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/code_runtime.h"

#include "cinderx/Common/util.h"
#include "cinderx/Jit/threaded_compile.h"

namespace cinderx::jit {

int CodeRuntime::References::traverse(visitproc visit, void* arg) const {
  for (const auto& ref : objects) {
    Py_VISIT(ref.get());
  }
  Py_VISIT(reifier.get());
  return 0;
}

GenYieldPoint::GenYieldPoint(std::size_t deopt_idx, ptrdiff_t yield_from_offset)
    : deopt_idx_{deopt_idx}, yield_from_offset_{yield_from_offset} {}

void GenYieldPoint::setResumeTarget(uintptr_t resume_target) {
  resume_target_ = resume_target;
}

uintptr_t GenYieldPoint::resumeTarget() const {
  return resume_target_;
}

std::size_t GenYieldPoint::deoptIdx() const {
  return deopt_idx_;
}

bool GenYieldPoint::isYieldFrom() const {
  return yield_from_offset_ != kInvalidYieldFromOffset;
}

ptrdiff_t GenYieldPoint::yieldFromOffset() const {
  return yield_from_offset_;
}

bool CodeRuntime::isGen() const {
  return code()->co_flags & kCoFlagsAnyGenerator;
}

BorrowedRef<PyCodeObject> CodeRuntime::code() const {
  return code_;
}

BorrowedRef<PyDictObject> CodeRuntime::builtins() const {
  return builtins_;
}

BorrowedRef<PyDictObject> CodeRuntime::globals() const {
  return globals_;
}

CodeRuntime::CodeRuntime(BorrowedRef<PyFunctionObject> func)
    : CodeRuntime{
          BorrowedRef<PyCodeObject>{func->func_code},
          func->func_builtins,
          func->func_globals} {}

CodeRuntime::CodeRuntime(
    BorrowedRef<PyCodeObject> code,
    BorrowedRef<PyDictObject> builtins,
    BorrowedRef<PyDictObject> globals)
    : code_{code}, builtins_{builtins}, globals_{globals} {}

void CodeRuntime::addReference(BorrowedRef<> obj) {
  JIT_DCHECK(
      ThreadedCompileContext::canAccessSharedData(), "lock should be held");
  if (!_Py_IsImmortal(obj)) {
    references_.emplace(Ref<>::create(obj));
  }
}

void CodeRuntime::transferReferences(std::unordered_set<Ref<>>&& refs) {
  JIT_DCHECK(
      ThreadedCompileContext::canAccessSharedData(), "lock should be held");
  references_.merge(std::move(refs));
}

CodeRuntime::References CodeRuntime::releaseReferences() {
  // Transfer ownership without decrefing. The caller decides when it is safe
  // to destroy the returned references.
  JIT_DCHECK(
      ThreadedCompileContext::canAccessSharedData(), "lock should be held");

  References refs;
  refs.objects = std::move(references_);
#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
  refs.reifier = std::move(reifier_);
#endif
  is_cleared_ = true;
  return refs;
}

GenYieldPoint* CodeRuntime::addGenYieldPoint(GenYieldPoint&& gen_yield_point) {
  gen_yield_points_.emplace_back(std::move(gen_yield_point));
  return &gen_yield_points_.back();
}

void CodeRuntime::setDeoptMetadatas(
    std::vector<DeoptMetadata>&& deopt_metadatas) {
  deopt_metadatas_.initialize(deopt_metadatas.size());
  for (std::size_t i = 0; i < deopt_metadatas.size(); ++i) {
    deopt_metadatas_[i] = std::move(deopt_metadatas[i]);
  }
}

DeoptMetadata& CodeRuntime::getDeoptMetadata(std::size_t id) {
  return deopt_metadatas_[id];
}

const DeoptMetadata& CodeRuntime::getDeoptMetadata(std::size_t id) const {
  return deopt_metadatas_[id];
}

const FrozenList<DeoptMetadata>& CodeRuntime::deoptMetadatas() const {
  return deopt_metadatas_;
}

int CodeRuntime::frameSize() const {
  return frame_size_;
}

void CodeRuntime::setFrameSize(int16_t size) {
  frame_size_ = size;
}

hir::ValueKind CodeRuntime::returnKind() const {
  return return_kind_;
}

void CodeRuntime::setReturnKind(hir::ValueKind kind) {
  return_kind_ = kind;
}

FrameMode CodeRuntime::frameMode() const {
  return frame_mode_;
}

void CodeRuntime::setFrameMode(FrameMode mode) {
  frame_mode_ = mode;
}

uint32_t CodeRuntime::spillSize() const {
  return spill_size_;
}

void CodeRuntime::setSpillSize(uint32_t size) {
  spill_size_ = size;
}

GenResumeFunc CodeRuntime::genResumeEntry() const {
  return gen_resume_entry_;
}

void CodeRuntime::setGenResumeEntry(GenResumeFunc resume_entry) {
  gen_resume_entry_ = resume_entry;
}

DebugInfo* CodeRuntime::debugInfo() {
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  return &debug_info_;
#else
  return nullptr;
#endif
}

void** CodeRuntime::allocateTypeCheckJumpTable(size_t num_entries) {
  type_check_jump_table_ = std::make_unique<void*[]>(num_entries);
  return type_check_jump_table_.get();
}

bool CodeRuntime::isCleared() const {
  return is_cleared_;
}

int CodeRuntime::traverse(visitproc visit, void* arg) {
  // Only traverse objects that this CodeRuntime owns strong references to.
  // The references_ set holds strong references.
  // code_, builtins_, globals_ are BorrowedRef pointing to the same objects
  // already in references_ - don't double-count.
  for (const auto& ref : references_) {
    Py_VISIT(ref.get());
  }
  if (auto ref = reifier()) {
    Py_VISIT(ref.get());
  }

  return 0;
}

std::optional<uintptr_t> CodeRuntime::getCallsiteDeoptExit(
    uintptr_t return_addr) const {
  auto it = callsite_deopt_exits_.find(return_addr);
  if (it != callsite_deopt_exits_.end()) {
    return it->second;
  }
  return std::nullopt;
}

void CodeRuntime::addCallsiteDeoptExit(
    uintptr_t return_addr,
    uintptr_t deopt_exit_addr) {
  auto [it, inserted] =
      callsite_deopt_exits_.emplace(return_addr, deopt_exit_addr);
  if (!inserted) {
    it->second = deopt_exit_addr;
  }
}

void CodeRuntime::setReifier([[maybe_unused]] Ref<>&& reifier) {
#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
  reifier_ = std::move(reifier);
#endif
}

BorrowedRef<> CodeRuntime::reifier() {
#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
  return reifier_;
#else
  return nullptr;
#endif
}

void CodeRuntime::setCompilationData(BorrowedRef<CompiledFunctionData> data) {
  JIT_DCHECK(compilation_data_ == nullptr, "Compilation data is immutable");
  compilation_data_ = data;
}

BorrowedRef<CompiledFunctionData> CodeRuntime::compilationData() const {
  return compilation_data_;
}

} // namespace cinderx::jit
