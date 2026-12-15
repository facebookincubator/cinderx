// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/containers.h"
#include "cinderx/Common/frozen_list.h"
#include "cinderx/Jit/bytecode.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/hir/hir.h"

#include <fmt/format.h>
#include <fmt/ostream.h>
#include <fmt/ranges.h>

#include <cstdint>
#include <optional>
#include <unordered_set>

namespace cinderx::jit {

// Return the ValueKind to use for a value with the given Type.
hir::ValueKind deoptValueKind(hir::Type type);

// Filters HIR live registers down to the values needed to recreate the
// interpreter frame, release owned references, or report a guilty value.
class DeoptLiveRegFilter {
 public:
  explicit DeoptLiveRegFilter(const hir::DeoptBase& instr);

  bool isUsed(const hir::RegState& reg_state) const;

 private:
  const hir::DeoptBase& instr_;
  std::unordered_set<hir::Register*> frame_state_regs_;
};

// LiveValue contains metadata about a live value at a specific point in a
// JIT-compiled function.
struct LiveValue {
  jit::codegen::PhyLocation location;
  jit::hir::RefKind ref_kind;
  jit::hir::ValueKind value_kind;

  // The LOAD_METHOD opcode leaves the stack in one of two forms depending
  // on the type of the receiver and the result of the method lookup:
  //
  // <method>              NULL
  // <receiver>     or     <bound method or something else>
  //
  // Unfortunately, our HIR does not yet have support for multiple outputs,
  // so we leave the abstract stack in the following form and rely on backend
  // optimizations to avoid constructing bound method objects.
  //
  // <receiver>
  // <callable>
  //
  // During deoptimization we need to translate this stack layout into the
  // form expected by the interpreter. To do so, we tag the `LiveValue` for
  // the stack slot that contains `<callable>` with this field.
  enum class Source : char {
    kLoadMethod,
    kUnknown,
  };
  static const char* sourceName(Source source) {
    switch (source) {
      case Source::kLoadMethod:
        return "LoadMethod";
      case Source::kUnknown:
        return "Unknown";
    }
    JIT_ABORT("Unknown source");
  }
  Source source;

  bool isLoadMethodResult() const {
    return source == Source::kLoadMethod;
  }

  std::string toString() const {
    return fmt::format(
        "{}:{}:{}:{}",
        location.toString(),
        ref_kind,
        value_kind,
        sourceName(source));
  }
};

#define DEOPT_REASONS(X)                                                \
  X(GuardFailure)                                                       \
  X(YieldFrom)                                                          \
  X(Raise)                                                              \
  X(RaiseUnhandled)                                                     \
  X(RaiseStatic)                                                        \
  X(UnhandledException)                                                 \
  X(UnhandledUnboundLocal)                                              \
  X(UnhandledUnboundFreevar)                                            \
  X(UnhandledNullField)                                                 \
  /* TODO(T262710971): Add a dedicated Instrumentation deopt reason. */ \
  X(PeriodicTaskFailure)

enum class DeoptReason : char {
#define REASON(name) k##name,
  DEOPT_REASONS(REASON)
#undef REASON
};

const char* deoptReasonName(DeoptReason reason);

// Deopt metadata that is specific to a particular frame whose code may have
// been inlined.
struct DeoptFrameMetadata {
  // Locals + cellvars + freevars. This contains an index into live_values or
  // -1 to indicate that a variable is dead. This is somewhat oddly named in
  // order to maintain the correspondence with the `f_localsplus` field on
  // `PyFrameObject`.
  FrozenList<int> localsplus;

  // Index into live_values for each entry in the operand stack.
  FrozenList<int> stack;

  // The function this frame executes, if it is fixed at compile time (see
  // hir::FrameState::func). Kept alive by the compiled code's references.
  BorrowedRef<PyFunctionObject> func;

  // Code object associated with the JIT-compiled inlined function from which
  // this was generated.
  PyCodeObject* code() const {
    return reinterpret_cast<PyCodeObject*>(tagged_code_ & ~kTagMask);
  }
  void setCode(PyCodeObject* code) {
    uintptr_t bits = reinterpret_cast<uintptr_t>(code);
    JIT_THROW_IF(
        (bits & kTagMask) != 0,
        "Code object {:#x} is not suitably aligned for tagging",
        bits);
    tagged_code_ = (tagged_code_ & kTagMask) | bits;
  }

  // Whether this frame is lazy: codegen left it uninitialized because it can
  // deopt but never runs arbitrary code.
  // Reification must fully materialize it (via a fresh heap frame) instead
  // of converting the stack frame in place.
  bool lazyFrame() const {
    return (tagged_code_ & kLazyFrame) != 0;
  }
  void setLazyFrame(bool lazy_frame) {
    if (lazy_frame) {
      tagged_code_ |= kLazyFrame;
    } else {
      tagged_code_ &= ~kLazyFrame;
    }
  }

  // Bytecode index of the instruction that triggered the deopt.
  BCIndex causeInstrIdx() const {
    return cause_instr_idx_;
  }
  void setCauseInstrIdx(BCIndex idx) {
    cause_instr_idx_ = idx;
  }

  // Bytecode index of the instruction after the one that caused the deopt.
  BCIndex nextInstrIdx() const {
    return next_instr_idx_;
  }
  void setNextInstrIdx(BCIndex idx) {
    next_instr_idx_ = idx;
  }

  // Jump target of the causing instruction if it is a SEND.  Reads the live
  // bytecode, so the GIL must be held.
  std::optional<BCIndex> sendJumpTarget() const;

  // Whether the causing instruction is a bare `raise`.  Reads the live
  // bytecode, so the GIL must be held.
  bool causeIsBareRaise() const;

  // The profile cause for this frame, if its guard was emitted
  // from a profile. If the guard deopts, the profile entry that produced it
  // is stale and dropped.
  std::optional<BCIndex> profile_cause() const {
    if ((tagged_code_ & kHasProfileCause) == 0) {
      return std::nullopt;
    }
    return profile_cause_idx_;
  }
  void set_profile_cause(BCIndex cause) {
    tagged_code_ |= kHasProfileCause;
    profile_cause_idx_ = cause;
  }

 private:
  // Tag bits stolen from the code pointer, whose alignment leaves the low 2
  // bits clear. cause_instr_idx_ and profile_cause_idx_ are adjacent 4-byte
  // indices trailing tagged_code_ so they pack without padding.
  static constexpr uintptr_t kHasProfileCause = 1;
  static constexpr uintptr_t kLazyFrame = 2;
  static constexpr uintptr_t kTagMask = kHasProfileCause | kLazyFrame;

  uintptr_t tagged_code_{0};
  BCIndex cause_instr_idx_{0};
  BCIndex next_instr_idx_{0};
  BCIndex profile_cause_idx_{0};
};

// DeoptMetadata captures all the information necessary to reconstruct a
// PyFrameObject when deoptimization occurs.
struct DeoptMetadata {
  // The name of the unbound local or attribute, if we are deopting
  // because of an undefined value. Also reused to hold the name that
  // follows a description kind for which hir::deoptDescrHasName() is
  // true, or the type or object a GuardType or GuardIs expected. The
  // uses never coincide: both are only set on guard instructions, whose
  // deopt reason never reads this field as an error name.
  BorrowedRef<> eh_name;

  // All live values
  FrozenList<LiveValue> live_values;

  // Stack of inlined frame metadata unwound from the deopting instruction.
  FrozenList<DeoptFrameMetadata> frame_meta;

  // If not -1, index into live_values for a context-dependent value that is
  // relevant to this deopt event.
  int guilty_value{-1};

  // An identifier that can be used to map back to the guard from which
  // this was generated.
  int nonce{-1};

  // Why we are de-opting
  DeoptReason reason{DeoptReason::kUnhandledException};

  // The kind of human-readable description of why this deopt happened.
  // A char-sized enum packed next to `reason`, replacing the
  // interned-string pointer previously stored here, so this struct is
  // a full word smaller. Every deopt-capable instruction carries one:
  // either a constant-string kind set with setDescr(), or the kOpcode*
  // kind for its opcode. kNone only occurs for default-constructed
  // metadata, which describes no instruction.
  hir::DeoptDescr descr{hir::DeoptDescr::kNone};

  // The formatted description: the constant string for `descr`, followed
  // by `eh_name` when the description kind takes a name, or the opcode
  // name for kOpcode* kinds. Empty when `descr` is kNone.
  std::string descrString() const;

  BorrowedRef<PyCodeObject> code() const {
    return innermostFrame().code();
  }

  // If part of an inlined function, the depth into the call stack that this
  // code *would* be (1, 2, 3, ...). If not inlined, 0.
  size_t inline_depth() const {
    return frame_meta.size() - 1;
  }

  // When deopting from a stack of inlined functions, the innermost frame is
  // where the deopting condition actually occurred. When reifying frames for
  // the inlined callers, these will not be "deopting" but resuming execution
  // in the interpreter in future.
  const DeoptFrameMetadata& innermostFrame() const {
    return frame_meta[inline_depth()];
  }

  const DeoptFrameMetadata& outermostFrame() const {
    return frame_meta[0];
  }

  const LiveValue& getStackValue(int i, const DeoptFrameMetadata& frame) const {
    return live_values[frame.stack[i]];
  }

  // Returns nullptr if local `i` is dead
  const LiveValue* getLocalValue(int i, const DeoptFrameMetadata& frame) const {
    int v = frame.localsplus[i];
    if (v == -1) {
      return nullptr;
    }
    return &live_values[v];
  }

  // Returns nullptr if there is no guilty value.
  const LiveValue* getGuiltyValue() const {
    if (guilty_value == -1) {
      return nullptr;
    }
    return &live_values[guilty_value];
  }

  std::string toString() const {
    std::vector<std::string> live_value_strings;
    for (const LiveValue& lv : live_values) {
      live_value_strings.push_back(lv.toString());
    }
    return fmt::format(
        "DeoptMetadata {{ reason={}, descr={}, inline_depth={}, "
        "live_values=<{}> }}",
        deoptReasonName(reason),
        descrString(),
        inline_depth(),
        fmt::join(live_value_strings, ", "));
  }

  // Construct a `DeoptMetadata` instance from the information in `instr`.
  static DeoptMetadata fromInstr(const jit::hir::DeoptBase& instr);
  static DeoptMetadata fromInstr(const jit::hir::LiveValuesBase& instr);
};

// A simple interface for reading the contents of registers + memory.
//
// One instance should cover a whole deopt: reading a primitive live value has
// to box it, and the cache below is what keeps every frame-state slot backed
// by that value pointing at a single object.
class MemoryView {
 public:
  explicit MemoryView(const uint64_t* regs);
  MemoryView(const uint64_t* regs, uintptr_t spill_base);

  BorrowedRef<> readBorrowed(const LiveValue& value) const;
  Ref<> readOwned(const LiveValue& value) const;
  uint64_t readRaw(const LiveValue& value) const;
  uint64_t readRegister(codegen::PhyLocation reg) const;

 private:
  const uint64_t* regs_;
  uintptr_t spill_base_;

  // Objects materialized for primitive live values, keyed by the value they
  // came from.  Holds a reference for as long as this view is alive.
  mutable UnorderedMap<const LiveValue*, Ref<>> boxed_primitives_;
};

// Update `frame` so that execution can resume in the interpreter.
//
// `deopt_idx` is the index of `meta` in the Runtime's list of
// DeoptMetadatas. It may be size_t(-1) to indicate that `meta` is transient
// and not in Runtime's list.
//
// Reifying several frames of one deopt must share a single `mem`, so that a
// live value referenced by more than one frame yields the same object.
//
// After this function is called, ownership of all references specified by
// deopt_meta have been transferred to `frame`.
//
// We expect `frame` to already have `globals`, `code`, and `builtins`
// initialized.
//
// May return a reference to an object that is relevant to the deopt event. The
// meaning of this object depends on meta.reason.
void reifyFrame(
    _PyInterpreterFrame* frame,
    const DeoptMetadata& meta,
    const DeoptFrameMetadata& frame_meta,
    const MemoryView& mem,
    bool is_instrumentation_deopt = false);

// Like reifyFrame(), but for a suspended generator. Takes a single base
// pointer for spill data rather than a full set of registers.
void reifyGeneratorFrame(
    _PyInterpreterFrame* frame,
    const DeoptMetadata& meta,
    const DeoptFrameMetadata& frame_meta,
    const void* base);

// Release any owned references in the given set of registers or spill data.
void releaseRefs(const DeoptMetadata& meta, const MemoryView& mem);
void releaseRefs(const DeoptMetadata& meta, const void* base);

// Release owned object references from a suspended generator that will never
// resume. Unlike releaseRefs(), primitive values do not need to be boxed when
// the frame is being discarded.
void releaseGeneratorOwnedRefs(const DeoptMetadata& meta, const void* base);

// Call once per deopt.
Ref<> profileDeopt(const DeoptMetadata& meta, const MemoryView& mem);

void visitLiveDeferredRefs(
    const DeoptMetadata& meta,
    uintptr_t frame_base,
    gcvisitobjects_t visit);

} // namespace cinderx::jit
