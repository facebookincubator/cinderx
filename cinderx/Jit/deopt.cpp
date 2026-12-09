// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/deopt.h"

// clang-tidy off
#include "cinderx/UpstreamBorrow/borrowed.h"
// clang-tidy on

#include "internal/pycore_ceval.h"

#include "cinderx/Common/code.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/type.h"
#include "cinderx/Common/util.h"
#include "cinderx/Jit/bytecode.h"
#include "cinderx/Jit/bytecode_offsets.h"
#include "cinderx/Jit/hir/printer.h"

#ifdef ENABLE_USDT
#include <usdt/usdt.h>
#else
#define USDT(...)
#endif

#include <bit>
#include <optional>

namespace cinderx::jit {

namespace {

// Materialize an object for a primitive live value holding the raw bits `raw`.
// Boxing is what makes primitives need the identity cache in
// MemoryView::readOwned; kObject is handled separately by its caller.
Ref<> boxPrimitive(hir::ValueKind kind, uint64_t raw) {
  switch (kind) {
    case hir::ValueKind::kSigned:
      return Ref<>::steal(
          PyLong_FromSsize_t(std::bit_cast<Py_ssize_t, uint64_t>(raw)));
    case hir::ValueKind::kUnsigned:
      return Ref<>::steal(PyLong_FromSize_t(raw));
    case hir::ValueKind::kDouble:
      return Ref<>::steal(
          PyFloat_FromDouble(std::bit_cast<double, uint64_t>(raw)));
    case hir::ValueKind::kBool:
      return Ref<>::create(raw ? Py_True : Py_False);
    default:
      break;
  }
  JIT_THROW(
      "Unexpected ValueKind {} in primitive boxing", static_cast<int>(kind));
}

std::unordered_set<hir::Register*> collectFrameStateRegs(hir::FrameState* fs) {
  std::unordered_set<hir::Register*> regs;
  for (; fs != nullptr; fs = fs->parent) {
    for (hir::Register* local : fs->localsplus) {
      if (local != nullptr) {
        regs.insert(local);
      }
    }
    for (hir::Register* stack : fs->stack) {
      if (stack != nullptr) {
        regs.insert(stack);
      }
    }
  }
  return regs;
}

// The value whose type explains why a type or identity guard failed.  Used as
// the guilty value when the instruction doesn't set one explicitly.
hir::Register* guardedReg(const hir::DeoptBase& instr) {
  if (instr.isGuardType() || instr.isGuardIs()) {
    return instr.getOperand(0);
  }
  return nullptr;
}

// What a type or identity guard expects: the target type of a GuardType or the
// target object of a GuardIs.  The LIR generator keeps both alive for the
// lifetime of the compiled code.
BorrowedRef<> guardExpectation(const hir::DeoptBase& instr) {
  if (instr.isGuardIs()) {
    return instr.as<hir::GuardIs>().target();
  }
  if (instr.isGuardType()) {
    BorrowedRef<PyTypeObject> type =
        instr.as<hir::GuardType>().target().uniquePyType();
    return type != nullptr ? BorrowedRef<>{type.getObj()} : nullptr;
  }
  return nullptr;
}

// Name a type like the guilty types in deopt stats do.  Reading the module name
// needs the GIL, so fall back to the bare name without it.
std::string guardTypeName(BorrowedRef<PyTypeObject> type) {
  return PyGILState_Check() ? typeFullname(type) : type->tp_name;
}

std::string describeGuardExpectation(
    hir::DeoptDescr descr,
    BorrowedRef<> expected) {
  if (descr == hir::DeoptDescr::kOpcodeGuardType) {
    return guardTypeName(BorrowedRef<PyTypeObject>{expected});
  }
  if (expected == Py_None) {
    return "None";
  }
  if (expected == Py_True) {
    return "True";
  }
  if (expected == Py_False) {
    return "False";
  }
  if (PyType_Check(expected)) {
    return fmt::format(
        "type {}", guardTypeName(BorrowedRef<PyTypeObject>{expected}));
  }
  if (PyLong_CheckExact(expected)) {
    int overflow = 0;
    long long value = PyLong_AsLongLongAndOverflow(expected, &overflow);
    if (overflow == 0) {
      return fmt::format("int {}", value);
    }
  }
  return fmt::format("{} instance", guardTypeName(Py_TYPE(expected)));
}

void reifyLocalsplus(
    _PyInterpreterFrame* frame,
    const DeoptMetadata& meta,
    const DeoptFrameMetadata& frame_meta,
    const MemoryView& mem) {
  Ci_STACK_TYPE* localsplus = &frame->localsplus[0];

  BorrowedRef<PyCodeObject> code = frameCode(frame);
  int free_offset = numLocalsplus(code) - numFreevars(code);
  // By the time a frame is reified its local slots are either NULL or hold
  // references stored by MaterializeFrameLocals, which must be released.
  for (std::size_t i = 0; i < free_offset && i < frame_meta.localsplus.size();
       i++) {
    const LiveValue* value = meta.getLocalValue(i, frame_meta);
    if (value == nullptr) {
      // Value is dead
      Ci_STACK_CLEAR(*localsplus);
    } else {
      PyObject* obj = mem.readOwned(*value).release();
      Ci_STACK_CLEAR(*localsplus);
      *localsplus = Ci_STACK_STEAL(obj);
    }
    localsplus++;
  }

  // Free variables are initialized
  for (std::size_t i = free_offset; i < frame_meta.localsplus.size(); i++) {
    const LiveValue* value = meta.getLocalValue(i, frame_meta);
    if (value == nullptr) {
      Ci_STACK_CLEAR(*localsplus);
    } else {
      PyObject* obj = mem.readOwned(*value).release();
      Ci_STACK_XSETREF(*localsplus, obj);
    }
    localsplus++;
  }
}

void reifyStack(
    _PyInterpreterFrame* frame,
    const DeoptMetadata& meta,
    const DeoptFrameMetadata& frame_meta,
    const MemoryView& mem) {
#if PY_VERSION_HEX >= 0x030E0000
  frame->stackpointer =
      &frame->localsplus
           [_PyFrame_GetCode(frame)->co_nlocalsplus + frame_meta.stack.size()];
  _PyStackRef* stack_top = frame->stackpointer - 1;
#else
  frame->stacktop =
      _PyFrame_GetCode(frame)->co_nlocalsplus + frame_meta.stack.size();
  PyObject** stack_top = &frame->localsplus[frame->stacktop - 1];
#endif
  for (int i = frame_meta.stack.size() - 1; i >= 0; i--) {
    const auto& value = meta.getStackValue(i, frame_meta);
    Ref<> obj = mem.readOwned(value);

    // When we are deoptimizing a JIT-compiled function that contains an
    // optimizable LoadMethod, we need to be able to know whether or not the
    // LoadMethod returned a bound method object in order to properly
    // reconstruct the stack for the interpreter. We use Py_None as the
    // LoadMethodResult to indicate that it was a non-method like object, which
    // we need to replace with nullptr to match the interpreter semantics.
    if (value.isLoadMethodResult() && obj == Py_None) {
      *stack_top = Ci_STACK_NULL;
    } else {
      *stack_top = Ci_STACK_STEAL(obj.release());
    }
    stack_top--;
  }
}

// Jump target of the frame's causing instruction if it is `target_opcode`.
std::optional<BCIndex> jumpTarget(
    const DeoptFrameMetadata& frame,
    int target_opcode) {
  // The code may have been instrumented since it was compiled, which
  // BytecodeInstruction can't decode, so walk the monitoring tables directly.
  PyCodeObject* code = frame.code();
  int idx = frame.causeInstrIdx().value();
  int oparg = 0;
  int opcode;
  while ((opcode = unspecialize(uninstrument(code, idx))) == EXTENDED_ARG) {
    oparg = (oparg << 8) | _Py_OPARG(codeUnit(code)[idx++]);
  }
  if (opcode != target_opcode) {
    return std::nullopt;
  }
  oparg = (oparg << 8) | _Py_OPARG(codeUnit(code)[idx]);
  return frame.nextInstrIdx() + oparg;
}

// For an instrumentation deopt the innermost frame's call has already returned,
// leaving its results in the return registers.  A Send whose sub-iterator
// returned rather than yielded has to continue at SEND's jump target, as the
// interpreter would; resuming at the next instruction would yield the return
// value to our caller instead.
std::optional<BCIndex> completedSendTarget(
    const DeoptFrameMetadata& frame,
    const MemoryView& mem) {
  if (mem.readRegister(codegen::arch::reg_general_return_loc) == 0 ||
      mem.readRegister(codegen::arch::reg_general_auxilary_return_loc) == 0) {
    return std::nullopt;
  }
  return frame.sendJumpTarget();
}

// Likewise a FOR_ITER whose iterator ran out returns rt::iterDoneSentinel, the
// one object without a type.  The interpreter then jumps past the END_FOR at
// FOR_ITER's jump target.
std::optional<BCIndex> exhaustedForIterTarget(
    const DeoptFrameMetadata& frame,
    const MemoryView& mem) {
  std::optional<BCIndex> target = jumpTarget(frame, FOR_ITER);
  if (!target.has_value()) {
    return std::nullopt;
  }
  auto result = reinterpret_cast<PyObject*>(
      mem.readRegister(codegen::arch::reg_general_return_loc));
  if (result == nullptr || Py_TYPE(result) != nullptr) {
    return std::nullopt;
  }
  return *target + 1;
}

// This function handles all computation of the index to resume at for a given
// deopt.
//
// The first thing is it considers is whether the deopt is a guard failure or
// due to an exception being raised as part of the execution. Guard failures
// mean the JITed opcode has failed and needs to be re-run in the interpreter,
// exceptions mean the opcode has succeeded but there has been an exceptional
// condition so we want to resume the *next* opcode in the interpreter.
//
// The second thing it handles is forced deopt. If we're forcing a deopt due
// to no actual guard failure or exception, then we want to resume at the
// instruction we're currently stopped on.
BCIndex getDeoptResumeIndex(
    const DeoptMetadata& meta,
    const DeoptFrameMetadata& frame,
    bool forced_deopt,
    const MemoryView& mem,
    bool is_instrumentation_deopt = false) {
  // We only need to consider guards as the deopt cause in the inner-most
  // inlined location. If we are reifying the conceptual frames for an inlined
  // function's callers then these will be resumed by the interpreter in
  // future and will never be a JIT guard failure.
  bool is_innermost = &frame == &meta.innermostFrame();

#if PY_VERSION_HEX >= 0x030E0000
  if (is_innermost && meta.reason == DeoptReason::kPeriodicTaskFailure &&
      PyErr_Occurred()) {
    // Periodic tasks run before the snapshot's bytecode. The interpreter's
    // exception lookup uses the code unit before its resume pointer.
    return frame.causeInstrIdx() + 1;
  }
#endif

  // For instrumentation deopts: kPeriodicTaskFailure means the bytecode
  // hasn't completed (RunPeriodicTasks) — re-execute.  Otherwise a successful
  // C call advances past the bytecode, and a failed one is handled like any
  // other raise below.
  if (is_instrumentation_deopt && is_innermost) {
    if (meta.reason == DeoptReason::kPeriodicTaskFailure) {
      return frame.causeInstrIdx();
    }
    if (!PyErr_Occurred()) {
      if (auto target = completedSendTarget(frame, mem)) {
        return *target;
      }
      return exhaustedForIterTarget(frame, mem).value_or(frame.nextInstrIdx());
    }
  }

  if ((is_innermost &&
       (meta.reason == DeoptReason::kGuardFailure ||
        meta.reason == DeoptReason::kRaise ||
        meta.reason == DeoptReason::kRaiseUnhandled)) ||
      forced_deopt) {
    return frame.causeInstrIdx();
  }

#if PY_VERSION_HEX >= 0x030E0000
  if (PyErr_Occurred() && is_innermost) {
    // On 3.14+ the traceback is going to be generated based on instr_ptr
    // and then we'll dispatch to the error handler. We're never going to
    // execute the instruction but we need the instr_ptr to point at the
    // faulting instruction for stack traces to show up correctly.
    return frame.nextInstrIdx() - 1;
  }
#endif
  return frame.nextInstrIdx();
}

void reifyFrameImpl(
    _PyInterpreterFrame* frame,
    const DeoptMetadata& meta,
    const DeoptFrameMetadata& frame_meta,
    bool forced_deopt,
    const MemoryView& mem,
    bool is_instrumentation_deopt = false) {
  // Note frame->prev_instr doesn't point to the previous instruction, it
  // actually points to the memory location sizeof(Py_CODEUNIT) bytes before
  // the next instruction to execute. This means it might point to inline-
  // cache data or a negative location.
  //
  // For instrumentation deopts, getDeoptResumeIndex re-executes for
  // kPeriodicTaskFailure and advances past calls that didn't raise.
  int prev_idx =
      (getDeoptResumeIndex(
           meta, frame_meta, forced_deopt, mem, is_instrumentation_deopt) -
       1)
          .value();

#if PY_VERSION_HEX >= 0x030E0000
#ifdef Py_GIL_DISABLED
  PyThreadState* tstate = _PyThreadState_GET();
  frame->instr_ptr =
      _PyEval_GetExecutableCode(tstate, _PyFrame_GetCode(frame)) + prev_idx + 1;
  frame->tlbc_index = CiTstatePost(tstate)->tlbc_index;
#else
  frame->instr_ptr = _PyCode_CODE(_PyFrame_GetCode(frame)) + prev_idx + 1;
#endif
#else
  frame->prev_instr = _PyCode_CODE(_PyFrame_GetCode(frame)) + prev_idx;
#endif

  reifyLocalsplus(frame, meta, frame_meta, mem);
  reifyStack(frame, meta, frame_meta, mem);
}

DeoptReason getDeoptReason(const jit::hir::DeoptBase& instr) {
  switch (instr.opcode()) {
    case jit::hir::Opcode::kCheckVar: {
      return DeoptReason::kUnhandledUnboundLocal;
    }
    case jit::hir::Opcode::kCheckFreevar: {
      return DeoptReason::kUnhandledUnboundFreevar;
    }
    case jit::hir::Opcode::kCheckField: {
      return DeoptReason::kUnhandledNullField;
    }
    case jit::hir::Opcode::kDeopt:
    case jit::hir::Opcode::kDeoptPatchpoint:
    case jit::hir::Opcode::kGuard:
    case jit::hir::Opcode::kGuardIs:
    case jit::hir::Opcode::kGuardType:
    case jit::hir::Opcode::kLoadSplitDictItem: {
      return DeoptReason::kGuardFailure;
    }
    case jit::hir::Opcode::kRaise: {
      return DeoptReason::kRaise;
    }
    case jit::hir::Opcode::kRaiseUnhandled: {
      return DeoptReason::kRaiseUnhandled;
    }
    case jit::hir::Opcode::kRaiseStatic: {
      return DeoptReason::kRaiseStatic;
    }
    case jit::hir::Opcode::kRunPeriodicTasks: {
      return DeoptReason::kPeriodicTaskFailure;
    }
    default: {
      return DeoptReason::kUnhandledException;
    }
  }
}

} // namespace

DeoptLiveRegFilter::DeoptLiveRegFilter(const hir::DeoptBase& instr)
    : instr_(instr),
      frame_state_regs_(collectFrameStateRegs(instr.frameState())) {}

bool DeoptLiveRegFilter::isUsed(const hir::RegState& reg_state) const {
  if (reg_state.ref_kind == hir::RefKind::kOwned) {
    return true;
  }

  hir::Register* reg = reg_state.reg;
  if (instr_.guiltyReg() == reg || guardedReg(instr_) == reg) {
    return true;
  }

  return frame_state_regs_.contains(reg);
}

hir::ValueKind deoptValueKind(hir::Type type) {
  if (type <= jit::hir::TCBool) {
    return jit::hir::ValueKind::kBool;
  }

  if (type <= jit::hir::TCDouble) {
    return jit::hir::ValueKind::kDouble;
  }

  // The type predicates here are gross and indicate a deeper problem with how
  // we're using Types earlier in the pipeline: we use `LoadNull` to
  // zero-initialize locals with primitive types (currently done in SSAify). It
  // works fine at runtime and a proper fix likely involves reworking HIR's
  // support for constant values, so we paper over the issue here for the
  // moment.
  if (type.couldBe(jit::hir::TCUnsigned | jit::hir::TCSigned)) {
    if (type <= (jit::hir::TCUnsigned | jit::hir::TNullptr)) {
      return jit::hir::ValueKind::kUnsigned;
    }
    if (type <= (jit::hir::TCSigned | jit::hir::TNullptr)) {
      return jit::hir::ValueKind::kSigned;
    }
  } else if (type.couldBe(jit::hir::TCDouble)) {
    return jit::hir::ValueKind::kDouble;
  }

  JIT_CHECK(
      type <= jit::hir::TOptObject, "Unexpected type {} in deopt value", type);
  return jit::hir::ValueKind::kObject;
}

const char* deoptReasonName(DeoptReason reason) {
  switch (reason) {
#define REASON(name)         \
  case DeoptReason::k##name: \
    return #name;
    DEOPT_REASONS(REASON)
#undef REASON
  }
  JIT_ABORT("Invalid DeoptReason {}", static_cast<int>(reason));
}

MemoryView::MemoryView(const uint64_t* regs)
    : MemoryView(regs, regs[codegen::arch::reg_frame_pointer_loc.loc]) {}

MemoryView::MemoryView(const uint64_t* regs, uintptr_t spill_base)
    : regs_{regs}, spill_base_{spill_base} {}

BorrowedRef<> MemoryView::readBorrowed(const LiveValue& value) const {
  JIT_CHECK(
      value.value_kind == jit::hir::ValueKind::kObject,
      "cannot materialize a borrowed primitive value");
  uint64_t raw = readRaw(value);
  if constexpr (kFreeThreadedBuild) {
    raw = stripDeferredRcTag(raw);
  }
  return reinterpret_cast<PyObject*>(raw);
}

Ref<> MemoryView::readOwned(const LiveValue& value) const {
  uint64_t raw = readRaw(value);

  if (value.value_kind == jit::hir::ValueKind::kObject) {
    if constexpr (kFreeThreadedBuild) {
      raw = stripDeferredRcTag(raw);
    }
    return Ref<>::create(reinterpret_cast<PyObject*>(raw));
  }

  // Everything else is a primitive that has to be boxed into a new object.  A
  // single LiveValue can back several frame-state slots, which all held one
  // object in the interpreter, so box it once and hand out references to that.
  Ref<>& boxed = boxed_primitives_[&value];
  if (boxed == nullptr) {
    boxed = boxPrimitive(value.value_kind, raw);
  }
  return Ref<>::create(boxed.get());
}

namespace {

// Opcode and full oparg of the instruction at `idx`.  The code may have been
// instrumented since it was compiled, which BytecodeInstruction can't decode,
// so walk the monitoring tables directly.
std::pair<int, int> decodeLiveInstr(PyCodeObject* code, int idx) {
  int oparg = 0;
  int opcode;
  while ((opcode = unspecialize(uninstrument(code, idx))) == EXTENDED_ARG) {
    oparg = (oparg << 8) | _Py_OPARG(loadCodeUnit(code, idx++));
  }
  oparg = (oparg << 8) | _Py_OPARG(loadCodeUnit(code, idx));
  return {opcode, oparg};
}

} // namespace

std::optional<BCIndex> DeoptFrameMetadata::sendJumpTarget() const {
  auto [opcode, oparg] = decodeLiveInstr(code(), causeInstrIdx().value());
  if (opcode != SEND) {
    return std::nullopt;
  }
  return nextInstrIdx() + oparg;
}

bool DeoptFrameMetadata::causeIsBareRaise() const {
  auto [opcode, oparg] = decodeLiveInstr(code(), causeInstrIdx().value());
  return opcode == RAISE_VARARGS && oparg == 0;
}

uint64_t MemoryView::readRegister(codegen::PhyLocation reg) const {
  return regs_[reg.loc];
}

uint64_t MemoryView::readRaw(const LiveValue& value) const {
  codegen::PhyLocation loc = value.location;
  if (loc.isRegister()) {
    return regs_[loc.loc];
  }
  return *(reinterpret_cast<uint64_t*>(spill_base_ + loc.loc));
}

Ref<> profileDeopt(const DeoptMetadata& meta, const MemoryView& mem) {
  BorrowedRef<PyCodeObject> code = meta.innermostFrame().code();
  BCOffset bc_off = meta.innermostFrame().causeInstrIdx();

  // Bytecode offset will be negative if the interpreter wants to resume
  // executing at the start of the function.  Report a negative/invalid opcode
  // for that case.
  [[maybe_unused]] int opcode = -1;
  if (bc_off.value() >= 0) {
    // This can throw an exception when trying to decode opcodes.  In that case,
    // just fail open and record -1 as the opcode.
    try {
      BytecodeInstruction bc_instr{code, bc_off};
      opcode = bc_instr.opcode();
    } catch (const std::exception&) {
    }
  }

  USDT(
      python,
      deopt,
      deoptReasonName(meta.reason),
      codeQualname(code).c_str(),
      bc_off.value(),
      opcode);

  const LiveValue* live_val = meta.getGuiltyValue();
  return live_val == nullptr ? nullptr : mem.readOwned(*live_val);
}

void reifyFrame(
    _PyInterpreterFrame* frame,
    const DeoptMetadata& meta,
    const DeoptFrameMetadata& frame_meta,
    const MemoryView& mem,
    [[maybe_unused]] bool is_instrumentation_deopt) {
  reifyFrameImpl(
      frame,
      meta,
      frame_meta,
      false /* forced_deopt */,
      mem,
      is_instrumentation_deopt);
}

void reifyGeneratorFrame(
    _PyInterpreterFrame* frame,
    const DeoptMetadata& meta,
    const DeoptFrameMetadata& frame_meta,
    const void* base) {
  uint64_t regs[codegen::NUM_GP_REGS]{};
  constexpr bool force_deopt = false;
  // Generators are never inlined, so one frame is the whole deopt.
  reifyFrameImpl(
      frame,
      meta,
      frame_meta,
      force_deopt,
      MemoryView{regs, reinterpret_cast<uintptr_t>(base)});
}

void releaseRefs(const DeoptMetadata& meta, const MemoryView& mem) {
  for (const auto& value : meta.live_values) {
    switch (value.ref_kind) {
      case jit::hir::RefKind::kUncounted:
      case jit::hir::RefKind::kBorrowed: {
        continue;
      }
      case jit::hir::RefKind::kOwned: {
        if constexpr (kFreeThreadedBuild) {
          // If the raw value has the deferred-RC tag, the matching
          // incref was skipped at function entry, so skip the decref too.
          if (value.value_kind == hir::ValueKind::kObject &&
              isDeferredRcTagged(mem.readRaw(value))) {
            break;
          }
        }
        // Read as borrowed then steal to decref.
        Ref<>::steal(mem.readBorrowed(value));
        break;
      }
    }
  }
}

void releaseRefs(const DeoptMetadata& meta, const void* base) {
  uint64_t regs[codegen::NUM_GP_REGS]{};
  releaseRefs(meta, MemoryView{regs, reinterpret_cast<uintptr_t>(base)});
}

void releaseGeneratorOwnedRefs(const DeoptMetadata& meta, const void* base) {
  for (const LiveValue& value : meta.live_values) {
    if (value.ref_kind != hir::RefKind::kOwned ||
        value.value_kind != hir::ValueKind::kObject) {
      continue;
    }
    JIT_CHECK(
        !value.location.isRegister(),
        "Suspended generator reference is not in spill memory");
    uint64_t raw = *reinterpret_cast<const uint64_t*>(
        reinterpret_cast<uintptr_t>(base) + value.location.loc);
    if constexpr (kFreeThreadedBuild) {
      if (isDeferredRcTagged(raw)) {
        continue;
      }
      raw = stripDeferredRcTag(raw);
    }
    Py_XDECREF(reinterpret_cast<PyObject*>(raw));
  }
}

LiveValue::Source getLiveValueSource(jit::hir::Register* reg) {
  reg = hir::modelReg(reg);
  if (isAnyLoadMethod(*reg)) {
    return LiveValue::Source::kLoadMethod;
  }
  return LiveValue::Source::kUnknown;
}

std::vector<const hir::RegState*> usedLiveRegs(
    const hir::LiveValuesBase& instr) {
  std::vector<const hir::RegState*> live_regs;
  live_regs.reserve(instr.liveRegs().size());
  for (const auto& reg_state : instr.liveRegs()) {
    live_regs.push_back(&reg_state);
  }
  return live_regs;
}

std::vector<const hir::RegState*> usedLiveRegs(const hir::DeoptBase& instr) {
  DeoptLiveRegFilter live_reg_filter{instr};
  std::vector<const hir::RegState*> live_regs;
  live_regs.reserve(instr.liveRegs().size());
  for (const auto& reg_state : instr.liveRegs()) {
    if (live_reg_filter.isUsed(reg_state)) {
      live_regs.push_back(&reg_state);
    }
  }
  return live_regs;
}

template <typename InstrT>
DeoptMetadata initDeoptMetadata(
    const InstrT& instr,
    std::unordered_map<jit::hir::Register*, int>& reg_idx) {
  DeoptMetadata meta;
  std::vector<const hir::RegState*> live_regs = usedLiveRegs(instr);
  meta.live_values.initialize(live_regs.size());

  int i = 0;
  for (const hir::RegState* reg_state : live_regs) {
    auto reg = reg_state->reg;

    LiveValue lv = {
        // location will be filled in once we've generated code
        .location = 0,
        .ref_kind = reg_state->ref_kind,
        .value_kind = reg_state->value_kind,
        .source = getLiveValueSource(reg),
    };
    meta.live_values[i] = std::move(lv);
    reg_idx[reg] = i;
    i++;
  }

  return meta;
}

std::string DeoptMetadata::descrString() const {
  if (descr == hir::DeoptDescr::kNone) {
    return {};
  }
  if (eh_name != nullptr &&
      (descr == hir::DeoptDescr::kOpcodeGuardType ||
       descr == hir::DeoptDescr::kOpcodeGuardIs)) {
    return fmt::format(
        "{}<{}>",
        hir::deoptDescrPrefix(descr),
        describeGuardExpectation(descr, eh_name));
  }
  return hir::deoptDescrString(descr, eh_name);
}

DeoptMetadata DeoptMetadata::fromInstr(const jit::hir::DeoptBase& instr) {
  std::unordered_map<jit::hir::Register*, int> reg_idx;
  DeoptMetadata meta = initDeoptMetadata(instr, reg_idx);

  auto get_reg_idx = [&reg_idx](jit::hir::Register* reg) {
    if (reg == nullptr) {
      return -1;
    }
    auto it = reg_idx.find(reg);
    JIT_CHECK(it != reg_idx.end(), "register {} not live", *reg);
    return it->second;
  };

  auto populate_localsplus =
      [get_reg_idx](DeoptFrameMetadata& meta, hir::FrameState* fs) {
        size_t nlocalsplus = fs->localsplus.size();
        meta.localsplus.initialize(nlocalsplus);
        for (size_t j = 0; j < nlocalsplus; ++j) {
          meta.localsplus[j] = get_reg_idx(fs->localsplus[j]);
        }
      };

  auto populate_stack = [get_reg_idx](
                            DeoptFrameMetadata& meta, hir::FrameState* fs) {
    std::unordered_set<jit::hir::Register*> lms_on_stack;
    meta.stack.initialize(fs->stack.size());
    int stack_idx = 0;

    for (auto& reg : fs->stack) {
      if (isAnyLoadMethod(*reg)) {
        // Our logic for reconstructing the Python stack assumes that if a
        // value on the stack was produced by a LoadMethod instruction, it
        // corresponds to the output of a LOAD_METHOD opcode and will
        // eventually be consumed by a CALL_METHOD. That doesn't technically
        // have to be true, but it's our contention that the CPython
        // compiler will never produce bytecode that would contradict this.
        auto result = lms_on_stack.emplace(reg);
        JIT_CHECK(
            result.second,
            "load method results may only appear in one stack slot");
      }
      meta.stack[stack_idx++] = get_reg_idx(reg);
    }
  };

  auto fs = instr.frameState();
  JIT_DCHECK(
      fs != nullptr, "need FrameState to calculate inline depth of {}", instr);

  int num_frames = fs->inlineDepth();
  meta.frame_meta.initialize(num_frames + 1); // +1 for caller

  for (hir::FrameState* frame = fs; frame != nullptr; frame = frame->parent) {
    int frame_idx = num_frames--;
    // Translate locals and cells.
    auto& frame_meta = meta.frame_meta.at(frame_idx);

    populate_localsplus(frame_meta, frame);
    populate_stack(frame_meta, frame);

    BorrowedRef<PyCodeObject> code = frame->code;
    BCIndex cause_instr_idx = frame->cur_instr_offs;
    BCIndex next_instr_idx =
        BytecodeInstruction{code, cause_instr_idx}.nextInstrOffset();
    frame_meta.setCauseInstrIdx(cause_instr_idx);
    frame_meta.setNextInstrIdx(next_instr_idx);
    frame_meta.setCode(code);
    frame_meta.setLazyFrame(frame->lazy_frame);
  }

  if (hir::Register* guilty_reg = instr.guiltyReg()) {
    meta.guilty_value = get_reg_idx(guilty_reg);
  } else if (hir::Register* guarded = guardedReg(instr)) {
    auto it = reg_idx.find(guarded);
    if (it != reg_idx.end()) {
      meta.guilty_value = it->second;
    }
  }

  meta.nonce = instr.nonce();
  std::optional<BCIndex> profile_cause;
  if (instr.isGuardIs()) {
    profile_cause = instr.as<hir::GuardIs>().profileCause();
  } else if (instr.isGuardType()) {
    profile_cause = instr.as<hir::GuardType>().profileCause();
  }
  if (profile_cause.has_value()) {
    meta.frame_meta.at(meta.inline_depth()).set_profile_cause(*profile_cause);
  }
  meta.reason = getDeoptReason(instr);
  JIT_CHECK(
      meta.reason != DeoptReason::kUnhandledNullField ||
          meta.guilty_value != -1,
      "Guilty value is required for UnhandledNullField deopts");
  if (auto check = dynamic_cast<const hir::CheckBaseWithName*>(&instr)) {
    meta.eh_name = check->name();
  }

  meta.descr = instr.descr();
  if (BorrowedRef<> descr_name = instr.descrName()) {
    // A named description reuses eh_name for its name; named
    // descriptions are only set on guards, which never also carry an
    // error name above.
    JIT_DCHECK(
        meta.eh_name.get() == nullptr,
        "instruction has both an error name and a description name");
    meta.eh_name = descr_name;
  } else if (
      meta.descr == hir::DeoptDescr::kOpcodeGuardType ||
      meta.descr == hir::DeoptDescr::kOpcodeGuardIs) {
    // Guard failures never read eh_name as an error name, so it can hold what
    // the guard expected for descrString().
    meta.eh_name = guardExpectation(instr);
  }

  return meta;
}

DeoptMetadata DeoptMetadata::fromInstr(const jit::hir::LiveValuesBase& instr) {
  std::unordered_map<jit::hir::Register*, int> reg_idx;
  DeoptMetadata meta = initDeoptMetadata(instr, reg_idx);
  meta.frame_meta.initialize(1);

  meta.reason = DeoptReason::kUnhandledException;
  meta.descr = hir::deoptDescrForOpcode(instr.opcode());
  return meta;
}

void visitLiveDeferredRefs(
    [[maybe_unused]] const DeoptMetadata& meta,
    [[maybe_unused]] uintptr_t frame_base,
    [[maybe_unused]] gcvisitobjects_t visit) {
#ifdef Py_GIL_DISABLED
  uint64_t regs[codegen::NUM_GP_REGS]{};
  MemoryView mem{regs, frame_base};

  auto visit_live_value = [&](const LiveValue& live_value) {
    if (live_value.ref_kind != hir::RefKind::kOwned ||
        live_value.value_kind != hir::ValueKind::kObject) {
      return;
    }
    JIT_CHECK(
        live_value.location.loc != codegen::PhyLocation::REG_INVALID,
        "Owned live object has no physical location");
    uint64_t raw = mem.readRaw(live_value);
    if (!isDeferredRcTagged(raw)) {
      return;
    }
    PyObject* obj = reinterpret_cast<PyObject*>(stripDeferredRcTag(raw));
    (void)visit(obj, nullptr);
  };

  for (const LiveValue& live_value : meta.live_values) {
    visit_live_value(live_value);
  }
#else
  JIT_ABORT("Only for FT builds.");
#endif
}

} // namespace cinderx::jit
