// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/lir/generator.h"

extern "C" {

#include "internal/pycore_call.h"
#include "internal/pycore_ceval.h"
#include "internal/pycore_gc.h"
#include "internal/pycore_import.h"
#include "internal/pycore_interp.h"
#include "internal/pycore_intrinsics.h"
#include "internal/pycore_pyerrors.h"
#include "internal/pycore_pystate.h"
#include "internal/pycore_unicodeobject.h"

#if PY_VERSION_HEX >= 0x030D0000
#include "internal/pycore_setobject.h"
#endif

#if PY_VERSION_HEX >= 0x030E0000
#include "internal/pycore_interpolation.h"
#include "internal/pycore_template.h"
#endif
}

#include "cinderx/Common/containers.h"
#include "cinderx/Common/func.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/long.h"
#include "cinderx/Common/py-portability.h"
#include "cinderx/Common/util.h"
#include "cinderx/Interpreter/getattr.h"
#include "cinderx/Interpreter/iter_helpers.h"
#include "cinderx/Jit/codegen/arch.h"
#include "cinderx/Jit/codegen/environ.h"
#include "cinderx/Jit/compilation_lock.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/deopt.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/frame_header.h"
#include "cinderx/Jit/generators_rt.h"
#include "cinderx/Jit/hir/analysis.h"
#include "cinderx/Jit/hir/function.h"
#include "cinderx/Jit/inline_cache.h"
#include "cinderx/Jit/jit_rt.h"
#include "cinderx/Jit/lir/block_builder.h"
#include "cinderx/Jit/lir/interpframe.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/StaticPython/checked_dict.h"
#include "cinderx/StaticPython/checked_list.h"
#include "cinderx/UpstreamBorrow/borrowed.h"
#include "cinderx/module_state.h"

#include <fmt/format.h>
#include <fmt/ostream.h>

#include <algorithm>
#include <bit>
#include <functional>
#include <sstream>

#define PyObject_GetAttr _Cix_GetAttr

// XXX: this file needs to be revisited when we optimize HIR-to-LIR translation
// in codegen.cpp/h. Currently, this file is almost an identical copy from
// codegen.cpp with some interfaces changes so that it works with the new
// LIR.

using namespace cinderx::jit::hir;

namespace cinderx::jit::lir {

namespace {

#ifndef Py_GIL_DISABLED
constexpr size_t kRefcountOffset = offsetof(PyObject, ob_refcnt);
#else
// ob_tid stores _Py_ThreadId(), which is not PyThreadState.thread_id on every
// platform. CPython caches the ownership token in the BRC thread state.
constexpr size_t kBrcThreadIdOffset =
    offsetof(_PyThreadStateImpl, brc) + offsetof(_brc_thread_state, tid);

// The BRC thread state sits past the mimalloc thread state, whose size
// varies across patch releases, so the compiled offset is corrected by the
// runtime-measured delta (verified against brc.tid when the module state
// was created). Bails the current compile (falling back to the
// interpreter) when the thread-state layout is unknown.
int32_t brcThreadIdOffset() {
  JIT_THROW_IF(
      !Ci_ThreadLayoutKnown(), "Unknown thread-state layout for BRC check");
  return static_cast<int32_t>(kBrcThreadIdOffset + Ci_ThreadPostDelta());
}
#endif

bool instructionHasDeoptExit(const Instruction* instr) {
  if (instr->isGuard() || instr->isDeoptPatchpoint()) {
    return true;
  }
#if defined(CINDER_AARCH64)
  if (instr->isA64GuardCC()) {
    return true;
  }
#endif
  return false;
}

// These functions call their counterparts and convert its output from int (32
// bits) to uint64_t (64 bits). This is solely because the code generator cannot
// support an operand size other than 64 bits at this moment. A future diff will
// make it support different operand sizes so that this function can be removed.

extern "C" PyObject* __Invoke_PyList_Extend(
    PyThreadState* tstate,
    PyObject* list,
    PyObject* iterable) {
  if (PyList_Extend(list, iterable) < 0) {
    if (_PyErr_ExceptionMatches(tstate, PyExc_TypeError) &&
        Py_TYPE(iterable)->tp_iter == nullptr && !PySequence_Check(iterable)) {
      _PyErr_Clear(tstate);
      _PyErr_Format(
          tstate,
          PyExc_TypeError,
          "Value after * must be an iterable, not %.200s",
          Py_TYPE(iterable)->tp_name);
    }
    return nullptr;
  }

  Py_RETURN_NONE;
}

void finishYield(
    BasicBlockBuilder& bbb,
    Instruction* instr,
    const DeoptBase* hir_instr) {
  DeoptLiveRegFilter live_reg_filter{*hir_instr};
  size_t num_live_regs = 0;
  for (const RegState& rs : hir_instr->liveRegs()) {
    if (!live_reg_filter.isUsed(rs)) {
      continue;
    }
    instr->addOperands(VReg{bbb.getDefInstr(rs.reg)});
    num_live_regs++;
  }
  instr->addOperands(Imm{num_live_regs});
  instr->addOperands(Imm{bbb.makeDeoptMetadata()});
}

// Checks if a type has reasonable == semantics, that is that
// object identity implies equality when compared by Python.  This
// is true for most types, but not true for floats where nan is
// not equal to nan.  But it is true for container types containing
// those floats where PyObject_RichCompareBool is used and it short
// circuits on object identity.
bool isTypeWithReasonablePointerEq(Type t) {
  return t <= TArray || t <= TBytesExact || t <= TDictExact ||
      t <= TListExact || t <= TSetExact || t <= TTupleExact ||
      t <= TTypeExact || t <= TLongExact || t <= TBool || t <= TFunc ||
      t <= TGen || t <= TNoneType || t <= TSlice;
}

int bytes_from_cint_type(Type type) {
  if (type <= TCInt8 || type <= TCUInt8) {
    return 1;
  } else if (type <= TCInt16 || type <= TCUInt16) {
    return 2;
  } else if (type <= TCInt32 || type <= TCUInt32) {
    return 3;
  } else if (type <= TCInt64 || type <= TCUInt64) {
    return 4;
  }
  JIT_ABORT("Bad primitive int type: ({})", type);
  // NOTREACHED
}

#define FOREACH_FAST_BUILTIN(V) \
  V(Long)                       \
  V(List)                       \
  V(Tuple)                      \
  V(Bytes)                      \
  V(Unicode)                    \
  V(Dict)                       \
  V(Type)

#define INVOKE_CHECK(name)                                       \
  extern "C" uint64_t __Invoke_Py##name##_Check(PyObject* obj) { \
    int result = Py##name##_Check(obj);                          \
    return result == 0 ? 0 : 1;                                  \
  }

FOREACH_FAST_BUILTIN(INVOKE_CHECK)

#undef INVOKE_CHECK

Instruction*
emitSubclassCheck(BasicBlockBuilder& bbb, hir::Register* obj, Type type) {
  // Fast path: a subset of builtin types that have Py_TPFLAGS
  uint64_t fptr = 0;
#define GET_FPTR(name)                                            \
  if (type <= T##name) {                                          \
    fptr = reinterpret_cast<uint64_t>(__Invoke_Py##name##_Check); \
  } else
  FOREACH_FAST_BUILTIN(GET_FPTR) {
    JIT_ABORT("Unsupported subclass check in CondBranchCheckType");
  }
#undef GET_FPTR
  return bbb.appendInstr(
      Opcode::kCall,
      OutVReg{Operand::k8bit},
      // TASK(T140174965): This should be MemImm.
      Imm{fptr},
      obj);
}

#undef FOREACH_FAST_BUILTIN

Py_ssize_t frameOffsetBefore(const BeginInlinedFunction* instr) {
  Py_ssize_t depth = 0;
  for (auto frame = instr->callerFrameState(); frame != nullptr;
       frame = frame->parent) {
    depth -= frameHeaderSize(frame->code);
  }
  return depth;
}

Py_ssize_t frameOffsetOf(const BeginInlinedFunction* instr) {
  return frameOffsetBefore(instr) - frameHeaderSize(instr->code());
}

int initialFrameStackDepth([[maybe_unused]] PyCodeObject* code) {
#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  return 0;
#else
  return code->co_nlocalsplus;
#endif
}

int lineForBytecodeOffset(BorrowedRef<PyCodeObject> code, int bc_off) {
  if (code == nullptr || bc_off < 0 || bc_off >= _PyCode_NBYTES(code)) {
    return -1;
  }
  return PyCode_Addr2Line(code, bc_off);
}

// Update the global ref count total after an Inc or Dec operation.
void updateRefTotal(BasicBlockBuilder& bbb, Opcode op) {
  if (kPyRefDebug) {
    auto helper = reinterpret_cast<uint64_t>(
        op == Opcode::kInc ? rt::incRefTotal : rt::decRefTotal);
    // Py_REF_DEBUG bookkeeping is inserted while lowering refcount HIR, but
    // these helper calls do not execute arbitrary Python code and do not need
    // callsite live-value metadata for the surrounding HIR instruction.
    const hir::Instr* current_instr = bbb.currentInstr();
    bbb.setCurrentInstr(nullptr);
    bbb.appendInstr(Opcode::kCall, Imm{helper});
    bbb.setCurrentInstr(current_instr);
  }
}

// gi_frame_state written when a JIT generator returns.
//
// FRAME_CLEARED rather than FRAME_COMPLETED (which 3.15 removed anyway): the
// teardown Decrefs that follow the store can run a __del__ that re-enters the
// generator, and jitgen_am_send() only recognizes a state >= FRAME_EXECUTING
// as "do not resume this".  FRAME_COMPLETED sorts below FRAME_EXECUTING on
// 3.12 and 3.14, so it would let the re-entrant call resume a generator that
// has already finished.
constexpr auto kGenFinishedFrameState = FRAME_CLEARED;

} // namespace

void LIRGenerator::emitCast(BasicBlockBuilder& bbb, const Cast* instr) {
  Instruction* value = bbb.getDefInstr(instr->value());
  BasicBlock* check = bbb.allocateBlock();
  bbb.appendBlock(check);

  Instruction* target_type = bbb.appendInstr(
      Opcode::kMove, OutVReg{DataType::kObject}, instr->pytype());
  constexpr int32_t kTypeOffset = offsetof(PyObject, ob_type);
  Instruction* actual_type = bbb.appendInstr(
      Opcode::kLoad, OutVReg{DataType::kObject}, Ind{value, kTypeOffset});
  Instruction* is_exact_type = bbb.appendInstr(
      Opcode::kCompare,
      Condition::kEqual,
      OutVReg{DataType::kObject},
      actual_type,
      target_type);

  BasicBlock* subtype = bbb.allocateBlock();
  BasicBlock* success = bbb.allocateBlock();
  BasicBlock* failure = bbb.allocateBlock();
  BasicBlock* merge = bbb.allocateBlock();
  BasicBlock* continuation = bbb.allocateBlock();
  bbb.appendBranch(Opcode::kCondBranch, is_exact_type, success, subtype);

  bbb.switchBlock(subtype);
  Instruction* is_subtype = bbb.appendCallInstruction(
      OutVReg{DataType::kObject}, PyType_IsSubtype, actual_type, target_type);
  bbb.appendBranch(Opcode::kCondBranch, is_subtype, success, failure);

  bbb.switchBlock(success);
  IncomingEdge success_edge = success->addSuccessor(merge);

  bbb.switchBlock(failure);
  constexpr int32_t kNameOffset = offsetof(PyTypeObject, tp_name);
  Instruction* actual_name = bbb.appendInstr(
      Opcode::kLoad, OutVReg{DataType::kObject}, Ind{actual_type, kNameOffset});
  Instruction* target_name = bbb.appendInstr(
      Opcode::kLoad, OutVReg{DataType::kObject}, Ind{target_type, kNameOffset});
  static constexpr char kErrorFormat[] = "expected '%s', got '%s'";
  bbb.appendInstr(
      Opcode::kCVarArgCall,
      Imm{reinterpret_cast<uint64_t>(PyErr_Format), DataType::kObject},
      Imm{2, DataType::k64bit},
      Imm{reinterpret_cast<uint64_t>(PyExc_TypeError), DataType::kObject},
      Imm{reinterpret_cast<uint64_t>(kErrorFormat), DataType::kObject},
      target_name,
      actual_name);
  Instruction* null_result = bbb.appendInstr(
      Opcode::kMove, OutVReg{DataType::kObject}, Imm{0, DataType::kObject});
  IncomingEdge failure_edge = failure->addSuccessor(merge);

  bbb.switchBlock(merge);
  Instruction* result =
      bbb.appendInstr(Opcode::kPhi, OutVReg{DataType::kObject});
  result->addPhiInput(success_edge, value);
  result->addPhiInput(failure_edge, null_result);

  bbb.appendBlock(continuation);
  bbb.appendInstr(instr->output(), Opcode::kMove, result);
}

LIRGenerator::LIRGenerator(
    const jit::hir::Function* func,
    jit::codegen::Environ* env)
    : func_(func),
      env_(env),
      stable_storage_(env->stableStorage()),
      is_gen_(
          func->code != nullptr &&
          (func->code->co_flags & kCoFlagsAnyGenerator)) {
  for (int i = 0, n = func->env.numLoadTypeAttrCaches(); i < n; i++) {
    load_type_attr_caches_.emplace_back(
        stable_storage_.allocateLoadTypeAttrCache());
  }
  for (int i = 0, n = func->env.numLoadTypeMethodCaches(); i < n; i++) {
    load_type_method_caches_.emplace_back(
        stable_storage_.allocateLoadTypeMethodCache());
  }
}

BasicBlock* LIRGenerator::generateEntryBlock() {
  // Entry block: placeholder for argument loading (currently handled by
  // raw asmjit in generatePrologue).
  entry_block_ = lir_func_->allocateBasicBlock();

  // Frame setup block: allocate stack space, save callee-saved registers,
  // and bind initial register values.
  frame_setup_block_ = lir_func_->allocateBasicBlock();

  // SetupFrame: allocate stack space and save callee-saved registers.
  // Translated post-regalloc using frame info from Environ.
  frame_setup_block_->allocateInstr(Opcode::kSetupFrame, nullptr);

  auto bindVReg = [&](PhyLocation phy_reg) {
    auto instr = frame_setup_block_->allocateInstr(Opcode::kBind, nullptr);
    instr->output()->setVirtualRegister(instr->id());
    instr->allocatePhyRegisterInput(phy_reg);
    return instr;
  };

  env_->asm_extra_args = bindVReg(codegen::INITIAL_EXTRA_ARGS_REG);
  env_->asm_tstate = bindVReg(codegen::INITIAL_TSTATE_REG);
  env_->asm_func = bindVReg(codegen::INITIAL_FUNC_REG);

  entry_block_->addSuccessor(frame_setup_block_);

  return entry_block_;
}

namespace {

// Set a pending annotation that labels a section of generated code in
// CINDERX_JIT_DUMP_ASM=1 output. The annotation covers all subsequent
// instructions until the next annotation or end of block.
void emitAnnotation(BasicBlock* bb, std::string text) {
  bb->pending_annotation_ = std::move(text);
}

// Emit StorePair (and individual kMove for an odd remainder) to store
// `count` consecutive pointer-sized values from `src_instr` operands
// [src_start .. src_start+count) into [base + base_offset + i*8].
void emitStorePairs(
    BasicBlockBuilder& bbb,
    Instruction* base,
    int32_t base_offset,
    const hir::Instr& src_instr,
    size_t src_start,
    size_t count) {
  size_t i = 0;
  while (i + 1 < count) {
    Instruction* v0 = bbb.getDefInstr(src_instr.getOperand(src_start + i));
    Instruction* v1 = bbb.getDefInstr(src_instr.getOperand(src_start + i + 1));
    auto* sp = bbb.appendInstr(
        Opcode::kStorePair,
        Imm{static_cast<uint64_t>(
            base_offset + static_cast<int32_t>(i * kPointerSize))});
    sp->allocateLinkedInput(base);
    sp->allocateLinkedInput(v0);
    sp->allocateLinkedInput(v1);
    i += 2;
  }
  if (i < count) {
    Instruction* v = bbb.getDefInstr(src_instr.getOperand(src_start + i));
    bbb.appendInstr(
        OutInd{base, base_offset + static_cast<int32_t>(i * kPointerSize)},
        Opcode::kStore,
        v);
  }
}

// CPython 3.15+ only GC-tracks a new tuple when one of its items has a GC type
// (gh-139951), while `PyTuple_New()` always tracks it. After the items are
// stored, untrack the tuple unless an item is known to have a GC type.
[[maybe_unused]] void emitNewTupleUntrack(
    BasicBlockBuilder& bbb,
    Instruction* tuple,
    const InitTupleElements& instr) {
  bool all_types_known = true;
  for (size_t i = 1; i <= instr.nvalues(); i++) {
    PyTypeObject* type = instr.getOperand(i)->type().runtimePyType();
    if (type == nullptr) {
      all_types_known = false;
    } else if (PyType_IS_GC(type)) {
      return;
    }
  }
  if (all_types_known) {
    bbb.appendInvokeInstruction(PyObject_GC_UnTrack, tuple);
  } else {
    bbb.appendInvokeInstruction(rt::untrackTupleOfNonGCItems, tuple);
  }
}

// Describes a single frame field to be stored during initialization.
struct FrameFieldEntry {
  int32_t offset; // Relative to _PyInterpreterFrame pointer
  DataType data_type; // Size of the store
  Instruction* value; // VReg producing the value to store
  const char* name; // Annotation label (for CINDERX_JIT_DUMP_ASM)
};

// Unified frame initialization plan.  Walks kFrameInitTable (one shared
// table of WHICH fields to init) and calls a caller-supplied value
// provider to resolve WHERE each value comes from.  The plan sorts
// fields by offset and groups consecutive pointer-sized stores for
// StorePair emission.
//
// Usage:
//   auto plan = FrameInitPlan::build([&](FrameFieldKind k, DataType dt) {
//     switch (k) { ... return vreg; }
//   });
//   plan.emit(bbb, frame_base);
class FrameInitPlan {
 public:
  static constexpr size_t kMaxFields = 20;

  // Walk kFrameInitTable and call provider(kind, data_type) for each
  // field to get the Instruction* value.  Sort and group for StorePair.
  // When ENABLE_LIGHTWEIGHT_FRAMES is not defined, nlocalsplus controls
  // how many localsplus slots to zero after the field stores.
  template <typename Provider>
  static FrameInitPlan build(
      Provider&& provider,
      [[maybe_unused]] int nlocalsplus = 0) {
    FrameInitPlan plan;
    constexpr auto& table = kFrameInitTable;
    for (size_t i = 0; i < table.num_fields; i++) {
      const auto& field = table.fields[i];
      Instruction* val = provider(field.kind, field.data_type);
      plan.fields_[plan.num_fields_++] = {
          field.offset,
          field.data_type,
          val,
          frameFieldKindName(field.kind).data()};
    }
    // Insertion sort by offset (small N, matches consteval table style).
    for (size_t i = 1; i < plan.num_fields_; i++) {
      auto key = plan.fields_[i];
      size_t j = i;
      while (j > 0 && plan.fields_[j - 1].offset > key.offset) {
        plan.fields_[j] = plan.fields_[j - 1];
        j--;
      }
      plan.fields_[j] = key;
    }
    // Build groups of consecutive pointer-sized stores for StorePair.
    size_t i = 0;
    while (i < plan.num_fields_) {
      if (plan.fields_[i].data_type != DataType::kObject) {
        plan.groups_[plan.num_groups_++] = {static_cast<uint8_t>(i), 1};
        i++;
        continue;
      }
      size_t start = i;
      int32_t next_offset = plan.fields_[i].offset + kPointerSize;
      i++;
      while (i < plan.num_fields_ &&
             plan.fields_[i].data_type == DataType::kObject &&
             plan.fields_[i].offset == next_offset) {
        next_offset += kPointerSize;
        i++;
      }
      plan.groups_[plan.num_groups_++] = {
          static_cast<uint8_t>(start), static_cast<uint8_t>(i - start)};
    }
#ifndef ENABLE_LIGHTWEIGHT_FRAMES
    if (nlocalsplus > 0) {
      plan.localsplus_zero_offset_ =
          static_cast<int32_t>(offsetof(_PyInterpreterFrame, localsplus));
      plan.localsplus_zero_count_ = nlocalsplus;
    }
#endif
    return plan;
  }

  // Emit stores with StorePair grouping for consecutive pointer-sized fields,
  // followed by localsplus zeroing if requested.
  void emit(BasicBlockBuilder& bbb, Instruction* frame_base) const {
    for (size_t gi = 0; gi < num_groups_; gi++) {
      auto& group = groups_[gi];
      if (group.count > 1) {
        uint8_t j = 0;
        while (j + 1 < group.count) {
          auto& f0 = fields_[group.start + j];
          auto& f1 = fields_[group.start + j + 1];
          bbb.annotateNext(fmt::format("Store {}, {}", f0.name, f1.name));
          auto offset = Imm{static_cast<uint64_t>(f0.offset)};
          auto stp = bbb.appendInstr(Opcode::kStorePair, offset, frame_base);
          if (f0.value) {
            stp->addOperands(VReg(f0.value));
          } else {
            stp->addOperands(Imm{0});
          }
          if (f1.value) {
            stp->addOperands(VReg(f1.value));
          } else {
            stp->addOperands(Imm{0});
          }
          j += 2;
        }
        if (j < group.count) {
          auto& f = fields_[group.start + j];
          bbb.annotateNext(fmt::format("Store {}", f.name));
          auto dest = OutInd{frame_base, f.offset, f.data_type};
          if (!f.value) {
            bbb.appendInstr(dest, Opcode::kStore, Imm{0});
          } else {
            bbb.appendInstr(dest, Opcode::kStore, f.value);
          }
        }
      } else {
        auto& f = fields_[group.start];
        bbb.annotateNext(fmt::format("Store {}", f.name));
        auto dest = OutInd{frame_base, f.offset, f.data_type};
        if (!f.value) {
          bbb.appendInstr(dest, Opcode::kStore, Imm{0});
        } else {
          bbb.appendInstr(dest, Opcode::kStore, f.value);
        }
      }
    }

    // Initialize localsplus slots (non-LW frames need this so the GC doesn't
    // see garbage pointers).
    if (localsplus_zero_count_ > 0) {
#if PY_VERSION_HEX >= 0x030E0000
      const auto null_bits = std::bit_cast<uint64_t>(PyStackRef_NULL);
#else
      constexpr uint64_t null_bits = 0;
#endif
      bbb.annotateNext("Initialize localsplus");
      Instruction* null_reg = bbb.appendInstr(
          OutVReg{DataType::k64bit}, Opcode::kMove, Imm{null_bits});
      int i = 0;
      while (i + 1 < localsplus_zero_count_) {
        bbb.appendInstr(
            Opcode::kStorePair,
            Imm{static_cast<uint64_t>(
                localsplus_zero_offset_ +
                static_cast<int32_t>(i * kPointerSize))},
            frame_base,
            null_reg,
            null_reg);
        i += 2;
      }
      if (i < localsplus_zero_count_) {
        bbb.appendInstr(
            OutInd{
                frame_base,
                localsplus_zero_offset_ +
                    static_cast<int32_t>(i * kPointerSize)},
            Opcode::kStore,
            null_reg);
      }
    }
  }

 private:
  struct StoreGroup {
    uint8_t start;
    uint8_t count;
  };

  std::array<FrameFieldEntry, kMaxFields> fields_{};
  size_t num_fields_{0};
  std::array<StoreGroup, kMaxFields> groups_{};
  size_t num_groups_{0};
  int32_t localsplus_zero_offset_{0};
  int localsplus_zero_count_{0};
};

} // namespace

void PopulateResumeEntryBlock(
    BasicBlock* bb,
    Py_ssize_t gi_jit_data_offset,
    codegen::FrameBaseConfig frame_base) {
  using DT = DataType;

  auto gen_reg = codegen::ARGUMENT_REGS[0];
  constexpr bool kWindowsX64 =
      kBuildArch == Arch::kX86_64 && kOS == OS::kWindows;
  // On Windows, R8 and R9 are ARGUMENT_REGS[2] and [3] (finish_yield_from
  // and tstate). Use R10/R11 to avoid clobbering them before the resume
  // target reads them.
  PhyLocation scratch{kWindowsX64 ? 10 : 8, 64}; // r10 or r8/x8
  PhyLocation jit_data_reg{kWindowsX64 ? 11 : 9, 64}; // r11 or r9/x9
  auto fp_reg = codegen::arch::reg_frame_pointer_loc;
  const auto frame_base_reg = frame_base.frameBase();

  auto gi_off = static_cast<int32_t>(gi_jit_data_offset);
  auto link_off = static_cast<int32_t>(offsetof(GenDataFooter, linkAddress));
  auto ret_off = static_cast<int32_t>(offsetof(GenDataFooter, returnAddress));
  auto orig_fp_off =
      static_cast<int32_t>(offsetof(GenDataFooter, originalFramePointer));
  auto yp_off = static_cast<int32_t>(offsetof(GenDataFooter, yieldPoint));
  auto rt_off = static_cast<int32_t>(GenYieldPoint::resumeTargetOffset());

  // Prologue: push fp, set up frame.
  bb->allocateInstr(Opcode::kPrologue, nullptr);

  // SetupFrame: allocate stack, save callee-saved regs
  bb->allocateInstr(Opcode::kSetupFrame, nullptr);

  // jit_data = gen->gi_jit_data
  bb->allocateInstr(
      Opcode::kLoad, nullptr, OutPhyReg(jit_data_reg), Ind(gen_reg, gi_off));

  // scratch = [fp + 0]  (saved frame pointer / link address)
  bb->allocateInstr(Opcode::kLoad, nullptr, OutPhyReg(scratch), Ind(fp_reg));

  // footer->linkAddress = scratch
  bb->allocateInstr(
      Opcode::kStore, nullptr, OutInd(jit_data_reg, link_off), PhyReg(scratch));

  // scratch = [fp + 8]  (return address)
  bb->allocateInstr(
      Opcode::kLoad, nullptr, OutPhyReg(scratch), Ind(fp_reg, (int32_t)8));

  // footer->returnAddress = scratch
  bb->allocateInstr(
      Opcode::kStore, nullptr, OutInd(jit_data_reg, ret_off), PhyReg(scratch));

  // footer->originalFramePointer = fp
  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd(jit_data_reg, orig_fp_off),
      PhyReg(fp_reg));

  // Switch the frame base to the footer.
  bb->allocateInstr(
      Opcode::kMove, nullptr, OutPhyReg(frame_base_reg), PhyReg(jit_data_reg));

#if defined(CINDER_AARCH64) && CINDER_CAN_IDENTIFY_JIT_FRAMES
  // footer->frame_header.tstate = tstate.  A generator can be resumed on a
  // different thread than the one it last ran on, so this has to be refreshed
  // on every resume rather than just at frame setup.
  constexpr auto fh_tstate_off = static_cast<int32_t>(
      offsetof(GenDataFooter, frame_header) + offsetof(FrameHeader, tstate));
  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd(frame_base_reg, fh_tstate_off),
      PhyReg(codegen::ARGUMENT_REGS[3]));
#endif

  // scratch = footer->yieldPoint
  bb->allocateInstr(
      Opcode::kLoad, nullptr, OutPhyReg(scratch), Ind(frame_base_reg, yp_off));

  // footer->yieldPoint = NULL
  bb->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd(frame_base_reg, yp_off, DT::kObject),
      Imm(0));

  // Jump to yieldPoint->resumeTarget
  bb->allocateInstr(Opcode::kBranch, nullptr, Ind(scratch, rt_off));
}

void PopulateEntryBlock(
    BasicBlock* entry_block,
    const std::vector<PhyLocation>& arg_locations) {
  auto args_reg = codegen::INITIAL_EXTRA_ARGS_REG;

  emitAnnotation(entry_block, "Load vectorcall arguments");

  // Move the args pointer from the calling convention register (rsi) to the
  // internal register (r10) used by the rest of the function.
  entry_block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{args_reg},
      PhyReg{codegen::ARGUMENT_REGS[1]});

  auto kPointerSize = static_cast<int32_t>(sizeof(void*));

  bool has_extra_args = false;

  // Consecutive general-purpose arguments live in adjacent slots, so they can
  // be loaded a pair at a time. This block is built after the post-allocation
  // pairing pass has run, so the pairs are formed here instead. A double
  // argument, a gap left by an overflow argument, or a destination that would
  // clobber the array pointer ends the run.
#if defined(CINDER_AARCH64)
  constexpr bool kCanPairArgLoads = true;
#else
  constexpr bool kCanPairArgLoads = false;
#endif

  std::optional<std::pair<int32_t, PhyLocation>> pending;
  auto flushPending = [&]() {
    if (!pending.has_value()) {
      return;
    }
    entry_block->allocateInstr(
        Opcode::kLoad,
        nullptr,
        OutPhyReg(pending->second),
        Ind(args_reg, pending->first));
    pending.reset();
  };

  for (size_t i = 0; i < arg_locations.size(); i++) {
    PhyLocation arg = arg_locations[i];
    if (arg == PhyLocation::REG_INVALID) {
      has_extra_args = true;
      flushPending();
      continue;
    }

    auto offset = static_cast<int32_t>(i * kPointerSize);

    if (!arg.isGpRegister()) {
      flushPending();
      entry_block->allocateInstr(
          Opcode::kLoad,
          nullptr,
          OutPhyReg(arg, Operand::kDouble),
          Ind(args_reg, offset, Operand::kDouble));
      continue;
    }

    // defense in depth: we don't know this will use hardware load pair so
    // don't generate load pair if the registers overlap.
    if (arg == args_reg) {
      flushPending();
      entry_block->allocateInstr(
          Opcode::kLoad, nullptr, OutPhyReg(arg), Ind(args_reg, offset));
      continue;
    }

    if (kCanPairArgLoads && pending.has_value() && pending->second != arg) {
      JIT_DCHECK(
          offset == pending->first + kPointerSize,
          "pending arg load should be for the preceding slot");
      entry_block->allocateInstr(
          Opcode::kLoadPair,
          nullptr,
          OutPhyReg(pending->second),
          Imm{static_cast<uint64_t>(pending->first)},
          PhyReg{args_reg},
          PhyReg{arg});
      pending.reset();
      continue;
    }

    flushPending();
    pending = std::make_pair(offset, arg);
  }
  flushPending();
  if (has_extra_args) {
    // Point the extra_args register at the first argument passed on the stack,
    // as the static entry point does.
    auto first_extra = std::find(
        arg_locations.begin(), arg_locations.end(), PhyLocation::REG_INVALID);
    auto offset = static_cast<int32_t>(
        (first_extra - arg_locations.begin()) * kPointerSize);
    entry_block->allocateInstr(
        Opcode::kLea, nullptr, OutPhyReg(args_reg), Ind(args_reg, offset));
  }
}

UnresolvedJumpTable GenerateStaticTypeCheckBlocks(
    Function* lir_func,
    BasicBlock* entry_block,
    const std::vector<hir::TypedArgument>& typed_args,
    int num_args,
    codegen::Environ* env,
    asmjit::Label failure_label) {
  if (typed_args.empty()) {
    return {};
  }

  // Register assignments:
  //   ARGUMENT_REGS[1] — args array pointer (read-only)
  //   ARGUMENT_REGS[3] — defaulted arg count (read-only)
  //   TYPECHECK_SCRATCH_REG — main scratch register (free once dispatch is
  //     done; on Windows this is the defaulted-count register itself)
  //   INITIAL_EXTRA_ARGS_REG — type pointer for MRO search
  //   INITIAL_TSTATE_REG — MRO end pointer
  //   arch::reg_scratch_0_loc — compare scratch
  auto args_reg = codegen::ARGUMENT_REGS[1];
  auto defaulted_count_reg = codegen::ARGUMENT_REGS[3];
  auto tc_scratch = codegen::TYPECHECK_SCRATCH_REG;
  auto mro_type = codegen::INITIAL_EXTRA_ARGS_REG;
  auto mro_end = codegen::INITIAL_TSTATE_REG;
  auto scratch = codegen::arch::reg_scratch_0_loc;

  // Keep type objects alive.
  for (const auto& arg : typed_args) {
    env->addReference(BorrowedRef(arg.pytype));
  }

  // Allocate the dispatch block first so it is laid out before all type check
  // blocks. The reentry short jump targets this block and must reach it within
  // ±127 bytes.
  auto* dispatch_block = lir_func->allocateBasicBlock();

  // Allocate check blocks and their MRO blocks interleaved so each MRO loop
  // block immediately follows its corresponding check block in the layout.
  // check_blocks[0] corresponds to typed_args[checks.size()-1] (the last arg).
  std::vector<BasicBlock*> check_blocks;
  std::vector<BasicBlock*> mro_blocks;
  check_blocks.reserve(typed_args.size());
  mro_blocks.reserve(typed_args.size());
  for (size_t k = 0; k < typed_args.size(); k++) {
    check_blocks.push_back(lir_func->allocateBasicBlock());
    Py_ssize_t i = typed_args.size() - 1 - k;
    const auto& arg = typed_args[i];
    if (!arg.exact && (arg.threadSafeTpFlags() & Py_TPFLAGS_BASETYPE)) {
      mro_blocks.push_back(lir_func->allocateBasicBlock());
    } else {
      mro_blocks.push_back(nullptr);
    }
  }

  // Build the dispatch mapping: for each defaulted_arg_count value, determine
  // which check block to jump to (same logic as the original jump table).
  std::vector<std::pair<int, BasicBlock*>> dispatch_entries;
  JIT_DCHECK(check_blocks.size() > 0, "allocated above");
  BasicBlock* next_target = check_blocks[0];
  Py_ssize_t ci = typed_args.size() - 1;
  int dac = 0;
  // dispatch_targets[dac] = block to jump to for that defaulted count
  // We iterate like the original: for each dac, emit a jump to next_target,
  // then potentially advance next_target when we hit a checked arg boundary.
  while (dac < num_args) {
    dispatch_entries.emplace_back(dac, next_target);

    if (ci >= 0) {
      long local = typed_args[ci].locals_idx;
      if (num_args - dac - 1 == local) {
        if (ci == 0) {
          next_target = entry_block;
        } else {
          ci--;
          // check_blocks index: typed_args are checked last-to-first,
          // so check_blocks[k] corresponds to typed_args[size-1-k]
          JIT_DCHECK(
              check_blocks.size() > typed_args.size() - 1 - ci,
              "allocated above");
          next_target = check_blocks[typed_args.size() - 1 - ci];
        }
      }
    }
    dac++;
  }

  // Allocate a jump table in CodeRuntime (num_args + 1 entries for
  // defaulted_arg_count = 0 through num_args).
  auto* jump_table = env->code_rt->allocateTypeCheckJumpTable(num_args + 1);
  auto table_addr = reinterpret_cast<uint64_t>(jump_table);

  // Build the unresolved jump table for post-codegen resolution.
  UnresolvedJumpTable result;
  result.table = jump_table;
  result.dispatch_block = dispatch_block;
  for (const auto& [count, target] : dispatch_entries) {
    result.entries.emplace_back(count, target);
  }
  // Entry for all-defaulted case (dac == num_args → skip all checks).
  result.entries.emplace_back(num_args, entry_block);

  // Emit the dispatch block: index into jump table and indirect jump.
  emitAnnotation(dispatch_block, "Static type check dispatch");
  dispatch_block->allocateInstr(
      Opcode::kMove, nullptr, OutPhyReg(defaulted_count_reg), Imm{0});
  // Index the table through `scratch` rather than `tc_scratch`: on Windows the
  // two share a register with `defaulted_count_reg`, which is still live here.
  dispatch_block->allocateInstr(
      Opcode::kMove, nullptr, OutPhyReg(scratch), Imm(table_addr));
  dispatch_block->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg(scratch),
      Ind(scratch, defaulted_count_reg, 8, 0));
  dispatch_block->allocateInstr(Opcode::kBranch, nullptr, Ind(scratch));

  // --- Emit check blocks ---
  // check_blocks[k] checks typed_args[typed_args.size()-1-k]
  // (from last arg to first, matching original order).
  for (size_t k = 0; k < check_blocks.size(); k++) {
    Py_ssize_t i = typed_args.size() - 1 - k;
    auto* bb = check_blocks[k];
    const auto& arg = typed_args[i];

    // Determine the next_check target: success goes to the next check block,
    // or entry_block if this is the last check (i == 0).
    BasicBlock* next_check =
        (k + 1 < check_blocks.size()) ? check_blocks[k + 1] : entry_block;

    // Annotate this check block with the arg index and type name.
    {
      std::string label = fmt::format(
          "Type check: arg[{}] ({})", arg.locals_idx, arg.pytype->tp_name);
      if (!arg.exact && (arg.threadSafeTpFlags() & Py_TPFLAGS_BASETYPE)) {
        label += " (base type, MRO walk)";
      }
      emitAnnotation(bb, std::move(label));
    }

    // Load arg value from vectorcall array: tc_scratch = args[locals_idx]
    bb->allocateInstr(
        Opcode::kLoad,
        nullptr,
        OutPhyReg(tc_scratch),
        Ind(args_reg, static_cast<int32_t>(arg.locals_idx * 8)));

    // Load type: tc_scratch = tc_scratch->ob_type
    bb->allocateInstr(
        Opcode::kLoad,
        nullptr,
        OutPhyReg(tc_scratch),
        Ind(tc_scratch, static_cast<int32_t>(offsetof(PyObject, ob_type))));

    // If optional: check if None
    if (arg.optional) {
      auto none_type_val = reinterpret_cast<uint64_t>(Py_TYPE(Py_None));
      bb->allocateInstr(
          Opcode::kMove, nullptr, OutPhyReg(scratch), Imm(none_type_val));
      bb->allocateInstr(
          Opcode::kCmp, nullptr, PhyReg(tc_scratch), PhyReg(scratch));
      bb->allocateInstr(
          Opcode::kBranchCC, nullptr, Condition::kEqual, Lbl(next_check));
      bb->addSuccessor(next_check);
    }

    // Check exact type match: cmp tc_scratch, arg.pytype
    auto type_val = reinterpret_cast<uint64_t>(arg.pytype.get());
    bb->allocateInstr(
        Opcode::kMove, nullptr, OutPhyReg(scratch), Imm(type_val));
    bb->allocateInstr(
        Opcode::kCmp, nullptr, PhyReg(tc_scratch), PhyReg(scratch));
    bb->allocateInstr(
        Opcode::kBranchCC, nullptr, Condition::kEqual, Lbl(next_check));
    if (!arg.optional) {
      // Only add successor once
      bb->addSuccessor(next_check);
    }

    if (!arg.exact && (arg.threadSafeTpFlags() & Py_TPFLAGS_BASETYPE)) {
      // Need MRO walk. Branch to the MRO loop block.
      JIT_DCHECK(mro_blocks.size() > k, "allocated above");
      auto* mro_bb = mro_blocks[k];
      JIT_CHECK(mro_bb != nullptr, "Expected MRO block for check {}", k);

      // Setup: mro_type = type pointer
      bb->allocateInstr(
          Opcode::kMove, nullptr, OutPhyReg(mro_type), Imm(type_val));

      // tc_scratch = tc_scratch->tp_mro (load MRO tuple)
      bb->allocateInstr(
          Opcode::kLoad,
          nullptr,
          OutPhyReg(tc_scratch),
          Ind(tc_scratch,
              static_cast<int32_t>(offsetof(PyTypeObject, tp_mro))));

      // mro_end = tc_scratch->ob_size (tuple length)
      bb->allocateInstr(
          Opcode::kLoad,
          nullptr,
          OutPhyReg(mro_end),
          Ind(tc_scratch,
              static_cast<int32_t>(offsetof(PyVarObject, ob_size))));

      // tc_scratch = &tc_scratch->ob_item[0]
      bb->allocateInstr(
          Opcode::kAdd,
          nullptr,
          PhyReg(tc_scratch),
          Imm(static_cast<uint64_t>(offsetof(PyTupleObject, ob_item))));

      // mro_end = tc_scratch + mro_end * 8 (end pointer)
      bb->allocateInstr(
          Opcode::kLea,
          nullptr,
          OutPhyReg(mro_end),
          Ind(tc_scratch, mro_end, 8, 0));

      // Branch to MRO loop
      bb->allocateInstr(Opcode::kBranch, nullptr, Lbl(mro_bb));
      bb->addSuccessor(mro_bb);

      // --- MRO loop block ---
      // Loop: scratch = *tc_scratch; cmp scratch, mro_type; je next_check;
      //        tc_scratch += 8; cmp tc_scratch, mro_end; jne loop; jmp failure
      emitAnnotation(mro_bb, fmt::format("MRO walk: arg[{}]", arg.locals_idx));
      mro_bb->allocateInstr(
          Opcode::kLoad, nullptr, OutPhyReg(scratch), Ind(tc_scratch));
      mro_bb->allocateInstr(
          Opcode::kCmp, nullptr, PhyReg(scratch), PhyReg(mro_type));
      mro_bb->allocateInstr(
          Opcode::kBranchCC, nullptr, Condition::kEqual, Lbl(next_check));
      mro_bb->addSuccessor(next_check);

      mro_bb->allocateInstr(
          Opcode::kAdd,
          nullptr,
          PhyReg(tc_scratch),
          Imm(static_cast<uint64_t>(sizeof(PyObject*))));
      mro_bb->allocateInstr(
          Opcode::kCmp, nullptr, PhyReg(tc_scratch), PhyReg(mro_end));
      mro_bb->allocateInstr(
          Opcode::kBranchCC, nullptr, Condition::kNotEqual, Lbl(mro_bb));
      mro_bb->addSuccessor(mro_bb); // self-loop

      // Fall through to failure
      mro_bb->allocateInstr(Opcode::kBranch, nullptr, AsmLbl(failure_label));

    } else {
      // No MRO walk needed — type mismatch is a failure.
      bb->allocateInstr(Opcode::kBranch, nullptr, AsmLbl(failure_label));
    }
  }

  return result;
}

// Reserve the callee's shadow space for a call made from a prologue block.
// RSP is still at RBP there -- the body's frame is set up further down -- so
// those 32 bytes would otherwise be this frame's saved RBP and return address.
// Every prologue block exits through a `leave`, which restores RSP from RBP,
// so the reservation is never undone. A no-op where the ABI has no shadow
// space.
[[maybe_unused]] static void reserveShadowSpace(BasicBlock* block) {
  if constexpr (kBuildArch == Arch::kX86_64 && codegen::kShadowSpaceSize > 0) {
    constexpr auto sp_reg = codegen::arch::reg_stack_pointer_loc;
    block->allocateInstr(
        Opcode::kLea,
        nullptr,
        OutPhyReg{sp_reg},
        Ind(sp_reg, -codegen::kShadowSpaceSize));
  }
}

void GenerateArgcountCheckBlocks(
    Function* lir_func,
    const hir::Function* func,
    asmjit::Label correct_args_label,
    asmjit::Label prologue_exit) {
  bool returns_primitive_double = func->returnsPrimitiveDouble();
  BorrowedRef<PyCodeObject> code = func->code;
  bool have_varargs = code->co_flags & (CO_VARARGS | CO_VARKEYWORDS);
  bool will_check_argcount = !have_varargs && code->co_kwonlyargcount == 0;
  int num_args = func->numArgs();

  // Register assignments (vectorcall convention):
  //   ARGUMENT_REGS[0] — callable (PyObject*)
  //   ARGUMENT_REGS[1] — args array (PyObject**)
  //   ARGUMENT_REGS[2] — nargsf (Py_ssize_t, includes
  //   PY_VECTORCALL_ARGUMENTS_OFFSET) ARGUMENT_REGS[3] — kwnames (PyObject*
  //   tuple or nullptr)
  auto kwnames_reg = codegen::ARGUMENT_REGS[3];
  auto nargsf_reg = codegen::ARGUMENT_REGS[2];

  if (will_check_argcount) {
    // Two blocks:
    //   kw_dispatch: test kwnames → if null, branch to argcount_check;
    //                otherwise call rt::callWithKeywordArgs → exit.
    //   argcount_check: cmp nargsf with numArgs → if equal, branch to
    //                   next_block; otherwise call incorrect-argcount
    //                   helper → exit.
    auto* kw_dispatch = lir_func->allocateBasicBlock();
    auto* argcount_check = lir_func->allocateBasicBlock();

    // --- kw_dispatch ---
    emitAnnotation(kw_dispatch, "Keyword argument dispatch");

    kw_dispatch->allocateInstr(
        Opcode::kTest, nullptr, PhyReg{kwnames_reg}, PhyReg{kwnames_reg});
    kw_dispatch->allocateInstr(
        Opcode::kBranchCC, nullptr, Condition::kZero, Lbl{argcount_check});
    kw_dispatch->addSuccessor(argcount_check);

    reserveShadowSpace(kw_dispatch);
    kw_dispatch->allocateInstr(
        Opcode::kCall,
        nullptr,
        // Args are stack allocated in the simple version so only
        // use if we have a reasonable number of arguments.
        Imm{reinterpret_cast<uint64_t>(
            num_args < 30 ? rt::callWithKeywordArgsSimple
                          : rt::callWithKeywordArgs)});
    kw_dispatch->allocateInstr(Opcode::kBranch, nullptr, AsmLbl{prologue_exit});

    // --- argcount_check ---
    emitAnnotation(argcount_check, "Check if called with correct argcount");

    // 32-bit compare: nargsf (low 32 bits = actual argcount, upper bits
    // may contain PY_VECTORCALL_ARGUMENTS_OFFSET) vs numArgs.
    argcount_check->allocateInstr(
        Opcode::kCmp,
        nullptr,
        PhyReg{nargsf_reg, Operand::k32bit},
        Imm{static_cast<uint64_t>(num_args)});
    argcount_check->allocateInstr(
        Opcode::kBranchCC,
        nullptr,
        Condition::kEqual,
        AsmLbl{correct_args_label});

    // Wrong argcount: kwnames_reg already holds numArgs for the 4th arg.
    auto helper = returns_primitive_double
        ? reinterpret_cast<uint64_t>(rt::callWithIncorrectArgcountFPReturn)
        : reinterpret_cast<uint64_t>(rt::callWithIncorrectArgcount);
    if constexpr (kOS == OS::kWindows) {
      // On Windows x64, both helpers return 16-byte structs which causes the
      // ABI to use a hidden sret pointer in RCX, shifting all visible
      // arguments by one register position. Allocate temporary stack space,
      // shuffle arguments, call, then extract the two return values into the
      // registers that JITed code expects.
      // Stack layout (64 bytes, keeps 16-byte alignment):
      //   [RSP + 0x30] sret struct (16 bytes)
      //   [RSP + 0x28] padding
      //   [RSP + 0x20] 5th arg (argcount)
      //   [RSP + 0x00] shadow space (32 bytes)
      constexpr int kSretFrameSize = 64;
      constexpr int kSretStructOffset = 0x30;
      auto sp_reg = codegen::arch::reg_stack_pointer_loc;

      argcount_check->allocateInstr(
          Opcode::kLea,
          nullptr,
          OutPhyReg{sp_reg},
          Ind(sp_reg, -kSretFrameSize));

      // Store argcount (5th arg) at [RSP + 0x20].
      argcount_check->allocateInstr(
          Opcode::kStore, nullptr, OutInd(sp_reg, 0x20), PhyReg{kwnames_reg});

      // Shuffle args to make room for the sret pointer in RCX.
      // Before: RCX=func, RDX=args, R8=nargsf, R9=numArgs
      // After:  RCX=sret, RDX=func, R8=args, R9=nargsf, [RSP+0x20]=numArgs
      argcount_check->allocateInstr(
          Opcode::kMove,
          nullptr,
          OutPhyReg{codegen::ARGUMENT_REGS[3]},
          PhyReg{codegen::ARGUMENT_REGS[2]});
      argcount_check->allocateInstr(
          Opcode::kMove,
          nullptr,
          OutPhyReg{codegen::ARGUMENT_REGS[2]},
          PhyReg{codegen::ARGUMENT_REGS[1]});
      argcount_check->allocateInstr(
          Opcode::kMove,
          nullptr,
          OutPhyReg{codegen::ARGUMENT_REGS[1]},
          PhyReg{codegen::ARGUMENT_REGS[0]});

      argcount_check->allocateInstr(
          Opcode::kLea,
          nullptr,
          OutPhyReg{codegen::ARGUMENT_REGS[0]},
          Ind(sp_reg, kSretStructOffset));

      argcount_check->allocateInstr(Opcode::kCall, nullptr, Imm{helper});

      if (returns_primitive_double) {
        argcount_check->allocateInstr(
            Opcode::kLoad,
            nullptr,
            OutPhyReg{codegen::arch::reg_double_return_loc, Operand::kDouble},
            Ind(sp_reg, kSretStructOffset, Operand::kDouble));
        argcount_check->allocateInstr(
            Opcode::kLoad,
            nullptr,
            OutPhyReg{
                codegen::arch::reg_double_auxilary_return_loc,
                Operand::kDouble},
            Ind(sp_reg, kSretStructOffset + 8, Operand::kDouble));
      } else {
        argcount_check->allocateInstr(
            Opcode::kLoad,
            nullptr,
            OutPhyReg{codegen::arch::reg_general_return_loc},
            Ind(sp_reg, kSretStructOffset));
        argcount_check->allocateInstr(
            Opcode::kLoad,
            nullptr,
            OutPhyReg{codegen::arch::reg_general_auxilary_return_loc},
            Ind(sp_reg, kSretStructOffset + 8));
      }
    } else {
      argcount_check->allocateInstr(Opcode::kCall, nullptr, Imm{helper});
    }
    argcount_check->allocateInstr(
        Opcode::kBranch, nullptr, AsmLbl{prologue_exit});

  } else {
    // have_varargs or kwonlyargcount > 0: always dispatch through the
    // keyword helper (it handles *args, **kwargs, keyword-only args, etc.).
    auto* kw_dispatch = lir_func->allocateBasicBlock();

    emitAnnotation(kw_dispatch, "Keyword argument dispatch (varargs/kwonly)");

    reserveShadowSpace(kw_dispatch);
    kw_dispatch->allocateInstr(
        Opcode::kCall,
        nullptr,
        Imm{reinterpret_cast<uint64_t>(rt::callWithKeywordArgs)});
    kw_dispatch->allocateInstr(Opcode::kBranch, nullptr, AsmLbl{prologue_exit});
  }
}

void GenerateFrameEvaluatorCheckBlock(
    Function* lir_func,
    _PyFrameEvalFunction* eval_frame_slot,
    _PyFrameEvalFunction own_eval_frame,
    asmjit::Label not_hooked) {
  auto* block = lir_func->allocateBasicBlock();
  emitAnnotation(block, "Frame evaluator check");

  // Neither register carries a vectorcall argument; those must reach the tail
  // call intact.
  auto eval_frame = codegen::arch::reg_scratch_0_loc;
  auto scratch = codegen::INITIAL_TSTATE_REG;

  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{eval_frame},
      Imm{reinterpret_cast<uint64_t>(eval_frame_slot)});
  block->allocateInstr(
      Opcode::kLoad, nullptr, OutPhyReg{eval_frame}, Ind(eval_frame));

  // We only check for own eval frame here. We always hook it when the JIT
  // is enabled so it's either ours or someone elses.
  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{scratch},
      Imm{reinterpret_cast<uint64_t>(own_eval_frame)});
  block->allocateInstr(
      Opcode::kCmp, nullptr, PhyReg{eval_frame}, PhyReg{scratch});
  block->allocateInstr(
      Opcode::kBranchCC, nullptr, Condition::kEqual, AsmLbl{not_hooked});

  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{scratch},
      Imm{reinterpret_cast<uint64_t>(rt::callThroughFrameEvaluator)});
  block->allocateInstr(Opcode::kBranch, nullptr, PhyReg{scratch});
}

void GenerateFunctionEntryBlock(Function* lir_func) {
  auto* block = lir_func->allocateBasicBlock();

  // No annotation needed — translatePrologue adds "Set up frame pointer".
  block->allocateInstr(Opcode::kPrologue, nullptr);
}

// Call `helper`, rt::callStaticallyWithPrimitiveSignature[FP], with the
// vectorcall arguments still in their registers and `prim_args_info` as the
// fifth, leaving the helper's two-register result in the return registers.
static void emitPrimitiveSignatureCall(
    BasicBlock* block,
    uint64_t helper,
    PyObject* prim_args_info,
    [[maybe_unused]] bool returns_primitive_double) {
#if defined(CINDER_X86_64) && defined(_WIN32)
  // Both helpers return 16-byte structs, which the ABI returns through a
  // hidden sret pointer in RCX. That shifts every visible argument one
  // register along, so kwnames and the _PyTypedArgsInfo* no longer fit in
  // registers at all. Allocate temporary stack space, shuffle, call, then
  // extract the two return values into the registers JITed code expects.
  // Stack layout (64 bytes, keeps 16-byte alignment):
  //   [RSP + 0x30] sret struct (16 bytes)
  //   [RSP + 0x28] 6th arg (_PyTypedArgsInfo*)
  //   [RSP + 0x20] 5th arg (kwnames)
  //   [RSP + 0x00] shadow space (32 bytes)
  constexpr int kSretFrameSize = 64;
  constexpr int kSretStructOffset = 0x30;
  auto sp_reg = codegen::arch::reg_stack_pointer_loc;
  auto scratch = codegen::arch::reg_scratch_0_loc;

  block->allocateInstr(
      Opcode::kLea, nullptr, OutPhyReg{sp_reg}, Ind(sp_reg, -kSretFrameSize));

  // Spill the two stack arguments before the shuffle overwrites kwnames.
  block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd(sp_reg, 0x20),
      PhyReg{codegen::ARGUMENT_REGS[3]});
  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{scratch},
      Imm{reinterpret_cast<uint64_t>(prim_args_info)});
  block->allocateInstr(
      Opcode::kStore, nullptr, OutInd(sp_reg, 0x28), PhyReg{scratch});

  // Before: RCX=func, RDX=args, R8=nargsf, R9=kwnames
  // After:  RCX=sret, RDX=func, R8=args, R9=nargsf
  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::ARGUMENT_REGS[3]},
      PhyReg{codegen::ARGUMENT_REGS[2]});
  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::ARGUMENT_REGS[2]},
      PhyReg{codegen::ARGUMENT_REGS[1]});
  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::ARGUMENT_REGS[1]},
      PhyReg{codegen::ARGUMENT_REGS[0]});
  block->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg{codegen::ARGUMENT_REGS[0]},
      Ind(sp_reg, kSretStructOffset));

  block->allocateInstr(Opcode::kCall, nullptr, Imm{helper});

  if (returns_primitive_double) {
    block->allocateInstr(
        Opcode::kLoad,
        nullptr,
        OutPhyReg{codegen::arch::reg_double_return_loc, Operand::kDouble},
        Ind(sp_reg, kSretStructOffset, Operand::kDouble));
    block->allocateInstr(
        Opcode::kLoad,
        nullptr,
        OutPhyReg{
            codegen::arch::reg_double_auxilary_return_loc, Operand::kDouble},
        Ind(sp_reg, kSretStructOffset + 8, Operand::kDouble));
  } else {
    block->allocateInstr(
        Opcode::kLoad,
        nullptr,
        OutPhyReg{codegen::arch::reg_general_return_loc},
        Ind(sp_reg, kSretStructOffset));
    block->allocateInstr(
        Opcode::kLoad,
        nullptr,
        OutPhyReg{codegen::arch::reg_general_auxilary_return_loc},
        Ind(sp_reg, kSretStructOffset + 8));
  }
#else
  // Load _PyTypedArgsInfo* into ARGUMENT_REGS[4].
  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::ARGUMENT_REGS[4]},
      Imm{reinterpret_cast<uint64_t>(prim_args_info)});

  block->allocateInstr(Opcode::kCall, nullptr, Imm{helper});
#endif
}

void GeneratePrimitiveArgsPrologueBlock(
    Function* lir_func,
    PyObject* prim_args_info,
    bool returns_primitive_double,
    asmjit::Label prologue_exit) {
  // The primitive-args prologue passes the _PyTypedArgsInfo* as the 5th
  // argument to the appropriate rt::callStaticallyWithPrimitiveSignature
  // helper, then exits. If the helper decides the call can proceed
  // statically, it returns to the reentry point; otherwise it handles the
  // call itself and the prologue_exit stub tears down the frame and returns.
  auto* block = lir_func->allocateBasicBlock();

  emitAnnotation(block, "Primitive args prologue");

  auto helper = returns_primitive_double
      ? reinterpret_cast<uint64_t>(rt::callStaticallyWithPrimitiveSignatureFP)
      : reinterpret_cast<uint64_t>(rt::callStaticallyWithPrimitiveSignature);
  emitPrimitiveSignatureCall(
      block, helper, prim_args_info, returns_primitive_double);

  // The helper either handled the call (result in return register) and we
  // exit, or it set up args for the normal path and we fall through.
  // Since the original code unconditionally calls generateFunctionExit()
  // after the call, we branch to prologue_exit.
  block->allocateInstr(Opcode::kBranch, nullptr, AsmLbl{prologue_exit});
}

void GenerateBoxedReturnWrapperBlocks(
    Function* lir_func,
    hir::Type return_type,
    asmjit::Label& generic_entry,
    asmjit::Label& wrapper_exit) {
  using codegen::ARGUMENT_REGS;
  namespace arch = codegen::arch;

  bool returns_double = return_type <= TCDouble;
  auto aux_return_reg = arch::reg_general_auxilary_return_loc;
  auto ret64 = arch::reg_general_return_loc;

#if defined(CINDER_X86_64)
  PhyLocation ret8 = codegen::AL;
  PhyLocation ret16 = codegen::AX;
  [[maybe_unused]] PhyLocation ret32 = codegen::EAX;
#elif defined(CINDER_AARCH64)
  PhyLocation ret8 = codegen::W0;
  PhyLocation ret16 = codegen::W0;
  [[maybe_unused]] PhyLocation ret32 = codegen::W0;
#endif

  auto* wrapper_entry = lir_func->allocateBasicBlock();
  auto* box_block = lir_func->allocateBasicBlock();

  // --- wrapper_entry ---
  emitAnnotation(wrapper_entry, "Boxed return wrapper");

  // Set up a minimal frame for the wrapper itself.
  wrapper_entry->allocateInstr(Opcode::kPrologue, nullptr);

#if defined(CINDER_X86_64) && defined(_WIN32)
  // The box function below is a C function entitled to a shadow space, which
  // without this would be the saved RBP and return address this frame's
  // `leave; ret` reads back. 32 bytes keeps RSP 16-byte aligned, and
  // `wrapper_exit` restores it from RBP, so it is never undone.
  wrapper_entry->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg{arch::reg_stack_pointer_loc},
      Ind(arch::reg_stack_pointer_loc, -codegen::kShadowSpaceSize));
#endif

  // Call the inner JIT function.
  wrapper_entry->allocateInstr(Opcode::kCall, nullptr, AsmLbl{generic_entry});

  // Check the success flag. For integer returns this is in EDX/W1; for
  // double returns it is in XMM1/D1 (move it to a GP register first).
  if (returns_double) {
    wrapper_entry->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{aux_return_reg},
        PhyReg{arch::reg_double_auxilary_return_loc, Operand::kDouble});
  }

  auto test_size = returns_double ? Operand::k64bit : Operand::k32bit;
  wrapper_entry->allocateInstr(
      Opcode::kTest,
      nullptr,
      PhyReg{aux_return_reg, test_size},
      PhyReg{aux_return_reg, test_size});
  wrapper_entry->allocateInstr(
      Opcode::kBranchCC, nullptr, Condition::kNotZero, Lbl{box_block});
  wrapper_entry->addSuccessor(box_block);

  // Error path: for doubles, zero out RAX/X0 (integer error path already
  // has the correct NULL in RAX from the inner function).
  if (returns_double) {
    wrapper_entry->allocateInstr(
        Opcode::kMove, nullptr, OutPhyReg{ret64}, Imm{0});
  }
  wrapper_entry->allocateInstr(Opcode::kBranch, nullptr, AsmLbl{wrapper_exit});

  // --- box_block ---
  emitAnnotation(box_block, "Box primitive return value");

  // Determine the box function and any sign/zero extension needed to
  // move the return value into the first argument register.

  uint64_t box_func;
  if (returns_double) {
    // XMM0/D0 already holds the double; the box function reads it from there.
    box_func = reinterpret_cast<uint64_t>(PyFloat_FromDouble);
  } else if (return_type <= TCBool) {
    box_func = reinterpret_cast<uint64_t>(PyBool_FromLong);
  } else if (return_type <= TCUnsigned) {
    box_func = reinterpret_cast<uint64_t>(PyLong_FromSize_t);
  } else if (return_type <= TCSigned) {
    box_func = reinterpret_cast<uint64_t>(PyLong_FromSsize_t);
  } else {
    JIT_THROW(
        "Unsupported primitive return type {} can't be boxed", return_type);
  }

// Python 3.14 has better functions for handling 32-bit and 64-bit integers.
#if PY_VERSION_HEX >= 0x030E0000
  if (return_type <= TCInt32) {
    box_func = reinterpret_cast<uint64_t>(PyLong_FromInt32);
  } else if (return_type <= TCUInt32) {
    box_func = reinterpret_cast<uint64_t>(PyLong_FromUInt32);
  } else if (return_type <= TCInt64) {
    box_func = reinterpret_cast<uint64_t>(PyLong_FromInt64);
  } else if (return_type <= TCUInt64) {
    box_func = reinterpret_cast<uint64_t>(PyLong_FromUInt64);
  }
#endif

  // Move the primitive result from the return register (RAX/X0) to the
  // first argument register (RDI on x86-64, X0 on aarch64).
  // On aarch64 return reg == arg reg, so 32/64-bit types need no move.
  auto arg0 = ARGUMENT_REGS[0];
  if (return_type <= TCBool) {
    box_block->allocateInstr(
        Opcode::kZext,
        nullptr,
        OutPhyReg{arg0, DataType::k64bit},
        PhyReg{ret8, DataType::k8bit});
  } else if (return_type <= TCInt8 || return_type <= TCUInt8) {
    box_block->allocateInstr(
        return_type <= TCInt8 ? Opcode::kSext : Opcode::kZext,
        nullptr,
        OutPhyReg{arg0, DataType::k64bit},
        PhyReg{ret8, DataType::k8bit});
  } else if (return_type <= TCInt16 || return_type <= TCUInt16) {
    box_block->allocateInstr(
        return_type <= TCInt16 ? Opcode::kSext : Opcode::kZext,
        nullptr,
        OutPhyReg{arg0, DataType::k64bit},
        PhyReg{ret16, DataType::k16bit});
  } else if (return_type <= TCInt32) {
    box_block->allocateInstr(
        Opcode::kSext,
        nullptr,
        OutPhyReg{arg0, DataType::k64bit},
        PhyReg{ret32, DataType::k32bit});
  } else if (return_type <= TCUInt32) {
    // Skippable when the registers already match, except on aarch64 pre-3.14:
    // there arg0 == ret64, but PyLong_FromSize_t reads all 64 bits and AAPCS64
    // leaves the upper half of a 32-bit return unspecified, so we must still
    // clear it.
    bool needs_extend =
        PY_VERSION_HEX < 0x030E0000 && kBuildArch == Arch::kAarch64;
    if (arg0 != ret64 || needs_extend) {
      box_block->allocateInstr(
          Opcode::kZext,
          nullptr,
          OutPhyReg{arg0, DataType::k64bit},
          PhyReg{ret32, DataType::k32bit});
    }
  } else if (return_type <= (TCInt64 | TCUInt64) && arg0 != ret64) {
    box_block->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{arg0, DataType::k64bit},
        PhyReg{ret64, DataType::k64bit});
  }

  box_block->allocateInstr(Opcode::kCall, nullptr, Imm{box_func});
  box_block->allocateInstr(Opcode::kBranch, nullptr, AsmLbl{wrapper_exit});
}

void LIRGenerator::generateExitBlocks() {
  if (!is_gen_) {
    auto* block = lir_func_->allocateBasicBlock();
    exit_block_ = block;

    // func_->code may be null in unit tests that parse HIR directly.
    if (func_->code == nullptr) {
      exit_phi_ = block->allocateInstr(
          Opcode::kPhi, nullptr, OutVReg{DataType::kObject});
      epilogue_end_ =
          block->allocateInstr(Opcode::kEpilogueEnd, nullptr, VReg{exit_phi_});
      return;
    }

    BasicBlockBuilder bbb{env_, lir_func_};
    bbb.switchBlock(block);

    auto ret_data_type = hirTypeToDataType(func_->return_type);
    exit_phi_ = bbb.appendInstr(OutVReg{ret_data_type}, Opcode::kPhi);

    // Unlink frame before epilogue. Non-generators always unlink.
    bool has_freevars = func_->code != nullptr && func_->code->co_nfreevars > 0;
    PyObject* executable;
    std::optional<destructor> exec_dtor;
#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
    executable = env_->reifier;
    exec_dtor = Py_TYPE(executable)->tp_dealloc;
#else
    executable = reinterpret_cast<PyObject*>(func_->code.get());
    exec_dtor = PyCode_Type.tp_dealloc;
#endif
    switch (func_->frame_mode) {
      case FrameMode::kFramed:
        emitUnlinkFrame(
            bbb,
            has_freevars,
            is_gen_,
            env_->asm_func,
            executable,
            func_->executable_is_immortal,
            exec_dtor);
        break;
      case FrameMode::kLazyRoot:
        // The root frame isn't linked.
        break;
      case FrameMode::kHiddenRoot:
        emitUnlinkHiddenRootFrame(bbb, executable, exec_dtor);
        break;
    }

    // EpilogueEnd goes on the builder's current block which may differ
    // from exit_block_ when inline code created additional blocks.
    BasicBlock* epilogue_block = bbb.curBlock();
    emitAnnotation(epilogue_block, "Epilogue");
    epilogue_end_ = bbb.appendInstr(Opcode::kEpilogueEnd, VReg{exit_phi_});
    if (epilogue_block != exit_block_) {
      exit_epilogue_ = epilogue_block;
    }
    return;
  }

  // For generators, create exit blocks:
  //   exit_block_: phi for return value + branch
  //   exit_epilogue_: phi merging return and yield values + unlink + epilogue
  //
  // Marking the generator complete happens earlier, at the EndGeneratorFrame
  // that precedes each Return, so that the teardown Decrefs run against a
  // finished generator.
  auto ret_data_type = hirTypeToDataType(func_->return_type);

  auto* block = lir_func_->allocateBasicBlock();
  exit_block_ = block;

  // Phi for the return value entering this block.
  exit_phi_ =
      block->allocateInstr(Opcode::kPhi, nullptr, OutVReg{ret_data_type});

  // Returning from a generator, it is now complete.
  // 3.12+: load gen pointer from GenDataFooter, then store gi_frame_state
  auto* gen_ptr = block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutVReg{},
      Ind{env_->frame_base.frameBase(),
          static_cast<int32_t>(offsetof(GenDataFooter, gen))});

  auto* gi_store = block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd{
          gen_ptr, static_cast<int32_t>(offsetof(PyGenObject, gi_frame_state))},
      Imm{static_cast<uint64_t>(
#if PY_VERSION_HEX >= 0x030F0000
              FRAME_CLEARED
#else
              FRAME_COMPLETED
#endif
              ),
          DataType::k8bit});
  static_assert(sizeof(PyGenObject::gi_frame_state) == 1);
  gi_store->output()->setDataType(DataType::k8bit);

  // Branch from exit_block_ to exit_epilogue_.
  block->allocateInstr(Opcode::kReturn, nullptr);

  // Create the shared epilogue block for generators.
  exit_epilogue_ = lir_func_->allocateBasicBlock();
  exit_epilogue_edge_ = block->addSuccessor(exit_epilogue_);

  // Phi merging return values (from exit_block_) and yield values.
  epilogue_phi_ = exit_epilogue_->allocateInstr(
      Opcode::kPhi, nullptr, OutVReg{ret_data_type});

  block = exit_epilogue_;

  // Restore the stack frame base after unlinking the heap frame.
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{env_->frame_base.frameBase()},
      Ind{env_->frame_base.frameBase(),
          static_cast<int32_t>(offsetof(GenDataFooter, originalFramePointer))});

  epilogue_end_ =
      block->allocateInstr(Opcode::kEpilogueEnd, nullptr, VReg{epilogue_phi_});
}

void LIRGenerator::analyzeCopies() {
  // Find all HIR instructions in the input that would end with a copy, and
  // assign their output the same vreg as the input, effectively performing
  // copy propagation during lowering.
  //
  // We should really be emitting copies during lowering and eliminating them
  // after the fact, to keep this information localized to the lowering code.

  for (auto& block : func_->cfg.blocks) {
    for (auto& instr : block) {
      // Cast doesn't have to be a special case once it deopts and always
      // returns its input.
      if (instr.numOutputs() > 0 && !instr.isCast() &&
          hir::isPassthrough(instr)) {
        env_->copy_propagation_map.emplace(instr.output(), instr.getOperand(0));
      }
    }
  }
}

std::unique_ptr<jit::lir::Function> LIRGenerator::translateFunction() {
  analyzeCopies();

  auto function = std::make_unique<jit::lir::Function>(func_);
  lir_func_ = function.get();

  // generate entry block and exit block
  entry_block_ = generateEntryBlock();

#if defined(CINDER_AARCH64) && defined(ENABLE_LIGHTWEIGHT_FRAMES)
  // Compute the caller FrameState and active code object at each block's entry
  // by walking the CFG. Needed because blocks inside an inlined function may
  // not contain BeginInlinedFunction themselves (they're reached via branches).
  struct BlockInlineCtx {
    const hir::FrameState* caller_fs{nullptr};
    BorrowedRef<PyCodeObject> code{nullptr};
  };
  UnorderedMap<const hir::BasicBlock*, BlockInlineCtx> block_inline_ctx;
  if (func_->code != nullptr) {
    auto hir_entry_block = getHIRFunction()->cfg.entry_block;
    std::vector<const hir::BasicBlock*> bfs;
    bfs.push_back(hir_entry_block);
    block_inline_ctx[hir_entry_block] = {nullptr, func_->code};
    for (size_t bi = 0; bi < bfs.size(); ++bi) {
      const auto* block = bfs[bi];
      auto ctx = block_inline_ctx[block];
      for (const auto& instr : *block) {
        if (instr.opcode() == hir::Opcode::kBeginInlinedFunction) {
          auto bif = &instr.as<BeginInlinedFunction>();
          ctx.caller_fs = bif->callerFrameState();
          ctx.code = bif->code();
        } else if (instr.opcode() == hir::Opcode::kEndInlinedFunction) {
          if (ctx.caller_fs != nullptr) {
            ctx.code = ctx.caller_fs->code;
            ctx.caller_fs = ctx.caller_fs->parent;
          } else {
            ctx.code = nullptr;
          }
        }
      }
      auto term = block->getTerminator();
      for (int s = 0, ns = term->numEdges(); s < ns; s++) {
        auto succ = term->successor(s);
        auto [it, inserted] = block_inline_ctx.insert({succ, ctx});
        if (inserted) {
          bfs.push_back(succ);
        } else {
          JIT_DCHECK(
              block_inline_ctx[succ].caller_fs == ctx.caller_fs &&
                  block_inline_ctx[succ].code == ctx.code,
              "inconsistent inline context");
        }
      }
    }
  }
#endif

  UnorderedMap<const hir::BasicBlock*, TranslatedBlock> bb_map;
  IncomingEdgesByPredecessor incoming_edges;
  std::vector<const hir::BasicBlock*> translated;
  auto translate_block = [&](const hir::BasicBlock* hir_bb) {
#if defined(CINDER_AARCH64) && defined(ENABLE_LIGHTWEIGHT_FRAMES)
    auto it = block_inline_ctx.find(hir_bb);
    const hir::FrameState* entry_fs =
        it != block_inline_ctx.end() ? it->second.caller_fs : nullptr;
    BorrowedRef<PyCodeObject> entry_code =
        it != block_inline_ctx.end() ? it->second.code : nullptr;
    bb_map.emplace(
        hir_bb, translateOneBasicBlock(hir_bb, entry_fs, entry_code));
#else
    bb_map.emplace(hir_bb, translateOneBasicBlock(hir_bb));
#endif
    translated.emplace_back(hir_bb);
  };

  // Translate all reachable blocks.
  auto hir_entry = getHIRFunction()->cfg.entry_block;
  translate_block(hir_entry);
  for (size_t i = 0; i < translated.size(); ++i) {
    auto hir_term = translated[i]->getTerminator();
    for (int succ = 0, num_succs = hir_term->numEdges(); succ < num_succs;
         succ++) {
      auto hir_succ = hir_term->successor(succ);
      if (bb_map.contains(hir_succ)) {
        continue;
      }
      translate_block(hir_succ);
    }
  }

  generateExitBlocks();

  // Track the exit block explicitly so the block sorter doesn't have to
  // rely on it being basic_blocks_.back().
  lir_func_->setExitBlock(exit_epilogue_ ? exit_epilogue_ : exit_block_);

  // Connect all successors.
  BasicBlockBuilder phi_bbb{env_, lir_func_};
  frame_setup_block_->addSuccessor(bb_map[hir_entry].first);
  for (auto hir_bb : translated) {
    auto hir_term = hir_bb->getTerminator();
    auto last_bb = bb_map[hir_bb].last;
    switch (hir_term->opcode()) {
      case hir::Opcode::kBranch: {
        auto branch = &hir_term->as<Branch>();
        auto target_lir_bb = bb_map[branch->target()].first;
        incoming_edges[hir_bb].push_back(last_bb->addSuccessor(target_lir_bb));
        break;
      }
      case hir::Opcode::kCondBranch:
      case hir::Opcode::kCondBranchCheckType:
      case hir::Opcode::kCondBranchIterNotDone: {
        auto condbranch = &hir_term->as<CondBranchBase>();
        auto target_lir_true_bb = bb_map[condbranch->true_bb()].first;
        auto target_lir_false_bb = bb_map[condbranch->false_bb()].first;
        auto& incoming_edge = incoming_edges[hir_bb];
        incoming_edge.push_back(last_bb->addSuccessor(target_lir_true_bb));
        incoming_edge.push_back(last_bb->addSuccessor(target_lir_false_bb));
        last_bb->getLastInstr()->allocateLabelInput(target_lir_true_bb);
        last_bb->getLastInstr()->allocateLabelInput(target_lir_false_bb);
        break;
      }
      case hir::Opcode::kReturn: {
        IncomingEdge incoming_edge = last_bb->addSuccessor(exit_block_);
        auto* ret = &hir_term->as<Return>();
        return_edges_.emplace_back(
            last_bb, phi_bbb.getDefInstr(ret->getOperand(0)), incoming_edge);
        break;
      }
      default:
        break;
    }
  }

  if (return_edges_.empty()) {
    if (is_gen_) {
      JIT_CHECK(
          exit_epilogue_edge_.has_value(),
          "Generator exit epilogue edge is not connected");
      exit_epilogue_->removePredecessor(exit_epilogue_edge_->incomingSlot());
      exit_epilogue_edge_.reset();
    } else {
      JIT_CHECK(
          epilogue_end_->getNumInputs() == 1, "Expected epilogue return value");
      epilogue_end_->removeInput(0);
    }
    exit_block_->removeInstr(exit_block_->iterator_to(exit_phi_));
    exit_phi_ = nullptr;
  }

  // Wire up exit phis.
  auto addExitPhiInput = [&](Instruction* phi, const ExitEdge& edge) {
    JIT_THROW_IF(
        !edge.incoming_edge.has_value(),
        "Exit edge from block {} is not connected",
        edge.block->id());

    phi->addPhiInput(*edge.incoming_edge, edge.value);
  };

  // Connect yield exit blocks to the epilogue.
  BasicBlock* yield_target = exit_epilogue_ ? exit_epilogue_ : exit_block_;
  for (auto& edge : yield_exit_edges_) {
    edge.incoming_edge = edge.block->addSuccessor(yield_target);
  }

  // Add resume blocks as phantom successors of their yield blocks.
  // These must be added AFTER the exit epilogue successors above so that
  // the exit epilogue is successors.front() — resolveEdges relies on this
  // ordering to resolve the correct edge.
  JIT_CHECK(
      yield_exit_edges_.size() == resume_blocks_.size(),
      "yield_exit_edges_ and resume_blocks_ must correspond 1:1");
  for (size_t i = 0; i < yield_exit_edges_.size(); i++) {
    yield_exit_edges_[i].block->addSuccessor(resume_blocks_[i]);
  }

  // Populate exit_block_ phi with return values (and yield values if no
  // epilogue).
  for (auto& edge : return_edges_) {
    addExitPhiInput(exit_phi_, edge);
  }
  if (epilogue_phi_ == nullptr) {
    for (auto& edge : yield_exit_edges_) {
      addExitPhiInput(exit_phi_, edge);
    }
  }

  // For generators, populate exit_epilogue_ phi with values from both
  // the return path (exit_block_) and yield exit blocks.
  if (epilogue_phi_ != nullptr) {
    if (exit_epilogue_edge_.has_value()) {
      epilogue_phi_->addPhiInput(*exit_epilogue_edge_, exit_phi_);
    }
    for (auto& edge : yield_exit_edges_) {
      addExitPhiInput(epilogue_phi_, edge);
    }
  }

  resolvePhiOperands(bb_map, incoming_edges);

  // For generators, create a placeholder resume entry block. This block
  // dispatches to resume targets via indirect jump (populated post-regalloc
  // by PopulateResumeEntryBlock). The dispatch does not carry SSA values, so
  // it is not connected to the resume blocks in the pre-regalloc CFG.
  // Every generator needs this common entry address for runtime resume
  // dispatch, independently of the per-yield resume targets.
  if (is_gen_) {
    auto* resume_entry = lir_func_->allocateBasicBlock();
    // Remove from basic_blocks_ immediately — this is a placeholder block
    // that will be populated post-regalloc by PopulateResumeEntryBlock and
    // re-inserted in generateCode() before emission. It must not participate
    // in pre-regalloc block ordering or be mistaken for the function exit.
    auto& bbs = lir_func_->basicBlocks();
    bbs.erase(std::remove(bbs.begin(), bbs.end(), resume_entry), bbs.end());
    lir_func_->setResumeEntryBlock(resume_entry);
  }

  return function;
}

void LIRGenerator::appendMoveFromSecondReturnReg(
    BasicBlockBuilder& bbb,
    hir::Register* dst) {
  bbb.appendInstr(
      dst,
      Opcode::kMove,
      PhyReg{
          dst->type() <= hir::TCDouble
              ? codegen::arch::reg_double_auxilary_return_loc
              : codegen::arch::reg_general_auxilary_return_loc,
          hirTypeToDataType(dst->type())});
}

void LIRGenerator::appendGuardAlwaysFail(
    BasicBlockBuilder& bbb,
    const hir::DeoptBase& hir_instr) {
  auto deopt_id = bbb.makeDeoptMetadata();
  Instruction* instr = bbb.appendInstr(
      Opcode::kGuard,
      Imm{InstrGuardKind::kAlwaysFail},
      Imm{deopt_id},
      Imm{0},
      Imm{0});
  addLiveRegOperands(bbb, instr, hir_instr);
}

void LIRGenerator::addLiveRegOperands(
    BasicBlockBuilder& bbb,
    Instruction* instr,
    const hir::DeoptBase& hir_instr) {
  DeoptLiveRegFilter live_reg_filter{hir_instr};
  auto& regstates = hir_instr.liveRegs();
  for (const auto& reg_state : regstates) {
    if (!live_reg_filter.isUsed(reg_state)) {
      continue;
    }
    hir::Register* reg = reg_state.reg;
    instr->addOperands(VReg{bbb.getDefInstr(reg)});
  }
}

Instruction* LIRGenerator::createCallSiteLiveValuesInstr(
    BasicBlockBuilder& bbb,
    const hir::CallSiteLiveValuesBase& hir_instr) {
  Instruction* live_values_instr = bbb.appendInstr(Opcode::kCallSiteLiveValues);
  for (const auto& reg_state : hir_instr.liveRegs()) {
    Instruction* def = bbb.getDefInstr(reg_state.reg);
    JIT_CHECK(
        def != nullptr,
        "No LIR definition for callsite live reg {}",
        *reg_state.reg);
    live_values_instr->addOperands(VReg{def});
  }
  return live_values_instr;
}

void LIRGenerator::storeActiveDeoptIndex(
    BasicBlockBuilder& bbb,
    std::size_t deopt_idx) {
#if defined(Py_GIL_DISABLED)
  if (deopt_idx_addr_ != nullptr) {
    bbb.appendInstr(
        OutInd{deopt_idx_addr_, 0},
        Opcode::kStore,
        Imm{deopt_idx, DataType::k64bit});
  }
#else
  (void)bbb;
  (void)deopt_idx;
#endif
}

void LIRGenerator::registerCallSiteLiveValues(
    Instruction* call_instr,
    const CallSiteLiveValueData& data) {
  auto [it, inserted] = env_->callsite_live_value_metadata.emplace(
      call_instr,
      codegen::Environ::CallSiteLiveValueMetadata{
          data.deopt_meta_index, data.live_values_instr});
  JIT_CHECK(inserted, "Callsite live-value metadata registered twice");
}

Instruction* LIRGenerator::appendArgsArray(
    BasicBlockBuilder& bbb,
    std::span<hir::Register* const> values,
    size_t scratch_slots,
    bool strip_tags) {
  const size_t num_values = values.size();
  const size_t num_words = num_values + scratch_slots;

  Instruction* args_ptr = nullptr;
  if (num_words != 0) {
    const int aligned_size =
        static_cast<int>((num_words * kPointerSize + 15) & ~15);
    env_->call_array_size = std::max(env_->call_array_size, aligned_size);
    Instruction* reserved = bbb.appendInstr(
        OutVReg{Operand::k64bit},
        Opcode::kReserveStack,
        Imm{static_cast<uint64_t>(StackRegion::kCallArray)});
    if (scratch_slots != 0) {
      args_ptr = bbb.appendInstr(
          OutVReg{Operand::k64bit},
          Opcode::kLea,
          Ind{reserved,
              static_cast<int32_t>(scratch_slots * kPointerSize),
              DataType::k64bit});
    } else {
      args_ptr = reserved;
    }
    for (size_t i = 0; i < num_values; ++i) {
      Instruction* value = bbb.getDefInstr(values[i]);
      if constexpr (kFreeThreadedBuild) {
        if (strip_tags) {
          // The array is read by C code, which expects untagged pointers.
          // The post-generation strip pass only strips call operands, so
          // strip the values here, as they are stored into the array.
          value = bbb.appendInstr(
              OutVReg{DataType::kObjectUntagged},
              Opcode::kAnd,
              value,
              Imm{~static_cast<uint64_t>(jit::kPyObjectTagBits),
                  DataType::k64bit});
        }
      }
      bbb.appendInstr(
          OutInd{args_ptr, static_cast<int32_t>(i * kPointerSize)},
          Opcode::kStore,
          value);
    }
  }
  return args_ptr;
}

Instruction* LIRGenerator::appendVectorCall(
    BasicBlockBuilder& bbb,
    hir::Register* dst,
    std::variant<Instruction*, uint64_t> callee,
    std::initializer_list<Instruction*> prefix,
    std::span<hir::Register* const> values,
    hir::Register* kwnames,
    bool args_offset) {
  const size_t num_values = values.size();
  const size_t scratch_slots = args_offset ? 1 : 0;

  Instruction* args_ptr =
      appendArgsArray(bbb, values, scratch_slots, /*strip_tags=*/true);

  const uint64_t nargsf_initial =
      num_values | (args_offset ? PY_VECTORCALL_ARGUMENTS_OFFSET : 0);
  Instruction* nargsf = nullptr;
  if (kwnames != nullptr) {
    Instruction* kwlen = bbb.appendInstr(
        OutVReg{Operand::k64bit},
        Opcode::kLoad,
        Ind{bbb.getDefInstr(kwnames),
            static_cast<int32_t>(offsetof(PyVarObject, ob_size)),
            DataType::k64bit});
    Instruction* initial = bbb.appendInstr(
        OutVReg{Operand::k64bit},
        Opcode::kMove,
        Imm{nargsf_initial, DataType::k64bit});
    nargsf =
        bbb.appendInstr(OutVReg{Operand::k64bit}, Opcode::kSub, initial, kwlen);
  }

  Instruction* instr;
  if (std::holds_alternative<Instruction*>(callee)) {
    instr = bbb.appendInstr(
        dst, Opcode::kCall, VReg{std::get<Instruction*>(callee)});
  } else {
    instr = bbb.appendInstr(
        dst, Opcode::kCall, Imm{std::get<uint64_t>(callee), DataType::k64bit});
  }
  for (Instruction* pre : prefix) {
    if (pre == nullptr) {
      instr->addOperands(Imm{0, DataType::k64bit});
    } else {
      instr->addOperands(VReg{pre});
    }
  }
  if (args_ptr != nullptr) {
    instr->addOperands(VReg{args_ptr});
  } else {
    instr->addOperands(Imm{0, DataType::k64bit});
  }
  if (nargsf != nullptr) {
    instr->addOperands(VReg{nargsf});
  } else {
    instr->addOperands(Imm{nargsf_initial, DataType::k64bit});
  }
  if (kwnames != nullptr) {
    instr->addOperands(VReg{bbb.getDefInstr(kwnames)});
  } else {
    instr->addOperands(Imm{0, DataType::k64bit});
  }
  return instr;
}

Instruction* LIRGenerator::appendVarArgCall(
    BasicBlockBuilder& bbb,
    std::variant<Instruction*, uint64_t> callee,
    std::span<hir::Register* const> values) {
  Instruction* args_ptr =
      appendArgsArray(bbb, values, /*scratch_slots=*/0, /*strip_tags=*/false);

  Instruction* instr;
  if (std::holds_alternative<Instruction*>(callee)) {
    instr =
        bbb.appendInstr(Opcode::kCall, VReg{std::get<Instruction*>(callee)});
  } else {
    instr = bbb.appendInstr(
        Opcode::kCall, Imm{std::get<uint64_t>(callee), DataType::k64bit});
  }
  if (args_ptr != nullptr) {
    instr->addOperands(VReg{args_ptr});
  } else {
    instr->addOperands(Imm{0, DataType::k64bit});
  }
  instr->addOperands(
      Imm{static_cast<uint64_t>(values.size()), DataType::k64bit});
  return instr;
}

Instruction* LIRGenerator::appendFastCall(
    BasicBlockBuilder& bbb,
    hir::Register* dst,
    std::variant<Instruction*, uint64_t> callee,
    Instruction* self,
    std::span<hir::Register* const> values) {
  Instruction* args_ptr =
      appendArgsArray(bbb, values, /*scratch_slots=*/0, /*strip_tags=*/true);

  Instruction* instr;
  if (std::holds_alternative<Instruction*>(callee)) {
    instr = bbb.appendInstr(
        dst, Opcode::kCall, VReg{std::get<Instruction*>(callee)});
  } else {
    instr = bbb.appendInstr(
        dst, Opcode::kCall, Imm{std::get<uint64_t>(callee), DataType::k64bit});
  }
  instr->addOperands(VReg{self});
  if (args_ptr != nullptr) {
    instr->addOperands(VReg{args_ptr});
  } else {
    instr->addOperands(Imm{0, DataType::k64bit});
  }
  instr->addOperands(
      Imm{static_cast<uint64_t>(values.size()), DataType::k64bit});
  return instr;
}

// Attempt to emit a type-specialized call, returning true if successful.
bool LIRGenerator::translateSpecializedCall(
    BasicBlockBuilder& bbb,
    const hir::VectorCall& hir_instr) {
  hir::Register* callable = hir_instr.func();
  if (!callable->type().hasValueSpec(TObject)) {
    return false;
  }
  auto callee = callable->type().objectSpec();
  auto type = Py_TYPE(callee);
  if (PyType_HasFeature(type, Py_TPFLAGS_HEAPTYPE) ||
      PyType_IsSubtype(type, &PyModule_Type)) {
    // Heap types and ModuleType subtypes support __class__ reassignment, so we
    // can't rely on the object's type.
    return false;
  }

  if (type != &PyCFunction_Type && type != &PyMethodDescr_Type &&
      type != &PyStaticMethod_Type) {
    return false;
  }

  // Resolve the method definition before reading its flags: the
  // PyCFunction accessors assume a PyCFunctionObject layout, which a
  // method descriptor does not have (its d_method follows d_common).
  PyMethodDef* def = nullptr;
  // Index of the first method argument, and the value used for `self`.
  // C functions take their bound self from the callable object; method
  // descriptors take the receiver, the first call argument.
  size_t arg_offset = 0;
  hir::Register* self_reg = nullptr;
  PyObject* self_obj = nullptr;
  if (type == &PyStaticMethod_Type) {
    // A staticmethod forwards its call to the wrapped callable with no
    // extra argument. METH_STATIC type methods are stored exactly this
    // way, as a staticmethod wrapping the PyCFunction created by
    // PyCFunction_NewEx, so specialize the wrapped function directly.
    // Anything else wrapped in a staticmethod stays on the generic path.
    PyObject* wrapped = Ci_PyStaticMethod_GetFunc(callee);
    if (wrapped == nullptr || Py_TYPE(wrapped) != &PyCFunction_Type) {
      return false;
    }
    auto* cfunc = reinterpret_cast<PyCFunctionObject*>(wrapped);
    def = cfunc->m_ml;
    self_obj = PyCFunction_GET_SELF(wrapped);
  } else if (type == &PyCFunction_Type) {
    auto* cfunc = reinterpret_cast<PyCFunctionObject*>(callee);
    def = cfunc->m_ml;
    self_obj = PyCFunction_GET_SELF(callee);
  } else {
    auto* meth = reinterpret_cast<PyMethodDescrObject*>(callee);
    def = meth->d_method;
    if (hir_instr.numArgs() < 1) {
      return false;
    }
    // The generic method-descriptor vectorcall rejects a receiver that is
    // not an instance of the descriptor's type before calling ml_meth;
    // only specialize when the receiver's type proves that check passes.
    Type receiver_type = hir_instr.arg(0)->type();
    PyTypeObject* receiver_pytype = nullptr;
    if (receiver_type.hasObjectSpec()) {
      receiver_pytype = Py_TYPE(receiver_type.objectSpec());
    } else {
      receiver_pytype = receiver_type.uniquePyType();
    }
    if (receiver_pytype == nullptr ||
        !PyType_IsSubtype(receiver_pytype, meth->d_common.d_type)) {
      return false;
    }
    self_reg = hir_instr.arg(0);
    arg_offset = 1;
  }

  // METH_METHOD functions are PyCMethod, called as (self, defining_class,
  // args, nargs, kwnames). None of the specializations below pass the
  // defining class, so leave these calls on the generic vectorcall path
  // rather than letting them reach the flag comparisons below.
  if (def->ml_flags & METH_METHOD) {
    return false;
  }

  const int method_flags = def->ml_flags &
      (METH_VARARGS | METH_FASTCALL | METH_NOARGS | METH_O | METH_KEYWORDS);
  const bool has_kw_args = hir_instr.flags() & CallFlags::KwArgs;
  if (has_kw_args && method_flags != (METH_FASTCALL | METH_KEYWORDS) &&
      method_flags != (METH_VARARGS | METH_KEYWORDS)) {
    return false;
  }

  if (callee == cinderx::getModuleState()->builtin_next) {
    if (hir_instr.numArgs() == 1) {
      bbb.appendCallInstruction(
          hir_instr.output(), Ci_Builtin_Next_Core, hir_instr.arg(0), nullptr);
      return true;
    } else if (hir_instr.numArgs() == 2) {
      bbb.appendCallInstruction(
          hir_instr.output(),
          Ci_Builtin_Next_Core,
          hir_instr.arg(0),
          hir_instr.arg(1));
      return true;
    }
  }

  // Materialize the C function's `self` value: the receiver register for
  // a method descriptor, or a constant holding the bound self for a
  // C function.
  auto selfInstr = [&]() -> Instruction* {
    if (self_reg != nullptr) {
      return bbb.getDefInstr(self_reg);
    }
    return bbb.appendInstr(
        OutVReg{DataType::kObject},
        Opcode::kMove,
        Imm{reinterpret_cast<uint64_t>(self_obj), DataType::kObject});
  };

  // Build a borrowed array of the call arguments on the stack, starting
  // at argument `first_arg`. The array is read by C code, so in
  // free-threaded builds the deferred-RC tag is stripped.
  auto build_args_array = [&](size_t first_arg, size_t nargs) {
    const int aligned_size =
        static_cast<int>((nargs * kPointerSize + 15) & ~15);
    env_->reserve_stack_size = std::max(env_->reserve_stack_size, aligned_size);
    Instruction* args_array = bbb.appendInstr(
        OutVReg{Operand::k64bit},
        Opcode::kReserveStack,
        Imm{static_cast<uint64_t>(StackRegion::kLongLived)});
    for (size_t i = 0; i < nargs; ++i) {
      Instruction* value = bbb.getDefInstr(hir_instr.arg(first_arg + i));
      if constexpr (kFreeThreadedBuild) {
        // The array only borrows the arguments, so strip the
        // deferred-RC tag: the array is read by C code that expects a
        // clean pointer.
        value = bbb.appendInstr(
            OutVReg{DataType::kObjectUntagged},
            Opcode::kAnd,
            value,
            Imm{~static_cast<uint64_t>(jit::kPyObjectTagBits),
                DataType::k64bit});
      }
      bbb.appendInstr(
          OutInd{args_array, static_cast<int32_t>(i * kPointerSize)},
          Opcode::kStore,
          value);
    }
    return args_array;
  };

  // This is where we can go bananas with specializing calls to things like
  // tuple(), list(), etc, hardcoding or inlining calls to tp_new and tp_init as
  // appropriate. For now, we simply support any native callable with a
  // vectorcall.
  switch (method_flags) {
    case METH_NOARGS:
      if (hir_instr.numArgs() == arg_offset) {
        if (self_reg != nullptr) {
          bbb.appendIndirectCallInstruction(
              hir_instr.output(), &def->ml_meth, self_reg, nullptr);
        } else {
          bbb.appendIndirectCallInstruction(
              hir_instr.output(), &def->ml_meth, self_obj, nullptr);
        }
        return true;
      }
      break;
    case METH_O:
      if (hir_instr.numArgs() == arg_offset + 1) {
        if (self_reg != nullptr) {
          bbb.appendIndirectCallInstruction(
              hir_instr.output(),
              &def->ml_meth,
              self_reg,
              hir_instr.arg(arg_offset));
        } else {
          bbb.appendIndirectCallInstruction(
              hir_instr.output(),
              &def->ml_meth,
              self_obj,
              hir_instr.arg(arg_offset));
        }
        return true;
      }
      break;
    case METH_FASTCALL: {
      auto operands = hir_instr.getOperands();
      const size_t num_values = operands.size() - 1 - arg_offset;
      appendFastCall(
          bbb,
          hir_instr.output(),
          reinterpret_cast<uint64_t>(def->ml_meth),
          selfInstr(),
          operands.subspan(1 + arg_offset, num_values));
      return true;
    }
    case METH_FASTCALL | METH_KEYWORDS: {
      // PyCFunctionFastWithKeywords has the same ABI as vectorcallfunc when
      // PY_VECTORCALL_ARGUMENTS_OFFSET isn't set: (self, args, nargs,
      // kwnames).
      auto operands = hir_instr.getOperands();
      const size_t num_values =
          operands.size() - 1 - (has_kw_args ? 1 : 0) - arg_offset;
      hir::Register* kwnames =
          has_kw_args ? operands[operands.size() - 1] : nullptr;
      appendVectorCall(
          bbb,
          hir_instr.output(),
          reinterpret_cast<uint64_t>(def->ml_meth),
          {selfInstr()},
          operands.subspan(1 + arg_offset, num_values),
          kwnames,
          /*args_offset=*/false);
      return true;
    }
    case METH_VARARGS: {
      // METH_VARARGS functions take (self, args), where args is a tuple
      // of the call arguments.
      const size_t nargs = hir_instr.numArgs() - arg_offset;
      Instruction* args_array = build_args_array(arg_offset, nargs);
      Instruction* args_tuple = bbb.appendCallInstruction(
          OutVReg{DataType::kObject},
          rt::tupleFromArray,
          args_array,
          static_cast<Py_ssize_t>(nargs));
      // If the tuple allocation failed, deopt to the interpreter, which
      // reports the allocation error; never call ml_meth with a null tuple.
      appendGuard(bbb, InstrGuardKind::kNotZero, hir_instr, args_tuple);
      if (self_reg != nullptr) {
        bbb.appendIndirectCallInstruction(
            hir_instr.output(), &def->ml_meth, self_reg, args_tuple);
      } else {
        bbb.appendIndirectCallInstruction(
            hir_instr.output(), &def->ml_meth, self_obj, args_tuple);
      }
      // The tuple is owned by this call; release it once ml_meth has
      // read through it.
      makeDecref(bbb, args_tuple, nullptr, PyTuple_Type.tp_dealloc, false);
      return true;
    }
    case METH_VARARGS | METH_KEYWORDS: {
      // METH_VARARGS | METH_KEYWORDS functions take (self, args, kwargs),
      // where args is a tuple of the positional arguments and kwargs is a
      // dict of the keyword arguments, or NULL when the call has none.
      // The keyword values follow the positional arguments in the call,
      // with the kwnames tuple as the last operand; the number of keyword
      // values is the size of that tuple, so it must be a constant.
      auto operands = hir_instr.getOperands();
      hir::Register* kwnames_reg = nullptr;
      size_t nkwargs = 0;
      if (has_kw_args) {
        kwnames_reg = operands[operands.size() - 1];
        Type kwnames_type = kwnames_reg->type();
        if (!kwnames_type.hasObjectSpec() ||
            !PyTuple_Check(kwnames_type.objectSpec())) {
          return false;
        }
        nkwargs =
            static_cast<size_t>(PyTuple_GET_SIZE(kwnames_type.objectSpec()));
      }
      const size_t total_args = hir_instr.numArgs() - arg_offset;
      const size_t trailer = nkwargs + (has_kw_args ? 1 : 0);
      if (total_args < trailer) {
        return false;
      }
      const size_t nargs = total_args - trailer;
      Instruction* args_array = build_args_array(arg_offset, nargs + nkwargs);
      Instruction* method_def = bbb.appendInstr(
          OutVReg{DataType::k64bit},
          Opcode::kMove,
          Imm{reinterpret_cast<uint64_t>(def), DataType::k64bit});
      bbb.appendCallInstruction(
          hir_instr.output(),
          rt::callWithVarargsAndKeywords,
          method_def,
          selfInstr(),
          args_array,
          static_cast<Py_ssize_t>(nargs),
          kwnames_reg);
      return true;
    }
  }

  return false;
}

bool LIRGenerator::TranslateJitToJitCall(
    BasicBlockBuilder& bbb,
    const hir::VectorCall& hir_instr) {
  if (!env_->publishable_compile || !useJitToJitCallingConvention()) {
    return false;
  }
  // No keyword arguments: the register convention is purely positional.
  if (hir_instr.flags() & CallFlags::KwArgs) {
    return false;
  }
  // The callee must be a Python function known at compile time.
  hir::Register* callable = hir_instr.func();
  if (!(callable->type() <= TFunc)) {
    return false;
  }
  PyObject* callee = callable->type().asObject();
  if (callee == nullptr) {
    return false;
  }
  // The link trampoline must have been published before lowering.
  void* link = jit::jitToJitLinkTrampoline();
  if (link == nullptr) {
    return false;
  }

  ThreadedCompileGILHolder guard;

  auto func = reinterpret_cast<PyFunctionObject*>(callee);
  auto code = reinterpret_cast<PyCodeObject*>(func->func_code);
  size_t num_args = hir_instr.numArgs();

  // All arguments must fit in registers (slot 0 holds the function object).
  if (num_args + 1 > codegen::ARGUMENT_REGS.size()) {
    return false;
  }
  // Callee must have a simple positional signature (no *args/**kwargs/kwonly).
  if (!isJitToJitCallTarget(code)) {
    return false;
  }
  // The number of arguments passed must be exactly what the callee expects.
  if (static_cast<int>(num_args) != code->co_argcount) {
    return false;
  }

  Instruction* lir = bbb.appendInstr(
      hir_instr.output(), Opcode::kCall, Imm{reinterpret_cast<uint64_t>(link)});
  // Operand 0 is the callable (-> ARGUMENT_REGS[0]); operands 1.. are the args
  // (-> ARGUMENT_REGS[1..]), matching the register entry's calling convention.
  for (hir::Register* operand : hir_instr.getOperands()) {
    lir->addOperands(VReg{bbb.getDefInstr(operand)});
  }
  env_->jit_to_jit_call_instrs.emplace(lir, JitToJitCallSite{0, num_args});
  return true;
}

void LIRGenerator::emitExceptionCheck(
    const jit::hir::DeoptBase& i,
    jit::lir::BasicBlockBuilder& bbb) {
  hir::Register* out = i.output();
  if (out->isA(TBottom)) {
    appendGuardAlwaysFail(bbb, i);
  } else {
    auto kind = out->isA(TCSigned) ? InstrGuardKind::kNotNegative
                                   : InstrGuardKind::kNotZero;
    appendGuard(bbb, kind, i, bbb.getDefInstr(out));
  }
}

void LIRGenerator::makeIncref(
    BasicBlockBuilder& bbb,
    lir::Instruction* instr,
    bool xincref) {
  auto end_incref = bbb.allocateBlock();
  if (xincref) {
    auto cont = bbb.allocateBlock();
    bbb.appendBranch(Opcode::kCondBranch, instr, cont, end_incref);
    bbb.appendBlock(cont);
  }

  if constexpr (kFreeThreadedBuild) {
    makeIncrefFreeThreaded(bbb, instr, end_incref);
  } else {
    makeIncrefGILEnabled(bbb, instr, end_incref);
  }

  bbb.appendBlock(end_incref);
}

#ifdef Py_GIL_DISABLED
void LIRGenerator::makeIncrefFreeThreaded(
    BasicBlockBuilder& bbb,
    lir::Instruction* instr,
    BasicBlock* end_incref) {
  // Inline the common-case incref for free-threading. Check thread ownership
  // and use a relaxed atomic store for thread-owned objects. Fall back to
  // rt::incRefShared for objects owned by other threads.

  BasicBlock* slow_incref = bbb.allocateBlock();

  // Deferred-RC stack refs are managed by the GC; skip the incref entirely.
  bbb.appendBranch(
      Opcode::kBranchBitSet,
      end_incref,
      instr,
      Imm{jit::kDeferredRcTagBit, DataType::k8bit});

  BasicBlock* do_incref = bbb.allocateBlock();
  bbb.appendBlock(do_incref);

  // Load ob_ref_local (32-bit thread-local refcount) with relaxed semantics.
  Instruction* ref_local = bbb.appendInstr(
      OutVReg{Operand::k32bit},
      Opcode::kLoad,
      MemoryOrder::kRelaxed,
      Ind{instr,
          static_cast<int>(offsetof(PyObject, ob_ref_local)),
          DataType::k32bit});

  // Increment. If result overflows to 0, ob_ref_local was UINT32_MAX
  // (immortal sentinel) — skip.
  bbb.appendInstr(Opcode::kInc, ref_local);
  bbb.appendBranch(Condition::kEqual, end_incref);

  // Check thread ownership: ob_tid vs the current BRC thread ID.
  BasicBlock* check_owner = bbb.allocateBlock();
  bbb.appendBlock(check_owner);
  Instruction* ob_tid = bbb.appendInstr(
      OutVReg{DataType::k64bit},
      Opcode::kLoad,
      MemoryOrder::kRelaxed,
      Ind{instr, static_cast<int>(offsetof(PyObject, ob_tid))});
  Instruction* brc_thread_id = bbb.appendInstr(
      OutVReg{DataType::k64bit},
      Opcode::kLoad,
      Ind{env_->asm_tstate, brcThreadIdOffset()});
  bbb.appendInstr(Opcode::kCmp, ob_tid, brc_thread_id);
  bbb.appendBranch(Condition::kNotEqual, slow_incref);

  // Fast path: thread-owned, store incremented ob_ref_local with relaxed
  // semantics.
  BasicBlock* fast_store = bbb.allocateBlock();
  bbb.appendBlock(fast_store);
  bbb.appendInstr(
      OutInd{
          instr,
          static_cast<int>(offsetof(PyObject, ob_ref_local)),
          DataType::k32bit},
      Opcode::kStore,
      MemoryOrder::kRelaxed,
      ref_local);
  updateRefTotal(bbb, Opcode::kInc);
  // Jump past the slow path to end_incref.
  bbb.appendBranch(Opcode::kBranch, end_incref);

  // Slow path: not owned by this thread, use rt::incRefShared.
  // Use switchBlock (not appendBlock) because fast_store's unconditional
  // branch means slow_incref is not its fallthrough successor.
  bbb.switchBlock(slow_incref);
  if (getConfig().mem.multiple_code_sections) {
    slow_incref->setSection(codegen::CodeSection::kCold);
  }
  // Call rt::incRefShared directly instead of Py_IncRef — we've already
  // checked immortality and ownership. Avoids redundant checks.
  updateRefTotal(bbb, Opcode::kInc);
  bbb.appendInvokeInstruction(rt::incRefShared, instr);
  // Falls through to end_incref (appended by caller).
}

void LIRGenerator::makeTagIfDeferred(
    BasicBlockBuilder& bbb,
    hir::Register* input,
    hir::Register* output) {
  Instruction* src = bbb.getDefInstr(input);
  Instruction* gc_bits = bbb.appendInstr(
      OutVReg{DataType::k8bit},
      Opcode::kLoad,
      MemoryOrder::kRelaxed,
      Ind{src,
          static_cast<int>(offsetof(PyObject, ob_gc_bits)),
          DataType::k8bit});
  Instruction* has_deferred = bbb.appendInstr(
      Opcode::kAnd,
      OutVReg{DataType::k8bit},
      gc_bits,
      Imm{static_cast<uint64_t>(_PyGC_BITS_DEFERRED), DataType::k8bit});

  Instruction* tagged = bbb.appendInstr(
      OutVReg{DataType::kObject},
      Opcode::kOr,
      src,
      Imm{static_cast<uint64_t>(jit::kDeferredRcTag), DataType::k64bit});
  bbb.appendInstr(output, Opcode::kSelect, has_deferred, tagged, src);
}

void LIRGenerator::makeMaterializeRef(
    BasicBlockBuilder& bbb,
    lir::Instruction* instr,
    hir::Register* output) {
  // Convert a potentially-tagged pointer to a clean, owned reference.
  // If the deferred tag is set: strip the tag and incref (inline).
  // Otherwise return the pointer unchanged (already owned).

  // Unconditionally strip stack-ref tag bits. This is a no-op for PyObject*.
  Instruction* untagged = bbb.appendInstr(
      OutVReg{DataType::k64bit},
      Opcode::kAnd,
      instr,
      Imm{~static_cast<uint64_t>(jit::kPyObjectTagBits)});
  bbb.createInstrOutput(untagged, output);

  auto end = bbb.allocateBlock();

  // If not tagged, skip the incref.
  bbb.appendBranch(
      Opcode::kBranchBitNotSet,
      end,
      instr,
      Imm{jit::kDeferredRcTagBit, DataType::k8bit});

  // Tagged path: incref the untagged pointer. The tag is already stripped.
  BasicBlock* tagged = bbb.allocateBlock();
  bbb.appendBlock(tagged);
  makeIncrefFreeThreaded(bbb, untagged, end);

  bbb.appendBlock(end);
}
#else
void LIRGenerator::makeTagIfDeferred(
    BasicBlockBuilder& bbb,
    hir::Register* input,
    hir::Register* output) {
  bbb.appendInstr(output, Opcode::kMove, bbb.getDefInstr(input));
}

void LIRGenerator::makeIncrefGILEnabled(
    BasicBlockBuilder& bbb,
    lir::Instruction* instr,
    BasicBlock* end_incref) {
  // If this could be an immortal object then we need to load the refcount as a
  // 32-bit integer to see if it overflows on increment, indicating that it's
  // immortal.  For mortal objects the refcount is a regular 64-bit integer.
  auto mortal = bbb.allocateBlock();
  Instruction* r1 = bbb.appendInstr(
      OutVReg{Operand::k32bit},
      Opcode::kLoad,
      Ind{instr, kRefcountOffset, DataType::k32bit});
  bbb.appendInstr(Opcode::kInc, r1);
#if PY_VERSION_HEX >= 0x030E0000
  bbb.appendBranch(Condition::kSign, end_incref);
#else
  bbb.appendBranch(Condition::kEqual, end_incref);
#endif
  bbb.appendBlock(mortal);
  bbb.appendInstr(
      OutInd{instr, kRefcountOffset, DataType::k32bit}, Opcode::kStore, r1);

  updateRefTotal(bbb, Opcode::kInc);
}
#endif

void LIRGenerator::makeIncref(
    BasicBlockBuilder& bbb,
    const hir::Instr& instr,
    bool xincref) {
  Register* obj = instr.getOperand(0);

  // Don't generate anything for immortal objects.
  if (!obj->type().couldBe(TMortalObject)) {
    return;
  }

  makeIncref(bbb, bbb.getDefInstr(obj), xincref);
}

void LIRGenerator::makeDecref(
    BasicBlockBuilder& bbb,
    lir::Instruction* instr,
    const hir::CallSiteLiveValuesBase* callsite_live_values,
    [[maybe_unused]] std::optional<destructor> destructor,
    bool xdecref) {
  auto end_decref = bbb.allocateBlock();
  if (xdecref) {
    auto cont = bbb.allocateBlock();
    bbb.appendBranch(Opcode::kCondBranch, instr, cont, end_decref);
    bbb.appendBlock(cont);
  }

  if constexpr (kFreeThreadedBuild) {
    makeDecrefFreeThreaded(bbb, instr, callsite_live_values, end_decref);
  } else {
    makeDecrefGILEnabled(bbb, instr, end_decref, destructor);
  }

  bbb.appendBlock(end_decref);
}

#ifdef Py_GIL_DISABLED
void LIRGenerator::makeDecrefFreeThreaded(
    BasicBlockBuilder& bbb,
    lir::Instruction* instr,
    const hir::CallSiteLiveValuesBase* callsite_live_values,
    BasicBlock* end_decref) {
  // Inline the common-case decref for free-threading. Check thread ownership
  // and use a relaxed atomic store for thread-owned objects. When the local
  // refcount reaches zero, call _Py_MergeZeroLocalRefcount to merge with the
  // shared refcount. Fall back to Py_DecRef for objects owned by other threads.

  BasicBlock* slow_decref = bbb.allocateBlock();
  BasicBlock* merge_refcount = bbb.allocateBlock();

  // Deferred-RC stack refs are managed by the GC; skip the decref entirely.
  bbb.appendBranch(
      Opcode::kBranchBitSet,
      end_decref,
      instr,
      Imm{jit::kDeferredRcTagBit, DataType::k8bit});

  BasicBlock* do_decref = bbb.allocateBlock();
  bbb.appendBlock(do_decref);

  // Load ob_ref_local (32-bit) with relaxed semantics.
  Instruction* ref_local = bbb.appendInstr(
      OutVReg{Operand::k32bit},
      Opcode::kLoad,
      MemoryOrder::kRelaxed,
      Ind{instr,
          static_cast<int>(offsetof(PyObject, ob_ref_local)),
          DataType::k32bit});

  // Check immortal via sign bit. Normal refcounts are well below 2^31,
  // so a set sign bit indicates an immortal sentinel.
  bbb.appendInstr(Opcode::kTest32, ref_local, ref_local);
  bbb.appendBranch(Condition::kSign, end_decref);

  // Check thread ownership: ob_tid vs the current BRC thread ID.
  BasicBlock* check_owner = bbb.allocateBlock();
  bbb.appendBlock(check_owner);
  Instruction* ob_tid = bbb.appendInstr(
      OutVReg{DataType::k64bit},
      Opcode::kLoad,
      MemoryOrder::kRelaxed,
      Ind{instr, static_cast<int>(offsetof(PyObject, ob_tid))});
  Instruction* brc_thread_id = bbb.appendInstr(
      OutVReg{DataType::k64bit},
      Opcode::kLoad,
      Ind{env_->asm_tstate, brcThreadIdOffset()});
  bbb.appendInstr(Opcode::kCmp, ob_tid, brc_thread_id);
  bbb.appendBranch(Condition::kNotEqual, slow_decref);

  // Fast path: thread-owned, decrement and store with relaxed semantics.
  BasicBlock* fast_dec = bbb.allocateBlock();
  bbb.appendBlock(fast_dec);
  updateRefTotal(bbb, Opcode::kDec);
  bbb.appendInstr(Opcode::kDec, ref_local);
  bbb.appendInstr(
      OutInd{
          instr,
          static_cast<int>(offsetof(PyObject, ob_ref_local)),
          DataType::k32bit},
      Opcode::kStore,
      MemoryOrder::kRelaxed,
      ref_local);
  // Re-test zero flag after the store (the store may clobber flags).
  bbb.appendInstr(Opcode::kTest32, ref_local, ref_local);
  // If non-zero, done — branch to end. Zero falls through to merge.
  bbb.appendBranch(Condition::kNotZero, end_decref);

  // Local refcount reached zero — merge with shared refcount. This may
  // deallocate the object if the shared refcount is also zero.
  bbb.appendBlock(merge_refcount);
  if (getConfig().mem.multiple_code_sections) {
    merge_refcount->setSection(codegen::CodeSection::kCold);
  }
  if (callsite_live_values != nullptr) {
    std::size_t deopt_idx = env_->addDeoptMetadata(*callsite_live_values);
    storeActiveDeoptIndex(bbb, deopt_idx);
    Instruction* merge_call =
        bbb.appendInvokeInstruction(_Py_MergeZeroLocalRefcount, instr);
    registerCallSiteLiveValues(
        merge_call,
        CallSiteLiveValueData{
            deopt_idx,
            createCallSiteLiveValuesInstr(bbb, *callsite_live_values)});
  } else {
    bbb.appendInvokeInstruction(_Py_MergeZeroLocalRefcount, instr);
  }
  // Jump past the slow path to end_decref.
  bbb.appendBranch(Opcode::kBranch, end_decref);

  // Slow path: not owned by this thread. Call _Py_DecRefShared directly
  // instead of Py_DecRef — we've already checked immortality and ownership,
  // so Py_DecRef would just repeat those checks. _Py_DecRefShared does the
  // atomic shared refcount decrement directly.
  // Use switchBlock (not appendBlock) because merge_refcount's
  // unconditional branch means slow_decref is not its fallthrough.
  bbb.switchBlock(slow_decref);
  if (getConfig().mem.multiple_code_sections) {
    slow_decref->setSection(codegen::CodeSection::kCold);
  }
  updateRefTotal(bbb, Opcode::kDec);
  if (callsite_live_values != nullptr) {
    std::size_t deopt_idx = env_->addDeoptMetadata(*callsite_live_values);
    storeActiveDeoptIndex(bbb, deopt_idx);
    Instruction* slow_call =
        bbb.appendInvokeInstruction(_Py_DecRefShared, instr);
    registerCallSiteLiveValues(
        slow_call,
        CallSiteLiveValueData{
            deopt_idx,
            createCallSiteLiveValuesInstr(bbb, *callsite_live_values)});
  } else {
    bbb.appendInvokeInstruction(_Py_DecRefShared, instr);
  }
  // Falls through to end_decref (appended by caller).
}
#else
void LIRGenerator::makeDecrefGILEnabled(
    BasicBlockBuilder& bbb,
    lir::Instruction* instr,
    BasicBlock* end_decref,
    std::optional<destructor> destructor) {
  Instruction* r1 = bbb.appendInstr(
      OutVReg{DataType::k64bit}, Opcode::kLoad, Ind{instr, kRefcountOffset});

  auto mortal = bbb.allocateBlock();
  bbb.appendInstr(Opcode::kTest32, r1, r1);
  bbb.appendBranch(Condition::kSign, end_decref);
  bbb.appendBlock(mortal);

  updateRefTotal(bbb, Opcode::kDec);

  auto dealloc = bbb.allocateBlock();
  bbb.appendInstr(Opcode::kDec, r1);
  bbb.appendInstr(OutInd{instr, kRefcountOffset}, Opcode::kStore, r1);
  bbb.appendBranch(Condition::kNotZero, end_decref);
  bbb.appendBlock(dealloc);
  if (getConfig().mem.multiple_code_sections) {
    dealloc->setSection(codegen::CodeSection::kCold);
  }

  if (destructor.has_value()) {
#ifdef Py_TRACE_REFS
    bbb.appendInvokeInstruction(_Py_ForgetReference, obj);
#endif

    bbb.appendInvokeInstruction(destructor.value(), instr);
  } else {
    bbb.appendInvokeInstruction(_Py_Dealloc, instr);
  }
}
#endif

void LIRGenerator::makeDecref(
    BasicBlockBuilder& bbb,
    const jit::hir::Instr& instr,
    bool xdecref) {
  Register* obj = instr.getOperand(0);
  const auto* callsite_live_values = instr.asCallSiteLiveValuesBase();

  // Don't generate anything for immortal objects.
  if (!obj->type().couldBe(TMortalObject)) {
    return;
  }

  if constexpr (kFreeThreadedBuild) {
    JIT_CHECK(
        callsite_live_values != nullptr,
        "Free-threaded Decref missing callsite live-value metadata");
  }

  makeDecref(
      bbb,
      bbb.getDefInstr(obj),
      callsite_live_values,
      obj->type().runtimePyTypeDestructor(),
      xdecref);
}

// Mask selecting a bit that differs between the addresses of the immortal
// Py_True and Py_False singletons, so testing it identifies which of the two
// a known-bool holds.
static uintptr_t trueFalseBitMask() {
  auto true_addr = reinterpret_cast<uintptr_t>(Py_True);
  auto false_addr = reinterpret_cast<uintptr_t>(Py_False);
  return uintptr_t{1} << std::countr_zero(true_addr ^ false_addr);
}

// When a nonzero test of trueFalseBitMask() would mean "condition false",
// look for another address bit that differs between Py_True/Py_False and is
// set in the singleton satisfying the compare, so an And-test of it means
// "condition true". Returns 0 when no such bit exists.
static uintptr_t altTrueFalseBitMask(bool compare_true_for_true) {
  auto satisfying = compare_true_for_true
      ? reinterpret_cast<uintptr_t>(Py_True)
      : reinterpret_cast<uintptr_t>(Py_False);
  auto differing = reinterpret_cast<uintptr_t>(Py_True) ^
      reinterpret_cast<uintptr_t>(Py_False);
  auto candidates = differing & satisfying;
  if (candidates == 0) {
    return 0;
  }
  return uintptr_t{1} << std::countr_zero(candidates);
}

// If `cond` is defined by a `==`/`!=` PrimitiveCompare between a known-bool
// value and a True/False constant, set `bool_op` to the bool operand,
// `inverted` to whether a nonzero test of the trueFalseBitMask() bit means
// "condition false", and `alt_mask` to a differing address bit set in the
// singleton satisfying the compare (0 when there is none). Returns false
// when the branch cannot be decided with a bit-test.
static bool matchBoolCompareBranch(
    hir::Register* cond,
    hir::Register*& bool_op,
    bool& inverted,
    uintptr_t& alt_mask) {
  hir::Instr* def = cond->instr();
  if (!def->isPrimitiveCompare()) {
    return false;
  }
  auto& cmp = def->as<PrimitiveCompare>();
  auto op = cmp.op();
  if (op != PrimitiveCompareOp::kEqual && op != PrimitiveCompareOp::kNotEqual) {
    return false;
  }
  hir::Register* lhs = cmp.left();
  hir::Register* rhs = cmp.right();
  if (!lhs->isA(TBool) || !rhs->isA(TBool)) {
    return false;
  }
  if (lhs->type().hasObjectSpec() && !rhs->type().hasObjectSpec()) {
    std::swap(lhs, rhs);
  }
  if (!rhs->type().hasObjectSpec()) {
    return false;
  }
  PyObject* c = rhs->type().asObject();
  // The bit-test is nonzero iff the operand holds the singleton with the
  // bit set. `==` and `!=` are complementary, so the compare is true for
  // exactly one of the singletons and the test needs complementing exactly
  // when "nonzero" and "compare true" disagree on `x == True`.
  auto mask = trueFalseBitMask();
  bool bit_in_true = (reinterpret_cast<uintptr_t>(Py_True) & mask) != 0;
  bool compare_true_for_true =
      (op == PrimitiveCompareOp::kEqual) == (c == Py_True);
  inverted = (bit_in_true != compare_true_for_true);
  alt_mask = inverted ? altTrueFalseBitMask(compare_true_for_true) : 0;
  bool_op = lhs;
  return true;
}

LIRGenerator::TranslatedBlock LIRGenerator::translateOneBasicBlock(
    const hir::BasicBlock* hir_bb,
    [[maybe_unused]] const jit::hir::FrameState* initial_caller_fs,
    [[maybe_unused]] BorrowedRef<PyCodeObject> initial_inlined_code) {
  BasicBlockBuilder bbb{env_, lir_func_};
  BasicBlock* entry_block = bbb.allocateBlock();
  bbb.switchBlock(entry_block);

#if defined(Py_GIL_DISABLED)
  int last_deopt_line = -1;
  const jit::hir::FrameState* caller_fs = initial_caller_fs;
  BorrowedRef<PyCodeObject> inlined_code = initial_inlined_code;
#endif

  for (auto& i : *hir_bb) {
    auto opcode = i.opcode();
    bbb.setCurrentInstr(&i);

#if defined(Py_GIL_DISABLED)
    if (opcode == hir::Opcode::kBeginInlinedFunction) {
      auto bif = &i.as<BeginInlinedFunction>();
      caller_fs = bif->callerFrameState();
      inlined_code = bif->code();
      last_deopt_line = -1;
    } else if (opcode == hir::Opcode::kEndInlinedFunction) {
      if (caller_fs != nullptr) {
        inlined_code = caller_fs->code;
        caller_fs = caller_fs->parent;
      } else {
        inlined_code = nullptr;
      }
      last_deopt_line = -1;
    }
    updateDeoptIndex(bbb, i, opcode, last_deopt_line, caller_fs, inlined_code);
#endif

    switch (opcode) {
      case hir::Opcode::kLoadArg: {
        auto instr = &i.as<LoadArg>();
        if (instr->argIdx() < env_->arg_locations.size() &&
            env_->arg_locations[instr->argIdx()] != PhyLocation::REG_INVALID) {
          bbb.appendInstr(
              instr->output(), Opcode::kLoadArg, Imm{instr->argIdx()});
          break;
        }
        // Its position among the arguments passed on the stack.
        auto arg_idx = static_cast<size_t>(instr->argIdx());
        size_t num_locations = env_->arg_locations.size();
        size_t extra_idx = std::count(
            env_->arg_locations.begin(),
            env_->arg_locations.begin() + std::min(arg_idx, num_locations),
            PhyLocation::REG_INVALID);
        if (arg_idx > num_locations) {
          extra_idx += arg_idx - num_locations;
        }
        Instruction* extra_args = env_->asm_extra_args;
        int32_t offset = static_cast<int32_t>(extra_idx * kPointerSize);
        bbb.appendInstr(
            instr->output(), Opcode::kLoad, Ind{extra_args, offset});
        break;
      }
      case hir::Opcode::kLoadCurrentFunc: {
        hir::Register* dest = i.output();
        Instruction* func = env_->asm_func;
        bbb.appendInstr(dest, Opcode::kMove, func);
        break;
      }
      case hir::Opcode::kTagIfDeferred: {
        auto instr = &i.as<TagIfDeferred>();
        makeTagIfDeferred(bbb, instr->getOperand(0), instr->output());
        break;
      }
      case hir::Opcode::kLoadFrame: {
        emitLoadFrame(bbb);
        break;
      }
      case hir::Opcode::kMakeCell: {
        auto instr = &i.as<MakeCell>();
        bbb.appendCallInstruction(
            instr->output(), PyCell_New, instr->getOperand(0));
        break;
      }
      case hir::Opcode::kStealCellItem: {
        hir::Register* dest = i.output();
        Instruction* src_base = bbb.getDefInstr(i.getOperand(0));
        constexpr int32_t kOffset = offsetof(PyCellObject, ob_ref);
        bbb.appendInstr(dest, Opcode::kLoad, Ind{src_base, kOffset});
        break;
      }
      case hir::Opcode::kSwapCellItem: {
#if PY_VERSION_HEX >= 0x030D0000
        // Atomically swap cell value, returning old value for decref.
        // Used in FT-Python for thread-safe STORE_DEREF.
        auto* instr = &i.as<SwapCellItem>();
        bbb.appendCallInstruction(
            instr->output(),
            cx_swap_cell_item,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
#else
        JIT_ABORT("SwapCellItem requires Python 3.13+");
#endif
      }
      case hir::Opcode::kLoadCellItem: {
        // FT needs to call PyCell_GetRef for thread-safety. Switching the two
        // implementations changes whether the output is borrowed or new so
        // there is a corresponding switch in instr_effects.cpp.
#if PY_VERSION_HEX >= 0x030D0000
        if constexpr (kFreeThreadedBuild) {
          auto* instr = &i.as<LoadCellItem>();
          bbb.appendCallInstruction(
              instr->output(), cx_load_cell_item, instr->getOperand(0));
        } else {
          hir::Register* dest = i.output();
          Instruction* src_base = bbb.getDefInstr(i.getOperand(0));
          constexpr int32_t kOffset = offsetof(PyCellObject, ob_ref);
          bbb.appendInstr(dest, Opcode::kLoad, Ind{src_base, kOffset});
        }
#else
        hir::Register* dest = i.output();
        Instruction* src_base = bbb.getDefInstr(i.getOperand(0));
        constexpr int32_t kOffset = offsetof(PyCellObject, ob_ref);
        bbb.appendInstr(dest, Opcode::kLoad, Ind{src_base, kOffset});
#endif
        break;
      }
      case hir::Opcode::kSetCellItem: {
        auto instr = &i.as<SetCellItem>();
        bbb.appendInstr(
            OutInd{
                bbb.getDefInstr(instr->getOperand(0)),
                int32_t{offsetof(PyCellObject, ob_ref)}},
            Opcode::kStore,
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kInitFrameCellVars: {
        auto& hir_instr = i.as<InitFrameCellVars>();
        if (hir_instr.parent() == nullptr &&
            func_->frame_mode == FrameMode::kLazyRoot) {
          // rt::runPeriodicTasksWithRootFrame() fills in the free variables
          // of the root frame while it links it, and deopt builds them from
          // metadata.
          break;
        }
        bbb.appendInvokeInstruction(
            rt::initFrameCellVars,
            bbb.getDefInstr(hir_instr.func()),
            hir_instr.numCellVars(),
            getInlinedFrame(bbb, hir_instr.parent()));
        break;
      }
      case hir::Opcode::kLoadConst: {
        auto instr = &i.as<LoadConst>();
        Type ty = instr->type();

        if (ty <= TCDouble) {
          // Loads the bits of the double constant into an integer register.
          auto spec_value = std::bit_cast<uint64_t>(ty.doubleSpec());
          Instruction* double_bits = bbb.appendInstr(
              Opcode::kMove, OutVReg{Operand::k64bit}, Imm{spec_value});
          // Moves the value into a floating point register.
          bbb.appendInstr(instr->output(), Opcode::kMove, double_bits);
          break;
        }

        intptr_t spec_value = ty.hasIntSpec()
            ? ty.intSpec()
            : reinterpret_cast<intptr_t>(ty.asObject());
        bbb.appendInstr(
            instr->output(),
            Opcode::kMove,
            // Could be integral or pointer, keep as kObject for now.
            Imm{static_cast<uint64_t>(spec_value), Operand::kObject});
        break;
      }
      case hir::Opcode::kLoadVarObjectSize: {
        hir::Register* dest = i.output();
        Instruction* src_base = bbb.getDefInstr(i.getOperand(0));
        constexpr int32_t kOffset = offsetof(PyVarObject, ob_size);
        bbb.appendInstr(dest, Opcode::kLoad, Ind{src_base, kOffset});
        break;
      }
      case hir::Opcode::kLoadFunctionIndirect: {
        // format will pass this down as a constant
        auto instr = &i.as<LoadFunctionIndirect>();
        bbb.appendCallInstruction(
            instr->output(),
            rt::loadFunctionIndirect,
            instr->funcptr(),
            instr->descr());
        break;
      }
      case hir::Opcode::kPrimitiveConvert: {
        auto instr = &i.as<PrimitiveConvert>();
        Type src_type = instr->src()->type();
        auto out_bits = bitSize(hirTypeToDataType(instr->type()));
        auto src_bits = bitSize(hirTypeToDataType(src_type));
        if (instr->type() <= TCDouble) {
          bbb.appendInstr(
              instr->output(), Opcode::kInt64ToDouble, instr->src());
        } else if (out_bits < src_bits) {
          bbb.appendInstr(instr->output(), Opcode::kTrunc, instr->src());
        } else if (instr->type() <= TCBool || out_bits == src_bits) {
          // Only the signedness changes.
          bbb.appendInstr(instr->output(), Opcode::kMove, instr->src());
        } else if (src_type <= TCUnsigned || src_type <= TCBool) {
          // Widening extends according to the source's signedness; a bool is
          // 0 or 1.
          bbb.appendInstr(instr->output(), Opcode::kZext, instr->src());
        } else {
          JIT_THROW_IF(
              !(src_type <= TCSigned),
              "Unexpected PrimitiveConvert source type {}",
              src_type);
          bbb.appendInstr(instr->output(), Opcode::kSext, instr->src());
        }
        break;
      }
      case hir::Opcode::kIntBinaryOp: {
        auto instr = &i.as<IntBinaryOp>();
        auto op = Opcode::kNop;
        std::optional<Opcode> extend;
        uint64_t helper = 0;
        switch (instr->op()) {
          case BinaryOpKind::kAdd:
            op = Opcode::kAdd;
            break;
          case BinaryOpKind::kAnd:
            op = Opcode::kAnd;
            break;
          case BinaryOpKind::kSubtract:
            op = Opcode::kSub;
            break;
          case BinaryOpKind::kXor:
            op = Opcode::kXor;
            break;
          case BinaryOpKind::kOr:
            op = Opcode::kOr;
            break;
          case BinaryOpKind::kMultiply:
            op = Opcode::kMul;
            break;
          case BinaryOpKind::kLShift: {
            Register* rhs = instr->right();

            // Left shifting by a constant avoids x86-64 register allocation
            // concerns of putting the RHS in %cl.
            if (rhs->type().hasIntSpec()) {
              op = Opcode::kLShift;
              break;
            }

            switch (bytes_from_cint_type(instr->getOperand(0)->type())) {
              case 1:
              case 2:
                extend = Opcode::kSext;
                [[fallthrough]];
              case 3:
                helper = reinterpret_cast<uint64_t>(rt::shiftLeft32);
                break;
              case 4:
                helper = reinterpret_cast<uint64_t>(rt::shiftLeft64);
                break;
            }
            break;
          }
          case BinaryOpKind::kRShift: {
            Register* rhs = instr->right();

            // Right shifting by a constant avoids x86-64 register allocation
            // concerns of putting the RHS in %cl.
            if (rhs->type().hasIntSpec()) {
              op = Opcode::kRShift;
              break;
            }

            switch (bytes_from_cint_type(instr->getOperand(0)->type())) {
              case 1:
              case 2:
                extend = Opcode::kSext;
                [[fallthrough]];
              case 3:
                helper = reinterpret_cast<uint64_t>(rt::shiftRight32);
                break;
              case 4:
                helper = reinterpret_cast<uint64_t>(rt::shiftRight64);
                break;
            }
            break;
          }
          case BinaryOpKind::kRShiftUnsigned: {
            Register* rhs = instr->right();

            // Right shifting by a constant avoids x86-64 register allocation
            // concerns of putting the RHS in %cl.
            if (rhs->type().hasIntSpec()) {
              op = Opcode::kRShiftUn;
              break;
            }

            switch (bytes_from_cint_type(instr->getOperand(0)->type())) {
              case 1:
              case 2:
                extend = Opcode::kZext;
                [[fallthrough]];
              case 3:
                helper = reinterpret_cast<uint64_t>(rt::shiftRightUnsigned32);
                break;
              case 4:
                helper = reinterpret_cast<uint64_t>(rt::shiftRightUnsigned64);
                break;
            }
            break;
          }
          case BinaryOpKind::kFloorDivide:
            op = Opcode::kDiv;
            break;
          case BinaryOpKind::kFloorDivideUnsigned:
            op = Opcode::kDivUn;
            break;
          case BinaryOpKind::kModulo:
            switch (bytes_from_cint_type(instr->getOperand(0)->type())) {
              case 1:
              case 2:
                extend = Opcode::kSext;
                [[fallthrough]];
              case 3:
                helper = reinterpret_cast<uint64_t>(rt::mod32);
                break;
              case 4:
                helper = reinterpret_cast<uint64_t>(rt::mod64);
                break;
            }
            break;
          case BinaryOpKind::kModuloUnsigned:
            switch (bytes_from_cint_type(instr->getOperand(0)->type())) {
              case 1:
              case 2:
                extend = Opcode::kZext;
                [[fallthrough]];
              case 3:
                helper = reinterpret_cast<uint64_t>(rt::modUnsigned32);
                break;
              case 4:
                helper = reinterpret_cast<uint64_t>(rt::modUnsigned64);
                break;
            }
            break;
          case BinaryOpKind::kPower:
            switch (bytes_from_cint_type(instr->getOperand(0)->type())) {
              case 1:
              case 2:
                extend = Opcode::kSext;
                [[fallthrough]];
              case 3:
                helper = reinterpret_cast<uint64_t>(rt::power32);
                break;
              case 4:
                helper = reinterpret_cast<uint64_t>(rt::power64);
                break;
            };
            break;
          case BinaryOpKind::kPowerUnsigned:
            switch (bytes_from_cint_type(instr->getOperand(0)->type())) {
              case 1:
              case 2:
                extend = Opcode::kZext;
                [[fallthrough]];
              case 3:
                helper = reinterpret_cast<uint64_t>(rt::powerUnsigned32);
                break;
              case 4:
                helper = reinterpret_cast<uint64_t>(rt::powerUnsigned64);
                break;
            };
            break;
          default:
            JIT_ABORT("not implemented");
        }

        // Verify CBools.
        if (instr->left()->isA(TCBool) && instr->right()->isA(TCBool)) {
          switch (instr->op()) {
            case BinaryOpKind::kAnd:
            case BinaryOpKind::kOr:
            case BinaryOpKind::kXor:
              break;
            default:
              JIT_ABORT(
                  "Unrecognized binary op {} for bool IntBinaryOp",
                  GetBinaryOpName(instr->op()));
          }
        }

        if (helper != 0) {
          Instruction* left = bbb.getDefInstr(instr->left());
          Instruction* right = bbb.getDefInstr(instr->right());
          if (extend.has_value()) {
            auto dt = Operand::k32bit;
            left = bbb.appendInstr(*extend, OutVReg{dt}, left);
            right = bbb.appendInstr(*extend, OutVReg{dt}, right);
          }
          bbb.appendInstr(
              instr->output(),
              Opcode::kCall,
              // TASK(T140174965): This should be MemImm.
              Imm{reinterpret_cast<uint64_t>(helper)},
              left,
              right);
        } else if (
            instr->op() == BinaryOpKind::kFloorDivide ||
            instr->op() == BinaryOpKind::kFloorDivideUnsigned) {
          // Divides take an extra zero argument.
          bbb.appendInstr(
              instr->output(), op, Imm{0}, instr->left(), instr->right());
        } else {
          bbb.appendInstr(instr->output(), op, instr->left(), instr->right());
        }

        break;
      }
      case hir::Opcode::kDoubleBinaryOp: {
        auto instr = &i.as<DoubleBinaryOp>();

        if (instr->op() == BinaryOpKind::kPower) {
          Type right_type = instr->right()->type();
          if (right_type.hasDoubleSpec() && right_type.doubleSpec() == 0.5) {
            bbb.appendCallInstruction(
                instr->output(), rt::sqrtDouble, instr->left());
          } else {
            bbb.appendCallInstruction(
                instr->output(),
                rt::powerDouble,
                instr->left(),
                instr->right());
          }
          break;
        }

        auto op = Opcode::kNop;
        switch (instr->op()) {
          case BinaryOpKind::kAdd: {
            op = Opcode::kFadd;
            break;
          }
          case BinaryOpKind::kSubtract: {
            op = Opcode::kFsub;
            break;
          }
          case BinaryOpKind::kMultiply: {
            op = Opcode::kFmul;
            break;
          }
          case BinaryOpKind::kTrueDivide: {
            op = Opcode::kFdiv;
            break;
          }
          default: {
            JIT_ABORT("Invalid operation for DoubleBinaryOp");
          }
        }

        bbb.appendInstr(instr->output(), op, instr->left(), instr->right());
        break;
      }
      case hir::Opcode::kPrimitiveCompare: {
        auto instr = &i.as<PrimitiveCompare>();
        // Float comparisons need NaN-correct condition codes, and the choice is
        // architecture-specific because comisd (x86-64) and fcmp (ARM64) expose
        // different flags for unordered (NaN) operands.  Pick the LIR opcode
        // (and operand order) so the opcode's standard condition, used both by
        // the standalone setcc/cset and by a compare fused into a branch
        // through compareToBranchCC, yields Python's result: every ordering
        // comparison involving a NaN is false, `NaN == NaN` is False, `Nan !=
        // NaN` is True.
        if (instr->left()->type() <= TCDouble) {
          Register* lhs = instr->left();
          Register* rhs = instr->right();
#if defined(CINDER_X86_64)
          // comisd sets unsigned-sense flags and reports unordered as CF=1, so
          // only the above / above-equal conditions are false for NaN.  Express
          // every ordering as > / >=, swapping operands for < / <=.  == / !=
          // have no NaN-correct single-instruction form (comisd folds unordered
          // into ZF), so build them from ordering comparisons:
          //   a == b == (a <= b) && (a >= b);  a != b == !(a == b)
          // Floats are neither signed nor unsigned, so the signed and unsigned
          // PrimitiveCompareOp variants denote the same ordering (Static Python
          // `double` emits the unsigned variants; the Python-float path emits
          // the natural ones).
          switch (instr->op()) {
            case PrimitiveCompareOp::kGreaterThan:
            case PrimitiveCompareOp::kGreaterThanUnsigned:
              bbb.appendInstr(
                  instr->output(),
                  Opcode::kCompare,
                  Condition::kUnsignedGT,
                  lhs,
                  rhs);
              break;
            case PrimitiveCompareOp::kGreaterThanEqual:
            case PrimitiveCompareOp::kGreaterThanEqualUnsigned:
              bbb.appendInstr(
                  instr->output(),
                  Opcode::kCompare,
                  Condition::kUnsignedGE,
                  lhs,
                  rhs);
              break;
            case PrimitiveCompareOp::kLessThan: // a < b == b > a
            case PrimitiveCompareOp::kLessThanUnsigned:
              bbb.appendInstr(
                  instr->output(),
                  Opcode::kCompare,
                  Condition::kUnsignedGT,
                  rhs,
                  lhs);
              break;
            case PrimitiveCompareOp::kLessThanEqual: // a <= b == b >= a
            case PrimitiveCompareOp::kLessThanEqualUnsigned:
              bbb.appendInstr(
                  instr->output(),
                  Opcode::kCompare,
                  Condition::kUnsignedGE,
                  rhs,
                  lhs);
              break;
            case PrimitiveCompareOp::kEqual:
            case PrimitiveCompareOp::kNotEqual: {
              Instruction* le = bbb.appendInstr(
                  OutVReg{Operand::k8bit},
                  Opcode::kCompare,
                  Condition::kUnsignedGE,
                  rhs,
                  lhs); // a <= b
              Instruction* ge = bbb.appendInstr(
                  OutVReg{Operand::k8bit},
                  Opcode::kCompare,
                  Condition::kUnsignedGE,
                  lhs,
                  rhs); // a >= b
              if (instr->op() == PrimitiveCompareOp::kEqual) {
                bbb.appendInstr(instr->output(), Opcode::kAnd, le, ge);
              } else {
                Instruction* eq = bbb.appendInstr(
                    OutVReg{Operand::k8bit}, Opcode::kAnd, le, ge);
                bbb.appendInstr(
                    instr->output(), Opcode::kXor, eq, Imm{1, DataType::k8bit});
              }
              break;
            }
            default:
              JIT_ABORT(
                  "Not a float comparison {}", static_cast<int>(instr->op()));
          }
#elif defined(CINDER_AARCH64)
          // fcmp leaves Z=0 for unordered operands and sets C=1, V=1.  Pick the
          // condition that is false for NaN on each ordering: GT/GE for > / >=
          // (signed opcodes), LO/LS for < / <= (unsigned opcodes).  EQ/NE key
          // off Z alone and are already NaN-correct.  Floats are neither signed
          // nor unsigned, so the signed and unsigned PrimitiveCompareOp
          // variants denote the same ordering (Static Python `double` emits the
          // unsigned variants; the Python-float path emits the natural ones).
          Condition cond;
          switch (instr->op()) {
            case PrimitiveCompareOp::kEqual:
              cond = Condition::kEqual;
              break;
            case PrimitiveCompareOp::kNotEqual:
              cond = Condition::kNotEqual;
              break;
            case PrimitiveCompareOp::kGreaterThan:
            case PrimitiveCompareOp::kGreaterThanUnsigned:
              cond = Condition::kSignedGT;
              break;
            case PrimitiveCompareOp::kGreaterThanEqual:
            case PrimitiveCompareOp::kGreaterThanEqualUnsigned:
              cond = Condition::kSignedGE;
              break;
            case PrimitiveCompareOp::kLessThan:
            case PrimitiveCompareOp::kLessThanUnsigned:
              cond = Condition::kUnsignedLT;
              break;
            case PrimitiveCompareOp::kLessThanEqual:
            case PrimitiveCompareOp::kLessThanEqualUnsigned:
              cond = Condition::kUnsignedLE;
              break;
            default:
              JIT_ABORT(
                  "Not a float comparison {}", static_cast<int>(instr->op()));
          }
          bbb.appendInstr(instr->output(), Opcode::kCompare, cond, lhs, rhs);
#else
          CINDER_UNSUPPORTED
#endif
          break;
        }
        Condition cond;
        switch (instr->op()) {
          case PrimitiveCompareOp::kEqual:
            cond = Condition::kEqual;
            break;
          case PrimitiveCompareOp::kNotEqual:
            cond = Condition::kNotEqual;
            break;
          case PrimitiveCompareOp::kGreaterThanUnsigned:
            cond = Condition::kUnsignedGT;
            break;
          case PrimitiveCompareOp::kGreaterThan:
            cond = Condition::kSignedGT;
            break;
          case PrimitiveCompareOp::kLessThanUnsigned:
            cond = Condition::kUnsignedLT;
            break;
          case PrimitiveCompareOp::kLessThan:
            cond = Condition::kSignedLT;
            break;
          case PrimitiveCompareOp::kGreaterThanEqualUnsigned:
            cond = Condition::kUnsignedGE;
            break;
          case PrimitiveCompareOp::kGreaterThanEqual:
            cond = Condition::kSignedGE;
            break;
          case PrimitiveCompareOp::kLessThanEqualUnsigned:
            cond = Condition::kUnsignedLE;
            break;
          case PrimitiveCompareOp::kLessThanEqual:
            cond = Condition::kSignedLE;
            break;
          default:
            JIT_ABORT("Not implemented {}", static_cast<int>(instr->op()));
        }
        bbb.appendInstr(
            instr->output(),
            Opcode::kCompare,
            cond,
            instr->left(),
            instr->right());
        break;
      }
      case hir::Opcode::kPrimitiveBoxBool: {
        // Boxing a boolean is a matter of selecting between Py_True and
        // Py_False.
        Register* dest = i.output();
        Register* src = i.getOperand(0);
        auto true_addr = reinterpret_cast<uint64_t>(Py_True);
        auto false_addr = reinterpret_cast<uint64_t>(Py_False);
        bbb.appendInstr(
            dest, Opcode::kSelect, src, Imm{true_addr}, Imm{false_addr});
        break;
      }
      case hir::Opcode::kUnaryNot: {
        // Negating a boxed boolean is a matter of flipping Py_True and
        // Py_False, which differ by a constant. XOR-ing with that constant
        // maps each singleton to the other.
        Register* dest = i.output();
        Register* src = i.getOperand(0);
        uint64_t flip = reinterpret_cast<uint64_t>(Py_True) ^
            reinterpret_cast<uint64_t>(Py_False);
        bbb.appendInstr(dest, Opcode::kXor, src, Imm{flip});
        break;
      }
      case hir::Opcode::kPrimitiveBox: {
        auto instr = &i.as<PrimitiveBox>();
        Instruction* src = bbb.getDefInstr(instr->value());
        Type src_type = instr->value()->type();
        hir::Register* output = instr->output();

        // Special case for an uninitialized variable, we'll load zero.
        if (src_type == TNullptr) {
          auto zero = reinterpret_cast<uint64_t>(smallInt(0).get());
          bbb.appendInstr(output, Opcode::kMove, Imm{zero, DataType::kObject});
          break;
        }
        if (src_type <= TCDouble) {
          bbb.appendCallInstruction(output, PyFloat_FromDouble, src);
          break;
        }

        // Extend to 64-bit integer.  Can skip doing so on 32-bit starting in
        // Python 3.14.
        if (src_type <= (TCUInt8 | TCUInt16 | TCUInt32)) {
          if (PY_VERSION_HEX < 0x030E0000 || !(src_type <= TCUInt32)) {
            src = bbb.appendInstr(Opcode::kZext, OutVReg{Operand::k64bit}, src);
          }
        } else if (src_type <= (TCInt8 | TCInt16 | TCInt32)) {
          if (PY_VERSION_HEX < 0x030E0000 || !(src_type <= TCInt32)) {
            src = bbb.appendInstr(Opcode::kSext, OutVReg{Operand::k64bit}, src);
          }
        }

        // Use the fixed-int functions in Python 3.14, size_t and Py_ssize_t
        // otherwise.
#if PY_VERSION_HEX >= 0x030E0000
        if (src_type <= TCUInt32) {
          bbb.appendCallInstruction(output, PyLong_FromUInt32, src);
        } else if (src_type <= TCInt32) {
          bbb.appendCallInstruction(output, PyLong_FromInt32, src);
        } else if (src_type <= TCUnsigned) {
          bbb.appendCallInstruction(output, PyLong_FromUInt64, src);
        } else if (src_type <= TCSigned) {
          bbb.appendCallInstruction(output, PyLong_FromInt64, src);
        } else {
          JIT_THROW("Don't know how to box {} type", src_type);
        }
#else
        if (src_type <= TCUnsigned) {
          bbb.appendCallInstruction(output, PyLong_FromSize_t, src);
        } else if (src_type <= TCSigned) {
          bbb.appendCallInstruction(output, PyLong_FromSsize_t, src);
        } else {
          JIT_THROW("Don't know how to box {} type", src_type);
        }
#endif
        break;
      }

      case hir::Opcode::kIsNegativeAndErrOccurred: {
        // Emit code to do the following:
        //   dst = (src == -1 && tstate->current_exception != nullptr) ? -1 : 0;

        auto instr = &i.as<IsNegativeAndErrOccurred>();
        Type src_type = instr->reg()->type();

        // We do have to widen to at least 32 bits due to calling convention
        // always passing a minimum of 32 bits.
        Instruction* src = bbb.getDefInstr(instr->reg());
        if (src_type <= (TCBool | TCInt8 | TCUInt8 | TCInt16 | TCUInt16)) {
          src = bbb.appendInstr(Opcode::kSext, OutVReg{Operand::k32bit}, src);
        }

        // Because a failed unbox to unsigned smuggles the bit pattern for a
        // signed -1 in the unsigned value, we can likewise just treat unsigned
        // as signed for purposes of checking for -1 here.
        Instruction* is_not_negative = bbb.appendInstr(
            Opcode::kCompare,
            Condition::kNotEqual,
            OutVReg{DataType::k8bit},
            src,
            Imm{static_cast<uint64_t>(-1), src->output()->dataType()});

        bbb.appendInstr(instr->output(), Opcode::kMove, Imm{0});

        auto check_err = bbb.allocateBlock();
        auto set_err = bbb.allocateBlock();
        auto done = bbb.allocateBlock();

        bbb.appendBranch(Opcode::kCondBranch, is_not_negative, done, check_err);
        bbb.switchBlock(check_err);

        constexpr int32_t kOffset = offsetof(PyThreadState, current_exception);
        Instruction* curexc = bbb.appendInstr(
            Opcode::kLoad, OutVReg{}, Ind{env_->asm_tstate, kOffset});

        Instruction* is_no_err_set = bbb.appendInstr(
            Opcode::kCompare,
            Condition::kEqual,
            OutVReg{Operand::k8bit},
            curexc,
            Imm{0});

        bbb.appendBranch(Opcode::kCondBranch, is_no_err_set, done, set_err);
        bbb.switchBlock(set_err);

        // Set to -1 in the error case.
        bbb.appendInstr(Opcode::kDec, instr->output());
        bbb.switchBlock(done);
        break;
      }

      case hir::Opcode::kPrimitiveUnbox: {
        auto instr = &i.as<PrimitiveUnbox>();
        Type ty = instr->type();
        Instruction* value = bbb.getDefInstr(instr->value());
        hir::Register* output = instr->output();

        // Booleans and doubles can be handled efficiently inline.
        if (ty <= TCBool) {
          auto py_true = reinterpret_cast<uint64_t>(Py_True);
          bbb.appendInstr(
              output,
              Opcode::kCompare,
              Condition::kEqual,
              value,
              Imm{py_true, Operand::kObject});
          break;
        } else if (ty <= TCDouble) {
          constexpr int32_t offset = offsetof(PyFloatObject, ob_fval);
          bbb.appendInstr(output, Opcode::kLoad, Ind{value, offset});
          break;
        } else if (ty <= TCInt64 && instr->value()->type() <= TLongCompact) {
          // Inline _PyLong_CompactValue: sign * (Py_ssize_t)ob_digit[0]
          // where sign = 1 - (lv_tag & 3).
          int32_t lv_tag_offset =
              static_cast<int32_t>(offsetof(PyLongObject, long_value.lv_tag));
          int32_t digit_offset =
              static_cast<int32_t>(offsetof(PyLongObject, long_value.ob_digit));
          // Load lv_tag
          Instruction* lv_tag = bbb.appendInstr(
              OutVReg{DataType::k64bit},
              Opcode::kLoad,
              Ind{value, lv_tag_offset});
          // sign = lv_tag & _PyLong_SIGN_MASK (i.e. & 3)
          Instruction* sign_bits = bbb.appendInstr(
              OutVReg{DataType::k64bit},
              Opcode::kAnd,
              lv_tag,
              Imm{_PyLong_SIGN_MASK});
          // sign = 1 - sign_bits
          Instruction* one =
              bbb.appendInstr(OutVReg{DataType::k64bit}, Opcode::kMove, Imm{1});
          Instruction* sign = bbb.appendInstr(
              OutVReg{DataType::k64bit}, Opcode::kSub, one, sign_bits);
          // Load ob_digit[0] as 32-bit unsigned, zero-extend to 64-bit
          Instruction* digit = bbb.appendInstr(
              OutVReg{DataType::k32bit},
              Opcode::kLoad,
              Ind{value, digit_offset, DataType::k32bit});
          Instruction* digit64 =
              bbb.appendInstr(OutVReg{DataType::k64bit}, Opcode::kZext, digit);
          // result = sign * digit
          bbb.appendInstr(i.output(), Opcode::kMul, sign, digit64);
          break;
        }

        // Integers require runtime helpers to handle range checks.
        if (ty <= TCUInt64) {
          bbb.appendCallInstruction(output, PyLong_AsSize_t, value);
        } else if (ty <= TCInt64) {
          bbb.appendCallInstruction(output, PyLong_AsSsize_t, value);
        } else if (ty <= TCUInt32) {
          bbb.appendCallInstruction(output, rt::unboxU32, value);
        } else if (ty <= TCInt32) {
          bbb.appendCallInstruction(output, rt::unboxI32, value);
        } else if (ty <= TCUInt16) {
          bbb.appendCallInstruction(output, rt::unboxU16, value);
        } else if (ty <= TCInt16) {
          bbb.appendCallInstruction(output, rt::unboxI16, value);
        } else if (ty <= TCUInt8) {
          bbb.appendCallInstruction(output, rt::unboxU8, value);
        } else if (ty <= TCInt8) {
          bbb.appendCallInstruction(output, rt::unboxI8, value);
        } else {
          JIT_THROW("Cannot unbox type {}", ty);
        }
        break;
      }
      case hir::Opcode::kIndexUnbox: {
        auto instr = &i.as<IndexUnbox>();
        bbb.appendCallInstruction(
            instr->output(),
            PyNumber_AsSsize_t,
            instr->getOperand(0),
            instr->exception());
        break;
      }
      case hir::Opcode::kPrimitiveUnaryOp: {
        auto instr = &i.as<PrimitiveUnaryOp>();
        switch (instr->op()) {
          case PrimitiveUnaryOpKind::kNegateInt:
            bbb.appendInstr(instr->output(), Opcode::kNegate, instr->value());
            break;
          case PrimitiveUnaryOpKind::kInvertInt:
            bbb.appendInstr(instr->output(), Opcode::kInvert, instr->value());
            break;
          case PrimitiveUnaryOpKind::kNotInt: {
            // Flipping a boolean can be done cheaply with an XOR.
            if (instr->value()->isA(TCBool)) {
              bbb.appendInstr(
                  instr->output(),
                  Opcode::kXor,
                  instr->value(),
                  Imm{1, DataType::k8bit});
              break;
            }

            bbb.appendInstr(
                instr->output(),
                Opcode::kCompare,
                Condition::kEqual,
                instr->value(),
                Imm{0, hirTypeToDataType(instr->value()->type())});
            break;
          }
          default:
            JIT_ABORT(
                "Not implemented unary op {}", static_cast<int>(instr->op()));
        }
        break;
      }
      case hir::Opcode::kReturn: {
        bbb.appendInstr(Opcode::kReturn);
        break;
      }
      case hir::Opcode::kSetCurrentAwaiter: {
        bbb.appendInvokeInstruction(
            rt::setCurrentAwaiter, i.getOperand(0), env_->asm_tstate);
        break;
      }
      case hir::Opcode::kYieldValue: {
        auto hir_instr = &i.as<YieldValue>();

        // 1. kStoreGenYieldPoint / kStoreGenYieldFromPoint: store yield point
        //    metadata and live regs.
        Instruction* store_instr;
        if (hir_instr->isYieldFrom()) {
          store_instr = bbb.appendInstr(Opcode::kStoreGenYieldFromPoint);
          // Add the sub-iterator as input 0 so that
          // emitStoreGenYieldPoint can capture its spill offset.
          store_instr->addOperands(
              VReg{bbb.getDefInstr(hir_instr->yieldFromIter())});
        } else {
          store_instr = bbb.appendInstr(Opcode::kStoreGenYieldPoint);
        }
        finishYield(bbb, store_instr, hir_instr);

        // 2. kBranchToYieldExit: terminates this block. The yield value
        //    flows to the exit epilogue via the CFG (phi + edge resolution).
        auto* branch = bbb.appendInstr(Opcode::kBranchToYieldExit);
        yield_exit_edges_.push_back(
            {branch->basicBlock(), bbb.getDefInstr(hir_instr->reg())});

        // 3. Split block: resume path starts in a new basic block.
        //    The resume block is added as a successor of the yield block
        //    later in finishFunction (after the exit epilogue successor),
        //    so that the register allocator can propagate liveness across
        //    the yield/resume boundary.
        BasicBlock* resume_block = bbb.allocateBlock();
        resume_blocks_.push_back(resume_block);

        bbb.switchBlock(resume_block);

        // 4. kResumeGenYield: bind resume label, load resumed inputs.
        //    Has output (the sent-in value) and takes tstate as input.
        bbb.appendInstr(
            hir_instr->output(), Opcode::kResumeGenYield, env_->asm_tstate);
        break;
      }
      case hir::Opcode::kInitialYield: {
        auto hir_instr = &i.as<InitialYield>();

        Instruction* footer = bbb.appendInstr(
            OutVReg{}, Opcode::kMove, PhyReg{env_->frame_base.frameBase()});
        Instruction* gen_obj = bbb.appendInstr(
            OutVReg{},
            Opcode::kLoad,
            Ind{footer, static_cast<int32_t>(offsetof(GenDataFooter, gen))});

        // Store yield point metadata (same as kYieldValue).
        Instruction* store = bbb.appendInstr(Opcode::kStoreGenYieldPoint);
        finishYield(bbb, store, hir_instr);

        // kBranchToYieldExit: terminates this block.
        auto* branch = bbb.appendInstr(Opcode::kBranchToYieldExit);
        yield_exit_edges_.push_back({branch->basicBlock(), gen_obj});

        // Split block: resume path starts in a new basic block.
        // Resume successor added in finishFunction (see kYieldValue).
        BasicBlock* resume_block = bbb.allocateBlock();
        resume_blocks_.push_back(resume_block);

        bbb.switchBlock(resume_block);

        // kResumeGenYield: bind resume label, load resumed inputs.
        bbb.appendInstr(
            hir_instr->output(), Opcode::kResumeGenYield, env_->asm_tstate);
        break;
      }
      case hir::Opcode::kAssign: {
        JIT_CHECK(false, "assign shouldn't be present");
      }
      case hir::Opcode::kBitCast: {
        // BitCasts are purely informative
        break;
      }
      case hir::Opcode::kCondBranch:
      case hir::Opcode::kCondBranchIterNotDone: {
        Instruction* cond = bbb.getDefInstr(i.getOperand(0));

        if (opcode == hir::Opcode::kCondBranchIterNotDone) {
          auto iter_done_addr =
              reinterpret_cast<uint64_t>(&rt::iterDoneSentinel);
          cond = bbb.appendInstr(
              Opcode::kSub,
              OutVReg{Operand::k64bit},
              cond,
              Imm{iter_done_addr});
        } else {
          // Branch on `x == True`-style compares of known bools with a
          // bit-test of a differing True/False address bit instead of
          // materializing the singleton.
          hir::Register* bool_op = nullptr;
          bool inverted = false;
          uintptr_t alt_mask = 0;
          if (matchBoolCompareBranch(
                  i.getOperand(0), bool_op, inverted, alt_mask)) {
            Instruction* bool_val = bbb.getDefInstr(bool_op);
            uintptr_t mask =
                (inverted && alt_mask != 0) ? alt_mask : trueFalseBitMask();
            cond = bbb.appendInstr(
                Opcode::kAnd, OutVReg{Operand::k64bit}, bool_val, Imm{mask});
            if (inverted && alt_mask == 0) {
              // No same-polarity bit exists, so complement the tested bit
              // to restore "nonzero means true".
              cond = bbb.appendInstr(
                  Opcode::kXor, OutVReg{Operand::k64bit}, cond, Imm{mask});
            }
          }
        }

        bbb.appendInstr(Opcode::kCondBranch, cond);
        break;
      }
      case hir::Opcode::kCondBranchCheckType: {
        auto& instr = i.as<CondBranchCheckType>();
        auto type = instr.type();
        Instruction* eq_res_var = nullptr;
        if (type.isExact()) {
          Instruction* reg = bbb.getDefInstr(instr.reg());
          constexpr int32_t kOffset = offsetof(PyObject, ob_type);
          Instruction* type_var =
              bbb.appendInstr(Opcode::kLoad, OutVReg{}, Ind{reg, kOffset});
          eq_res_var = bbb.appendInstr(
              Opcode::kCompare,
              Condition::kEqual,
              OutVReg{Operand::k8bit},
              type_var,
              Imm{reinterpret_cast<uint64_t>(type.uniquePyType()),
                  DataType::kObject});
        } else {
          eq_res_var = emitSubclassCheck(bbb, instr.getOperand(0), type);
        }
        bbb.appendInstr(Opcode::kCondBranch, eq_res_var);
        break;
      }
      case hir::Opcode::kDeleteAttr: {
        auto instr = &i.as<DeleteAttr>();
        Instruction* name = getNameFromIdx(bbb, instr);
        Instruction* call = bbb.appendInstr(
            Opcode::kCall,
            OutVReg{Operand::k32bit},
            // TASK(T140174965): This should be MemImm.
            Imm{reinterpret_cast<uint64_t>(PyObject_SetAttr)},
            instr->getOperand(0),
            name,
            Imm{0});
        appendGuard(bbb, InstrGuardKind::kNotNegative, *instr, call);
        break;
      }
      case hir::Opcode::kLoadAttr: {
        auto instr = &i.as<LoadAttr>();
        hir::Register* dst = instr->output();
        hir::Register* base = instr->getOperand(0);
        Instruction* name = getDirectName(bbb, instr->name());
        if (instr->hasDefault()) {
          bbb.appendCallInstruction(dst, rt::getOptionalAttr, base, name);
        } else if (getConfig().attr_caches) {
          auto cache = stable_storage_.allocateLoadAttrCache();
          env_->profileCollector().add(
              instr->frameState()->code, instr->bytecodeOffset(), cache);
          if constexpr (kInlineCachesTargetPromote) {
            // The cache picks its own entry point based on how many entries it
            // holds, so load the callee from the cache rather than baking it
            // in.
            bbb.appendIndirectCallInstruction(
                dst, cache->targetAddr(), base, name, cache);
          } else {
            bbb.appendCallInstruction(
                dst, jit::LoadAttrCache::invoke, base, name, cache);
          }
        } else {
          bbb.appendCallInstruction(dst, PyObject_GetAttr, base, name);
        }
        break;
      }
      case hir::Opcode::kLoadAttrSpecial: {
        auto instr = &i.as<LoadAttrSpecial>();
        bbb.appendCallInstruction(
            instr->output(),
            rt::lookupAttrSpecial,
            instr->getOperand(0),
            instr->id(),
            instr->failureFmtStr());
        break;
      }
      case hir::Opcode::kLoadTypeAttrCacheEntryType: {
        JIT_DCHECK(
            getConfig().attr_caches,
            "Inline caches must be enabled to use LoadTypeAttrCacheEntryType");
        auto instr = &i.as<LoadTypeAttrCacheEntryType>();
        LoadTypeAttrCache* cache = load_type_attr_caches_.at(instr->cacheId());
        PyTypeObject** addr = cache->typeAddr();
        bbb.appendInstr(instr->output(), Opcode::kLoad, MemImm{addr});
        break;
      }
      case hir::Opcode::kLoadTypeAttrCacheEntryValue: {
        JIT_DCHECK(
            getConfig().attr_caches,
            "Inline caches must be enabled to use LoadTypeAttrCacheEntryValue");
        auto instr = &i.as<LoadTypeAttrCacheEntryValue>();
        LoadTypeAttrCache* cache = load_type_attr_caches_.at(instr->cacheId());
        PyObject** addr = cache->valueAddr();
        bbb.appendInstr(instr->output(), Opcode::kLoad, MemImm{addr});
        break;
      }
      case hir::Opcode::kFillTypeAttrCache: {
        JIT_DCHECK(
            getConfig().attr_caches,
            "Inline caches must be enabled to use FillTypeAttrCacheItem");
        auto instr = &i.as<FillTypeAttrCache>();
        Instruction* name = getDirectName(bbb, instr->name());
        auto cache = load_type_attr_caches_.at(instr->cacheId());
        stable_storage_.addLoadTypeAttrCacheSite(
            instr->bytecodeOffset(), cache);
        bbb.appendCallInstruction(
            instr->output(),
            LoadTypeAttrCache::invoke,
            cache,
            instr->receiver(),
            name);
        break;
      }
      case hir::Opcode::kFillTypeMethodCache: {
        JIT_DCHECK(
            getConfig().attr_caches,
            "Inline caches must be enabled to use FillTypeMethodCache");
        auto instr = &i.as<FillTypeMethodCache>();
        Instruction* name = getNameFromIdx(bbb, instr);
        auto cache_entry = load_type_method_caches_.at(instr->cacheId());
        stable_storage_.addLoadTypeMethodCacheSite(
            instr->bytecodeOffset(), cache_entry);
        if (getConfig().collect_attr_cache_stats) {
          BorrowedRef<PyCodeObject> code = instr->frameState()->code;
          cache_entry->initCacheStats(
              PyUnicode_AsUTF8(code->co_filename),
              PyUnicode_AsUTF8(code->co_name));
        }
        appendCall2RetValues(
            bbb,
            *instr,
            LoadTypeMethodCache::lookupHelper,
            cache_entry,
            instr->receiver(),
            name);
        break;
      }
      case hir::Opcode::kLoadTypeMethodCacheEntryType: {
        JIT_DCHECK(
            getConfig().attr_caches,
            "Inline caches must be enabled to use "
            "LoadTypeMethodCacheEntryType");
        auto instr = &i.as<LoadTypeMethodCacheEntryType>();
        LoadTypeMethodCache* cache =
            load_type_method_caches_.at(instr->cacheId());
        PyTypeObject** addr = cache->typeAddr();
        bbb.appendInstr(instr->output(), Opcode::kLoad, MemImm{addr});
        break;
      }
      case hir::Opcode::kLoadTypeMethodCacheEntryValue: {
        JIT_DCHECK(
            getConfig().attr_caches,
            "Inline caches must be enabled to use "
            "LoadTypeMethodCacheEntryValue");
        auto instr = &i.as<LoadTypeMethodCacheEntryValue>();
        LoadTypeMethodCache* cache =
            load_type_method_caches_.at(instr->cacheId());
        appendCall2RetValues(
            bbb,
            *instr,
            LoadTypeMethodCache::getValueHelper,
            cache,
            instr->receiver());
        break;
      }
      case hir::Opcode::kLoadMethod: {
        auto instr = &i.as<LoadMethod>();
        hir::Register* base = instr->receiver();
        Instruction* name = getNameFromIdx(bbb, instr);
        if (getConfig().attr_caches) {
          auto cache =
              stable_storage_.allocateLoadMethodCache(instr->bytecodeOffset());
          env_->profileCollector().add(
              instr->frameState()->code, instr->bytecodeOffset(), cache);
          if (getConfig().collect_attr_cache_stats) {
            BorrowedRef<PyCodeObject> code = instr->frameState()->code;
            cache->initCacheStats(
                PyUnicode_AsUTF8(code->co_filename),
                PyUnicode_AsUTF8(code->co_name));
          }
          appendCall2RetValues(
              bbb, *instr, LoadMethodCache::lookupHelper, cache, base, name);
        } else {
          appendCall2RetValues(bbb, *instr, rt::getMethod, base, name);
        }
        break;
      }
      case hir::Opcode::kLoadModuleAttrCached: {
        JIT_DCHECK(
            getConfig().attr_caches,
            "Inline caches must be enabled to use LoadModuleAttrCached");
        auto instr = &i.as<LoadModuleAttrCached>();
        Instruction* name = getDirectName(bbb, instr->name());
        auto cache = stable_storage_.allocateLoadModuleAttrCache(
            instr->bytecodeOffset());
        bbb.appendCallInstruction(
            instr->output(),
            LoadModuleAttrCache::lookupHelper,
            cache,
            instr->getOperand(0),
            name);
        break;
      }
      case hir::Opcode::kLoadModuleMethodCached: {
        JIT_DCHECK(
            getConfig().attr_caches,
            "Inline caches must be enabled to use LoadModuleMethodCached");
        auto instr = &i.as<LoadModuleMethodCached>();
        Instruction* name = getNameFromIdx(bbb, instr);
        auto cache_entry = stable_storage_.allocateLoadModuleMethodCache(
            instr->bytecodeOffset());
        appendCall2RetValues(
            bbb,
            *instr,
            LoadModuleMethodCache::lookupHelper,
            cache_entry,
            instr->receiver(),
            name);
        break;
      }
      case hir::Opcode::kLoadMethodSuper: {
        auto instr = &i.as<LoadMethodSuper>();
        Instruction* name = getNameFromIdx(bbb, instr);
        appendCall2RetValues(
            bbb,
            *instr,
            rt::getMethodFromSuper,
            instr->globalSuper(),
            instr->type(),
            instr->receiver(),
            name,
            instr->noArgsInSuperCall());
        break;
      }
      case hir::Opcode::kLoadAttrSuper: {
        auto instr = &i.as<LoadAttrSuper>();
        Instruction* name = getNameFromIdx(bbb, instr);
        bbb.appendCallInstruction(
            instr->output(),
            rt::getAttrFromSuper,
            instr->globalSuper(),
            instr->type(),
            instr->receiver(),
            name,
            instr->noArgsInSuperCall());
        break;
      }
      case hir::Opcode::kBinaryOp: {
        auto bin_op = &i.as<BinaryOp>();

        // The op's inline cache entry point, or null when caching is disabled
        // or the op has no cache support.
        PyObject* (*cache_entry)(PyObject*, PyObject*, BinaryOpCache*) =
            nullptr;
        if (getConfig().binary_op_caches) {
          switch (bin_op->op()) {
            case BinaryOpKind::kAdd:
              cache_entry = BinaryOpCache::add;
              break;
            case BinaryOpKind::kMultiply:
              cache_entry = BinaryOpCache::multiply;
              break;
            case BinaryOpKind::kSubtract:
              cache_entry = BinaryOpCache::subtract;
              break;
            case BinaryOpKind::kTrueDivide:
              cache_entry = BinaryOpCache::trueDivide;
              break;
            default:
              break;
          }
        }

        if (cache_entry != nullptr) {
          BinaryOpCache* cache =
              stable_storage_.allocateBinaryOpCache(bin_op->op());
          env_->profileCollector().add(
              bin_op->frameState()->code, bin_op->bytecodeOffset(), cache);
          // Emit a direct call to the op-specific dispatch entry point. Each
          // entry point switches on the cache's per-op specialization enum.
          bbb.appendCallInstruction(
              bin_op->output(),
              cache_entry,
              bin_op->left(),
              bin_op->right(),
              cache);
        } else {
          // NB: This needs to be in the order that the values appear in the
          // BinaryOpKind enum
          static const binaryfunc helpers[] = {
              PyNumber_Add,
              PyNumber_And,
              PyNumber_FloorDivide,
              PyNumber_Lshift,
              PyNumber_MatrixMultiply,
              PyNumber_Remainder,
              PyNumber_Multiply,
              PyNumber_Or,
              nullptr, // PyNumber_Power is a ternary op.
              PyNumber_Rshift,
              PyObject_GetItem,
              PyNumber_Subtract,
              PyNumber_TrueDivide,
              PyNumber_Xor,
          };
          JIT_CHECK(
              static_cast<unsigned long>(bin_op->op()) < sizeof(helpers),
              "unsupported binop");
          auto op_kind = static_cast<int>(bin_op->op());

          if (bin_op->op() != BinaryOpKind::kPower) {
            bbb.appendCallInstruction(
                bin_op->output(),
                helpers[op_kind],
                bin_op->left(),
                bin_op->right());
          } else {
            bbb.appendCallInstruction(
                bin_op->output(),
                PyNumber_Power,
                bin_op->left(),
                bin_op->right(),
                Py_None);
          }
        }
        break;
      }
      case hir::Opcode::kLongBinaryOp: {
        auto instr = &i.as<LongBinaryOp>();
        if (instr->op() == BinaryOpKind::kPower) {
          bbb.appendCallInstruction(
              instr->output(),
              PyLong_Type.tp_as_number->nb_power,
              instr->left(),
              instr->right(),
              Py_None);
        } else {
          bbb.appendCallInstruction(
              instr->output(),
              instr->slotMethod(),
              instr->left(),
              instr->right());
        }
        break;
      }
      case hir::Opcode::kFloatBinaryOp: {
        auto instr = &i.as<FloatBinaryOp>();
        if (instr->op() == BinaryOpKind::kPower) {
          bbb.appendCallInstruction(
              instr->output(),
              PyFloat_Type.tp_as_number->nb_power,
              instr->left(),
              instr->right(),
              Py_None);
        } else {
          bbb.appendCallInstruction(
              instr->output(),
              instr->slotMethod(),
              instr->left(),
              instr->right());
        }
        break;
      }
      case hir::Opcode::kUnaryOp: {
        auto unary_op = &i.as<UnaryOp>();

        // NB: This needs to be in the order that the values appear in the
        // UnaryOpKind enum
        static const unaryfunc helpers[] = {
            rt::unaryNot,
            PyNumber_Negative,
            PyNumber_Positive,
            PyNumber_Invert,
        };
        JIT_CHECK(
            static_cast<unsigned long>(unary_op->op()) < sizeof(helpers),
            "unsupported unaryop");

        auto op_kind = static_cast<int>(unary_op->op());
        bbb.appendCallInstruction(
            unary_op->output(), helpers[op_kind], unary_op->operand());
        break;
      }
      case hir::Opcode::kIsInstance: {
        auto instr = &i.as<IsInstance>();
        Instruction* call_instr = bbb.appendCallInstruction(
            instr->output(),
            PyObject_IsInstance,
            instr->getOperand(0),
            instr->getOperand(1));
        appendGuard(bbb, InstrGuardKind::kNotNegative, *instr, call_instr);
        break;
      }
      case hir::Opcode::kCompare: {
        auto instr = &i.as<Compare>();
        // The op's inline cache entry point, or null when caching is disabled
        // or the op has no cache support.
        PyObject* (*cache_entry)(PyObject*, PyObject*, CompareCache*) = nullptr;
        if (getConfig().binary_op_caches) {
          switch (instr->op()) {
            case CompareOp::kEqual:
              cache_entry = CompareCache::equal;
              break;
            case CompareOp::kNotEqual:
              cache_entry = CompareCache::notEqual;
              break;
            case CompareOp::kLessThan:
              cache_entry = CompareCache::lessThan;
              break;
            case CompareOp::kLessThanEqual:
              cache_entry = CompareCache::lessThanEqual;
              break;
            case CompareOp::kGreaterThan:
              cache_entry = CompareCache::greaterThan;
              break;
            case CompareOp::kGreaterThanEqual:
              cache_entry = CompareCache::greaterThanEqual;
              break;
            default:
              break;
          }
        }

        if (cache_entry != nullptr) {
          CompareCache* cache =
              stable_storage_.allocateCompareCache(instr->op());
          env_->profileCollector().add(
              instr->frameState()->code, instr->bytecodeOffset(), cache);
          bbb.appendCallInstruction(
              instr->output(),
              cache_entry,
              instr->left(),
              instr->right(),
              cache);
        } else {
          int op = static_cast<int>(instr->op());
          JIT_CHECK(op >= Py_LT, "invalid compare op {}", op);
          JIT_CHECK(op <= Py_GE, "invalid compare op {}", op);
          bbb.appendCallInstruction(
              instr->output(),
              PyObject_RichCompare,
              instr->left(),
              instr->right(),
              op);
        }
        break;
      }
      case hir::Opcode::kLongCompare: {
        auto instr = &i.as<LongCompare>();

        bbb.appendCallInstruction(
            instr->output(),
            PyLong_Type.tp_richcompare,
            instr->left(),
            instr->right(),
            static_cast<int>(instr->op()));
        break;
      }
      case hir::Opcode::kUnicodeCompare: {
        auto instr = &i.as<UnicodeCompare>();

        bbb.appendCallInstruction(
            instr->output(),
            PyUnicode_Type.tp_richcompare,
            instr->left(),
            instr->right(),
            static_cast<int>(instr->op()));
        break;
      }
      case hir::Opcode::kUnicodeConcat: {
        auto instr = &i.as<UnicodeConcat>();

        bbb.appendCallInstruction(
            instr->output(),
            PyUnicode_Concat,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kUnicodeEqual: {
        auto instr = &i.as<UnicodeEqual>();
        // Explicitly calling the internal _PyUnicode_Equal here because it
        // skips type checks.  Will need to switch to PyUnicode_Equal if it ever
        // stops being exported.
        bbb.appendCallInstruction(
            instr->output(), _PyUnicode_Equal, instr->left(), instr->right());
        break;
      }
      case hir::Opcode::kUnicodeRepeat: {
        auto instr = &i.as<UnicodeRepeat>();

        bbb.appendCallInstruction(
            instr->output(),
            PyUnicode_Type.tp_as_sequence->sq_repeat,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kUnicodeSubscr: {
        auto instr = &i.as<UnicodeSubscr>();

        bbb.appendCallInstruction(
            instr->output(),
            PyUnicode_Type.tp_as_sequence->sq_item,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kCompareBool: {
        auto instr = &i.as<CompareBool>();
        Instruction* call_instr;
        // Set when a `not in` fast path calls into a temporary: the
        // result is negated after the guard below, so the guard still
        // sees the unnegated contains result.
        Instruction* contains_result = nullptr;
        const bool is_contains =
            instr->op() == CompareOp::kIn || instr->op() == CompareOp::kNotIn;
        const Type rhs_type = instr->right()->type();
        const bool rhs_type_known = rhs_type <= TUnicodeExact ||
            rhs_type <= TDictExact || rhs_type <= (TSetExact | TFrozenSetExact);
        if (is_contains && rhs_type_known) {
          if (instr->op() == CompareOp::kIn) {
            if (rhs_type <= TUnicodeExact) {
              call_instr = bbb.appendCallInstruction(
                  instr->output(),
                  PyUnicode_Contains,
                  instr->right(),
                  instr->left());
            } else if (rhs_type <= TDictExact) {
              call_instr = bbb.appendCallInstruction(
                  instr->output(),
                  PyDict_Contains,
                  instr->right(),
                  instr->left());
            } else if (rhs_type <= (TSetExact | TFrozenSetExact)) {
              // Not PySet_Contains, which skips the fallback for set keys,
              // e.g. `{1} in {frozenset({1})}`.
              call_instr = bbb.appendCallInstruction(
                  instr->output(),
                  PySet_Type.tp_as_sequence->sq_contains,
                  instr->right(),
                  instr->left());
            } else {
              call_instr = bbb.appendCallInstruction(
                  instr->output(),
                  PySequence_Contains,
                  instr->right(),
                  instr->left());
            }
          } else {
            if (rhs_type <= TUnicodeExact) {
              contains_result = bbb.appendCallInstruction(
                  OutVReg{Operand::k8bit},
                  PyUnicode_Contains,
                  instr->right(),
                  instr->left());
            } else if (rhs_type <= TDictExact) {
              contains_result = bbb.appendCallInstruction(
                  OutVReg{Operand::k8bit},
                  PyDict_Contains,
                  instr->right(),
                  instr->left());
            } else {
              // Not PySet_Contains, which skips the fallback for set keys,
              // e.g. `{1} in {frozenset({1})}`.
              contains_result = bbb.appendCallInstruction(
                  OutVReg{Operand::k8bit},
                  PySet_Type.tp_as_sequence->sq_contains,
                  instr->right(),
                  instr->left());
            }
            call_instr = contains_result;
          }
        } else if (is_contains && getConfig().binary_op_caches) {
          // The container type is not known statically. The ContainsCache
          // gathers the type observed at runtime so a recompile can
          // specialize from the profile. Its entry points take the
          // operands in CompareBool order: the needle first, then the
          // container.
          ContainsCache* cache = stable_storage_.allocateContainsCache();
          env_->profileCollector().add(
              instr->frameState()->code, instr->bytecodeOffset(), cache);
          int (*cache_entry)(PyObject*, PyObject*, ContainsCache*) =
              instr->op() == CompareOp::kIn ? ContainsCache::contains
                                            : ContainsCache::notContains;
          call_instr = bbb.appendCallInstruction(
              instr->output(),
              cache_entry,
              instr->left(),
              instr->right(),
              cache);
        } else if (instr->op() == CompareOp::kIn) {
          call_instr = bbb.appendCallInstruction(
              instr->output(),
              PySequence_Contains,
              instr->right(),
              instr->left());
        } else if (instr->op() == CompareOp::kNotIn) {
          call_instr = bbb.appendCallInstruction(
              instr->output(),
              rt::notContainsBool,
              instr->right(),
              instr->left());
        } else if (
            (instr->op() == CompareOp::kEqual ||
             instr->op() == CompareOp::kNotEqual) &&
            (instr->left()->type() <= TUnicodeExact ||
             instr->right()->type() <= TUnicodeExact)) {
          call_instr = bbb.appendCallInstruction(
              instr->output(),
              rt::unicodeEquals,
              instr->left(),
              instr->right(),
              static_cast<int>(instr->op()));
        } else if (
            (instr->op() == CompareOp::kEqual ||
             instr->op() == CompareOp::kNotEqual) &&
            (isTypeWithReasonablePointerEq(instr->left()->type()) ||
             isTypeWithReasonablePointerEq(instr->right()->type()))) {
          call_instr = bbb.appendCallInstruction(
              instr->output(),
              PyObject_RichCompareBool,
              instr->left(),
              instr->right(),
              static_cast<int>(instr->op()));
        } else {
          call_instr = bbb.appendCallInstruction(
              instr->output(),
              rt::richCompareBool,
              instr->left(),
              instr->right(),
              static_cast<int>(instr->op()));
        }
        appendGuard(bbb, InstrGuardKind::kNotNegative, *instr, call_instr);
        if (contains_result != nullptr) {
          bbb.appendInstr(
              instr->output(),
              Opcode::kXor,
              contains_result,
              Imm{1, DataType::k8bit});
        }
        break;
      }
      case hir::Opcode::kCopyDictWithoutKeys: {
        auto instr = &i.as<CopyDictWithoutKeys>();
        bbb.appendCallInstruction(
            instr->output(),
            rt::copyDictWithoutKeys,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kIncref: {
        makeIncref(bbb, i, false);
        break;
      }
      case hir::Opcode::kXIncref: {
        makeIncref(bbb, i, true);
        break;
      }
      case hir::Opcode::kMaterializeRef: {
        if constexpr (kFreeThreadedBuild) {
          makeMaterializeRef(bbb, bbb.getDefInstr(i.getOperand(0)), i.output());
        } else {
          JIT_ABORT("Deferred RC is only used with FT");
        }
        break;
      }
      case hir::Opcode::kDecref: {
        makeDecref(bbb, i, false);
        break;
      }
      case hir::Opcode::kXDecref: {
        makeDecref(bbb, i, true);
        break;
      }
      case hir::Opcode::kBatchDecref: {
        auto instr = &i.as<BatchDecref>();
        [[maybe_unused]] std::size_t deopt_idx = 0;
        if constexpr (kFreeThreadedBuild) {
          deopt_idx = env_->addDeoptMetadata(*instr);
          storeActiveDeoptIndex(bbb, deopt_idx);
        }
        Instruction* lir = appendVarArgCall(
            bbb,
            reinterpret_cast<uint64_t>(rt::batchDecref),
            instr->getOperands());
        if constexpr (kFreeThreadedBuild) {
          registerCallSiteLiveValues(
              lir,
              CallSiteLiveValueData{
                  deopt_idx, createCallSiteLiveValuesInstr(bbb, *instr)});
        }

        break;
      }
      case hir::Opcode::kDeopt: {
        appendGuardAlwaysFail(bbb, i.as<DeoptBase>());
        break;
      }
      case hir::Opcode::kUnreachable: {
        bbb.appendInstr(Opcode::kUnreachable);
        break;
      }
      case hir::Opcode::kDeoptPatchpoint: {
        const auto& instr = i.as<DeoptPatchpoint>();
        std::size_t deopt_id = bbb.makeDeoptMetadata();
        auto& regstates = instr.liveRegs();
        Instruction* lir = bbb.appendInstr(
            Opcode::kDeoptPatchpoint, MemImm{instr.patcher()}, Imm{deopt_id});
        DeoptLiveRegFilter live_reg_filter{instr};
        for (const auto& reg_state : regstates) {
          if (!live_reg_filter.isUsed(reg_state)) {
            continue;
          }
          lir->addOperands(VReg{bbb.getDefInstr(reg_state.reg)});
        }
        break;
      }
      case hir::Opcode::kRaiseAwaitableError: {
        const auto& instr = i.as<RaiseAwaitableError>();
        bbb.appendInvokeInstruction(
            rt::formatAwaitableError,
            env_->asm_tstate,
            instr.getOperand(0),
            instr.isAEnter());
        appendGuardAlwaysFail(bbb, instr);
        break;
      }
      case hir::Opcode::kCheckErrOccurred: {
        const auto& instr = i.as<DeoptBase>();
        constexpr int32_t kOffset = offsetof(PyThreadState, current_exception);
        Instruction* load = bbb.appendInstr(
            Opcode::kLoad, OutVReg{}, Ind{env_->asm_tstate, kOffset});
        appendGuard(bbb, InstrGuardKind::kZero, instr, load);
        break;
      }
      case hir::Opcode::kCheckExc:
      case hir::Opcode::kCheckField:
      case hir::Opcode::kCheckFreevar:
      case hir::Opcode::kCheckNeg:
      case hir::Opcode::kCheckVar:
      case hir::Opcode::kGuard:
      case hir::Opcode::kGuardIs: {
        const auto& instr = i.as<DeoptBase>();
        auto kind = InstrGuardKind::kNotZero;
        if (instr.isCheckNeg()) {
          kind = InstrGuardKind::kNotNegative;
        } else if (instr.isGuardIs()) {
          kind = InstrGuardKind::kIs;
          // Keep the guard target object alive for the lifetime of the compiled
          // code.  Without this, the object can be freed and its
          // memory reused.
          BorrowedRef<> target_obj = instr.as<hir::GuardIs>().target();
          if (target_obj) {
            env_->addReference(target_obj);
          }
        }
        Instruction* value = bbb.getDefInstr(instr.getOperand(0));
        // Strip dynamic deferred RC tag before comparison.
        if constexpr (kFreeThreadedBuild) {
          if (kind == InstrGuardKind::kIs) {
            value = bbb.appendInstr(
                OutVReg{DataType::kObjectUntagged},
                Opcode::kAnd,
                value,
                Imm{~static_cast<uint64_t>(jit::kPyObjectTagBits),
                    DataType::k64bit});
          }
        }
        appendGuard(bbb, kind, instr, value);
        break;
      }
      case hir::Opcode::kGuardType: {
        const auto& instr = i.as<DeoptBase>();
        Type target = i.as<hir::GuardType>().target();
        // Keep the guard target type alive for the lifetime of the compiled
        // code.  The machine code embeds a raw PyTypeObject* for the type
        // comparison, with no other owner.
        Instruction* value = bbb.getDefInstr(instr.getOperand(0));
        if constexpr (kFreeThreadedBuild) {
          // Strip dynamic deferred RC tag before comparison.
          value = bbb.appendInstr(
              OutVReg{DataType::kObjectUntagged},
              Opcode::kAnd,
              value,
              Imm{~static_cast<uint64_t>(jit::kPyObjectTagBits),
                  DataType::k64bit});
        }

        // Don't guard the type if it's already known to be a long exact and
        // we're guarding compactness.
        if (!(target <= TLongCompact) ||
            !(instr.getOperand(0)->type() <= TLongExact)) {
          if (BorrowedRef<PyTypeObject> type_obj = target.uniquePyType()) {
            env_->addReference(type_obj.getObj());
          }
          appendGuard(bbb, InstrGuardKind::kHasType, instr, value);
        }
        if (target <= TLongCompact) {
          // Load lv_tag from PyLongObject and check < (2 << 3) i.e. < 16.
          int32_t lv_tag_offset =
              static_cast<int32_t>(offsetof(PyLongObject, long_value.lv_tag));
          Instruction* lv_tag = bbb.appendInstr(
              OutVReg{DataType::k64bit},
              Opcode::kLoad,
              Ind{value, lv_tag_offset});
          auto guard = bbb.appendInstr(
              Opcode::kCompare,
              Condition::kUnsignedLT,
              OutVReg{DataType::k8bit},
              lv_tag,
              Imm{2 << _PyLong_NON_SIZE_BITS});
          appendGuard(bbb, InstrGuardKind::kNotZero, instr, guard);
        }
        break;
      }
      case hir::Opcode::kRefineType: {
        break;
      }
      case hir::Opcode::kLoadGlobalCached: {
        auto instr = &i.as<LoadGlobalCached>();
        PyObject* globals = instr->globals();
        JIT_CHECK(
            PyDict_CheckExact(globals),
            "Globals should be a dict, but is actually a {}",
            Py_TYPE(globals)->tp_name);
        env_->addReference(globals);
        PyObject* builtins = instr->builtins();
        JIT_CHECK(
            PyDict_CheckExact(builtins),
            "Builtins should be a dict, but is actually a {}",
            Py_TYPE(builtins)->tp_name);
        env_->addReference(builtins);
        bbb.appendInstr(
            instr->output(),
            Opcode::kLoad,
            MemoryOrder::kRelaxed,
            MemImm{instr->cache()});
        break;
      }
      case hir::Opcode::kLoadGlobal: {
        auto instr = &i.as<LoadGlobal>();
        Instruction* name = getNameFromIdx(bbb, instr);
        PyObject* builtins = instr->frameState()->builtins;
        env_->addReference(builtins);
        PyObject* globals = instr->frameState()->globals;
        env_->addReference(globals);
        bbb.appendCallInstruction(
            instr->output(), rt::loadGlobal, globals, builtins, name);
        break;
      }
      case hir::Opcode::kStoreAttr: {
        auto instr = &i.as<StoreAttr>();
        hir::Register* base = instr->getOperand(0);
        Instruction* name = getNameFromIdx(bbb, instr);
        hir::Register* value = instr->getOperand(1);
        if (getConfig().attr_caches) {
          auto cache =
              stable_storage_.allocateStoreAttrCache(instr->bytecodeOffset());
          env_->profileCollector().add(
              instr->frameState()->code, instr->bytecodeOffset(), cache);
          // See kLoadAttr: the callee lives in the cache.
          Instruction* result;
          if constexpr (kInlineCachesTargetPromote) {
            result = bbb.appendIndirectCallInstruction(
                OutVReg{Operand::k32bit},
                cache->targetAddr(),
                base,
                name,
                value,
                cache);
          } else {
            result = bbb.appendCallInstruction(
                OutVReg{Operand::k32bit},
                jit::StoreAttrCache::invoke,
                base,
                name,
                value,
                cache);
          }
          appendGuard(bbb, InstrGuardKind::kNotNegative, *instr, result);
        } else {
          Instruction* result = bbb.appendCallInstruction(
              OutVReg{Operand::k32bit}, PyObject_SetAttr, base, name, value);
          appendGuard(bbb, InstrGuardKind::kNotNegative, *instr, result);
        }
        break;
      }
      case hir::Opcode::kVectorCall: {
        auto& hir_instr = i.as<VectorCall>();
        if (translateSpecializedCall(bbb, hir_instr)) {
          break;
        }
        if (TranslateJitToJitCall(bbb, hir_instr)) {
          break;
        }
        const bool has_kwargs = hir_instr.flags() & CallFlags::KwArgs;
        auto operands = hir_instr.getOperands();
        const size_t num_values = operands.size() - 1 - (has_kwargs ? 1 : 0);
        hir::Register* kwnames =
            has_kwargs ? operands[operands.size() - 1] : nullptr;
        auto values = operands.subspan(1, num_values);
        Instruction* callable = bbb.getDefInstr(hir_instr.func());
        const Type func_type = hir_instr.func()->type();
        vectorcallfunc type_vectorcall = nullptr;
        if (func_type <= TType && func_type.hasObjectSpec()) {
          BorrowedRef<PyTypeObject> type{func_type.objectSpec()};
          if (PyType_HasFeature(type, Py_TPFLAGS_IMMUTABLETYPE)) {
            type_vectorcall = type->tp_vectorcall;
          }
        }
        if (func_type <= TFunc) {
          // TFunc is exactly PyFunctionObject, so its vectorcall slot is
          // always populated. Load and call it directly rather than paying for
          // the type-flag test, slot load, and result check that
          // _PyObject_VectorcallTstate would do. Python functions check the
          // eval breaker themselves.
          Instruction* callee = bbb.getDefInstr(hir_instr.func());
          Instruction* vectorcall_ptr = bbb.appendInstr(
              OutVReg{Operand::k64bit},
              Opcode::kLoad,
              kFreeThreadedBuild ? MemoryOrder::kRelaxed : MemoryOrder::kNone,
              Ind{callee,
                  static_cast<int32_t>(offsetof(PyFunctionObject, vectorcall)),
                  Operand::k64bit});
          appendVectorCall(
              bbb,
              hir_instr.output(),
              vectorcall_ptr,
              {callable},
              values,
              kwnames,
              /*args_offset=*/false);
        } else if (type_vectorcall != nullptr) {
          appendVectorCall(
              bbb,
              hir_instr.output(),
              reinterpret_cast<uint64_t>(type_vectorcall),
              {callable},
              values,
              kwnames,
              /*args_offset=*/false);
        } else if (hir_instr.flags() & CallFlags::SkipPeriodicCheck) {
          appendVectorCall(
              bbb,
              hir_instr.output(),
              reinterpret_cast<uint64_t>(PyObject_Vectorcall),
              {callable},
              values,
              kwnames,
              /*args_offset=*/true);
        } else {
          // Calls without a known direct vectorcall target need to check the
          // eval breaker. We do this in a helper instead of injecting it after
          // every call.
          appendVectorCall(
              bbb,
              hir_instr.output(),
              // TASK(T140174965): This should be MemImm.
              reinterpret_cast<uint64_t>(rt::vectorcallTstate),
              {env_->asm_tstate, callable},
              values,
              kwnames,
              /*args_offset=*/true);
        }
        break;
      }
      case hir::Opcode::kCallCFunc: {
        const auto kFuncPtrMap = std::to_array({
#define FUNC_PTR(name, ...) (void*)name,
            CallCFunc_FUNCS(FUNC_PTR)
#undef FUNC_PTR
        });

        auto& hir_instr = i.as<CallCFunc>();
        auto func_ptr = kFuncPtrMap[static_cast<int>(hir_instr.func())];
        Instruction* instr = bbb.appendInstr(
            hir_instr.output(),
            Opcode::kCall,
            Imm{reinterpret_cast<uint64_t>(func_ptr)});
        for (hir::Register* arg : hir_instr.getOperands()) {
          instr->addOperands(VReg{bbb.getDefInstr(arg)});
        }
        break;
      }
      case hir::Opcode::kCallEx: {
        auto& instr = i.as<CallEx>();
        bbb.appendCallInstruction(
            instr.output(),
            rt::callFunctionEx,
            instr.func(),
            instr.pargs(),
            instr.kwargs());
        break;
      }
      case hir::Opcode::kMaterializeFrameLocals: {
        auto& instr = i.as<MaterializeFrameLocals>();
        // The rewriter only emits this for top-level calls, and callees
        // containing these calls can't be inlined, so this always executes in
        // the function's own frame.
        Instruction* frame = env_->asm_interpreter_frame;
        Instruction* locals = appendArgsArray(
            bbb, instr.getOperands(), /*scratch_slots=*/0, /*strip_tags=*/true);
        if (locals == nullptr) {
          bbb.appendInvokeInstruction(
              rt::materializeFrameLocals, frame, nullptr, size_t{0});
        } else {
          bbb.appendInvokeInstruction(
              rt::materializeFrameLocals, frame, locals, instr.numOperands());
        }
        break;
      }
      case hir::Opcode::kClearFrameLocals: {
        auto& instr = i.as<ClearFrameLocals>();
        bbb.appendInvokeInstruction(
            rt::clearFrameLocals,
            env_->asm_interpreter_frame,
            instr.numLocals());
        break;
      }
      case hir::Opcode::kCallInd: {
        auto& hir_instr = i.as<CallInd>();
        JIT_THROW_IF(
            hir_instr.returnsPrimitive() && hir_instr.numOutputs() != 2,
            "Primitive CallInd<{}> requires a success output",
            hir_instr.name());
        // Non-null only for a two-word struct return on Windows, which is the
        // one case not returned in registers.
        Instruction* ret_struct = nullptr;
#if defined(CINDER_X86_64) && defined(_WIN32)
        if (hir_instr.returnsStruct()) {
          // The Microsoft x64 ABI returns such a struct through a hidden
          // buffer whose pointer is passed ahead of the declared arguments,
          // rather than in a second register.
          ret_struct = bbb.appendInstr(
              OutVReg{},
              Opcode::kLea,
              Stk{PhyLocation(env_->win_struct_ret_offset)});
        }
#endif
        Instruction* instr = ret_struct == nullptr
            ? bbb.appendInstr(
                  hir_instr.output(),
                  Opcode::kCall,
                  VReg{bbb.getDefInstr(hir_instr.func())})
            : bbb.appendInstr(
                  OutVReg{},
                  Opcode::kCall,
                  VReg{bbb.getDefInstr(hir_instr.func())},
                  VReg{ret_struct});
        for (std::size_t op = 0; op < hir_instr.argCount(); op++) {
          instr->addOperands(VReg{bbb.getDefInstr(hir_instr.arg(op))});
        }
        if (ret_struct != nullptr) {
          bbb.appendInstr(
              hir_instr.output(), Opcode::kLoad, Ind{ret_struct, 0});
          bbb.appendInstr(
              hir_instr.output(1), Opcode::kLoad, Ind{ret_struct, 8});
        } else if (hir_instr.numOutputs() > 1) {
          appendMoveFromSecondReturnReg(bbb, hir_instr.output(1));
        }
        appendGuard(
            bbb,
            InstrGuardKind::kNotZero,
            hir_instr,
            hir_instr.output(hir_instr.returnsPrimitive() ? 1 : 0));
        break;
      }
      case hir::Opcode::kCallIntrinsic: {
        auto& hir_instr = i.as<CallIntrinsic>();
        uint64_t func_addr;
        switch (hir_instr.numOperands()) {
          case 1: {
#if PY_VERSION_HEX >= 0x030E0000
            const intrinsic_func1 func =
                _PyIntrinsics_UnaryFunctions[hir_instr.index()].func;
#else
            const instrinsic_func1 func =
                _PyIntrinsics_UnaryFunctions[hir_instr.index()];
#endif
            func_addr = reinterpret_cast<uint64_t>(func);
            break;
          }
          case 2: {
#if PY_VERSION_HEX >= 0x030E0000
            const intrinsic_func2 func =
                _PyIntrinsics_BinaryFunctions[hir_instr.index()].func;
#else
            const instrinsic_func2 func =
                _PyIntrinsics_BinaryFunctions[hir_instr.index()];
#endif
            func_addr = reinterpret_cast<uint64_t>(func);
            break;
          }
          default:
            JIT_ABORT(
                "CallIntrinsic only supported with 1 or 2 args, got {}",
                hir_instr.numOperands());
        }
        Instruction* instr =
            bbb.appendInstr(hir_instr.output(), Opcode::kCall, Imm{func_addr});
        instr->addOperands(VReg{env_->asm_tstate});
        for (hir::Register* arg : hir_instr.getOperands()) {
          instr->addOperands(VReg{bbb.getDefInstr(arg)});
        }
        break;
      }
      case hir::Opcode::kCallMethod: {
        auto& hir_instr = i.as<CallMethod>();
        const bool has_kwargs = hir_instr.flags() & CallFlags::KwArgs;
        auto operands = hir_instr.getOperands();
        // The args array starts at operand 1: the receiver (or null
        // placeholder) that rt::call consumes or shifts past. Operand 0 is
        // the callable, passed as a separate C argument below.
        const size_t num_values = operands.size() - 1 - (has_kwargs ? 1 : 0);
        hir::Register* kwnames =
            has_kwargs ? operands[operands.size() - 1] : nullptr;
        appendVectorCall(
            bbb,
            hir_instr.output(),
            // TASK(T140174965): This should be MemImm.
            hir_instr.flags() & CallFlags::SkipPeriodicCheck
                ? reinterpret_cast<uint64_t>(rt::callSkipPeriodicCheck)
                : reinterpret_cast<uint64_t>(rt::call),
            {env_->asm_tstate, bbb.getDefInstr(hir_instr.func())},
            operands.subspan(1, num_values),
            kwnames,
            /*args_offset=*/true);
        break;
      }

      case hir::Opcode::kCallStatic: {
        auto& hir_instr = i.as<CallStatic>();
        std::vector<Instruction*> args;
        // Generate the argument conversions before the call.
        for (hir::Register* reg_arg : hir_instr.getOperands()) {
          Instruction* arg = bbb.getDefInstr(reg_arg);
          Type src_type = reg_arg->type();
          if (src_type <= (TCBool | TCUInt8 | TCUInt16)) {
            arg = bbb.appendInstr(Opcode::kZext, OutVReg{Operand::k64bit}, arg);
          } else if (src_type <= (TCInt8 | TCInt16)) {
            arg = bbb.appendInstr(Opcode::kSext, OutVReg{Operand::k64bit}, arg);
          }
          args.push_back(arg);
        }
        Instruction* instr = bbb.appendInstr(
            hir_instr.output(),
            Opcode::kCall,
            // TASK(T140174965): This should be MemImm.
            Imm{reinterpret_cast<uint64_t>(hir_instr.addr())});
        for (const auto& arg : args) {
          instr->addOperands(VReg{arg});
        }
        break;
      }
      case hir::Opcode::kCallStaticRetVoid: {
        auto& hir_instr = i.as<CallStaticRetVoid>();
        Instruction* instr = bbb.appendInstr(
            Opcode::kCall,
            // TASK(T140174965): This should be MemImm.
            Imm{reinterpret_cast<uint64_t>(hir_instr.addr())});
        for (hir::Register* arg : hir_instr.getOperands()) {
          instr->addOperands(VReg{bbb.getDefInstr(arg)});
        }
        break;
      }
      case hir::Opcode::kInvokeStaticFunction: {
        JITCompilationLock lock;

        auto instr = &i.as<InvokeStaticFunction>();
        auto nargs = instr->numOperands();
        PyFunctionObject* func = instr->func();

        std::stringstream ss;
        Instruction* lir;
        if (isJitCompiled(func)) {
          lir = bbb.appendInstr(
              instr->output(),
              Opcode::kCall,
              Imm{reinterpret_cast<uint64_t>(
                  JITRT_GET_STATIC_ENTRY(func->vectorcall))});
        } else {
          void** indir = env_->ctx->findFunctionEntryCache(func->func_code);
          env_->function_indirections.emplace(func, indir);
          Instruction* move = bbb.appendInstr(
              OutVReg{Operand::k64bit}, Opcode::kLoad, MemImm{indir});

          lir = bbb.appendInstr(instr->output(), Opcode::kCall, move);
        }

        for (size_t argIdx = 0; argIdx < nargs; argIdx++) {
          lir->addOperands(VReg{bbb.getDefInstr(instr->getOperand(argIdx))});
        }
        // functions that return primitives will signal error via edx/xmm1
        auto kind = InstrGuardKind::kNotZero;
        Type ret_type = instr->retType();
        if (ret_type <= TCDouble) {
          appendGuard(
              bbb,
              kind,
              *instr,
              PhyReg{
                  codegen::arch::reg_double_auxilary_return_loc,
                  Operand::kDouble});
        } else if (ret_type <= TPrimitive) {
          appendGuard(
              bbb,
              kind,
              *instr,
              PhyReg{
                  codegen::arch::reg_general_auxilary_return_loc,
                  Operand::k32bit});
        } else {
          appendGuard(bbb, kind, *instr, instr->output());
        }
        break;
      }

      case hir::Opcode::kLoadField: {
        auto instr = &i.as<LoadField>();
        hir::Register* dest = instr->output();
        Instruction* receiver = bbb.getDefInstr(instr->receiver());
        auto offset = static_cast<int32_t>(instr->offset());
        bbb.appendInstr(
            dest,
            Opcode::kLoad,
            Ind{receiver, offset, hirTypeToDataType(dest->type())});
        break;
      }

      case hir::Opcode::kLoadInd: {
        auto instr = &i.as<LoadInd>();
        hir::Register* dest = instr->output();
        bbb.appendInstr(
            dest,
            Opcode::kLoad,
            MemImm{
                const_cast<void*>(instr->addr()),
                hirTypeToDataType(dest->type())});
        break;
      }

      case hir::Opcode::kLoadFieldAddress: {
        auto instr = &i.as<LoadFieldAddress>();
        hir::Register* dest = instr->output();
        Instruction* object = bbb.getDefInstr(instr->object());
        Instruction* offset = bbb.getDefInstr(instr->offset());
        bbb.appendInstr(dest, Opcode::kLea, Ind{object, offset});
        break;
      }

      case hir::Opcode::kStoreField: {
        auto instr = &i.as<StoreField>();
        Instruction* lir = bbb.appendInstr(
            OutInd{
                bbb.getDefInstr(instr->receiver()),
                static_cast<int32_t>(instr->offset())},
            Opcode::kStore,
            instr->value());
        lir->output()->setDataType(lir->getInput(0)->dataType());
        break;
      }

      case hir::Opcode::kCast: {
        auto instr = &i.as<Cast>();
        PyObject* (*func)(PyObject*, PyTypeObject*);
        if (instr->pytype() == &PyFloat_Type) {
          bbb.appendCallInstruction(
              instr->output(),
              instr->optional() ? rt::castToFloatOptional : rt::castToFloat,
              instr->value());
          break;
        } else if (instr->exact()) {
          func = instr->optional() ? rt::castOptionalExact : rt::castExact;
        } else {
          func = instr->optional() ? rt::castOptional : rt::cast;
        }

        if (func == rt::cast) {
          emitCast(bbb, instr);
        } else {
          bbb.appendCallInstruction(
              instr->output(), func, instr->value(), instr->pytype());
        }
        break;
      }

      case hir::Opcode::kTpAlloc: {
        auto instr = &i.as<TpAlloc>();

        bbb.appendCallInstruction(
            instr->output(),
            instr->pytype()->tp_alloc,
            instr->pytype(),
            /*nitems=*/static_cast<Py_ssize_t>(0));
        break;
      }

      case hir::Opcode::kMakeList: {
        auto instr = &i.as<MakeList>();
        bbb.appendCallInstruction(
            instr->output(),
            PyList_New,
            static_cast<Py_ssize_t>(instr->nvalues()));
        break;
      }
      case hir::Opcode::kMakeTuple: {
        auto instr = &i.as<MakeTuple>();
        bbb.appendCallInstruction(
            instr->output(),
            PyTuple_New,
            static_cast<Py_ssize_t>(instr->nvalues()));
        break;
      }
      case hir::Opcode::kInitListElements: {
        auto instr = &i.as<InitListElements>();
        Instruction* ob_item = bbb.appendInstr(
            Opcode::kLoad,
            OutVReg{Operand::k64bit},
            Ind{bbb.getDefInstr(instr->list()),
                offsetof(PyListObject, ob_item)});
        emitStorePairs(bbb, ob_item, 0, *instr, 1, instr->nvalues());
        break;
      }
      case hir::Opcode::kInitTupleElements: {
        auto instr = &i.as<InitTupleElements>();
        Instruction* tuple = bbb.getDefInstr(instr->tuple());
        emitStorePairs(
            bbb,
            tuple,
            static_cast<int32_t>(offsetof(PyTupleObject, ob_item)),
            *instr,
            1,
            instr->nvalues());
        if constexpr (PY_VERSION_HEX >= 0x030F0000) {
          emitNewTupleUntrack(bbb, tuple, *instr);
        }
        break;
      }
      case hir::Opcode::kMatchClass: {
        const auto& instr = i.as<MatchClass>();
        bbb.appendCallInstruction(
            instr.output(),
            _PyEval_MatchClass,
            env_->asm_tstate,
            instr.getOperand(0),
            instr.getOperand(1),
            instr.getOperand(2),
            instr.getOperand(3));
        break;
      }
      case hir::Opcode::kMatchKeys: {
        auto instr = &i.as<MatchKeys>();
        bbb.appendCallInstruction(
            instr->output(),
            _PyEval_MatchKeys,
            env_->asm_tstate,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kLoadTupleItem: {
        auto instr = &i.as<LoadTupleItem>();
        hir::Register* dest = instr->output();
        Instruction* tuple = bbb.getDefInstr(instr->tuple());
        auto item_offset = static_cast<int32_t>(
            offsetof(PyTupleObject, ob_item) + instr->idx() * kPointerSize);
        bbb.appendInstr(dest, Opcode::kLoad, Ind{tuple, item_offset});
        break;
      }
      case hir::Opcode::kCheckSequenceBounds: {
        auto instr = &i.as<CheckSequenceBounds>();
        auto type = instr->getOperand(1)->type();
        Instruction* seq = bbb.getDefInstr(instr->getOperand(0));
        Instruction* idx = bbb.getDefInstr(instr->getOperand(1));
        bool is_signed = type <= (TCInt8 | TCInt16 | TCInt32);
        if (is_signed || type <= (TCUInt8 | TCUInt16 | TCUInt32)) {
          // Widen by the index's own signedness, as the interpreter does.
          idx = bbb.appendInstr(
              is_signed ? Opcode::kSext : Opcode::kZext,
              OutVReg{DataType::k64bit},
              idx);
        }
        // Inline fast path: 0 <= idx < Py_SIZE(seq), tested with a single
        // unsigned compare (a negative index wraps around to a huge unsigned
        // value). Negative indexes and out-of-bounds accesses still go
        // through rt::checkSequenceBounds, which normalizes negative indexes
        // and raises IndexError exactly as before.
        constexpr int32_t kSizeOffset = offsetof(PyVarObject, ob_size);
        Instruction* size = bbb.appendInstr(
            Opcode::kLoad, OutVReg{DataType::k64bit}, Ind{seq, kSizeOffset});
        Instruction* in_bounds = bbb.appendInstr(
            Opcode::kCompare,
            Condition::kUnsignedLT,
            OutVReg{DataType::k8bit},
            idx,
            size);
        BasicBlock* fast = bbb.allocateBlock();
        BasicBlock* slow = bbb.allocateBlock();
        BasicBlock* merge = bbb.allocateBlock();
        BasicBlock* continuation = bbb.allocateBlock();
        bbb.appendBranch(Opcode::kCondBranch, in_bounds, fast, slow);

        bbb.switchBlock(fast);
        IncomingEdge fast_edge = fast->addSuccessor(merge);

        bbb.switchBlock(slow);
        Instruction* checked = bbb.appendCallInstruction(
            OutVReg{DataType::k64bit}, rt::checkSequenceBounds, seq, idx);
        IncomingEdge slow_edge = slow->addSuccessor(merge);

        bbb.switchBlock(merge);
        Instruction* result =
            bbb.appendInstr(Opcode::kPhi, OutVReg{DataType::k64bit});
        result->addPhiInput(fast_edge, idx);
        result->addPhiInput(slow_edge, checked);

        bbb.appendBlock(continuation);
        bbb.appendInstr(instr->output(), Opcode::kMove, result);
        break;
      }
      case hir::Opcode::kLoadArrayItem: {
        auto instr = &i.as<LoadArrayItem>();
        hir::Register* dest = instr->output();
        Instruction* ob_item = bbb.getDefInstr(instr->ob_item());
        Instruction* idx = bbb.getDefInstr(instr->idx());
        int32_t offset = instr->offset();
        // Might know the index at compile-time.
        auto ind = Ind{ob_item, idx, instr->type().sizeInBytes(), offset};
        if (instr->idx()->type().hasIntSpec()) {
          auto scaled_offset = static_cast<int32_t>(
              instr->idx()->type().intSpec() * instr->type().sizeInBytes() +
              offset);
          ind = Ind{ob_item, scaled_offset};
        }
        bbb.appendInstr(dest, Opcode::kLoad, ind);
        break;
      }
      case hir::Opcode::kStoreArrayItem: {
        auto instr = &i.as<StoreArrayItem>();
        Instruction* ob_item = bbb.getDefInstr(instr->ob_item());
        Instruction* idx = bbb.getDefInstr(instr->idx());
        Instruction* value = bbb.getDefInstr(instr->value());
        auto sizeBytes = instr->type().sizeInBytes();
        auto dt = hirTypeToDataType(instr->type());
        // Might know the index at compile-time.
        auto ind = OutInd{ob_item, idx, sizeBytes, 0, dt};
        if (instr->idx()->type().hasIntSpec()) {
          auto scaled_offset =
              static_cast<int32_t>(instr->idx()->type().intSpec() * sizeBytes);
          ind = OutInd{ob_item, scaled_offset, dt};
        }
        bbb.appendInstr(ind, Opcode::kStore, value);
        break;
      }
      case hir::Opcode::kLoadSplitDictItem: {
        auto instr = &i.as<LoadSplitDictItem>();
        Register* dict = instr->getOperand(0);
        // Users of LoadSplitDictItem are required to verify that dict has a
        // split table, so it's safe to load and access ma_values with no
        // additional checks here.
        Instruction* ma_values = bbb.appendInstr(
            OutVReg{DataType::k64bit},
            Opcode::kLoad,
            Ind{bbb.getDefInstr(dict),
                static_cast<int32_t>(offsetof(PyDictObject, ma_values))});
        bbb.appendInstr(
            instr->output(),
            Opcode::kLoad,
            Ind{ma_values,
                static_cast<int32_t>(instr->itemIdx() * sizeof(PyObject*))});
        break;
      }
      case hir::Opcode::kMakeCheckedList: {
        auto instr = &i.as<MakeCheckedList>();
        bbb.appendCallInstruction(
            instr->output(),
            Ci_CheckedList_New,
            instr->type().typeSpec(),
            static_cast<Py_ssize_t>(instr->nvalues()));
        break;
      }
      case hir::Opcode::kMakeCheckedDict: {
        auto instr = &i.as<MakeCheckedDict>();
        auto capacity = instr->getCapacity();
        if (capacity == 0) {
          bbb.appendCallInstruction(
              instr->output(), Ci_CheckedDict_New, instr->type().typeSpec());
        } else {
          bbb.appendCallInstruction(
              instr->output(),
              Ci_CheckedDict_NewPresized,
              instr->type().typeSpec(),
              static_cast<Py_ssize_t>(capacity));
        }
        break;
      }
      case hir::Opcode::kMakeDict: {
        auto instr = &i.as<MakeDict>();
        auto capacity = instr->getCapacity();
        if (capacity == 0) {
          bbb.appendCallInstruction(instr->output(), PyDict_New);
        } else {
          bbb.appendCallInstruction(
              instr->output(),
              _PyDict_NewPresized,
              static_cast<Py_ssize_t>(capacity));
        }
        break;
      }
      case hir::Opcode::kMakeSet: {
        auto instr = &i.as<MakeSet>();
        bbb.appendCallInstruction(instr->output(), PySet_New, nullptr);
        break;
      }
      case hir::Opcode::kDictUpdate: {
        bbb.appendCallInstruction(
            i.output(),
            rt::dictUpdate,
            env_->asm_tstate,
            i.getOperand(0),
            i.getOperand(1));
        break;
      }
      case hir::Opcode::kDictMerge: {
        bbb.appendCallInstruction(
            i.output(),
            rt::dictMerge,
            env_->asm_tstate,
            i.getOperand(0),
            i.getOperand(1),
            i.getOperand(2));
        break;
      }
      case hir::Opcode::kMergeSetUnpack: {
        auto instr = &i.as<MergeSetUnpack>();
        bbb.appendCallInstruction(
            instr->output(),
            _PySet_Update,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kSetDictItem: {
        auto instr = &i.as<SetDictItem>();
        if constexpr (kFreeThreadedBuild) {
          // TODO(T250369690): Need thread-safe checked collections
          bbb.appendCallInstruction(
              instr->output(),
              PyDict_SetItem,
              instr->getOperand(0),
              instr->getOperand(1),
              instr->getOperand(2));
        } else {
          bbb.appendCallInstruction(
              instr->output(),
              Ci_DictOrChecked_SetItem,
              instr->getOperand(0),
              instr->getOperand(1),
              instr->getOperand(2));
        }
        break;
      }
      case hir::Opcode::kSetSetItem: {
        auto instr = &i.as<SetSetItem>();
        bbb.appendCallInstruction(
            instr->output(),
            PySet_Add,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kSetUpdate: {
        auto instr = &i.as<SetUpdate>();
        bbb.appendCallInstruction(
            instr->output(),
            _PySet_Update,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kStoreSubscr: {
        auto instr = &i.as<StoreSubscr>();
        Instruction* result = bbb.appendCallInstruction(
            OutVReg{Operand::k32bit},
            PyObject_SetItem,
            instr->getOperand(0),
            instr->getOperand(1),
            instr->getOperand(2));
        appendGuard(bbb, InstrGuardKind::kNotNegative, *instr, result);
        break;
      }
      case hir::Opcode::kDictSubscr: {
        auto instr = &i.as<DictSubscr>();
        bbb.appendCallInstruction(
            instr->output(),
            PyDict_Type.tp_as_mapping->mp_subscript,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kLoadMappingArg: {
        auto& instr = i.as<LoadMappingArg>();
        bbb.appendCallInstruction(
            instr.output(),
            rt::loadMappingArg,
            instr.getOperand(0),
            instr.getOperand(1),
            instr.getOperand(2));
        break;
      }
      case hir::Opcode::kListSubscr: {
        if constexpr (kFreeThreadedBuild) {
          auto instr = &i.as<ListSubscr>();
          bbb.appendCallInstruction(
              instr->output(),
              rt::listSubscript,
              instr->getOperand(0),
              instr->getOperand(1));
          break;
        } else {
          JIT_THROW("ListSubscr only available for FT Python");
        }
      }
      case hir::Opcode::kInPlaceOp: {
        auto instr = &i.as<InPlaceOp>();

        // NB: This needs to be in the order that the values appear in the
        // InPlaceOpKind enum
        static const binaryfunc helpers[] = {
            PyNumber_InPlaceAdd,
            PyNumber_InPlaceAnd,
            PyNumber_InPlaceFloorDivide,
            PyNumber_InPlaceLshift,
            PyNumber_InPlaceMatrixMultiply,
            PyNumber_InPlaceRemainder,
            PyNumber_InPlaceMultiply,
            PyNumber_InPlaceOr,
            nullptr, // Power is a ternaryfunc
            PyNumber_InPlaceRshift,
            PyNumber_InPlaceSubtract,
            PyNumber_InPlaceTrueDivide,
            PyNumber_InPlaceXor,
        };
        JIT_CHECK(
            static_cast<unsigned long>(instr->op()) < sizeof(helpers),
            "unsupported inplaceop");

        auto op_kind = static_cast<int>(instr->op());

        if (instr->op() != InPlaceOpKind::kPower) {
          bbb.appendCallInstruction(
              instr->output(), helpers[op_kind], instr->left(), instr->right());
        } else {
          bbb.appendCallInstruction(
              instr->output(),
              PyNumber_InPlacePower,
              instr->left(),
              instr->right(),
              Py_None);
        }
        break;
      }
      case hir::Opcode::kBranch: {
        break;
      }
      case hir::Opcode::kBuildSlice: {
        auto instr = &i.as<BuildSlice>();

        bbb.appendCallInstruction(
            instr->output(),
            PySlice_New,
            instr->start(),
            instr->stop(),
            instr->step() != nullptr ? instr->step() : nullptr);

        break;
      }
      case hir::Opcode::kGetIter: {
        auto instr = &i.as<GetIter>();
        bbb.appendCallInstruction(
            instr->output(), PyObject_GetIter, instr->getOperand(0));
        break;
      }
      case hir::Opcode::kGetLength: {
        auto instr = &i.as<GetLength>();
        bbb.appendCallInstruction(
            instr->output(), rt::getLength, instr->getOperand(0));
        break;
      }
      case hir::Opcode::kPhi: {
        auto instr = &i.as<Phi>();
        bbb.appendInstr(instr->output(), Opcode::kPhi);
        // The phi's operands will get filled out later, once we have LIR
        // definitions for all HIR values.
        break;
      }
      case hir::Opcode::kMakeFunction: {
        auto instr = &i.as<MakeFunction>();
        auto code = instr->getOperand(0);
        auto qualname = instr->getOperand(1);

        BorrowedRef<> globals_obj = instr->frameState()->globals;
        env_->addReference(globals_obj);
        Instruction* globals = bbb.appendInstr(
            OutVReg{},
            Opcode::kMove,
            // TASK(T140174965): This should be MemImm.
            Imm{reinterpret_cast<uint64_t>(globals_obj.get()),
                Operand::kObject});

        if (!qualname->isA(TNullptr)) {
          bbb.appendCallInstruction(
              instr->output(),
              PyFunction_NewWithQualName,
              code,
              globals,
              qualname);
        } else {
          bbb.appendCallInstruction(
              instr->output(), PyFunction_New, code, globals);
        }
        break;
      }
      case hir::Opcode::kSetFunctionAttr: {
        auto instr = &i.as<SetFunctionAttr>();

        bbb.appendInstr(
            OutInd{
                bbb.getDefInstr(instr->base()),
                static_cast<int32_t>(instr->offset())},
            Opcode::kStore,
            instr->value());
        break;
      }
      case hir::Opcode::kListAppend: {
        auto instr = &i.as<ListAppend>();

        if constexpr (kFreeThreadedBuild) {
          // TODO(T250369690): Need thread-safe checked collections
          bbb.appendCallInstruction(
              instr->output(),
              PyList_Append,
              instr->getOperand(0),
              instr->getOperand(1));
        } else {
          bbb.appendCallInstruction(
              instr->output(),
              Ci_ListOrCheckedList_Append,
              instr->getOperand(0),
              instr->getOperand(1));
        }
        break;
      }
      case hir::Opcode::kListExtend: {
        auto instr = &i.as<ListExtend>();
        bbb.appendCallInstruction(
            instr->output(),
            __Invoke_PyList_Extend,
            env_->asm_tstate,
            instr->getOperand(0),
            instr->getOperand(1));
        break;
      }
      case hir::Opcode::kMakeTupleFromList: {
        auto instr = &i.as<MakeTupleFromList>();
        bbb.appendCallInstruction(
            instr->output(), PyList_AsTuple, instr->getOperand(0));
        break;
      }
      case hir::Opcode::kGetTuple: {
        auto instr = &i.as<GetTuple>();

        bbb.appendCallInstruction(
            instr->output(), PySequence_Tuple, instr->getOperand(0));
        break;
      }
      case hir::Opcode::kInvokeIterNext: {
        auto instr = &i.as<InvokeIterNext>();
        bbb.appendCallInstruction(
            instr->output(), rt::invokeIterNext, instr->getOperand(0));
        break;
      }
      case hir::Opcode::kLoadEvalBreaker: {
        hir::Register* dest = i.output();
#if PY_VERSION_HEX >= 0x030D0000
        Instruction* tstate = env_->asm_tstate;
        // tstate->ceval.eval_breaker
        static_assert(
            sizeof(reinterpret_cast<PyThreadState*>(0)->eval_breaker) == 8,
            "Eval breaker is not a 8 byte value");
        bbb.appendInstr(
            dest,
            Opcode::kLoad,
            MemoryOrder::kRelaxed,
            Ind{tstate, offsetof(PyThreadState, eval_breaker)});
#else
        // eval_breaker is in the runtime, which the code is generated against,
        // load it directly.
        static_assert(
            sizeof(reinterpret_cast<PyThreadState*>(0)
                       ->interp->ceval.eval_breaker) == 4,
            "Eval breaker is not a 4 byte value");
        bbb.appendInstr(
            dest,
            Opcode::kLoad,
            MemoryOrder::kRelaxed,
            MemImm{
                reinterpret_cast<int*>(
                    &ThreadedCompileContext::interpreter()->ceval.eval_breaker),
                DataType::k32bit});
#endif
        break;
      }
      case hir::Opcode::kAtQuiescentState: {
        if constexpr (kFreeThreadedBuild) {
          bbb.appendInvokeInstruction(rt::atQuiescentState, env_->asm_tstate);
        }
        break;
      }
      case hir::Opcode::kLoadRecompileCounterAddr: {
        bbb.appendInstr(
            i.output(),
            Opcode::kMove,
            Imm{reinterpret_cast<uint64_t>(recompileCounter())});
        break;
      }
      case hir::Opcode::kRunPeriodicTasks: {
        switch (func_->frame_mode) {
          case FrameMode::kFramed: {
            auto helper = _Py_HandlePending;
            bbb.appendCallInstruction(i.output(), helper, env_->asm_tstate);
            break;
          }
          case FrameMode::kLazyRoot: {
            Instruction* root_frame = bbb.appendInstr(
                OutVReg{},
                Opcode::kLea,
                Stk{PhyLocation(
                    static_cast<int32_t>(
                        -jit::frameHeaderSize(func_->code) +
                        jit::kFrameHeaderOverhead))});
            bbb.appendCallInstruction(
                i.output(),
                rt::runPeriodicTasksWithRootFrame,
                env_->asm_tstate,
                root_frame,
                env_->asm_func,
                env_->code_rt,
                rootInstrPtr(i));
            break;
          }
          case FrameMode::kHiddenRoot:
            bbb.appendCallInstruction(
                i.output(),
                rt::runPeriodicTasksWithHiddenFrames,
                env_->asm_tstate);
            break;
        }
        break;
      }
      case hir::Opcode::kSnapshot: {
        // Snapshots are purely informative
        break;
      }
      case hir::Opcode::kUseObj: {
        // UseObjs are purely informative
        break;
      }
      case hir::Opcode::kEndGeneratorFrame: {
        JIT_CHECK(is_gen_, "EndGeneratorFrame outside of a generator");
        bbb.annotateNext("EndGeneratorFrame: mark the generator finished");
        auto* gen_ptr = bbb.appendInstr(
            OutVReg{},
            Opcode::kLoad,
            Ind{env_->frame_base.frameBase(),
                static_cast<int32_t>(offsetof(GenDataFooter, gen))});
        static_assert(sizeof(PyGenObject::gi_frame_state) == 1);
        auto* gi_store = bbb.appendInstr(
            OutInd{
                gen_ptr,
                static_cast<int32_t>(offsetof(PyGenObject, gi_frame_state))},
            Opcode::kStore,
            Imm{static_cast<uint64_t>(kGenFinishedFrameState),
                DataType::k8bit});
        gi_store->output()->setDataType(DataType::k8bit);
        break;
      }
      case hir::Opcode::kUseType: {
        // UseTypes are purely informative
        break;
      }
      case hir::Opcode::kHintType: {
        // HintTypes are purely informative
        break;
      }
      case hir::Opcode::kProfileUseTypes: {
        const auto& use = i.as<ProfileUseTypes>();
        env_->profileCollector().add(use.location(), use.entry());
        // The collector only borrows the referenced objects, so keep them
        // alive for the lifetime of the compiled code.
        collectProfileEntryRefs(
            use.entry(), [&](BorrowedRef<> obj) { env_->addReference(obj); });
        break;
      }
      case hir::Opcode::kBeginInlinedFunction: {
        auto instr = &i.as<BeginInlinedFunction>();
        // Track references for code, globals, builtins, func.
        BorrowedRef<PyCodeObject> code = instr->code();
        env_->addReference(code.getObj());
        PyObject* globals = instr->globals();
        env_->addReference(globals);
        PyObject* builtins = instr->builtins();
        env_->addReference(builtins);
        PyObject* func = instr->func();
        env_->addReference(func);

        if (instr->lazyFrames()) {
          // Lazy frames are never observed except through a deopt, which
          // materializes them entirely from metadata, so nothing is stored.
          // The frames stay unlinked until reification links them, and
          // EndInlinedFunction is a nop for them.
          bbb.annotateNext("Inlined function");
          break;
        }

        // The caller frame for the `previous` field.  `frameOffsetBefore` lands
        // on the start of the caller's frame slot.  The non-inlined root
        // frame's interpreter frame sits kFrameHeaderOverhead into its slot, so
        // we add the overhead in that case.  When the caller is itself an
        // inlined frame, its interpreter frame pointer *is* frameOffsetOf (==
        // frameOffsetBefore here, see getInlinedFrame), so the overhead must
        // not be added.
        bool caller_is_root = instr->callerFrameState()->parent == nullptr;
        Py_ssize_t caller_frame_offset = frameOffsetBefore(instr) +
            (caller_is_root ? static_cast<Py_ssize_t>(kFrameHeaderOverhead)
                            : 0);
        Instruction* caller_frame = bbb.appendInstr(
            OutVReg{DataType::k64bit},
            Opcode::kLea,
            Stk{PhyLocation(static_cast<int32_t>(caller_frame_offset))});

        // There is already an interpreter frame for the caller function.
        Instruction* callee_frame = getInlinedFrame(bbb, instr);

        // Resolve executable and funcobj values based on version.
#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
        BorrowedRef<> frame_reifier;
        auto existing_reifier = inline_code_to_reifier_.find(code);
        if (existing_reifier == inline_code_to_reifier_.end()) {
          frame_reifier = instr->reifier();
          env_->addReference(frame_reifier);
          inline_code_to_reifier_.emplace(code, frame_reifier.get());
        } else {
          frame_reifier = existing_reifier->second;
        }
        PyObject* executable_obj = frame_reifier.get();
        PyObject* funcobj_val = func;
#elif defined(ENABLE_LIGHTWEIGHT_FRAMES)
        PyObject* executable_obj = code.getObj();
        PyObject* funcobj_val = cinderx::getModuleState()->frame_reifier;
#else
        // Without LW frames: no reifier, store code and func directly.
        PyObject* executable_obj = code.getObj();
        PyObject* funcobj_val = func;
#endif

        // Deferred-RC code object on a free-threaded build (see Preloader):
        // store a deferred-tagged stackref instead of taking a reference.
        bool executable_deferred = false;
#if defined(Py_GIL_DISABLED) && PY_VERSION_HEX >= 0x030E0000 && \
    !defined(ENABLE_LIGHTWEIGHT_FRAMES)
        executable_deferred =
            instr->executableImmortal() && !_Py_IsImmortal(executable_obj);
#endif

        // Build frame init plan using the shared table with an inlined
        // value provider.  The table defines WHICH fields to init; the
        // lambda defines WHERE each value comes from.
        Instruction* executable_reg = nullptr;
        Instruction* funcobj_reg = nullptr;
        static_assert(
            FRAME_OWNED_BY_THREAD == 0, "FRAME_OWNED_BY_THREAD has changed");
        auto plan = FrameInitPlan::build(
            [&](FrameFieldKind kind,
                [[maybe_unused]] DataType dt) -> Instruction* {
              switch (kind) {
                case FrameFieldKind::kExecutable:
#ifdef Py_GIL_DISABLED
                  if (executable_deferred) {
                    executable_reg = bbb.appendInstr(
                        OutVReg{DataType::k64bit},
                        Opcode::kMove,
                        Imm{reinterpret_cast<uint64_t>(executable_obj) |
                                kDeferredRcTag,
                            DataType::k64bit});
                    return executable_reg;
                  }
#endif
                  executable_reg =
                      bbb.appendInstr(OutVReg{}, Opcode::kMove, executable_obj);
                  return executable_reg;
                case FrameFieldKind::kFrameReifier:
                  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
                    executable_reg = bbb.appendInstr(
                        OutVReg{}, Opcode::kMove, executable_obj);
                    return executable_reg;
                  } else {
                    funcobj_reg =
                        bbb.appendInstr(OutVReg{}, Opcode::kMove, funcobj_val);
                    return funcobj_reg;
                  }
                case FrameFieldKind::kFuncObj:
                  funcobj_reg =
                      bbb.appendInstr(OutVReg{}, Opcode::kMove, funcobj_val);
                  return funcobj_reg;
                case FrameFieldKind::kFrameHeaderFunc: {
                  uintptr_t header;
                  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
                    header = JIT_FRAME_INLINED;
                  } else {
                    header =
                        reinterpret_cast<uintptr_t>(func) | JIT_FRAME_INLINED;
                  }
                  return bbb.appendInstr(OutVReg{}, Opcode::kMove, header);
                }
                case FrameFieldKind::kThreadState:
                  return env_->asm_tstate;
                case FrameFieldKind::kCodeRuntime:
                  return bbb.appendInstr(
                      OutVReg{dt},
                      Opcode::kMove,
                      Imm{reinterpret_cast<uint64_t>(env_->code_rt), dt});
                case FrameFieldKind::kPrevFrame:
                  return caller_frame;
                case FrameFieldKind::kInstrPtr: {
                  _Py_CODEUNIT* code_start;
                  if constexpr (PY_VERSION_HEX >= 0x030E0000) {
                    code_start = _PyCode_CODE(code.get());
                  } else {
                    code_start = _PyCode_CODE(code.get()) - 1;
                  }
                  return bbb.appendInstr(OutVReg{}, Opcode::kMove, code_start);
                }
                case FrameFieldKind::kStackPointer:
#if PY_VERSION_HEX >= 0x030E0000
                  return bbb.appendInstr(
                      OutVReg{DataType::k64bit},
                      Opcode::kLea,
                      Stk{PhyLocation(
                          static_cast<int32_t>(
                              frameOffsetOf(instr) +
                              offsetof(_PyInterpreterFrame, localsplus) +
                              initialFrameStackDepth(code) * kPointerSize))});
#else
                  return bbb.appendInstr(
                      OutVReg{dt},
                      Opcode::kMove,
                      Imm{static_cast<uint64_t>(code->co_nlocalsplus), dt});
#endif
                case FrameFieldKind::kBuiltins:
                  return bbb.appendInstr(OutVReg{}, Opcode::kMove, builtins);
                case FrameFieldKind::kGlobals:
                  return bbb.appendInstr(OutVReg{}, Opcode::kMove, globals);
                case FrameFieldKind::kZero:
                case FrameFieldKind::kOwnerThread:
                  return nullptr;
                case FrameFieldKind::kFrameFlagsByte: {
#if CINDER_FRAME_HAS_JIT_MARKER
                  return bbb.appendInstr(
                      OutVReg{dt}, Opcode::kMove, Imm{kInitialFrameFlags, dt});
#elif CINDER_FRAME_HAS_STACKPOINTER_VALID
                  // See the top-level frame path: set stackpointer_valid=1 in
                  // the visited/stackpointer_valid/lltrace bitfield byte.
                  _PyInterpreterFrame tmp;
                  uint8_t* byte = reinterpret_cast<uint8_t*>(&tmp) +
                      offsetof(_PyInterpreterFrame, owner) + 1;
                  *byte = 0;
                  tmp.stackpointer_valid = 1;
                  return bbb.appendInstr(
                      OutVReg{dt}, Opcode::kMove, Imm{*byte, dt});
#else
                  JIT_ABORT("kFrameFlagsByte is unsupported on this build");
#endif
                }
              }
              JIT_ABORT("Unexpected FrameFieldKind");
            },
            code->co_nlocalsplus);
        plan.emit(bbb, callee_frame);
#if PY_VERSION_HEX < 0x030E0000
        if (!instr->executableImmortal())
#endif
        {
          if (!executable_deferred) {
            bbb.annotateNext("Incref executable/reifier");
            makeIncref(bbb, executable_reg, false);
          }
        }

#ifdef ENABLE_LIGHTWEIGHT_FRAMES
        // The callee's InitFrameCellVars fills its frame's cell slots, but
        // until it runs they would hold stack garbage. EndInlinedFunction's
        // unlink and deopt materialization both read those slots assuming
        // valid cells or NULL, so zero them. (Without lightweight frames the
        // plan above already zeroes all localsplus slots.)
        if (code->co_nfreevars > 0) {
          int free_offset = code->co_nlocalsplus - code->co_nfreevars;
          bbb.annotateNext("Zero inlined frame cells");
          for (int idx = 0; idx < code->co_nfreevars; ++idx) {
            bbb.appendInstr(
                OutInd{
                    callee_frame,
                    static_cast<int32_t>(
                        offsetof(_PyInterpreterFrame, localsplus) +
                        (free_offset + idx) * kPointerSize)},
                Opcode::kStore,
                Imm{0});
          }
        }
#endif
        bbb.annotateNext("Link thread state");
        // Link frame into tstate.
        makeCurrentFrameAccessor(bbb).store(callee_frame);
        bbb.annotateNext("Inlined function");
        break;
      }
      case hir::Opcode::kEndInlinedFunction: {
        const auto& instr = i.as<EndInlinedFunction>();
        if (instr.lazyFrames()) {
          // Lazy frames were never fully initialized and own no references;
          // there is nothing to tear down.
          break;
        }
        Instruction* callee_frame = getInlinedFrame(bbb, instr.matchingBegin());
        BorrowedRef<PyCodeObject> code = instr.matchingBegin()->code();

        PyObject* executable;
        std::optional<destructor> exec_dtor;
#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
        BorrowedRef<> reifier = inline_code_to_reifier_.at(code.get());
        executable = reifier.get();
        exec_dtor = Py_TYPE(executable)->tp_dealloc;
#else
        executable = code.getObj();
        exec_dtor = PyCode_Type.tp_dealloc;
#endif

        bool is_generator = code->co_flags & kCoFlagsAnyGenerator;
        // Only a generator frame's unlink releases the function.
        Instruction* func_reg = is_generator
            ? bbb.appendInstr(
                  OutVReg{}, Opcode::kMove, instr.matchingBegin()->func().get())
            : nullptr;
        // The callee's InitFrameCellVars stores owned references to its
        // closure cells in the frame. The fast unlink releases them itself
        // (or delegates to the full unlink for materialized frames), so use
        // it even when the callee has free variables: on 3.14+ the full
        // unlink would misinterpret the frame's raw function/executable
        // pointers as stack references.
        emitUnlinkFrame(
            bbb,
            /*has_freevars=*/false,
            is_generator,
            func_reg,
            executable,
            instr.matchingBegin()->executableImmortal(),
            exec_dtor,
            callee_frame,
            code);
        break;
      }
      case hir::Opcode::kIsCompactLong: {
        Type operand_type = i.getOperand(0)->type();
        if (operand_type <= TCInt64) {
          // For a raw CInt64, check if the value fits in a single 30-bit
          // digit: -(2^30-1) <= v <= 2^30-1, i.e.
          // (unsigned)(v + (2^30-1)) < (2^31-1).
          Instruction* val = bbb.getDefInstr(i.getOperand(0));
          constexpr int64_t kMaxDigit = (int64_t{1} << PyLong_SHIFT) - 1;
          Instruction* shifted = bbb.appendInstr(
              OutVReg{DataType::k64bit}, Opcode::kAdd, val, Imm{kMaxDigit});
          bbb.appendInstr(
              i.output(),
              Opcode::kCompare,
              Condition::kUnsignedLT,
              shifted,
              Imm{2 * kMaxDigit + 1});
        } else {
          // Load lv_tag from PyLongObject and check < (2 << 3) i.e. < 16.
          Instruction* obj = bbb.getDefInstr(i.getOperand(0));
          int32_t lv_tag_offset =
              static_cast<int32_t>(offsetof(PyLongObject, long_value.lv_tag));
          Instruction* lv_tag = bbb.appendInstr(
              OutVReg{DataType::k64bit},
              Opcode::kLoad,
              Ind{obj, lv_tag_offset});
          bbb.appendInstr(
              i.output(),
              Opcode::kCompare,
              Condition::kUnsignedLT,
              lv_tag,
              Imm{2 << _PyLong_NON_SIZE_BITS});
        }
        break;
      }
      case hir::Opcode::kIsTruthy: {
        auto is_truthy = &i.as<IsTruthy>();
        Instruction* call_instr = bbb.appendCallInstruction(
            i.output(), PyObject_IsTrue, i.getOperand(0));
        appendGuard(bbb, InstrGuardKind::kNotNegative, *is_truthy, call_instr);
        break;
      }
      case hir::Opcode::kToBool: {
        auto instr = &i.as<ToBool>();
        ToBoolCache* cache = stable_storage_.allocateToBoolCache();
        env_->profileCollector().add(
            instr->frameState()->code, instr->bytecodeOffset(), cache);
        bbb.appendCallInstruction(
            instr->output(), ToBoolCache::invoke, instr->operand(), cache);
        break;
      }
      case hir::Opcode::kImportFrom: {
#if ENABLE_LAZY_IMPORTS
        auto instr = &i.as<ImportFrom>();
        Instruction* name = getNameFromIdx(bbb, instr);
        bbb.appendCallInstruction(
            i.output(),
            _PyImport_ImportFrom,
            env_->asm_tstate,
            instr->module(),
            name);
#elif PY_VERSION_HEX >= 0x030F0000
        auto instr = &i.as<ImportFrom>();
        Instruction* name = getNameFromIdx(bbb, instr);
        bbb.appendCallInstruction(
            i.output(),
            rt::importFrom,
            env_->asm_tstate,
            env_->asm_interpreter_frame,
            instr->module(),
            name);
#elif PY_VERSION_HEX >= 0x030E0000
        auto instr = &i.as<ImportFrom>();
        Instruction* name = getNameFromIdx(bbb, instr);
        bbb.appendCallInstruction(
            i.output(),
            _PyEval_ImportFrom,
            env_->asm_tstate,
            instr->module(),
            name);
#else
        JIT_ABORT(
            "IMPORT_FROM is not supported, LIRGenerator has no access to "
            "import_from() from stock CPython");
#endif
        break;
      }
      case hir::Opcode::kImportName: {
        auto instr = &i.as<ImportName>();
        Instruction* name = getNameFromIdx(bbb, instr);
        bbb.appendCallInstruction(
            i.output(),
            rt::importName,
            env_->asm_tstate,
            name,
            instr->getFromList(),
            instr->getLevel());
        break;
      }
      case hir::Opcode::kEagerImportName: {
        auto instr = &i.as<EagerImportName>();
        Instruction* name = getNameFromIdx(bbb, instr);
#if PY_VERSION_HEX >= 0x030F0000
        bbb.appendCallInstruction(
            i.output(),
            rt::importName,
            env_->asm_tstate,
            name,
            instr->getFromList(),
            instr->getLevel());
#elif PY_VERSION_HEX >= 0x030E0000
        // asm_interpreter_frame isn't right for inlined functions but we don't
        // allow inlining of things which contain EagerImportName instructions.
        bbb.appendCallInstruction(
            i.output(),
            _PyEval_ImportName,
            env_->asm_tstate,
            env_->asm_interpreter_frame,
            name,
            instr->getFromList(),
            instr->getLevel());
#elif ENABLE_LAZY_IMPORTS
        PyObject* globals = instr->frameState()->globals;
        PyObject* builtins = instr->frameState()->builtins;
        PyObject* locals = Py_None; /* see rt::importName. */
        bbb.appendCallInstruction(
            i.output(),
            _PyImport_ImportName,
            env_->asm_tstate,
            builtins,
            globals,
            locals,
            name,
            instr->getFromList(),
            instr->getLevel());
#else
        bbb.appendCallInstruction(i.output(), PyImport_Import, name);
#endif
        break;
      }
      case hir::Opcode::kRaise: {
        const auto& instr = i.as<Raise>();
        appendGuardAlwaysFail(bbb, instr);
        break;
      }
      case hir::Opcode::kRaiseUnhandled: {
        const auto& instr = i.as<RaiseUnhandled>();
        appendGuardAlwaysFail(bbb, instr);
        break;
      }
      case hir::Opcode::kRaiseStatic: {
        const auto& instr = i.as<RaiseStatic>();
        Instruction* lir = bbb.appendInstr(
            Opcode::kCVarArgCall,
            reinterpret_cast<uint64_t>(PyErr_Format),
            Imm{2, DataType::k64bit},
            // TASK(T140174965): This should be MemImm.
            Imm{reinterpret_cast<uint64_t>(instr.excType()), DataType::kObject},
            // TASK(T140174965): This should be MemImm.
            Imm{reinterpret_cast<uint64_t>(instr.fmt())});
        for (size_t operandIdx = 0; operandIdx < instr.numOperands();
             operandIdx++) {
          lir->addOperands(VReg{bbb.getDefInstr(instr.getOperand(operandIdx))});
        }

        appendGuardAlwaysFail(bbb, instr);
        break;
      }
      case hir::Opcode::kFormatValue: {
        const auto& instr = i.as<FormatValue>();
        bbb.appendCallInstruction(
            instr.output(),
            rt::formatValue,
            env_->asm_tstate,
            instr.getOperand(0),
            instr.getOperand(1),
            instr.conversion());
        break;
      }
      case hir::Opcode::kFormatWithSpec: {
        const auto& instr = i.as<FormatWithSpec>();
        bbb.appendCallInstruction(
            instr.output(),
            PyObject_Format,
            instr.getOperand(0),
            instr.getOperand(1));
        break;
      }
      case hir::Opcode::kBuildString: {
        const auto& instr = i.as<BuildString>();

        // Using vectorcall here although this is not strictly a vector call.
        // tstate and the callable are always null, and all the components
        // to be concatenated will be in the args argument.
        appendVectorCall(
            bbb,
            instr.output(),
            reinterpret_cast<uint64_t>(rt::buildString),
            {nullptr, nullptr},
            instr.getOperands(),
            nullptr,
            /*args_offset=*/true);
        break;
      }
      case hir::Opcode::kDeleteSubscr: {
        const auto& instr = i.as<DeleteSubscr>();
        Instruction* call = bbb.appendInstr(
            Opcode::kCall,
            OutVReg{Operand::k32bit},
            // TASK(T140174965): This should be MemImm.
            Imm{reinterpret_cast<uint64_t>(PyObject_DelItem)},
            instr.getOperand(0),
            instr.getOperand(1));
        appendGuard(bbb, InstrGuardKind::kNotNegative, instr, call);
        break;
      }
      case hir::Opcode::kDeleteGlobal: {
        const auto& instr = i.as<DeleteGlobal>();
        Instruction* call = bbb.appendInstr(
            Opcode::kCall,
            OutVReg{Operand::k32bit},
            Imm{reinterpret_cast<uint64_t>(rt::deleteGlobal)},
            instr.getOperand(0),
            instr.getOperand(1));
        appendGuard(bbb, InstrGuardKind::kNotNegative, instr, call);
        break;
      }
      case hir::Opcode::kUnpackExToTuple: {
        auto instr = &i.as<UnpackExToTuple>();
        bbb.appendCallInstruction(
            instr->output(),
            rt::unpackExToTuple,
            env_->asm_tstate,
            instr->seq(),
            instr->before(),
            instr->after());
        break;
      }
      case hir::Opcode::kReserveStack: {
        auto instr = &i.as<ReserveStack>();
        // Reserve space in the stack frame for the stack array. The reserved
        // data is placed above the call argument buffer so that calls don't
        // clobber it, and call args remain at SP+0 where the callee expects
        // them per the ABI. This array outlives the call that fills it, so
        // it goes in the long-lived region rather than the one call argument
        // arrays share. The LIR ReserveStack instruction goes through normal
        // register allocation and is lowered to a LEA in autogen once
        // max_arg_buffer_size is known.
        auto aligned_size =
            static_cast<int>((instr->numWords() * kPointerSize + 15) & ~15);
        env_->reserve_stack_size =
            std::max(env_->reserve_stack_size, aligned_size);
        bbb.appendInstr(
            instr->output(),
            Opcode::kReserveStack,
            Imm{static_cast<uint64_t>(StackRegion::kLongLived)});
        break;
      }
      case hir::Opcode::kUnpackSequence: {
        auto instr = &i.as<UnpackSequence>();
        bbb.appendCallInstruction(
            instr->output(),
            rt::unpackSequence,
            env_->asm_tstate,
            instr->seq(),
            instr->itemsPtr(),
            instr->count());
        break;
      }
      case hir::Opcode::kGetAIter: {
        auto& instr = i.as<GetAIter>();
        bbb.appendCallInstruction(
            instr.output(), Ci_GetAIter, env_->asm_tstate, instr.getOperand(0));
        break;
      }
      case hir::Opcode::kGetANext: {
        auto& instr = i.as<GetANext>();
        bbb.appendCallInstruction(
            instr.output(), Ci_GetANext, env_->asm_tstate, instr.getOperand(0));
        break;
      }
      case hir::Opcode::kUpdatePrevInstr: {
        // We are directly referencing co_code_adaptive here rather than using
        // codeUnit() as we need to refer to the code the interpreter would
        // execute. codeUnit() returns a pointer to non-adapted bytecode.
        _Py_CODEUNIT* prev_instr_ptr;
        // We are directly referencing co_code_adaptive here rather than using
        // codeUnit() as we need to refer to the code the interpreter would
        // execute. codeUnit() returns a pointer to non-adapted bytecode.
        auto prev_instr = i.as<UpdatePrevInstr>();
        if (prev_instr.parent() != nullptr &&
            prev_instr.parent()->lazyFrames()) {
          // A lazy frame has no stack slot; deopt sets its instr_ptr from
          // metadata when it materializes the frame.
          break;
        }
        if (prev_instr.parent() == nullptr &&
            func_->frame_mode != FrameMode::kFramed) {
          // Nothing observes the location of a root frame that is unlinked or
          // hidden. Deopt computes it from metadata, and revealing a hidden
          // frame computes it from the return address.
          break;
        }
        [[maybe_unused]] Instruction* frame;
        if (prev_instr.parent() != nullptr) {
          prev_instr_ptr = i.bytecodeOffset().asIndex().value() +
              reinterpret_cast<_Py_CODEUNIT*>(
                               prev_instr.parent()->code()->co_code_adaptive);
          frame = getInlinedFrame(bbb, prev_instr.parent());
        } else {
          prev_instr_ptr = i.bytecodeOffset().asIndex().value() +
              reinterpret_cast<_Py_CODEUNIT*>(
                               func_->codeFor(i)->co_code_adaptive);
          frame = env_->asm_interpreter_frame;
        }

#if PY_VERSION_HEX >= 0x030E0000
        bbb.appendInstr(
            OutInd{frame, offsetof(_PyInterpreterFrame, instr_ptr)},
            Opcode::kStore,
            prev_instr_ptr);
#else

        bbb.appendInstr(
            OutInd{frame, offsetof(_PyInterpreterFrame, prev_instr)},
            Opcode::kStore,
            prev_instr_ptr);
#endif
        break;
      }
      case hir::Opcode::kSend: {
        auto& hir_instr = i.as<Send>();
        uint64_t func = reinterpret_cast<uint64_t>(
            hir_instr.handleStopAsyncIteration()
                ? rt::genSendHandleStopAsyncIteration
                : rt::genSend);
        appendCall2RetValues(
            bbb,
            hir_instr,
            Imm{func},
            hir_instr.getOperand(0),
            hir_instr.getOperand(1),
            Imm{0},
            env_->asm_interpreter_frame);
        break;
      }
      case hir::Opcode::kBuildInterpolation: {
#if PY_VERSION_HEX >= 0x030E0000
        auto& hir_instr = i.as<BuildInterpolation>();
        bbb.appendCallInstruction(
            hir_instr.output(),
            _PyInterpolation_Build,
            hir_instr.getOperand(0),
            hir_instr.getOperand(1),
            hir_instr.conversion(),
            hir_instr.getOperand(2));
#endif
        break;
      }
      case hir::Opcode::kBuildTemplate: {
#if PY_VERSION_HEX >= 0x030E0000
        auto& hir_instr = i.as<BuildTemplate>();
        bbb.appendInstr(
            hir_instr.output(),
            Opcode::kCall,
            Imm{reinterpret_cast<uint64_t>(_PyTemplate_Build)},
            hir_instr.getOperand(0),
            hir_instr.getOperand(1));
#endif
        break;
      }
      case hir::Opcode::kLoadSpecial: {
        auto& load_special = i.as<LoadSpecial>();
        appendCall2RetValues(
            bbb,
            load_special,
            rt::loadSpecial,
            load_special.getOperand(0),
            load_special.specialIdx());
        break;
      }
      case hir::Opcode::kConvertValue: {
#if PY_VERSION_HEX >= 0x030E0000
        auto& convert_value = i.as<ConvertValue>();
        bbb.appendCallInstruction(
            convert_value.output(),
            _PyEval_ConversionFuncs[convert_value.converterIdx()],
            convert_value.getOperand(0));
#endif
        break;
      }
      case hir::Opcode::kCIntToCBool: {
        bbb.appendInstr(i.output(), Opcode::kIntToBool, i.getOperand(0));
        break;
      }
    }

    if (auto db = i.asDeoptBase()) {
      switch (db->opcode()) {
        // These opcodes handle their own guards.
        case hir::Opcode::kCallInd:
        case hir::Opcode::kCheckErrOccurred:
        case hir::Opcode::kCheckExc:
        case hir::Opcode::kCheckField:
        case hir::Opcode::kCheckNeg:
        case hir::Opcode::kCheckVar:
        case hir::Opcode::kCompareBool:
        case hir::Opcode::kDeleteAttr:
        case hir::Opcode::kDeleteGlobal:
        case hir::Opcode::kDeleteSubscr:
        case hir::Opcode::kDeopt:
        case hir::Opcode::kDeoptPatchpoint:
        case hir::Opcode::kGuard:
        case hir::Opcode::kGuardIs:
        case hir::Opcode::kGuardType:
        case hir::Opcode::kInvokeStaticFunction:
        case hir::Opcode::kIsInstance:
        case hir::Opcode::kIsTruthy:
        case hir::Opcode::kRaiseAwaitableError:
        case hir::Opcode::kRaise:
        case hir::Opcode::kRaiseUnhandled:
        case hir::Opcode::kRaiseStatic:
        case hir::Opcode::kStoreAttr:
        case hir::Opcode::kStoreSubscr: {
          break;
        }
        case hir::Opcode::kLoadAttr: {
          if (!i.as<LoadAttr>().hasDefault()) {
            emitExceptionCheck(*db, bbb);
          }
          break;
        }
        case hir::Opcode::kPrimitiveBox: {
          auto& pb = i.as<PrimitiveBox>();
          JIT_DCHECK(
              !(pb.value()->type() <= TCBool), "should not be able to deopt");
          emitExceptionCheck(*db, bbb);
          break;
        }
        default: {
          emitExceptionCheck(*db, bbb);
          break;
        }
      }
    }
  }

  // the last instruction must be kBranch, kCondBranch, or kReturn
  auto bbs = bbb.generate();
  basic_blocks_.insert(basic_blocks_.end(), bbs.begin(), bbs.end());

  return {bbs.front(), bbs.back()};
}

#if defined(Py_GIL_DISABLED)
void LIRGenerator::updateDeoptIndex(
    BasicBlockBuilder& bbb,
    const jit::hir::Instr& i,
    jit::hir::Opcode opcode,
    int& last_deopt_line,
    const jit::hir::FrameState* caller_fs,
    BorrowedRef<PyCodeObject> inlined_code) {
  // For any instruction that can deopt, store the deopt index in the
  // outermost frame header before the instruction executes. This allows
  // frame introspection (e.g. sys._current_frames) to recover the current
  // bytecode offset without needing to walk the native stack.
  if (deopt_idx_addr_ != nullptr && i.asDeoptBase() != nullptr) {
    auto deopt_id = bbb.makeDeoptMetadata();
    storeActiveDeoptIndex(bbb, deopt_id);
    // Use inlined_code when inside an inlined function, otherwise codeFor().
    auto code = inlined_code != nullptr ? inlined_code : func_->codeFor(i);
    int bc_off = i.bytecodeOffset().value();
    last_deopt_line = lineForBytecodeOffset(code, bc_off);
  } else if (
      deopt_idx_addr_ != nullptr &&
      (opcode == hir::Opcode::kDecref || opcode == hir::Opcode::kXDecref ||
       opcode == hir::Opcode::kBatchDecref)) {
    // Decref/XDecref can run arbitrary code via __del__ but don't have
    // deopt metadata. Create an entry so that frame introspection
    // reports the correct bytecode offset / line number, but only when
    // the line differs from the last deopt point in this basic block.
    //
    // When executing inside an inlined function, we must include entries
    // for all active frames (not just the innermost) so that
    // getUnitCallStackFromDeoptIdx returns a stack matching getUnitFrames.
    // Use inlined_code when inside an inlined function, otherwise codeFor().
    auto code = inlined_code != nullptr ? inlined_code : func_->codeFor(i);
    int bc_off = i.bytecodeOffset().value();
    int decref_line = lineForBytecodeOffset(code, bc_off);
    if (decref_line != last_deopt_line) {
      DeoptMetadata meta;
      int num_callers = 0;
      for (const auto* f = caller_fs; f != nullptr; f = f->parent) {
        num_callers++;
      }
      int num_frames = num_callers + 1;
      meta.frame_meta.initialize(num_frames);
      // Innermost frame: the Decref's own code and bytecode offset.
      meta.frame_meta[num_frames - 1].setCode(code);
      meta.frame_meta[num_frames - 1].setCauseInstrIdx(i.bytecodeOffset());
      // Caller frames from the FrameState parent chain (outermost first).
      int idx = num_frames - 2;
      for (const auto* f = caller_fs; f != nullptr; f = f->parent) {
        meta.frame_meta[idx].setCode(f->code);
        meta.frame_meta[idx].setCauseInstrIdx(f->instrOffset());
        idx--;
      }
      auto deopt_id = env_->addRawDeoptMetadata(std::move(meta));
      storeActiveDeoptIndex(bbb, deopt_id);
      last_deopt_line = decref_line;
    }
  }
}
#endif

void LIRGenerator::resolvePhiOperands(
    const UnorderedMap<const hir::BasicBlock*, TranslatedBlock>& bb_map,
    const IncomingEdgesByPredecessor& incoming_edges) {
  // This is creating a different builder than the first pass, but that's okay
  // because the state is really in `env_` which is unchanged.
  BasicBlockBuilder bbb{env_, lir_func_};

  for (BasicBlock* block : basic_blocks_) {
    block->foreachPhiInstr([&](Instruction* instr) {
      const hir::Instr* origin = instr->origin();
      if (origin == nullptr || !origin->isPhi()) {
        return;
      }
      const auto* hir_instr = &origin->as<Phi>();
      const auto* hir_bb = hir_instr->block();
      const auto& translated = bb_map.at(hir_bb);
      JIT_THROW_IF(
          block != translated.first,
          "Phi for HIR block {} was emitted in LIR block {} instead of its "
          "entry block {}",
          hir_bb->id,
          block->id(),
          translated.first->id());
      UnorderedSet<const hir::BasicBlock*> resolved_predecessors;
      for (size_t i = 0; i < hir_instr->numOperands(); ++i) {
        const auto* hir_predecessor = hir_instr->basicBlocks().at(i);
        const auto* hir_value = hir_instr->getOperand(i);
        const bool inserted =
            resolved_predecessors.insert(hir_predecessor).second;
        JIT_THROW_IF(
            !inserted,
            "Phi for HIR block {} has duplicate inputs for predecessor block "
            "{}",
            hir_bb->id,
            hir_predecessor->id);
        JIT_THROW_IF(
            !incoming_edges.contains(hir_predecessor),
            "No translated LIR edges recorded for HIR predecessor block {}",
            hir_predecessor->id);
        bool found_edge = false;
        for (const IncomingEdge& edge : incoming_edges.at(hir_predecessor)) {
          if (edge.successor() == translated.first) {
            instr->addPhiInput(edge, bbb.getDefInstr(hir_value));
            found_edge = true;
          }
        }
        JIT_THROW_IF(
            !found_edge,
            "No translated LIR edge from HIR predecessor block {} to HIR "
            "block {}",
            hir_predecessor->id,
            hir_bb->id);
      }
    });
  }
}

Instruction* LIRGenerator::getNameFromIdx(
    BasicBlockBuilder& bbb,
    const hir::DeoptBaseWithNameIdx* instr) {
  BorrowedRef<PyUnicodeObject> name = instr->name();
  return bbb.appendInstr(
      OutVReg{},
      Opcode::kMove,
      // TASK(T140174965): This should be MemImm.
      Imm{reinterpret_cast<uint64_t>(name.get()), Operand::kObject});
}

Instruction* LIRGenerator::getDirectName(
    BasicBlockBuilder& bbb,
    BorrowedRef<PyUnicodeObject> name) {
  return bbb.appendInstr(
      OutVReg{},
      Opcode::kMove,
      // TASK(T140174965): This should be MemImm.
      Imm{reinterpret_cast<uint64_t>(name.get()), Operand::kObject});
}

Instruction* LIRGenerator::getInlinedFrame(
    BasicBlockBuilder& bbb,
    const BeginInlinedFunction* instr) {
  if (instr == nullptr) {
    JIT_THROW_IF(
        env_->asm_interpreter_frame == nullptr,
        "{} has no root interpreter frame",
        func_->fullname);
    return env_->asm_interpreter_frame;
  }
  JIT_THROW_IF(
      instr->lazyFrames(),
      "Lazy inlined frame for {} has no stack slot",
      codeName(instr->code()));
  auto it = env_->inline_frame_map.find(instr);
  if (it == env_->inline_frame_map.end()) {
    // In the odd case we've shuffled our basic blocks out of order and
    // encounter an inlined frame first then grab the current frame
    // offset.
    it = env_->inline_frame_map
             .emplace(
                 instr,
                 bbb.appendInstr(
                     OutVReg{DataType::k64bit},
                     Opcode::kLea,
                     Stk{PhyLocation(
                         static_cast<int32_t>(frameOffsetOf(instr)))}))
             .first;
  }

  return it->second;
}

#if PY_VERSION_HEX < 0x030D0000
Instruction* CurrentFrameAccessor::loadCFrame() {
  if (cframe_ == nullptr) {
    cframe_ = bbb_.appendInstr(
        OutVReg{},
        Opcode::kLoad,
        Ind{tstate_, offsetof(PyThreadState, cframe)});
  }
  return cframe_;
}
#endif

Instruction* CurrentFrameAccessor::load() {
#if PY_VERSION_HEX >= 0x030D0000
  return bbb_.appendInstr(
      OutVReg{},
      Opcode::kLoad,
      Ind{tstate_, offsetof(PyThreadState, current_frame)});
#else
  return bbb_.appendInstr(
      OutVReg{},
      Opcode::kLoad,
      Ind{loadCFrame(), offsetof(_PyCFrame, current_frame)});
#endif
}

void CurrentFrameAccessor::store(Instruction* frame) {
#if PY_VERSION_HEX >= 0x030D0000
  bbb_.appendInstr(
      OutInd{tstate_, offsetof(PyThreadState, current_frame)},
      Opcode::kStore,
      frame);
#if PY_VERSION_HEX >= 0x030F0000
  static_assert(
      offsetof(PyThreadState, last_profiled_frame_seq) ==
          offsetof(PyThreadState, last_profiled_frame) + kPointerSize,
      "last_profiled_frame and seq must be adjacent");
#if defined(CINDER_X86_64)
  bbb_.appendInstr(
      Opcode::kInc,
      Ind{tstate_,
          static_cast<int32_t>(
              offsetof(PyThreadState, last_profiled_frame_seq)),
          DataType::k64bit});
  bbb_.appendInstr(
      OutInd{
          tstate_,
          static_cast<int32_t>(offsetof(PyThreadState, last_profiled_frame))},
      Opcode::kStore,
      frame);
#else
  // The two stores below are fused into a single stp by the post-regalloc
  // peephole on AArch64, yielding load/inc/stp overall.
  Instruction* seq = bbb_.appendInstr(
      OutVReg{DataType::k64bit},
      Opcode::kLoad,
      Ind{tstate_,
          static_cast<int32_t>(
              offsetof(PyThreadState, last_profiled_frame_seq)),
          DataType::k64bit});
  bbb_.appendInstr(Opcode::kInc, seq);
  bbb_.appendInstr(
      OutInd{
          tstate_,
          static_cast<int32_t>(
              offsetof(PyThreadState, last_profiled_frame_seq)),
          DataType::k64bit},
      Opcode::kStore,
      seq);
  bbb_.appendInstr(
      OutInd{
          tstate_,
          static_cast<int32_t>(offsetof(PyThreadState, last_profiled_frame))},
      Opcode::kStore,
      frame);
#endif
#endif
#else
  bbb_.appendInstr(
      OutInd{loadCFrame(), offsetof(_PyCFrame, current_frame)},
      Opcode::kStore,
      frame);
#endif
}

CurrentFrameAccessor LIRGenerator::makeCurrentFrameAccessor(
    BasicBlockBuilder& bbb) {
  return CurrentFrameAccessor(bbb, env_->asm_tstate);
}

void LIRGenerator::emitLoadFrame(BasicBlockBuilder& bbb) {
  // For non-generator normal (heavy) frames, allocate and link the
  // interpreter frame via a runtime call. This moves the work that
  // was previously done in frame_asm.cpp's linkNormalFunctionFrame
  // into LIR so the register allocator can optimize it.
  bool is_gen =
      func_->code != nullptr && (func_->code->co_flags & kCoFlagsAnyGenerator);
  if (is_gen) {
    bbb.annotateNext("Allocate generator + interpreter frame: load tstate");
    env_->asm_tstate = bbb.appendInstr(OutVReg{}, Opcode::kLoadThreadState);
    // spill_words and the resume entry address are read from CodeRuntime by
    // the runtime function, so we don't need to pass them explicitly.
    bbb.annotateNext("Allocate generator + interpreter frame");
    Instruction* frame;
    Instruction* footer;
    appendCall2RetValues(
        bbb,
        frame,
        footer,
        rt::allocateGenAndInterpreterFrame,
        env_->asm_tstate,
        env_->asm_func,
        Imm{reinterpret_cast<uint64_t>(env_->code_rt)},
        PhyReg{codegen::arch::reg_frame_pointer_loc});
    bbb.annotateNext("Set frame base to GenDataFooter");
    bbb.appendInstr(
        OutPhyReg{env_->frame_base.frameBase()}, Opcode::kMove, VReg{footer});
    env_->asm_interpreter_frame = frame;
#if defined(Py_GIL_DISABLED) && defined(ENABLE_LIGHTWEIGHT_FRAMES)
    // The deopt index has a positive offset from the heap frame base, so it
    // needs an indirect operand rather than a negative stack slot.
    int32_t deopt_idx_offset = static_cast<int32_t>(
        offsetof(GenDataFooter, frame_header) +
        offsetof(FrameHeader, deopt_idx));
    deopt_idx_addr_ = bbb.appendInstr(
        OutVReg{DataType::k64bit},
        Opcode::kLea,
        Ind{env_->frame_base.frameBase(), deopt_idx_offset});
#endif
  } else {
#if defined(Py_GIL_DISABLED) && defined(ENABLE_LIGHTWEIGHT_FRAMES)
    // Compute the address of the deopt_idx field once
    // TranslateOneBasicBlock reuses this for all deopt index stores.
    if (func_->code != nullptr) {
      int32_t deopt_idx_offset = static_cast<int32_t>(
          -(Py_ssize_t)frameHeaderSize(func_->code) +
          offsetof(FrameHeader, deopt_idx));
      auto* instr = bbb.appendInstr(Opcode::kLea);
      instr->output()->setVirtualRegister(instr->id());
      instr->allocateStackInput(PhyLocation(deopt_idx_offset));
      deopt_idx_addr_ = instr;
    }
#endif

    switch (func_->frame_mode) {
      case FrameMode::kFramed:
        break;
      case FrameMode::kLazyRoot: {
        // Leave the root frame uninitialized and unlinked. Deopt builds it
        // from metadata, but the function can differ between calls that share
        // this compiled code, so store it where deopt will look for it: the
        // f_funcobj field of the root frame's stack slot. The thread state is
        // only kept if something uses it.
        bbb.annotateNext("Lazy root frame: load thread state");
        env_->asm_tstate = bbb.appendInstr(OutVReg{}, Opcode::kLoadThreadState);
        int32_t funcobj_offset = static_cast<int32_t>(
            -frameHeaderSize(func_->code) + jit::kFrameHeaderOverhead +
            offsetof(_PyInterpreterFrame, f_funcobj));
        bbb.annotateNext("Lazy root frame: store function");
        bbb.appendInstr(
            OutInd{codegen::arch::reg_frame_pointer_loc, funcobj_offset},
            Opcode::kStore,
            env_->asm_func);
        return;
      }
      case FrameMode::kHiddenRoot:
        emitLinkHiddenRootFrame(bbb);
        return;
    }

    // Lightweight frame linking: populate all _PyInterpreterFrame
    // fields inline using the compile-time frame init table.
    bbb.annotateNext("Lightweight frame: load thread state");
    env_->asm_tstate = bbb.appendInstr(OutVReg{}, Opcode::kLoadThreadState);

    int fh_size = jit::frameHeaderSize(func_->code);
    // The _PyInterpreterFrame starts after the FrameHeader.
    bbb.annotateNext("Lightweight frame: load frame addr");
    Instruction* frame = bbb.appendInstr(
        OutVReg{},
        Opcode::kLea,
        Stk{PhyLocation(
            static_cast<int32_t>(-fh_size + jit::kFrameHeaderOverhead))});

    // Load previous frame from tstate before we overwrite current_frame.
    bbb.annotateNext("Lightweight frame: load prev frame");
    CurrentFrameAccessor cfa = makeCurrentFrameAccessor(bbb);
    Instruction* prev_frame = cfa.load();

    PyObject* code_obj = reinterpret_cast<PyObject*>(func_->code.get());

    // Build frame init plan using the shared table with a top-level
    // value provider.  The table defines WHICH fields to init; the
    // lambda defines WHERE each value comes from.
    Instruction* executable_or_reifier = nullptr;
    BorrowedRef<> executable_or_reifier_obj = nullptr;

    bbb.annotateNext("Lightweight frame: initialize frame");
    auto plan = FrameInitPlan::build(
        [&](FrameFieldKind kind, [[maybe_unused]] DataType dt) -> Instruction* {
          switch (kind) {
            case FrameFieldKind::kExecutable:
              JIT_DCHECK(
                  executable_or_reifier == nullptr ||
                      executable_or_reifier_obj == code_obj,
                  "should only be emitted once");
              executable_or_reifier_obj = code_obj;
#ifdef Py_GIL_DISABLED
              if (!is_gen_ && func_->executable_is_immortal &&
                  !_Py_IsImmortal(code_obj)) {
                // Deferred-RC code object (see Preloader): store a
                // deferred-tagged stackref, which owns no reference.
                executable_or_reifier = bbb.appendInstr(
                    OutVReg{DataType::k64bit},
                    Opcode::kMove,
                    Imm{reinterpret_cast<uint64_t>(code_obj) | kDeferredRcTag,
                        DataType::k64bit});
                return executable_or_reifier;
              }
#endif
              executable_or_reifier =
                  bbb.appendInstr(OutVReg{}, Opcode::kMove, code_obj);
              return executable_or_reifier;
            case FrameFieldKind::kPrevFrame:
              return prev_frame;
            case FrameFieldKind::kFuncObj:
              return env_->asm_func;
            case FrameFieldKind::kFrameReifier:
              if constexpr (PY_VERSION_HEX >= 0x030E0000) {
                JIT_DCHECK(
                    executable_or_reifier == nullptr,
                    "should only be emitted once");
                executable_or_reifier_obj = env_->reifier;
                executable_or_reifier = bbb.appendInstr(
                    OutVReg{}, Opcode::kMove, executable_or_reifier_obj.get());
                return executable_or_reifier;
              } else {
                JIT_DCHECK(
                    _Py_IsImmortal(cinderx::getModuleState()->frame_reifier),
                    "Reifier must be immortal");
                return bbb.appendInstr(
                    OutVReg{},
                    Opcode::kMove,
                    cinderx::getModuleState()->frame_reifier.get());
              }
            case FrameFieldKind::kFrameHeaderFunc:
#if PY_VERSION_HEX >= 0x030E0000
              // 3.14 top-level: FrameHeader.func is zero
              return nullptr;
#else
              // 3.12 top-level: FrameHeader.func is the function
              return env_->asm_func;
#endif
            case FrameFieldKind::kThreadState:
              return env_->asm_tstate;
            case FrameFieldKind::kCodeRuntime:
              return bbb.appendInstr(
                  OutVReg{dt},
                  Opcode::kMove,
                  Imm{reinterpret_cast<uint64_t>(env_->code_rt), dt});
            case FrameFieldKind::kInstrPtr: {
              _Py_CODEUNIT* code_start;
              if constexpr (PY_VERSION_HEX >= 0x030E0000) {
                code_start = _PyCode_CODE(func_->code.get());
              } else {
                code_start = _PyCode_CODE(func_->code.get()) - 1;
              }
              return bbb.appendInstr(
                  OutVReg{DataType::k64bit}, Opcode::kMove, code_start);
            }
            case FrameFieldKind::kStackPointer:
#if PY_VERSION_HEX >= 0x030E0000
              return bbb.appendInstr(
                  OutVReg{DataType::k64bit},
                  Opcode::kLea,
                  Stk{PhyLocation(
                      static_cast<int32_t>(
                          -fh_size + jit::kFrameHeaderOverhead +
                          offsetof(_PyInterpreterFrame, localsplus) +
                          initialFrameStackDepth(func_->code) *
                              kPointerSize))});
#else
              return bbb.appendInstr(
                  OutVReg{dt},
                  Opcode::kMove,
                  Imm{static_cast<uint64_t>(func_->code->co_nlocalsplus), dt});
#endif
            case FrameFieldKind::kBuiltins:
              return bbb.appendInstr(
                  OutVReg{},
                  Opcode::kLoad,
                  Ind{env_->asm_func,
                      offsetof(PyFunctionObject, func_builtins)});
            case FrameFieldKind::kGlobals:
              return bbb.appendInstr(
                  OutVReg{},
                  Opcode::kLoad,
                  Ind{env_->asm_func,
                      offsetof(PyFunctionObject, func_globals)});
            case FrameFieldKind::kZero:
            case FrameFieldKind::kOwnerThread:
              static_assert(
                  FRAME_OWNED_BY_THREAD == 0,
                  "FRAME_OWNED_BY_THREAD has changed");
              return nullptr;
            case FrameFieldKind::kFrameFlagsByte: {
#if CINDER_FRAME_HAS_JIT_MARKER
              return bbb.appendInstr(
                  OutVReg{dt}, Opcode::kMove, Imm{kInitialFrameFlags, dt});
#elif CINDER_FRAME_HAS_STACKPOINTER_VALID
              // Compute the visited/stackpointer_valid/lltrace bitfield byte
              // with stackpointer_valid=1 and the rest 0, without assuming the
              // compiler's bitfield bit order.
              _PyInterpreterFrame tmp;
              uint8_t* byte = reinterpret_cast<uint8_t*>(&tmp) +
                  offsetof(_PyInterpreterFrame, owner) + 1;
              *byte = 0;
              tmp.stackpointer_valid = 1;
              return bbb.appendInstr(
                  OutVReg{dt}, Opcode::kMove, Imm{*byte, dt});
#else
              JIT_ABORT("kFrameFlagsByte is unsupported on this build");
#endif
            }
          }
          JIT_ABORT("Unexpected FrameFieldKind");
        },
        func_->code->co_nlocalsplus);
    plan.emit(bbb, frame);

    // Incref fields that need it.
    bbb.annotateNext("Incref executable / reifier");
    JIT_DCHECK(executable_or_reifier_obj != nullptr, "should have reifier");
    if (!func_->executable_is_immortal) {
      makeIncref(bbb, executable_or_reifier, false);
    }
    if (is_gen_) {
      bbb.annotateNext("Incref func");
      makeIncref(bbb, env_->asm_func, false);
    }

    // Link frame into tstate.
    bbb.annotateNext("Set _PyInterpreterFrame as topmost frame");
    cfa.store(frame);
    env_->asm_interpreter_frame = frame;
  }
}

void LIRGenerator::emitLinkHiddenRootFrame(
    [[maybe_unused]] BasicBlockBuilder& bbb) {
#if CINDER_LAZY_ROOT_FRAMES
  int32_t base = static_cast<int32_t>(
      -jit::frameHeaderSize(func_->code) + jit::kFrameHeaderOverhead);
  auto store = [&](int32_t offset, Instruction* value) {
    bbb.appendInstr(
        OutInd{codegen::arch::reg_frame_pointer_loc, base + offset},
        Opcode::kStore,
        value);
  };

  bbb.annotateNext("Hidden root frame: link");
  env_->asm_tstate = bbb.appendInstr(OutVReg{}, Opcode::kLoadThreadState);
  Instruction* frame =
      bbb.appendInstr(OutVReg{}, Opcode::kLea, Stk{PhyLocation(base)});
  CurrentFrameAccessor cfa = makeCurrentFrameAccessor(bbb);
  store(offsetof(_PyInterpreterFrame, previous), cfa.load());
  store(offsetof(_PyInterpreterFrame, f_funcobj), env_->asm_func);
  store(
      FRAME_EXECUTABLE_OFFSET,
      bbb.appendInstr(
          OutVReg{},
          Opcode::kMove,
          reinterpret_cast<PyObject*>(func_->code.get())));
  // CPython code that takes the current frame without skipping incomplete
  // ones: legacy tracing reads frame_obj, and _Py_Dealloc asserts on debug
  // builds that the stack pointer is set.
  store(
      offsetof(_PyInterpreterFrame, frame_obj),
      bbb.appendInstr(
          OutVReg{DataType::k64bit}, Opcode::kMove, Imm{0, DataType::k64bit}));
  if constexpr (kPyDebug) {
    store(
        offsetof(_PyInterpreterFrame, stackpointer),
        bbb.appendInstr(
            OutVReg{},
            Opcode::kLea,
            Stk{PhyLocation(
                base +
                static_cast<int32_t>(
                    offsetof(_PyInterpreterFrame, localsplus)))}));
  }
  // The owner and the flags byte after it, which a hidden frame leaves zero.
  static_assert(kFrameFlagsOffset == offsetof(_PyInterpreterFrame, owner) + 1);
  store(
      offsetof(_PyInterpreterFrame, owner),
      bbb.appendInstr(
          OutVReg{DataType::k16bit},
          Opcode::kMove,
          Imm{FRAME_OWNED_BY_INTERPRETER, DataType::k16bit}));
  store(
      static_cast<int32_t>(offsetof(FrameHeader, code_runtime)) -
          static_cast<int32_t>(jit::kFrameHeaderOverhead),
      bbb.appendInstr(
          OutVReg{DataType::k64bit},
          Opcode::kMove,
          Imm{reinterpret_cast<uint64_t>(env_->code_rt), DataType::k64bit}));
  cfa.store(frame);
  env_->asm_interpreter_frame = frame;
#else
  JIT_ABORT("Hidden root frames are not supported on this build");
#endif
}

void LIRGenerator::emitUnlinkHiddenRootFrame(
    [[maybe_unused]] BasicBlockBuilder& bbb,
    [[maybe_unused]] PyObject* executable,
    [[maybe_unused]] std::optional<destructor> exec_dtor) {
#if CINDER_LAZY_ROOT_FRAMES
  Instruction* frame = env_->asm_interpreter_frame;
  auto hidden = bbb.allocateBlock();
  auto revealed = bbb.allocateBlock();
  auto done = bbb.allocateBlock();

  emitAnnotation(bbb.curBlock(), "Unlink hidden root frame");
  Instruction* owner = bbb.appendInstr(
      OutVReg{DataType::k8bit},
      Opcode::kLoad,
      Ind{frame, static_cast<int32_t>(offsetof(_PyInterpreterFrame, owner))});
  // A revealed frame is owned by the thread.
  static_assert(FRAME_OWNED_BY_THREAD == 0);
  static_assert(FRAME_OWNED_BY_INTERPRETER & 1);
  bbb.appendBranch(Opcode::kBranchBitNotSet, revealed, owner, Imm{0});

  bbb.appendBlock(hidden);
  CurrentFrameAccessor cfa = makeCurrentFrameAccessor(bbb);
  cfa.store(bbb.appendInstr(
      OutVReg{},
      Opcode::kLoad,
      Ind{frame,
          static_cast<int32_t>(offsetof(_PyInterpreterFrame, previous))}));
  bbb.appendBranch(Opcode::kBranch, done);

  bbb.switchBlock(revealed);
  if (getConfig().mem.multiple_code_sections) {
    revealed->setSection(codegen::CodeSection::kCold);
  }
  emitAnnotation(revealed, "Unlink revealed root frame");
  emitInlineUnlinkFastFrame(
      bbb,
      false,
      env_->asm_func,
      executable,
      func_->executable_is_immortal,
      exec_dtor,
      frame);
  bbb.appendBranch(Opcode::kBranch, done);

  bbb.switchBlock(done);
#else
  JIT_ABORT("Hidden root frames are not supported on this build");
#endif
}

_Py_CODEUNIT* LIRGenerator::rootInstrPtr(const hir::Instr& instr) const {
  const hir::DeoptBase* db = instr.asDeoptBase();
  const hir::FrameState* fs = db != nullptr ? db->frameState() : nullptr;
  JIT_CHECK(fs != nullptr, "{} has no frame state", instr.opname());
  while (fs->parent != nullptr) {
    fs = fs->parent;
  }
  int index = std::max(
      static_cast<int>(fs->instrOffset().asIndex().value()),
      func_->code->_co_firsttraceable);
  return _PyCode_CODE(func_->code.get()) + index;
}

void LIRGenerator::emitDecrefExecutable(BasicBlockBuilder& bbb) {
  PyObject* executable;
  std::optional<destructor> dtor;
#if PY_VERSION_HEX >= 0x030E0000 && defined(ENABLE_LIGHTWEIGHT_FRAMES)
  executable = env_->reifier;
  dtor = Py_TYPE(executable)->tp_dealloc;
#else
  executable = reinterpret_cast<PyObject*>(func_->code.get());
  dtor = PyCode_Type.tp_dealloc;
#endif
  if (!func_->executable_is_immortal) {
    Instruction* exec_reg =
        bbb.appendInstr(OutVReg{}, Opcode::kMove, executable);
    makeDecref(bbb, exec_reg, nullptr, dtor, false);
  }
}

void LIRGenerator::emitUnlinkFrame(
    BasicBlockBuilder& bbb,
    bool has_freevars,
    bool is_generator,
    Instruction* func_reg,
    PyObject* executable,
    bool executable_immortal,
    std::optional<destructor> exec_dtor,
    Instruction* callee_frame,
    BorrowedRef<PyCodeObject> freevars_code) {
  if (has_freevars) {
    emitAnnotation(bbb.curBlock(), "Unlink frame");
    bbb.appendInvokeInstruction(rt::unlinkFrame, env_->asm_tstate);
  } else if (!env_->can_deopt) {
    emitInlineUnlinkLeafFrame(
        bbb,
        is_generator,
        func_reg,
        executable,
        executable_immortal,
        exec_dtor,
        callee_frame,
        freevars_code);
  } else {
    emitInlineUnlinkFastFrame(
        bbb,
        is_generator,
        func_reg,
        executable,
        executable_immortal,
        exec_dtor,
        callee_frame,
        freevars_code);
  }
}

void LIRGenerator::emitClearFrameFreevars(
    BasicBlockBuilder& bbb,
    Instruction* frame,
    BorrowedRef<PyCodeObject> code) {
  if (code == nullptr || code->co_nfreevars == 0) {
    return;
  }
  emitAnnotation(bbb.curBlock(), "Clear frame free variables");
#if PY_VERSION_HEX >= 0x030E0000
  const auto null_bits = std::bit_cast<uint64_t>(PyStackRef_NULL);
#else
  constexpr uint64_t null_bits = 0;
#endif
  Instruction* null_reg =
      bbb.appendInstr(OutVReg{DataType::k64bit}, Opcode::kMove, Imm{null_bits});
  int free_offset = code->co_nlocalsplus - code->co_nfreevars;
  for (int idx = 0; idx < code->co_nfreevars; ++idx) {
    auto offset = static_cast<int32_t>(
        offsetof(_PyInterpreterFrame, localsplus) +
        (free_offset + idx) * kPointerSize);
    Instruction* cell =
        bbb.appendInstr(OutVReg{}, Opcode::kLoad, Ind{frame, offset});
    // Like Ci_STACK_CLEAR(), clear the slot before releasing the cell.
    bbb.appendInstr(OutInd{frame, offset}, Opcode::kStore, null_reg);
#if PY_VERSION_HEX >= 0x030E0000
    // As in PyStackRef_CLOSE(), a stack reference with Py_TAG_REFCNT set (null,
    // deferred or immortal) doesn't own a reference.
    static_assert(Py_TAG_REFCNT == 1);
    BasicBlock* done = bbb.allocateBlock();
    bbb.appendBranch(
        Opcode::kBranchBitSet, done, cell, Imm{0, DataType::k8bit});
    bbb.appendBlock(bbb.allocateBlock());
    makeDecref(
        bbb,
        cell,
        nullptr,
        std::optional<destructor>(PyCell_Type.tp_dealloc),
        /*xdecref=*/false);
    bbb.appendBlock(done);
#else
    makeDecref(
        bbb,
        cell,
        nullptr,
        std::optional<destructor>(PyCell_Type.tp_dealloc),
        /*xdecref=*/true);
#endif
  }
}

void LIRGenerator::emitInlineUnlinkLeafFrame(
    BasicBlockBuilder& bbb,
    bool is_generator,
    Instruction* func_reg,
    PyObject* executable,
    bool executable_immortal,
    std::optional<destructor> exec_dtor,
    Instruction* callee_frame,
    BorrowedRef<PyCodeObject> freevars_code) {
  CurrentFrameAccessor cfa = makeCurrentFrameAccessor(bbb);
  Instruction* frame = callee_frame != nullptr ? callee_frame : cfa.load();

  emitAnnotation(bbb.curBlock(), "Inline unlink leaf frame");
  Instruction* prev = bbb.appendInstr(
      OutVReg{},
      Opcode::kLoad,
      Ind{frame,
          static_cast<int32_t>(offsetof(_PyInterpreterFrame, previous))});

  cfa.store(prev);
  emitClearFrameFreevars(bbb, frame, freevars_code);

  if (is_generator && func_reg != nullptr) {
    makeDecref(
        bbb,
        func_reg,
        nullptr,
        std::optional<destructor>(PyFunction_Type.tp_dealloc),
        false);
  }
  if (!executable_immortal) {
    Instruction* exec_reg =
        bbb.appendInstr(OutVReg{}, Opcode::kMove, executable);
    makeDecref(bbb, exec_reg, nullptr, exec_dtor, false);
  }
}

void LIRGenerator::emitInlineUnlinkFastFrame(
    BasicBlockBuilder& bbb,
    bool is_generator,
    Instruction* func_reg,
    PyObject* executable,
    bool executable_immortal,
    std::optional<destructor> exec_dtor,
    Instruction* callee_frame,
    BorrowedRef<PyCodeObject> freevars_code) {
  CurrentFrameAccessor cfa = makeCurrentFrameAccessor(bbb);
  Instruction* frame = callee_frame != nullptr ? callee_frame : cfa.load();

  auto done_block = bbb.allocateBlock();
  auto not_materialized = bbb.allocateBlock();
  emitAnnotation(bbb.curBlock(), "Unlink fast frame");

#ifdef ENABLE_LIGHTWEIGHT_FRAMES
  Instruction* frame_status = bbb.appendInstr(
      OutVReg{DataType::k64bit},
      Opcode::kLoad,
      Ind{frame,
          static_cast<int32_t>(
              offsetof(FrameHeader, frame_status) - kFrameHeaderOverhead)});

  static_assert(JIT_FRAME_INITIALIZED == 2);
  bbb.appendBranch(
      Opcode::kBranchBitNotSet, not_materialized, frame_status, Imm{1});
#else
  Instruction* frame_obj_reg = bbb.appendInstr(
      OutVReg{},
      Opcode::kLoad,
      Ind{frame,
          static_cast<int32_t>(offsetof(_PyInterpreterFrame, frame_obj))});

  bbb.appendInstr(Opcode::kTest, frame_obj_reg, frame_obj_reg);
  bbb.appendBranch(Condition::kZero, not_materialized);
#endif

  {
    BasicBlock* materialized_block = bbb.allocateBlock();
    emitAnnotation(materialized_block, "Unlink materialized frame");
    bbb.appendBlock(materialized_block);
    if (getConfig().mem.multiple_code_sections) {
      materialized_block->setSection(codegen::CodeSection::kCold);
    }
    bbb.appendInvokeInstruction(rt::unlinkFrame, env_->asm_tstate);
    bbb.appendBranch(Opcode::kBranch, done_block);
  }

  bbb.switchBlock(not_materialized);
  emitAnnotation(not_materialized, "Unlink non-materialized frame");

  Instruction* prev = bbb.appendInstr(
      OutVReg{},
      Opcode::kLoad,
      Ind{frame,
          static_cast<int32_t>(offsetof(_PyInterpreterFrame, previous))});

  cfa.store(prev);
  emitClearFrameFreevars(bbb, frame, freevars_code);

  if (is_generator && func_reg != nullptr) {
    emitAnnotation(bbb.curBlock(), "Decref function");
    makeDecref(
        bbb,
        func_reg,
        nullptr,
        std::optional<destructor>(PyFunction_Type.tp_dealloc),
        false);
  }
  if (!executable_immortal) {
    emitAnnotation(bbb.curBlock(), "Decref executable");
    Instruction* exec_reg =
        bbb.appendInstr(OutVReg{}, Opcode::kMove, executable);
    makeDecref(bbb, exec_reg, nullptr, exec_dtor, false);
  }

  bbb.appendBlock(done_block);
}

void GenerateDeoptTrampolineBlocks(
    Function* lir_func,
    bool generator_mode,
    void* deopt_and_resume_in_interpreter) {
  namespace arch = codegen::arch;

  auto* block = lir_func->allocateBasicBlock();

  emitAnnotation(block, "Save registers");

  // Stage 1: Save all GP registers via VariadicPush.
  // Each architecture saves all GP registers except the deopt scratch
  // register (already saved by the stage 2 stub).
#if defined(CINDER_X86_64)
  constexpr int kStage3SavedRegs = 15;
  constexpr int kStage2SavedRegs = 1; // r15
#elif defined(CINDER_AARCH64)
  constexpr int kStage3SavedRegs = 28;
  constexpr int kStage2SavedRegs = 2; // x28 + fp
#endif

  auto* vpush = block->allocateInstr(Opcode::kVariadicPush, nullptr);
  // Push in descending order so the memory layout is ascending by
  // PhyLocation. r15 was already saved by stage 2.
  for (int i = 0; i < kStage3SavedRegs; i++) {
    vpush->addOperands(PhyReg{PhyLocation{i}});
  }

  // Shared computation of stack layout constants.
  constexpr int kMetadataSlots = 4;
  constexpr int total_gp_regs = kStage3SavedRegs + kStage2SavedRegs;
  constexpr int frame_offset = (total_gp_regs + kMetadataSlots) * kPointerSize;
  // cleanup_size skips all stage 3 regs; the stage 2 scratch reg is
  // loaded separately in stage 4.
  constexpr int cleanup_size = kStage3SavedRegs * kPointerSize;

  // Generate the stage 2 trampoline (one per function). This saves the
  // address of the final part of the JIT-epilogue that is responsible for
  // restoring callee-saved registers and returning, our scratch register,
  // whose original contents may be needed during frame reification, and jumps
  // to the final trampoline.
  //
  // Right now the top of the stack looks like:
  //
  // +-------------------------+ <-- end of JIT's fixed frame
  // | index of deopt metadata |
  // | saved pc/rip            | <-- sp
  // +-------------------------+
  //
  // and we need to pass our scratch register and the address of the epilogue
  // to the global deopt trampoline. The code below leaves the stack with the
  // following layout:
  //
  // +-------------------------+ <-- end of JIT's fixed frame
  // | index of deopt metadata |
  // | saved rip/pc            |
  // | padding                 |
  // | padding                 |
  // | address of CodeRuntime  |
  // | address of epilogue     |
  // | [fp on arm]             |
  // | x28/r15                 |
  // +-------------------------+
  //
  // The global deopt trampoline expects that our scratch register is at the
  // top of the stack so that it can save the remaining registers immediately
  // after it, forming a contiguous array of all registers.
  //
  // If you change this make sure you update that code!
  emitAnnotation(block, "Shuffle rip, rbp, and deopt index");

  constexpr auto sp_reg = codegen::arch::reg_stack_pointer_loc;
  constexpr auto fp_reg = codegen::arch::reg_frame_pointer_loc;
  // The frame setup doubles as the deopt helper's call args: arg0 = &regs,
  // arg1 = code_rt, arg2 = deopt_idx.  saved_rip_reg is just a scratch.
  constexpr auto arg0_reg = codegen::ARGUMENT_REGS[0];
  constexpr auto code_rt_reg = codegen::ARGUMENT_REGS[1];
  constexpr auto deopt_idx_reg = codegen::ARGUMENT_REGS[2];
  constexpr auto saved_rip_reg = codegen::ARGUMENT_REGS[3];

  // arg0 = &saved_regs (sp value)
  block->allocateInstr(
      Opcode::kLea, nullptr, OutPhyReg{arg0_reg}, Ind(sp_reg, 0));

  // Load saved rip/pc from [sp + frame_offset] into scratch.
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{saved_rip_reg},
      Ind(sp_reg, frame_offset));

  // A generator whose frame base is fp arrives here with fp pointing at its
  // data footer, so restore the original frame pointer first.
  if (generator_mode &&
      codegen::FrameBaseConfig::getConfig(kCoFlagsAnyGenerator).frameBase() ==
          fp_reg) {
    constexpr auto orig_fp_off =
        static_cast<int32_t>(offsetof(GenDataFooter, originalFramePointer));
    block->allocateInstr(
        Opcode::kLoad, nullptr, OutPhyReg{fp_reg}, Ind(fp_reg, orig_fp_off));
  }

  // Save fp (now the original for generators) to [sp + frame_offset].
  block->allocateInstr(
      Opcode::kStore, nullptr, OutInd(sp_reg, frame_offset), PhyReg{fp_reg});

  // Set up our frame: fp = sp + frame_offset.
  block->allocateInstr(
      Opcode::kLea, nullptr, OutPhyReg{fp_reg}, Ind(sp_reg, frame_offset));

  // Load deopt_idx from [fp + 8] (the slot above saved_rbp).
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{deopt_idx_reg},
      Ind(fp_reg, kPointerSize));

  // Store saved rip/pc to [fp + 8] (restoring the real return address).
  block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd(fp_reg, kPointerSize),
      PhyReg{saved_rip_reg});

  // Store deopt_idx to [fp - 16] (a padding slot for later retrieval).
  block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd(fp_reg, -2 * kPointerSize),
      PhyReg{deopt_idx_reg});

  // Load code_rt from [fp - 24] (stashed by stage 2).
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{code_rt_reg},
      Ind(fp_reg, -3 * kPointerSize));

  // Stage 3: Call deoptAndResumeInInterpreter. Returns the interpreter's
  // result in RAX/X0.
  emitAnnotation(block, "deoptAndResumeInInterpreter");

  // Windows x64: reserve shadow space for the callee.
  if constexpr (kBuildArch == Arch::kX86_64 && codegen::kShadowSpaceSize > 0) {
    block->allocateInstr(
        Opcode::kLea,
        nullptr,
        OutPhyReg{sp_reg},
        Ind(sp_reg, -codegen::kShadowSpaceSize));
  }

  block->allocateInstr(
      Opcode::kCall,
      nullptr,
      Imm{reinterpret_cast<uint64_t>(deopt_and_resume_in_interpreter)});

  // Windows x64: free shadow space.
  if constexpr (kBuildArch == Arch::kX86_64 && codegen::kShadowSpaceSize > 0) {
    block->allocateInstr(
        Opcode::kLea,
        nullptr,
        OutPhyReg{sp_reg},
        Ind(sp_reg, codegen::kShadowSpaceSize));
  }

  // Stage 4: Clean up saved registers + restore deopt scratch reg.
  emitAnnotation(block, "reg cleanup");
  // deoptAndResumeInInterpreter leaves the error flag that callers of a
  // function returning a primitive check in the auxiliary return register's
  // saved slot.
  constexpr auto aux_ret_reg = codegen::arch::reg_general_auxilary_return_loc;
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{aux_ret_reg},
      Ind(sp_reg, aux_ret_reg.loc * kPointerSize));
  // Load the deopt scratch register from its saved position on the stack.
  constexpr auto scratch_deopt_reg = codegen::arch::reg_scratch_deopt_loc;
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{scratch_deopt_reg},
      Ind(sp_reg, cleanup_size));
  // Adjust SP past all saved registers (stage 3 regs + stage 2 regs).
  block->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg{sp_reg},
      Ind(sp_reg, cleanup_size + kStage2SavedRegs * kPointerSize));

  // Stage 5: Exit — copy the result and error flag to the double return
  // registers, load epilogue address, tear down frame, jump to real epilogue.
  emitAnnotation(block, "Jump to real epilogue");

  constexpr auto ret_reg = codegen::arch::reg_general_return_loc;
#if defined(CINDER_X86_64)
  constexpr auto jump_target_reg = codegen::ARGUMENT_REGS[0]; // scratch
#elif defined(CINDER_AARCH64)
  constexpr auto jump_target_reg = codegen::arch::reg_scratch_br_loc; // X16
#endif

  // A function returning a double returns it and its error flag in the double
  // return registers.
  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::arch::reg_double_return_loc, Operand::kDouble},
      PhyReg{ret_reg});
  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{
          codegen::arch::reg_double_auxilary_return_loc, Operand::kDouble},
      PhyReg{aux_ret_reg});
  // Load epilogue address (must be before kLeave which tears down the frame).
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{jump_target_reg},
      Ind(fp_reg, -4 * kPointerSize));
  // Tear down the frame.
  block->allocateInstr(Opcode::kLeave, nullptr);
#if defined(CINDER_X86_64)
  // Skip the saved rip slot (normally consumed by ret, but we jump instead).
  block->allocateInstr(
      Opcode::kLea, nullptr, OutPhyReg{sp_reg}, Ind(sp_reg, kPointerSize));
#endif
  // Jump to the real epilogue.
  block->allocateInstr(Opcode::kBranch, nullptr, PhyReg{jump_target_reg});
}

void GenerateFailedDeferredCompileBlocks(
    Function* lir_func,
    void* failed_deferred_compile_shim) {
  auto* block = lir_func->allocateBasicBlock();

  // Set up a frame.
  block->allocateInstr(Opcode::kPrologue, nullptr);

  // Save incoming argument registers.
  emitAnnotation(block, "saveRegisters");
  auto* vpush = block->allocateInstr(Opcode::kVariadicPush, nullptr);
  for (int i = 0; i < codegen::ARGUMENT_REGS.size(); i++) {
    vpush->addOperands(PhyReg{codegen::ARGUMENT_REGS[i]});
  }

  constexpr auto sp_reg = codegen::arch::reg_stack_pointer_loc;

#if defined(CINDER_X86_64) && defined(_WIN32)
  // The shim returns a 16-byte `StaticCallReturn`, which the ABI returns
  // through a hidden sret pointer in RCX, so the saved-register pointer
  // becomes the second argument. Reserve the buffer plus the shim's shadow
  // space -- which would otherwise be the saved registers themselves:
  //   [RSP + 0x20] sret struct (16 bytes)
  //   [RSP + 0x00] shadow space (32 bytes)
  // 48 bytes keeps RSP 16-byte aligned, and `kLeave` restores it from RBP,
  // so none of it is undone.
  constexpr int kSretFrameSize = 48;
  constexpr int kSretStructOffset = codegen::kShadowSpaceSize;

  block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::ARGUMENT_REGS[1]},
      PhyReg{sp_reg});
  block->allocateInstr(
      Opcode::kLea, nullptr, OutPhyReg{sp_reg}, Ind(sp_reg, -kSretFrameSize));
  block->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg{codegen::ARGUMENT_REGS[0]},
      Ind(sp_reg, kSretStructOffset));

  block->allocateInstr(
      Opcode::kCall,
      nullptr,
      Imm{reinterpret_cast<uint64_t>(failed_deferred_compile_shim)});

  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{codegen::arch::reg_general_return_loc},
      Ind(sp_reg, kSretStructOffset));
  block->allocateInstr(
      Opcode::kLoad,
      nullptr,
      OutPhyReg{codegen::arch::reg_general_auxilary_return_loc},
      Ind(sp_reg, kSretStructOffset + 8));
#else
  // arg0 = pointer to saved argument registers on the stack.
  block->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg{codegen::ARGUMENT_REGS[0]},
      Ind(sp_reg, 0));

  // Call rt::failedDeferredCompileShim.
  block->allocateInstr(
      Opcode::kCall,
      nullptr,
      Imm{reinterpret_cast<uint64_t>(failed_deferred_compile_shim)});
#endif

  // Tear down the frame and return.
  block->allocateInstr(Opcode::kLeave, nullptr);
  block->allocateInstr(Opcode::kRet, nullptr);
}

void GenerateDeoptExitBlocks(Function* lir_func, jit::codegen::Environ* env) {
  // Collect deopt metadata IDs and the HIR origin of each guard/patchpoint
  // instruction. The origin is needed so the stage 1 call records a debug
  // entry at the return address (used by deoptAllJitFramesOnStack's IP-based
  // lookup on x86).
  struct DeoptEntry {
    size_t id;
    const hir::Instr* origin;
  };
  std::vector<DeoptEntry> deopt_entries;
  for (auto* bb : lir_func->basicBlocks()) {
    for (auto& instr : bb->instructions()) {
      if (instructionHasDeoptExit(instr.get())) {
        size_t deopt_id =
            static_cast<size_t>(instr->getInput(1)->getConstant());
        deopt_entries.push_back({deopt_id, instr->origin()});
      }
    }
  }

  if (deopt_entries.empty()) {
    return;
  }

  // Sort and deduplicate by ID for deterministic code layout.
  std::ranges::sort(deopt_entries, {}, &DeoptEntry::id);
  auto tail = std::ranges::unique(deopt_entries, {}, &DeoptEntry::id);
  deopt_entries.erase(tail.begin(), tail.end());

  // Create stage 1 blocks first (one per deopt point), then stage 2 last.
  // This gives the natural layout: stage 1 blocks followed by stage 2.

  // Pre-create the stage 2 block pointer so stage 1 can reference it.
  // We'll actually allocate it after stage 1 blocks so it appears last.
  BasicBlock* stage2_block = nullptr;

  // Create stage 1 blocks (per guard, cold section).
  for (const auto& entry : deopt_entries) {
    auto* stage1_block = lir_func->allocateBasicBlock();
    stage1_block->setSection(codegen::CodeSection::kCold);

    // Single shared label for all stage 1 exits. The text annotation also
    // suppresses per-instruction HIR annotations from the kCall origin, so
    // the exits don't inherit their guard's label.
    emitAnnotation(stage1_block, "Stage 1 deoptimization exits");

    // The deopt metadata index is pushed/stored so the global trampoline
    // can look up the DeoptMetadata.
#if defined(CINDER_X86_64)
    // push deopt_meta_index; call stage2
    // The call pushes the return address (= point after the guard).
    stage1_block->allocateInstr(Opcode::kPush, nullptr, Imm{entry.id});
#elif defined(CINDER_AARCH64)
    // mov x13, deopt_meta_index; bl stage2
    // bl captures the return address in LR.
    stage1_block->allocateInstr(
        Opcode::kMove,
        nullptr,
        OutPhyReg{codegen::arch::reg_scratch_0_loc},
        Imm{entry.id});
#endif

    // The kCall references the stage 2 block (filled in below). The origin
    // is set so autogen records a debug entry at the return address — needed
    // by deoptAllJitFramesOnStack's IP-based frame lookup on x86.
    stage1_block->allocateInstr(Opcode::kCall, entry.origin);

    env->deopt_exit_blocks[entry.id] = stage1_block;
  }

  // Create stage 2 block (per function, cold section).
  // Saves the deopt scratch register, frame pointer, CodeRuntime address, and
  // epilogue address on the stack, then jumps to the global deopt trampoline.
  stage2_block = lir_func->allocateBasicBlock();
  stage2_block->setSection(codegen::CodeSection::kCold);

  emitAnnotation(stage2_block, "Deoptimization exits");

  constexpr auto scratch_deopt = codegen::arch::reg_scratch_deopt_loc;
  constexpr auto sp_reg = codegen::arch::reg_stack_pointer_loc;

  // Stage 2 stack frame layout (low address → high):
  //   x86:     [r15]      [epilogue] [code_rt] [pad] [pad]            = 5
  //   aarch64: [x28] [fp] [epilogue] [code_rt] [pad] [pad] [pc] [idx] = 8
  //
  // On x86, stage 1 pushes the deopt index and `call` pushes the return
  // address, so stage 2 only needs 5 slots.  On aarch64, `bl` captures the
  // return address in LR and the deopt index is in x13, so stage 2 must
  // store both explicitly in the last 2 slots.
#if defined(CINDER_X86_64)
  constexpr int kStage2Slots = 5;
  constexpr int kCodeRtOffset = 2 * kPointerSize;
  constexpr int kEpilogueOffset = 1 * kPointerSize;
#elif defined(CINDER_AARCH64)
  constexpr int kStage2Slots = 8;
  constexpr int kCodeRtOffset = 3 * kPointerSize;
  constexpr int kEpilogueOffset = 2 * kPointerSize;
  constexpr int kSavedPcOffset = 6 * kPointerSize;
  constexpr int kDeoptIdxOffset = 7 * kPointerSize;
#endif

  // --- Platform-specific stack allocation and register saves ---
#if defined(CINDER_X86_64)
  // Push 5 slots (saved r15, epilogue, code_rt, padding x2).
  // One padding slot will get the deopt metadata index shuffled in by the
  // global trampoline.
  for (int i = 0; i < kStage2Slots; i++) {
    stage2_block->allocateInstr(Opcode::kPush, nullptr, PhyReg{scratch_deopt});
  }

  // Store CodeRuntime address.
  stage2_block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{scratch_deopt},
      Imm{reinterpret_cast<uint64_t>(env->code_rt)});
  stage2_block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd(sp_reg, kCodeRtOffset),
      PhyReg{scratch_deopt});

  // Store epilogue address.
  stage2_block->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg{scratch_deopt},
      AsmLbl{env->hard_exit_label});
  stage2_block->allocateInstr(
      Opcode::kStore,
      nullptr,
      OutInd(sp_reg, kEpilogueOffset),
      PhyReg{scratch_deopt});
#elif defined(CINDER_AARCH64)
  constexpr auto fp_reg = codegen::arch::reg_frame_pointer_loc;

  // Allocate 8 slots. Store x28, fp, and the stage 1 values (LR, x13)
  // that on x86 would have been pushed by stage 1 / the call instruction.
  stage2_block->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg{sp_reg},
      Ind(sp_reg, -kStage2Slots * kPointerSize));
  stage2_block->allocateInstr(
      Opcode::kStorePair,
      nullptr,
      Imm{0},
      PhyReg{sp_reg},
      PhyReg{scratch_deopt},
      PhyReg{fp_reg});
  static_assert(
      kDeoptIdxOffset == kSavedPcOffset + kPointerSize,
      "wrong layout for store pair optimization");
  // Store return address (LR) and deopt metadata index (x13) into the
  // slots that correspond to the stage 1 push on x86.
  stage2_block->allocateInstr(
      Opcode::kStorePair,
      nullptr,
      Imm{kSavedPcOffset},
      PhyReg{sp_reg},
      PhyReg{codegen::X30},
      PhyReg{codegen::arch::reg_scratch_0_loc});

  // Store CodeRuntime address.
  stage2_block->allocateInstr(
      Opcode::kMove,
      nullptr,
      OutPhyReg{codegen::X30}, // freed by our use to store above
      Imm{reinterpret_cast<uint64_t>(env->code_rt)});

  // Store epilogue address.
  stage2_block->allocateInstr(
      Opcode::kLea,
      nullptr,
      OutPhyReg{scratch_deopt},
      AsmLbl{env->hard_exit_label});
  static_assert(
      kCodeRtOffset == kEpilogueOffset + kPointerSize,
      "wrong layout for store pair optimization");
  stage2_block->allocateInstr(
      Opcode::kStorePair,
      nullptr,
      Imm{kEpilogueOffset},
      PhyReg{sp_reg},
      PhyReg{scratch_deopt},
      PhyReg{codegen::X30});
#endif

  // --- Shared: store CodeRuntime and epilogue addresses, jump to trampoline
  // ---

  // Jump to the global deopt trampoline. Asmjit handles out-of-range branches
  // on aarch64 by automatically using conditional branches.
  stage2_block->allocateInstr(
      Opcode::kBranch,
      nullptr,
      Imm{reinterpret_cast<uint64_t>(env->deopt_trampoline)});

  // Now fill in the kCall label operands in each stage 1 block.
  for (auto& [deopt_id, stage1_block] : env->deopt_exit_blocks) {
    auto* call_instr = stage1_block->getLastInstr();
    JIT_CHECK(call_instr->isCall(), "Expected kCall as last instruction");
    call_instr->allocateLabelInput(stage2_block);
  }
}

} // namespace cinderx::jit::lir
