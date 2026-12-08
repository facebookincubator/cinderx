// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/python.h"

#include "cinderx/Common/util.h"
#include "cinderx/Jit/bytecode.h"
#include "cinderx/Jit/bytecode_offsets.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/hir/preload.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cinderx::jit {

struct Profile;

namespace hir {

class BasicBlock;
class Environment;
class Function;
class Register;

// We expect that on exit from a basic block the stack only contains temporaries
// in increasing order (called the canonical form). For example,
//
//    t0
//    t1
//    t2 <- top of stack
//
// It may be the case that temporaries are re-ordered, duplicated, or the stack
// contains locals. This class is responsible for inserting the necessary
// register moves such that the stack is in canonical form.
//
// It owns the per-function bank of canonical stack registers (one per
// operand-stack depth). A single instance is reused for the whole function so
// that stack depth i always lands in the same register at every block exit.
class BlockCanonicalizer {
 public:
  explicit BlockCanonicalizer(Environment* env) : env_(env) {}

  BlockCanonicalizer(const BlockCanonicalizer&) = delete;
  BlockCanonicalizer& operator=(const BlockCanonicalizer&) = delete;

  void run(BasicBlock* block, OperandStack& stack);

  // Get the register reserved for operand-stack depth idx, allocating it if it
  // does not yet exist. These canonical stack registers are used only to put
  // the operand stack in canonical form at block boundaries; they are never
  // handed out as general temporaries and so stay disjoint from locals/cells
  // and intermediates.
  Register* getOrAllocateCanonicalStack(std::size_t idx);

 private:
  void insertCopies(
      Register* reg,
      Instr& terminator,
      std::vector<Register*>& alloced);

  Environment* env_;
  std::vector<Register*> canonical_stack_;
  std::unordered_set<Register*> processing_;
  std::unordered_set<Register*> done_;
  std::unordered_map<Register*, std::vector<Register*>> copies_;
  std::unordered_map<Register*, Register*> moved_;
};

// Translate the bytecode for preloader.code into HIR, in the context of the
// preloaded globals and classloader lookups in the preloader.
//
// The resulting HIR is un-optimized, not in SSA form, and does not yet have
// refcount operations or types flowed through it. Later passes will transform
// to SSA, flow types, optimize, and insert refcount operations using liveness
// analysis.
std::unique_ptr<Function> buildHIR(
    const Preloader& preloader,
    uint32_t recompile_threshold = 0,
    const Profile* profile = nullptr);
std::unique_ptr<Function> buildHIR(
    const Preloader& preloader,
    const Profile& profile,
    uint32_t recompile_threshold = 0);

// Inlining merges all of the different callee Returns (which terminate blocks,
// leading to a bunch of distinct exit blocks) into Branches to one Return
// block (one exit block), which the caller can transform into an Assign to the
// output register of the original call instruction.
struct InlineResult {
  BasicBlock* entry{nullptr};
  BasicBlock* exit{nullptr};
};

class HIRBuilder {
 public:
  explicit HIRBuilder(
      const Preloader& preloader,
      uint32_t recompile_threshold = 0,
      const Profile* profile = nullptr)
      : code_(preloader.code()),
        preloader_(preloader),
        profile_(profile),
        recompile_threshold_(recompile_threshold) {}
  HIRBuilder(
      const Preloader& preloader,
      const Profile& profile,
      uint32_t recompile_threshold = 0)
      : HIRBuilder(preloader, recompile_threshold, &profile) {}

  HIRBuilder(const HIRBuilder&) = delete;
  HIRBuilder& operator=(const HIRBuilder&) = delete;

  // Translate the bytecode for code_ into HIR, in the context of the preloaded
  // globals and classloader lookups from preloader_.
  //
  // The resulting HIR is un-optimized, not in SSA form, and does not yet have
  // refcount operations or types flowed through it. Later passes will transform
  // to SSA, flow types, optimize, and insert refcount operations using liveness
  // analysis.
  std::unique_ptr<Function> buildHIR();

  // Given the preloader for the callee (passed into the constructor),
  // construct the CFG for the callee in the caller's CFG. Does not link the
  // two CFGs, except for FrameState parent pointers.  Use caller_frame_state
  // as the starting FrameState for the callee.
  //
  // A callee with free variables loads its cells from its func_closure
  // (see emitCopyFreeVars), but no LoadCurrentFunc is emitted when inlining.
  // The caller passes the callee function object via func in that case
  // (nullptr otherwise); it is materialized as a constant inside the callee
  // region so SSAify renames its uses to that definition. A caller register
  // must not be passed: SSAify would rewrite the out-of-region use to
  // nullptr.
  //
  // Use InlineResult::succeeded to check if inlining succeeded.
  InlineResult inlineHIR(
      Function* caller,
      FrameState* caller_frame_state,
      BorrowedRef<PyFunctionObject> inlined);

 private:
  // Used by buildHIR and inlineHIR.
  // irfunc is the function being compiled or the caller function.
  // frame_state should be nullptr if irfunc matches the preloader (not
  // inlining) and non-nullptr otherwise (inlining).
  // Returns the entry block.
  BasicBlock* buildHIRImpl(Function* irfunc, FrameState* frame_state);

  struct TranslationContext;
  bool canUseSpecializedOpcode(
      const TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr) const;
  void emitSpecializedOpcodeGuard(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      Register* operand,
      Type type);
  void translate(
      Function& irfunc,
      const jit::BytecodeInstructionBlock& bc_instrs,
      const TranslationContext& tc);

  void emitPushNull(TranslationContext& tc);

  void emitBinaryOp(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  template <typename CacheT>
  bool emitBinaryOpProfileGuards(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      Register* left,
      Register* right);
  void emitUnaryOp(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  bool followsLoadSpecial(const jit::BytecodeInstruction& bc_instr) const;
  void emitAnyCall(
      TranslationContext& tc,
      jit::BytecodeInstructionBlock::Iterator& bc_it);
  void emitCallEx(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitCallInstrinsic(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitResume(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitKwNames(TranslationContext& tc, const BytecodeInstruction& bc_instr);
  void emitIsOp(TranslationContext& tc, int oparg);
  void emitContainsOp(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitCompareOp(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  // Emit the container-type guard from a ContainsCache profile gathered on
  // a previous compile, if one exists for this bytecode. Only the
  // container is guarded: ContainsCache never specializes on the needle.
  // Returns whether a profile was found, including one for a polymorphic
  // site, which emits no guard.
  bool emitContainsProfileGuards(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      Register* container);
  void emitToBool(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      bool allow_inline_cache = true);
  bool emitToBoolProfileGuards(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      Register* operand);
  void emitCopyDictWithoutKeys(TranslationContext& tc);
  void emitGetLen(TranslationContext& tc);
#if PY_VERSION_HEX < 0x03100000
  // Removed in 3.16 (gh-145855); see builder.cpp.
  void emitDeleteAttr(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
#endif
  void emitJumpIf(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadAttr(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  bool emitLoadAttrProfileGuards(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      Register* receiver);
  bool emitLoadMethodProfileGuards(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      Register* receiver);
  void emitLoadMethod(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      int name_idx);
  void emitLoadMethodOrAttrSuper(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      bool load_method);
  void emitCopy(TranslationContext& tc, int item_idx);
  void emitCopyFreeVars(TranslationContext& tc, int nfreevars);
  void emitSwap(TranslationContext& tc, int item_idx);
  void emitMakeCell(TranslationContext& tc, int local_idx);
  void emitLoadDeref(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitStoreDeref(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadAssertionError(TranslationContext& tc);
  void emitLoadClass(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadConst(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadFast(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadFastLoadFast(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadGlobal(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadType(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitMakeFunction(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitFunctionCredential(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitMakeListTuple(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitBuildCheckedList(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitBuildCheckedMap(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitBuildMap(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitBuildSet(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitBuildConstKeyMap(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitPopJumpIf(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitPopJumpIfNone(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitStoreAttr(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  bool emitStoreAttrProfileGuards(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr,
      Register* receiver);
  void emitStoreFast(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitStoreFastStoreFast(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitStoreFastLoadFast(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitBinarySlice(TranslationContext& tc);
  void emitStoreSlice(TranslationContext& tc);
  void emitStoreSubscr(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitInPlaceOp(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitBuildSlice(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadIterableArg(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadMappingArg(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitInvokeFunction(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitInvokeNative(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitGetIter(TranslationContext& tc);
  void emitGetYieldFromIter(CFG& cfg, TranslationContext& tc);
  void emitListAppend(
      TranslationContext& tc,
      const BytecodeInstruction& bc_instr);
  void emitListExtend(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitListToTuple(TranslationContext& tc);
  void emitForIter(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitForIterRange(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitInvokeMethodVectorCall(
      TranslationContext& tc,
      std::vector<Register*>& arg_regs,
      const InvokeTarget& target);
  void emitLoadMethodStatic(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitInvokeMethod(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadField(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitStoreField(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitCast(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitTpAlloc(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadSmallInt(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitStoreLocal(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitLoadLocal(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitConvertPrimitive(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitPrimitiveLoadConst(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitIntLoadConstOld(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitPrimitiveBinaryOp(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitPrimitiveIntDivision(
      CFG& cfg,
      TranslationContext& tc,
      Register* result,
      BinaryOpKind op_kind,
      Register* left,
      Register* right);
  void emitPrimitiveCompare(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitPrimitiveBox(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitPrimitiveUnbox(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitImportFrom(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitImportName(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitPrimitiveUnaryOp(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitFastLen(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitRaiseVarargs(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitRefineType(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitSequenceGet(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitSequenceRepeat(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitSequenceSet(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitYieldValue(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitGetAwaitable(
      CFG& cfg,
      TranslationContext& tc,
      BytecodeInstruction bc_instr);
  void emitUnpackEx(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitUnpackSequence(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitSetupFinally(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitAsyncForHeaderYieldFrom(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitEndAsyncFor(TranslationContext& tc);
  void emitReturn(TranslationContext& tc, Register* value, Type type);
  void emitGetAIter(TranslationContext& tc);
  void emitGetANext(TranslationContext& tc);
  Register* emitSetupWithCommon(
      TranslationContext& tc,
      PyObject* enter_id,
      PyObject* exit_id,
      bool is_async);
  void emitBeforeWith(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitSetupAsyncWith(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitSetupWith(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitYieldFrom(
      CFG& cfg,
      TranslationContext& tc,
      Register* out,
      bool handle_stop_async_iteration = false);

  void emitBuildString(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
#if PY_VERSION_HEX < 0x03100000
  // Removed in 3.16; see builder.cpp.
  void emitFormatValue(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
#endif
  void emitFormatWithSpec(TranslationContext& tc);

  void emitMapAdd(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitSetAdd(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitSetUpdate(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);

  void
  emitMatchMappingSequence(CFG& cfg, TranslationContext& tc, uint64_t tf_flag);

  void emitMatchClass(
      CFG& cfg,
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);
  void emitMatchKeys(CFG& cfg, TranslationContext& tc);

  void emitDictUpdate(
      TranslationContext& tc,
      const BytecodeInstruction& bc_instr);
  void emitDictMerge(
      TranslationContext& tc,
      const BytecodeInstruction& bc_instr);

  void emitSend(TranslationContext& tc, const BytecodeInstruction& bc_instr);

  void emitSetFunctionAttribute(
      TranslationContext& tc,
      const BytecodeInstruction& bc_instr);

  void emitTypeAnnotationGuards(TranslationContext& tc);

  void emitBuildInterpolation(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);

  void emitBuildTemplate(TranslationContext& tc);

  void emitConvertValue(
      TranslationContext& tc,
      const jit::BytecodeInstruction& bc_instr);

  void emitFormatSimple(CFG& cfg, TranslationContext& tc);

  void emitLoadCommonConstant(
      TranslationContext& tc,
      const BytecodeInstruction& bc_instr);

  void emitLoadSpecial(
      TranslationContext& tc,
      const BytecodeInstruction& bc_instr);

  void emitLoadBuildClass(TranslationContext& tc);

  void emitStoreGlobal(
      TranslationContext& tc,
      const BytecodeInstruction& bc_instr);

  BorrowedRef<> constArg(const jit::BytecodeInstruction& bc_instr);

  ExecutionBlock popBlock(CFG& cfg, TranslationContext& tc);
  void insertRunPeriodicActivitesForLoop(CFG& cfg, BasicBlock* loop_header);
  void insertRunPeriodicActivitesForExcept(CFG& cfg, TranslationContext& tc);
  void insertRunPeriodicActivites(
      CFG& cfg,
      BasicBlock* check_block,
      BasicBlock* succ,
      const FrameState& frame);
  void emitRecompileCheck(CFG& cfg, TranslationContext& tc);
  void addInitialYield(TranslationContext& tc);
  void addTagIfDeferredArgs(TranslationContext& tc, int num_args);
  void addLoadArgs(TranslationContext& tc, int num_args);
  void addPrimitiveLocalInits(TranslationContext& tc, int num_args);
  void allocateLocalsplus(Environment* env, FrameState& state);
  void moveOverwrittenStackRegisters(TranslationContext& tc, Register* dst);
  bool tryEmitDirectMethodCall(
      const InvokeTarget& target,
      TranslationContext& tc,
      long nargs);
  bool isStaticRand(const InvokeTarget& target);
  bool tryEmitStaticRandCall(TranslationContext& tc, long nargs);
  struct BlockMap {
    std::unordered_map<BCOffset, BasicBlock*> blocks;
    std::unordered_map<BasicBlock*, BytecodeInstructionBlock> bc_blocks;
  };
  BlockMap createBlocks(
      Function& irfunc,
      const BytecodeInstructionBlock& bc_block);
  BasicBlock* getBlockAtOff(BCOffset off);

  // When a static function calls another static function indirectly, all args
  // are passed boxed and the return value will come back boxed, so we must
  // box primitive args and and unbox primitive return values. These functions
  // take care of these two, respectively.
  std::vector<Register*> setupStaticArgs(
      TranslationContext& tc,
      const InvokeTarget& target,
      long nargs,
      bool statically_invoked);
  void fixStaticReturn(TranslationContext& tc, Register* reg, Type ret_type);

  // Box the primitive value from src into dst, using the given type.
  void
  boxPrimitive(TranslationContext& tc, Register* dst, Register* src, Type type);

  // Unbox the primitive value from src into dst, using the given type. Similar
  // to TranslationContext::emitChecked(), but uses IsNegativeAndErrOccurred
  // instead of the normal CheckExc because of the primitive output value.
  void unboxPrimitive(
      TranslationContext& tc,
      Register* dst,
      Register* src,
      Type type);

  // Check that a code object can be compiled into HIR, either as a top-level
  // function or inlined into another.
  void checkTranslate(bool inlining);

  // Allocate a fresh temporary register from the function's Environment.
  Register* allocateTemp();

  BorrowedRef<PyCodeObject> code_;
  BlockMap block_map_;
  const Preloader& preloader_;
  const Profile* profile_{nullptr};
  uint32_t recompile_threshold_{0};

  // The function's register Environment, set in buildHIRImpl.
  Environment* env_{nullptr};

  // Reused for the whole function so the canonical stack layout is preserved
  // across all blocks. Constructed in buildHIRImpl once env_ is known.
  std::optional<BlockCanonicalizer> block_canonicalizer_;

  // Tracks the function for compilations that require it.
  Register* func_{nullptr};

  // Set to the function when we're inlining. Only set if the function object is
  // necessary because we have free vars.
  BorrowedRef<PyFunctionObject> inlined_;

  // Tracks the most recent constant read from a KW_NAMES opcode.
  Register* kwnames_{nullptr};

  std::unordered_map<Register*, const PreloadedImport*> preloaded_imports_;

  OperandStack static_method_stack_;

  // True if the function's bytecode contains only opcodes that cannot invoke
  // user Python code and has no backward jumps (loops). Stricter than the
  // common "leaf function" definition (no calls) — this also requires no
  // complex opcodes. Used to skip RunPeriodicTasks at RESUME since the
  // function returns quickly and the caller will check periodic tasks.
  bool is_simple_leaf_function_{false};

  static bool isSimpleLeafFunction(BorrowedRef<PyCodeObject> code);
};

} // namespace hir
} // namespace cinderx::jit
