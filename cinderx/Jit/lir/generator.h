// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/containers.h"
#include "cinderx/Jit/codegen/environ.h"
#include "cinderx/Jit/hir/function.h"
#include "cinderx/Jit/hir/hir.h"
#include "cinderx/Jit/jit_rt.h"
#include "cinderx/Jit/lir/block_builder.h"
#include "cinderx/Jit/lir/function.h"
#include "cinderx/Jit/stable_storage.h"

#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>

namespace cinderx::jit::lir {

// XXX: this file needs to be revisited when we optimize HIR-to-LIR translation
// in codegen.cpp/h. Currently, this file is almost an identical copy from
// codegen.h with some interfaces changes so that it works with the new
// LIR.

class BasicBlockBuilder;

// On 3.12, tstate->current_frame lives behind an extra indirection through
// tstate->cframe. This helper caches that cframe pointer so it's loaded at
// most once when both load() and store() are called in the same scope.
// On 3.13+ the field is directly on tstate and no caching is needed.
struct CurrentFrameAccessor {
  CurrentFrameAccessor(BasicBlockBuilder& bbb, Instruction* tstate)
      : bbb_(bbb), tstate_(tstate) {}

  Instruction* load();
  void store(Instruction* frame);

 private:
  BasicBlockBuilder& bbb_;
  Instruction* tstate_;
#if PY_VERSION_HEX < 0x030D0000
  Instruction* cframe_{nullptr};
  Instruction* loadCFrame();
#endif
};

class LIRGenerator {
 public:
  explicit LIRGenerator(
      const jit::hir::Function* func,
      jit::codegen::Environ* env);

  std::unique_ptr<jit::lir::Function> translateFunction();

  const jit::hir::Function* getHIRFunction() const {
    return func_;
  }

  BasicBlock* frameSetupBlock() {
    return frame_setup_block_;
  }

 private:
  // The result of translating one HIR block: the entry and exit LIR blocks.
  struct TranslatedBlock {
    BasicBlock* first;
    BasicBlock* last;
  };

  using IncomingEdgesByPredecessor =
      UnorderedMap<const hir::BasicBlock*, std::vector<IncomingEdge>>;

  // Tracks a block that exits to the epilogue and the value it supplies.
  struct ExitEdge {
    BasicBlock* block{};
    Instruction* value{};
    // Records which predecessor owns the value coming through this edge.
    std::optional<IncomingEdge> incoming_edge{};
  };

  const jit::hir::Function* func_{nullptr};

  jit::codegen::Environ* env_{nullptr};
  StableStorage& stable_storage_;
  uint64_t* recompile_counter_{nullptr};

  uint64_t* recompileCounter() {
    if (recompile_counter_ == nullptr) {
      recompile_counter_ = stable_storage_.allocateRecompileCounter();
    }
    return recompile_counter_;
  }

  bool is_gen_{false};

  BasicBlock* entry_block_{nullptr};
  BasicBlock* frame_setup_block_{nullptr};

  // For non-generators: the single exit block with a phi for returns.
  // For generators: the block handling return-specific work (gen completion
  // state), which branches to exit_epilogue_.
  BasicBlock* exit_block_{nullptr};

  // For generators: the shared epilogue block (unlink frame, FP restore,
  // return). Receives values from both exit_block_ (returns) and yield blocks.
  // For non-generators: set when inline frame-unlink code creates additional
  // blocks, so the block sorter uses the correct exit block.
  BasicBlock* exit_epilogue_{nullptr};
  std::optional<IncomingEdge> exit_epilogue_edge_;

  // Phi instruction in exit_block_ for merging return values.
  Instruction* exit_phi_{nullptr};
  // Phi instruction in exit_epilogue_ for merging return and yield values.
  // nullptr for non-generators.
  Instruction* epilogue_phi_{nullptr};
  Instruction* epilogue_end_{nullptr};

  // Blocks that exit via kReturn, tracked for wiring up exit_block_ phi.
  std::vector<ExitEdge> return_edges_;
  // Blocks that exit via kBranchToYieldExit, tracked for wiring up
  // exit_epilogue_ phi.
  std::vector<ExitEdge> yield_exit_edges_;

  // Resume blocks (one per yield point), paired with yield exits when adding
  // allocator-only liveness edges.
  std::vector<BasicBlock*> resume_blocks_;

  std::vector<BasicBlock*> basic_blocks_;

  // Borrowed pointers so type caches can be looked up by cache id. Ownership
  // is provided by the selected stable storage implementation.
  std::vector<LoadTypeAttrCache*> load_type_attr_caches_;
  std::vector<LoadTypeMethodCache*> load_type_method_caches_;
#if PY_VERSION_HEX >= 0x030E0000
  std::unordered_map<BorrowedRef<PyCodeObject>, BorrowedRef<>>
      inline_code_to_reifier_;
#endif

  // Emit a call to a C++ function that returns a two-field struct (e.g.
  // LoadMethodResult, rt::GenSendRes), defining the outputs of the HIR
  // instruction `instr`.  The first field defines its primary output, and the
  // second field defines its second output, if it has one.  On SysV x64 the two
  // fields come back in RAX:RDX.  On Windows x64 the caller provides a hidden
  // first pointer argument; the callee writes the struct there.
  //
  // On Windows the struct buffer LEA is emitted first, then the call with
  // the buffer pointer as the first arg.  Post-call loads extract both
  // fields.
  template <typename Func, typename... Args>
  void appendCall2RetValues(
      BasicBlockBuilder& bbb,
      const hir::Instr& instr,
      Func func,
      Args&&... args) {
    hir::Register* second = instr.numOutputs() > 1 ? instr.output(1) : nullptr;
#if defined(CINDER_X86_64) && defined(_WIN32)
    Instruction* ret_struct = bbb.appendInstr(
        OutVReg{}, Opcode::kLea, Stk{PhyLocation(env_->win_struct_ret_offset)});
    bbb.appendInstr(
        OutVReg{},
        Opcode::kCall,
        func,
        VReg{ret_struct},
        std::forward<Args>(args)...);
    bbb.appendInstr(instr.output(), Opcode::kLoad, Ind{ret_struct, 0});
    if (second != nullptr) {
      bbb.appendInstr(second, Opcode::kLoad, Ind{ret_struct, 8});
    }
#else
    bbb.appendInstr(
        instr.output(), Opcode::kCall, func, std::forward<Args>(args)...);
    if (second != nullptr) {
      appendMoveFromSecondReturnReg(bbb, second);
    }
#endif
  }

  // Define `dst` as the second word returned by the immediately preceding
  // call, which is left in the auxiliary return register.
  void appendMoveFromSecondReturnReg(
      BasicBlockBuilder& bbb,
      hir::Register* dst);

  // Overload for call sites that don't use HIR registers (e.g. emitLoadFrame).
  template <typename Func, typename... Args>
  void appendCall2RetValues(
      BasicBlockBuilder& bbb,
      Instruction*& first_out,
      Instruction*& second_out,
      Func func,
      Args&&... args) {
#if defined(CINDER_X86_64) && defined(_WIN32)
    Instruction* ret_struct = bbb.appendInstr(
        OutVReg{}, Opcode::kLea, Stk{PhyLocation(env_->win_struct_ret_offset)});
    bbb.appendInstr(
        OutVReg{},
        Opcode::kCall,
        func,
        VReg{ret_struct},
        std::forward<Args>(args)...);
    first_out = bbb.appendInstr(OutVReg{}, Opcode::kLoad, Ind{ret_struct, 0});
    second_out = bbb.appendInstr(OutVReg{}, Opcode::kLoad, Ind{ret_struct, 8});
#else
    first_out = bbb.appendInstr(
        OutVReg{}, Opcode::kCall, func, std::forward<Args>(args)...);
    second_out = bbb.appendInstr(
        OutVReg{},
        Opcode::kMove,
        PhyReg{codegen::arch::reg_general_auxilary_return_loc});
#endif
  }

  void analyzeCopies();
  void emitCast(BasicBlockBuilder& bbb, const hir::Cast* instr);
  BasicBlock* generateEntryBlock();
  void generateExitBlocks();

  void appendGuardAlwaysFail(
      BasicBlockBuilder& bbb,
      const hir::DeoptBase& instr);

  template <class TOperand>
  void appendGuard(
      BasicBlockBuilder& bbb,
      InstrGuardKind kind,
      const hir::DeoptBase& hir_instr,
      TOperand&& guard_var) {
    JIT_CHECK(kind != InstrGuardKind::kAlwaysFail, "Use appendGuardAlwaysFail");
    auto deopt_id = bbb.makeDeoptMetadata();
    auto instr = bbb.appendInstr(
        Opcode::kGuard,
        Imm{static_cast<uint64_t>(kind)},
        Imm{deopt_id},
        std::forward<TOperand>(guard_var));

    if (hir_instr.isGuardIs()) {
      PyObject* target = static_cast<const hir::GuardIs&>(hir_instr).target();
      env_->addReference(target);
      instr->addOperands(MemImm{target});
    } else if (hir_instr.isGuardType()) {
      hir::Type target = static_cast<const hir::GuardType&>(hir_instr).target();
      // TASK(T101999851): Handle non-Exact types
      JIT_CHECK(target.isExact(), "Only exact type guards are supported");
      PyTypeObject* guard_type = target.uniquePyType();
      JIT_CHECK(guard_type != nullptr, "Ensure unique representation exists");
      env_->addReference(reinterpret_cast<PyObject*>(guard_type));
      instr->addOperands(MemImm{guard_type});
    } else {
      instr->addOperands(Imm{0});
    }

    addLiveRegOperands(bbb, instr, hir_instr);
  }

  void addLiveRegOperands(
      BasicBlockBuilder& bbb,
      Instruction* instr,
      const hir::DeoptBase& hir_instr);
  struct CallSiteLiveValueData {
    std::size_t deopt_meta_index;
    Instruction* live_values_instr;
  };
  Instruction* createCallSiteLiveValuesInstr(
      BasicBlockBuilder& bbb,
      const hir::CallSiteLiveValuesBase& hir_instr);
  void storeActiveDeoptIndex(BasicBlockBuilder& bbb, std::size_t deopt_idx);
  void registerCallSiteLiveValues(
      Instruction* call_instr,
      const CallSiteLiveValueData& data);

  void makeIncref(
      BasicBlockBuilder& bbb,
      lir::Instruction* instr,
      bool xincref = false);
  void makeIncref(
      BasicBlockBuilder& bbb,
      const jit::hir::Instr& instr,
      bool xincref);
  void makeDecref(
      BasicBlockBuilder& bbb,
      lir::Instruction* instr,
      const hir::CallSiteLiveValuesBase* callsite_live_values,
      std::optional<destructor> destructor,
      bool xdecref = false);
  void makeDecref(
      BasicBlockBuilder& bbb,
      const jit::hir::Instr& instr,
      bool xdecref);
  void makeTagIfDeferred(
      BasicBlockBuilder& bbb,
      hir::Register* input,
      hir::Register* output);

  // Only used in free-threaded builds.
  void makeIncrefFreeThreaded(
      BasicBlockBuilder& bbb,
      lir::Instruction* instr,
      BasicBlock* end_incref);
  void makeMaterializeRef(
      BasicBlockBuilder& bbb,
      lir::Instruction* instr,
      hir::Register* output);
  void makeDecrefFreeThreaded(
      BasicBlockBuilder& bbb,
      lir::Instruction* instr,
      const hir::CallSiteLiveValuesBase* callsite_live_values,
      BasicBlock* end_decref);
  // Only used in GIL builds.
  void makeIncrefGILEnabled(
      BasicBlockBuilder& bbb,
      lir::Instruction* instr,
      BasicBlock* end_incref);
  void makeDecrefGILEnabled(
      BasicBlockBuilder& bbb,
      lir::Instruction* instr,
      BasicBlock* end_decref,
      std::optional<destructor> destructor);
#if defined(Py_GIL_DISABLED)
  void updateDeoptIndex(
      BasicBlockBuilder& bbb,
      const jit::hir::Instr& i,
      jit::hir::Opcode opcode,
      int& last_deopt_line,
      const jit::hir::FrameState* caller_fs,
      BorrowedRef<PyCodeObject> inlined_code);
#endif

  bool translateSpecializedCall(
      BasicBlockBuilder& bbb,
      const hir::VectorCall& instr);

  // Materialize `values` into a reserved stack array, preceded by
  // `scratch_slots` scratch slots, and return a pointer to the first
  // value, or nullptr when the array is empty. The array is reserved with
  // a ReserveStack, which places it above the call argument buffer so a
  // subsequent call cannot clobber it. When `strip_tags` is set, deferred-RC
  // tag bits are stripped from the values as they are stored, for callees
  // that expect untagged pointers; otherwise the values are stored as-is.
  Instruction* appendArgsArray(
      BasicBlockBuilder& bbb,
      std::span<hir::Register* const> values,
      size_t scratch_slots,
      bool strip_tags);

  // Emit a call to a vectorcall-shaped C function:
  //   callee(prefix..., args, nargsf, kwnames)
  // where args points at a contiguous array of the values in `values`.
  // The array is materialized by appendArgsArray, and the call itself is a
  // plain kCall whose arguments the post-allocation rewrite moves into
  // place.  `prefix` holds the C arguments before args, as defining
  // instructions (nullptr for a null argument), in order.  `kwnames`, when
  // present, is the trailing kwnames tuple; its length is subtracted from
  // nargsf at runtime.  When `args_offset` is set, the array is preceded
  // by a scratch slot and nargsf advertises
  // PY_VECTORCALL_ARGUMENTS_OFFSET, as _PyObject_VectorcallTstate and
  // rt::call require.  A null `kwnames` passes a null kwnames pointer.
  Instruction* appendVectorCall(
      BasicBlockBuilder& bbb,
      hir::Register* dst,
      std::variant<Instruction*, uint64_t> callee,
      std::initializer_list<Instruction*> prefix,
      std::span<hir::Register* const> values,
      hir::Register* kwnames,
      bool args_offset);

  // Emit a call to a helper taking an array of values and an explicit
  // count: callee(args, values.size()). The array is materialized by
  // appendArgsArray, and tagged deferred-RC references are preserved in it,
  // as the helper is expected to inspect them. The call has no output.
  Instruction* appendVarArgCall(
      BasicBlockBuilder& bbb,
      std::variant<Instruction*, uint64_t> callee,
      std::span<hir::Register* const> values);

  // Emit a call to a METH_FASTCALL PyCFunction: callee(self, args,
  // values.size()), where args points at a contiguous array of the values
  // in `values`. The array is materialized by appendArgsArray, and the
  // call itself is a plain kCall whose arguments the post-allocation
  // rewrite moves into place. Tagged deferred-RC references are stripped
  // as the values are stored, as the callee expects untagged pointers.
  Instruction* appendFastCall(
      BasicBlockBuilder& bbb,
      hir::Register* dst,
      std::variant<Instruction*, uint64_t> callee,
      Instruction* self,
      std::span<hir::Register* const> values);

  // Lower a VectorCall to a direct register-ABI call into the JIT-to-JIT link
  // trampoline when the callee is a known Python function with a matching
  // simple positional signature.  Returns false (and emits nothing) if any
  // condition is unmet, so the caller falls back to the vectorcall lowering.
  bool TranslateJitToJitCall(
      BasicBlockBuilder& bbb,
      const hir::VectorCall& instr);

  TranslatedBlock translateOneBasicBlock(
      const hir::BasicBlock* bb,
      const hir::FrameState* initial_caller_fs = nullptr,
      BorrowedRef<PyCodeObject> initial_inlined_code = nullptr);

  // Fill in operands for phi instructions.  This is executed after LIR
  // instructions have been generated for all values in the control flow graph.
  void resolvePhiOperands(
      const UnorderedMap<const hir::BasicBlock*, TranslatedBlock>& bb_map,
      const IncomingEdgesByPredecessor& incoming_edges);

  CurrentFrameAccessor makeCurrentFrameAccessor(BasicBlockBuilder& bbb);

  void emitLoadFrame(BasicBlockBuilder& bbb);
  // Link the root frame slot as a hidden frame (FrameMode::kHiddenRoot).
  void emitLinkHiddenRootFrame(BasicBlockBuilder& bbb);

  // Unlink a hidden root frame, or a root frame that was revealed while the
  // function ran.
  void emitUnlinkHiddenRootFrame(
      BasicBlockBuilder& bbb,
      PyObject* executable,
      std::optional<destructor> exec_dtor);

  // The instruction pointer of the root frame at `instr`, which must have a
  // frame state.
  _Py_CODEUNIT* rootInstrPtr(const hir::Instr& instr) const;

  void emitDecrefExecutable(BasicBlockBuilder& bbb);
  void emitUnlinkFrame(
      BasicBlockBuilder& bbb,
      bool has_freevars,
      bool is_generator,
      Instruction* func_reg,
      PyObject* executable,
      bool executable_immortal,
      std::optional<destructor> exec_dtor,
      Instruction* callee_frame = nullptr,
      BorrowedRef<PyCodeObject> freevars_code = nullptr);
  void emitInlineUnlinkLeafFrame(
      BasicBlockBuilder& bbb,
      bool is_generator,
      Instruction* func_reg,
      PyObject* executable,
      bool executable_immortal,
      std::optional<destructor> exec_dtor,
      Instruction* callee_frame = nullptr,
      BorrowedRef<PyCodeObject> freevars_code = nullptr);
  // Release the free variable cells of an unlinked inlined frame running
  // `code`.
  void emitClearFrameFreevars(
      BasicBlockBuilder& bbb,
      Instruction* frame,
      BorrowedRef<PyCodeObject> code);
  void emitInlineUnlinkFastFrame(
      BasicBlockBuilder& bbb,
      bool is_generator,
      Instruction* func_reg,
      PyObject* executable,
      bool executable_immortal,
      std::optional<destructor> exec_dtor,
      Instruction* callee_frame = nullptr,
      BorrowedRef<PyCodeObject> freevars_code = nullptr);

  void emitExceptionCheck(
      const jit::hir::DeoptBase& i,
      jit::lir::BasicBlockBuilder& bbb);

  // Load a string name from an HIR instruction that contains a name index.
  Instruction* getNameFromIdx(
      BasicBlockBuilder& bbb,
      const hir::DeoptBaseWithNameIdx* instr);

  Instruction* getDirectName(
      BasicBlockBuilder& bbb,
      BorrowedRef<PyUnicodeObject> name);

  Instruction* getInlinedFrame(
      BasicBlockBuilder& bbb,
      const hir::BeginInlinedFunction* instr);

  Function* lir_func_{nullptr};

#if defined(Py_GIL_DISABLED)
  // Address of the deopt_idx field in the FrameHeader, computed once per
  // function in the entry block. Used by TranslateOneBasicBlock to store the
  // deopt index before each deoptable instruction.
  Instruction* deopt_idx_addr_{nullptr};
#endif
};

// Populate the generator resume entry block (allocated during LIR generation)
// with post-regalloc instructions. This block uses only physical registers and
// handles: prologue, frame setup, saving caller state into GenDataFooter, and
// dispatching to the yield point's resume target.
void PopulateResumeEntryBlock(
    BasicBlock* bb,
    Py_ssize_t gi_jit_data_offset,
    codegen::FrameBaseConfig frame_base);

// Populate the entry block with post-regalloc LIR instructions that load
// arguments from the vectorcall args array into their assigned registers.
void PopulateEntryBlock(
    BasicBlock* entry_block,
    const std::vector<PhyLocation>& arg_locations);

// Unresolved jump table for static type check dispatch. After code generation,
// each entry's BasicBlock* must be resolved to a code address via the block
// label map and stored in the table array.
struct UnresolvedJumpTable {
  void** table{nullptr};
  // Maps table index → LIR BasicBlock* target.
  std::vector<std::pair<int, BasicBlock*>> entries;
  // The dispatch block that should receive the correct_arg_count label.
  BasicBlock* dispatch_block{nullptr};
};

// Build post-regalloc LIR blocks for validating that arguments passed to a
// Static Python function via the generic (vectorcall) entry point have the
// correct types. Creates a dispatch block + per-argument check blocks (with
// optional MRO walk blocks). The blocks are appended to the block list; the
// caller is responsible for positioning them.
//
// entry_block is the branch target for successful type checks (typically the
// entry block with arg loading).
//
// Returns an UnresolvedJumpTable whose entries must be resolved after code
// generation (when block labels have been bound to addresses).
UnresolvedJumpTable GenerateStaticTypeCheckBlocks(
    Function* lir_func,
    BasicBlock* entry_block,
    const std::vector<hir::TypedArgument>& typed_args,
    int num_args,
    codegen::Environ* env,
    asmjit::Label failure_label);

// Build a post-regalloc LIR block that runs at the vectorcall entry, before
// the frame is set up, and tail-calls rt::callThroughFrameEvaluator when the
// PEP 523 frame evaluator in *eval_frame_slot is something other than null,
// own_eval_frame, or _PyEval_EvalFrameDefault.  Otherwise it branches to
// not_hooked.  The block is appended to the block list; the caller is
// responsible for positioning it.
void GenerateFrameEvaluatorCheckBlock(
    Function* lir_func,
    _PyFrameEvalFunction* eval_frame_slot,
    _PyFrameEvalFunction own_eval_frame,
    asmjit::Label not_hooked);

// Build a post-regalloc LIR block for the function entry prologue
// (push rbp; mov rbp, rsp on x86-64 / stp fp, lr; mov fp, sp on aarch64).
// The block is appended to the block list; the caller is responsible for
// positioning it.
void GenerateFunctionEntryBlock(Function* lir_func);

// Build a post-regalloc LIR block for the primitive-args prologue.
// Loads the _PyTypedArgsInfo pointer into the 5th argument register (R8/x4),
// calls rt::callStaticallyWithPrimitiveSignature[FP], then branches to
// prologue_exit. The block is appended to the block list; the caller is
// responsible for positioning it.
void GeneratePrimitiveArgsPrologueBlock(
    Function* lir_func,
    PyObject* prim_args_info,
    bool returns_primitive_double,
    asmjit::Label prologue_exit);

// Build post-regalloc LIR blocks for the vectorcall argcount check prologue.
// Handles three paths: kwnames present (call keyword helper), wrong argcount
// (call incorrect-argcount helper), correct argcount (branch to
// correct_args_label). The blocks are appended to the block list; the caller
// is responsible for positioning them.
void GenerateArgcountCheckBlocks(
    Function* lir_func,
    const hir::Function* func,
    asmjit::Label correct_args_label,
    asmjit::Label prologue_exit);

// Build post-regalloc LIR blocks for the boxed-return wrapper that converts
// a Static Python primitive return value into a boxed PyObject*. The wrapper
// sets up its own minimal frame, calls the inner function via generic_entry,
// checks the success flag (EDX/W1 for integers, XMM1/D1 for doubles), boxes
// the result by calling the appropriate rt::box* helper, then branches to
// wrapper_exit (which should be bound to a leave;ret sequence). The blocks
// are appended to the block list; the caller is responsible for positioning
// them.
void GenerateBoxedReturnWrapperBlocks(
    Function* lir_func,
    hir::Type return_type,
    asmjit::Label& generic_entry,
    asmjit::Label& wrapper_exit);

// Build post-regalloc LIR blocks for the deopt trampoline (stage 3).
// This is a standalone code generator — it does not operate on a per-function
// LIR function. It builds LIR blocks that:
//   1. Save all GP registers (VariadicPush)
//   2. Set up the deopt frame (kMove/kLea instructions)
//   3. Call deoptAndResumeInInterpreter
//   4. Clean up saved registers (kMove/kLea instructions)
//   5. Tear down the frame (kLeave) and jump to the real epilogue (kBranch)
//
// The blocks are appended to the given LIR function. |generator_mode|
// controls whether the original frame pointer is restored for generators.
// |deopt_and_resume_in_interpreter| is a function pointer to the runtime
// helper called by the trampoline.
void GenerateDeoptTrampolineBlocks(
    Function* lir_func,
    bool generator_mode,
    void* deopt_and_resume_in_interpreter);

// Build post-regalloc LIR blocks for the failed deferred compilation
// trampoline.  This trampoline is invoked when a lazily-compiled function
// fails to compile: it saves incoming argument registers, calls
// rt::failedDeferredCompileShim with a pointer to the saved args, tears
// down the frame, and returns.
//
// |failed_deferred_compile_shim| is the function pointer to
// rt::failedDeferredCompileShim.
void GenerateFailedDeferredCompileBlocks(
    Function* lir_func,
    void* failed_deferred_compile_shim);

// Build post-regalloc LIR blocks for per-function deoptimization exits.
// Scans |lir_func| for kGuard and kDeoptPatchpoint instructions, creates
// one cold stage 1 block per deopt point and one shared cold stage 2 block.
//
// Stage 1 (per guard): pushes/stores the deopt metadata index, then calls
// the stage 2 block.  On x86, `call` pushes the return address; on aarch64,
// `bl` captures it in LR.
//
// Stage 2 (per function): saves the deopt scratch register, frame pointer,
// CodeRuntime address, and epilogue address; then jumps to the global deopt
// trampoline.
//
// The created blocks are appended to |lir_func|'s block list (at the end,
// after the sorted main blocks).  The deopt_meta_id → stage 1 block mapping
// is stored in |env->deopt_exit_blocks| so that TranslateGuard can branch
// directly to the block's label.
void GenerateDeoptExitBlocks(Function* lir_func, jit::codegen::Environ* env);

} // namespace cinderx::jit::lir
