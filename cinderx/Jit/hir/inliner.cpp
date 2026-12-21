// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/hir/inliner.h"

#include "internal/pycore_code.h"

#include "cinderx/Common/code.h"
#include "cinderx/Common/extra-py-flags.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/hir/builder.h"
#include "cinderx/Jit/hir/clean_cfg.h"
#include "cinderx/Jit/hir/copy_propagation.h"
#include "cinderx/Jit/hir/frame_mode.h"
#include "cinderx/Jit/hir/instr_effects.h"
#include "cinderx/Jit/hir/preload.h"
#include "cinderx/Jit/jit_rt.h"
#include "cinderx/Jit/profile.h"
#include "cinderx/Jit/threaded_compile.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cinderx::jit::hir {

#define LOG_INLINER(...) JIT_LOGIF(getConfig().log.debug_inliner, __VA_ARGS__)

namespace {

struct AbstractCall {
  AbstractCall(
      BorrowedRef<PyFunctionObject> func,
      size_t nargs,
      DeoptBase* instr,
      Register* target = nullptr)
      : func{func}, nargs{nargs}, instr{instr}, target{target} {}

  Register* arg(std::size_t i) const {
    if (instr->isInvokeStaticFunction()) {
      auto f = static_cast<InvokeStaticFunction*>(instr);
      return f->arg(i + 1);
    }
    if (instr->isVectorCall()) {
      auto f = static_cast<VectorCall*>(instr);
      return f->arg(i);
    }
    if (instr->isCallMethod()) {
      auto f = static_cast<CallMethod*>(instr);
      return f->arg(i);
    }
    JIT_THROW("Unsupported call type {}", instr->opname());
  }

  BorrowedRef<PyFunctionObject> func;
  // Number of call operands excluding the callee itself. For KwArgs calls
  // this includes the keyword values plus the trailing kwnames tuple.
  size_t nargs{0};
  DeoptBase* instr{nullptr};
  Register* target{nullptr};
  // Score for ranking callsites as inlining candidates.  Lower is better.
  size_t score{0};
  // Discover order, used to break ranking ties in a stable manner.
  uint64_t seq{0};
  // Stable callee metadata, populated before this call enters the queue.
  Preloader* preloader{nullptr};
};

// Whether a call passes keyword arguments (kwnames tuple as last operand).
// Static calls never carry kwargs.
bool callHasKwArgs(const AbstractCall& call_instr) {
  const DeoptBase* instr = call_instr.instr;
  CallFlags flags = CallFlags::None;
  if (instr->isVectorCall()) {
    flags = instr->as<VectorCall>().flags();
  } else if (instr->isCallMethod()) {
    flags = instr->as<CallMethod>().flags();
  }
  return flags & CallFlags::KwArgs;
}

bool unicodeNameEquals(PyObject* a, PyObject* b) {
  if (a == b) {
    return true;
  }
  if (!PyUnicode_Check(a) || !PyUnicode_Check(b)) {
    return false;
  }
  return PyUnicode_Compare(a, b) == 0;
}

// Call operands resolved onto callee parameters. param_regs holds the
// register for each positional (co_argcount entries) then kwonly
// (co_kwonlyargcount entries) parameter, or nullptr when the call provides
// no value for it.
struct MappedCallArgs {
  // Number of positional values (excluding kwnames).
  size_t num_pos = 0;
  // Number of keyword values.
  size_t num_kw = 0;
  std::vector<Register*> param_regs;
  // Keywords naming no parameter, in call order, for a **kwargs callee:
  // (name, value register) pairs to store into the kwargs dict.
  std::vector<std::pair<BorrowedRef<PyObject>, Register*>> excess_kwargs;
};

// Map a call's operands onto the callee's parameters. Returns nullopt when
// the call cannot be mapped (kwnames not constant, unknown or duplicate
// keywords, keyword for a positional-only parameter, ...).
std::optional<MappedCallArgs> mapCallArgs(
    BorrowedRef<PyCodeObject> code,
    const AbstractCall& call_instr) {
  MappedCallArgs result;
  const size_t co_argcount = static_cast<size_t>(code->co_argcount);
  const size_t co_kwonly = static_cast<size_t>(code->co_kwonlyargcount);
  result.param_regs.assign(co_argcount + co_kwonly, nullptr);
  if (!callHasKwArgs(call_instr)) {
    result.num_pos = call_instr.nargs;
    for (size_t i = 0; i < co_argcount && i < call_instr.nargs; ++i) {
      result.param_regs[i] = call_instr.arg(i);
    }
    return result;
  }
  if (call_instr.nargs < 1) {
    return std::nullopt;
  }
  // The last operand is the kwnames tuple; it must be a compile-time
  // constant for us to map keywords to parameters.
  Register* kwnames_reg = call_instr.arg(call_instr.nargs - 1);
  const Type kwnames_type = kwnames_reg->type();
  if (!kwnames_type.hasObjectSpec()) {
    LOG_INLINER("Can't inline call with non-constant kwnames");
    return std::nullopt;
  }
  BorrowedRef<PyObject> kwnames{kwnames_type.objectSpec()};
  if (!PyTuple_Check(kwnames)) {
    return std::nullopt;
  }
  const size_t num_kw = static_cast<size_t>(PyTuple_GET_SIZE(kwnames));
  if (call_instr.nargs < num_kw + 1) {
    return std::nullopt;
  }
  result.num_kw = num_kw;
  result.num_pos = call_instr.nargs - 1 - num_kw;
  const size_t num_pos = result.num_pos;
  for (size_t i = 0; i < num_pos && i < co_argcount; ++i) {
    result.param_regs[i] = call_instr.arg(i);
  }
  const size_t posonly = static_cast<size_t>(code->co_posonlyargcount);
  if (co_argcount + co_kwonly > static_cast<size_t>(code->co_nlocalsplus)) {
    return std::nullopt;
  }
  const bool has_varkw = code->co_flags & CO_VARKEYWORDS;
  for (size_t j = 0; j < num_kw; ++j) {
    BorrowedRef<PyObject> name{PyTuple_GET_ITEM(kwnames.get(), j)};
    if (!PyUnicode_Check(name)) {
      return std::nullopt;
    }
    // A keyword naming a positional-only parameter raises TypeError or passes
    // it to **kwargs if that's available and the argument is positionally
    // provided. Just don't inline. The second case is super weird so just don't
    // bother inlining.
    for (size_t idx = 0; idx < posonly; ++idx) {
      BorrowedRef<PyObject> param_name{getVarname(code, static_cast<int>(idx))};
      if (unicodeNameEquals(name, param_name)) {
        LOG_INLINER("Can't inline call with positional-only keyword argument");
        return std::nullopt;
      }
    }
    bool matched = false;
    // Positional-only parameters (before posonly) cannot be filled by
    // keyword; anything else unfilled may be.
    for (size_t idx = posonly; idx < co_argcount + co_kwonly; ++idx) {
      BorrowedRef<PyObject> param_name{getVarname(code, static_cast<int>(idx))};
      if (!unicodeNameEquals(name, param_name)) {
        continue;
      }
      if (result.param_regs[idx] != nullptr) {
        LOG_INLINER("Can't inline call passing a duplicate argument");
        return std::nullopt;
      }
      result.param_regs[idx] = call_instr.arg(num_pos + j);
      matched = true;
      break;
    }
    if (!matched) {
      if (!has_varkw) {
        LOG_INLINER("Can't inline call with unknown keyword argument");
        return std::nullopt;
      }
      result.excess_kwargs.emplace_back(name, call_instr.arg(num_pos + j));
    }
  }
  return result;
}

void logInlineFailure(
    Function& caller,
    const std::string& callee_name,
    InlineFailureType failure_type) {
  Function::InlineFailureStats& inline_failure_stats =
      caller.inline_function_stats.failure_stats;
  inline_failure_stats[failure_type].insert(callee_name);
  LOG_INLINER(
      "Can't inline {} into {} because {}",
      callee_name,
      caller.fullname,
      getInlineFailureMessage(failure_type));
}

void logInlineFailure(
    Function& caller,
    const std::string& callee_name,
    InlineFailureType failure_type,
    const char* tp_name) {
  Function::InlineFailureStats& inline_failure_stats =
      caller.inline_function_stats.failure_stats;
  inline_failure_stats[failure_type].insert(callee_name);
  LOG_INLINER(
      "Can't inline {} into {} because {} but a {:.200s}",
      callee_name,
      caller.fullname,
      getInlineFailureMessage(failure_type),
      tp_name);
}

// Assigns a cost to every function, to be used when determining whether it
// makes sense to inline or not.
size_t codeCost(BorrowedRef<PyCodeObject> code) {
  // Use the number of opcodes as the cost.  Not the best metric but it's
  // something to start with.
  BytecodeInstructionBlock instructions{code};
  return std::distance(instructions.begin(), instructions.end());
}

// Most of these checks are only temporary and do not in perpetuity prohibit
// inlining.
// Validate a call for inlining. On success returns the argument mapping
// computed by mapCallArgs() so inlineFunctionCall() can reuse it without
// re-reading caller registers (whose types inlineHIR() may invalidate
// while splicing in the callee). On failure returns nullopt.
std::optional<MappedCallArgs> canInline(
    Function& caller,
    const AbstractCall& call_instr,
    const Preloader& preloader) {
  BorrowedRef<PyFunctionObject> callee = call_instr.func;
  const std::string& callee_name = preloader.fullname();

  BorrowedRef<> globals = preloader.globals();
  if (!PyDict_Check(globals)) {
    logInlineFailure(
        caller,
        callee_name,
        InlineFailureType::kGlobalsNotDict,
        Py_TYPE(globals)->tp_name);
    return std::nullopt;
  }

  BorrowedRef<> builtins = preloader.builtins();
  if (!PyDict_CheckExact(builtins)) {
    logInlineFailure(
        caller,
        callee_name,
        InlineFailureType::kBuiltinsNotDict,
        Py_TYPE(builtins)->tp_name);
    return std::nullopt;
  }

  auto fail =
      [&](InlineFailureType failure_type) -> std::optional<MappedCallArgs> {
    logInlineFailure(caller, callee_name, failure_type);
    return std::nullopt;
  };

  if (call_instr.instr->isVectorCall() &&
      (preloader.code()->co_flags & CI_CO_STATICALLY_COMPILED) &&
      (preloader.returnType() <= TPrimitive || preloader.hasPrimitiveArgs())) {
    // TASK(T122371281) remove this constraint
    logInlineFailure(
        caller, callee_name, InlineFailureType::kIsVectorCallWithPrimitives);
    return std::nullopt;
  }

  // kwdefaults are only read when a kwonly parameter lacks a value; with a
  // fully-provided kwargs call (see below) they are never consulted.
  const bool call_has_kwargs = callHasKwArgs(call_instr);
  if (callee->func_kwdefaults != nullptr && !call_has_kwargs) {
    return fail(InlineFailureType::kHasKwdefaults);
  }

  BorrowedRef<PyCodeObject> code{preloader.code()};
  JIT_CHECK(PyCode_Check(code), "Expected PyCodeObject");

  JIT_DCHECK(code->co_argcount >= 0, "argcount must be positive");
  JIT_DCHECK(code->co_kwonlyargcount >= 0, "kwonlyargcount must be positive");
  if (code->co_kwonlyargcount > 0 && !call_has_kwargs) {
    return fail(InlineFailureType::kHasKwOnlyArgs);
  }
  // Map call operands onto callee parameters. A callee with *args accepts
  // surplus positional arguments, which are collected into the varargs
  // tuple when rewriting LoadArg below; a callee with **kwargs accepts
  // keywords naming no parameter, which are collected into the kwargs dict.
  auto mapping = mapCallArgs(code, call_instr);
  if (!mapping) {
    return fail(InlineFailureType::kCalledWithMismatchedArgs);
  }
  const bool has_varargs = code->co_flags & CO_VARARGS;
  const size_t co_argcount = static_cast<size_t>(code->co_argcount);
  if (mapping->num_pos > co_argcount && !has_varargs) {
    return fail(InlineFailureType::kCalledWithMismatchedArgs);
  }
  if (mapping->num_kw) {
    // Only support kwargs calls when every argument is provided; defaults
    // are never consulted.
    for (Register* reg : mapping->param_regs) {
      if (reg == nullptr) {
        return fail(InlineFailureType::kCalledWithMismatchedArgs);
      }
    }
  } else {
    // Grab default positional arguments, mirroring resolveArgs in
    // simplify.cpp. func_defaults comes from the callee's preloader
    // (captured with the GIL held and kept alive); reading it off the
    // function here would race with concurrent reassignment on a
    // background compile without the GIL.
    const size_t num_defaults = preloader.funcDefaults() == nullptr
        ? 0
        : static_cast<size_t>(PyTuple_GET_SIZE(preloader.funcDefaults()));
    if (mapping->num_pos + num_defaults < co_argcount) {
      // Function was called with too few arguments.
      return fail(InlineFailureType::kCalledWithMismatchedArgs);
    }
  }
  if (code->co_flags & kCoFlagsAnyGenerator) {
    return fail(InlineFailureType::kIsGenerator);
  }

  // This requires access to the frame so we can't inline it.
  for (auto& bci : BytecodeInstructionBlock{code}) {
    if (bci.opcode() == EAGER_IMPORT_NAME) {
      return fail(InlineFailureType::kHasEagerImportName);
    }
  }

  return mapping;
}

bool ensurePreloader(Function& irfunc, AbstractCall& call) {
  Preloader* preloader = preloaderManager().find(call.func);
  if (!preloader) {
    if constexpr (kPreforkModel) {
      return false;
    }
    ThreadedCompileGILHolder gil;
    try {
      preloader = preloaderManager().add(
          PreloadUnit{call.func}, makeFrameReifier(call.func->func_code));
    } catch (const std::exception& exn) {
      LOG_INLINER(
          "Failed to preload a call in {}: {}",
          funcFullname(call.func),
          exn.what());
    }
    if (preloader == nullptr) {
      PyErr_Clear();
      logInlineFailure(
          irfunc, funcFullname(call.func), InlineFailureType::kNeedsPreload);
      return false;
    }
  }

  call.preloader = preloader;
  return true;
}

Register* populateVarArgs(
    Function& caller,
    const AbstractCall& call_instr,
    FrameState& pre_call_state,
    size_t num_pos) {
  // When defaults fill missing positionals there are no surplus
  // arguments; the tuple is empty.
  BorrowedRef<PyCodeObject> code{call_instr.preloader->code()};
  const size_t co_argcount = code->co_argcount;
  // Positional values beyond co_argcount are surplus; when defaults fill
  // missing positionals there are none and the tuple is empty.
  const size_t num_extra = num_pos < co_argcount ? 0 : num_pos - co_argcount;
  auto varargs_reg = caller.env.allocateRegister();
  if (num_extra == 0) {
    auto make_tuple =
        LoadConst::create(varargs_reg, Type::fromObject(PyTuple_New(0)));
    make_tuple->insertBefore(*call_instr.instr);
    return varargs_reg;
  }

  varargs_reg->setType(TMortalTupleExact);
  // Binding errors raise as if from the call, so use the call's FrameState.
  auto make_tuple = MakeTuple::create(
      varargs_reg, num_extra, *call_instr.instr->frameState());
  make_tuple->insertBefore(*call_instr.instr);

  auto fill = InitTupleElements::create(num_extra + 1);
  fill->setOperand(0, varargs_reg);
  for (size_t i = 0; i < num_extra; ++i) {
    fill->setOperand(i + 1, call_instr.arg(co_argcount + i));
  }
  fill->insertBefore(*call_instr.instr);

  // MakeTuple/InitTupleElements are not replayable, so they hide any
  // earlier snapshot from later guards in this block (bindGuards binds
  // each guard to its dominating same-block snapshot). Restore coverage
  // with a fresh snapshot, as the builder does before deopting
  // instructions.
  auto post_snapshot = Snapshot::create(pre_call_state);
  post_snapshot->insertBefore(*call_instr.instr);
  return varargs_reg;
}

void emitDefaultsGuard(
    Function& caller,
    const AbstractCall& call_instr,
    FrameState& pre_call_state,
    BorrowedRef<PyTupleObject> defaults) {
  auto snapshot = Snapshot::create(pre_call_state);
  snapshot->insertBefore(*call_instr.instr);
  Register* func_reg;
  if (call_instr.target != nullptr) {
    func_reg = call_instr.target;
  } else {
    func_reg = caller.env.allocateRegister();
    auto func_type = Type::fromObject(caller.env.addReference(call_instr.func));
    func_reg->setType(func_type);
    auto func_const = LoadConst::create(func_reg, func_type);
    func_const->insertBefore(*call_instr.instr);
  }
  Register* defaults_obj = caller.env.allocateRegister();
  JIT_THROW_IF(defaults == nullptr, "should have defaults for unused args");
  auto load_defaults = LoadField::create(
      defaults_obj,
      func_reg,
      "func_defaults",
      offsetof(PyFunctionObject, func_defaults),
      TTuple);
  caller.env.addReference(defaults);
  load_defaults->insertBefore(*call_instr.instr);
  Register* guarded = caller.env.allocateRegister();
  auto guard = GuardIs::create(guarded, defaults, defaults_obj);
  guard->setFrameState(pre_call_state);
  guard->insertBefore(*call_instr.instr);
}

std::vector<Register*> resolveArgs(
    Function& caller,
    const AbstractCall& call_instr,
    FrameState& pre_call_state,
    size_t co_argcount,
    const MappedCallArgs& mapping,
    BorrowedRef<PyTupleObject> defaults) {
  // Fix up argument mismatches at the call site, before splicing in the
  // callee. Missing positional arguments are filled from the callee's
  // func_defaults, guarded so that reassigning __defaults__ deopts,
  // mirroring resolveArgs in simplify.cpp; surplus arguments to a *args
  // callee are packed into the varargs tuple. This lives here (rather than
  // in Simplify) so that calls inside freshly inlined bodies, which haven't
  // been simplified yet, can still be inlined. It must stay at the call
  // site (rather than moving into the callee entry block) so that the
  // deopting instructions' FrameState depth matches their inline depth.

  // canInline() validated the mapping above; reuse it here to materialize
  // the fixup. Provided parameters (positional or keyword) map to call
  // operands; other positional parameters are filled from func_defaults
  // (only possible without kwargs, which require every argument to be
  // provided).
  const size_t num_defaults =
      defaults == nullptr ? 0 : static_cast<size_t>(PyTuple_GET_SIZE(defaults));
  // Leading defaults beyond co_argcount are ignored by CPython; the rest
  // right-align against the positional parameters.
  const size_t num_non_defaults =
      num_defaults > co_argcount ? 0 : co_argcount - num_defaults;
  const size_t default_offset =
      num_defaults > co_argcount ? num_defaults - co_argcount : 0;

  // Resolved register for each positional then kwonly parameter: the call
  // operand when provided, otherwise a constant materialized below.
  std::vector<Register*> param_regs = mapping.param_regs;
  bool defaults_guard_emitted = false;
  for (size_t i = 0; i < co_argcount; ++i) {
    if (param_regs.at(i) != nullptr) {
      continue;
    }
    if (!defaults_guard_emitted) {
      // First missing argument: guard that func_defaults is unchanged.
      // The snapshot gives bindGuards a same-block FrameState for the
      // guard; on failure we deopt to the caller at the call site.
      emitDefaultsGuard(caller, call_instr, pre_call_state, defaults);
    }
    const size_t default_idx = i - num_non_defaults + default_offset;
    JIT_THROW_IF(
        default_idx >= PyTuple_GET_SIZE(defaults), "out of range defaults");
    auto def = PyTuple_GET_ITEM(defaults, default_idx);
    JIT_THROW_IF(def == nullptr, "expected non-null default");
    auto type = Type::fromObject(caller.env.addReference(def));
    Register* def_reg = caller.env.allocateRegister();
    def_reg->setType(type);
    auto load_const = LoadConst::create(def_reg, type);
    load_const->insertBefore(*call_instr.instr);
    param_regs[i] = def_reg;
  }
  return param_regs;
}

// The interpreter state just before the call: the snapshot dominating it, if
// only replayable instructions are in between (as in bindGuards()). It can't be
// rebuilt from the call's operands: a 3.14 VectorCall drops the null self slot,
// and Simplify may rewrite the call.
std::optional<FrameState> preCallState(const AbstractCall& call_instr) {
  const FrameState* call_state = call_instr.instr->frameState();
  BasicBlock* block = call_instr.instr->block();
  auto it = block->iterator_to(*call_instr.instr);
  while (it != block->begin()) {
    --it;
    if (it->isSnapshot()) {
      const FrameState* fs = static_cast<Snapshot&>(*it).frameState();
      if (fs != nullptr && fs->code == call_state->code &&
          fs->parent == call_state->parent) {
        return *fs;
      }
      break;
    }
    if (!it->isReplayable()) {
      break;
    }
  }
  return std::nullopt;
}

// Fold the callee's own last compilation into the profile driving this one.
//
// The profile only carries entries for code the previous generation compiled,
// so a callee being inlined for the first time has none and its inline caches
// would be rebuilt unguarded.  The callee's own compile did observe them.
void mergeCalleeProfile(Profile& profile, const Preloader& preloader) {
  ThreadedCompileGILHolder gil;
  Context* ctx = getContext();
  if (ctx == nullptr) {
    return;
  }
  BorrowedRef<CompiledFunction> compiled = ctx->lookupCode(
      preloader.code(), preloader.builtins(), preloader.globals());
  if (compiled == nullptr || compiled->data() == nullptr ||
      compiled->data()->profile_collector == nullptr) {
    return;
  }
  profile.merge(compiled->snapshotProfile());
}

// Delete the blocks a failed inlineHIR() appended to the caller's CFG. They
// aren't linked into the caller yet, and their FrameStates point at a caller
// FrameState that is about to be freed.
void removeBlocksAfter(CFG& cfg, BasicBlock* last) {
  while (!cfg.blocks.isEmpty() && &cfg.blocks.back() != last) {
    BasicBlock* block = &cfg.blocks.extractBack();
    for (auto it = block->inEdges().begin(); it != block->inEdges().end();) {
      auto edge = *it;
      ++it;
      const_cast<Edge*>(edge)->setTo(nullptr);
    }
    delete block;
  }
}

// Attempt to inline a single call.  On success returns the spliced-in callee
// region and its snapshotted metadata so the caller can re-scan it for nested
// calls. On failure returns nullopt (the reason is logged into the caller's
// stats).
std::optional<InlineResult> inlineFunctionCall(
    Function& caller,
    const AbstractCall& call_instr,
    const Profile* profile) {
  JIT_THROW_IF(call_instr.preloader == nullptr, "called without preloader");
  Preloader& preloader = *call_instr.preloader;
  auto caller_frame_state =
      std::make_unique<FrameState>(*call_instr.instr->frameState());

  BorrowedRef<PyFunctionObject> callee = call_instr.func;

  // We are only able to inline functions that were already preloaded, since we
  // can't safely preload anything mid-compile (preloading can execute arbitrary
  // Python code and raise Python exceptions). Currently this means that in
  // single-function-compile mode we are limited to inlining functions loaded as
  // globals, or statically invoked. See `preloadFuncAndDeps` for what
  // dependencies we will preload. In batch-compile mode we can inline anything
  // that is part of the batch.
  auto mapping = canInline(caller, call_instr, preloader);
  if (!mapping) {
    return std::nullopt;
  }
  std::optional<FrameState> pre_call_state_opt = preCallState(call_instr);
  if (!pre_call_state_opt) {
    LOG_INLINER(
        "Can't inline {} into {}: no snapshot before the call",
        preloader.fullname(),
        caller.fullname);
    return std::nullopt;
  }

  HIRBuilder hir_builder(preloader, 0, profile);

  BasicBlock* last_block =
      caller.cfg.blocks.isEmpty() ? nullptr : &caller.cfg.blocks.back();
  InlineResult result;
  try {
    result = hir_builder.inlineHIR(&caller, caller_frame_state.get(), callee);
  } catch (const std::exception& exn) {
    removeBlocksAfter(caller.cfg, last_block);
    reflowTypes(caller);
    // Compiling the caller continues, so don't leave a Python error set.
    clearPythonException();
    LOG_INLINER(
        "Tried to inline {} into {}, but failed with {}",
        preloader.fullname(),
        caller.fullname,
        exn.what());
    return std::nullopt;
  }

  // Keep the callee and transitively its code object, which a
  // PyFunctionObject owns strongly alive
  caller.env.addReference(call_instr.func);

  // This logging is parsed by jitlist_bisect.py to find inlined functions.
  JIT_LOGIF(
      getConfig().log.debug_inliner || getConfig().log.debug,
      "Inlining function {} into {}",
      preloader.fullname(),
      caller.fullname);

  BorrowedRef<PyCodeObject> callee_code = preloader.code();

  const bool has_varargs = callee_code->co_flags & CO_VARARGS;
  const bool has_varkw = callee_code->co_flags & CO_VARKEYWORDS;
  const bool has_freevars = numFreevars(callee_code.get()) > 0;
  const size_t co_argcount = static_cast<size_t>(callee_code->co_argcount);
  const size_t co_kwonly = static_cast<size_t>(callee_code->co_kwonlyargcount);
  const size_t starargs_idx = co_argcount + co_kwonly;
  const size_t varkw_idx = starargs_idx + (has_varargs ? 1 : 0);

  // FrameState for the fixups below; deopting with it re-executes the call.
  FrameState& pre_call_state = *pre_call_state_opt;

  // In PEP 523-only mode the call site is split (below) and the fixup
  // instructions emitted next, which all insert themselves before the call,
  // move with the inlined path. Remember the instruction preceding them so
  // the range can be found again after they are emitted.
  const bool guarded_inline = getConfig().pep523_only;
  BasicBlock* head_block = call_instr.instr->block();
  Instr* fixup_before = nullptr;
  if (guarded_inline) {
    auto call_it = head_block->iterator_to(*call_instr.instr);
    if (call_it != head_block->begin()) {
      --call_it;
      fixup_before = &*call_it;
    }
  }

  if (has_freevars && call_instr.target != nullptr) {
    // The inlined body reads cells from the baked-in callee object. A
    // dynamic target may be rebound to a different closure sharing the
    // code (with different cells), so guard function identity; on failure
    // we deopt to the caller at the call site. Static calls need no guard:
    // their callee cannot change.
    auto snapshot = Snapshot::create(pre_call_state);
    snapshot->insertBefore(*call_instr.instr);
    Register* guarded = caller.env.allocateRegister();
    auto guard = GuardIs::create(guarded, call_instr.func, call_instr.target);
    guard->setFrameState(pre_call_state);
    guard->insertBefore(*call_instr.instr);
  }

  // canInline() validated the mapping above; resolveArgs() materializes the
  // fixup from it (provided parameters map to call operands, the rest are
  // filled from func_defaults).
  auto resolved_args = resolveArgs(
      caller,
      call_instr,
      pre_call_state,
      co_argcount,
      *mapping,
      preloader.funcDefaults());

  const size_t num_pos = mapping->num_pos;

  // Register holding the packed varargs tuple, if the callee takes *args.
  Register* varargs_reg = nullptr;
  if (has_varargs) {
    varargs_reg = populateVarArgs(caller, call_instr, pre_call_state, num_pos);
  }
  // Register holding the **kwargs dict, if the callee takes them. Excess
  // keywords (those naming no parameter, collected by mapCallArgs) are
  // stored into it; with none it stays empty.
  Register* varkw_reg = nullptr;
  if (has_varkw) {
    const auto& excess = mapping->excess_kwargs;
    varkw_reg = caller.env.allocateRegister();
    varkw_reg->setType(TMortalDictExact);
    // As for the varargs tuple, errors raise from the call's FrameState.
    const FrameState& call_state = *call_instr.instr->frameState();
    auto make_dict = MakeDict::create(varkw_reg, excess.size(), call_state);
    make_dict->insertBefore(*call_instr.instr);
    for (const auto& [key, value_reg] : excess) {
      auto key_type = Type::fromObject(caller.env.addReference(key.get()));
      Register* key_reg = caller.env.allocateRegister();
      key_reg->setType(key_type);
      auto key_const = LoadConst::create(key_reg, key_type);
      key_const->insertBefore(*call_instr.instr);
      Register* set_reg = caller.env.allocateRegister();
      set_reg->setType(TCInt32);
      auto set_item =
          SetDictItem::create(set_reg, varkw_reg, key_reg, value_reg);
      set_item->setFrameState(call_state);
      set_item->insertBefore(*call_instr.instr);
    }
    // MakeDict/SetDictItem are not replayable either; restore snapshot
    // coverage for later guards as above.
    auto post_snapshot = Snapshot::create(pre_call_state);
    post_snapshot->insertBefore(*call_instr.instr);
  }

  BasicBlock* tail = caller.cfg.splitAfter(*call_instr.instr);
  auto begin_inlined_function = BeginInlinedFunction::create(
      callee,
      preloader.code(),
      preloader.builtins(),
      preloader.globals(),
      std::move(caller_frame_state),
      preloader.fullname(),
      preloader.reifier());
  begin_inlined_function->setExecutableImmortal(
      preloader.executableIsImmortal());
  auto callee_branch = Branch::create(result.entry);

  // Guard against __code__ being swapped out after the function was inlined.
  // Only dynamic calls need it: a static call's callee cannot change.
  DeoptPatchpoint* patchpoint = nullptr;
  if (call_instr.target != nullptr) {
    caller.env.addReference(callee_code);
    auto patcher =
        caller.allocateCodePatcher<FuncCodeDeoptPatcher>(callee, callee_code);
    patchpoint = DeoptPatchpoint::create(patcher);
    patchpoint->setFrameState(pre_call_state);
    patchpoint->setGuiltyReg(call_instr.target);
    patchpoint->setDescr(DeoptDescr::kFuncCodeSwap);
  }

  // Blocks and values used only by the guarded form below. end_block is the
  // block holding EndInlinedFunction; rest_block holds the caller's code
  // after the inlined region.
  BasicBlock* slow_block = nullptr;
  BasicBlock* inline_block = nullptr;
  BasicBlock* end_block = tail;
  BasicBlock* rest_block = nullptr;
  Register* call_output = call_instr.instr->output();

  if (guarded_inline) {
    // Split the call site so a hooked frame evaluator still observes the
    // callee: when the installed frame evaluator differs from the
    // unhooked value, execute the original call; otherwise run the
    // inlined body. The original call's result and the inlined body's
    // result are merged by a Phi in rest_block (below).
    slow_block = caller.cfg.allocateBlock();
    inline_block = caller.cfg.allocateBlock();

    // Move the fixup instructions emitted above (they inserted themselves
    // before the call) into the inlined path; they prepare the callee's
    // arguments and must not run on the slow path. The call operands
    // themselves were computed before the fixups and stay in the head block,
    // where both paths can use them.
    std::vector<Instr*> fixups;
    auto fixup_it = fixup_before == nullptr
        ? head_block->begin()
        : std::next(head_block->iterator_to(*fixup_before));
    for (; fixup_it != head_block->end(); ++fixup_it) {
      if (&*fixup_it == call_instr.instr) {
        break;
      }
      fixups.push_back(&*fixup_it);
    }
    for (Instr* fixup : fixups) {
      fixup->unlink();
      inline_block->append(fixup);
    }

    // The original call becomes the slow path. It keeps its output register;
    // the Phi below maps it to the merged result. Give it a dominating
    // snapshot: later passes may emit guards next to the call (for
    // example Simplify materializing defaults), and bindGuards requires
    // every guard's dominating snapshot to be in the same block.
    call_instr.instr->unlink();
    slow_block->append(call_instr.instr);
    auto slow_snapshot = Snapshot::create(pre_call_state);
    slow_snapshot->insertBefore(*call_instr.instr);

    // The code-swap patchpoint stays in the head block, where the snapshot
    // dominating the call site lives: bindGuards requires a guard's
    // dominating snapshot to be in the same block, and the inlined block
    // has none before it. It also guards the slow path, deopting to the
    // interpreter to re-execute the call with the swapped code.
    if (patchpoint != nullptr) {
      head_block->append(Snapshot::create(pre_call_state));
      head_block->append(patchpoint);
    }

    Register* eval_frame_reg = caller.env.allocateRegister();
    eval_frame_reg->setType(TCPtr);
    head_block->append(
        LoadInd::create(
            eval_frame_reg, cinderx::jit::rt::evalFrameFuncSlot(), TCPtr));

    Register* unhooked_reg = caller.env.allocateRegister();
    unhooked_reg->setType(TCPtr);
    head_block->append(
        LoadConst::create(
            unhooked_reg,
            Type::fromCPtr(cinderx::jit::rt::unhookedEvalFrameFunc())));

    Register* hooked_reg = caller.env.allocateRegister();
    hooked_reg->setType(TCBool);
    head_block->append(
        PrimitiveCompare::create(
            hooked_reg,
            PrimitiveCompareOp::kNotEqual,
            eval_frame_reg,
            unhooked_reg));
    head_block->append(
        CondBranch::create(hooked_reg, slow_block, inline_block));

    // inline_block may be empty, so these can't inherit the call's bytecode
    // offset from a neighbor.
    begin_inlined_function->setBytecodeOffset(
        call_instr.instr->bytecodeOffset());
    callee_branch->setBytecodeOffset(call_instr.instr->bytecodeOffset());
    inline_block->append(begin_inlined_function);
    inline_block->append(callee_branch);
  } else if (patchpoint != nullptr) {
    call_instr.instr->expandInto(
        {patchpoint, begin_inlined_function, callee_branch});
  } else {
    call_instr.instr->expandInto({begin_inlined_function, callee_branch});
  }

  auto end_inlined_function =
      EndInlinedFunction::create(begin_inlined_function);
  tail->push_front(end_inlined_function);
  if (guarded_inline) {
    // The slow path must not execute EndInlinedFunction, which tears down a
    // frame the inlined path set up. Split the caller's remaining code into
    // rest_block, reached from the slow path directly and from the inlined
    // path through the EndInlinedFunction block.
    rest_block = caller.cfg.splitAfter(*end_inlined_function);
    tail->append(Branch::create(rest_block));
    slow_block->append(Branch::create(rest_block));
  }

  // Transform LoadArg into Assign.  They'll only be in the entry block.
  for (auto it = result.entry->begin(); it != result.entry->end();) {
    auto& instr = *it;
    ++it;

    if (!instr.isLoadArg()) {
      if (instr.isInitFrameCellVars()) {
        auto init_frame = &instr.as<InitFrameCellVars>();
        init_frame->setParent(begin_inlined_function);
      }
      continue;
    }
    auto load_arg = static_cast<LoadArg*>(&instr);
    Register* src;
    if (has_varkw && load_arg->argIdx() == varkw_idx) {
      src = varkw_reg;
    } else if (has_varargs && load_arg->argIdx() == starargs_idx) {
      src = varargs_reg;
    } else {
      src = resolved_args.at(load_arg->argIdx());
    }
    auto assign = Assign::create(instr.output(), src);
    instr.replaceWith(*assign);
    delete &instr;
  }

  // Transform Return into Assign+Branch.  The HIRBuilder guarantees that the
  // callee's exit block always has a Return, even if it is unreachable.
  auto return_instr = result.exit->getTerminator();
  JIT_CHECK(
      return_instr->isReturn(),
      "terminator from inlined function should be Return");
  if (guarded_inline) {
    // The inlined body's result goes into a fresh register; the Phi in
    // rest_block merges it with the original call's result, and every use
    // of the call's result below is rewritten to the merged value.
    Register* inline_result = caller.env.allocateRegister();
    inline_result->setType(return_instr->getOperand(0)->type());
    auto assign = Assign::create(inline_result, return_instr->getOperand(0));
    auto return_branch = Branch::create(end_block);
    return_instr->expandInto({assign, return_branch});
    delete return_instr;

    Register* merged = caller.env.allocateRegister();
    merged->setType(call_output->type() | inline_result->type());
    auto phi = Phi::create(
        merged,
        std::unordered_map<BasicBlock*, Register*>{
            {end_block, inline_result}, {slow_block, call_output}});
    rest_block->push_front(phi);
    for (auto& block : caller.cfg.blocks) {
      for (auto& instr : block) {
        if (&instr == phi) {
          continue;
        }
        instr.replaceUsesOf(call_output, merged);
      }
    }
  } else {
    auto assign =
        Assign::create(call_instr.instr->output(), return_instr->getOperand(0));
    auto return_branch = Branch::create(tail);
    return_instr->expandInto({assign, return_branch});
    delete return_instr;

    delete call_instr.instr;
  }
  caller.inline_function_stats.num_inlined_functions++;
  return result;
}

// Validate a dynamic call's function target and, if it names a concrete
// function we can inline, append it as a candidate.  `target` is the register
// holding the callee, `nargs` the number of call operands excluding the
// callee itself (for KwArgs calls this includes the keyword values plus the
// trailing kwnames tuple; see mapCallArgs()).
void maybeAddDynamicCall(
    Function& irfunc,
    DeoptBase* instr,
    Register* target,
    size_t nargs,
    std::vector<AbstractCall>& calls) {
  const std::string& caller_name = irfunc.fullname;
  if (!target->isA(TFunc)) {
    LOG_INLINER(
        "Can't inline non-function {}:{} into {}",
        *target,
        target->type(),
        caller_name);
    return;
  }
  if (!target->type().hasValueSpec(TFunc)) {
    LOG_INLINER(
        "Can't inline unknown function {}:{} into {}",
        *target,
        target->type(),
        caller_name);
    return;
  }
  // KwArgs calls are supported when every argument is provided; see
  // mapCallArgs(). kwargs mapping is validated in canInline().
  BorrowedRef<PyFunctionObject> callee{target->type().objectSpec()};
  calls.emplace_back(callee, nargs, instr, target);
}

// Scan a single block for calls that the inliner can potentially handle and
// append them to `calls`.  The actual inlinability of a candidate is decided
// later by canInline()/inlineFunctionCall().
void collectCalls(
    Function& irfunc,
    BasicBlock& block,
    std::vector<AbstractCall>& calls) {
  for (auto& instr : block) {
    if (instr.isVectorCall()) {
      auto call = static_cast<VectorCall*>(&instr);
      if (call->flags() & CallFlags::NoInline) {
        continue;
      }
      maybeAddDynamicCall(irfunc, call, call->func(), call->numArgs(), calls);
    } else if (instr.isCallMethod()) {
      // A CallMethod is a plain (inlinable) function call only when its
      // receiver is null; with a real receiver it's a method dispatch we can't
      // turn into a direct call.  Which operand holds the callable vs. the null
      // receiver differs by Python version (mirrors simplifyCallMethod()).  In
      // the pipeline Simplify rewrites these into VectorCalls before the
      // inliner runs, but freshly inlined callee bodies have not been through
      // Simplify yet, so we must recognize the CallMethod form directly to
      // inline transitively.
      auto call = static_cast<CallMethod*>(&instr);
      if (call->flags() & CallFlags::NoInline) {
        continue;
      }
      Register* target = nullptr;
      if constexpr (PY_VERSION_HEX >= 0x030E0000) {
        if (call->self()->type() <= TNullptr) {
          target = call->func();
        }
      } else {
        if (call->func()->type() <= TNullptr) {
          target = call->self();
        }
      }
      if (target != nullptr) {
        maybeAddDynamicCall(irfunc, call, target, call->numArgs(), calls);
      }
    } else if (instr.isInvokeStaticFunction()) {
      auto call = static_cast<InvokeStaticFunction*>(&instr);
      calls.emplace_back(call->func(), call->numArgs() - 1, call);
    }
  }
}

// Report whether `code` already appears among the functions inlined on the path
// to a call site, walking the FrameState parent chain.  The outermost frame
// (parent == nullptr) is the function being compiled, not an inlined frame, so
// it is excluded: this still allows a directly recursive function to be inlined
// once into itself, but prevents that inlined copy (or a mutual recursion
// cycle) from being unrolled again and again.
bool inlineStackContains(
    const FrameState* frame,
    BorrowedRef<PyCodeObject> code) {
  for (; frame != nullptr && frame->parent != nullptr; frame = frame->parent) {
    if (frame->code == code) {
      return true;
    }
  }
  return false;
}

// Collect the blocks that make up a freshly inlined callee, from its entry
// block up to (and including) its single merged return block.  Traversal stops
// at `exit` so we don't walk back out into the caller's code.
std::vector<BasicBlock*> inlinedBlocks(BasicBlock* entry, BasicBlock* exit) {
  std::vector<BasicBlock*> blocks;
  std::unordered_set<BasicBlock*> seen{entry};
  std::deque<BasicBlock*> queue{entry};
  while (!queue.empty()) {
    BasicBlock* block = queue.front();
    queue.pop_front();
    blocks.push_back(block);
    if (block == exit) {
      continue;
    }
    Instr* terminator = block->getTerminator();
    for (std::size_t i = 0, n = terminator->numEdges(); i < n; i++) {
      BasicBlock* succ = block->successor(i);
      if (seen.insert(succ).second) {
        queue.push_back(succ);
      }
    }
  }
  return blocks;
}

// A callee that owns cell or free variables (e.g. the `__class__` cell that
// zero-arg super() forces into the code object) keeps them in its frame's
// localsplus. The cell setup (MakeCell/InitFrameCellVars) is not itself a
// deopting instruction, so such a frame is kept explicitly rather than relying
// on the region scan in optimizeFrame() to catch it.
bool ownsCells(BorrowedRef<PyCodeObject> code) {
  return numCellvars(code) > 0 || numFreevars(code) > 0;
}

// The inlined regions of a function, found by their ends. Inlining a function
// that can't return leaves its EndInlinedFunction in unreachable code that is
// then removed, so such a region has no end and its frame is always set up.
struct InlinedRegions {
  std::vector<EndInlinedFunction*> ends;
  std::unordered_set<const BeginInlinedFunction*> ended;
};

InlinedRegions collectInlinedRegions(Function& irfunc) {
  InlinedRegions regions;
  for (auto& block : irfunc.cfg.blocks) {
    for (auto& instr : block) {
      if (instr.isEndInlinedFunction()) {
        auto end = static_cast<EndInlinedFunction*>(&instr);
        regions.ends.push_back(end);
        regions.ended.insert(end->matchingBegin());
      }
    }
  }
  return regions;
}

// Optimize the frame management. If the function is simple enough we can
// just remove it. If the function can deopt then we will lazily create the
// frame. If we have arbitrary code execution we need to setup the frame,
// unless frames may stay unlinked while other code runs, in which case only
// code that finds its own frame through the thread state needs it.
bool optimizeFrame(
    EndInlinedFunction* end,
    const std::unordered_set<const BeginInlinedFunction*>& ended) {
  BeginInlinedFunction* begin = end->matchingBegin();
  bool unlinked = unlinkedFramesEnabled();
  // When frames may stay unlinked, a lazy frame gets its free variables from
  // metadata when deopt builds it.
  if (!unlinked && ownsCells(begin->code())) {
    return false;
  }
  BasicBlock* begin_block = begin->block();
  BasicBlock* end_block = end->block();
  std::vector<Instr*> to_delete{begin, end};
  // Instructions that fill in the free variables of this function's frame,
  // removed when the frame goes lazy or away.
  std::vector<Instr*> cell_inits;
  bool has_deopt = false;
  bool saw_periodic_tasks = false;
  bool runs_outside_code = false;
  bool needs_linked_frame = false;
  std::vector<FrameState*> states;
  // Scan the whole inlined region, not just a single block: the callee's
  // entry eval-breaker check lives in its own block, so same-block scanning
  // alone almost never fires.
  for (BasicBlock* block : inlinedBlocks(begin_block, end_block)) {
    auto it = block->begin();
    if (block == begin_block) {
      it = block->iterator_to(*begin);
      it++;
    }
    for (auto end_it = block->end(); it != end_it; it++) {
      Instr* instr = &*it;
      if (instr == end) {
        break;
      }
      // A nested frame that is kept links to this one, so keep this one too.
      if (instr->isBeginInlinedFunction()) {
        auto nested = static_cast<BeginInlinedFunction*>(instr);
        if ((!unlinked && ownsCells(nested->code())) ||
            !ended.contains(nested)) {
          return false;
        }
      }
      // Snapshots reference the FrameState owned by BeginInlinedFunction and,
      // if not removed, will contain bad pointers.
      if (instr->isSnapshot()) {
        to_delete.push_back(instr);
        states.push_back(static_cast<Snapshot*>(instr)->frameState());
        continue;
      }
      // The callee's entry eval-breaker check is redundant once inlined: the
      // caller performs its own periodic checks. Allow (and remove, on
      // elimination) the first one; a second periodic check (e.g. from a loop
      // in the callee body) needs the inline frames to exist like any other
      // deopting instruction.
      if (instr->isRunPeriodicTasks()) {
        if (saw_periodic_tasks) {
          has_deopt = true;
          states.push_back(instr->asDeoptBase()->frameState());
          continue;
        }
        saw_periodic_tasks = true;
        to_delete.push_back(instr);
        // The entry check is itself deopting, so its state must carry the
        // lazy mark when the region goes lazy (later passes derive new
        // states by copying it). It does not count as a deopt for the
        // eliminate-vs-lazy decision: the caller performs its own periodic
        // checks.
        if (auto db = instr->asDeoptBase()) {
          states.push_back(db->frameState());
        }
        continue;
      }
      if (instr->isInitFrameCellVars() &&
          static_cast<InitFrameCellVars*>(instr)->parent() == begin) {
        cell_inits.push_back(instr);
        continue;
      }
      if (hasArbitraryExecution(*instr)) {
        if (!unlinked) {
          return false;
        }
        runs_outside_code = true;
      }
      if (unlinked && unlinkedInstrBlocker(*instr).has_value()) {
        needs_linked_frame = true;
      }
      // Deopts are okay, we'll just need to lazily materialize the frame
      // if we deopt.
      if (auto db = instr->asDeoptBase()) {
        has_deopt = true;
        states.push_back(db->frameState());
      }
    }
  }
  // Without outside code, nothing can find another frame in place of this
  // one.
  if (runs_outside_code && needs_linked_frame) {
    return false;
  }
  for (Instr* instr : cell_inits) {
    instr->unlink();
    delete instr;
  }
  if (!has_deopt) {
    // Every collected state is owned by a deleted instruction (snapshots own
    // theirs; deopt states can't exist on this path), so no clearing needed.
    for (Instr* instr : to_delete) {
      instr->unlink();
      delete instr;
    }
    return true;
  }
  begin->setLazyFrames(true);
  end->setLazyFrames(true);
  // A state from a nested callee describes the callee's frame. This frame is
  // described by its ancestor at this region's depth, which for a nested
  // callee is the caller state of its BeginInlinedFunction.
  const size_t depth = begin->inlineDepth();
  for (FrameState* fs : states) {
    if (fs == nullptr) {
      continue;
    }
    for (size_t fs_depth = fs->inlineDepth(); fs_depth > depth; fs_depth--) {
      fs = fs->parent;
    }
    fs->lazy_frame = true;
  }
  return true;
}

} // namespace

bool InlineFunctionCalls::run(Function& irfunc) {
  if (irfunc.code == nullptr) {
    // In tests, irfunc may not have bytecode.
    return false;
  }
  if (irfunc.code->co_flags & kCoFlagsAnyGenerator) {
    // TASK(T109706798): Support inlining into generators
    LOG_INLINER(
        "Refusing to inline functions into {}: function is a generator",
        irfunc.fullname);
    return false;
  }

  const size_t cost_limit = getConfig().inliner.cost_limit;
  const size_t depth_limit = getConfig().inliner.depth_limit;
  const size_t cold_threshold = getConfig().inliner.cold_call_threshold;

  const size_t original_cost = codeCost(irfunc.code);
  size_t cost = original_cost;

  // Priority queue of candidate calls, ordered so that smaller callees are
  // inlined first.  Preferring small callees lets us fit more of them under the
  // cost limit, which matters once a large function starts hitting it.  Ties
  // are broken by discovery order to keep inlining stable and source-ordered.
  auto lowerPriority = [](const AbstractCall& a, const AbstractCall& b) {
    if (a.score != b.score) {
      return a.score > b.score;
    }
    return a.seq > b.seq;
  };
  std::priority_queue<
      AbstractCall,
      std::vector<AbstractCall>,
      decltype(lowerPriority)>
      queue{lowerPriority};
  uint64_t seq = 0;

  // Process the calls found in the caller's code and push the ones worth
  // inlining onto the queue.
  auto enqueueCandidates = [&](PyCodeObject* caller_code,
                               const std::string& caller_name,
                               const std::vector<AbstractCall>& candidates) {
    size_t caller_count = codeCallCount(caller_code);
    for (AbstractCall call : candidates) {
      if (!ensurePreloader(irfunc, call)) {
        continue;
      }
      BorrowedRef<PyCodeObject> callee_code = call.preloader->code();

      // Prune out callees that are substantially colder than the caller.  Don't
      // prune anything when a caller hasn't been run yet (e.g. compiled via
      // cinderx.jit.force_compile(), or via a JIT list).
      if (caller_count != 0) {
        size_t callee_count = codeCallCount(callee_code);
        if (callee_count == 0 ||
            caller_count / callee_count >= cold_threshold) {
          LOG_INLINER(
              "Pruning cold call to {} from {}: callee called {} times vs "
              "caller's {}",
              call.preloader->fullname(),
              caller_name,
              callee_count,
              caller_count);
          continue;
        }
      }

      // Rank callees by their size, smaller calls are cheaper to inline.
      call.score = codeCost(callee_code);
      call.seq = seq++;
      queue.push(call);
    }
  };

  // Seed the queue with the top-level function's callsites.  We grow it
  // transitively: whenever we splice in a callee we re-scan its body so that
  // the callee's own calls become candidates too.
  {
    std::vector<AbstractCall> candidates;
    for (auto& block : irfunc.cfg.blocks) {
      collectCalls(irfunc, block, candidates);
    }
    enqueueCandidates(irfunc.code, irfunc.fullname, candidates);
  }

  // Callees mergeCalleeProfile() has already been asked about, so a callee
  // inlined at several call sites costs one GIL acquisition rather than one
  // per site.
  std::unordered_set<BorrowedRef<PyCodeObject>> profiled_callees;

  while (!queue.empty()) {
    AbstractCall call = queue.top();
    queue.pop();

    BorrowedRef<PyCodeObject> call_code = call.preloader->code();
    const FrameState* call_site = call.instr->frameState();
    // Inline depth of the call site.  A top-level call site is at depth 0, so
    // the function we'd inline there lands at depth 1.
    const size_t inline_depth = call_site->inlineDepth();

    // Don't unroll directly or mutually recursive calls.
    if (inlineStackContains(call_site, call_code)) {
      logInlineFailure(
          irfunc, call.preloader->fullname(), InlineFailureType::kIsRecursive);
      continue;
    }

    // Bound how deep transitive inlining can go.
    if (inline_depth >= depth_limit) {
      logInlineFailure(
          irfunc,
          call.preloader->fullname(),
          InlineFailureType::kExceedsDepthLimit);
      continue;
    }

    // Charge the callee's size against the budget.
    size_t new_cost = cost + codeCost(call_code);
    if (new_cost > cost_limit) {
      LOG_INLINER(
          "Inliner reached cost limit of {} when trying to inline {} into {}, "
          "skipping",
          new_cost,
          call.preloader->fullname(),
          irfunc.fullname);
      continue;
    }

    if (profile_ != nullptr && profiled_callees.insert(call_code).second &&
        !profile_->containsCode(call_code)) {
      mergeCalleeProfile(*profile_, *call.preloader);
    }

    std::optional<InlineResult> result =
        inlineFunctionCall(irfunc, call, profile_);
    if (!result.has_value()) {
      // Inlining failed; the reason has been logged.  Don't charge its cost.
      continue;
    }
    cost = new_cost;

    // We need to reflow types after every inline to propagate new type
    // information from the callee.  This also gives the newly inlined call
    // targets the value specs that collectCalls() relies on.
    reflowTypes(irfunc);

    // Re-scan the just-inlined body so calls it makes become candidates too,
    // ranking and pruning them relative to the callee we just inlined.
    std::vector<AbstractCall> nested;
    for (BasicBlock* block : inlinedBlocks(result->entry, result->exit)) {
      collectCalls(irfunc, *block, nested);
    }
    enqueueCandidates(call_code, call.preloader->fullname(), nested);
  }

  // Check if inlining actually happened.
  if (cost == original_cost) {
    return false;
  }

  // Inlining spliced callee sub-CFGs into the caller, changing block structure,
  // so drop any cached dominance before CleanCFG (which consults it).
  irfunc.invalidateDomTree();

  // Inlining a callee with no reachable return leaves unreachable blocks
  // behind.  We can't drop them inside the loop above (that might free call
  // instructions still queued for inlining), so we clean up here once the loop
  // is done.  CleanCFG removes the unreachable blocks; CopyPropagation first
  // collapses the Assigns the inliner introduced.
  CopyPropagation{}.run(irfunc);
  CleanCFG{}.run(irfunc);

  // Decide every inlined region's fate now that all (nested) inlining is done
  // and regions are final. Outermost pairs first so a nested pair's decision
  // wins on its own states. Lazy frames work without lightweight frames too:
  // codegen still skips them entirely and the deopt path materializes the
  // frame from metadata either way.
  InlinedRegions regions = collectInlinedRegions(irfunc);
  std::ranges::sort(regions.ends, {}, &EndInlinedFunction::inlineDepth);
  for (EndInlinedFunction* end : regions.ends) {
    optimizeFrame(end, regions.ended);
  }

  return true;
}

bool BeginInlinedFunctionElimination::run(Function& irfunc) {
  // Second sweep with the same scan: picks up regions that only became
  // eliminable after simplification, and re-checks lazy regions (eliminating
  // any whose deopts all folded away). Regions eliminated by the first sweep
  // are already gone.
  InlinedRegions regions = collectInlinedRegions(irfunc);
  bool changed = false;
  for (EndInlinedFunction* end : regions.ends) {
    changed |= optimizeFrame(end, regions.ended);
  }
  return changed;
}

} // namespace cinderx::jit::hir
