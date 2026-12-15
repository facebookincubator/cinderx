// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/compiler.h"

#include "cinderx/Common/log.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/hir/analysis.h"
#include "cinderx/Jit/hir/builder.h"
#include "cinderx/Jit/hir/call_site_live_values.h"
#include "cinderx/Jit/hir/check_banned_calls.h"
#include "cinderx/Jit/hir/clean_cfg.h"
#include "cinderx/Jit/hir/common_subexpression_elimination.h"
#include "cinderx/Jit/hir/dead_code_elimination.h"
#include "cinderx/Jit/hir/dynamic_comparison_elimination.h"
#include "cinderx/Jit/hir/frame_mode.h"
#include "cinderx/Jit/hir/guard_removal.h"
#include "cinderx/Jit/hir/inliner.h"
#include "cinderx/Jit/hir/insert_update_prev_instr.h"
#include "cinderx/Jit/hir/load_method_elimination.h"
#include "cinderx/Jit/hir/materialize_steals.h"
#include "cinderx/Jit/hir/phi_elimination.h"
#include "cinderx/Jit/hir/printer.h"
#include "cinderx/Jit/hir/refcount_insertion.h"
#include "cinderx/Jit/hir/simplify.h"
#include "cinderx/Jit/hir/sink_primitive_box.h"
#include "cinderx/Jit/hir/ssa.h"
#include "cinderx/Jit/hir/stats.h"
#include "cinderx/Jit/jit_time_log.h"
#include "cinderx/Jit/threaded_compile.h"

#include <chrono>
#include <iostream>
#include <utility>

namespace cinderx::jit {

// Formatting an HIR function reads Python objects (argument names, constant
// reprs), so a dump needs the GIL.  Background and multi-threaded compiles run
// without it.
#define DUMP_HIR_IF(PRED, ...)      \
  if (PRED) {                       \
    ThreadedCompileGILHolder guard; \
    JIT_LOG(__VA_ARGS__);           \
  }

namespace {

// Raise an exception if an HIR function exceeds a reasonable size.
void checkHirSize(const hir::Function& func) {
  auto num_blocks = func.numBlocks();
  auto max_blocks = getConfig().max_hir_blocks;
  if (num_blocks > max_blocks) {
    throw std::runtime_error{fmt::format(
        "HIR function '{}' has too many basic blocks ({}, max={})",
        func.fullname,
        num_blocks,
        max_blocks)};
  }

  auto num_instrs = func.numInstrs();
  auto max_instrs = getConfig().max_hir_instrs;
  if (num_instrs > max_instrs) {
    throw std::runtime_error{fmt::format(
        "HIR function '{}' has too many instructions ({}, max={})",
        func.fullname,
        num_instrs,
        max_instrs)};
  }
}

template <typename T>
bool runPass(T&& pass, hir::Function& func, const PostPassFunction& callback) {
  bool changed = false;
  {
    ScopedTimer scoped_timer{func.compilation_phase_timer.get(), pass.name()};

    DUMP_HIR_IF(
        getConfig().log.dump_hir_passes,
        "HIR for {} before pass {}:\n{}",
        func.fullname,
        pass.name(),
        func);

    Timer timer;
    changed = pass.run(func);
    std::size_t time_ns = timer.finish().count();
    callback(func, pass.name(), time_ns);

    DUMP_HIR_IF(
        getConfig().log.dump_hir_passes,
        "HIR for {} after pass {}:\n{}",
        func.fullname,
        pass.name(),
        func);

    JIT_DCHECK(
        checkFunc(func, std::cerr),
        "Function {} failed verification after pass {}:\n{}",
        func.fullname,
        pass.name(),
        func);

    JIT_DCHECK(
        funcTypeChecks(func, std::cerr),
        "Function {} failed type checking after pass {}:\n{}",
        func.fullname,
        pass.name(),
        func);
  }
  return changed;
}

} // namespace

void Compiler::runPasses(jit::hir::Function& irfunc, PassConfig config) {
  runPasses(irfunc, config, static_cast<Profile*>(nullptr));
}

void Compiler::runPasses(
    jit::hir::Function& irfunc,
    PassConfig config,
    Profile* profile) {
  PostPassFunction callback =
      [](hir::Function&, std::string_view, std::size_t) {};
  runPassesImpl(irfunc, config, std::move(callback), profile);
}

void Compiler::runPasses(
    jit::hir::Function& irfunc,
    PassConfig config,
    PostPassFunction callback,
    Profile* profile) {
  runPassesImpl(irfunc, config, std::move(callback), profile);
}

void Compiler::runPassesImpl(
    jit::hir::Function& irfunc,
    PassConfig config,
    PostPassFunction callback,
    Profile* profile) {
  // Bail out before doing any work if the freshly-built HIR is already too
  // large to be worth compiling.  Checked once here rather than before every
  // pass to avoid repeatedly walking the CFG.
  checkHirSize(irfunc);

  // SSAify must come first; nothing but SSAify should ever see non-SSA HIR.
  runPass(jit::hir::SSAify{}, irfunc, callback);

  // Not optional, this rejects functions that the JIT can't compile correctly.
  runPass(jit::hir::CheckBannedCalls{}, irfunc, callback);

  // Written this way because it's hard to forward the P type variable down to
  // runPass if it's not tied to one of the lambda's arguments.
  auto runPassIf = [&]<typename P>(P&& pass, PassConfig bit) {
    return (config & bit) && runPass(pass, irfunc, callback);
  };

  runPassIf(hir::Simplify{}, PassConfig::kSimplify);
  runPassIf(hir::LoadMethodElimination{}, PassConfig::kLoadMethodElim);
  runPassIf(
      hir::DynamicComparisonElimination{}, PassConfig::kDynamicComparisonElim);
  runPassIf(hir::GuardTypeRemoval{}, PassConfig::kGuardTypeRemoval);
  runPassIf(hir::PhiElimination{}, PassConfig::kPhiElim);

  if (runPassIf(jit::hir::InlineFunctionCalls{profile}, PassConfig::kInliner)) {
    runPassIf(hir::Simplify{}, PassConfig::kSimplify);
    runPassIf(
        hir::BeginInlinedFunctionElimination{},
        PassConfig::kBeginInlinedFunctionElim);
    runPassIf(hir::LoadMethodElimination{}, PassConfig::kLoadMethodElim);
  }

  runPassIf(hir::Simplify{}, PassConfig::kSimplify);
  runPassIf(hir::CleanCFG{}, PassConfig::kCleanCFG);
  runPassIf(hir::SinkPrimitiveBox{}, PassConfig::kSinkPrimitiveBox);
  runPassIf(hir::DeadCodeElimination{}, PassConfig::kDeadCodeElim);
  runPassIf(hir::CleanCFG{}, PassConfig::kCleanCFG);

  runPass(jit::hir::RefcountInsertion{}, irfunc, callback);
  // Runs after ref count insertion as elimination can throw off line number
  // information of decref's. We never allow CSE on instrucitons that borrow so
  // this is safe.
  runPassIf(
      hir::CommonSubexpressionElimination{},
      PassConfig::kCommonSubexpressionElim);
  if constexpr (kFreeThreadedBuild) {
    runPass(jit::hir::CallSiteLiveValues{}, irfunc, callback);
    runPass(jit::hir::MaterializeSteals{}, irfunc, callback);
  }

  if (getConfig().dump_hir_stats) {
    jit::hir::HIRStats stats;
    runPass(stats, irfunc, callback);
    stats.dump(irfunc.fullname);
  }

  runPassIf(
      jit::hir::InsertUpdatePrevInstr{}, PassConfig::kInsertUpdatePrevInstr);

  DUMP_HIR_IF(
      getConfig().log.dump_hir_final,
      "Optimized HIR for {}:\n{}",
      irfunc.fullname,
      irfunc);
}

std::optional<CompiledFunctionData> Compiler::compile(
    BorrowedRef<PyFunctionObject> func,
    CompileMode mode,
    Profile* profile) {
  JIT_CHECK(PyFunction_Check(func), "Expected PyFunctionObject");
  JIT_CHECK(
      !ThreadedCompileContext::compileRunning(),
      "multi-thread compile must preload first");
  std::unique_ptr<hir::Preloader> preloader = hir::Preloader::make(
      hir::PreloadUnit{func}, makeFrameReifier(func->func_code));
  return preloader ? compile(*preloader, mode, profile) : std::nullopt;
}

PassConfig createConfig() {
  auto result = static_cast<uint64_t>(PassConfig::kMinimal);

  auto set = [&](bool global, PassConfig pass) {
    if (global) {
      result |= pass;
    }
  };

  auto const& hir_opts = getConfig().hir_opts;
  set(hir_opts.begin_inlined_function_elim,
      PassConfig::kBeginInlinedFunctionElim);
  set(hir_opts.builtin_load_method_elim, PassConfig::kLoadMethodElim);
  set(hir_opts.clean_cfg, PassConfig::kCleanCFG);
  set(hir_opts.common_subexpression_elim, PassConfig::kCommonSubexpressionElim);
  set(hir_opts.dead_code_elim, PassConfig::kDeadCodeElim);
  set(hir_opts.dynamic_comparison_elim, PassConfig::kDynamicComparisonElim);
  set(hir_opts.guard_type_removal, PassConfig::kGuardTypeRemoval);
  set(hir_opts.inliner, PassConfig::kInliner);
  set(hir_opts.insert_update_prev_instr, PassConfig::kInsertUpdatePrevInstr);
  set(hir_opts.phi_elim, PassConfig::kPhiElim);
  set(hir_opts.simplify, PassConfig::kSimplify);
  set(hir_opts.sink_primitive_box, PassConfig::kSinkPrimitiveBox);

  return static_cast<PassConfig>(result);
}

std::optional<CompiledFunctionData> Compiler::compile(
    const jit::hir::Preloader& preloader,
    CompileMode mode,
    Profile* profile) {
  const std::string& fullname = preloader.fullname();
  if (!PyDict_CheckExact(preloader.globals())) {
    JIT_DLOG(
        "Refusing to compile {}: globals is a {:.200}, not a dict",
        fullname,
        Py_TYPE(preloader.globals())->tp_name);
    return std::nullopt;
  }

  PyObject* builtins = preloader.builtins();
  if (!PyDict_CheckExact(builtins)) {
    JIT_DLOG(
        "Refusing to compile {}: builtins is a {:.200}, not a dict",
        fullname,
        Py_TYPE(builtins)->tp_name);
    return std::nullopt;
  }
  JIT_DLOG("Compiling {}", fullname);

  std::unique_ptr<CompilationPhaseTimer> compilation_phase_timer{nullptr};

  if (captureCompilationTimeFor(fullname)) {
    compilation_phase_timer = std::make_unique<CompilationPhaseTimer>(fullname);
    compilation_phase_timer->start("Overall compilation");
    compilation_phase_timer->start("Lowering into HIR");
  }

  Timer timer;
  uint32_t recompile_threshold = 0;
#if CINDER_CAN_IDENTIFY_JIT_FRAMES
  if (mode == CompileMode::kInitial) {
    recompile_threshold = getConfig().recompile_threshold;
  }
#endif
  std::unique_ptr<hir::Function> irfunc(
      hir::buildHIR(preloader, recompile_threshold, profile));

  if (nullptr != compilation_phase_timer) {
    compilation_phase_timer->end();
  }

  DUMP_HIR_IF(
      getConfig().log.dump_hir_initial,
      "Initial HIR for {}:\n{}",
      fullname,
      *irfunc);

  if (nullptr != compilation_phase_timer) {
    irfunc->setCompilationPhaseTimer(std::move(compilation_phase_timer));
  }

  PassConfig config = createConfig();
  {
    ScopedTimer scoped_timer{
        irfunc->compilation_phase_timer.get(), "HIR transformations"};
    Compiler::runPasses(*irfunc, config, profile);
  }
  irfunc->frame_mode = hir::selectFrameMode(*irfunc);

  hir::OpcodeCounts hir_opcode_counts = hir::count_opcodes(*irfunc);

  if (profile != nullptr) {
    for (const ProfileLocation& location : profile->deoptedLocations()) {
      irfunc->env.addReference(location.code);
    }
  }

  auto ngen = ngen_factory_(irfunc.get());
  if (ngen == nullptr) {
    return std::nullopt;
  }

  vectorcallfunc entry = nullptr;
  {
    ScopedTimer scoped_timer{
        irfunc->compilation_phase_timer.get(), "Native code Generation"};
    entry = reinterpret_cast<vectorcallfunc>(ngen->getVectorcallEntry());
  }
  if (entry == nullptr) {
    JIT_DLOG("Generating native code for {} failed", fullname);
    return std::nullopt;
  }

  // Flush Environ pending references to CodeRuntime so that they are
  // kept alive during the lifetime of the compiled code. When a worker
  // compiles detached from the GIL, defer the owning transfer to
  // publication (Context::makeCompiledFunction, reached from
  // finalizePendingCompiles(), and Context::completeRecompile for
  // background recompiles), where the GIL is already held, instead of
  // acquiring it here for every compile. Defer only while detached: a
  // compile running attached to the GIL (e.g. re-entrant, from a
  // finalizer) may see its preloader, and the reifier it owns, destroyed
  // before finalization, so its references must be owned here. Attached,
  // the holder below is just a depth count and costs nothing.
  codegen::Environ::PendingReferences pending_references;
  hir::Environment::StrongReferenceSet pending_strong_references;
  if (ThreadedCompileContext::compileRunning() &&
      PyThreadState_GetUnchecked() == nullptr) {
    pending_references = ngen->takePendingReferences();
    pending_strong_references = irfunc->env.stealStrongReferences();
  } else {
    ThreadedCompileGILHolder guard;
    ngen->transferReferences();
    auto code_runtime = ngen->codeRuntime();
    code_runtime->transferReferences(irfunc->env.stealStrongReferences());
  }

  auto compile_time =
      std::chrono::duration_cast<std::chrono::microseconds>(timer.finish());

  JIT_DLOG(
      "Finished compiling {} in {}, code size: {} bytes (code: {})",
      fullname,
      compile_time,
      ngen->getCodeBuffer().size_bytes(),
      static_cast<void*>(preloader.code()));
  if (nullptr != irfunc->compilation_phase_timer) {
    irfunc->compilation_phase_timer->end();
    irfunc->setCompilationPhaseTimer(nullptr);
  }

  int stack_size = ngen->getCompiledFunctionStackSize();
  int spill_stack_size = ngen->getCompiledFunctionSpillStackSize();

  // Grab some fields off of irfunc and ngen before moving them.
  hir::Function::InlineFunctionStats inline_stats =
      std::move(irfunc->inline_function_stats);
  std::span<const std::byte> code = ngen->getCodeBuffer();
  auto code_runtime = ngen->codeRuntime();

  CompiledFunctionData compiled_data;
  compiled_data.code = code;
  compiled_data.vectorcall_entry = entry;
  compiled_data.stack_size = stack_size;
  compiled_data.spill_stack_size = spill_stack_size;
  compiled_data.has_register_entry = ngen->emittedRegisterEntry();
  compiled_data.jit_to_jit_target = isJitToJitCallTarget(preloader.code());
  const std::vector<JitToJitCallSite>& call_sites = ngen->jitToJitCallSites();
  compiled_data.jit_to_jit_call_sites.initialize(call_sites.size());
  for (size_t i = 0; i < call_sites.size(); ++i) {
    compiled_data.jit_to_jit_call_sites[i] = call_sites[i];
  }
  compiled_data.jit_to_jit_far_relink_stub = ngen->jitToJitFarRelinkStub();
  compiled_data.inline_function_stats = std::move(inline_stats);
  compiled_data.hir_opcode_counts = hir_opcode_counts;
  compiled_data.runtime = code_runtime;
  compiled_data.pending_references = std::move(pending_references.refs);
  compiled_data.pending_reifier = pending_references.reifier;
  compiled_data.pending_strong_references =
      std::move(pending_strong_references);
  compiled_data.compile_time = compile_time;
  compiled_data.code_patchers = std::move(irfunc->code_patchers);
#ifndef ENABLE_PREFORK_MODEL
  compiled_data.stable_storage = ngen->takeStableStorage();
#endif
  compiled_data.profile_collector = ngen->takeProfileCollector();
  if (profile != nullptr) {
    for (const ProfileLocation& location : profile->deoptedLocations()) {
      compiled_data.profile_collector->remove(location);
    }
  }
  if (getConfig().log.debug) {
    irfunc->setCompilationPhaseTimer(nullptr);
    compiled_data.irfunc = std::move(irfunc);
  }
  return compiled_data;
}

} // namespace cinderx::jit
