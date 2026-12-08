// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/RuntimeTests/fixtures.h"

#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/hir/builder.h"
#include "cinderx/Jit/hir/parser.h"
#include "cinderx/Jit/hir/phi_elimination.h"
#include "cinderx/Jit/hir/printer.h"
#include "cinderx/Jit/hir/simplify.h"
#include "cinderx/Jit/hir/ssa.h"
#include "cinderx/Jit/profile.h"
#include "cinderx/Jit/pyjit.h"
#include "cinderx/Jit/type_deopt_patchers.h"

#include <optional>
#include <utility>

namespace cinderx {

namespace {

std::string s_program_name;

} // namespace

void setPythonProgramName(std::string name) {
  s_program_name = std::move(name);
}

void initializePython() {
  PyConfig config;
  PyConfig_InitPythonConfig(&config);

  PyStatus status = PyConfig_SetBytesString(
      &config, &config.program_name, s_program_name.c_str());
  if (!PyStatus_Exception(status)) {
    status = Py_InitializeFromConfig(&config);
  }
  PyConfig_Clear(&config);

  JIT_CHECK(
      !PyStatus_Exception(status),
      "Failed to initialize Python: {}",
      status.err_msg != nullptr ? status.err_msg : "<no error message>");
}

ModuleState* RuntimeTest::moduleState() const {
  return module_state_;
}

jit::CompilerContext<jit::Compiler>* RuntimeTest::getContext() const {
  return static_cast<jit::CompilerContext<jit::Compiler>*>(
      moduleState()->jit_context.get());
}

std::unique_ptr<jit::hir::Function> RuntimeTest::buildHIR(
    BorrowedRef<PyFunctionObject> func) {
  // Force preloading dependent functions to test the inliner.
  auto funcs =
      jit::preloadFuncAndDeps(*moduleState(), func, true /* forcePreload */);
  JIT_CHECK(!funcs.empty(), "Failed to preload function");
  auto preloader = funcs.back().preloader;
  JIT_CHECK(
      preloader->code() == func->func_code,
      "Expecting the last function to compile to be the first one preloaded");
  return jit::hir::buildHIR(*preloader);
}

jit::CompiledFunctionData RuntimeTest::recompileWithProfile(
    BorrowedRef<PyFunctionObject> func,
    jit::Profile& profile) {
  auto funcs =
      jit::preloadFuncAndDeps(*moduleState(), func, true /* forcePreload */);
  JIT_CHECK(!funcs.empty(), "Failed to preload function");
  const jit::hir::Preloader* preloader = nullptr;
  for (const auto& unit : funcs) {
    if (unit.func == func) {
      preloader = unit.preloader;
      break;
    }
  }
  JIT_CHECK(preloader != nullptr, "Failed to preload function");
  auto* ctx =
      static_cast<jit::CompilerContext<jit::Compiler>*>(jit::getContext());
  JIT_CHECK(ctx != nullptr, "JIT context was not initialized");
  std::optional<jit::CompiledFunctionData> data = ctx->compiler().compile(
      *preloader, jit::CompileMode::kRecompile, &profile);
  JIT_CHECK(data.has_value(), "Failed to recompile function");
  // Codegen registered this data's patchers on the Context, but the data is
  // never installed, so unregister them: destroying the data would otherwise
  // leave the Context watching freed patchers.
  for (auto& patcher : data->code_patchers) {
    if (auto typed_patcher =
            dynamic_cast<jit::TypeDeoptPatcher*>(patcher.get())) {
      ctx->unwatch(typed_patcher);
    }
    if (auto func_patcher =
            dynamic_cast<jit::FuncCodeDeoptPatcher*>(patcher.get())) {
      ctx->unwatchFunc(func_patcher);
    }
  }
  return std::move(*data);
}

void HIRTest::TestBody() {
  using namespace cinderx::jit::hir;

  std::string test_name = "<unknown>";
  const testing::TestInfo* info =
      testing::UnitTest::GetInstance()->current_test_info();
  if (info != nullptr) {
    test_name = fmt::format("{}:{}", info->test_suite_name(), info->name());
  }

  std::unique_ptr<Function> irfunc;
  if (src_is_hir_) {
    irfunc = HIRParser{}.parseHIR(src_.c_str());
    ASSERT_FALSE(passes_.empty())
        << "HIR tests don't make sense without a pass to test";
    ASSERT_NE(irfunc, nullptr);
    ASSERT_TRUE(checkFunc(*irfunc, std::cout));
    reflowTypes(*irfunc);
  } else if (isStaticCompiler()) {
    ASSERT_NO_FATAL_FAILURE(CompileToHIRStatic(src_.c_str(), "test", irfunc));
  } else {
    ASSERT_NO_FATAL_FAILURE(CompileToHIR(src_.c_str(), "test", irfunc));
  }

  if (jit::getConfig().log.dump_hir_initial) {
    JIT_LOG("Initial HIR for {}:\n{}", test_name, *irfunc);
  }

  if (!passes_.empty()) {
    if (!src_is_hir_ &&
        !(passes_.size() == 1 &&
          std::string(passes_.at(0)->name()) == "@AllPasses")) {
      SSAify{}.run(*irfunc);
      // Perform some straightforward cleanup on Python inputs to make the
      // output more reasonable. This implies that tests for the passes used
      // here are most useful as HIR-only tests.
      Simplify{}.run(*irfunc);
      PhiElimination{}.run(*irfunc);
    }
    for (auto& pass : passes_) {
      pass->run(*irfunc);
    }
    ASSERT_TRUE(checkFunc(*irfunc, std::cout));
  }
  HIRPrinter printer;
  printer.setPointerFormat(PointerFormat::kStable);
  auto hir = printer.toString(*irfunc.get());
  EXPECT_EQ(hir, expected_hir_);
}

} // namespace cinderx
