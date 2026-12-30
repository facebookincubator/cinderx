// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "cinderx/Jit/pyjit.h"

#include "internal/pycore_pystate.h"
#if PY_VERSION_HEX >= 0x030E0000
#include "internal/pycore_interp_structs.h"
#endif

#include "cinderx/Common/audit.h"
#include "cinderx/Common/code.h"
#include "cinderx/Common/containers.h"
#include "cinderx/Common/define.h"
#include "cinderx/Common/extra-py-flags.h"
#include "cinderx/Common/fork_support.h"
#include "cinderx/Common/func.h"
#include "cinderx/Common/hugepages.h"
#include "cinderx/Common/log.h"
#include "cinderx/Common/ref.h"
#include "cinderx/Common/runtime_offsets.h"
#include "cinderx/Common/slab_arena.h"
#include "cinderx/Common/string.h"
#include "cinderx/Common/thread.h"
#include "cinderx/Common/type.h"
#include "cinderx/Common/util.h"
#include "cinderx/Interpreter/interpreter.h"
#include "cinderx/Jit/code_allocator.h"
#include "cinderx/Jit/codegen/tls.h"
#include "cinderx/Jit/compilation_lock.h"
#include "cinderx/Jit/compiled_function.h"
#include "cinderx/Jit/compiler.h"
#include "cinderx/Jit/config.h"
#include "cinderx/Jit/context.h"
#include "cinderx/Jit/deopt.h"
#include "cinderx/Jit/eligibility.h"
#include "cinderx/Jit/frame.h"
#include "cinderx/Jit/function_slots.h"
#include "cinderx/Jit/gdb_support.h"
#include "cinderx/Jit/generators_rt.h"
#include "cinderx/Jit/hir/annotation_index.h"
#include "cinderx/Jit/hir/frame_mode.h"
#include "cinderx/Jit/hir/preload.h"
#include "cinderx/Jit/inline_cache.h"
#include "cinderx/Jit/jit_flag_processor.h"
#include "cinderx/Jit/jit_list.h"
#include "cinderx/Jit/jit_rt.h"
#include "cinderx/Jit/jit_time_log.h"
#include "cinderx/Jit/nested_compile.h"
#include "cinderx/Jit/perf_jitdump.h"
#include "cinderx/Jit/root_frame.h"
#include "cinderx/Jit/threaded_compile.h"
#include "cinderx/Jit/threaded_compile_queue.h"
#include "cinderx/UpstreamBorrow/borrowed.h"
#include "cinderx/module_c_state.h"
#include "cinderx/module_state.h"

#ifndef WIN32
#include <pthread.h>
#endif
#include <fmt/std.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <queue>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace cinderx;
using namespace cinderx::jit;

namespace cinderx::jit::rt {
TaggedPyObject tagIfDeferred(PyObject* obj);
} // namespace cinderx::jit::rt

namespace {

// RAII equivalent of the Py_BEGIN_ALLOW_THREADS / Py_END_ALLOW_THREADS macro
// pair.  Saves and releases the current thread state on construction, and
// restores it (reacquiring the GIL) on destruction.
class PyBeginAllowThreads {
 public:
  PyBeginAllowThreads() : save_{PyEval_SaveThread()} {}

  ~PyBeginAllowThreads() {
    PyEval_RestoreThread(save_);
  }

  PyBeginAllowThreads(const PyBeginAllowThreads&) = delete;
  PyBeginAllowThreads(PyBeginAllowThreads&&) = delete;
  PyBeginAllowThreads& operator=(const PyBeginAllowThreads&) = delete;
  PyBeginAllowThreads& operator=(PyBeginAllowThreads&&) = delete;

 private:
  PyThreadState* save_;
};

// Ordinary cinderjit APIs are bound to the native module that owns their state.
CompilerContext<Compiler>* jitCtx(ModuleState& state) {
  return static_cast<CompilerContext<Compiler>*>(state.jit_context.get());
}

CompilerContext<Compiler>* jitCtx(BorrowedRef<> mod) {
  return jitCtx(*cinderx::getModuleState(mod));
}

CompilerContext<Compiler>* jitCtx() {
  auto state = cinderx::getModuleState();
  if (state != nullptr) {
    return static_cast<CompilerContext<Compiler>*>(state->jit_context.get());
  }
  return nullptr;
}

// Simple wrapper functions to turn nullptr or -1 return values from C-API
// functions into a thrown exception. Meant for repetitive runs of C-API calls
// and not intended for use in public APIs.
class CAPIError : public std::exception {};

bool shouldAlwaysScheduleCompile(BorrowedRef<PyCodeObject> code) {
  // There's a config option for forcing all Static Python functions to be
  // compiled.
  bool is_static = code->co_flags & CI_CO_STATICALLY_COMPILED;
  return is_static && getConfig().compile_all_static_functions;
}

// The JIT only compiles functions whose builtins and globals are exact dicts.
bool hasDictNamespaces(BorrowedRef<PyFunctionObject> func) {
  return PyDict_CheckExact(func->func_builtins) &&
      PyDict_CheckExact(func->func_globals);
}

// Check if a function has been preloaded.
bool isPreloaded(BorrowedRef<PyFunctionObject> func) {
  return hir::preloaderManager().find(func) != nullptr;
}

// Background compilation (see CINDERX_JIT_BACKGROUND_COMPILE).  Defined later
// in this file; forward-declared here so jitVectorcall() and finalize() can use
// them.
//
// Must be called while attached. A non-null expected requests a replacement
// for that generation; null requests the first compilation.
void scheduleBackgroundCompile(
    ModuleState& state,
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<CompiledFunction> expected = nullptr);

// Like jitVectorcall(), but ignores any call count requirements.
PyObject* forcedJitVectorcall(
    PyObject* func_obj,
    PyObject* const* stack,
    size_t nargsf,
    PyObject* kwnames) {
  JIT_DCHECK(
      PyFunction_Check(func_obj),
      "Called JIT wrapper with {} object instead of a function",
      Py_TYPE(func_obj)->tp_name);
  BorrowedRef<PyFunctionObject> func{func_obj};
  auto code = Ref<PyCodeObject>::create(func->func_code);

  // Compile the function.
  ModuleOwner owner = retainModuleOwner();
  Result result;
  try {
    ModuleState* state =
        owner != nullptr ? cinderx::getModuleState(owner.get()) : nullptr;
    result = state != nullptr ? compileFunction(*state, func)
                              : Result::NOT_INITIALIZED;
  } catch (const std::exception& exn) {
    // Gently fall back to the interpreter when C++ exceptions happen.
    JIT_DLOG("{}", exn.what());
    result = Result::UNKNOWN_ERROR;
  }

  if (result == Result::OK) {
    vectorcallfunc entry;
    {
      FreeThreadedJITEntrypointGuard guard;
      // A successful compile isn't attached to the function yet if a batch or
      // background compile has still to publish it, or if this is a compile
      // thread, which defers attaching already-compiled code; run this call in
      // the interpreter until then. On free-threaded builds another thread may
      // also have invalidated the compilation while waiting.
      entry = isJitCompiled(func) ? ftAtomicLoadPtrAcquire(func->vectorcall)
                                  : getInterpretedVectorcall(func);
    }
    return entry(func_obj, stack, nargsf, kwnames);
  }

  vectorcallfunc interp_entry;
  {
    FreeThreadedJITEntrypointGuard guard;
    interp_entry = getInterpretedVectorcall(func);

    // Python errors shouldn't happen during compilation, but if they do, bubble
    // them up without calling the function.
    if (result == Result::PYTHON_EXCEPTION) {
      if (func->func_code == code.getObj()) {
        setVectorcall(func, interp_entry);
      }
      return nullptr;
    }

    // Reset entrypoint unless compilation was deferred or the code was
    // replaced.
    if (func->func_code == code.getObj() &&
        result != Result::ALREADY_SCHEDULED && result != Result::PAUSED &&
        result != Result::NO_PRELOADER) {
      setVectorcall(func, interp_entry);
    }
  }

  // There's been some kind of compilation error, explicitly call the
  // interpreted entrypoint instead.
  return interp_entry(func_obj, stack, nargsf, kwnames);
}

// Python function entry point when the JIT is enabled.
PyObject* jitVectorcall(
    PyObject* func_obj,
    PyObject* const* stack,
    size_t nargsf,
    PyObject* kwnames) {
  JIT_DCHECK(
      PyFunction_Check(func_obj),
      "Called JIT wrapper with {} object instead of a function",
      Py_TYPE(func_obj)->tp_name);
  BorrowedRef<PyFunctionObject> func{func_obj};
  BorrowedRef<PyCodeObject> code{func->func_code};

  auto const call_limit = getConfig().compile_after_n_calls;
  auto const bytecode_limit = getConfig().compile_after_n_bytecodes;
  if (call_limit.has_value() || bytecode_limit.has_value()) {
    bool is_hot = call_limit.has_value() && codeCallCount(code) >= *call_limit;
    is_hot = is_hot ||
        (bytecode_limit.has_value() &&
         codeInterpretedBytecodeCount(code) >= *bytecode_limit);
    if (!is_hot) {
      auto entry = getInterpretedVectorcall(func);
      return entry(func_obj, stack, nargsf, kwnames);
    }
  }

  // In background-compile mode, kick off compilation on the worker thread and
  // run this (and subsequent) calls through the interpreter until the
  // background compile finishes and swaps in the compiled entry point.  The
  // worker releases the GIL for the bulk of the compile, so the interpreter
  // runs concurrently with most of the compilation work.
  try {
    if (getConfig().background_compile) {
      ModuleOwner owner = retainModuleOwner();
      if (owner != nullptr) {
        scheduleBackgroundCompile(*cinderx::getModuleState(owner.get()), func);
      }
      auto entry = getInterpretedVectorcall(func);
      return entry(func_obj, stack, nargsf, kwnames);
    }
  } catch (CAPIError&) {
    return nullptr;
  } catch (std::exception& exn) {
    JIT_DLOG("{}", exn.what());
  }

  return forcedJitVectorcall(func_obj, stack, nargsf, kwnames);
}

void setJitLogFile(const std::string& log_filename) {
  // Redirect logging to a file if configured.
  const char* kPidMarker = "{pid}";
  std::string pid_filename = log_filename;
  auto marker_pos = pid_filename.find(kPidMarker);
  if (marker_pos != std::string::npos) {
    pid_filename.replace(
        marker_pos, std::strlen(kPidMarker), fmt::format("{}", getpid()));
  }
  FILE* file = fopen(pid_filename.c_str(), "w");
  if (file == nullptr) {
    JIT_LOG(
        "Couldn't open log file {} ({}), logging to stderr",
        pid_filename,
        strerror(errno));
  } else {
    getMutableConfig().log.output_file = file;
  }
}

void setASMSyntax(const std::string& asm_syntax) {
  if (asm_syntax.compare("intel") == 0) {
    getMutableConfig().asm_syntax = AsmSyntax::Intel;
  } else if (asm_syntax.compare("att") == 0) {
    getMutableConfig().asm_syntax = AsmSyntax::ATT;
  } else {
    JIT_ABORT("Unknown asm syntax '{}'", asm_syntax);
  }
}

// Select the register allocator.  On an invalid value this sets a Python
// exception, which initialize() turns into an initialization failure.
void setRegAlloc(const std::string& reg_alloc) {
  if (reg_alloc == "linear-scan") {
    getMutableConfig().reg_alloc = RegAllocKind::kLinearScan;
  } else if (reg_alloc == "spill") {
    getMutableConfig().reg_alloc = RegAllocKind::kSpill;
  } else {
    PyErr_Format(
        PyExc_ValueError,
        "Invalid value for -X cinderx-jit-reg-alloc: '%s'. Valid choices are "
        "'linear-scan' or 'spill'.",
        reg_alloc.c_str());
  }
}

size_t parse_sized_argument(const std::string& val) {
  std::string parsed;
  // " 1024 k" should parse OK - so remove the space.
  std::remove_copy_if(
      val.begin(), val.end(), std::back_inserter(parsed), [](unsigned char c) {
        return std::isspace(c);
      });
  JIT_THROW_IF(parsed.empty(), "Input string is empty");
  static_assert(
      sizeof(decltype(std::stoull(parsed))) == sizeof(size_t),
      "stoull parses to size_t size");
  size_t scale = 1;
  // "1024k" and "1024K" are the same - so upper case.
  switch (std::toupper(static_cast<unsigned char>(parsed.back()))) {
    case 'K':
      scale = 1024;
      parsed.pop_back();
      break;
    case 'M':
      scale = 1024 * 1024;
      parsed.pop_back();
      break;
    case 'G':
      scale = 1024 * 1024 * 1024;
      parsed.pop_back();
      break;
    default:
      break;
  }
  size_t ret_value{0};
  auto p_last = parsed.data() + parsed.size();
  auto int_ok = std::from_chars(parsed.data(), p_last, ret_value);
  JIT_THROW_IF(
      int_ok.ec != std::errc() || int_ok.ptr != p_last,
      "Invalid unsigned integer in input string: '{}'",
      val);
  JIT_THROW_IF(
      ret_value > (std::numeric_limits<size_t>::max() / scale),
      "Unsigned Integer overflow in input string: '{}'",
      val);
  return ret_value * scale;
}

FlagProcessor initFlagProcessor() {
  FlagProcessor flag_processor;

  // Flags are inspected in order of definition below.

  flag_processor.addOption(
      "cinderx-jit-dump-hir-stats",
      "CINDERX_JIT_DUMP_HIR_STATS",
      getMutableConfig().dump_hir_stats,
      "Dump counts of instructions and types per function");

  flag_processor.addOption(
      "cinderx-jit-all",
      "CINDERX_JIT_ALL",
      [](uint32_t) { getMutableConfig().compile_after_n_calls = 0; },
      "Enable the JIT and set it to compile all functions as soon as they are "
      "called");

  flag_processor.addOption(
      "cinderx-jit-auto",
      "CINDERX_JIT_AUTO",
      [](uint32_t enabled) {
        if (enabled) {
          getMutableConfig().compile_after_n_calls =
              kDefaultAutoJitCallThreshold;
          getMutableConfig().compile_after_n_bytecodes =
              kDefaultAutoJitBytecodeThreshold;
        }
      },
      "Enable auto-JIT mode with the default call and bytecode thresholds");

  flag_processor.addOption(
      "cinderx-jit-compile-n-calls",
      "CINDERX_JIT_COMPILE_N_CALLS",
      [](uint32_t val) { getMutableConfig().compile_after_n_calls = val; },
      "Compile functions after the given number of calls");

  flag_processor.addOption(
      "cinderx-jit-compile-n-bytecodes",
      "CINDERX_JIT_COMPILE_N_BYTECODES",
      [](uint32_t val) { getMutableConfig().compile_after_n_bytecodes = val; },
      "Compile functions after they execute the given estimated number of "
      "interpreted bytecode code units in loops");

  flag_processor.addOption(
      "cinderx-jit-debug",
      "CINDERX_JIT_DEBUG",
      getMutableConfig().log.debug,
      "JIT debug and extra logging");

  flag_processor
      .addOption(
          "cinderx-jit-log-file",
          "CINDERX_JIT_LOG_FILE",
          [](const std::string& log_filename) { setJitLogFile(log_filename); },
          "write log entries to <filename> rather than stderr")
      .withFlagParamName("filename");

  flag_processor
      .addOption(
          "cinderx-jit-asm-syntax",
          "CINDERX_JIT_ASM_SYNTAX",
          [](const std::string& asm_syntax) { setASMSyntax(asm_syntax); },
          "set the assembly syntax used in log files")
      .withFlagParamName("intel|att")
      .withDebugMessageOverride("Sets the assembly syntax used in log files");

  flag_processor
      .addOption(
          "cinderx-jit-reg-alloc",
          "CINDERX_JIT_REG_ALLOC",
          [](const std::string& reg_alloc) { setRegAlloc(reg_alloc); },
          "select the register allocator: 'linear-scan' (default) or 'spill'")
      .withFlagParamName("linear-scan|spill")
      .withDebugMessageOverride("Sets the register allocator");

  flag_processor.addOption(
      "cinderx-jit-debug-dataflow-analysis",
      "CINDERX_JIT_DEBUG_DATAFLOW_ANALYSIS",
      getMutableConfig().log.debug_dataflow_analysis,
      "Enable or disable debug logging for the JIT's HIR dataflow analysis");

  flag_processor.addOption(
      "cinderx-jit-debug-guard-removal",
      "CINDERX_JIT_DEBUG_GUARD_REMOVAL",
      getMutableConfig().log.debug_guard_removal,
      "Enable or disable debug logging for the JIT's guard removal pass");

  flag_processor.addOption(
      "cinderx-jit-debug-inliner",
      "CINDERX_JIT_DEBUG_INLINER",
      getMutableConfig().log.debug_inliner,
      "Enable or disable debug logging for the JIT's HIR inliner");

  flag_processor
      .addOption(
          "cinderx-jit-debug-refcount",
          "CINDERX_JIT_DEBUG_REFCOUNT",
          getMutableConfig().log.debug_refcount,
          "JIT refcount insertion debug mode")
      .withDebugMessageOverride("Enabling");

  flag_processor.addOption(
      "cinderx-jit-debug-regalloc",
      "CINDERX_JIT_DEBUG_REGALLOC",
      getMutableConfig().log.debug_regalloc,
      "Enable or disable debug logging for the register allocator");

  flag_processor
      .addOption(
          "cinderx-jit-dump-hir",
          "CINDERX_JIT_DUMP_HIR",
          getMutableConfig().log.dump_hir_initial,
          "Log the HIR representation of all functions after initial "
          "lowering from bytecode")
      .withDebugMessageOverride("Dump initial HIR of JITed functions");

  flag_processor
      .addOption(
          "cinderx-jit-dump-hir-passes",
          "CINDERX_JIT_DUMP_HIR_PASSES",
          getMutableConfig().log.dump_hir_passes,
          "Log the HIR after each optimization pass")
      .withDebugMessageOverride(
          "Dump HIR of JITed functions after each individual optimization "
          "pass");

  flag_processor
      .addOption(
          "cinderx-jit-dump-final-hir",
          "CINDERX_JIT_DUMP_FINAL_HIR",
          getMutableConfig().log.dump_hir_final,
          "Log the HIR after all optimizations")
      .withDebugMessageOverride(
          "Dump final HIR of JITed functions after all optimizations");

  flag_processor
      .addOption(
          "cinderx-jit-dump-lir",
          "CINDERX_JIT_DUMP_LIR",
          getMutableConfig().log.dump_lir,
          "Log the LIR representation of functions after lowering from HIR")
      .withDebugMessageOverride("Dump initial LIR of JITed functions");

  flag_processor.addOption(
      "cinderx-jit-dump-lir-origin",
      "CINDERX_JIT_DUMP_LIR_ORIGIN",
      [](bool value) {
        getMutableConfig().log.dump_lir = true;
        getMutableConfig().log.lir_origin = value;
      },
      "Enable or disable whether LIR is displayed with HIR origin data");

  flag_processor.addOption(
      "cinderx-jit-symbolize",
      "CINDERX_JIT_SYMBOLIZE",
      getMutableConfig().log.symbolize_funcs,
      "Enable or disable symbolization of functions called by JIT code");

  flag_processor
      .addOption(
          "cinderx-jit-dump-asm",
          "CINDERX_JIT_DUMP_ASM",
          [](bool value) {
#ifndef ENABLE_DISASSEMBLER
            if (value) {
              JIT_LOG(
                  "Cannot use CINDERX_JIT_DUMP_ASM, disassembler not supported "
                  "by this build");
              return;
            }
#endif
            getMutableConfig().log.dump_asm = value;
          },
          "Log the final compiled code, annotated with HIR instructions")
      .withDebugMessageOverride("Dump asm of JITed functions");

  flag_processor.addOption(
      "cinderx-jit-enable-inline-cache-stats-collection",
      "CINDERX_JIT_ENABLE_INLINE_CACHE_STATS",
      getMutableConfig().collect_attr_cache_stats,
      "Collect inline cache stats (supported stats are cache misses for load "
      "method inline caches");

  flag_processor.addOption(
      "cinderx-jit-gdb-support",
      "CINDERX_JIT_GDB_SUPPORT",
      [](bool value) {
        getMutableConfig().log.debug = value;
        getMutableConfig().gdb.supported = value;
      },
      "Enable or disable GDB support and JIT debug mode");

  flag_processor.addOption(
      "cinderx-jit-gdb-write-elf",
      "CINDERX_JIT_GDB_WRITE_ELF",
      [](bool value) {
        getMutableConfig().log.debug = value;
        getMutableConfig().gdb.supported = value;
        getMutableConfig().gdb.write_elf_objects = value;
      },
      "Debugging aid, GDB support with ELF output");

  flag_processor.addOption(
      "cinderx-jit-unwind-libgcc-frame-registration",
      "CINDERX_JIT_UNWIND_LIBGCC_FRAME_REGISTRATION",
      getMutableConfig().unwind.libgcc_frame_registration,
      "Register JIT code with libgcc via __register_frame "
      "(on by default; disable to skip glibc backtrace() through JIT frames). "
      "HP libunwind registration is unaffected");

  flag_processor.addOption(
      "cinderx-jit-dump-stats",
      "CINDERX_JIT_DUMP_STATS",
      getMutableConfig().log.dump_stats,
      "Dump JIT runtime stats at shutdown");

  flag_processor.addOption(
      "cinderx-jit-huge-pages",
      "CINDERX_JIT_HUGE_PAGES",
      getMutableConfig().mem.huge_pages,
      "Enable or disable huge pages for compiled functions");

  flag_processor.addOption(
      "cinderx-jit-multiple-code-sections",
      "CINDERX_JIT_MULTIPLE_CODE_SECTIONS",
      getMutableConfig().mem.multiple_code_sections,
      "Enable emitting code into multiple code sections.");

  flag_processor.addOption(
      "cinderx-jit-cold-code-huge-pages",
      "CINDERX_JIT_COLD_CODE_HUGE_PAGES",
      getMutableConfig().mem.cold_code_huge_pages,
      "Use huge pages for cold code sections.");

  flag_processor.addOption(
      "cinderx-jit-no-frames",
      "CINDERX_JIT_NO_FRAMES",
      getMutableConfig().no_frames,
      "Skip setting up the root Python frame in compiled functions that "
      "run no code outside their compiled body except pending work, such as "
      "signal handlers, which runs with the frame linked. Profilers that "
      "sample the frame chain from outside the process don't see these "
      "functions");

  flag_processor.addOption(
      "cinderx-jit-unlinked-frames",
      "CINDERX_JIT_UNLINKED_FRAMES",
      getMutableConfig().unlinked_frames,
      "Like cinderx-jit-no-frames, but also skip setting up the root Python "
      "frame in compiled functions that call other code, except generators, "
      "coroutines and functions that need their frame. This breaks frame "
      "introspection: sys._getframe(), tracebacks printed from inside a "
      "call, profilers, debuggers and monitoring see the caller's frame in "
      "place of such a function's, and so do globals(), locals(), vars(), "
      "dir(), eval() and exec() unless the function names them directly. "
      "Exceptions still get complete tracebacks");

  flag_processor.addOption(
      "cinderx-jit-hinted-code-allocation",
      "CINDERX_JIT_HINTED_CODE_ALLOCATION",
      getMutableConfig().mem.hinted_code_allocation,
      "Allocate JIT code near rt::call to keep helper calls in branch range");

  flag_processor.addOption(
      "cinderx-jit-code-reservation-size",
      "CINDERX_JIT_CODE_RESERVATION_SIZE",
      [](const std::string& val) {
        getMutableConfig().mem.code_reservation_size =
            parse_sized_argument(val);
      },
      "Bytes of address space to reserve at a time for JIT code (no suffix). "
      "For kilobytes use k or K as a suffix. Megabytes is m or M and "
      "gigabytes is g or G. 0 maps each chunk of code independently.");

  flag_processor.addOption(
      "cinderx-jit-to-jit-calls",
      "CINDERX_JIT_TO_JIT_CALLS",
      getMutableConfig().use_jit_to_jit_calling_convention,
      "Use the native ABI calling convention for direct calls between "
      "JIT-compiled functions (disabled under the prefork model)");

  flag_processor.addOption(
      "cinderx-pep523-only",
      "CINDERX_PEP523_ONLY",
      getMutableConfig().pep523_only,
      "Make JIT-compiled functions send calls through another PEP 523 "
      "frame evaluator while one is installed, and look up JIT-compiled "
      "functions on frame entry. Use when another PEP 523 frame evaluator "
      "hook may be installed");

  flag_processor.addOption(
      "cinderx-jit-enable-jit-list-wildcards",
      "CINDERX_JIT_ENABLE_JIT_LIST_WILDCARDS",
      getMutableConfig().allow_jit_list_wildcards,
      "allow wildcards in JIT list");

  flag_processor.addOption(
      "cinderx-jit-all-static-functions",
      "CINDERX_JIT_ALL_STATIC_FUNCTIONS",
      getMutableConfig().compile_all_static_functions,
      "JIT-compile all static functions");

  flag_processor
      .addOption(
          "cinderx-jit-list-file",
          "CINDERX_JIT_LIST_FILE",
          getMutableConfig().jit_list.filename,
          "Load list of functions to compile from <filename>")
      .withFlagParamName("filename");

  flag_processor.addOption(
      "cinderx-jit-list-fail-on-parse-error",
      "CINDERX_JIT_LIST_FAIL_ON_PARSE_ERROR",
      getMutableConfig().jit_list.error_on_parse,
      "Raise a Python exception when a JIT list fails to parse");

  flag_processor.addOption(
      "cinderx-jit-disable",
      "CINDERX_JIT_DISABLE",
      [](int val) {
        // Only update force_init if it wasn't already set.
        if (val && !getConfig().force_init.has_value()) {
          getMutableConfig().force_init = false;
        }
      },
      "disable the JIT");

  flag_processor.addOption(
      "cinderx-jit-preload-dependent-limit",
      "CINDERX_JIT_PRELOAD_DEPENDENT_LIMIT",
      getMutableConfig().preload_dependent_limit,
      "When compiling a function, set the number of dependent functions that "
      "can be compiled along with it.");

  flag_processor
      .addOption(
          "cinderx-jit-recompile-threshold",
          "CINDERX_JIT_RECOMPILE_THRESHOLD",
          [](const std::string& value) {
            auto threshold = parseNumber<uint32_t>(
                value.empty() ? std::string_view{"0"}
                              : std::string_view{value});
            if (threshold.has_value()) {
              getMutableConfig().recompile_threshold = *threshold;
            } else {
              JIT_LOG("Invalid recompilation threshold: {}", value);
            }
          },
          "Check for background recompilation after <calls> calls; zero "
          "disables recompilation and profile guard recovery")
      .withFlagParamName("calls");

  // HIR optimizations.

#define HIR_OPTIMIZATION_OPTION(NAME, OPT, CLI, ENV) \
  flag_processor.addOption(                          \
      (CLI),                                         \
      (ENV),                                         \
      getMutableConfig().hir_opts.OPT,               \
      "Enable the HIR " NAME " optimization pass")

  HIR_OPTIMIZATION_OPTION(
      "BeginInlinedFunction elimination",
      begin_inlined_function_elim,
      "cinderx-jit-begin-inlined-function-elim",
      "CINDERX_JIT_BEGIN_INLINED_FUNCTION_ELIM");
  HIR_OPTIMIZATION_OPTION(
      "builtin LoadMethod elimination",
      builtin_load_method_elim,
      "cinderx-jit-builtin-load-method-elim",
      "CINDERX_JIT_BUILTIN_LOAD_METHOD_ELIM");
  HIR_OPTIMIZATION_OPTION(
      "CFG cleaning",
      clean_cfg,
      "cinderx-jit-clean-cfg",
      "CINDERX_JIT_CLEAN_CFG");
  HIR_OPTIMIZATION_OPTION(
      "dead code elimination",
      dead_code_elim,
      "cinderx-jit-dead-code-elim",
      "CINDERX_JIT_DEAD_CODE_ELIM");
  HIR_OPTIMIZATION_OPTION(
      "dynamic comparison elimination",
      dynamic_comparison_elim,
      "cinderx-jit-dynamic-comparison-elim",
      "CINDERX_JIT_DYNAMIC_COMPARISON_ELIM");
  HIR_OPTIMIZATION_OPTION(
      "guard type removal",
      guard_type_removal,
      "cinderx-jit-guard-type-removal",
      "CINDERX_JIT_GUARD_TYPE_REMOVAL");
  HIR_OPTIMIZATION_OPTION(
      "inliner",
      inliner,
      "cinderx-jit-enable-hir-inliner",
      "CINDERX_JIT_ENABLE_HIR_INLINER");
  HIR_OPTIMIZATION_OPTION(
      "phi elimination",
      phi_elim,
      "cinderx-jit-phi-elim",
      "CINDERX_JIT_PHI_ELIM");
  HIR_OPTIMIZATION_OPTION(
      "common subexpression elimination",
      common_subexpression_elim,
      "cinderx-jit-common-subexpression-elim",
      "CINDERX_JIT_COMMON_SUBEXPRESSION_ELIM");
  HIR_OPTIMIZATION_OPTION(
      "simplify", simplify, "cinderx-jit-simplify", "CINDERX_JIT_SIMPLIFY");
  HIR_OPTIMIZATION_OPTION(
      "sink primitive box",
      sink_primitive_box,
      "cinderx-jit-sink-primitive-box",
      "CINDERX_JIT_SINK_PRIMITIVE_BOX");

  flag_processor.addOption(
      "cinderx-jit-simplify-iteration-limit",
      "CINDERX_JIT_SIMPLIFY_ITERATION_LIMIT",
      getMutableConfig().simplifier.iteration_limit,
      "Set the maximum number of times the simplifier can run over a "
      "function");
  flag_processor.addOption(
      "cinderx-jit-simplify-new-block-limit",
      "CINDERX_JIT_SIMPLIFY_NEW_BLOCK_LIMIT",
      getMutableConfig().simplifier.new_block_limit,
      "Set the maximum number of blocks that can be added by the simplifier "
      "to a function");
  flag_processor.addOption(
      "cinderx-jit-hir-inliner-cost-limit",
      "CINDERX_JIT_HIR_INLINER_COST_LIMIT",
      getMutableConfig().inliner.cost_limit,
      "Limit how much the inliner is able to inline. The number's definition "
      "is only relevant to the inliner itself.");
  flag_processor.addOption(
      "cinderx-jit-hir-inliner-cold-call-threshold",
      "CINDERX_JIT_HIR_INLINER_COLD_CALL_THRESHOLD",
      getMutableConfig().inliner.cold_call_threshold,
      "Prune an inlining candidate when the caller's call count is at least "
      "this many times the callee's call count.");
  flag_processor.addOption(
      "cinderx-jit-hir-inliner-depth-limit",
      "CINDERX_JIT_HIR_INLINER_DEPTH_LIMIT",
      getMutableConfig().inliner.depth_limit,
      "Maximum depth for transitive (recursive) inlining. A limit of 1 only "
      "inlines direct callees; higher values also inline callees of callees.");

  flag_processor
      .addOption(
          "cinderx-jit-batch-compile-workers",
          "CINDERX_JIT_BATCH_COMPILE_WORKERS",
          getMutableConfig().batch_compile_workers,
          "set the number of batch compile workers to <COUNT>")
      .withFlagParamName("COUNT");

  flag_processor.addOption(
      "cinderx-jit-background-compile",
      "CINDERX_JIT_BACKGROUND_COMPILE",
      getMutableConfig().background_compile,
      "compile lazily-triggered functions on background worker threads, "
      "running through the interpreter until compilation finishes.  The "
      "workers "
      "release the GIL for the bulk of the compile (reacquiring it only for "
      "the compiler's shared-state critical sections), so the interpreter runs "
      "concurrently with most of the compilation work even under a standard "
      "GIL build");

  flag_processor
      .addOption(
          "cinderx-jit-background-compile-workers",
          "CINDERX_JIT_BACKGROUND_COMPILE_WORKERS",
          getMutableConfig().background_compile_workers,
          "set the number of background compile worker threads to <COUNT>")
      .withFlagParamName("COUNT");

  flag_processor
      .addOption(
          "cinderx-jit-multithreaded-compile-test",
          "CINDERX_JIT_MULTITHREADED_COMPILE_TEST",
          getMutableConfig().multithreaded_compile_test,
          "JIT multithreaded compile test")
      .isHiddenFlag(true);

  flag_processor.addOption(
      "cinderx-jit-list-match-line-numbers",
      "CINDERX_JIT_LIST_MATCH_LINE_NUMBERS",
      getMutableConfig().jit_list.match_line_numbers,
      "JIT list match line numbers");

  flag_processor
      .addOption(
          "cinderx-jit-time",
          "",
          [](const std::string& flag_value) {
            parseAndSetFuncList(flag_value);
          },
          "Measure time taken in compilation phases and output summary to "
          "stderr or appropriate logfile. Only functions in comma separated "
          "<function_list> list will be included. Comma separated list may "
          "include wildcards, * and ?. Wildcards are processed in glob "
          "fashion and not as regex.")
      .withFlagParamName("function_list")
      .withDebugMessageOverride(
          "Will capture time taken in compilation phases and output summary");

  flag_processor.addOption(
      "cinderx-jit-attr-caches",
      "CINDERX_JIT_ATTR_CACHES",
      getMutableConfig().attr_caches,
      "Use inline caches for attribute access instructions");

  flag_processor.addOption(
      "cinderx-jit-global-caches",
      "CINDERX_JIT_GLOBAL_CACHES",
      getMutableConfig().global_caches,
      "Use dict-watcher-backed caches for global loads and imports");

  flag_processor.addOption(
      "cinderx-jit-tls-thread-state",
      "CINDERX_JIT_TLS_THREAD_STATE",
      getMutableConfig().tls_thread_state,
      "Load the current thread state directly from thread-local storage");

  flag_processor.addOption(
      "cinderx-jit-attr-cache-size",
      "CINDERX_JIT_ATTR_CACHE_SIZE",
      [](size_t entries) {
        JIT_THROW_IF(
            entries == 0 || entries > 16,
            "Attribute cache size must be between 1 and 16, got {}",
            entries);
        getMutableConfig().attr_cache_size = static_cast<uint32_t>(entries);
      },
      "Set the number of entries in the JIT's attribute access inline "
      "caches");

  flag_processor.addOption(
      "cinderx-jit-binary-caches",
      "CINDERX_JIT_BINARY_CACHES",
      getMutableConfig().binary_op_caches,
      "Use inline caches for binary ops");

  flag_processor.addOption(
      "cinderx-jit-refine-static-python",
      "CINDERX_JIT_REFINE_STATIC_PYTHON",
      getMutableConfig().refine_static_python,
      "Add RefineType instructions to coerce Static Python types to be "
      "valid");

  flag_processor.addOption(
      "cinderx-jit-perf-map",
      "CINDERX_JIT_PERF_MAP",
      getMutableConfig().perf_map.enabled,
      "Write out /tmp/perf-<pid>.map for JIT symbols");

  // The standard environment variable for JIT dumps is JITDUMPDIR.  CinderX
  // also exposes CINDERX_JIT_DUMP_DIR as its own dedicated environment
  // variable.
  //
  // NB: This looks a lot like other options like CINDERX_JIT_DUMP_HIR, but
  // these are completely different outputs.

  flag_processor
      .addOption(
          "jit-dump-dir",
          "JITDUMPDIR",
          getMutableConfig().perf_map.jit_dump_dir,
          "Absolute path to a <DIRECTORY> that exists. A perf jitdump file "
          "will be written to this directory. Use with `perf record -k 1` "
          "and `perf inject --jit` to view JIT assembly in `perf report`. "
          "Perf sets `JITDUMP_USE_ARCH_TIMESTAMP=1` automatically for Intel "
          "PT/BTS recordings")
      .withFlagParamName("DIRECTORY");
  flag_processor
      .addOption(
          "cinderx-jit-dump-dir",
          "CINDERX_JIT_DUMP_DIR",
          getMutableConfig().perf_map.jit_dump_dir,
          "Absolute path to a <DIRECTORY> that exists. A perf jitdump file "
          "will be written to this directory. Use with `perf record -k 1` "
          "and `perf inject --jit` to view JIT assembly in `perf report`. "
          "Perf sets `JITDUMP_USE_ARCH_TIMESTAMP=1` automatically for Intel "
          "PT/BTS recordings")
      .withFlagParamName("DIRECTORY");

  flag_processor.addOption(
      "cinderx-jit-help", "", [] {}, "print all available JIT flags and exits");

  flag_processor.addOption(
      "perf-trampoline-prefork-compilation",
      "PERFTRAMPOLINEPREFORKCOMPILATION",
      getMutableConfig().compile_perf_trampoline_prefork,
      "Compile perf trampoline pre-fork");

  flag_processor.addOption(
      "cinderx-jit-max-code-size",
      "CINDERX_JIT_MAX_CODE_SIZE",
      [](const std::string& val) {
        getMutableConfig().max_code_size = parse_sized_argument(val);
      },
      "Set the maximum code size for JIT in bytes (no suffix). For kilobytes "
      "use k or K as a suffix. "
      "Megabytes is m or M and gigabytes is g or G. 0 implies no limit.");

  flag_processor.addOption(
      "cinderx-jit-max-hir-blocks",
      "CINDERX_JIT_MAX_HIR_BLOCKS",
      getMutableConfig().max_hir_blocks,
      "Set the maximum number of HIR basic blocks in a compiled function");

  flag_processor.addOption(
      "cinderx-jit-max-hir-instrs",
      "CINDERX_JIT_MAX_HIR_INSTRS",
      getMutableConfig().max_hir_instrs,
      "Set the maximum number of HIR instructions in a compiled function");

  flag_processor.addOption(
      "cinderx-jit-max-lir-blocks",
      "CINDERX_JIT_MAX_LIR_BLOCKS",
      getMutableConfig().max_lir_blocks,
      "Set the maximum number of LIR basic blocks in a compiled function");

  flag_processor.addOption(
      "cinderx-jit-max-lir-instrs",
      "CINDERX_JIT_MAX_LIR_INSTRS",
      getMutableConfig().max_lir_instrs,
      "Set the maximum number of LIR instructions in a compiled function");

  flag_processor.addOption(
      "cinderx-jit-emit-type-annotation-guards",
      "CINDERX_JIT_EMIT_TYPE_ANNOTATION_GUARDS",
      getMutableConfig().emit_type_annotation_guards,
      "Generate runtime checks that validate type annotations to specialize "
      "generated code.");

  flag_processor.addOption(
      "cinderx-jit-specialized-opcodes",
      "CINDERX_JIT_SPECIALIZED_OPCODES",
      getMutableConfig().specialized_opcodes,
      "JIT specialized opcodes or to fall back to their generic counterparts.");

  flag_processor.addOption(
      "cinderx-jit-gen-free-list-entry-count",
      "CINDERX_JIT_GEN_FREE_LIST_ENTRY_COUNT",
      [](size_t count) {
        constexpr size_t kLimit = 10'000;
        JIT_THROW_IF(
            count > kLimit,
            "Number of free-list entries for generators ({}) is too high (max: "
            "{})",
            count,
            kLimit);
        getMutableConfig().gen_free_list_entry_count = count;
      },
      "Set the number of free-list entries for JIT generator objects");

  flag_processor.addOption(
      "cinderx-jit-gen-free-list-entry-size",
      "CINDERX_JIT_GEN_FREE_LIST_ENTRY_SIZE",
      [](size_t size) {
        constexpr size_t kLimit = 65536;
        JIT_THROW_IF(
            size > kLimit,
            "Size of a free-list entry for generators ({}) is too high (max: "
            "{})",
            size,
            kLimit);
        getMutableConfig().gen_free_list_entry_size = size;
      },
      "Set the size of free-list entries for JIT generator objects");

  flag_processor.addOption(
      "cinderx-jit-support-instrumentation",
      "CINDERX_JIT_SUPPORT_INSTRUMENTATION",
      getMutableConfig().support_instrumentation,
      "Support instrumentation (e.g. monitoring/tracing/profiling)");

  flag_processor.setFlags(PySys_GetXOptions());
  if (PyErr_Occurred()) {
    return flag_processor;
  }

  // Perf sets this for Intel PT/BTS. Match its JVM jitdump agent's handling of
  // empty and "0" values.
  const char* arch_timestamp_env = Py_GETENV("JITDUMP_USE_ARCH_TIMESTAMP");
  getMutableConfig().perf_map.use_arch_timestamp =
      arch_timestamp_env != nullptr && arch_timestamp_env[0] != '\0' &&
      std::string_view{arch_timestamp_env} != "0";

  // If the inliner is off and the user hasn't explicitly set the preload
  // dependent limit, set it to zero.  Nothing is going to be inlined so there's
  // no need to aggressively preload.
  //
  // This will reduce the chance that Static Python functions can natively call
  // each other though.
  if (!getConfig().hir_opts.inliner &&
      !flag_processor.hasHandled("cinderx-jit-preload-dependent-limit")) {
    getMutableConfig().preload_dependent_limit = 0;
  }

  // Perf support does not exist on Windows.
  if (kOS == OS::kWindows) {
    if (getConfig().perf_map.enabled) {
      JIT_LOG("Perf maps are not supported on Windows");
    }
    if (!getConfig().perf_map.jit_dump_dir.empty()) {
      JIT_LOG("Perf JIT dumps are not supported on Windows");
    }
    getMutableConfig().perf_map = PerfMapOptions{};
  }

  auto const& jit_dump_dir = getConfig().perf_map.jit_dump_dir;
  JIT_THROW_IF(
      !jit_dump_dir.empty() && jit_dump_dir[0] != '/',
      "The perf JIT dump directory must be an absolute path, have '{}'",
      jit_dump_dir);
  JIT_THROW_IF(
      !jit_dump_dir.empty() && getConfig().perf_map.use_arch_timestamp &&
          kBuildArch != Arch::kX86_64,
      "Architecture timestamps are only supported on x86-64");

  return flag_processor;
}

/*
 * Re-optimize a function by setting it to use JIT-compiled code if there's a
 * matching compiled code object.
 *
 * Intended for functions that have been explicitly deopted and for nested
 * functions.  Nested functions are created and destroyed multiple times but
 * have the same underlying code object.
 *
 * Return true if the function was successfully reopted, false if nothing
 * happened.
 */
bool reoptFunc(Context& ctx, BorrowedRef<PyFunctionObject> func) {
  if (isJitCompiled(func)) {
    return true;
  }

  BorrowedRef<PyCodeObject> code{func->func_code};
  if (code->co_flags & CI_CO_SUPPRESS_JIT) {
    return false;
  }

  if (CompiledFunction* compiled = ctx.lookupFunc(func)) {
    ctx.finalizeFunc(func, compiled);
    return true;
  }

  return false;
}

// Check if we have exceeded the max code size limit.
bool isOverMaxCodeSize(CodeAllocator* code_allocator) {
  auto max_code_size = getConfig().max_code_size;
  return max_code_size && code_allocator->usedBytes() >= max_code_size;
}

// Outcome of deciding whether a compile should go ahead.
enum class CompileAdmission {
  // Registered as an active compile; the caller must now compile it and is
  // responsible for removeActiveCompile().
  kCompile,
  // Nothing to do: already compiled (and finalized), or already built during a
  // multi-threaded compile.
  kAlreadyCompiled,
  // Some other thread is currently compiling this exact key.
  kInFlight,
  // This code can never be compiled (e.g. it has incompatible co_flags)
  kIneligible,
};

Result resultFor(CompileAdmission admission) {
  switch (admission) {
    case CompileAdmission::kAlreadyCompiled:
      return Result::OK;
    case CompileAdmission::kInFlight:
      return Result::ALREADY_SCHEDULED;
    case CompileAdmission::kIneligible:
      return Result::CANNOT_SPECIALIZE;
    case CompileAdmission::kCompile:
      JIT_ABORT("kCompile has no corresponding Result");
    default:
      JIT_THROW(
          "Unrecognized CompileAdmission value {}",
          static_cast<int>(admission));
  }
}

struct AdmitResult {
  CompileAdmission admission;
  // Handed back to the caller unless admission consumed it (deferred
  // finalization during a multi-threaded compile takes ownership).
  Ref<PyFunctionObject> func;
};

// Decide whether (code, builtins, globals) still needs compiling, and if so
// claim it by registering an active compile.
//
// MUST be called with the GIL held.  This is the only place the compile paths
// read compiled_codes_, and it is deliberately here rather than inside
// compilePreloaderImpl: that runs on the background worker with the GIL
// released, where touching compiled_codes_ is unsafe.  All three entry points
// (foreground, background, multi-threaded) funnel through here while they still
// hold the GIL.
AdmitResult admitCompile(
    CompilerContext<Compiler>* jit_ctx,
    BorrowedRef<PyCodeObject> code,
    BorrowedRef<PyDictObject> builtins,
    BorrowedRef<PyDictObject> globals,
    Ref<PyFunctionObject>&& func,
    CompilationOrigin origin = CompilationOrigin::kForeground) {
  JIT_DCHECK(
      PyThreadState_GetUnchecked() != nullptr,
      "admitCompile reads compiled_codes_ and needs the GIL");

  if (isJitFinalizing() || code == nullptr) {
    return {CompileAdmission::kIneligible, std::move(func)};
  }
  constexpr int forbidden_flags = CO_ASYNC_GENERATOR;
  if (!hasRequiredCodeFlags(code) || (code->co_flags & CI_CO_SUPPRESS_JIT) ||
      (code->co_flags & forbidden_flags)) {
    JIT_DLOG(
        "Can't compile {} with flags {:#x}", codeName(code), code->co_flags);
    return {CompileAdmission::kIneligible, std::move(func)};
  }

  CompilationKey key{code, builtins, globals};

  // Attempt to atomically transition the code from "not compiled" to "in
  // progress".
  FreeThreadedJITEntrypointGuard guard;
  JITCompilationLock lock;
  auto compiled = jit_ctx->lookupCode(code, builtins, globals);
  if (compiled != nullptr) {
    // The code is already compiled and we have a CompiledFunction object.
    // Just finalize the code.
    if (func != nullptr && CompilationKey{func} == key) {
      if (ThreadedCompileContext::compileRunning()) {
        // Can't call finalizeFunc on a worker thread - it does Python
        // allocations (PyDict_New, etc.) which require the GIL. Defer
        // finalization to after multi-threaded compile completes, handing
        // our reference over to keep the function alive until then (or back,
        // if the function is already waiting).
        return {
            CompileAdmission::kAlreadyCompiled,
            jit_ctx->addDeferredFinalization(key, std::move(func))};
      }
      if (!isJitCompiled(func)) {
        jit_ctx->finalizeFunc(func, compiled);
      }
    }
    return {CompileAdmission::kAlreadyCompiled, std::move(func)};
  }
  if (jit_ctx->hasCompletedCompile(key)) {
    // We're in the multi-threaded scenario, we've created the
    // CompiledFunctionData and will create the CompiledFunction at the end.
    return {CompileAdmission::kAlreadyCompiled, std::move(func)};
  }
  if (!jit_ctx->addActiveCompile(key, origin)) {
    // The compilation is in-flight on another thread.
    return {CompileAdmission::kInFlight, std::move(func)};
  }
  return {CompileAdmission::kCompile, std::move(func)};
}

// admitCompile() for a function whose preloader hasn't been built yet.
AdmitResult admitCompile(
    CompilerContext<Compiler>* jit_ctx,
    BorrowedRef<PyFunctionObject> func,
    CompilationOrigin origin = CompilationOrigin::kForeground) {
  return admitCompile(
      jit_ctx,
      BorrowedRef<PyCodeObject>{func->func_code},
      BorrowedRef<PyDictObject>{func->func_builtins},
      BorrowedRef<PyDictObject>{func->func_globals},
      Ref<PyFunctionObject>::create(func),
      origin);
}

// Compile a preloader that its caller has ALREADY admitted (see admitCompile).
// Used by the compile_all paths, which admit the whole batch up front while
// they hold the GIL; going through compilePreloader() would try to admit them a
// second time and see them as in-flight.
std::pair<Result, Ref<PyFunctionObject>> compileAdmittedPreloader(
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    const hir::Preloader& preloader,
    Ref<PyFunctionObject>&& func) {
  if (isOverMaxCodeSize(&code_allocator)) {
    // Give the admission back, since we're not going to compile it.
    jit_ctx->removeActiveCompile(
        CompilationKey{
            preloader.code(), preloader.builtins(), preloader.globals()});
    return {Result::OVER_MAX_CODE_SIZE, std::move(func)};
  }
  return compilePreloaderImpl(jit_ctx, preloader, std::move(func));
}

std::pair<Result, Ref<PyFunctionObject>> compilePreloader(
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    const hir::Preloader& preloader,
    Ref<PyFunctionObject>&& func) {
  if (isOverMaxCodeSize(&code_allocator)) {
    return {Result::OVER_MAX_CODE_SIZE, std::move(func)};
  }

  // Foreground compiles hold the GIL, so this is where they get admitted.  It
  // also gives compileFunction() its finalize-if-already-compiled behaviour.
  auto admitted = admitCompile(
      jit_ctx,
      preloader.code(),
      preloader.builtins(),
      preloader.globals(),
      std::move(func));
  if (admitted.admission != CompileAdmission::kCompile) {
    return {resultFor(admitted.admission), std::move(admitted.func)};
  }

  return compilePreloaderImpl(jit_ctx, preloader, std::move(admitted.func));
}

// Owns a worker's Python thread state and deletes it when the worker exits.
class CompileWorkerThreadState {
 public:
  explicit CompileWorkerThreadState(PyInterpreterState* interp)
      : tstate_{PyThreadState_New(interp)} {
    // Create the state on its owning worker so thread-local runtime state is
    // initialized for the thread that uses it. Passing the interpreter avoids
    // the subinterpreter-unsafe PyGILState_Ensure().
    JIT_THROW_IF(tstate_ == nullptr, "Failed to allocate worker thread state");
    PyEval_AcquireThread(tstate_);
  }

  ~CompileWorkerThreadState() {
    // The state must be current and attached, with worker TLS already cleared.
    PyThreadState_Clear(tstate_);
    PyThreadState_DeleteCurrent();
  }

  CompileWorkerThreadState(const CompileWorkerThreadState&) = delete;
  CompileWorkerThreadState(CompileWorkerThreadState&&) = delete;
  CompileWorkerThreadState& operator=(const CompileWorkerThreadState&) = delete;
  CompileWorkerThreadState& operator=(CompileWorkerThreadState&&) = delete;

  PyThreadState* tstate() const {
    return tstate_;
  }

 private:
  PyThreadState* tstate_;
};

// Scopes a batch worker's compile context and preloader manager in TLS.
class CompileWorkerContext {
 public:
  CompileWorkerContext(
      ThreadedCompileContext& context,
      PyThreadState* tstate,
      hir::PreloaderManager* preloaders)
      : context_{context} {
    context_.beginWorker(tstate);
    hir::setThreadLocalPreloaderManager(preloaders);
  }

  ~CompileWorkerContext() {
    context_.endWorker();
    hir::setThreadLocalPreloaderManager(nullptr);
  }

  CompileWorkerContext(const CompileWorkerContext&) = delete;
  CompileWorkerContext(CompileWorkerContext&&) = delete;
  CompileWorkerContext& operator=(const CompileWorkerContext&) = delete;
  CompileWorkerContext& operator=(CompileWorkerContext&&) = delete;

 private:
  ThreadedCompileContext& context_;
};

hir::Preloader* findPreloader(const hir::PreloadUnit& unit) {
  return hir::preloaderManager().find(unit);
}

bool isInstrumentationActive();

// Preloading may execute Python and forwards any exception to the caller.
hir::Preloader* preload(const hir::PreloadUnit& unit) {
  if (isJitFinalizing()) {
    PyErr_SetString(PyExc_RuntimeError, "Cannot preload during JIT shutdown");
    return nullptr;
  }
  if (auto* existing = findPreloader(unit)) {
    return existing;
  }

  if (unit.key.builtins == nullptr || unit.key.globals == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Missing compilation environment");
    return nullptr;
  }

  // Code that last ran while a tracer or monitoring tool was attached keeps its
  // line and instruction instrumentation until the interpreter next runs it,
  // and the JIT can't read that bytecode.  Once no tool is attached, remove
  // the instrumentation now, as the interpreter would on entry.
  BorrowedRef<PyCodeObject> code{unit.key.code};
  if (!isInstrumentationActive() &&
      _Py_Instrument(code, PyInterpreterState_Get()) < 0) {
    return nullptr;
  }

  auto preloader = hir::Preloader::make(
      unit, makeFrameReifier(BorrowedRef<PyCodeObject>{unit.key.code}));
  if (preloader == nullptr) {
    JIT_CHECK(
        PyErr_Occurred(), "Expect a Python exception when preloading fails");
    return nullptr;
  }
  return hir::preloaderManager().add(std::move(preloader));
}

// JIT compile func or code object, only if a preloader is available.
//
// Re-entrant compile that is safe to call from within compilation, because it
// will only use an already-created preloader, it will not preload, and
// therefore it cannot raise a Python exception.
//
// Takes ownership of the unit's reference and hands it down to the compile.
// The returned reference is whatever was left over, i.e. it is null once
// something that outlives this call has taken the function over.
std::pair<Result, CompilationUnit> tryCompilePreloaded(
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    CompilationUnit&& unit) {
  auto [result, unclaimed] = compileAdmittedPreloader(
      jit_ctx, code_allocator, *unit.preloader, std::move(unit.func));
  CompilationUnit res = {
      unit.preloader,
      Ref<>::steal(reinterpret_cast<PyObject*>(unclaimed.release()))};
  return {result, std::move(res)};
}

void compile_worker_thread(
    size_t thread_id,
    PyInterpreterState* interp,
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    std::atomic<int>& compile_attempts,
    std::atomic<int>& compile_retries,
    std::shared_ptr<ThreadedCompileQueue> context,
    std::shared_ptr<hir::IsolatedPreloaders> isolated) try {
  std::string thread_name = fmt::format("cx_compile_{}", thread_id);
  if (thread_name.size() > kMaxThreadNameLen) {
    thread_name = "cx_compile_XXXX";
  }
  setThreadName(thread_name.c_str());

  CompileWorkerThreadState thread_state{interp};
  CompileWorkerContext worker_context{
      *context, thread_state.tstate(), isolated->manager()};

  {
    // Release the GIL for the lifetime of this scope, saving our tstate so it
    // can be restored (reacquiring the GIL) when the scope exits.  Workers
    // reacquire the GIL as needed via ThreadedCompileGILHolder.
    PyBeginAllowThreads allow_threads;

    int attempts = 0;
    int retries = 0;

    while (auto unit = context->nextUnit()) {
      attempts++;

      // Hand our reference down into the compile so whatever ends up owning
      // the function can take it over instead of creating a reference here
      // with the GIL released.
      auto [result, unclaimed] =
          tryCompilePreloaded(jit_ctx, code_allocator, std::move(unit).value());

      // Hand back whatever the compile did not take over.  Dropping a
      // reference on this thread would decref with the GIL released, which is
      // fatal; the context releases these once we are back on the main thread.
      JIT_CHECK(
          result != Result::NO_PRELOADER,
          "Cannot find a JIT preloader for {}",
          unclaimed.preloader->fullname());
      if (result == Result::ALREADY_SCHEDULED) {
        retries++;
        JIT_CHECK(
            unclaimed.func != nullptr,
            "retried unit should still own a reference");
        context->retryUnit(std::move(unclaimed));
      } else if (unclaimed.func != nullptr) {
        context->retireUnit(std::move(unclaimed));
      }
    }

    compile_attempts.fetch_add(attempts);
    compile_retries.fetch_add(retries);

    JIT_DLOG(
        "Finished compile worker in thread {}. Compile attempts: {}, scheduled "
        "retries: {}",
        std::this_thread::get_id(),
        attempts,
        retries);
  }
} catch (const std::exception& exn) {
  JIT_DLOG("Thread {} failed with exception:\n{}", thread_id, exn.what());
}

void compile_units_preloaded(
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    ThreadedCompileQueue::WorkList&& units) {
  for (auto& unit : units) {
    // Runs with the GIL held, so releasing whatever comes back is fine.
    tryCompilePreloaded(jit_ctx, code_allocator, std::move(unit));
  }
  jit_ctx->finalizePendingCompiles();
}

bool multithread_compile_units_preloaded(
    ModuleState& mod_state,
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    ThreadedCompileQueue::WorkList units,
    size_t worker_count,
    std::shared_ptr<hir::IsolatedPreloaders> isolated) {
  JIT_CHECK(worker_count > 1, "Expecting >1 workers but got {}", worker_count);

  JIT_DLOG(
      "Running multithread_compile_units_preloaded for {} units with {} "
      "workers",
      units.size(),
      worker_count);

  // Allocate the compile context as a shared_ptr so it is ref-counted and
  // kept alive by the workers
  auto compilation = std::make_shared<ThreadedCompileQueue>(std::move(units));

  PyInterpreterState* interp = ThreadedCompileContext::interpreter();

  // Track the worker threads on the module state so the runtime can wait for
  // them to finish (e.g. during finalization) if we don't get to join them
  // here.
  lockWithThreadStateDetachment(mod_state.compile_worker_mutex);
  std::unique_lock worker_lock{mod_state.compile_worker_mutex, std::adopt_lock};
  if (!isJitUsable()) {
    PyErr_SetString(PyExc_RuntimeError, "JIT stopped before worker creation");
    return false;
  }
  std::vector<std::thread>& worker_threads = mod_state.compile_worker_threads;
  std::exception_ptr creation_error;
  try {
    for (size_t i = 0; i < worker_count; i++) {
      worker_threads.emplace_back(
          compile_worker_thread,
          i,
          interp,
          jit_ctx,
          std::ref(code_allocator),
          std::ref(mod_state.compile_workers_attempted),
          std::ref(mod_state.compile_workers_retries),
          compilation,
          isolated);
    }
  } catch (...) {
    creation_error = std::current_exception();
  }
  // Keep the coordinator attached until every worker is launched in case
  // thread creation has been hooked to run arbitrary code. In GIL builds,
  // workers wait in PyEval_AcquireThread() until this point.
  compilation->releaseGil();

  mod_state.joinCompileWorkers(std::move(worker_lock));

  auto retry_list = compilation->finalizeCompile();
  while (auto unit = compilation->nextUnit()) {
    retry_list.emplace_back(std::move(unit).value());
  }

  jit_ctx->finalizePendingCompiles();

  JIT_DLOG(
      "multithread_compile_units_preloaded retrying {} units serially",
      retry_list.size());
  compile_units_preloaded(jit_ctx, code_allocator, std::move(retry_list));
  if (creation_error) {
    std::rethrow_exception(creation_error);
  }
  return true;
}

// Both defined further down, next to their other user
// (trackEligibleCodeObjects).
std::vector<BorrowedRef<PyCodeObject>> findNestedCodes(
    ModuleState& state,
    BorrowedRef<> module,
    BorrowedRef<> root_consts,
    bool traverse_ineligible = false);
#ifndef ENABLE_CODE_OBJECT_GC
bool trackNestedCode(
    Context* ctx,
    ModuleState& state,
    BorrowedRef<PyFunctionObject> outer_func,
    BorrowedRef<> module,
    BorrowedRef<PyCodeObject> code);
#endif

// Is the JIT still expecting to compile this function?
//
// Every path that hands a function to the JIT installs one of the JIT entry
// points and puts the interpreted one back if that fails, and finalizing a
// compile replaces the entry point with the compiled one.  So the vectorcall
// slot is the record of "wants to be compiled but isn't yet".
bool isPendingJitCompile(BorrowedRef<PyFunctionObject> func) {
  vectorcallfunc entry = getVectorcall(func);
  return entry == jitVectorcall || entry == forcedJitVectorcall;
}

// Does this code object directly contain any nested code objects?  Cheap
// pre-filter for the recursive findNestedCodes() scan, which is much more
// expensive because it has to consult the JIT list.
bool hasNestedCode(BorrowedRef<PyCodeObject> code) {
  auto* consts = reinterpret_cast<PyTupleObject*>(code->co_consts);
  if (consts == nullptr) {
    return false;
  }
  for (Py_ssize_t i = 0, size = Py_SIZE(consts); i < size; ++i) {
    PyObject* item = consts->ob_item[i];
    if (item != nullptr && PyCode_Check(item)) {
      return true;
    }
  }
  return false;
}

// Walk the GC heap for pending functions and their eligible nested code.
// The caller owns returned snapshots for as long as it uses the borrowed keys
// in seen. Function instances are retained separately for finalization.
std::vector<hir::PreloadUnit> discoverCompilationUnits(
    ModuleState& mod_state,
    UnorderedSet<CompilationKey>& seen,
    UnorderedSet<BorrowedRef<PyFunctionObject>>& seen_functions,
    std::vector<Ref<PyFunctionObject>>& pending_functions) {
  const bool jit_list = mod_state.jit_list != nullptr;

  struct Candidate {
    Ref<PyFunctionObject> func;
    bool pending;
  };

  // The heap walk stops the world under free-threading. Eligibility checks can
  // execute Python, so collect owned candidates and check them after the walk.
  std::vector<Candidate> candidates;
  walkFunctionObjects([&](BorrowedRef<PyFunctionObject> func) {
    if (func->func_globals == nullptr || func->func_builtins == nullptr) {
      return;
    }
    bool pending = isPendingJitCompile(func);
    if (pending || (jit_list && hasNestedCode(func->func_code))) {
      candidates.push_back(
          Candidate{
              .func = Ref<PyFunctionObject>::create(func), .pending = pending});
    }
  });

  std::vector<hir::PreloadUnit> units;
  auto add = [&](const CompilationKey& key,
                 BorrowedRef<PyFunctionObject> source,
                 BorrowedRef<PyFunctionObject> func = nullptr) {
    if (seen.emplace(key).second) {
      units.emplace_back(
          key, ftAtomicLoadPtrAcquire(source->func_module), func);
    }
  };

  // Prefer function metadata when a live function shares a nested-code key.
  for (const Candidate& candidate : candidates) {
    BorrowedRef<PyFunctionObject> func{candidate.func};
    if (!candidate.pending || seen_functions.contains(func)) {
      continue;
    }
    auto eligibility = getCompilationEligibility(mod_state, func);
    if (eligibility != JitEligibility::Ineligible ||
        getVectorcall(func) == forcedJitVectorcall) {
      seen_functions.emplace(func);
      add(CompilationKey{func}, func, func);
      pending_functions.push_back(Ref<PyFunctionObject>::create(func));
    }
  }

  for (const Candidate& candidate : candidates) {
    BorrowedRef<PyFunctionObject> func{candidate.func};
    if (!jit_list ||
        getCompilationEligibility(mod_state, func) !=
            JitEligibility::JitListEligible) {
      continue;
    }
    BorrowedRef<PyCodeObject> code{func->func_code};
    if (hasNestedCode(code)) {
      BorrowedRef<> module{ftAtomicLoadPtrAcquire(func->func_module)};
      for (BorrowedRef<PyCodeObject> nested :
           findNestedCodes(mod_state, module, code->co_consts, true)) {
#ifndef ENABLE_CODE_OBJECT_GC
        trackNestedCode(jitCtx(mod_state), mod_state, func, module, nested);
#endif
        add(CompilationKey{nested, func->func_builtins, func->func_globals},
            func);
      }
    }
  }

  return units;
}

// Compile all functions registered via a JIT list that haven't been executed
// yet.
bool compile_all(ModuleState& mod_state, size_t workers = 0) {
  if (!isJitUsable()) {
    PyErr_SetString(PyExc_RuntimeError, "JIT is not available for compilation");
    return false;
  }
  JIT_CHECK(jitCtx(mod_state), "JIT not initialized");

  if (workers == 0) {
    workers = std::max<size_t>(getConfig().batch_compile_workers, 1);
  }

  std::vector<CompilationUnit> compilation_units;
  CompilerContext<Compiler>* jit_ctx = nullptr;
  std::vector<hir::PreloadUnit> owned_units;
  UnorderedSet<CompilationKey> seen;
  UnorderedSet<BorrowedRef<PyFunctionObject>> seen_functions;
  std::vector<Ref<PyFunctionObject>> pending_functions;

  // Isolate preloaders for this batch-compile so that re-entrant compiles
  // don't race, and so we can share the same isolated manager with worker
  // threads. Allocated as shared_ptr so it is ref-counted and kept alive by
  // the workers.
  auto isolated = std::make_shared<hir::IsolatedPreloaders>();

  {
    // Own every unit we are about to process for the whole preload+compile
    // region.
    //
    // The JIT learns a unit went away via the function-destroyed watcher, which
    // fires only on *deallocation*.  A cyclic gen-2 GC that runs mid-preload
    // (preloading executes Python) can instead run func_clear() on a queued
    // function that is part of a garbage cycle -- nulling its
    // func_builtins/func_globals (or freeing it) without firing the watcher --
    // and the preloader then dereferences the cleared/freed function and
    // crashes. D107311077 ("Free code via GC") made this far more likely by
    // releasing the deferred-cleanup map's references (often a cycle's last
    // anchor) from a gen-2 GC callback.
    //
    // Holding a strong reference makes the cyclic GC treat each unit (and its
    // reachable globals/builtins) as externally reachable, so it is never
    // collected or cleared while queued.  discoverCompilationUnits() takes that
    // reference as it finds each unit; they all drop when compile_all returns.
    JIT_DLOG("Starting compile_all with {} workers", workers);

    // First we have to preload everything we are going to compile.  Preloading
    // runs Python, which can hand the JIT more functions to compile, so keep
    // re-walking the heap until a walk turns up nothing new.
    size_t next_unit = 0;
    while (true) {
      {
        FreeThreadedJITEntrypointGuard guard;
        auto batch = discoverCompilationUnits(
            mod_state, seen, seen_functions, pending_functions);
        if (batch.empty()) {
          break;
        }

        JIT_DLOG("compile_all preloading a batch of {} units", batch.size());

        for (auto& unit : batch) {
          owned_units.push_back(std::move(unit));
        }
      }

      for (; next_unit < owned_units.size(); ++next_unit) {
        const auto& target = owned_units[next_unit];
        // Preloading can execute arbitrary Python code, so run without a lock.
        try {
          hir::Preloader* preloader = preload(target);
          // A null preloader means we hit a Python exception while executing
          // code and we need to surface it.
          if (!preloader) {
            return false;
          }
        } catch (const std::exception& exn) {
          // A C++ exception means **we** screwed something up, which should not
          // be user-visible behavior.  Swallow it.
          JIT_DLOG(
              "Hit preloading failure on {}, error: {}",
              target.name(),
              exn.what());
        }
      }
    }
  }

  // Workers use the admitted preloader even if func_code later changes.
  {
    FreeThreadedJITEntrypointGuard guard;
    if (!isJitUsable()) {
      PyErr_SetString(PyExc_RuntimeError, "JIT stopped during preloading");
      return false;
    }
    jit_ctx = jitCtx(mod_state);
    compilation_units.reserve(owned_units.size());
    for (const auto& target : owned_units) {
      auto key = target.key.borrowed();
      const hir::Preloader* preloader = findPreloader(target);
      if (!preloader) {
        continue;
      }
      auto admitted = admitCompile(
          jit_ctx,
          key.code,
          key.builtins,
          key.globals,
          Ref<PyFunctionObject>::create(target.func));
      if (admitted.admission == CompileAdmission::kInFlight &&
          admitted.func != nullptr) {
        // Another unit owns this key. Finalize this function when it finishes.
        jit_ctx->addDeferredFinalization(key, std::move(admitted.func));
      }
      if (admitted.admission == CompileAdmission::kCompile) {
        compilation_units.emplace_back(preloader, std::move(admitted.func));
      }
    }
  }

  // Repeated heap walks can find the same pending function. Finalize each
  // instance once even when it shares a compilation key with another unit.
  std::sort(
      pending_functions.begin(),
      pending_functions.end(),
      [](const auto& left, const auto& right) {
        return std::less<PyFunctionObject*>{}(left.get(), right.get());
      });
  pending_functions.erase(
      std::unique(pending_functions.begin(), pending_functions.end()),
      pending_functions.end());
  {
    FreeThreadedJITEntrypointGuard guard;
    for (auto& func : pending_functions) {
      hir::PreloadUnit unit{func};
      auto key = unit.key.borrowed();
      if (isPendingJitCompile(func) && seen.contains(key) &&
          findPreloader(unit)) {
        jit_ctx->addDeferredFinalization(key, std::move(func));
      }
    }
  }

  JIT_DLOG("compile_all admitted {} units", compilation_units.size());

  if (workers > 1) {
    jit_ctx->builtins();
    return multithread_compile_units_preloaded(
        mod_state,
        jit_ctx,
        *mod_state.code_allocator,
        std::move(compilation_units),
        workers,
        isolated);
  } else {
    compile_units_preloaded(
        jit_ctx, *mod_state.code_allocator, std::move(compilation_units));
  }

  return true;
}

// Recursively search the given co_consts tuple for any code objects that are
// on the current jit-list, using the given module name to form a
// fully-qualified function name.
std::vector<BorrowedRef<PyCodeObject>> findNestedCodes(
    ModuleState& state,
    BorrowedRef<> module,
    BorrowedRef<> root_consts,
    bool traverse_ineligible) {
  std::queue<PyObject*> consts_tuples;
  UnorderedSet<PyCodeObject*> visited;
  std::vector<BorrowedRef<PyCodeObject>> result;

  consts_tuples.push(root_consts);
  while (!consts_tuples.empty()) {
    PyObject* consts = consts_tuples.front();
    consts_tuples.pop();

    for (size_t i = 0, size = PyTuple_GET_SIZE(consts); i < size; ++i) {
      BorrowedRef<PyCodeObject> code = PyTuple_GET_ITEM(consts, i);
      if (!PyCode_Check(code) || !visited.insert(code).second) {
        continue;
      }
      bool eligible = code->co_qualname != nullptr &&
          getCompilationEligibility(state, module, code) !=
              JitEligibility::Ineligible;
      if (eligible || traverse_ineligible) {
        consts_tuples.emplace(code->co_consts);
      }
      if (eligible) {
        result.emplace_back(code);
      }
    }
  }

  return result;
}

// Can the JIT take on compiling a function in the future?
//
// Callers install a JIT entry point and then ask this; when it says no they put
// the interpreted entry point back.  Leaving the JIT entry point installed is
// the whole registration: compileFunction() runs from it before the function
// executes on its next call (and can still choose to **not** compile), and
// compile_all() finds the function by that entry point when it walks the heap.
//
// The JIT will not keep the function alive, instead it will be informed that
// the function is being de-allocated via funcDestroyed() before the function
// goes away.
bool canCompileFunctionLater(CodeAllocator* code_allocator) {
  if (!isJitUsable()) {
    return false;
  }

  if (isOverMaxCodeSize(code_allocator)) {
    return false;
  }

  // Functions can be created re-entrantly while a worker preloads a callee
  // (e.g. imports or class bodies run annotation code). Registering them
  // here would race with the threaded compile, so defer them instead.
  if (ThreadedCompileContext::compileRunning()) {
    return false;
  }

  return true;
}

bool registerFunction(ModuleState& state, BorrowedRef<PyFunctionObject> func) {
  FreeThreadedJITEntrypointGuard guard;
  if (isJitFinalizing()) {
    return false;
  }

  // Attempt to attach already-compiled code even if the JIT is disabled, as
  // long as it hasn't been finalized.
  auto* ctx = jitCtx(state);
  if (ctx != nullptr && reoptFunc(*ctx, func)) {
    return true;
  }

  return canCompileFunctionLater(state.code_allocator.get());
}

PyObject* multithreaded_compile_test(PyObject* mod, PyObject*) {
  ModuleState& mod_state = *cinderx::getModuleState(mod);
  {
    FreeThreadedJITEntrypointGuard guard;
    if (!getConfig().multithreaded_compile_test) {
      PyErr_SetString(
          PyExc_NotImplementedError, "multithreaded_compile_test not enabled");
      return nullptr;
    }
    if (!isJitUsable()) {
      PyErr_SetString(
          PyExc_RuntimeError, "JIT is not available for compilation");
      return nullptr;
    }
    mod_state.compile_workers_attempted = 0;
    mod_state.compile_workers_retries = 0;
    JIT_LOG("(Re)compiling every unit the JIT still owes a compile");
    jitCtx(mod_state)->clearForMultithreadedCompileTest();
  }

  std::chrono::time_point start = std::chrono::steady_clock::now();
  if (!compile_all(mod_state)) {
    return nullptr;
  }
  std::chrono::time_point end = std::chrono::steady_clock::now();
  auto batch_compilation_time =
      std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

  JIT_LOG(
      "Took {} ms, compiles attempted: {}, compiles retried: {}",
      batch_compilation_time.count(),
      mod_state.compile_workers_attempted.load(),
      mod_state.compile_workers_retries.load());
  Py_RETURN_NONE;
}

PyObject* is_multithreaded_compile_test_enabled(PyObject*, PyObject*) {
  if (getConfig().multithreaded_compile_test) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

bool deoptFuncImpl(Context& ctx, BorrowedRef<PyFunctionObject> func) {
  // There appear to be instances where the runtime is finalizing and goes to
  // destroy the _cinderx module and deopt all compiled functions, only to find
  // that some of the compiled functions have already been zeroed out and
  // possibly deallocated.  In theory this should be covered by funcDestroyed()
  // but somewhere that isn't being triggered.  This is not a good solution but
  // it fixes some shutdown crashes for now.
  if (ftAtomicLoadPtrAcquire(func->func_module) == nullptr &&
      ftAtomicLoadPtrAcquire(func->func_qualname) == nullptr) {
    JIT_CHECK(
        Py_IsFinalizing(),
        "Trying to deopt destroyed function at {} when runtime is not "
        "finalizing",
        reinterpret_cast<void*>(func.get()));
    return false;
  }

  // See if we were deopted by disabling the JIT, if so we'll now stay deopted.
  if (BorrowedRef<CompiledFunction> parked = ctx.removeDeoptedFunc(func)) {
    parked->releaseDeoptedFunction(func);
    return true;
  }

  if (!isJitCompiled(func)) {
    return false;
  }
  // Hand back the reference the function took when it registered, which is
  // what the compiled entry point stands for.  This can be the last one - a
  // top-level compile has no other owner - and ~CompiledFunction() is built for
  // that: it defers the machine code until processDeferredCleanup() finds no
  // thread executing it, so a function may safely deopt itself from inside its
  // own JIT frame.  force_uncompile() has always released this way.
  //
  // What it may NOT do is run inside a GC heap walk, where freeing a tracked
  // object corrupts the generation list the walk is holding; see finalize().
  BorrowedRef<CompiledFunction> compiled = ctx.lookupFunc(func);
  if (compiled != nullptr && compiled->vectorcallEntry() == func->vectorcall) {
    // May free the compile, so nothing may touch it after this.
    compiled->removeFunction(func);
  } else {
    setVectorcall(func, getInterpretedVectorcall(func));
  }
  return true;
}

void uncompile(
    CompilerContext<Compiler>& ctx,
    BorrowedRef<PyFunctionObject> func) {
  // The sole caller is a module-bound API whose receiver retains the native
  // owner, so releasing the compile cannot destroy this context.
  deoptFuncImpl(ctx, func);
  ctx.forgetCode(func);
}

/*
 * De-optimize a function by setting it to run through the interpreter if it
 * had been previously JIT-compiled, releasing its compile.
 *
 * Return true if the function was previously JIT-compiled, false otherwise.
 */
bool deoptFunc(BorrowedRef<PyFunctionObject> func) {
  if (CompilerContext<Compiler>* ctx = jitCtx()) {
    return deoptFuncImpl(*ctx, func);
  }
  return false;
}

/*
 * De-optimize a function because the JIT is being disabled, PARKING it rather
 * than releasing it: the function stays registered with its compile and keeps
 * the reference it owns on it, so re-enabling the JIT is a matter of putting
 * the entry point back rather than compiling all over again.
 *
 * Return true if the function was previously JIT-compiled, false otherwise.
 */
bool deoptFuncForDisable(Context& ctx, BorrowedRef<PyFunctionObject> func) {
  if (!isJitCompiled(func)) {
    return false;
  }
  BorrowedRef<CompiledFunction> compiled = ctx.lookupFunc(func);
  if (compiled == nullptr) {
    return false;
  }
  compiled->deoptFunction(func);
  ctx.addDeoptedFunc(func, compiled);
  return true;
}

void disable_jit_impl(Context* ctx, bool deopt_all) {
  if (ctx == nullptr) {
    return;
  }

  std::vector<Ref<PyFunctionObject>> funcs;
  FreeThreadedJITEntrypointGuard guard;
  if (deopt_all) {
    funcs = getCompiledFunctions();
    size_t success = 0;
    for (auto& func : funcs) {
      if (deoptFuncForDisable(*ctx, func)) {
        success++;
      } else {
        JIT_DLOG("Failed to deopt compiled function '{}'", funcFullname(func));
      }
    }
    JIT_DLOG("Deopted {} compiled functions", success);
    patchJitGenAmSendForDeopt();
    deoptAllJitFramesOnStack();
  }

  if (isJitUsable()) {
    setJitState(State::kPaused);
#ifdef ENABLE_PREFORK_MODEL
    Ci_code_counters_frozen = true;
#endif
    JIT_DLOG("Disabled the JIT");
  }
}

PyObject* disable_jit(PyObject* mod, PyObject* args, PyObject* kwargs) {
  int deopt_all = 0;

  const char* keywords[] = {"deopt_all", nullptr};

  if (!PyArg_ParseTupleAndKeywords(
          args, kwargs, "|p", const_cast<char**>(keywords), &deopt_all)) {
    return nullptr;
  }

  disable_jit_impl(jitCtx(mod), deopt_all);

  Py_RETURN_NONE;
}

bool enable_jit_impl(Context* ctx) {
  if (isJitFinalizing()) {
    PyErr_SetString(PyExc_RuntimeError, "Cannot enable JIT during shutdown");
    return false;
  }
  if (ctx == nullptr) {
    PyErr_SetString(
        PyExc_RuntimeError,
        "Trying to re-enable the JIT but the JIT context is missing");
    return false;
  }
  if (isJitUsable()) {
    return true;
  }

  size_t count = 0;
  // Copy first: removeDeoptedFunc() erases entries from deoptedFuncs() as it
  // goes.
  std::vector<Ref<PyFunctionObject>> deopted;
  deopted.reserve(ctx->deoptedFuncs().size());
  for (auto& [func, compiled] : ctx->deoptedFuncs()) {
    deopted.emplace_back(Ref<PyFunctionObject>::create(func));
  }
  for (auto& func : deopted) {
    BorrowedRef<CompiledFunction> parked = ctx->removeDeoptedFunc(func);
    JIT_DCHECK(parked != nullptr, "deopted function book keeping mismatch");
    BorrowedRef<PyCodeObject> code{func->func_code};
    if (code->co_flags & CI_CO_SUPPRESS_JIT) {
      // Suppressed while it was parked, so it is never going back on that
      // entry point.
      parked->releaseDeoptedFunction(func);
      continue;
    }

    parked->reoptFunction(func);
    count++;
  }

  // Nothing should be left parked: reoptFunc() unparks everything it is given,
  // and a function that went away in the meantime took itself out.
  JIT_DCHECK(
      !ctx->deoptedFuncs().size(),
      "{} functions still parked after re-enabling the JIT",
      ctx->deoptedFuncs().size());

  unpatchJitGenAmSendForDeopt();
  setJitState(State::kRunning);
#ifdef ENABLE_PREFORK_MODEL
  Ci_code_counters_frozen = false;
#endif

  JIT_DLOG("Re-enabled the JIT and re-optimized {} functions", count);

  return true;
}

PyObject* enable_jit(PyObject* mod, PyObject* /* arg */) {
  bool enabled;
  {
    FreeThreadedJITEntrypointGuard guard;
    enabled = enable_jit_impl(jitCtx(mod));
  }

  if (!enabled) {
    return nullptr;
  }
  Py_RETURN_NONE;
}

// Check if there are any active callback registered through
// sys.monitoring.register_callback()
bool hasRegisteredMonitoringCallbacks() {
  auto is = PyInterpreterState_Get();
  for (int tool_id = 0; tool_id < PY_MONITORING_TOOL_IDS; ++tool_id) {
    // Skip the internal Python tool IDs used by sys.setprofile and
    // sys.settrace as these are internal (users can't call register_callback()
    // with these tool IDs) and their registered callbacks are never cleared
    if (tool_id == PY_MONITORING_SYS_PROFILE_ID ||
        tool_id == PY_MONITORING_SYS_TRACE_ID) {
      continue;
    }
    // Skip tool IDs that have been freed via sys.monitoring.free_tool_id().
    // CPython's free_tool_id only clears monitoring_tool_names but leaves
    // stale entries in monitoring_callables, so we must check the tool name
    // to avoid treating orphaned callbacks as active instrumentation.
    if (CiInterpPost(is)->monitoring_tool_names[tool_id] == nullptr) {
      continue;
    }
    for (int event_id = 0; event_id < _PY_MONITORING_EVENTS; ++event_id) {
      BorrowedRef<> entry =
          CiInterpPost(is)->monitoring_callables[tool_id][event_id];
      if (entry != nullptr && !Py_IsNone(entry)) {
        return true;
      }
    }
  }
  return false;
}

// Check if sys.setprofile or sys.settrace have active callbacks registered.
bool hasActiveLegacyTracing() {
  auto is = PyInterpreterState_Get();
  return CiInterpPost(is)->sys_profiling_threads > 0 ||
      CiInterpPost(is)->sys_tracing_threads > 0;
}

bool isInstrumentationActive() {
  return hasRegisteredMonitoringCallbacks() || hasActiveLegacyTracing();
}

// Returns false only if enable_jit_impl() fails (with Python exception set).
bool toggleJitBasedOnInstrumentationState(ModuleState& mod_state) {
  FreeThreadedJITEntrypointGuard guard;
  if (!isJitInitialized() || isJitFinalizing()) {
    return true;
  }
  if (isInstrumentationActive()) {
    if (!isJitPaused()) {
      disable_jit_impl(
          static_cast<Context*>(mod_state.jit_context.get()),
          true /* deopt_all */);
    }
    return true;
  }
  return enable_jit_impl(static_cast<Context*>(mod_state.jit_context.get()));
}

PyObject* callInstrumentedSysFunction(
    PyObject* original,
    PyObject* const* args,
    Py_ssize_t nargs) {
  ModuleOwner owner = retainModuleOwner();
  Ref<> result =
      Ref<>::steal(PyObject_Vectorcall(original, args, nargs, nullptr));
  if (result == nullptr) {
    return nullptr;
  }
  if (owner != nullptr &&
      !toggleJitBasedOnInstrumentationState(
          *cinderx::getModuleState(owner.get()))) {
    return nullptr;
  }
  return result.release();
}

// sys._getframe(0) returns the current frame without skipping incomplete
// frames, which a hidden frame is when the hidden function calls it directly.
// Reveal hidden frames first, which also lets callers see hidden functions.
PyObject* callRevealingSysFunction(
    PyObject* original,
    PyObject* const* args,
    Py_ssize_t nargs) {
  revealFrames(PyThreadState_Get());
  return PyObject_Vectorcall(original, args, nargs, nullptr);
}

PyMethodDef revealing_sys_getframe_def = {
    "_getframe",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(callRevealingSysFunction)),
    METH_FASTCALL,
    nullptr};

Ref<> makeInstrumentedSysFunction(PyMethodDef& def, BorrowedRef<> original) {
  Ref<> module = Ref<>::steal(PyObject_GetAttrString(original, "__module__"));
  if (module == nullptr) {
    return nullptr;
  }
  // sys keeps the original function alive; only an active call retains the JIT
  // owner, so installed hooks do not delay module teardown.
  return Ref<>::steal(PyCFunction_NewEx(&def, original, module));
}

// sys._getframe() with JitConfig::unlinked_frames. At depth 0, CPython's
// version returns the current frame without skipping incomplete frames,
// because the caller always has a frame of its own. A caller that doesn't link
// its root frame can run while the current frame is an interpreter entry frame,
// which can't become a frame object. Start from the first complete frame
// instead, and raise the error CPython raises for a stack that isn't deep
// enough if there isn't one.
PyObject* getframeSkippingIncomplete(
    PyObject* original,
    PyObject* const* args,
    Py_ssize_t nargs) {
#if PY_VERSION_HEX >= 0x030E0000
  PyThreadState* tstate = PyThreadState_Get();
  _PyInterpreterFrame* current = currentFrame(tstate);
  _PyInterpreterFrame* complete = _PyFrame_GetFirstComplete(current);
  if (complete == current) {
    return PyObject_Vectorcall(original, args, nargs, nullptr);
  }
  if (complete == nullptr) {
    PyErr_SetString(PyExc_ValueError, "call stack is not deep enough");
    return nullptr;
  }
  // The skipped frames stay linked below `complete`, and anything the call
  // runs (audit hooks) returns before they are made current again.
  setCurrentFrame(tstate, complete);
  PyObject* result = PyObject_Vectorcall(original, args, nargs, nullptr);
  setCurrentFrame(tstate, current);
  return result;
#else
  return PyObject_Vectorcall(original, args, nargs, nullptr);
#endif
}

PyMethodDef getframe_skipping_incomplete_def = {
    "_getframe",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(getframeSkippingIncomplete)),
    METH_FASTCALL,
    nullptr};

PyMethodDef instrumented_sys_monitoring_register_callback_def = {
    "register_callback",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(callInstrumentedSysFunction)),
    METH_FASTCALL,
    nullptr};

PyMethodDef instrumented_sys_monitoring_free_tool_id_def = {
    "free_tool_id",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(callInstrumentedSysFunction)),
    METH_FASTCALL,
    nullptr};

PyMethodDef instrumented_sys_setprofile_def = {
    "setprofile",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(callInstrumentedSysFunction)),
    METH_FASTCALL,
    nullptr};

PyMethodDef instrumented_sys_settrace_def = {
    "settrace",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(callInstrumentedSysFunction)),
    METH_FASTCALL,
    nullptr};

PyMethodDef instrumented_sys_setprofileallthreads_def = {
    "_setprofileallthreads",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(callInstrumentedSysFunction)),
    METH_FASTCALL,
    nullptr};

PyMethodDef instrumented_sys_settraceallthreads_def = {
    "_settraceallthreads",
    reinterpret_cast<PyCFunction>(
        reinterpret_cast<void (*)(void)>(callInstrumentedSysFunction)),
    METH_FASTCALL,
    nullptr};

// Patched version of sys.monitoring.register_callback().
// Intercepts callback registration/deregistration to disable/enable the JIT
// This is to handle debuggers/profilers attaching or detaching.
PyObject* patched_sys_monitoring_register_callback(
    PyObject* mod,
    PyObject* const* args,
    Py_ssize_t nargs) {
  auto mod_state = cinderx::getModuleState(mod);
  BorrowedRef<> original = mod_state->orig_sys_monitoring_register_callback;
  JIT_CHECK(
      original != nullptr,
      "Expecting to have sys.monitoring.register_callback already saved");

  // Run the original function first
  PyObject* result =
      PyObject_Vectorcall(original, args, nargs, nullptr /* kwnames */);
  if (result == nullptr) {
    return nullptr;
  }

  if (!toggleJitBasedOnInstrumentationState(*mod_state)) {
    Py_DECREF(result);
    return nullptr;
  }

  return result;
}

// Patched version of sys.monitoring.free_tool_id().
// Intercepts tool ID deallocation to re-enable the JIT when there are no more
// active monitoring callbacks. Without this, stale entries left in
// monitoring_callables by free_tool_id would cause the JIT to remain paused.
PyObject* patched_sys_monitoring_free_tool_id(
    PyObject* mod,
    PyObject* const* args,
    Py_ssize_t nargs) {
  auto mod_state = cinderx::getModuleState(mod);
  BorrowedRef<> original = mod_state->orig_sys_monitoring_free_tool_id;
  JIT_CHECK(
      original != nullptr,
      "Expecting to have sys.monitoring.free_tool_id already saved");

  // Run the original function first
  PyObject* result =
      PyObject_Vectorcall(original, args, nargs, nullptr /* kwnames */);
  if (result == nullptr) {
    return nullptr;
  }

  if (!toggleJitBasedOnInstrumentationState(*mod_state)) {
    Py_DECREF(result);
    return nullptr;
  }

  return result;
}

// Patched version of sys.setprofile().
// Intercepts profiler registration/deregistration to disable/enable the JIT.
PyObject*
patched_sys_setprofile(PyObject* mod, PyObject* const* args, Py_ssize_t nargs) {
  auto mod_state = cinderx::getModuleState(mod);
  BorrowedRef<> original = mod_state->orig_sys_setprofile;
  JIT_CHECK(
      original != nullptr, "Expecting to have sys.setprofile already saved");

  PyObject* result =
      PyObject_Vectorcall(original, args, nargs, nullptr /* kwnames */);
  if (result == nullptr) {
    return nullptr;
  }

  if (!toggleJitBasedOnInstrumentationState(*mod_state)) {
    Py_DECREF(result);
    return nullptr;
  }

  return result;
}

// Patched version of sys.settrace().
// Intercepts tracer registration/deregistration to disable/enable the JIT.
PyObject*
patched_sys_settrace(PyObject* mod, PyObject* const* args, Py_ssize_t nargs) {
  auto mod_state = cinderx::getModuleState(mod);
  BorrowedRef<> original = mod_state->orig_sys_settrace;
  JIT_CHECK(
      original != nullptr, "Expecting to have sys.settrace already saved");

  PyObject* result =
      PyObject_Vectorcall(original, args, nargs, nullptr /* kwnames */);
  if (result == nullptr) {
    return nullptr;
  }

  if (!toggleJitBasedOnInstrumentationState(*mod_state)) {
    Py_DECREF(result);
    return nullptr;
  }

  return result;
}

// Patched version of sys._setprofileallthreads(), which backs
// threading.setprofile_all_threads().
PyObject* patched_sys_setprofileallthreads(
    PyObject* mod,
    PyObject* const* args,
    Py_ssize_t nargs) {
  BorrowedRef<> original =
      cinderx::getModuleState(mod)->orig_sys_setprofileallthreads;
  JIT_CHECK(
      original != nullptr,
      "Expecting to have sys._setprofileallthreads already saved");
  return callInstrumentedSysFunction(original, args, nargs);
}

// Patched version of sys._settraceallthreads(), which backs
// threading.settrace_all_threads().
PyObject* patched_sys_settraceallthreads(
    PyObject* mod,
    PyObject* const* args,
    Py_ssize_t nargs) {
  BorrowedRef<> original =
      cinderx::getModuleState(mod)->orig_sys_settraceallthreads;
  JIT_CHECK(
      original != nullptr,
      "Expecting to have sys._settraceallthreads already saved");
  return callInstrumentedSysFunction(original, args, nargs);
}

// On free-threaded builds the GC walk stops the world. Take both recursive
// JIT locks before the walk so scheduling can't wait for a compiler thread
// that needs to reattach before releasing its locks.
template <typename Schedule>
void scheduleExistingFunctions(Schedule schedule) {
  if constexpr (kFreeThreadedBuild) {
    FreeThreadedJITEntrypointGuard guard;
    JITCompilationLock lock;
    walkFunctionObjects(schedule);
  } else {
    walkFunctionObjects(schedule);
  }
}

int compile_after_n_calls_impl(ModuleState& state, uint32_t calls) {
  if (isJitFinalizing()) {
    PyErr_SetString(PyExc_RuntimeError, "Cannot configure JIT during shutdown");
    return -1;
  }
  if (Ci_InitFrameEvalFunc() < 0) {
    return -1;
  }

  getMutableConfig().compile_after_n_calls = calls;

  // Schedule all pre-existing functions for compilation.
  scheduleExistingFunctions([&state](BorrowedRef<PyFunctionObject> func) {
    if (!isJitCompiled(func)) {
      scheduleJitCompile(state, func);
    }
  });

  JIT_DLOG("Configuring JIT to compile functions after {} calls", calls);

  return 0;
}

int compile_after_n_bytecodes_impl(ModuleState& state, uint32_t bytecodes) {
  if (isJitFinalizing()) {
    PyErr_SetString(PyExc_RuntimeError, "Cannot configure JIT during shutdown");
    return -1;
  }
  if (Ci_InitFrameEvalFunc() < 0) {
    return -1;
  }

  getMutableConfig().compile_after_n_bytecodes = bytecodes;
  scheduleExistingFunctions([&state](BorrowedRef<PyFunctionObject> func) {
    scheduleJitCompile(state, func);
  });

  JIT_DLOG(
      "Configuring JIT to compile functions after {} interpreted bytecodes",
      bytecodes);
  return 0;
}

PyObject* compile_after_n_calls(PyObject* mod, PyObject* arg) {
  Py_ssize_t calls = -1;
  if (!PyArg_Parse(arg, "n:compile_after_n_calls", &calls)) {
    return nullptr;
  }
  if (calls < 0 || calls > std::numeric_limits<uint32_t>::max()) {
    PyErr_Format(
        PyExc_ValueError,
        "Cannot configure JIT to compile functions after '%zd' calls",
        calls);
    return nullptr;
  }

  if (compile_after_n_calls_impl(*cinderx::getModuleState(mod), calls) < 0) {
    return nullptr;
  }

  Py_RETURN_NONE;
}

PyObject* compile_after_n_bytecodes(PyObject* mod, PyObject* arg) {
  Py_ssize_t bytecodes = -1;
  if (!PyArg_Parse(arg, "n:compile_after_n_bytecodes", &bytecodes)) {
    return nullptr;
  }
  if (bytecodes < 0 || bytecodes > std::numeric_limits<uint32_t>::max()) {
    PyErr_Format(
        PyExc_ValueError,
        "Cannot configure JIT to compile functions after '%zd' bytecodes",
        bytecodes);
    return nullptr;
  }
  if (compile_after_n_bytecodes_impl(
          *cinderx::getModuleState(mod), static_cast<uint32_t>(bytecodes)) <
      0) {
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* background_compile(PyObject* /* self */, PyObject* arg) {
  int enabled = -1;
  if (!PyArg_Parse(arg, "p:background_compile", &enabled)) {
    return nullptr;
  }

  getMutableConfig().background_compile = enabled;

  Py_RETURN_NONE;
}

PyObject* get_background_compile(PyObject* /* self */, PyObject*) {
  return PyBool_FromLong(getConfig().background_compile);
}

PyObject* background_compile_workers(PyObject* /* self */, PyObject* arg) {
  Py_ssize_t workers = -1;
  if (!PyArg_Parse(arg, "n:background_compile_workers", &workers)) {
    return nullptr;
  }
  if (workers < 1 || workers > 1000) {
    PyErr_Format(
        PyExc_ValueError,
        "Cannot configure background compilation with %zd workers",
        workers);
    return nullptr;
  }
  getMutableConfig().background_compile_workers = static_cast<size_t>(workers);
  // Applying a lower target lets idle workers exit on their own; a higher
  // target is picked up when the next compile is scheduled.  Growing the
  // pool here would need the same pre-warming and fork-handler setup as
  // starting it, which the scheduler already performs under its locks.
  if (auto* ctx = getContext()) {
    auto& reg = ctx->backgroundCompileRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    if (reg.worker_started) {
      reg.worker_target = static_cast<size_t>(workers);
      reg.queue_cv.notify_all();
    }
  }
  Py_RETURN_NONE;
}

PyObject* get_background_compile_workers(PyObject* /* self */, PyObject*) {
  return PyLong_FromSize_t(getConfig().background_compile_workers);
}

// Block until every background compile that is currently in flight has
// finished.  Releases the GIL, which the worker needs to finalize its compiles.
void waitForBackgroundCompiles(Context& ctx) {
  auto& reg = ctx.backgroundCompileRegistry();

  PyBeginAllowThreads allow_threads;
  std::unique_lock<std::mutex> lock(reg.mutex);
  reg.drain_cv.wait(lock, [&reg] { return reg.in_flight_count == 0; });
}

PyObject* wait_for_background_compiles(PyObject* mod, PyObject* /* args */) {
  // Test helper: block until all background compiles currently in flight have
  // completed.
  if (auto* ctx = jitCtx(mod)) {
    waitForBackgroundCompiles(*ctx);
  }
  Py_RETURN_NONE;
}

// Take a still-queued background compile of func back from the worker so the
// caller can compile it itself.
bool reclaimQueuedBackgroundCompile(
    Context& ctx,
    BorrowedRef<PyFunctionObject> func) {
  CompilationKey key{func};
  // Destroyed once the registry lock is released: dropping the task's
  // references can run arbitrary Python code, which would re-enter the JIT.
  std::unique_ptr<BackgroundCompileTask> reclaimed;
  {
    auto& reg = ctx.backgroundCompileRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    auto it = std::find_if(
        reg.queue.begin(),
        reg.queue.end(),
        [&key](const std::unique_ptr<BackgroundCompileTask>& task) {
          return task->expected == nullptr &&
              CompilationKey{task->code, task->builtins, task->globals} == key;
        });
    if (it == reg.queue.end()) {
      return false;
    }
    reclaimed = std::move(*it);
    reg.queue.erase(it);
    if (reg.in_flight_count) {
      reg.in_flight_count--;
    }
    reg.drain_cv.notify_all();
  }

  // Hand the admission back so the caller's compile can claim it.
  ctx.removeActiveCompile(key);
  return true;
}

PyObject* auto_jit(PyObject* mod, PyObject* /* arg */) {
  ModuleState& state = *cinderx::getModuleState(mod);
  if (compile_after_n_calls_impl(state, kDefaultAutoJitCallThreshold) < 0) {
    return nullptr;
  }
  if (compile_after_n_bytecodes_impl(state, kDefaultAutoJitBytecodeThreshold) <
      0) {
    return nullptr;
  }

  Py_RETURN_NONE;
}

BorrowedRef<PyFunctionObject> get_func_arg(
    const char* method_name,
    BorrowedRef<> arg) {
  // Unwrap bound methods, classmethods, and staticmethods into their inner
  // functions.
  BorrowedRef<> func = arg;
  if (PyMethod_Check(arg)) {
    func = PyMethod_GET_FUNCTION(arg);
  } else if (
      Py_TYPE(arg) == &PyClassMethod_Type ||
      Py_TYPE(arg) == &PyStaticMethod_Type) {
    // An uninitialized classmethod or staticmethod has no callable.
    func = Ci_PyClassMethod_GetFunc(arg);
    if (func == nullptr) {
      func = arg;
    }
  }

  if (PyFunction_Check(func)) {
    return BorrowedRef<PyFunctionObject>{func};
  }

  PyErr_Format(
      PyExc_TypeError,
      "%s expected a Python callable, received '%s' object",
      method_name,
      Py_TYPE(func)->tp_name);
  return nullptr;
}

PyObject* precompile_all(PyObject* mod, PyObject* args, PyObject* kwargs) {
  if (!isJitUsable()) {
    Py_RETURN_FALSE;
  }

  // Default value of 0 means to read the value from the jit::Config if it
  // exists, otherwise do it all inline on the same thread.
  Py_ssize_t workers = 0;
  const char* keywords[] = {"workers", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args, kwargs, "|n", const_cast<char**>(keywords), &workers)) {
    return nullptr;
  }
  if (workers < 0) {
    PyErr_Format(
        PyExc_ValueError,
        "Cannot call precompile_all with %ld workers",
        workers);
    return nullptr;
  }
  if (workers > 1000) {
    PyErr_Format(
        PyExc_ValueError,
        "Trying to call precompile_all with %ld workers which seems like too "
        "much",
        workers);
    return nullptr;
  }

  try {
    if (!compile_all(*cinderx::getModuleState(mod), workers)) {
      return nullptr;
    }
  } catch (const std::exception& exn) {
    setRuntimeError(exn);
    return nullptr;
  }

  Py_RETURN_TRUE;
}

PyObject* force_compile(PyObject* mod, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func = get_func_arg("force_compile", arg);
  if (func == nullptr) {
    return nullptr;
  }
  if (!isJitUsable()) {
    Py_RETURN_FALSE;
  } else if (isJitCompiled(func)) {
    Py_RETURN_TRUE;
  }

  if (Ci_InitFrameEvalFunc() < 0) {
    return nullptr;
  }

  ModuleState* state = cinderx::getModuleState(mod);
  if (state == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "PYJIT_NOT_INITIALIZED");
    return nullptr;
  }

  // A background compile may already have claimed this function.  Waiting for
  // the worker to reach it could take arbitrarily long, so take a queued task
  // over and compile it right here instead.
  if (auto* ctx = jitCtx(*state)) {
    reclaimQueuedBackgroundCompile(*ctx, func);
  }

  // Compile the function.
  Result result;
  try {
    result = compileFunction(*state, func);
  } catch (const std::exception& exn) {
    // Surface C++ exceptions to the caller immediately.
    setRuntimeError(exn);
    return nullptr;
  }

  switch (result) {
    case Result::OK:
      Py_RETURN_TRUE;
    case Result::ALREADY_SCHEDULED:
      // The compile wasn't in the queue to be reclaimed, so the background
      // worker is part-way through it.  Wait for it to land rather than
      // reporting a failure.
      if (auto* ctx = jitCtx(mod)) {
        waitForBackgroundCompiles(*ctx);
      }
      if (isJitCompiled(func)) {
        Py_RETURN_TRUE;
      }
      // Strange case, the function is being compiled by a different thread.
      // Shouldn't happen, but don't die if it does.
      Py_RETURN_FALSE;
    case Result::PAUSED:
      PyErr_SetString(
          PyExc_RuntimeError,
          "Compilation failed because the JIT was paused, but that shouldn't "
          "be possible as this case was already checked");
      return nullptr;
    case Result::CANNOT_SPECIALIZE:
      PyErr_SetString(PyExc_RuntimeError, "PYJIT_RESULT_CANNOT_SPECIALIZE");
      return nullptr;
    case Result::NOT_ON_JITLIST:
      PyErr_SetString(PyExc_RuntimeError, "PYJIT_RESULT_NOT_ON_JITLIST");
      return nullptr;
    case Result::UNKNOWN_ERROR:
      PyErr_SetString(PyExc_RuntimeError, "PYJIT_RESULT_UNKNOWN_ERROR");
      return nullptr;
    case Result::NOT_INITIALIZED:
      PyErr_SetString(PyExc_RuntimeError, "PYJIT_NOT_INITIALIZED");
      return nullptr;
    case Result::NO_PRELOADER:
      PyErr_SetString(PyExc_RuntimeError, "PYJIT_RESULT_NO_PRELOADER");
      return nullptr;
    case Result::OVER_MAX_CODE_SIZE:
      PyErr_SetString(PyExc_RuntimeError, "PYJIT_OVER_MAX_CODE_SIZE");
      return nullptr;
    case Result::PYTHON_EXCEPTION:
      return nullptr;
  }
  PyErr_Format(
      PyExc_RuntimeError,
      "Unhandled compilation result: %d",
      static_cast<int>(result));
  return nullptr;
}

PyObject* lazy_compile(PyObject* mod, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func = get_func_arg("lazy_compile", arg);
  if (func == nullptr) {
    return nullptr;
  }
  FreeThreadedJITEntrypointGuard guard;

  if (!isJitUsable() || isJitCompiled(func)) {
    Py_RETURN_FALSE;
  }

  if (Ci_InitFrameEvalFunc() < 0) {
    return nullptr;
  }

  setVectorcall(func, forcedJitVectorcall);
  if (!registerFunction(*cinderx::getModuleState(mod), func)) {
    setVectorcall(func, getInterpretedVectorcall(func));
    Py_RETURN_FALSE;
  }

  Py_RETURN_TRUE;
}

// Uncompile a function by returning it to its non-jitted version.
PyObject* force_uncompile(PyObject* mod, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func = get_func_arg("force_uncompile", arg);
  if (func == nullptr) {
    return nullptr;
  }
  std::vector<Ref<CompiledFunction>> released;
  Ref<CompiledFunction> keepalive;
  FreeThreadedJITEntrypointGuard guard;

  if (!isJitCompiled(func)) {
    Py_RETURN_FALSE;
  }

  if constexpr (kFreeThreadedBuild) {
    // Keep the compile alive before funcDestroyed() drops the function-owned
    // reference. In free-threaded builds that decref may be processed
    // asynchronously by the object's owning thread.
    if (auto* ctx = jitCtx(mod)) {
      keepalive = Ref<CompiledFunction>::create(ctx->lookupFunc(func));
    }
  }

  // "Destroy" the function from the perspective of the JIT, effectively erasing
  // all traces of it from the metadata.
  released = funcDestroyed(*cinderx::getModuleState(mod), func);

  if (CompilerContext<Compiler>* ctx = jitCtx(mod)) {
    uncompile(*ctx, func);
  }

  Py_RETURN_TRUE;
}

PyObject* get_compile_after_n_calls(PyObject* /* self */, PyObject*) {
  auto limit = getConfig().compile_after_n_calls;
  if (limit.has_value()) {
    return PyLong_FromLong(*limit);
  }
  Py_RETURN_NONE;
}

PyObject* get_compile_after_n_bytecodes(PyObject* /* self */, PyObject*) {
  auto limit = getConfig().compile_after_n_bytecodes;
  if (limit.has_value()) {
    return PyLong_FromUnsignedLongLong(*limit);
  }
  Py_RETURN_NONE;
}

PyObject* is_enabled(PyObject* /* self */, PyObject* /* args */) {
  return PyBool_FromLong(isJitUsable());
}

PyObject* count_interpreted_calls(PyObject* /* self */, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func =
      get_func_arg("count_interpreted_calls", arg);
  if (func == nullptr) {
    return nullptr;
  }
  BorrowedRef<PyCodeObject> code{func->func_code};
  return PyLong_FromSize_t(codeCallCount(code));
}

PyObject* count_interpreted_bytecodes(PyObject* /* self */, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func =
      get_func_arg("count_interpreted_bytecodes", arg);
  if (func == nullptr) {
    return nullptr;
  }
  BorrowedRef<PyCodeObject> code{func->func_code};
  return PyLong_FromSize_t(codeInterpretedBytecodeCount(code));
}

PyObject* is_jit_compiled(PyObject* /* self */, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func = get_func_arg("is_jit_compiled", arg);
  return func != nullptr ? PyBool_FromLong(isJitCompiled(func)) : nullptr;
}

PyObject* set_max_code_size(PyObject* /* self */, PyObject* arg) {
  Py_ssize_t new_size;
  if (!PyArg_Parse(arg, "n:set_max_code_size", &new_size)) {
    return nullptr;
  }
  if (new_size < 0) {
    PyErr_Format(
        PyExc_ValueError, "max_code_size cannot be negative: %zd", new_size);
    return nullptr;
  }
  getMutableConfig().max_code_size = static_cast<size_t>(new_size);
  Py_RETURN_NONE;
}

// Debug hook: hand back the CompiledFunction backing a function, if any.  The
// JIT keeps it as a logical reference rather than putting it anywhere the user
// can see, so this is the only way to observe compile reuse from Python.
PyObject* get_compiled_function(PyObject* mod, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func =
      get_func_arg("get_compiled_function", arg);
  if (func == nullptr) {
    return nullptr;
  }
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    Py_RETURN_NONE;
  }
  BorrowedRef<CompiledFunction> compiled = ctx->lookupFunc(func);
  // If the vector call entry doesn't match the CompiledFunction then
  // the function isn't actually compiled (it may have been deopted)
  if (compiled == nullptr || compiled->vectorcallEntry() != func->vectorcall) {
    Py_RETURN_NONE;
  }
  return Py_NewRef(reinterpret_cast<PyObject*>(compiled.get()));
}

PyObject* print_hir(PyObject* mod, PyObject* func) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "JIT is not initialized");
    return nullptr;
  }
  if (!PyFunction_Check(func)) {
    PyErr_SetString(PyExc_TypeError, "arg 1 must be a function");
    return nullptr;
  }

  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  if (compiled_func == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "function is not jit compiled");
    return nullptr;
  }

  try {
    compiled_func->printHIR();
  } catch (const std::exception& exn) {
    setRuntimeError(exn);
    return nullptr;
  }
  Py_RETURN_NONE;
}

PyObject* disassemble(PyObject* mod, PyObject* func) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "JIT is not initialized");
    return nullptr;
  }
  if (!PyFunction_Check(func)) {
    PyErr_SetString(PyExc_TypeError, "arg 1 must be a function");
    return nullptr;
  }

  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  if (compiled_func == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "function is not jit compiled");
    return nullptr;
  }

  compiled_func->disassemble();
  Py_RETURN_NONE;
}

PyObject* get_jit_list(PyObject* mod, PyObject*) {
  if (auto jit_list = cinderx::getModuleState(mod)->jit_list.get()) {
    return jit_list->getList().release();
  }

  Py_RETURN_NONE;
}

// Create a new JIT list if one doesn't exist yet, returning true if a new list
// was made.
bool ensureJitList(ModuleState& state) {
  if (state.jit_list.get() != nullptr) {
    return false;
  }
  std::unique_ptr<JITList> jit_list;
  if (getConfig().allow_jit_list_wildcards) {
    jit_list = WildcardJITList::create();
  } else {
    jit_list = JITList::create();
  }
  state.jit_list = std::move(jit_list);
  return true;
}

void deleteJitList(ModuleState& state) {
  state.jit_list = nullptr;
}

// Reschedule all functions on the JIT list for compilation.  Run when the JIT
// list is modified.
int rescheduleJitList(ModuleState& state) {
  if (Ci_InitFrameEvalFunc() < 0) {
    return -1;
  }

#ifndef ENABLE_CODE_OBJECT_GC
  // Cached nested-function eligibility was computed against the old JIT list,
  // so it has to be recomputed before anything consults it again.
  if (auto* ctx = static_cast<Context*>(state.jit_context.get())) {
    ctx->refreshNestedCompileData(state);
  }

#endif

  scheduleExistingFunctions([&state](BorrowedRef<PyFunctionObject> func) {
    auto jit_list = state.jit_list.get();
    if (jit_list->lookupFunc(func)) {
      if (!isJitCompiled(func)) {
        scheduleJitCompile(state, func);
      }
    }
  });

  return 0;
}

PyObject* append_jit_list(PyObject* mod, PyObject* arg) {
  if (!PyUnicode_Check(arg)) {
    PyErr_Format(
        PyExc_TypeError,
        "append_jit_list expected a file path string, received '%s' object",
        Py_TYPE(arg)->tp_name);
    return nullptr;
  }

  Py_ssize_t line_len;
  const char* line_str = PyUnicode_AsUTF8AndSize(arg, &line_len);
  if (line_str == nullptr) {
    return nullptr;
  }
  std::string_view line{
      line_str, static_cast<std::string::size_type>(line_len)};

  ModuleState& state = *cinderx::getModuleState(mod);
  bool new_list = ensureJitList(state);

  // Parse in the new line.  If that fails and a new list was created, delete
  // it.
  auto jit_list = state.jit_list.get();
  if (!jit_list->parseLine(line)) {
    if (new_list) {
      deleteJitList(state);
    }
    PyErr_Format(
        PyExc_RuntimeError, "Failed to parse new JIT list line %U", arg);
    return nullptr;
  }

  if (rescheduleJitList(state) < 0) {
    return nullptr;
  }

  Py_RETURN_NONE;
}

PyObject* read_jit_list(PyObject* mod, PyObject* arg) {
  if (!PyUnicode_Check(arg)) {
    PyErr_Format(
        PyExc_TypeError,
        "read_jit_list expected a file path string, received '%s' object",
        Py_TYPE(arg)->tp_name);
    return nullptr;
  }

  const char* path = PyUnicode_AsUTF8(arg);
  if (path == nullptr) {
    return nullptr;
  }

  // Create a new JIT list if one doesn't exist yet.
  ModuleState& state = *cinderx::getModuleState(mod);
  bool new_list = ensureJitList(state);

  // Parse in the new file.  If that fails and a new list was created, delete
  // it.
  auto jit_list = state.jit_list.get();
  try {
    jit_list->parseFile(path);
  } catch (const std::exception& exn) {
    if (new_list) {
      deleteJitList(state);
    }

    PyErr_SetString(PyExc_RuntimeError, exn.what());
    return nullptr;
  }

  if (rescheduleJitList(state) < 0) {
    return nullptr;
  }

  Py_RETURN_NONE;
}

PyObject* get_compiled_functions(PyObject* /* self */, PyObject*) {
  // PyList_Append allocates, so gather the functions during the visit and build
  // the list once the traversal is over.
  auto funcs = Ref<>::steal(PyList_New(0));
  if (funcs == nullptr) {
    return nullptr;
  }
  for (auto& func : getCompiledFunctions()) {
    if (PyList_Append(funcs, func) < 0) {
      return nullptr;
    }
  }
  return funcs.release();
}

PyObject* get_compilation_time(PyObject* mod, PyObject*) {
  auto* ctx = jitCtx(mod);
  auto time = ctx != nullptr ? ctx->totalCompileTime()
                             : std::chrono::milliseconds::zero();
  return PyLong_FromLong(time.count());
}

PyObject* get_function_compilation_time(PyObject* mod, PyObject* arg) {
  if (arg == nullptr || !PyFunction_Check(arg)) {
    Py_RETURN_NONE;
  }
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    Py_RETURN_NONE;
  }

  BorrowedRef<PyFunctionObject> func{arg};
  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  if (compiled_func == nullptr) {
    Py_RETURN_NONE;
  }

  auto compile_time = std::chrono::duration_cast<std::chrono::milliseconds>(
      compiled_func->compileTime());
  return PyLong_FromLong(compile_time.count());
}

PyObject* get_inlined_functions_stats(PyObject* mod, PyObject* arg) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr || !PyFunction_Check(arg)) {
    Py_RETURN_NONE;
  }
  BorrowedRef<PyFunctionObject> func{arg};
  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  if (compiled_func == nullptr) {
    Py_RETURN_NONE;
  }

  auto const& stats = compiled_func->inlinedFunctionsStats();
  auto py_stats = Ref<>::steal(PyDict_New());
  if (py_stats == nullptr) {
    return nullptr;
  }
  auto num_inlined_functions =
      Ref<>::steal(PyLong_FromSize_t(stats.num_inlined_functions));
  if (num_inlined_functions == nullptr) {
    return nullptr;
  }
  if (PyDict_SetItemString(
          py_stats, "num_inlined_functions", num_inlined_functions) < 0) {
    return nullptr;
  }
  auto failure_stats = Ref<>::steal(PyDict_New());
  if (failure_stats == nullptr) {
    return nullptr;
  }
  for (const auto& [reason, functions] : stats.failure_stats) {
    auto py_failure_reason =
        Ref<>::steal(PyUnicode_InternFromString(getInlineFailureName(reason)));
    if (py_failure_reason == nullptr) {
      return nullptr;
    }
    auto py_functions_set = Ref<>::steal(PySet_New(nullptr));
    if (py_functions_set == nullptr) {
      return nullptr;
    }
    if (PyDict_SetItem(failure_stats, py_failure_reason, py_functions_set) <
        0) {
      return nullptr;
    }
    for (const auto& function : functions) {
      auto py_function = Ref<>::steal(PyUnicode_FromString(function.c_str()));
      if (PySet_Add(py_functions_set, py_function) < 0) {
        return nullptr;
      }
    }
  }
  if (PyDict_SetItemString(py_stats, "failure_stats", failure_stats) < 0) {
    return nullptr;
  }
  return py_stats.release();
}

PyObject* get_num_inlined_functions(PyObject* mod, PyObject* arg) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr || !PyFunction_Check(arg)) {
    return PyLong_FromLong(0);
  }
  BorrowedRef<PyFunctionObject> func{arg};
  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  int size = compiled_func != nullptr
      ? compiled_func->inlinedFunctionsStats().num_inlined_functions
      : 0;
  return PyLong_FromLong(size);
}

PyObject* get_function_hir_opcode_counts(PyObject* mod, PyObject* arg) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr || !PyFunction_Check(arg)) {
    Py_RETURN_NONE;
  }
  BorrowedRef<PyFunctionObject> func{arg};
  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  if (compiled_func == nullptr) {
    Py_RETURN_NONE;
  }

  const hir::OpcodeCounts& counts = compiled_func->hirOpcodeCounts();
  Ref<> dict = Ref<>::steal(PyDict_New());
  if (dict == nullptr) {
    return nullptr;
  }
#define HIR_OP(OPNAME)                                                 \
  {                                                                    \
    const size_t idx = static_cast<size_t>(hir::Opcode::k##OPNAME);    \
    if (int count = counts.at(idx); count != 0) {                      \
      Ref<> count_obj = Ref<>::steal(PyLong_FromLong(count));          \
      if (count_obj == nullptr) {                                      \
        return nullptr;                                                \
      }                                                                \
      auto opname = Ref<>::steal(PyUnicode_InternFromString(#OPNAME)); \
      if (opname == nullptr) {                                         \
        return nullptr;                                                \
      }                                                                \
      if (PyDict_SetItem(dict, opname, count_obj) < 0) {               \
        return nullptr;                                                \
      }                                                                \
    }                                                                  \
  }
  FOREACH_OPCODE(HIR_OP)
#undef HIR_OP
  return dict.release();
}

PyObject* would_tag_if_deferred(
    PyObject* /* self */,
    [[maybe_unused]] PyObject* arg) {
#ifdef Py_GIL_DISABLED
  if (jit::taggedPyObjectBits(rt::tagIfDeferred(arg)) !=
      reinterpret_cast<uintptr_t>(arg)) {
    Py_RETURN_TRUE;
  }
#endif
  Py_RETURN_FALSE;
}

PyObject* mlock_profiler_dependencies(PyObject* mod, PyObject*) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    Py_RETURN_NONE;
  }
  ctx->mlockProfilerDependencies();
  Py_RETURN_NONE;
}

PyObject* page_in_profiler_dependencies(PyObject* mod, PyObject*) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    return PyList_New(0);
  }
  Ref<> qualnames = ctx->pageInProfilerDependencies();
  return qualnames.release();
}

PyObject* check(PyObject* obj) {
  if (obj == nullptr) {
    throw CAPIError();
  }
  return obj;
}

int check(int ret) {
  if (ret < 0) {
    throw CAPIError();
  }
  return ret;
}

// Appends deopt event dicts to stats: one per guilty type if profiled,
// or a single "<none>" event otherwise.
void collect_deopt_stat(
    const DeoptStat& stat,
    const DeoptMetadata& meta,
    BorrowedRef<> stats) {
  DEFINE_STATIC_STRING(count);
  DEFINE_STATIC_STRING(description);
  DEFINE_STATIC_STRING(filename);
  DEFINE_STATIC_STRING(func_qualname);
  DEFINE_STATIC_STRING(guilty_type);
  DEFINE_STATIC_STRING(lineno);
  DEFINE_STATIC_STRING(normal);
  DEFINE_STATIC_STRING(int);
  DEFINE_STATIC_STRING(reason);

  const DeoptFrameMetadata& frame_meta = meta.innermostFrame();
  BorrowedRef<PyCodeObject> code = frame_meta.code();

  auto func_qualname = code->co_qualname;
  BCOffset line_offset = frame_meta.causeInstrIdx();
  int lineno_raw = code->co_linetable != nullptr
      ? PyCode_Addr2Line(code, line_offset.value())
      : -1;
  auto lineno = Ref<>::steal(check(PyLong_FromLong(lineno_raw)));
  auto reason =
      Ref<>::steal(check(PyUnicode_FromString(deoptReasonName(meta.reason))));
  auto description =
      Ref<>::steal(check(PyUnicode_FromString(meta.descrString().c_str())));

  // Helper to create an event dict with a given count value.
  auto append_event = [&](size_t count_raw, const char* type_name) {
    auto event = Ref<>::steal(check(PyDict_New()));
    auto normals = Ref<>::steal(check(PyDict_New()));
    auto ints = Ref<>::steal(check(PyDict_New()));

    check(PyDict_SetItem(event, s_normal, normals));
    check(PyDict_SetItem(event, s_int, ints));
    check(PyDict_SetItem(normals, s_func_qualname, func_qualname));
    check(PyDict_SetItem(normals, s_filename, code->co_filename));
    check(PyDict_SetItem(ints, s_lineno, lineno));
    check(PyDict_SetItem(normals, s_reason, reason));
    check(PyDict_SetItem(normals, s_description, description));

    auto count = Ref<>::steal(check(PyLong_FromSize_t(count_raw)));
    check(PyDict_SetItem(ints, s_count, count));
    auto type_str = Ref<>::steal(check(PyUnicode_InternFromString(type_name)));
    check(PyDict_SetItem(normals, s_guilty_type, type_str));
    check(PyList_Append(stats, event));
  };

  // For deopts with type profiles, add a copy of the dict with counts for
  // each type, including "other".
  if (!stat.types.empty()) {
    for (size_t i = 0; i < stat.types.size && stat.types.types[i] != nullptr;
         ++i) {
      append_event(
          stat.types.counts[i], typeFullname(stat.types.types[i]).c_str());
    }
    if (stat.types.other > 0) {
      append_event(stat.types.other, "<other>");
    }
  } else {
    append_event(stat.count, "<none>");
  }
}

Ref<> make_deopt_stats(Context& ctx) {
  auto stats = Ref<>::steal(check(PyList_New(0)));

  for (auto& pair : ctx.compiledCodes()) {
    const BorrowedRef<CompiledFunction> compiled_func = pair.second;
    const CodeRuntime* code_runtime = compiled_func->runtime();

    auto const& deopt_metadatas = code_runtime->deoptMetadatas();
    for (size_t deopt_idx = 0; deopt_idx < deopt_metadatas.size();
         ++deopt_idx) {
      const DeoptMetadata& meta = deopt_metadatas[deopt_idx];

      ctx.ifDeoptStat(code_runtime, deopt_idx, [&](const auto& stat) {
        collect_deopt_stat(stat, meta, stats);
      });
    }
  }

  ctx.clearDeoptStats();

  return stats;
}

PyObject* getAndClearRuntimeStats(Context& ctx) {
  auto stats = Ref<>::steal(PyDict_New());
  if (stats == nullptr) {
    return nullptr;
  }

  try {
    Ref<> deopt_stats = make_deopt_stats(ctx);
    check(PyDict_SetItemString(stats, "deopt", deopt_stats));
  } catch (const CAPIError&) {
    return nullptr;
  }

  return stats.release();
}

PyObject* get_and_clear_runtime_stats(PyObject* mod, PyObject*) {
  return getAndClearRuntimeStats(*jitCtx(mod));
}

PyObject* clear_runtime_stats(PyObject* mod, PyObject*) {
  jitCtx(mod)->clearDeoptStats();
  Py_RETURN_NONE;
}

PyObject* get_compiled_size(PyObject* mod, PyObject* arg) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    return PyLong_FromLong(0);
  }
  BorrowedRef<PyFunctionObject> func = get_func_arg("get_compiled_size", arg);
  if (func == nullptr) {
    return nullptr;
  }
  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  int size = compiled_func != nullptr ? compiled_func->codeSize() : -1;
  return PyLong_FromLong(size);
}

PyObject* get_compiled_stack_size(PyObject* mod, PyObject* arg) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    return PyLong_FromLong(0);
  }
  BorrowedRef<PyFunctionObject> func =
      get_func_arg("get_compiled_stack_size", arg);
  if (func == nullptr) {
    return nullptr;
  }
  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  int size = compiled_func != nullptr ? compiled_func->stackSize() : -1;
  return PyLong_FromLong(size);
}

PyObject* get_compiled_spill_stack_size(PyObject* mod, PyObject* arg) {
  auto* ctx = jitCtx(mod);
  if (ctx == nullptr) {
    return PyLong_FromLong(0);
  }
  BorrowedRef<PyFunctionObject> func =
      get_func_arg("get_compiled_spill_stack_size", arg);
  if (func == nullptr) {
    return nullptr;
  }
  CompiledFunction* compiled_func = ctx->lookupFunc(func);
  int size = compiled_func != nullptr ? compiled_func->spillStackSize() : -1;
  return PyLong_FromLong(size);
}

PyObject* get_and_clear_inline_cache_stats(PyObject* mod, PyObject*) {
  auto* ctx = jitCtx(mod);
  auto stats = Ref<>::steal(PyDict_New());
  if (stats == nullptr) {
    return nullptr;
  }
  if (ctx == nullptr) {
    return stats.release();
  }

  auto make_inline_cache_stats = [](PyObject* stats, CacheStats& cache_stats) {
    auto result = Ref<>::steal(check(PyDict_New()));
    auto filename = Ref<>::steal(
        check(PyUnicode_InternFromString(cache_stats.filename.c_str())));
    check(PyDict_SetItemString(result, "filename", filename));
    auto method = Ref<>::steal(
        check(PyUnicode_InternFromString(cache_stats.method_name.c_str())));
    check(PyDict_SetItemString(result, "method", method));
    auto cache_misses_dict = Ref<>::steal(check(PyDict_New()));
    check(PyDict_SetItemString(result, "cache_misses", cache_misses_dict));
    for (auto& [key, miss] : cache_stats.misses) {
      auto py_key = Ref<>::steal(check(PyUnicode_FromString(key.c_str())));
      auto miss_dict = Ref<>::steal(check(PyDict_New()));
      auto count = Ref<>::steal(check(PyLong_FromLong(miss.count)));
      check(PyDict_SetItemString(miss_dict, "count", count));
      auto reason = Ref<>::steal(check(PyUnicode_InternFromString(
          std::string(cacheMissReason(miss.reason)).c_str())));
      check(PyDict_SetItemString(miss_dict, "reason", reason));

      check(PyDict_SetItem(cache_misses_dict, py_key, miss_dict));
    }
    check(PyList_Append(stats, result));
  };
  auto load_method_stats = Ref<>::steal(check(PyList_New(0)));
  check(PyDict_SetItemString(stats, "load_method_stats", load_method_stats));
  for (auto& cache_stats : ctx->getAndClearLoadMethodCacheStats()) {
    make_inline_cache_stats(load_method_stats, cache_stats);
  }

  auto load_type_method_stats = Ref<>::steal(check(PyList_New(0)));
  check(PyDict_SetItemString(
      stats, "load_type_method_stats", load_type_method_stats));
  for (auto& cache_stats : ctx->getAndClearLoadTypeMethodCacheStats()) {
    make_inline_cache_stats(load_type_method_stats, cache_stats);
  }

  return stats.release();
}

PyObject* jit_suppress(PyObject* /* self */, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func = get_func_arg("jit_suppress", arg);
  if (func == nullptr) {
    return nullptr;
  }

  BorrowedRef<PyCodeObject> code{func->func_code};
  code->co_flags |= CI_CO_SUPPRESS_JIT;

  Py_INCREF(arg);
  return arg;
}

// Unsuppress a function that was suppressed by jit_suppress. This will allow it
// to be compiled in the future.
PyObject* jit_unsuppress(PyObject* /* self */, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func = get_func_arg("jit_unsuppress", arg);
  if (func == nullptr) {
    return nullptr;
  }

  BorrowedRef<PyCodeObject> code{func->func_code};
  code->co_flags &= ~CI_CO_SUPPRESS_JIT;

  Py_INCREF(arg);
  return arg;
}

PyObject* get_allocator_stats(PyObject* mod, PyObject*) {
  auto base_allocator = cinderx::getModuleState(mod)->code_allocator.get();
  if (base_allocator == nullptr) {
    Py_RETURN_NONE;
  }

  auto stats = Ref<>::steal(PyDict_New());
  if (stats == nullptr) {
    return nullptr;
  }

  auto used_bytes =
      Ref<>::steal(PyLong_FromSize_t(base_allocator->usedBytes()));
  if (used_bytes == nullptr ||
      PyDict_SetItemString(stats, "used_bytes", used_bytes) < 0) {
    return nullptr;
  }
  auto max_bytes = Ref<>::steal(PyLong_FromSize_t(getConfig().max_code_size));
  if (max_bytes == nullptr ||
      PyDict_SetItemString(stats, "max_bytes", max_bytes) < 0) {
    return nullptr;
  }

  auto allocator = dynamic_cast<CodeAllocatorCinder*>(base_allocator);
  if (allocator == nullptr) {
    return stats.release();
  }

  auto lost_bytes = Ref<>::steal(PyLong_FromSize_t(allocator->lostBytes()));
  if (lost_bytes == nullptr ||
      PyDict_SetItemString(stats, "lost_bytes", lost_bytes) < 0) {
    return nullptr;
  }
  auto fragmented_allocs =
      Ref<>::steal(PyLong_FromSize_t(allocator->fragmentedAllocs()));
  if (fragmented_allocs == nullptr ||
      PyDict_SetItemString(stats, "fragmented_allocs", fragmented_allocs) < 0) {
    return nullptr;
  }
  auto huge_allocs = Ref<>::steal(PyLong_FromSize_t(allocator->hugeAllocs()));
  if (huge_allocs == nullptr ||
      PyDict_SetItemString(stats, "huge_allocs", huge_allocs) < 0) {
    return nullptr;
  }
  return stats.release();
}

PyObject* is_hir_inliner_enabled(PyObject* /* self */, PyObject*) {
  if (getConfig().hir_opts.inliner) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

PyObject* is_inline_cache_stats_collection_enabled(
    PyObject* /* self */,
    PyObject* /* arg */) {
  return PyBool_FromLong(getConfig().collect_attr_cache_stats);
}

PyObject* enable_hir_inliner(PyObject* /* self */, PyObject*) {
  getMutableConfig().hir_opts.inliner = true;
  Py_RETURN_NONE;
}

PyObject* disable_hir_inliner(PyObject* /* self */, PyObject*) {
  getMutableConfig().hir_opts.inliner = false;
  Py_RETURN_NONE;
}

// Enable the emit_type_annotation_guards configuration option.
PyObject* enable_emit_type_annotation_guards(PyObject* /* self */, PyObject*) {
  getMutableConfig().emit_type_annotation_guards = true;
  Py_RETURN_NONE;
}

// Disable the emit_type_annotation_guards configuration option.
PyObject* disable_emit_type_annotation_guards(PyObject* /* self */, PyObject*) {
  getMutableConfig().emit_type_annotation_guards = false;
  Py_RETURN_NONE;
}

PyObject* enable_specialized_opcodes(PyObject* /* self */, PyObject*) {
  getMutableConfig().specialized_opcodes = true;
  Py_RETURN_NONE;
}

PyObject* disable_specialized_opcodes(PyObject* /* self */, PyObject*) {
  getMutableConfig().specialized_opcodes = false;
  Py_RETURN_NONE;
}

PyObject* has_lightweight_frames(PyObject* /* self */, PyObject* /* args */) {
  return PyBool_FromLong(kLightweightFrames);
}

PyObject* get_frame_mode(PyObject* /* self */, PyObject* arg) {
  BorrowedRef<PyFunctionObject> func = get_func_arg("_get_frame_mode", arg);
  if (func == nullptr) {
    return nullptr;
  }
  CompiledFunction* compiled =
      jitCtx() != nullptr ? jitCtx()->lookupFunc(func) : nullptr;
  if (compiled == nullptr) {
    Py_RETURN_NONE;
  }
  switch (compiled->runtime()->frameMode()) {
    case FrameMode::kFramed:
      return PyUnicode_FromString("framed");
    case FrameMode::kLazyRoot:
      return PyUnicode_FromString("lazy_root");
    case FrameMode::kHiddenRoot:
      return PyUnicode_FromString("hidden_root");
  }
  Py_RETURN_NONE;
}

// If the given generator-like object is a suspended JIT generator, deopt it
// and return 1. Otherwise, return 0.
int deopt_gen_impl(PyGenObject* gen) {
  // deopt_jit_gen optimistically succeeds when the generator isn't a JIT
  // generator.
  return JitGenObject::cast(gen) != nullptr && deopt_jit_gen(gen);
}

PyObject* deopt_gen(PyObject*, PyObject* op) {
  if (!PyGen_Check(op) && !PyCoro_CheckExact(op) &&
      !PyAsyncGen_CheckExact(op) && !JitGen_CheckAny(op)) {
    PyErr_Format(
        PyExc_TypeError,
        "Exected generator-like object, got %.200s",
        Py_TYPE(op)->tp_name);
    return nullptr;
  }
  auto gen = reinterpret_cast<PyGenObject*>(op);
  if (gen->gi_frame_state == FRAME_EXECUTING) {
    PyErr_SetString(PyExc_RuntimeError, "generator is executing");
    return nullptr;
  }
  if (deopt_gen_impl(gen)) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
}

// Collect the compiled functions to deopt rather than deopting them here:
// deoptFuncImpl() releases the function's reference on its compile, which can
// be the last one, and freeing a GC-tracked object unlinks it from the
// generation list PyUnstable_GC_VisitObjects() is walking.  finalize() drains
// the vector once the walk is over.
int finalize_visitor(PyObject* obj, void* arg) {
  if (PyGen_Check(obj) || PyCoro_CheckExact(obj) ||
      PyAsyncGen_CheckExact(obj) || JitGen_CheckAny(obj)) {
    deopt_gen_impl(reinterpret_cast<PyGenObject*>(obj));
  }
  auto* funcs = static_cast<std::vector<Ref<PyFunctionObject>>*>(arg);
  if (PyFunction_Check(obj)) {
    BorrowedRef<PyFunctionObject> func{obj};
    if (isJitCompiled(func)) {
      // Only an incref, which allocates nothing and so is safe under the walk.
      funcs->emplace_back(Ref<PyFunctionObject>::create(func));
    }
  }
  return 1;
}

PyObject* after_fork_child(PyObject*, PyObject*) {
  getModuleState()->afterForkChild();
  Py_RETURN_NONE;
}

thread_local size_t python_fork_lock_depth = 0;

[[maybe_unused]] PyObject* before_fork(PyObject* imp, PyObject*) {
  Ref<> result =
      Ref<>::steal(PyObject_CallMethod(imp, "acquire_lock", nullptr));
  if (result == nullptr) {
    return nullptr;
  }
  // Block new JIT work before fork stops the world.
  lockWithThreadStateDetachment(freeThreadedJITEntrypointMutex());
  ++freeThreadedJITEntrypointLockDepth;
  ++python_fork_lock_depth;
  Py_RETURN_NONE;
}

PyObject* release_fork_locks(PyObject* imp) {
  if (python_fork_lock_depth == 0) {
    Py_RETURN_NONE;
  }

  --python_fork_lock_depth;
  --freeThreadedJITEntrypointLockDepth;
  freeThreadedJITEntrypointMutex().unlock();

  return PyObject_CallMethod(imp, "release_lock", nullptr);
}

[[maybe_unused]] PyObject* after_fork_parent(PyObject* imp, PyObject*) {
  return release_fork_locks(imp);
}

[[maybe_unused]] PyObject* after_fork_child_with_locks(
    PyObject* imp,
    PyObject*) {
  auto result = Ref<>::steal(release_fork_locks(imp));
  if (result == nullptr) {
    return nullptr;
  }
  return after_fork_child(nullptr, nullptr);
}

// Patch sys.monitoring.register_callback to intercept debugger/profiler
// attachment.
void patchSysMonitoringFunctions(ModuleState& mod_state) {
  BorrowedRef<> monitoring = PySys_GetObject("monitoring");
  if (monitoring == nullptr) {
    JIT_DLOG("sys.monitoring not found, skipping JIT monitoring integration");
    return;
  }

  Ref<> original =
      Ref<>::steal(PyObject_GetAttrString(monitoring, "register_callback"));
  if (original == nullptr) {
    PyErr_Clear();
    JIT_DLOG(
        "sys.monitoring.register_callback not found, skipping JIT monitoring "
        "integration");
    return;
  }

  mod_state.orig_sys_monitoring_register_callback = Ref<>::create(original);

  Ref<> patched_func = makeInstrumentedSysFunction(
      instrumented_sys_monitoring_register_callback_def, original);
  if (patched_func == nullptr) {
    JIT_LOG("Failed to create sys.monitoring.register_callback wrapper");
    PyErr_Clear();
    return;
  }

  if (PyObject_SetAttrString(monitoring, "register_callback", patched_func) <
      0) {
    JIT_LOG("Failed to patch sys.monitoring.register_callback");
    PyErr_Clear();
    return;
  }

  JIT_DLOG("Successfully patched sys.monitoring.register_callback");

  // Also patch free_tool_id to trigger a JIT state re-evaluation when tools
  // are freed. Without this, the JIT would remain paused until some other
  // event happens to call `toggleJitBasedOnInstrumentationState()`.
  Ref<> orig_free_tool_id =
      Ref<>::steal(PyObject_GetAttrString(monitoring, "free_tool_id"));
  if (orig_free_tool_id != nullptr) {
    mod_state.orig_sys_monitoring_free_tool_id =
        Ref<>::create(orig_free_tool_id);

    Ref<> patched_free_tool_id = makeInstrumentedSysFunction(
        instrumented_sys_monitoring_free_tool_id_def, orig_free_tool_id);
    if (patched_free_tool_id != nullptr) {
      if (PyObject_SetAttrString(
              monitoring, "free_tool_id", patched_free_tool_id) < 0) {
        JIT_LOG("Failed to patch sys.monitoring.free_tool_id");
        PyErr_Clear();
      } else {
        JIT_DLOG("Successfully patched sys.monitoring.free_tool_id");
      }
    } else {
      JIT_LOG("Failed to create sys.monitoring.free_tool_id wrapper");
      PyErr_Clear();
    }
  } else {
    PyErr_Clear();
    JIT_DLOG(
        "sys.monitoring.free_tool_id not found, skipping free_tool_id "
        "patching");
  }
}

// Replace sys._getframe with `def`. Returns whether it was replaced.
bool patchSysGetframe(PyMethodDef& def) {
  Ref<> sys = Ref<>::steal(PyImport_ImportModule("sys"));
  if (sys == nullptr) {
    PyErr_Clear();
    return false;
  }
  Ref<> original = Ref<>::steal(PyObject_GetAttrString(sys, "_getframe"));
  if (original == nullptr) {
    PyErr_Clear();
    return false;
  }
  Ref<> patched = makeInstrumentedSysFunction(def, original);
  if (patched == nullptr ||
      PyObject_SetAttrString(sys, "_getframe", patched) < 0) {
    JIT_LOG("Failed to patch sys._getframe");
    PyErr_Clear();
    return false;
  }
  return true;
}

// Patch sys.setprofile and sys.settrace to intercept profiler/debugger
// attachment.
void patchSysSetProfileAndSetTrace(ModuleState& mod_state) {
  Ref<> sys = Ref<>::steal(PyImport_ImportModule("sys"));
  if (sys == nullptr) {
    PyErr_Clear();
    JIT_DLOG("sys module not found, skipping sys.setprofile/settrace patching");
    return;
  }

  auto patchSysFunc =
      [&](const char* attr_name,
          PyMethodDef& def,
          const std::function<void(BorrowedRef<>)>& storeOriginal) {
        Ref<> original = Ref<>::steal(PyObject_GetAttrString(sys, attr_name));
        if (original == nullptr) {
          JIT_DLOG("sys.{} not found, skipping patching", attr_name);
          PyErr_Clear();
          return;
        }
        storeOriginal(original);

        Ref<> patched = makeInstrumentedSysFunction(def, original);
        if (patched == nullptr) {
          JIT_LOG("Failed to create sys.{} wrapper", attr_name);
          PyErr_Clear();
          return;
        }
        if (PyObject_SetAttrString(sys, attr_name, patched) < 0) {
          JIT_LOG("Failed to patch sys.{}", attr_name);
          PyErr_Clear();
        } else {
          JIT_DLOG("Successfully patched sys.{}", attr_name);
        }
      };

  patchSysFunc(
      "setprofile", instrumented_sys_setprofile_def, [&](BorrowedRef<> func) {
        mod_state.orig_sys_setprofile = Ref<>::create(func);
      });
  patchSysFunc(
      "settrace", instrumented_sys_settrace_def, [&](BorrowedRef<> func) {
        mod_state.orig_sys_settrace = Ref<>::create(func);
      });
  patchSysFunc(
      "_setprofileallthreads",
      instrumented_sys_setprofileallthreads_def,
      [&](BorrowedRef<> func) {
        mod_state.orig_sys_setprofileallthreads = Ref<>::create(func);
      });
  patchSysFunc(
      "_settraceallthreads",
      instrumented_sys_settraceallthreads_def,
      [&](BorrowedRef<> func) {
        mod_state.orig_sys_settraceallthreads = Ref<>::create(func);
      });
}

void restoreSysMonitoringRegisterCallback(ModuleState& mod_state) {
  BorrowedRef<> monitoring = PySys_GetObject("monitoring");
  if (monitoring == nullptr) {
    return;
  }

  BorrowedRef<> orig_register_callback =
      mod_state.orig_sys_monitoring_register_callback;
  if (orig_register_callback != nullptr) {
    if (PyObject_SetAttrString(
            monitoring, "register_callback", orig_register_callback) < 0) {
      PyErr_Clear();
    }
  }

  BorrowedRef<> orig_free_tool_id = mod_state.orig_sys_monitoring_free_tool_id;
  if (orig_free_tool_id != nullptr) {
    if (PyObject_SetAttrString(monitoring, "free_tool_id", orig_free_tool_id) <
        0) {
      PyErr_Clear();
    }
  }
}

void restoreSysSetProfileAndSetTrace(ModuleState& mod_state) {
  if (BorrowedRef<> original_setprofile = mod_state.orig_sys_setprofile) {
    if (PySys_SetObject("setprofile", original_setprofile) < 0) {
      PyErr_Clear();
    }
  }

  if (BorrowedRef<> original_settrace = mod_state.orig_sys_settrace) {
    if (PySys_SetObject("settrace", original_settrace) < 0) {
      PyErr_Clear();
    }
  }

  if (BorrowedRef<> original = mod_state.orig_sys_setprofileallthreads) {
    if (PySys_SetObject("_setprofileallthreads", original) < 0) {
      PyErr_Clear();
    }
  }

  if (BorrowedRef<> original = mod_state.orig_sys_settraceallthreads) {
    if (PySys_SetObject("_settraceallthreads", original) < 0) {
      PyErr_Clear();
    }
  }
}

// Referenced by CompiledFunction.__reduce__ (Jit/compiled_function.cpp) as the
// picklable-by-reference target that rebuilds a CompiledFunction dropped during
// pickling as None.
PyObject* reconstruct_pickled_compiled_function(
    PyObject* /* self */,
    PyObject* /* ignored */) {
  Py_RETURN_NONE;
}

PyMethodDef jit_methods[] = {
    {"disable",
     reinterpret_cast<PyCFunction>(disable_jit),
     METH_VARARGS | METH_KEYWORDS,
     PyDoc_STR(
         "Compile all functions that are pending compilation and then "
         "disable the JIT.")},
    {"enable",
     enable_jit,
     METH_NOARGS,
     PyDoc_STR(
         "Re-enable the JIT and re-attach compiled onto previously "
         "JIT-compiled functions.")},
    {"patched_sys_monitoring_register_callback",
     _PyCFunction_CAST(patched_sys_monitoring_register_callback),
     METH_FASTCALL,
     PyDoc_STR(
         "Patched version of sys.monitoring.register_callback that "
         "disables/enables the JIT when debuggers/profilers attach/detach.")},
    {"patched_sys_monitoring_free_tool_id",
     _PyCFunction_CAST(patched_sys_monitoring_free_tool_id),
     METH_FASTCALL,
     PyDoc_STR(
         "Patched version of sys.monitoring.free_tool_id that "
         "re-enables the JIT when monitoring tools are freed.")},
    {"patched_sys_setprofile",
     _PyCFunction_CAST(patched_sys_setprofile),
     METH_FASTCALL,
     PyDoc_STR(
         "Patched version of sys.setprofile that "
         "disables/enables the JIT when profilers attach/detach.")},
    {"patched_sys_settrace",
     _PyCFunction_CAST(patched_sys_settrace),
     METH_FASTCALL,
     PyDoc_STR(
         "Patched version of sys.settrace that "
         "disables/enables the JIT when debuggers/profilers attach/detach.")},
    {"patched_sys_setprofileallthreads",
     _PyCFunction_CAST(patched_sys_setprofileallthreads),
     METH_FASTCALL,
     PyDoc_STR(
         "Patched version of sys._setprofileallthreads that "
         "disables/enables the JIT when profilers attach/detach.")},
    {"patched_sys_settraceallthreads",
     _PyCFunction_CAST(patched_sys_settraceallthreads),
     METH_FASTCALL,
     PyDoc_STR(
         "Patched version of sys._settraceallthreads that "
         "disables/enables the JIT when debuggers/profilers attach/detach.")},
    {"auto",
     auto_jit,
     METH_NOARGS,
     PyDoc_STR(
         "Configure the JIT to automatically compile functions, using "
         "default settings")},
    {"compile_after_n_calls",
     compile_after_n_calls,
     METH_O,
     PyDoc_STR(
         "Configure the JIT to automatically compile functions after "
         "they are called a set number of times.")},
    {"compile_after_n_bytecodes",
     compile_after_n_bytecodes,
     METH_O,
     PyDoc_STR(
         "Configure the JIT to automatically compile functions after they "
         "execute an estimated number of interpreted bytecodes in loops.")},
    {"background_compile",
     background_compile,
     METH_O,
     PyDoc_STR(
         "Enable or disable background compilation.  When enabled, functions "
         "are compiled on a background thread without holding the GIL, "
         "running through the interpreter until compilation finishes.")},
    {"get_background_compile",
     get_background_compile,
     METH_NOARGS,
     PyDoc_STR("Return True if background compilation is enabled.")},
    {"background_compile_workers",
     background_compile_workers,
     METH_O,
     PyDoc_STR(
         "Set the number of background compile worker threads.  The pool "
         "starts lazily at the configured size; raising the count grows it "
         "on the next scheduled compile, lowering it lets idle workers "
         "exit.")},
    {"get_background_compile_workers",
     get_background_compile_workers,
     METH_NOARGS,
     PyDoc_STR("Return the number of background compile worker threads.")},
    {"wait_for_background_compiles",
     wait_for_background_compiles,
     METH_NOARGS,
     PyDoc_STR(
         "Test helper: block until all background compiles currently in flight "
         "have completed. Does not shut down the background worker.")},
    {"disassemble", disassemble, METH_O, "Disassemble JIT compiled functions."},
    {"get_compile_after_n_calls",
     get_compile_after_n_calls,
     METH_NOARGS,
     PyDoc_STR(
         "Get the current number of calls needed before a function is "
         "automatically compiled.")},
    {"get_compile_after_n_bytecodes",
     get_compile_after_n_bytecodes,
     METH_NOARGS,
     PyDoc_STR(
         "Get the interpreted-bytecode threshold for automatic "
         "compilation.")},
    {"is_enabled",
     is_enabled,
     METH_NOARGS,
     PyDoc_STR("Check whether the JIT is enabled and usable")},
    {"count_interpreted_calls",
     count_interpreted_calls,
     METH_O,
     PyDoc_STR(
         "Get the number of times a function has been executed in the "
         "interpreter since cinderx has been initialized")},
    {"count_interpreted_bytecodes",
     count_interpreted_bytecodes,
     METH_O,
     PyDoc_STR(
         "Get the estimated number of bytecode code units a function has "
         "executed in interpreted loops since cinderx was initialized")},
    {"is_jit_compiled",
     is_jit_compiled,
     METH_O,
     PyDoc_STR("Check if a function is jit compiled.")},
    {"set_max_code_size",
     set_max_code_size,
     METH_O,
     PyDoc_STR(
         "Set the maximum amount of memory (in bytes) the JIT is allowed to "
         "write")},
    {"precompile_all",
     reinterpret_cast<PyCFunction>(precompile_all),
     METH_VARARGS | METH_KEYWORDS,
     PyDoc_STR(
         "If the JIT is enabled, compile all functions registered for "
         "future compilation and return True, otherwise return False. "
         "This is not meant for general use, it has the potential to "
         "compile many unneeded functions. Use wisely.")},
    {"force_compile",
     force_compile,
     METH_O,
     PyDoc_STR("Force a function to be JIT compiled if it hasn't yet.")},
    {"force_uncompile",
     force_uncompile,
     METH_O,
     PyDoc_STR("Uncompile a function that has been JIT compiled.")},
    {"_reconstruct_pickled_compiled_function",
     reconstruct_pickled_compiled_function,
     METH_NOARGS,
     PyDoc_STR(
         "Internal helper referenced by CompiledFunction.__reduce__ to rebuild "
         "a CompiledFunction dropped during pickling as None.")},
    {"lazy_compile",
     lazy_compile,
     METH_O,
     PyDoc_STR("Set a function to be JIT compiled the first time it is run.")},
    {"get_jit_list",
     get_jit_list,
     METH_NOARGS,
     PyDoc_STR("Get the list of functions to JIT compile.")},
    {"append_jit_list",
     append_jit_list,
     METH_O,
     PyDoc_STR("Parse a JIT-list line and append it.")},
    {"read_jit_list",
     read_jit_list,
     METH_O,
     PyDoc_STR("Read a JIT list file and apply it.")},
    {"print_hir",
     print_hir,
     METH_O,
     PyDoc_STR("Print the HIR for a jitted function to stdout.")},
    {"get_compiled_functions",
     get_compiled_functions,
     METH_NOARGS,
     PyDoc_STR("Return a list of functions that are currently JIT-compiled.")},
    {"get_compiled_function",
     get_compiled_function,
     METH_O,
     PyDoc_STR("Return the CompiledFunction backing a function, or None.")},
    {"get_compilation_time",
     get_compilation_time,
     METH_NOARGS,
     PyDoc_STR(
         "Return the total time used for JIT compiling functions in "
         "milliseconds.")},
    {"get_function_compilation_time",
     get_function_compilation_time,
     METH_O,
     PyDoc_STR(
         "Return the time used for JIT compiling a given function in "
         "milliseconds.")},
    {"get_and_clear_runtime_stats",
     get_and_clear_runtime_stats,
     METH_NOARGS,
     PyDoc_STR(
         "Returns information about the runtime behavior of JIT-compiled "
         "code.")},
    {"clear_runtime_stats",
     clear_runtime_stats,
     METH_NOARGS,
     PyDoc_STR(
         "Clears runtime stats about JIT-compiled code without returning "
         "a value.")},
    {"get_and_clear_inline_cache_stats",
     get_and_clear_inline_cache_stats,
     METH_NOARGS,
     PyDoc_STR(
         "Returns and clears information about the runtime inline cache stats "
         "behavior of JIT-compiled code. Stats will only be collected with X "
         "flag jit-enable-inline-cache-stats-collection.")},
    {"is_inline_cache_stats_collection_enabled",
     is_inline_cache_stats_collection_enabled,
     METH_NOARGS,
     PyDoc_STR(
         "Return True if jit-enable-inline-cache-stats-collection is on "
         "and False otherwise.")},
    {"get_compiled_size",
     get_compiled_size,
     METH_O,
     PyDoc_STR("Return code size in bytes for a JIT-compiled function.")},
    {"get_compiled_stack_size",
     get_compiled_stack_size,
     METH_O,
     PyDoc_STR("Return stack size in bytes for a JIT-compiled function.")},
    {"get_compiled_spill_stack_size",
     get_compiled_spill_stack_size,
     METH_O,
     PyDoc_STR(
         "Return stack size in bytes used for register spills for a "
         "JIT-compiled function.")},
    {"jit_suppress",
     jit_suppress,
     METH_O,
     PyDoc_STR(
         "Decorator to prevent the JIT from running on a Python callable.")},
    {"jit_unsuppress",
     jit_unsuppress,
     METH_O,
     PyDoc_STR("Decorator to allow the JIT to run on a Python callable.")},
    {"multithreaded_compile_test",
     multithreaded_compile_test,
     METH_NOARGS,
     PyDoc_STR(
         "Force multi-threaded recompile of still existing JIT functions "
         "for testing.")},
    {"is_multithreaded_compile_test_enabled",
     is_multithreaded_compile_test_enabled,
     METH_NOARGS,
     PyDoc_STR("Return True if multithreaded_compile_test mode is enabled.")},
    {"get_allocator_stats",
     get_allocator_stats,
     METH_NOARGS,
     PyDoc_STR("Return stats from the code allocator as a dictionary.")},
    {"is_hir_inliner_enabled",
     is_hir_inliner_enabled,
     METH_NOARGS,
     PyDoc_STR(
         "Return True if the HIR inliner is enabled and False otherwise.")},
    {"enable_hir_inliner",
     enable_hir_inliner,
     METH_NOARGS,
     PyDoc_STR("Enable the HIR inliner.")},
    {"disable_hir_inliner",
     disable_hir_inliner,
     METH_NOARGS,
     PyDoc_STR("Disable the HIR inliner.")},
    {"enable_emit_type_annotation_guards",
     enable_emit_type_annotation_guards,
     METH_NOARGS,
     PyDoc_STR("Enable the emit_type_annotation_guards configuration option.")},
    {"disable_emit_type_annotation_guards",
     disable_emit_type_annotation_guards,
     METH_NOARGS,
     PyDoc_STR(
         "Disable the emit_type_annotation_guards configuration option.")},
    {"enable_specialized_opcodes",
     enable_specialized_opcodes,
     METH_NOARGS,
     PyDoc_STR("Enable compiling specialized opcodes.")},
    {"disable_specialized_opcodes",
     disable_specialized_opcodes,
     METH_NOARGS,
     PyDoc_STR("Disable compiling specialized opcodes.")},
    {"get_inlined_functions_stats",
     get_inlined_functions_stats,
     METH_O,
     PyDoc_STR(
         "Return a dict containing function inlining stats with the the "
         "following structure: {'num_inlined_functions' => int, "
         "'failure_stats' => { "
         "failure_reason => set of function names}} ).")},
    {"get_num_inlined_functions",
     get_num_inlined_functions,
     METH_O,
     PyDoc_STR("Return the number of inline sites in this function.")},
    {"get_function_hir_opcode_counts",
     get_function_hir_opcode_counts,
     METH_O,
     PyDoc_STR(
         "Return a map from HIR opcode name to the count of that opcode in the "
         "JIT-compiled version of this function.")},
    {"_would_tag_if_deferred",
     would_tag_if_deferred,
     METH_O,
     PyDoc_STR(
         "Return whether tagIfDeferred() would tag this object in the "
         "current runtime.")},
    {"mlock_profiler_dependencies",
     mlock_profiler_dependencies,
     METH_NOARGS,
     PyDoc_STR("Keep profiler dependencies paged in.")},
    {"page_in_profiler_dependencies",
     page_in_profiler_dependencies,
     METH_NOARGS,
     PyDoc_STR("Read the memory needed by ebpf-based profilers.")},
    {"_deopt_gen",
     deopt_gen,
     METH_O,
     PyDoc_STR(
         "Argument must be a suspended generator, coroutine, or async "
         "generator. If it is a JIT generator, deopt it, so it will resume in "
         "the interpreter the next time it executes, and return True. "
         "Otherwise, return False. Intended only for use in tests.")},
    {"_get_frame_mode",
     get_frame_mode,
     METH_O,
     PyDoc_STR(
         "Return how the compiled code for a function manages its root frame: "
         "'framed' or 'lazy_root'. Return None if the function isn't compiled. "
         "Intended only for use in tests.")},
    {"_has_lightweight_frames",
     has_lightweight_frames,
     METH_NOARGS,
     PyDoc_STR(
         "Check whether CinderX has been built with lightweight frame support. "
         "This is currently limited to Meta Python.")},
    {nullptr, nullptr, 0, nullptr},
};

int initJitMethods(PyObject* mod) {
  if (PyModule_AddFunctions(mod, jit_methods) < 0) {
    return -1;
  }

  // Interpreter-owned fork callback lists outlive native module shutdown.
  // This callback must not retain the module through its receiver.
  static PyMethodDef callback = {
      "after_fork_child",
      after_fork_child,
      METH_NOARGS,
      PyDoc_STR("Callback to be invoked by the runtime after fork()."),
  };
  Ref<> name = Ref<>::steal(PyModule_GetNameObject(mod));
  if (name == nullptr) {
    return -1;
  }
  Ref<> fn = Ref<>::steal(PyCFunction_NewEx(&callback, nullptr, name));
  if (fn == nullptr) {
    return -1;
  }
  return PyObject_SetAttrString(mod, callback.ml_name, fn);
}

#ifndef ENABLE_CODE_OBJECT_GC
// Point a nested code object at the function whose code contains it, so the
// JIT can preload and compile the code without an instance of the nested
// function existing yet.  Returns false if the code was already tracked.
bool trackNestedCode(
    Context* ctx,
    ModuleState& state,
    BorrowedRef<PyFunctionObject> outer_func,
    BorrowedRef<> module,
    BorrowedRef<PyCodeObject> code) {
  if (ctx == nullptr ||
      !ctx->codeOuterFunctions().try_emplace(code, outer_func).second) {
    return false;
  }
  ctx->outerFuncNestedCodes()[outer_func].emplace_back(code);
  // Give the nested code somewhere to keep a compile of its own, so that the
  // compile outlives any single instance of the nested function.  Preloading
  // makes these entries too, but only ever for an outer function that is itself
  // being JIT-compiled; without this, a nested function inside an outer that
  // only ever runs in the interpreter loses its compile along with its first
  // instance and is compiled again for the next one.
  ctx->getOrCreateNestedCompileData(
      module, code, getCompilationEligibility(state, module, code));
  return true;
}

void trackEligibleCodeObjects(
    ModuleState& state,
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<PyCodeObject> func_code) {
  // We need to maintain a mapping for all functions which are eligible for
  // compilation at some point - we track the code object and their parent
  // function.  Map this function's code object to itself.
  auto& jit_code_outer_funcs = jitCtx(state)->codeOuterFunctions();
  auto [_, inserted] = jit_code_outer_funcs.try_emplace(func_code, func);
  if (!inserted) {
    return;
  }
  if (NestedCompileData* data =
          jitCtx(state)->findNestedCompileData(func_code)) {
    data->markOwnsCodeOuterFuncEntry();
  }

  // Scan this function's code object for any nested functions that might be
  // compiled.
  BorrowedRef<> mod{ftAtomicLoadPtrAcquire(func->func_module)};
  BorrowedRef<> top_consts{func_code->co_consts};
  for (BorrowedRef<PyCodeObject> code :
       findNestedCodes(state, mod, top_consts)) {
    trackNestedCode(jitCtx(state), state, func, mod, code);
  }
}

#endif

// Register Python-level fork callbacks, if available.
int register_fork_callback(BorrowedRef<> cinderx_module) {
  auto os_module = Ref<>::steal(
      PyImport_ImportModuleLevel("posix", nullptr, nullptr, nullptr, 0));
  if (os_module == nullptr) {
    PyErr_Clear();
    return 0;
  }
  auto register_at_fork =
      Ref<>::steal(PyObject_GetAttrString(os_module, "register_at_fork"));
  if (register_at_fork == nullptr) {
    PyErr_Clear();
    return 0;
  }
  auto args = Ref<>::steal(PyTuple_New(0));
  if (args == nullptr) {
    return -1;
  }
  auto kwargs = Ref<>::steal(PyDict_New());
  if (kwargs == nullptr) {
    return -1;
  }
  if constexpr (kFreeThreadedBuild) {
    auto imp = Ref<>::steal(PyImport_ImportModule("_imp"));
    if (imp == nullptr) {
      return -1;
    }
    static PyMethodDef callbacks[] = {
        {"before", before_fork, METH_NOARGS, nullptr},
        {"after_in_parent", after_fork_parent, METH_NOARGS, nullptr},
        {"after_in_child", after_fork_child_with_locks, METH_NOARGS, nullptr},
    };
    for (auto& def : callbacks) {
      auto fn = Ref<>::steal(PyCFunction_New(&def, imp));
      if (fn == nullptr || PyDict_SetItemString(kwargs, def.ml_name, fn) < 0) {
        return -1;
      }
    }
  } else {
    auto callback = Ref<>::steal(
        PyObject_GetAttrString(cinderx_module, "after_fork_child"));
    if (callback == nullptr) {
      return -1;
    }
    if (PyDict_SetItemString(kwargs, "after_in_child", callback) < 0) {
      return -1;
    }
  }
  auto result = Ref<>::steal(PyObject_Call(register_at_fork, args, kwargs));
  return result == nullptr ? -1 : 0;
}

// Informs the JIT that an instance has had an assignment to its __class__
// field.
void instanceTypeAssigned(PyTypeObject* old_ty, PyTypeObject* new_ty) {
  if (CompilerContext<Compiler>* ctx = jitCtx()) {
    ctx->notifyTypeModified(old_ty, new_ty);
  }
}

// JIT audit event callback. For now, we only pay attention to when an object's
// __class__ is assigned to.
int jit_audit_hook(const char* event, PyObject* args, void* /* data */) {
  if (strcmp(event, "object.__setattr__") != 0 || PyTuple_GET_SIZE(args) != 3) {
    return 0;
  }
  BorrowedRef<> name(PyTuple_GET_ITEM(args, 1));
  if (!PyUnicode_Check(name) ||
      PyUnicode_CompareWithASCIIString(name, "__class__") != 0) {
    return 0;
  }

  BorrowedRef<> object(PyTuple_GET_ITEM(args, 0));
  BorrowedRef<PyTypeObject> new_type(PyTuple_GET_ITEM(args, 2));
  instanceTypeAssigned(Py_TYPE(object), new_type);
  return 0;
}

int install_jit_audit_hook() {
  void* kData = nullptr;
  if (!installAuditHook(jit_audit_hook, kData)) {
    PyErr_SetString(PyExc_RuntimeError, "Could not install JIT audit hook");
    return -1;
  }
  return 0;
}

void dump_jit_stats(Context& ctx) {
  auto stats = Ref<>::steal(getAndClearRuntimeStats(ctx));
  if (stats == nullptr) {
    return;
  }
  auto stats_str = Ref<>::steal(PyObject_Str(stats));
  if (!stats_str) {
    return;
  }

  JIT_LOG("JIT runtime stats:\n{}", PyUnicode_AsUTF8(stats_str.get()));
}

constexpr std::string_view getCpuArchName() {
#if defined(__x86_64__)
  return "x86-64";
#elif defined(__i386__)
  return "x86 (32-bit)";
#elif defined(__aarch64__)
  return "arm64";
#elif defined(__arm__)
  return "arm";
#elif defined(__riscv)
  return "riscv";
#else
  return "unknown";
#endif
}

#ifndef ENABLE_CODE_OBJECT_GC
// Unregister a function and the nested code objects registered as found in it
// from jit_code_outer_funcs. Called when a function is destroyed or its code
// object is being replaced.
void unregisterFunctionCodes(
    ModuleState& state,
    CompilerContext<Compiler>& ctx,
    BorrowedRef<PyFunctionObject> func) {
  auto& jit_code_outer_funcs = ctx.codeOuterFunctions();
  auto unregister = [&](BorrowedRef<PyCodeObject> code) {
    auto it = jit_code_outer_funcs.find(code);
    if (it != jit_code_outer_funcs.end() && it->second == func) {
      jit_code_outer_funcs.erase(it);
    }
  };

  auto& nested_codes = ctx.outerFuncNestedCodes();
  if (auto it = nested_codes.find(func); it != nested_codes.end()) {
    for (BorrowedRef<PyCodeObject> code : it->second) {
      unregister(code);
    }
    nested_codes.erase(it);
  }

  BorrowedRef<PyCodeObject> top_code{func->func_code};
  NestedCompileData* nested_data = nestedCompileData(top_code);
  if (nested_data == nullptr || nested_data->mayOwnCodeOuterFuncEntry()) {
    unregister(top_code);
  }
}

#endif

PyObject* gc_callback(PyObject* /*self*/, PyObject* args) {
  const char* phase = nullptr;
  PyObject* info = nullptr;
  if (!PyArg_ParseTuple(args, "sO", &phase, &info)) {
    return nullptr;
  } else if (phase == nullptr || info == nullptr) {
    PyErr_SetString(PyExc_ValueError, "expected GC info");
    return nullptr;
  }
  if (strcmp(phase, "start") == 0 && PyDict_Check(info)) {
    PyObject* generation = PyDict_GetItemString(info, "generation");
    if (generation != nullptr && PyLong_CheckExact(generation) &&
        PyLong_AsLong(generation) == 2) {
      auto* ctx = jitCtx();
      if (ctx != nullptr) {
        ctx->processDeferredCleanup();
      }
    }
  }
  Py_RETURN_NONE;
}

PyMethodDef gc_callback_method = {
    "cinderjit_gc_callback",
    gc_callback,
    METH_VARARGS,
    nullptr,
};

int register_gc_callback() {
  Ref<> gc_mod = Ref<>::steal(PyImport_ImportModule("gc"));
  if (gc_mod == nullptr) {
    return -1;
  }
  Ref<> callbacks = Ref<>::steal(PyObject_GetAttrString(gc_mod, "callbacks"));
  if (callbacks == nullptr) {
    return -1;
  }
  Ref<> callback_func =
      Ref<>::steal(PyCFunction_New(&gc_callback_method, nullptr));
  if (callback_func == nullptr) {
    return -1;
  }
  if (PyList_Append(callbacks, callback_func) < 0) {
    return -1;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Background compilation (CINDERX_JIT_BACKGROUND_COMPILE)
// ---------------------------------------------------------------------------
//
// When enabled, jitVectorcall() schedules a function to be compiled on a
// separate worker thread and keeps running it through the interpreter until the
// compiled entry point is ready.  This is functionally the same as our existing
// multi-threaded compile support. First we preload the function w/ the GIL held
// and then we perform the background thread with the GIL released.

// Mark a compile as no longer being background-compiled and wake any waiter
// (e.g. JIT finalization) that is draining in-flight compiles.
void finishBackgroundCompile(
    Context& ctx,
    std::unique_ptr<BackgroundCompileTask> task) {
  CompilationKey key{task->code, task->builtins, task->globals};
  ctx.removeActiveCompile(key);
  auto& reg = ctx.backgroundCompileRegistry();
  // Draining includes releasing the task's Python references while attached.
  task.reset();
  std::lock_guard<std::mutex> guard(reg.mutex);
  if (reg.in_flight_count) {
    reg.in_flight_count--;
  }
  reg.drain_cv.notify_all();
}

#ifndef WIN32

// fork() safety for the JIT's locks.
//
// A fork only carries over the forking thread, so any lock a compile thread
// held at that instant would stay locked forever in the child.  Compiles run
// with the GIL released, so the window is wide open for both the background
// compile worker and the multi-threaded compile workers.
//
// The prepare handler takes every one of those locks, outermost first, in the
// same order the running code takes them; taking them in any other order would
// risk deadlocking the prepare handler itself against a compile in progress.
// The parent hands them back, and the child -- where they can only be held by
// the forking thread -- resets them.

void jitAtForkPrepare() {
  // before_fork() covers os.fork(); keep this for direct calls to fork().
  freeThreadedJITEntrypointAtForkPrepare();
  ModuleState* state = getModuleState();
  // Quiesce the background compile registry so the child snapshots it at a
  // consistent point.  The registry lives inside the JIT Context, so if JIT is
  // not initialized there is nothing to quiesce.
  auto* ctx = getContext();
  if (ctx != nullptr) {
    ctx->backgroundCompileRegistry().mutex.lock();
  }
  jitCompilationAtForkPrepare();
  if (state != nullptr && state->code_allocator != nullptr) {
    state->code_allocator->atForkPrepare();
  }
  codeAllocatorRegionAtForkPrepare();
  SlabArenaForkRegistry::get().atForkPrepare();
  // Innermost: SlabArena::allocate() reaches the module state and, through it,
  // the shared HugePageArena while holding its own lock.
  if (state != nullptr) {
    state->atForkPrepare();
  }
  logAtForkPrepare();
}

void jitAtForkParent() {
  logAtForkParent();
  ModuleState* state = getModuleState();
  if (state != nullptr) {
    state->atForkParent();
  }
  SlabArenaForkRegistry::get().atForkParent();
  codeAllocatorRegionAtForkParent();
  if (state != nullptr && state->code_allocator != nullptr) {
    state->code_allocator->atForkParent();
  }
  jitCompilationAtForkParent();
  auto* ctx = getContext();
  if (ctx != nullptr) {
    ctx->backgroundCompileRegistry().mutex.unlock();
  }
  freeThreadedJITEntrypointAtForkParent();
}

void jitAtForkChild() {
  logAtForkChild();
  freeThreadedJITEntrypointAtForkChild();
  ModuleState* state = getModuleState();
  if (state != nullptr) {
    state->atForkChild();
  }
  SlabArenaForkRegistry::get().atForkChild();
  codeAllocatorRegionAtForkChild();
  if (state != nullptr && state->code_allocator != nullptr) {
    state->code_allocator->atForkChild();
  }
  jitCompilationAtForkChild();

  auto* ctx = getContext();
  if (ctx == nullptr) {
    return;
  }
  // Reset the inherited registry by overwriting it, deliberately without
  // running its destructor.  Only the forking thread exists in the child, so:
  //
  //  - Worker handles in `workers` still look joinable here even though
  //    the threads are gone, and ~thread() on a joinable handle calls
  //    std::terminate().
  //  - Destroying `queue` would drop the tasks' references to Python objects,
  //    and this handler runs inside fork(), before PyOS_AfterFork_Child() has
  //    reinitialized the runtime.
  //  - `mutex` is still locked by jitAtForkPrepare(), and destroying a locked
  //    mutex is undefined.
  //
  // Reusing the storage ends the old registry's lifetime without those side
  // effects.  Whatever it owned is leaked, but it is a private copy of the
  // parent's heap that this handler cannot safely release.
  auto* reg = &ctx->backgroundCompileRegistry();
  ctx->removeBackgroundActiveCompiles();
  std::size_t generation = reg->generation + 1;
  destroyMutexMetadataBeforeReinit(reg->mutex);
  new (reg) BackgroundCompileRegistry();
  reg->generation = generation;
  createMutexMetadataAfterReinit(reg->mutex);
}

// Register the fork handlers exactly once for the process.  pthread_atfork
// handlers cannot be unregistered and persist across JIT finalize/re-init, so
// registering more than once would stack duplicate prepare handlers and
// self-deadlock on the non-recursive locks they take.
void ensureForkHandlersRegistered() {
  static std::once_flag flag;
  std::call_once(flag, [] {
    pthread_atfork(jitAtForkPrepare, jitAtForkParent, jitAtForkChild);
  });
}

#else

void ensureForkHandlersRegistered() {}

#endif

// Remember on the code object that a compile of it failed, so that neither the
// function that triggered it nor any other function sharing the code (e.g. new
// instances of a nested function) attempts the same failing compile again.
// Must be called while attached.
void recordCompileFailure(BorrowedRef<PyCodeObject> code) {
  if (CodeExtra* extra = codeExtra(code)) {
    Ci_code_extra_set_compile_failed(extra);
  }
}

bool hasCompileFailed(BorrowedRef<PyCodeObject> code) {
  CodeExtra* extra = codeExtraIfPresent(code);
  return extra != nullptr && Ci_code_extra_get_compile_failed(extra);
}

// Stop routing func through jitVectorcall when no background compile is going
// to finish it, so later calls don't keep trying to schedule one.  Must be
// called with the entry lock held.
void resetToInterpreter(
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<PyCodeObject> code) {
  // A replaced code object gets its own entry point; leave it alone.
  if (func->func_code == code.getObj()) {
    setVectorcall(func, getInterpretedVectorcall(func));
  }
}

// Compile a single task.  Called only from the background worker thread w/o
// the GIL held.
void processBackgroundCompile(
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    std::unique_ptr<BackgroundCompileTask>& task) {
  PyCodeObject* code = task->code.get();

  // Re-install the preloaders into this thread's isolated preloader manager
  // so the inliner can find dependent preloaders during compilation.

  hir::Preloader* preloader = hir::preloaderManager().find(
      CompilationKey{
          BorrowedRef<PyCodeObject>{code}, task->builtins, task->globals});
  if (preloader != nullptr && !isOverMaxCodeSize(&code_allocator)) {
    {
      // Hand the task's reference to the function down into the compile so
      // whatever ends up owning the function can take it over rather than
      // creating one here, which would race the interpreter's refcount.  If
      // nothing claims it, it comes back and the task releases it once the
      // worker is back under the GIL.
      auto [result, unclaimed] = compilePreloaderImpl(
          jit_ctx,
          *preloader,
          std::move(task->func),
          task->expected == nullptr ? nullptr : &task->replacement,
          true,
          &task->profile);
      task->func = std::move(unclaimed);
      if (result != Result::OK) {
        JIT_DLOG(
            "Background compile failed: {} for {}",
            static_cast<int>(result),
            preloader->fullname());
        task->compile_failed = true;
        return;
      }
    }
  }
}

// Main loop of one long-lived background compilation worker thread.
// Consumes tasks from the queue until a stop is requested, or until the
// pool has more live workers than its target size and this worker is idle.
void backgroundCompileWorkerLoop(
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    PyInterpreterState* interp,
    size_t worker_id) try {
  std::string thread_name = fmt::format("bg_compile_{}", worker_id);
  setThreadName(thread_name.c_str());

  CompileWorkerThreadState thread_state{interp};

  ThreadedCompileContext bgContext;
  BackgroundCompileRegistry& reg = jit_ctx->backgroundCompileRegistry();
  // Decrement the live count exactly once on every exit path, including an
  // exception escaping the loop below.  Exits that already decremented
  // under the registry lock set `live_decremented` first.
  bool live_decremented = false;
  SCOPE_EXIT({
    if (!live_decremented) {
      std::lock_guard<std::mutex> lock(reg.mutex);
      JIT_DCHECK(
          reg.live_workers, "should have at least one worker if we're running");
      reg.live_workers--;
    }
  });
  for (;;) {
    std::unique_ptr<BackgroundCompileTask> task;
    bool should_exit = false;
    {
      hir::IsolatedPreloaders isolated_preloaders;
      {
        PyBeginAllowThreads allow_threads;
        {
          std::unique_lock<std::mutex> lock(reg.mutex);
          reg.queue_cv.wait(lock, [&reg] {
            return !reg.queue.empty() || reg.shutdown ||
                reg.live_workers > reg.worker_target;
          });
          if (!reg.shutdown && !reg.queue.empty()) {
            task = std::move(reg.queue.front());
            reg.queue.pop_front();
          } else if (reg.shutdown || reg.live_workers > reg.worker_target) {
            // Stop requested, or the pool shrank while this worker was
            // idle.  The queue is empty here: a queued task takes
            // precedence over exiting.
            JIT_DCHECK(reg.live_workers, "this worker is still alive");
            reg.live_workers--;
            live_decremented = true;
            should_exit = true;
          }
        }
        if (should_exit) {
          break;
        }
        if (!task) {
          // Woken only to find another worker already took the last task
          // and the pool is still at its target size: wait again.
          continue;
        }
        hir::preloaderManager().install(std::move(task->preloaders));
        processBackgroundCompile(jit_ctx, code_allocator, task);
      }

      jit_ctx->finalizePendingCompiles();
      // First compilations are published through finalizePendingCompiles().
      if (task->expected != nullptr) {
        jit_ctx->completeRecompile(*task);
      } else if (task->compile_failed) {
        // Recorded while the task still holds the admission, so no new compile
        // of this code can be admitted before the failure is visible.
        recordCompileFailure(task->code);
      }
    }
    finishBackgroundCompile(*jit_ctx, std::move(task));
  }

  JIT_DLOG(
      "Background compile worker thread exiting: {}",
      std::this_thread::get_id());
} catch (const std::exception& exn) {
  JIT_DLOG(
      "Background compile thread {} failed with exception:\n{}",
      std::this_thread::get_id(),
      exn.what());
}

bool startBackgroundWorkerThread(
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    BackgroundCompileRegistry& reg) {
  // Pre-warm lazily-initialized JIT state that reads raw interpreter
  // state (e.g. Builtins::init() -> findBuiltinsModule() ->
  // _PyInterpreterState_GET()) while the GIL is still held.
  jit_ctx->builtins();

  // The worker creates its own thread state, because PyThreadState_New() binds
  // mimalloc and biased-reference-counting state to the calling thread.  The
  // interpreter is guaranteed to still be alive when it does: the worker
  // handle is published under reg.mutex here, and
  // the background-compile drain joins it before the interpreter is torn down.
  PyInterpreterState* interp = PyInterpreterState_Get();

  // Normally already registered by jit::initialize(), but re-check here since
  // the workers are the widest source of locks held across a fork.
  ensureForkHandlersRegistered();

  size_t worker_id = reg.next_worker_id++;
  try {
    reg.workers.emplace_back(
        backgroundCompileWorkerLoop,
        jit_ctx,
        std::ref(code_allocator),
        interp,
        worker_id);
    reg.live_workers++;
    reg.worker_started = true;
  } catch (const std::system_error& exn) {
    JIT_LOG("Failed to start background compile worker: {}", exn.what());
    return false;
  }
  return true;
}

// Grow the background compile pool to its target size.  Called with
// reg.mutex held, from the scheduler.
bool ensureBackgroundWorkerPool(
    CompilerContext<Compiler>* jit_ctx,
    CodeAllocator& code_allocator,
    BackgroundCompileRegistry& reg) {
  if (!reg.worker_started) {
    reg.worker_target = std::max<size_t>(
        std::min<size_t>(getConfig().background_compile_workers, 1000), 1);
  }
  while (reg.live_workers < reg.worker_target) {
    if (!startBackgroundWorkerThread(jit_ctx, code_allocator, reg)) {
      break;
    }
  }
  return reg.worker_started;
}

void scheduleBackgroundCompile(
    ModuleState& state,
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<CompiledFunction> expected) {
  Ref<CompiledFunction> expected_ref;
  CompilerContext<Compiler>* jit_ctx;
  Ref<PyCodeObject> code;
  CompilationKey key{nullptr, nullptr, nullptr};
  BackgroundCompileRegistry* reg;
  std::size_t generation;
  hir::IsolatedPreloaders isolated_preloaders;
  {
    // Hold the entry lock only while checking initial state; release before
    // preloading to avoid deadlocks.
    FreeThreadedJITEntrypointGuard guard;

    if (!isJitUsable() || (expected == nullptr && isJitCompiled(func))) {
      return;
    }
    code = Ref<PyCodeObject>::create(func->func_code);
    key = CompilationKey{func};
    jit_ctx = jitCtx(state);
    if (jit_ctx == nullptr) {
      return;
    }

    // Don't background-compile functions with prohibited code flags (e.g.,
    // async generators), mirroring the check in compileFunction().  Otherwise
    // Compiler::compile() will run on unsupported bytecode and generate
    // incorrect code -- e.g., an async_generator function compiled as a regular
    // generator, causing anext() to fail with "'generator' object is not an
    // async iterator".
    constexpr int forbidden_flags = CO_ASYNC_GENERATOR;
    if (code->co_flags & forbidden_flags) {
      if (expected == nullptr) {
        resetToInterpreter(func, code);
      }
      return;
    }

    // An earlier background compile of this code already failed.
    if (expected == nullptr && hasCompileFailed(code)) {
      resetToInterpreter(func, code);
      return;
    }

    reg = &jit_ctx->backgroundCompileRegistry();

    // Admit the compile here, while we still hold the GIL.  This both reserves
    // the key against duplicate/concurrent compiles and finalizes the function
    // outright if the code turns out to already be compiled -- the worker
    // cannot do either, because it runs with the GIL released.
    {
      std::lock_guard<std::mutex> lock(reg->mutex);
      if (reg->shutdown) {
        return;
      }
    }
    if (expected != nullptr) {
      if (!hasRequiredCodeFlags(code) ||
          (code->co_flags & CI_CO_SUPPRESS_JIT) ||
          (code->co_flags & CI_CO_STATICALLY_COMPILED) ||
          jit_ctx->lookupFunc(func) != expected ||
          expected->runtime() == nullptr ||
          func->vectorcall != expected->vectorcallEntry() ||
          !jit_ctx->addActiveCompile(key, CompilationOrigin::kBackground)) {
        return;
      }
      expected_ref = Ref<CompiledFunction>::create(expected);
    } else {
#ifndef ENABLE_CODE_OBJECT_GC
      trackEligibleCodeObjects(state, func, code);
#endif
      auto admitted =
          admitCompile(jit_ctx, func, CompilationOrigin::kBackground);
      // An in-flight or finished compile still has to attach func, which
      // happens on its next trip through jitVectorcall.
      if (admitted.admission == CompileAdmission::kIneligible) {
        resetToInterpreter(func, code);
      }
      if (admitted.admission != CompileAdmission::kCompile) {
        return;
      }
    }
    // removeActiveCompile() below, and in the cleanup after this scope, can
    // detach this thread and then park it in PyEval_RestoreThread() while the
    // world is stopped.  Never call it with reg->mutex held: it is a plain
    // mutex, so another attached thread blocked on it would never reach a
    // safepoint and the stop-the-world would never complete.
    bool shutting_down;
    {
      std::lock_guard<std::mutex> lock(reg->mutex);
      shutting_down = reg->shutdown;
      if (!shutting_down) {
        reg->in_flight_count++;
        generation = reg->generation;
      }
    }
    if (shutting_down) {
      jit_ctx->removeActiveCompile(key);
      return;
    }
  }

  // The reservation above has to be released exactly once on every path out of
  // this function, including an exception escaping the preload below, which
  // runs arbitrary Python.  This owns the release for all of them; the one
  // case it cannot see is the task reaching the worker, which takes the
  // reservation over, so that path clears the flag.
  bool reservation_released = false;
  SCOPE_EXIT({
    if (!reservation_released) {
      bool current;
      {
        std::lock_guard<std::mutex> lock(reg->mutex);
        current = reg->generation == generation;
      }
      if (current) {
        // Drop the admission first, without reg->mutex held (see above), and
        // only then release the in-flight slot: a drain that sees
        // in_flight_count reach zero must find the key already gone.
        jit_ctx->removeActiveCompile(key);
        std::lock_guard<std::mutex> lock(reg->mutex);
        if (reg->generation == generation) {
          if (reg->in_flight_count) {
            reg->in_flight_count--;
          }
          reg->drain_cv.notify_all();
        }
      }
    }
  });

  Profile profile;
  if (expected_ref != nullptr) {
    FreeThreadedJITEntrypointGuard guard;
    // Acquiring the entry lock can detach under FT, allowing A to be retired.
    if (jit_ctx->lookupFunc(func) != expected_ref) {
      return;
    }
    profile = expected_ref->snapshotProfile();
  }
  // Preload on this (GIL-holding) thread, then take ownership of the resulting
  // preloaders so they outlive this call.
  hir::PreloaderMap preloaders;
  {
    auto targets = preloadFuncAndDeps(state, func);
    if (std::none_of(targets.begin(), targets.end(), [&](const auto& target) {
          return target.func == func && target.preloader->code() == code;
        })) {
      // Target was invalidated during preload; give up on it, and propagate the
      // exception if there was one.
      if (expected == nullptr) {
        FreeThreadedJITEntrypointGuard guard;
        resetToInterpreter(func, code);
      }
      if (PyErr_Occurred()) {
        throw CAPIError();
      }
      return;
    }
    preloaders = hir::preloaderManager().extract();
  }

  auto task = std::make_unique<BackgroundCompileTask>(
      Ref<PyFunctionObject>::create(func),
      std::move(preloaders),
      Ref<PyCodeObject>::create(code),
      Ref<PyDictObject>::create(key.builtins),
      Ref<PyDictObject>::create(key.globals),
      std::move(expected_ref),
      nullptr,
      std::move(profile));

  // Enqueue the task and lazily start the worker pool.  If no worker can
  // be started, release the task's Python references under the guard we
  // already hold and leave the function interpreted.
  {
    FreeThreadedJITEntrypointGuard guard;
    // Re-check state after preloading: the JIT may have been disabled,
    // shutdown requested, or the function's code replaced.
    CompilationKey current{func};
    if (!isJitUsable() || !(current == key) ||
        !jit_ctx->hasActiveCompile(key) ||
        (expected != nullptr &&
         (jit_ctx->lookupFunc(func) != expected ||
          expected->runtime() == nullptr ||
          func->vectorcall != expected->vectorcallEntry()))) {
      return;
    }
    std::lock_guard<std::mutex> lock(reg->mutex);
    // Re-check for shutdown: preloading above ran without the registry lock, so
    // a drain could have completed in the meantime.  Starting a worker now
    // would resurrect the threads that drain just joined.
    if (reg->shutdown || reg->generation != generation) {
      return;
    }
    if (!ensureBackgroundWorkerPool(jit_ctx, *state.code_allocator, *reg)) {
      if (expected == nullptr) {
        resetToInterpreter(func, code);
      }
      return;
    }
    reg->queue.push_back(std::move(task));
    // A worker owns the reservation now and releases it when the compile
    // ends.
    reservation_released = true;
    reg->queue_cv.notify_one();

    // Just interpret the function until the compile succeeds
    if (expected == nullptr) {
      setVectorcall(func, getInterpretedVectorcall(func));
    }
  }
}

} // namespace

namespace cinderx::jit {

ModuleOwner::~ModuleOwner() {
  if (module_ != nullptr && PyThreadState_GetUnchecked() == nullptr) {
    [[maybe_unused]] PyObject* leaked = module_.release();
  }
}

ModuleOwner retainModuleOwner(ModuleState& state) {
  BorrowedRef<> module = state.cinderx_module;
  if (module == nullptr) {
    return {};
  }
#if PY_VERSION_HEX >= 0x030E0000
  if (!PyUnstable_TryIncRef(module)) {
    return {};
  }
  return ModuleOwner{Ref<>::steal(module)};
#else
  if (Py_REFCNT(module) == 0) {
    return {};
  }
  return ModuleOwner{Ref<>::create(module)};
#endif
}

ModuleOwner retainModuleOwner() {
  FreeThreadedJITEntrypointGuard guard;
  auto* state = cinderx::getModuleState();
  return state == nullptr ? ModuleOwner{} : retainModuleOwner(*state);
}

int initialize(BorrowedRef<> cinderx_module) {
  if (isJitFinalizing()) {
    PyErr_SetString(
        PyExc_RuntimeError, "Cannot initialize JIT during shutdown");
    return -1;
  }
  if (isJitInitialized()) {
    return 0;
  }

  // Save fields that might have been set by test code before jit::initialize()
  // is called.
  auto force_init = getConfig().force_init;
  getMutableConfig() = Config{};
  if (force_init.has_value()) {
    getMutableConfig().force_init = force_init;
  }

  FlagProcessor flag_processor = initFlagProcessor();
  // A flag callback may have rejected an invalid value by setting a Python
  // exception.  Fail initialization cleanly.
  if (PyErr_Occurred()) {
    return -1;
  }

  if (flag_processor.hasHandled("cinderx-jit-help")) {
    std::cout << flag_processor.jitXOptionHelpMessage() << '\n';
    // Return rather than exit here for arg printing test doesn't end early.
    return -2;
  }

  // Handle force_init = false case only after parsing all flags.
  if (getConfig().force_init == std::make_optional(false)) {
    return 0;
  }

  // Do this check after config is initialized, so we can use JIT_DLOG().
#if !defined(__x86_64__) && !defined(__aarch64__)
  JIT_DLOG(
      "JIT only supported x86-64 or aarch64 platforms, detected current "
      "architecture as '{}'. Disabling the JIT.",
      getCpuArchName());
  return 0;
#endif

#if defined(CINDER_AARCH64)
  if (getConfig().mem.cold_code_huge_pages) {
    JIT_LOG(
        "cold_code_huge_pages is not supported on ARM64 (hot and cold code "
        "must share a contiguous allocation to stay within branch range). "
        "The flag will be ignored.");
  }
#endif

  std::unique_ptr<JITList> jit_list;
  if (!getConfig().jit_list.filename.empty()) {
    if (getConfig().allow_jit_list_wildcards) {
      jit_list = jit::WildcardJITList::create();
    } else {
      jit_list = jit::JITList::create();
    }
    if (jit_list == nullptr) {
      PyErr_SetString(PyExc_RuntimeError, "Failed to allocate JIT list");
      return -1;
    }
    jit_list->parseFile(getConfig().jit_list.filename.c_str());
  }

  cinderx::ModuleState* mod_state = cinderx::getModuleState(cinderx_module);
  JIT_THROW_IF(
      mod_state == nullptr,
      "Cannot initialize JIT, CinderX module state doesn't exist");

  init_jit_genobject_type(mod_state);

  // Initialize the CompiledFunction type.
  if (initCompiledFunctionType(mod_state) < 0) {
    return -1;
  }

  // Make the JIT's locks fork-safe before anything can start compiling.  A
  // child that inherits a lock held by a compile thread, which no longer
  // exists there, would otherwise deadlock on the first JIT activity after the
  // fork.  This covers the multi-threaded compile workers as well as the
  // background compile worker.
  ensureForkHandlersRegistered();

  // Create code allocator after jit::Config has been filled out.
  mod_state->code_allocator.reset(
      CodeAllocator::make(std::make_unique<CodeReservation>()));

  // Discover the TLS offset for PyThreadState so the JIT can load tstate
  // directly from the thread-local segment register instead of calling
  // _PyThreadState_GetCurrent().
  jit::codegen::initThreadStateOffset();

  // Initialize the main compiler object and its context.  This will throw if
  // asmjit cannot initialize.
  mod_state->jit_context =
      std::make_unique<CompilerContext<Compiler>>(mod_state->watcher_state);

  if (initJitMethods(cinderx_module) < 0) {
    return -1;
  }

  if (install_jit_audit_hook() < 0 ||
      register_fork_callback(cinderx_module) < 0 ||
      register_gc_callback() < 0) {
    return -1;
  }

  if (getConfig().support_instrumentation) {
    patchSysMonitoringFunctions(*mod_state);
    patchSysSetProfileAndSetTrace(*mod_state);
  }
  if (getConfig().unlinked_frames) {
    patchSysGetframe(getframe_skipping_incomplete_def);
  } else if (CINDER_LAZY_ROOT_FRAMES && getConfig().no_frames) {
    hir::setGetframeRevealsHiddenFrames(
        patchSysGetframe(revealing_sys_getframe_def));
  }

  // Set up perf event writers.
  if (getConfig().perf_map.enabled) {
    mod_state->perf_writers.emplace_back(
        perf::makePerfMapWriter(isPreforkCompilationEnabled()));
  }
  if (!getConfig().perf_map.jit_dump_dir.empty()) {
    mod_state->perf_writers.emplace_back(
        perf::makeJitDumpWriter(
            getConfig().perf_map.jit_dump_dir,
            getConfig().perf_map.use_arch_timestamp));
  }

  setJitState(State::kRunning);
  Ci_SetJitFrameEntryCompile(checkCompileFunction);
#ifdef ENABLE_PREFORK_MODEL
  Ci_code_counters_frozen = false;
#endif

  mod_state->jit_list = std::move(jit_list);

  // JIT is now fully initialized.  If it was configured to run automatically on
  // startup, start scheduling functions for compilation now.
  bool has_auto_jit_threshold = false;
  if (auto compile_n = getConfig().compile_after_n_calls;
      compile_n.has_value()) {
    if (compile_after_n_calls_impl(*mod_state, *compile_n) < 0) {
      return -1;
    }
    has_auto_jit_threshold = true;
  }
  if (auto bytecodes = getConfig().compile_after_n_bytecodes;
      bytecodes.has_value()) {
    if (compile_after_n_bytecodes_impl(*mod_state, *bytecodes) < 0) {
      return -1;
    }
    has_auto_jit_threshold = true;
  }
  if (!has_auto_jit_threshold && mod_state->jit_list.get() != nullptr) {
    if (rescheduleJitList(*mod_state) < 0) {
      return -1;
    }
  }

  // A debugger or profiler can attach before CinderX is imported (e.g. native
  // Python binaries load the static `_cinderx` extension after site.py runs),
  // and the patched sys functions only observe later changes.
  if (getConfig().support_instrumentation &&
      !toggleJitBasedOnInstrumentationState(*mod_state)) {
    return -1;
  }

  jit::initJitGcSlots();

  return 0;
}

namespace {

void requestRecompileForRuntime(PyFunctionObject* func, CodeRuntime* runtime) {
  try {
    Ref<CompiledFunction> expected;
    {
      FreeThreadedJITEntrypointGuard guard;
      Context* ctx = getContext();
      BorrowedRef<CompiledFunction> current =
          ctx == nullptr ? nullptr : ctx->lookupFunc(func);
      if (current == nullptr || current->runtime() != runtime) {
        return;
      }
      expected = Ref<CompiledFunction>::create(current);
    }
    scheduleRecompile(func, expected);
  } catch (const std::exception& exn) {
    JIT_DLOG("Recompilation request failed: {}", exn.what());
    PyErr_Clear();
  }
}

} // namespace

void rt::checkRecompile(PyFunctionObject* func) {
#if CINDER_CAN_IDENTIFY_JIT_FRAMES
  requestRecompileForRuntime(
      func, jitFrameGetCodeRuntime(currentFrame(PyThreadState_Get())));
#endif
}

void rt::recoverFromGuardFailure(PyFunctionObject* func, CodeRuntime* runtime) {
  if (!PyErr_Occurred()) {
    requestRecompileForRuntime(func, runtime);
  }
}

void scheduleRecompile(
    BorrowedRef<PyFunctionObject> func,
    BorrowedRef<CompiledFunction> expected) {
  ModuleOwner owner = retainModuleOwner();
  if (owner.get() == nullptr) {
    return;
  }
  {
    FreeThreadedJITEntrypointGuard guard;
    Context* ctx = getContext();
    // Only proceed while the JIT is usable and func still calls the generation
    // that reached this helper; it may have been deopted or rebound meanwhile.
    if (expected == nullptr || ctx == nullptr || !isJitUsable() ||
        ctx->lookupFunc(func) != expected ||
        func->vectorcall != expected->vectorcallEntry()) {
      return;
    }
    BorrowedRef<CompiledFunction> current = ctx->lookupCode(
        func->func_code, func->func_builtins, func->func_globals);
    // Another function sharing this code and environment may have published a
    // replacement already. Adopt it for future calls instead of recompiling.
    if (current != nullptr && current != expected) {
      ctx->adoptRecompile(func, expected, current);
      return;
    }
  }
  scheduleBackgroundCompile(
      *cinderx::getModuleState(owner.get()), func, expected);
}

void cancelBackgroundCompiles(Context& ctx) {
  BackgroundCompileRegistry& reg = ctx.backgroundCompileRegistry();

  std::vector<std::thread> workers_to_join;
  // Tasks pulled out of the queue below.  Destroyed after the GIL is
  // reacquired: each task holds Python references
  std::deque<std::unique_ptr<BackgroundCompileTask>> abandoned;
  // Release the GIL so the workers (each holding its own dedicated thread
  // state and acquiring the GIL to compile and finalize) can make progress
  // while we drain.
  {
    PyBeginAllowThreads allow_threads;
    {
      std::unique_lock<std::mutex> lock(reg.mutex);
      // Notify the workers to shutdown immediately
      reg.shutdown = true;
      reg.worker_target = 0;
      reg.queue_cv.notify_all();
      workers_to_join = std::move(reg.workers);
      reg.worker_started = false;
    }
    for (auto& worker : workers_to_join) {
      if (worker.joinable()) {
        worker.join();
      }
    }
    // The joined workers never took the tasks still sitting in the queue, but
    // each one still holds the in-flight reservation its scheduler handed
    // over.  Reclaim those here so the drain below only waits for threads
    // that are still preloading.
    {
      std::unique_lock<std::mutex> lock(reg.mutex);
      abandoned.swap(reg.queue);
      if (reg.in_flight_count >= abandoned.size()) {
        reg.in_flight_count -= abandoned.size();
      } else {
        reg.in_flight_count = 0;
      }
      reg.drain_cv.notify_all();
    }
    // Wait for threads that admitted a compile and are still preloading it.
    {
      std::unique_lock<std::mutex> lock(reg.mutex);
      reg.drain_cv.wait(lock, [&reg] { return reg.in_flight_count == 0; });
    }
  }
  for (auto& task : abandoned) {
    ctx.removeActiveCompile(
        CompilationKey{task->code, task->builtins, task->globals});
  }
  // `shutdown` deliberately stays set: this only runs while the interpreter
  // is going away, and re-enabling background compilation here would let the
  // Python code that runs during the rest of shutdown start a fresh worker.
}

void beginShutdown(ModuleState& mod_state) {
  {
    FreeThreadedJITEntrypointGuard guard;
    if (!isJitInitialized()) {
      return;
    }
    setJitState(State::kFinalizing);
  }

  // Wait for any multi-threaded compile worker threads to finish before tearing
  // down the JIT state they depend on.
  {
    PyBeginAllowThreads allow_threads;
    mod_state.joinCompileWorkers(
        std::unique_lock{mod_state.compile_worker_mutex});
  }

  // Drain any in-flight background compiles before tearing down JIT state they
  // depend on.
  auto* ctx = static_cast<Context*>(mod_state.jit_context.get());
  if (ctx != nullptr) {
    cancelBackgroundCompiles(*ctx);
  }
}

void finalize(ModuleState& mod_state) {
  if (!isJitInitialized()) {
    return;
  }
  beginShutdown(mod_state);
  FreeThreadedJITEntrypointGuard guard;
  auto* ctx = static_cast<Context*>(mod_state.jit_context.get());

  // Deopt all JIT generators, since JIT generators reference code and other
  // metadata that we will be freeing later in this function.
  std::vector<Ref<PyFunctionObject>> compiled_funcs;
  PyUnstable_GC_VisitObjects(finalize_visitor, &compiled_funcs);
  for (auto& func : compiled_funcs) {
    if (auto* current_ctx =
            static_cast<Context*>(mod_state.jit_context.get())) {
      deoptFuncImpl(*current_ctx, func);
    }
  }
  compiled_funcs.clear();

#if Py_DEBUG
  // Nothing may be left on a compiled entry point once we start freeing the
  // code itself, so make the sweep's completeness a checked invariant rather
  // than an assumption.
  size_t still_compiled = 0;
  auto counter = [](PyObject* obj, void* arg) {
    if (PyFunction_Check(obj) &&
        isJitCompiled(BorrowedRef<PyFunctionObject>{obj})) {
      (*static_cast<size_t*>(arg))++;
    }
    return 1;
  };
  PyUnstable_GC_VisitObjects(counter, &still_compiled);
  JIT_CHECK(
      still_compiled == 0,
      "{} functions are still JIT-compiled after the shutdown deopt sweep",
      still_compiled);
#endif

  JIT_DLOG("CinderX JIT Total Compilation Time: {}", ctx->totalCompileTime());

  if (getConfig().log.dump_stats) {
    dump_jit_stats(*ctx);
  }

  ctx->clearDeoptStats();
  ctx->releaseReferences();

  deleteJitList(mod_state);

#ifndef ENABLE_CODE_OBJECT_GC
  // Clear some global maps that reference Python data.
  auto& jit_code_outer_funcs = ctx->codeOuterFunctions();
  jit_code_outer_funcs.clear();
  ctx->outerFuncNestedCodes().clear();
#endif
  mod_state.jit_context.reset();
  mod_state.code_allocator.reset();

  restoreSysMonitoringRegisterCallback(mod_state);
  restoreSysSetProfileAndSetTrace(mod_state);

  Ci_SetJitFrameEntryCompile(nullptr);
  setJitState(State::kNotInitialized);
}

bool shouldScheduleCompile(BorrowedRef<PyFunctionObject> func) {
  BorrowedRef<PyCodeObject> code{func->func_code};
  return shouldAlwaysScheduleCompile(code) ||
      getConfig().compile_after_n_calls.has_value() ||
      getConfig().compile_after_n_bytecodes.has_value();
}

#ifndef ENABLE_CODE_OBJECT_GC
// true/false if we've decisively scheduled or not scheduled the compilation.
// std::nullopt if we need to do a full lookup to schedule the function.
inline std::optional<bool> scheduleNestedFunction(
    CodeAllocator* code_allocator,
    BorrowedRef<PyFunctionObject> func,
    NestedCompileData* data) {
  // The entry only speaks for functions still carrying the code's own name;
  // anything else has to go through the full per-function lookup.
  if (!nestedCompileDataMatches(func, *data)) {
    return std::nullopt;
  }

  // Checked before the compile below is handed over: the entry can be holding
  // a compile made for a renamed instance of this code (see
  // Context::codeCompiled), and that must not be a way for a function the JIT
  // list excludes to end up compiled anyway.
  JitEligibility eligibility = data->eligibility();
  if (eligibility == JitEligibility::Ineligible) {
    return false;
  }

  BorrowedRef<CompiledFunction> compiled = data->compiledFunction();
  if (compiled != nullptr && !isInstrumentationActive()) {
    CodeRuntime* runtime = compiled->runtime();
    if (runtime == nullptr || runtime->globals() != func->func_globals ||
        runtime->builtins() != func->func_builtins) {
      return std::nullopt;
    }

    // Already attached to this compile (for example, scheduled again by
    // a later threshold walk); adding it again would trip the
    // no-duplicates check in addFunction().
    if (func->vectorcall == compiled->vectorcallEntry()) {
      return true;
    }

    // Takes the reference and publishes the entry point together, so the
    // function is never observably JIT-compiled without owning its
    // CompiledFunction.
    compiled->addFunction(func);
    return true;
  }

  if (eligibility == JitEligibility::Eligible && !shouldScheduleCompile(func)) {
    return false;
  }

  if (hasCompileFailed(data->code())) {
    return false;
  }

  setVectorcall(func, jitVectorcall);
  if (!canCompileFunctionLater(code_allocator)) {
    setVectorcall(func, getInterpretedVectorcall(func));
    return false;
  }
  return true;
}

#endif

bool scheduleJitCompile(
    ModuleState& state,
    BorrowedRef<PyFunctionObject> func) {
  FreeThreadedJITEntrypointGuard guard;

  // Re-entrant creation during a threaded compile (e.g. a worker preloading
  // a callee runs Python that defines new functions) must not touch shared
  // JIT state. Leave new functions interpreted; they compile later.
  if (ThreadedCompileContext::compileRunning() || isJitFinalizing()) {
    return false;
  }

#ifndef ENABLE_CODE_OBJECT_GC
  // A code object's cached eligibility and compile can be reused regardless
  // of how this function was created.
  if (NestedCompileData* data = nestedCompileData(func->func_code)) {
    if (std::optional<bool> result =
            scheduleNestedFunction(state.code_allocator.get(), func, data)) {
      return *result;
    }
  }

#endif

  auto eligible = getCompilationEligibility(state, func);
  if (eligible == JitEligibility::Ineligible) {
    return false;
  }
#ifndef ENABLE_CODE_OBJECT_GC
  trackEligibleCodeObjects(state, func, func->func_code);
#endif

  // If we're not eligible due to the JIT list check if we have config (e.g.
  // auto jit, jit all, or jit all static methods) that makes compilation happen
  // automatically.
#ifndef ENABLE_CODE_OBJECT_GC
  if (eligible == JitEligibility::Eligible && !shouldScheduleCompile(func)) {
    return false;
  }
#endif

  // Could be creating an inner function with an already-compiled code object.
  if (isJitCompiled(func)) {
    return true;
  }

  // Attempt to attach already-compiled code even if the JIT is disabled, as
  // long as it hasn't been finalized and instrumentation isn't active.
  // Reopting during active instrumentation would bypass monitoring events.
  //
  // Without this, nested code objects would almost never run their compiled
  // functions if the user had disabled the JIT without selecting to deopt
  // everything.  This is a weird behavior though, to have "new" functions get
  // JIT-compiled code despite the JIT being disabled.
  if (!isInstrumentationActive()) {
    auto* ctx = jitCtx(state);
    if (ctx != nullptr && reoptFunc(*ctx, func)) {
      return true;
    }
  }

#ifdef ENABLE_CODE_OBJECT_GC
  if (eligible == JitEligibility::Eligible && !shouldScheduleCompile(func)) {
    return false;
  }
#endif

  if (!isJitUsable()) {
    return false;
  }

  setVectorcall(func, jitVectorcall);
  if (!registerFunction(state, func)) {
    setVectorcall(func, getInterpretedVectorcall(func));
    return false;
  }

  return true;
}

namespace {

// Entry point of the compile registered for func's code, builtins and
// globals, or nullptr if there is none. func->vectorcall can't be trusted to
// identify the compile: it can be copied from another function, as Dynamo's
// _PyFunction_CopyWithNewCode() does when giving a function new code.
vectorcallfunc lookupCompiledEntry(BorrowedRef<PyFunctionObject> func) {
  FreeThreadedJITEntrypointGuard guard;

  CompilerContext<Compiler>* ctx = jitCtx();
  if (ctx == nullptr) {
    return nullptr;
  }
  BorrowedRef<CompiledFunction> compiled =
      ctx->lookupCode(func->func_code, func->func_builtins, func->func_globals);
  return compiled != nullptr ? compiled->vectorcallEntry() : nullptr;
}

} // namespace

// Frame-evaluator counterpart of jitVectorcall(): func was reached through
// Ci_EvalFrame rather than through its vectorcall, so no call-count check
// has run for it yet. Returns the compiled entry point, or nullptr when the
// frame should be interpreted (PyErr_Occurred() distinguishes a compilation
// error, in which case the caller fails the frame). Compiling here leaves
// func->vectorcall on the compiled entry point, which in PEP 523-only mode
// sends calls back through a foreign frame evaluator itself.
vectorcallfunc checkCompileFunction(PyFunctionObject* raw_func) {
  BorrowedRef<PyFunctionObject> func{raw_func};
  if (!isJitUsable() || isInstrumentationActive()) {
    return nullptr;
  }
  BorrowedRef<PyCodeObject> code{func->func_code};
  if (code->co_flags & CI_CO_STATICALLY_COMPILED) {
    return nullptr;
  }
  // Also finds compiles func isn't attached to (for example, it was deopted
  // and parked, or the code was compiled as a nested callee of another
  // function). Running the entry directly avoids re-finalizing, which would
  // register the same function twice.
  if (vectorcallfunc entry = lookupCompiledEntry(func)) {
    return entry;
  }
  if (hasCompileFailed(code)) {
    return nullptr;
  }

  auto const call_limit = getConfig().compile_after_n_calls;
  auto const bytecode_limit = getConfig().compile_after_n_bytecodes;
  bool is_hot = call_limit.has_value() && codeCallCount(code) >= *call_limit;
  is_hot = is_hot ||
      (bytecode_limit.has_value() &&
       codeInterpretedBytecodeCount(code) >= *bytecode_limit);
  if (!is_hot) {
    return nullptr;
  }

  if (getConfig().background_compile) {
    bool background_attempted = false;
    try {
      auto owner = retainModuleOwner();
      if (owner != nullptr) {
        scheduleBackgroundCompile(*cinderx::getModuleState(owner.get()), func);
      }
      background_attempted = true;
    } catch (CAPIError&) {
      return nullptr;
    } catch (std::exception& exn) {
      JIT_DLOG("{}", exn.what());
    }
    if (background_attempted) {
      return nullptr;
    }
  }

  Result result;
  try {
    auto owner = retainModuleOwner();
    ModuleState* state =
        owner != nullptr ? cinderx::getModuleState(owner.get()) : nullptr;
    result = state != nullptr ? compileFunction(*state, func)
                              : Result::NOT_INITIALIZED;
  } catch (CAPIError&) {
    return nullptr;
  } catch (const std::exception& exn) {
    JIT_DLOG("{}", exn.what());
    result = Result::UNKNOWN_ERROR;
  }
  if (result == Result::PYTHON_EXCEPTION && PyErr_Occurred()) {
    return nullptr;
  }
  // Only failures caused by the code itself; the others (the JIT being paused
  // or out of code space, a missing preloader, ...) can succeed later.
  if (result == Result::CANNOT_SPECIALIZE || result == Result::UNKNOWN_ERROR) {
    recordCompileFailure(code);
  }
  return lookupCompiledEntry(func);
}

// Preload a function and its dependencies, then compile them all.
//
// Failing to compile a dependent function is a soft failure, and is ignored.
Result compileFunction(ModuleState& state, BorrowedRef<PyFunctionObject> func) {
  if (!hasDictNamespaces(func)) {
    return Result::CANNOT_SPECIALIZE;
  }
  // Preloading can execute arbitrary Python code, so run it without
  // holding the entry lock to avoid deadlocks.
  hir::IsolatedPreloaders ip;
  {
    FreeThreadedJITEntrypointGuard guard;
    if (!isJitInitialized()) {
      return Result::NOT_INITIALIZED;
    }
    if (isJitPaused()) {
      return Result::PAUSED;
    }
    if (!isJitUsable()) {
      return Result::UNKNOWN_ERROR;
    }

#ifndef ENABLE_CODE_OBJECT_GC
    // We generally track function objects when they are created. But we may
    // need to re-track here. A function can have nested functions and those
    // nested functions can out-live the function that created them. When the
    // outer function is destroyed we need to remove the dangling registrations
    // in codeOuterFunctions. We will treat whatever remains as new top-level
    // functions.
    auto code = Ref<PyCodeObject>::create(func->func_code);
    trackEligibleCodeObjects(state, func, code);
#endif
  }

  auto targets = preloadFuncAndDeps(state, func);
  if (targets.empty()) {
    return PyErr_Occurred() ? Result::PYTHON_EXCEPTION : Result::NO_PRELOADER;
  }

  FreeThreadedJITEntrypointGuard guard;
  if (!isJitInitialized()) {
    return Result::NOT_INITIALIZED;
  }
  if (isJitPaused()) {
    return Result::PAUSED;
  }
  if (!isJitUsable()) {
    return Result::UNKNOWN_ERROR;
  }

  auto* jit_ctx = jitCtx(state);

  if (targets.size() > 1) {
    JIT_DLOG(
        "Compiling {} along with {} functions it calls",
        funcFullname(func),
        targets.size() - 1);
  }

  // Re-entrant execution during preloading may replace or invalidate a target.
  // Only report success for the requested function, not for its dependencies.
  auto result = Result::NO_PRELOADER;

  for (const auto& [preloader, target] : targets) {
    if (target->func_code != preloader->code()) {
      continue;
    }
    // Don't compile functions that were preloaded purely for inlining.
    bool is_static = preloader->code()->co_flags & CI_CO_STATICALLY_COMPILED;
    if (target != func && !is_static) {
      continue;
    }

    // Holds the GIL, so any reference handed back is released right here.
    auto target_result = compilePreloader(
                             jit_ctx,
                             *state.code_allocator,
                             *preloader,
                             Ref<PyFunctionObject>::create(target))
                             .first;
    JIT_CHECK(
        target_result != Result::PYTHON_EXCEPTION,
        "Raised a Python exception while JIT-compiling function {}, which is "
        "not allowed",
        funcFullname(target));
    JIT_CHECK(
        target_result != Result::NO_PRELOADER,
        "Cannot find a preloader for function {}, despite it just being "
        "preloaded",
        funcFullname(target));

    // If we hit the max code size limit, stop compiling further functions
    if (target_result == Result::OVER_MAX_CODE_SIZE) {
      return target_result;
    }
    if (target == func) {
      result = target_result;
    }
  }

  return result;
}

std::vector<CompilationUnit> preloadFuncAndDeps(
    ModuleState& state,
    BorrowedRef<PyFunctionObject> func,
    bool forcePreload) {
  if (!hasDictNamespaces(func)) {
    return {};
  }
  // Add one for the original function itself.  When forcePreload is set the
  // caller wants all dependents regardless of the configured limit.
  size_t limit = forcePreload ? std::numeric_limits<size_t>::max()
                              : getConfig().preload_dependent_limit + 1;

  // Re-entrant Python execution during preloading can drop references to
  // queued targets. Own targets throughout preloading and compilation.
  std::deque<Ref<PyFunctionObject>> worklist;
  std::vector<CompilationUnit> result;

  worklist.push_back(Ref<PyFunctionObject>::create(func));

  auto shouldPreload = [&](BorrowedRef<PyFunctionObject> f) {
    return hasDictNamespaces(f) && !isPreloaded(f) &&
        (forcePreload ||
         getCompilationEligibility(state, f) != JitEligibility::Ineligible);
  };

  while (worklist.size() > 0 && result.size() < limit) {
    auto f = std::move(worklist.front());
    worklist.pop_front();

    hir::Preloader* preloader = preload(hir::PreloadUnit{f});

    if (preloader == nullptr) {
      return {};
    }
    result.emplace_back(preloader, std::move(f));

    // Protect shared JIT list/context lookups during eligibility checks.
    FreeThreadedJITEntrypointGuard guard;

    // Preload all invoked Static Python functions because then the JIT can
    // compile them and emit direct calls to them from the original function.
    for (const auto& [descr, target] : preloader->invokeFunctionTargets()) {
      if (!target->isFunction() || !target->is_statically_typed) {
        continue;
      }
      BorrowedRef<PyFunctionObject> target_func = target->func();
      if (shouldPreload(target_func)) {
        worklist.push_back(Ref<PyFunctionObject>::create(target_func));
      }
    }

    // Preload any used functions in case the JIT might want to inline them.
    for (const auto& [idx, name] : preloader->globalNames()) {
      BorrowedRef<> obj = preloader->global(idx);
      if (!obj || !PyFunction_Check(obj)) {
        continue;
      }
      BorrowedRef<PyFunctionObject> target_func = obj.get();
      if (shouldPreload(target_func)) {
        worklist.push_back(Ref<PyFunctionObject>::create(target_func));
      }
    }
  }

  // Prune any target whose code was replaced during preloading.
  FreeThreadedJITEntrypointGuard guard;
  std::erase_if(result, [](const auto& target) {
    return target.func->func_code != target.preloader->code();
  });

  std::reverse(result.begin(), result.end());
  return result;
}

void codeDestroyed(Context& ctx, BorrowedRef<PyCodeObject> code) {
#ifdef ENABLE_CODE_OBJECT_GC
  std::vector<Ref<CompiledFunction>> released;
  {
    FreeThreadedJITEntrypointGuard guard;

    released = ctx.releaseCode(code);
  }
  for (auto& compiled : released) {
    compiled->clear(CompiledFunction::ClearReason::kCodeDestroyed);
  }
#else
  ctx.codeOuterFunctions().erase(code);
  ctx.clearFunctionEntryCache(code);

  // This can destroy the context.  Do not use `ctx` after this.
  ctx.eraseNestedCompileData(code);
#endif
}

std::vector<Ref<CompiledFunction>> funcDestroyed(
    ModuleState& state,
    BorrowedRef<PyFunctionObject> func) {
  // Context might already be destroyed.
  if (CompilerContext<Compiler>* ctx = jitCtx(state)) {
#ifndef ENABLE_CODE_OBJECT_GC
    unregisterFunctionCodes(state, *ctx, func);
#endif
    return ctx->releaseFunction(func);
  }
  return {};
}

void funcModified(ModuleState& state, BorrowedRef<PyFunctionObject> func) {
  // Context might already be destroyed.
  if (CompilerContext<Compiler>* ctx = jitCtx(state)) {
    if (BorrowedRef<CompiledFunction> compiled = ctx->lookupFunc(func)) {
      compiled->patchRegisterEntryForDeopt();
    }
    // Patch any callers that inlined the old code object.
    ctx->notifyFuncModified(func);

    // Clean up registrations for the old code object. At this point
    // func->func_code still refers to the old code. The caller will update
    // func->func_code and call scheduleCompile() to re-register with the new
    // code.
#ifndef ENABLE_CODE_OBJECT_GC
    unregisterFunctionCodes(state, *ctx, func);
#endif

#ifdef ENABLE_CODE_OBJECT_GC
    auto released = ctx->releaseFunction(func);
#else
    // This can destroy the context.  Do not use `ctx` after this.
    deoptFuncImpl(*ctx, func);
#endif
  }
}

void typeDestroyed(BorrowedRef<PyTypeObject> type) {
  if (CompilerContext<Compiler>* ctx = jitCtx()) {
    ctx->notifyTypeModified(type, nullptr);
  }
}

void typeModified(BorrowedRef<PyTypeObject> type) {
  if (CompilerContext<Compiler>* ctx = jitCtx()) {
    ctx->notifyTypeModified(type, type);
  }
}

void typeNameModified(BorrowedRef<PyTypeObject> type) {
  // We assume that this is a very rare case, and simply give up on tracking
  // the type if it happens.
  if (CompilerContext<Compiler>* ctx = jitCtx()) {
    ctx->notifyTypeModified(type, type);
  }
}

namespace {

// Recheck the code flags that admitCompile() checked, as they may have changed
// since admission.
bool hasCompilableCodeFlags(const hir::Preloader& preloader) {
  BorrowedRef<PyCodeObject> code = preloader.code();
  if (!hasRequiredCodeFlags(code)) {
    JIT_DLOG(
        "Can't compile {} due to missing required code flags",
        preloader.fullname());
    return false;
  }
  if (code->co_flags & CI_CO_SUPPRESS_JIT) {
    JIT_DLOG(
        "Can't compile {} as it has had the JIT suppressed",
        preloader.fullname());
    return false;
  }
  constexpr int forbidden_flags = CO_ASYNC_GENERATOR;
  if (code->co_flags & forbidden_flags) {
    JIT_DLOG(
        "Cannot JIT compile {} as it has prohibited code flags: 0x{:x}",
        preloader.fullname(),
        code->co_flags & forbidden_flags);
    return false;
  }
  return true;
}

} // namespace

std::pair<Result, Ref<PyFunctionObject>> compilePreloaderImpl(
    jit::CompilerContext<Compiler>* jit_ctx,
    const hir::Preloader& preloader,
    Ref<PyFunctionObject>&& func,
    std::unique_ptr<CompiledFunctionData>* replacement,
    bool keep_reservation,
    Profile* profile) {
  // The admitted preloader owns the code and its environment. A nested
  // code's outer registration may have disappeared since admission.
  BorrowedRef<PyCodeObject> code = preloader.code();

  if (code == nullptr) {
    JIT_DLOG("Can't compile {} as it has no code object", preloader.fullname());
    return {Result::CANNOT_SPECIALIZE, std::move(func)};
  }

  BorrowedRef<PyDictObject> builtins = preloader.builtins();
  BorrowedRef<PyDictObject> globals = preloader.globals();

  CompilationKey key{code, builtins, globals};
  // The caller is responsible for admitting this compile while holding the GIL
  // (see admitCompile).  Doing the compiled_codes_ lookup here would read it
  // from the background worker, which runs with the GIL released.
  //
  // This function takes over the admission and releases it on every path out.
  // The caller must not release it again: once released, another thread can
  // admit the same key, and a second release would drop that admission.
  JIT_DCHECK(
      jit_ctx->hasActiveCompile(key),
      "compile of {} was not admitted by its caller",
      preloader.fullname());

  if (!hasCompilableCodeFlags(preloader)) {
    if (!keep_reservation) {
      jit_ctx->removeActiveCompile(key);
    }
    return {Result::CANNOT_SPECIALIZE, std::move(func)};
  }

  std::optional<CompiledFunctionData> compiled_func;
  try {
    compiled_func = jit_ctx->compiler().compile(
        preloader,
        replacement == nullptr ? CompileMode::kInitial
                               : CompileMode::kRecompile,
        profile);
  } catch (const std::exception& exn) {
    JIT_DLOG("{}", exn.what());
    // A throw can leave a Python error set (e.g. from a failed C API call).
    // Clear it so the function doesn't fail when it runs interpreted.
    clearPythonException();
  }

  JITCompilationLock lock;
  if (!keep_reservation) {
    jit_ctx->removeActiveCompile(key);
  }
  if (!compiled_func.has_value()) {
    return {Result::UNKNOWN_ERROR, std::move(func)};
  }

  register_pycode_debug_symbol(
      preloader.code(), preloader.fullname().c_str(), *compiled_func);

  if (replacement != nullptr) {
    *replacement =
        std::make_unique<CompiledFunctionData>(std::move(*compiled_func));
    return {Result::OK, std::move(func)};
  }
  return {
      Result::OK,
      jit_ctx->codeCompiled(key, std::move(*compiled_func), std::move(func))};
}

bool isPreforkCompilationEnabled() {
  return kOS != OS::kWindows && getConfig().compile_perf_trampoline_prefork;
}

} // namespace cinderx::jit
