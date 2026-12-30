// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include "cinderx/Common/define.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cinderx::jit {

inline constexpr uint32_t kProfileGuardFailureThreshold = 10;

// Lifetime diagram of the JIT compiler:
//
//   NotInitialized <---------+
//        |                   |
//        v                   |
//     Running <---> Paused   |
//        |            |      |
//        v            |      |
//    Finalizing <-----+      |
//        |                   |
//        |                   |
//        +-------------------+
enum class State : uint8_t {
  kNotInitialized,
  kRunning,
  kPaused,
  kFinalizing,
};

// List of HIR optimization passes to run.
struct HIROptimizations {
  bool begin_inlined_function_elim{true};
  bool builtin_load_method_elim{true};
  bool clean_cfg{true};
  bool common_subexpression_elim{true};
  bool dead_code_elim{true};
  bool dynamic_comparison_elim{true};
  bool guard_type_removal{true};
  bool inliner{true};
  bool insert_update_prev_instr{true};
  bool phi_elim{true};
  bool simplify{true};
  bool sink_primitive_box{true};
};

// Configuration options to control the simplifier's behavior.
struct SimplifierConfig {
  // The maximum number of times the simplifier can process a function's CFG.
  size_t iteration_limit{100};
  // The maximum number of new blocks that can be added by the simplifier to a
  // function.
  size_t new_block_limit{1000};
};

// Configuration options to control the inliner's behavior.
struct InlinerConfig {
  // Limit on how much the inliner can inline.  The number here is internal to
  // the inliner, doesn't have any specific meaning, and can change as the
  // inliner's algorithm changes.
  size_t cost_limit{2000};
  // Prune an inlining candidate when the caller's call count is at least this
  // many times the callee's call count.  A callee's total call count is an
  // upper bound on the calls made from any single call site, so a callee called
  // far less often than the caller must be a cold call site that isn't worth
  // inlining.  Only applied when the caller has a non-zero call count.
  size_t cold_call_threshold{20};
  // Maximum depth for transitive (recursive) inlining.  When the inliner
  // inlines a function it also considers that function's own callees as
  // candidates; this bounds how many levels deep that can go.  A top-level call
  // site is at depth 0, so a function inlined there lands at depth 1.
  //
  // A limit of 1 will disable transitive inlining entirely, and only allow
  // inlining direct function calls.
  size_t depth_limit{10};
};

struct GdbOptions {
  // Whether GDB support is enabled.
  bool supported{false};
  // Whether to write generated ELF objects to disk.
  bool write_elf_objects{false};
};

// Settings related to registering unwind info for JIT-compiled code.
struct UnwindOptions {
  // Register JIT code with libgcc via `__register_frame`, so C++
  // exceptions and `backtrace()` can unwind through JIT code.  On by
  // default: on libgcc older than GCC 13, every C++ exception or
  // `backtrace()` frame lookup takes a global mutex and walks every
  // registered frame, but the default code allocator registers only
  // once per 2MiB chunk of JIT code, so the number of registered frames
  // stays small.  HP libunwind registration (via `_U_dyn_register`) is
  // unaffected and stays on.  Changing the flag only affects code
  // allocated afterwards; frames registered while it was on stay
  // registered until their code is freed.
  bool libgcc_frame_registration{true};
};

// Options for controlling how JIT-compiled functions are serialized out for
// external profiling tools (i.e. Linux perf).
struct PerfMapOptions {
  // To which directory to write JIT dumps to, implies JIT dumps are enabled.
  std::string jit_dump_dir;
  // Whether perf map support is enabled.
  bool enabled{false};
  // Whether to use architecture-specific timestamps in JIT dumps.
  bool use_arch_timestamp{false};
};

struct JitListOptions {
  // Name of the file loaded in as a JIT list.
  std::string filename;
  // Raise a Python error when a line fails to parse.
  bool error_on_parse{false};
  // Use line numbers or not when checking if a function is on a JIT list.
  bool match_line_numbers{false};
};

struct LogOptions {
  // Log general debug messages from the JIT.
  bool debug{false};
  // Log debug messages in dataflow analysis.
  bool debug_dataflow_analysis{false};
  // Log debug messages in the guard removal pass.
  bool debug_guard_removal{false};
  // Log debug messages in the inlining pass.
  bool debug_inliner{false};
  // Log debug messages in the refcount insertion pass.
  bool debug_refcount{false};
  // Log debug messages in the register allocation pass.
  bool debug_regalloc{false};

  // Log HIR, before any passes are run.
  bool dump_hir_initial{false};
  // Log HIR after every pass is run.
  bool dump_hir_passes{false};
  // Log HIR after all passes have been run.
  bool dump_hir_final{false};

  // Log LIR, across all stages.
  bool dump_lir{false};
  // Show the originating HIR instruction for LIR instruction blocks.
  bool lir_origin{true};

  // Log disassembly of compiled functions.
  bool dump_asm{false};
  // Symbolize functions in disassembled call instructions.
  bool symbolize_funcs{true};

  // Log general JIT stats.
  bool dump_stats{false};

  // The file where to write logs to.
  FILE* output_file{stderr};
};

// Settings related to the memory allocated for JIT-compiled code.
struct MemoryOptions {
  // Use huge pages for allocated code.
  bool huge_pages{true};
  // Use huge pages for cold code sections as well.  Only applicable when
  // multiple_code_sections is enabled.
  bool cold_code_huge_pages{false};
  // Split allocated code into separate hot and cold sections.
  bool multiple_code_sections{false};
  // Allocate JIT code near rt::call by passing an mmap address hint.  This
  // keeps runtime helper calls within direct branch range and improves
  // instruction cache / TLB locality.  Falls back to unhinted allocation when
  // the kernel can't place the allocation near the hint.
  bool hinted_code_allocation{false};
  // Bytes of address space to reserve at a time for JIT code, which chunks are
  // then carved out of.  This keeps code within direct branch range of itself
  // instead of letting unrelated mappings scatter it across the address space.
  // 0 maps each chunk independently.  Only used on Linux.
  size_t code_reservation_size{64 * 1024 * 1024};
};

enum class AsmSyntax : uint8_t {
  ATT,
  Intel,
};

// Which register allocator the JIT should use to lower LIR virtual registers to
// physical locations.
enum class RegAllocKind : uint8_t {
  // Optimizing linear scan allocator (the default).
  kLinearScan,
  // Trivial allocator that spills everything to the stack.  Intended for
  // testing and isolating the rest of the JIT pipeline.
  kSpill,
};

// How a compiled function manages its root interpreter frame.
enum class FrameMode : uint8_t {
  // The prologue initializes the root frame and links it into the thread
  // state, and the epilogue unlinks it.
  kFramed,
  // The root frame is left uninitialized and unlinked while the body runs.
  // Pending work (signal handlers, finalizers, GIL handoffs) runs with the
  // root frame linked. By default this is only used for functions whose
  // compiled body runs no other outside code. With
  // JitConfig::unlinked_frames it is also used for functions that call
  // outside code, which then sees the caller's frame in place of theirs.
  // Deopt builds the frame from metadata. Profilers that sample the frame
  // chain from outside the process don't see these functions, and charge
  // their time to the caller. Neither does C code that reads the current
  // frame, such as tracemalloc when it records an allocation.
  kLazyRoot,
  // The root frame is linked as a hidden frame (see isHiddenJitFrame()):
  // CPython skips it when it walks the frame chain, but CinderX finds it
  // there. Deopt, forced deopt, pending work, and sys._getframe reveal it as
  // an ordinary lightweight frame first. Pending work only does so when it
  // runs in the function's own body: a signal handler that runs inside a C
  // function it calls, such as time.sleep(), gets the function's caller as its
  // frame. Used for functions that can run arbitrary code.
  kHiddenRoot,
};

constexpr uint32_t kDefaultAutoJitCallThreshold = 1'000;
constexpr uint32_t kDefaultAutoJitBytecodeThreshold = 100'000;

// Collection of configuration values for the JIT.
//
// Note: It's fine to store non-trivially destructible objects like std::string
// in this.  It is *not fine* to store Python objects in this because it has
// process lifetime and outlives the Python runtime.
struct Config {
  // Ignore other CLI arguments and environment variables, force the JIT
  // to be initialized or uninitialized.  Intended for testing.
  std::optional<bool> force_init;
  bool allow_jit_list_wildcards{false};
  bool compile_all_static_functions{false};
  bool multithreaded_compile_test{false};
  // Use inline caches for attribute accesses.
  //
  // TODO(T250369692): FT support for inline-caches.
  bool attr_caches{!kFreeThreadedBuild};
  // Collect stats information about attribute caches.
  bool collect_attr_cache_stats{false};
  // Use dict-watcher-backed caches for global loads and preloaded imports.
  bool global_caches{true};
  // Read the current thread state straight out of the TLS block at an offset
  // discovered at startup, rather than calling into the runtime for it.  The
  // offset is specific to how this process laid out its static TLS.
  bool tls_thread_state{true};
  // Use inline caches for binary operations and comparisons, dispatching
  // through a per-cache specialization state machine on the operand types
  // observed at runtime.  Opt-in / off by default.
  bool binary_op_caches{false};
  // Use type annotations to create runtime checks.
  bool emit_type_annotation_guards{false};
  // Whether or not to JIT specialized opcodes or to fall back to their generic
  // counterparts.
  bool specialized_opcodes{true};

  // Support instrumentation (monitoring/tracing/profiling) by falling back to
  // the interpreter.
  bool support_instrumentation{true};

  // Compile functions with FrameMode::kLazyRoot where it is safe and the
  // build supports it.
  bool no_frames{false};

  // Also compile functions that can run arbitrary code with
  // FrameMode::kLazyRoot. Code that runs while such a function is active,
  // including tools that walk the frame chain, sees its caller's frame instead
  // of its own, so this trades frame introspection for speed. Functions that
  // name a builtin that reads its caller's frame, such as globals(), keep
  // their frame; the builtin reached any other way sees the caller's frame
  // too. Implies no_frames.
  bool unlinked_frames{false};

  // Add RefineType instructions for Static Python values before they get
  // typechecked.  Enabled by default as HIR doesn't pass through Static Python
  // types very well right now.  Disable to expose new typing opportunities in
  // HIR.
  //
  // TASK(T195042385): Replace this with actual typing.
  bool refine_static_python{true};
  HIROptimizations hir_opts;
  SimplifierConfig simplifier;
  InlinerConfig inliner;
  // Number of workers to use for batch compilation, like in precompile_all().
  // If this number isn't configured then batch compilation will happen inline
  // on the calling thread.
  size_t batch_compile_workers{0};
  // Compile lazily-triggered functions on a background thread without holding
  // the GIL, instead of compiling inline on the calling thread.  The calling
  // thread keeps running through the interpreter until the background
  // compilation finishes and swaps in the JIT-compiled entry point.
  bool background_compile{true};
  // Number of worker threads for background compilation.  The pool is
  // started lazily on the first scheduled compile and sized from this
  // value at that point; raising it afterwards grows the pool on the
  // next scheduled compile, lowering it lets idle workers exit.
  size_t background_compile_workers{2};
  // Calls before checking for a replacement compilation; zero disables
  // checks and profile guard recovery.
  uint32_t recompile_threshold{0};
  // When a function is being compiled, this is the maximum number of dependent
  // functions called by it that can be compiled along with it.
  size_t preload_dependent_limit{99};
  // Memory threshold after which we stop jitting.
  size_t max_code_size{0};
  // Maximum number of HIR blocks we can support for a single function.
  size_t max_hir_blocks{4000};
  // Maximum number of HIR instructions we can support for a single function.
  size_t max_hir_instrs{40000};
  // Maximum number of LIR blocks we can support for a single function.
  size_t max_lir_blocks{8000};
  // Maximum number of LIR instructions we can support for a single function.
  size_t max_lir_instrs{80000};
  // Size (in number of entries) of the inline attribute caches used by the JIT.
  uint32_t attr_cache_size{4};
  std::optional<uint32_t> compile_after_n_calls;
  std::optional<uint32_t> compile_after_n_bytecodes;
  // Number of free-list entries for JIT generator objects.
  size_t gen_free_list_entry_count{128};
  // Size (bytes) of free-list entries for JIT generator objects.
  size_t gen_free_list_entry_size{256};
  GdbOptions gdb;
  PerfMapOptions perf_map;
  UnwindOptions unwind;
  JitListOptions jit_list;
  LogOptions log;
  MemoryOptions mem;
  bool compile_perf_trampoline_prefork{false};
  bool dump_hir_stats{false};

  // The ASM syntax the JIT should use when disassembling.
  AsmSyntax asm_syntax{AsmSyntax::ATT};

  // The register allocator the JIT should use.
  RegAllocKind reg_alloc{RegAllocKind::kLinearScan};

  // List of function name patterns for which to capture compilation times.
  std::vector<std::string> capture_compilation_times_for;

  // Delay adaptive specialization until a function has been called enough
  // times.
  bool delay_adaptive_code{false};
  // Number of calls before adaptive specialization kicks in.
  uint64_t adaptive_threshold{80};

  // Use the native ABI (register) calling convention for direct calls between
  // JIT-compiled non-Static-Python functions, late-bound via trampolines.  Has
  // no effect under the prefork model (see useJitToJitCallingConvention).
  // Enabled by default; disable with CINDERX_JIT_TO_JIT_CALLS=0.
  bool use_jit_to_jit_calling_convention{true};

  // Keep calls to JIT-compiled functions visible to another PEP 523 frame
  // evaluator. Compiled vectorcall entry points check whether such an
  // evaluator is installed and if so send the call through the interpreter,
  // whose frame-entry check runs the compiled code. JIT-to-JIT direct calls
  // are disabled since they skip that check. Enable with
  // CINDERX_PEP523_ONLY=1 when another frame evaluator hook may be installed.
  bool pep523_only{false};
};

// The JIT's config object. The accessors defined below are used in very hot
// paths in the JIT and need to be defined in a header to ensure that they are
// inlined reliably without LTO.
extern Config s_jit_config;

// Get the JIT's current config object.
inline const Config& getConfig() {
  return s_jit_config;
}

// Get the JIT's current config object with the intent of modifying it.
inline Config& getMutableConfig() {
  return s_jit_config;
}

// Whether the JIT-to-JIT native calling convention is active.  Requires the
// feature flag and is disabled under the prefork model: it patches call sites
// at runtime (self-modifying code on the first call), which would fault in
// copy-on-write code pages shared across forked workers.
inline bool useJitToJitCallingConvention() {
#if defined(__APPLE__)
  // Not yet supported on macOS.
  return false;
#else
  const Config& config = getConfig();
  return config.use_jit_to_jit_calling_convention && !config.pep523_only &&
      !kPreforkModel;
#endif
}

// Check that the JIT is initialized.  Though it might be paused and or
// finalizing, it's not necessarily usable.
bool isJitInitialized();

// Check that the JIT is initialized and is currently usable.
bool isJitUsable();

// Check whether JIT or interpreter shutdown has begun.
bool isJitFinalizing();

// Check that the JIT is initialized but currently paused and unusable.
bool isJitPaused();

// Atomically move the JIT to a new lifetime state.
void setJitState(State state);

} // namespace cinderx::jit
