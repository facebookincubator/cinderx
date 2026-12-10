---
title: Profilers and Debuggers
description: "How the CinderX JIT works with Python profilers, debuggers, coverage tools and other tools that inspect a running program."
sidebar_label: Profilers and Debuggers
slug: /jit/profilers
---

# Profilers and Debuggers

Most Python profilers, debuggers and coverage tools work with CinderX, but what
they show depends on how they observe your program. There are two broad kinds
of tool:

| Kind of tool | Examples | What happens with CinderX |
| --- | --- | --- |
| Tools that hook into Python's event APIs (`sys.setprofile`, `sys.settrace`, `sys.monitoring`) | cProfile, pdb, debugpy, coverage.py, line_profiler, viztracer | CinderX pauses the JIT while the tool is active, so the tool sees every call, line and breakpoint. It measures your program as it runs in the interpreter, not as compiled code. |
| Tools that sample stacks by reading frames, either from another process or from a thread inside the program | py-spy, Austin, pystack, gdb `py-bt`, Scalene, Linux `perf` | CinderX cannot detect these tools, so the JIT keeps running. They are the right way to measure compiled code, but they cannot read every JIT frame (see [Sampling profilers](#sampling-profilers-such-as-py-spy)). |

## The JIT pauses automatically for tools that hook in

Compiled code does not emit the call, line and return events that profilers,
debuggers and coverage tools rely on. To keep these tools correct, CinderX
watches for a tool installing a hook and automatically pauses the JIT while the
hook is in place. CinderX watches these APIs:

- `sys.setprofile()` and `sys.settrace()`
- `threading.setprofile_all_threads()` and `threading.settrace_all_threads()`
- `sys.monitoring.register_callback()` and `sys.monitoring.free_tool_id()`

While the JIT is paused:

- Compiled functions [deoptimise](./deoptimization.md) back to the interpreter,
  including functions that are already running, so the tool receives their
  events.
- No new functions are compiled.

When the last hook is removed, the JIT resumes and compiled code is put back.
If a tool is already active when CinderX starts up (for example,
`python -m cProfile app.py`), the JIT starts out paused.

This means that a profile taken with one of these tools describes your program
running in the interpreter. The functions it calls and the lines it runs are
correct, but its timings do not reflect the speed of compiled code. To measure
JIT performance, use a sampling profiler or Linux `perf` instead.

### Tools that hook in from C

CinderX only sees hooks installed through the Python-level APIs listed above.
Some tools install their hook directly from C with `PyEval_SetProfile()` or
`PyEval_SetTrace()`, for example yappi, pyinstrument, memray, `torch.profiler`
and coverage.py's C tracer. If one of these tools is started in a program that
is already running with the JIT on, CinderX does not notice it. The JIT keeps
running, and compiled functions are missing from the results, with their time
or memory charged to the nearest caller that is not compiled.

To get correct results from these tools, either:

- Start the tool before the JIT is turned on, for example by launching your
  program through the tool's command-line runner. CinderX then sees the hook
  and keeps the JIT paused.
- Pause the JIT yourself around the code you are profiling, and stop the tool
  before the `with` block ends:

  ```python
  import cinderx.jit
  import yappi

  with cinderx.jit.pause(deopt_all=True):
      yappi.start()
      run_workload()
      yappi.stop()
  ```

  Pass `deopt_all=True` so that functions that are already compiled run in the
  interpreter too. If a tool is still attached when a `cinderx.jit.pause()`
  block ends, the JIT turns back on and the tool misses events from then on.

## Sampling profilers such as py-spy

Sampling profilers take periodic snapshots of each thread's stack by reading
the program's frames, either from another process (py-spy, Austin, pystack,
gdb `py-bt`) or from a thread inside the program (Scalene, the Datadog and
Sentry profilers, and helpers such as `faulthandler`). They do not install a
hook, so CinderX cannot detect them and the JIT keeps running. This is what you
want when measuring JIT performance.

These tools see compiled functions, with the correct name and caller, but they
cannot read everything in a JIT frame:

- **Inlined functions are missing.** When the JIT inlines a small function into
  its compiled caller, the inlined function has no frame of its own, so a tool
  that reads frames cannot see it. Its time is counted in the caller instead.
  To see these functions while keeping your code compiled, call
  `cinderx.jit.disable_hir_inliner()` before turning the JIT on. Pausing the
  JIT also brings them back, but your code then runs in the interpreter.
- **Local variables are missing.** While a function runs as compiled code,
  CinderX does not store its arguments and local variables in its frame. Tools
  that read locals from outside the function cannot see them: `py-spy dump
  --locals` leaves them out, and pystack shows them as
  `<invalid object at 0x0>`. Inside the function itself, `vars()`, `dir()`
  and `sys._getframe().f_locals` are correct.
- **Line numbers are approximate.** Line numbers reported for compiled frames
  are always inside the right function, but are often the line where the
  function is defined rather than the line that is running.

## Linux perf

`perf` samples machine code, so it needs a map from code addresses to function
names. CinderX can write one for the code it compiles:

- **`CINDERX_JIT_PERF_MAP=1` / `-X cinderx-jit-perf-map=1`**: Write the names of
  compiled functions to `/tmp/perf-<pid>.map`, which `perf report` reads
  automatically. Functions running in the interpreter show up as interpreter
  frames rather than by name.
- **`CINDERX_JIT_DUMP_DIR=/path/to/dir` / `-X cinderx-jit-dump-dir=/path/to/dir`**:
  Write a perf jitdump file to an existing directory. Record with
  `perf record -k 1` and run `perf inject --jit` to see the JIT's generated
  machine code in `perf report`.

Python's own perf support (`-X perf`, `-X perf_jit` or `PYTHONPERFSUPPORT=1`)
cannot be used at the same time as the CinderX JIT. Both need to install a
frame evaluation function, and only one can be installed, so turning the JIT on
while Python's perf support is active raises a `RuntimeError`.

The perf map has the same blind spot as other sampling profilers: functions
inlined by the JIT are counted in their caller.

## Known limitations

- **The JIT can stay off after a traced thread exits.** If a thread exits while
  it still has a profile or trace function installed, CinderX does not notice
  that the hook has gone and leaves the JIT paused for the rest of the process.
  Results are correct, but the program keeps running in the interpreter. This
  mostly affects long-running services that are profiled on demand with tools
  that hook every new thread, such as yappi or coverage.py's C tracer.
- **Some functions are not compiled after a tool detaches.** A function that
  reaches the compile threshold while the JIT is paused, or while line tracing
  is on, may stay in the interpreter after the JIT resumes.
- **Compiles in progress when a tool attaches can still finish.** If a tool
  attaches while CinderX is compiling functions in the background, those
  functions can still be installed as compiled code, and the tool then misses
  their events. Attaching after compilation has finished avoids this.
- **coverage.py reports can fail on a CinderX file.** When CinderX is imported
  after coverage.py has started, `coverage report` and the other report
  commands can fail with "No source for code" for `cinderx_getattr_init.py`.
  The measurement itself is correct; pass `--omit='*cinderx_getattr_init.py'`
  or `-i` to the report command to avoid the error.
