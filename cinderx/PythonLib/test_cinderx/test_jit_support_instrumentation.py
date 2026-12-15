# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import os
import subprocess
import sys
import threading
import typing
import unittest
from textwrap import dedent
from types import CodeType, FrameType, SimpleNamespace
from typing import Callable, Generator

from cinderx.jit import (
    _has_lightweight_frames,
    compile_after_n_calls,
    force_compile,
    is_jit_compiled,
    jit_suppress,
    wait_for_background_compiles,
)
from cinderx.test_support import (
    can_read_cross_thread_frames,
    get_cinderjit_xargs,
    is_oss,
    passIf,
    passUnless,
    run_in_fresh_process,
    skip_if_ft,
    skip_if_prefork,
    skip_test_if_oss,
    subprocess_env,
)

if typing.TYPE_CHECKING:
    from .test_compiler.test_static.common import StaticTestBase
elif not is_oss():
    from .test_compiler.test_static.common import StaticTestBase
else:
    StaticTestBase = unittest.TestCase

skip_unless_stack_deopt = passUnless(
    sys.version_info >= (3, 14, 5) or _has_lightweight_frames(),
    "JIT frame marker or lightweight frames needed for OSR",
)


def run_with_instrumentation(
    func: Callable[..., None],
) -> Callable[..., None]:
    return run_in_fresh_process(
        func,
        additional_env={"CINDERX_JIT_SUPPORT_INSTRUMENTATION": "1"},
    )


def dummy_callback(
    code: CodeType, offset: int, callable: object, arg: object
) -> object:
    return None


class JitMonitoringIntegrationTest(unittest.TestCase):
    """
    Test that the JIT behaves correctly in debugger/profiler workflows. These
    workflows all go through `sys.monitoring.register_callback`, so this is used
    to test the JIT's behavior.

    When a debugger/profiler attaches via `sys.monitoring.register_callback`,
    the JIT should:
    1. Stop compiling new functions
    2. Deoptimize previously compiled functions
    3. Re-optimize when all callbacks are removed
    4. Not interfere with callback invocation
    """

    @run_with_instrumentation
    def test_new_functions_not_compiled_while_callback_registered(self) -> None:
        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )

        def new_function(a: int, b: int) -> int:
            return a + b

        force_compile(new_function)

        self.assertFalse(
            is_jit_compiled(new_function),
            "New functions should not be JIT compiled while callback is registered",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    def test_jit_paused_when_callback_registered_before_cinderx_import(self) -> None:
        source = dedent("""
            import sys

            assert "_cinderx" not in sys.modules, "CinderX imported before the callback"
            sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
            sys.monitoring.register_callback(
                sys.monitoring.DEBUGGER_ID,
                sys.monitoring.events.CALL,
                lambda *args: None,
            )

            # Run the site setup skipped by -S. Native Python binaries need it
            # to make the static `_cinderx` extension importable.
            import site

            site.main()

            import cinderx
            import cinderx.jit

            assert cinderx.get_import_error() is None, repr(cinderx.get_import_error())

            def new_function(a, b):
                return a + b

            cinderx.jit.force_compile(new_function)
            assert not cinderx.jit.is_jit_compiled(new_function), "compiled while instrumented"

            sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)
            cinderx.jit.force_compile(new_function)
            assert cinderx.jit.is_jit_compiled(new_function), "not compiled after detach"
        """)
        # -S delays site.py, which would otherwise import CinderX before the
        # callback is registered.
        result = subprocess.run(
            [sys.executable, "-S", *get_cinderjit_xargs(), "-c", source],
            capture_output=True,
            encoding="utf-8",
            env={
                **os.environ,
                **subprocess_env(),
                "CINDERX_JIT_SUPPORT_INSTRUMENTATION": "1",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @run_with_instrumentation
    def test_compiled_functions_deoptimized_on_callback_registration(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )

        self.assertFalse(
            is_jit_compiled(foo),
            "Compiled function should be deoptimized when callback is registered",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_functions_reoptimized_after_callback_removed(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        self.assertFalse(is_jit_compiled(foo))

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            None,
        )

        self.assertTrue(
            is_jit_compiled(foo),
            "Function should be re-JIT compiled after callback is removed",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_functions_reoptimized_after_free_tool_id(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        self.assertFalse(is_jit_compiled(foo))

        # Free the tool directly instead of clearing the callback
        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

        self.assertTrue(
            is_jit_compiled(foo),
            "Function should be re-JIT compiled after free_tool_id is called",
        )

    @run_with_instrumentation
    def test_free_tool_id_with_multiple_tools(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.use_tool_id(sys.monitoring.PROFILER_ID, "test_profiler")

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        sys.monitoring.register_callback(
            sys.monitoring.PROFILER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        self.assertFalse(is_jit_compiled(foo))

        # Free first tool - should still be deoptimized
        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)
        self.assertFalse(
            is_jit_compiled(foo),
            "JIT should remain disabled while profiler callback is still active",
        )

        # Free second tool - now should reoptimize
        sys.monitoring.free_tool_id(sys.monitoring.PROFILER_ID)
        self.assertTrue(
            is_jit_compiled(foo),
            "JIT should re-enable after all tools are freed via free_tool_id",
        )

    @run_with_instrumentation
    def test_all_callbacks_must_be_removed_for_reoptimization(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.use_tool_id(sys.monitoring.PROFILER_ID, "test_profiler")

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        sys.monitoring.register_callback(
            sys.monitoring.PROFILER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        self.assertFalse(is_jit_compiled(foo))

        # Remove first callback - should still be deoptimized
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            None,
        )
        self.assertFalse(
            is_jit_compiled(foo),
            "Function should remain deoptimized while any callback is active",
        )

        # Remove second callback - now should reoptimize
        sys.monitoring.register_callback(
            sys.monitoring.PROFILER_ID,
            sys.monitoring.events.CALL,
            None,
        )
        self.assertTrue(
            is_jit_compiled(foo),
            "Function should be re-JIT compiled after all callbacks removed",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)
        sys.monitoring.free_tool_id(sys.monitoring.PROFILER_ID)

    @run_with_instrumentation
    def test_reregistering_same_callback_only_needs_one_removal(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        self.assertFalse(is_jit_compiled(foo))

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            None,
        )
        self.assertTrue(
            is_jit_compiled(foo),
            "Clearing tool id's callback should re-enable JIT regardless of how many times it was registered",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_removing_callback_twice_is_harmless(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.use_tool_id(sys.monitoring.PROFILER_ID, "test_profiler")

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        sys.monitoring.register_callback(
            sys.monitoring.PROFILER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )
        self.assertFalse(is_jit_compiled(foo))

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            None,
        )
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            None,
        )
        self.assertFalse(
            is_jit_compiled(foo),
            "JIT should still be disabled since the profiler callback is still registered",
        )

        sys.monitoring.register_callback(
            sys.monitoring.PROFILER_ID,
            sys.monitoring.events.CALL,
            None,
        )
        self.assertTrue(
            is_jit_compiled(foo),
            "Should re-enable JIT after all callbacks removed",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)
        sys.monitoring.free_tool_id(sys.monitoring.PROFILER_ID)

    @run_with_instrumentation
    def test_callbacks_invoked_for_deoptimized_functions(self) -> None:
        calls_seen: list[str] = []

        def call_callback(
            code: CodeType, offset: int, callable: object, arg: object
        ) -> object:
            # Guard against callables without __name__; the callback may still be
            # invoked after free_tool_id during interpreter cleanup.
            if name := getattr(callable, "__name__", None):
                calls_seen.append(name)

        def helper() -> int:
            return 42

        def traced_function() -> int:
            return helper()

        force_compile(traced_function)
        self.assertTrue(is_jit_compiled(traced_function))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.set_events(
            sys.monitoring.DEBUGGER_ID, sys.monitoring.events.CALL
        )
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            call_callback,
        )
        self.assertFalse(is_jit_compiled(traced_function))

        result = traced_function()

        self.assertEqual(result, 42)
        self.assertIn(
            "helper",
            calls_seen,
            "CALL callback should have seen the helper function call",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_function_results_correct_across_jit_state_transitions(self) -> None:
        def compute(n: int) -> int:
            result = 0
            for i in range(n):
                result += i * i
            return result

        expected = sum(i * i for i in range(100))

        # Test while JIT compiled
        force_compile(compute)
        self.assertTrue(is_jit_compiled(compute))
        self.assertEqual(compute(100), expected)

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )

        # Test while deoptimized
        self.assertFalse(is_jit_compiled(compute))
        self.assertEqual(compute(100), expected)

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            None,
        )

        # Test after re-optimization
        self.assertTrue(is_jit_compiled(compute))
        self.assertEqual(compute(100), expected)

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)


class JitSetProfileIntegrationTest(unittest.TestCase):
    """
    Test that the JIT behaves correctly when sys.setprofile is used.

    When a profiler attaches via sys.setprofile, the JIT should:
    1. Stop compiling new functions
    2. Deoptimize previously compiled functions
    3. Re-optimize when the profiler is removed
    """

    def tearDown(self) -> None:
        sys.setprofile(None)

    @run_with_instrumentation
    def test_compiled_functions_deoptimized_on_setprofile(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        calls_seen: list[str] = []

        def profile_func(frame: FrameType, event: str, arg: object) -> None:
            if event == "call" and frame.f_code.co_name == "foo":
                calls_seen.append(frame.f_code.co_name)

        sys.setprofile(profile_func)

        self.assertFalse(
            is_jit_compiled(foo),
            "Compiled function should be deoptimized when profiler is set",
        )

        foo(1, 2)
        self.assertIn("foo", calls_seen, "Profile callback should have been invoked")

    @run_with_instrumentation
    def test_functions_reoptimized_after_setprofile_cleared(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        calls_seen: list[str] = []

        def profile_func(frame: FrameType, event: str, arg: object) -> None:
            if event == "call" and frame.f_code.co_name == "foo":
                calls_seen.append(frame.f_code.co_name)

        sys.setprofile(profile_func)
        self.assertFalse(is_jit_compiled(foo))

        foo(1, 2)
        self.assertIn("foo", calls_seen, "Profile callback should have been invoked")

        sys.setprofile(None)

        self.assertTrue(
            is_jit_compiled(foo),
            "Function should be re-JIT compiled after profiler is cleared",
        )

        calls_seen.clear()
        foo(1, 2)
        self.assertEqual(
            calls_seen, [], "Profile callback should not be invoked after clearing"
        )

    @run_with_instrumentation
    def test_new_functions_not_compiled_while_profiler_active(self) -> None:
        calls_seen: list[str] = []

        def profile_func(frame: FrameType, event: str, arg: object) -> None:
            if event == "call" and frame.f_code.co_name == "new_function":
                calls_seen.append(frame.f_code.co_name)

        sys.setprofile(profile_func)

        def new_function(a: int, b: int) -> int:
            return a + b

        force_compile(new_function)

        self.assertFalse(
            is_jit_compiled(new_function),
            "New functions should not be JIT compiled while profiler is active",
        )

        new_function(1, 2)
        self.assertIn(
            "new_function", calls_seen, "Profile callback should have been invoked"
        )


class JitSetTraceIntegrationTest(unittest.TestCase):
    """
    Test that the JIT behaves correctly when sys.settrace is used.

    When a debugger attaches via sys.settrace, the JIT should:
    1. Stop compiling new functions
    2. Deoptimize previously compiled functions
    3. Re-optimize when the debugger is removed
    """

    def tearDown(self) -> None:
        sys.settrace(None)

    @passUnless(
        can_read_cross_thread_frames(),
        "Cross-thread stack walking requires process_vm_readv",
    )
    @skip_unless_stack_deopt
    @run_with_instrumentation
    def test_looping_thread_deopted_on_instrumentation(self) -> None:
        # A worker thread in a tight JIT loop should have its topmost frame
        # deopted when instrumentation activates from another thread.
        loop_line_events: list[str] = []
        thread_in_loop: threading.Event = threading.Event()
        stop_flag: threading.Event = threading.Event()

        def line_callback(code: CodeType, line: int) -> object:
            if code.co_name == "worker_loop":
                loop_line_events.append(code.co_name)
            return sys.monitoring.DISABLE

        # Use a top-level-style function that avoids closure variables in the
        # hot loop.
        def worker_loop(flag: threading.Event, started: threading.Event) -> int:
            total = 0
            while not flag.is_set():
                total += 1
                if total == 1:
                    started.set()
            x = 999  # LINE event expected here after deopt
            return total + x

        force_compile(worker_loop)
        self.assertTrue(is_jit_compiled(worker_loop))

        thread_done: threading.Event = threading.Event()
        results: list[int] = []

        def thread_target() -> None:
            result = worker_loop(stop_flag, thread_in_loop)
            results.append(result)
            thread_done.set()

        worker_thread = threading.Thread(target=thread_target)
        worker_thread.start()

        try:
            # Wait for worker to be inside the JIT-compiled loop
            self.assertTrue(
                thread_in_loop.wait(timeout=5.0),
                "Worker thread didn't enter JIT loop in time",
            )

            # Attach instrumentation from main thread while worker is looping.
            # The worker's topmost frame (worker_loop) should be patched by
            # deoptAllJitFramesOnStack and transition to interpreter mode.
            sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "loop_debugger")
            sys.monitoring.set_events(
                sys.monitoring.DEBUGGER_ID, sys.monitoring.events.LINE
            )
            sys.monitoring.register_callback(
                sys.monitoring.DEBUGGER_ID,
                sys.monitoring.events.LINE,
                line_callback,
            )

            # Signal loop to stop
            stop_flag.set()

            self.assertTrue(
                thread_done.wait(timeout=10.0),
                "Worker thread didn't complete in time",
            )

            self.assertEqual(len(results), 1)

            # worker_loop should receive LINE events after its topmost frame
            # was deopted via return-address patching at the eval breaker.
            self.assertIn(
                "worker_loop",
                loop_line_events,
                "worker_loop should receive LINE events after its topmost frame "
                "is deopted when instrumentation activates while it is looping",
            )
        finally:
            stop_flag.set()
            worker_thread.join(timeout=5.0)
            if worker_thread.is_alive():
                self.fail("Worker thread didn't terminate")
            try:
                sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)
            except ValueError:
                pass

    @run_with_instrumentation
    def test_compiled_functions_deoptimized_on_settrace(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        calls_seen: list[str] = []

        def trace_func(frame: FrameType, event: str, arg: object):
            if event == "call" and frame.f_code.co_name == "foo":
                calls_seen.append(frame.f_code.co_name)
            return trace_func

        sys.settrace(trace_func)

        self.assertFalse(
            is_jit_compiled(foo),
            "Compiled function should be deoptimized when tracer is set",
        )

        foo(1, 2)
        self.assertIn("foo", calls_seen, "Trace callback should have been invoked")

    @run_with_instrumentation
    def test_functions_reoptimized_after_settrace_cleared(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        calls_seen: list[str] = []

        def trace_func(frame: FrameType, event: str, arg: object):
            if event == "call" and frame.f_code.co_name == "foo":
                calls_seen.append(frame.f_code.co_name)
            return trace_func

        sys.settrace(trace_func)
        self.assertFalse(is_jit_compiled(foo))

        foo(1, 2)
        self.assertIn("foo", calls_seen, "Trace callback should have been invoked")

        sys.settrace(None)

        self.assertTrue(
            is_jit_compiled(foo),
            "Function should be re-JIT compiled after tracer is cleared",
        )

        calls_seen.clear()
        foo(1, 2)
        self.assertEqual(
            calls_seen, [], "Trace callback should not be invoked after clearing"
        )

    @run_with_instrumentation
    def test_new_functions_not_compiled_while_tracer_active(self) -> None:
        calls_seen: list[str] = []

        def trace_func(frame: FrameType, event: str, arg: object):
            if event == "call" and frame.f_code.co_name == "new_function":
                calls_seen.append(frame.f_code.co_name)
            return trace_func

        sys.settrace(trace_func)

        def new_function(a: int, b: int) -> int:
            return a + b

        force_compile(new_function)

        self.assertFalse(
            is_jit_compiled(new_function),
            "New functions should not be JIT compiled while tracer is active",
        )

        new_function(1, 2)
        self.assertIn(
            "new_function", calls_seen, "Trace callback should have been invoked"
        )

    @skip_if_prefork("Prefork builds don't count calls while the JIT is paused")
    @run_with_instrumentation
    def test_function_hot_while_traced_compiled_after_tracer_cleared(self) -> None:
        compile_after_n_calls(3)

        def hot(a: int) -> int:
            return a + 1

        def trace_func(frame: FrameType, event: str, arg: object):
            return trace_func

        sys.settrace(trace_func)
        for i in range(10):
            hot(i)
        self.assertFalse(is_jit_compiled(hot))
        sys.settrace(None)

        self.assertEqual(hot(1), 2)
        wait_for_background_compiles()
        self.assertTrue(
            is_jit_compiled(hot),
            "A function that got hot while traced should compile after tracing",
        )
        self.assertEqual(hot(2), 3)

    @skip_if_prefork("Prefork builds don't count calls while the JIT is paused")
    @run_with_instrumentation
    def test_function_hot_under_line_events_compiled_after_tool_freed(
        self,
    ) -> None:
        compile_after_n_calls(3)

        def hot(a: int) -> int:
            return a + 1

        lines: list[int] = []

        def line_callback(code: CodeType, line: int) -> object:
            if code is hot.__code__:
                lines.append(line)
            return None

        tool = sys.monitoring.DEBUGGER_ID
        sys.monitoring.use_tool_id(tool, "line_tool")
        sys.monitoring.register_callback(
            tool, sys.monitoring.events.LINE, line_callback
        )
        sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
        try:
            for i in range(10):
                hot(i)
        finally:
            sys.monitoring.set_events(tool, 0)
            sys.monitoring.free_tool_id(tool)
        self.assertEqual(len(lines), 10)
        self.assertFalse(is_jit_compiled(hot))

        self.assertEqual(hot(1), 2)
        wait_for_background_compiles()
        self.assertTrue(
            is_jit_compiled(hot),
            "A function that got hot under line events should compile after "
            "the tool is freed",
        )
        self.assertEqual(hot(2), 3)
        self.assertEqual(len(lines), 10)


class JitAllThreadsTracingIntegrationTest(unittest.TestCase):
    """
    Test that the JIT behaves correctly when threading.setprofile_all_threads
    or threading.settrace_all_threads is used. These go through
    sys._setprofileallthreads and sys._settraceallthreads rather than
    sys.setprofile and sys.settrace.
    """

    def tearDown(self) -> None:
        threading.setprofile_all_threads(None)
        threading.settrace_all_threads(None)

    @run_with_instrumentation
    def test_setprofile_all_threads(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        calls_seen: list[str] = []

        def profile_func(frame: FrameType, event: str, arg: object) -> None:
            if event == "call" and frame.f_code.co_name == "foo":
                calls_seen.append(frame.f_code.co_name)

        threading.setprofile_all_threads(profile_func)
        self.assertFalse(
            is_jit_compiled(foo),
            "Compiled function should be deoptimized when profiler is set",
        )

        foo(1, 2)
        self.assertEqual(calls_seen, ["foo"])

        threading.setprofile_all_threads(None)
        self.assertTrue(
            is_jit_compiled(foo),
            "Function should be re-JIT compiled after profiler is cleared",
        )

        calls_seen.clear()
        foo(1, 2)
        self.assertEqual(calls_seen, [])

    @run_with_instrumentation
    def test_settrace_all_threads(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        calls_seen: list[str] = []

        def trace_func(frame: FrameType, event: str, arg: object):
            if event == "call" and frame.f_code.co_name == "foo":
                calls_seen.append(frame.f_code.co_name)
            return trace_func

        threading.settrace_all_threads(trace_func)
        self.assertFalse(
            is_jit_compiled(foo),
            "Compiled function should be deoptimized when tracer is set",
        )

        foo(1, 2)
        self.assertEqual(calls_seen, ["foo"])

        threading.settrace_all_threads(None)
        self.assertTrue(
            is_jit_compiled(foo),
            "Function should be re-JIT compiled after tracer is cleared",
        )

        calls_seen.clear()
        foo(1, 2)
        self.assertEqual(calls_seen, [])


class JitCombinedTracingIntegrationTest(unittest.TestCase):
    """
    Test that the JIT behaves correctly when multiple instrumentation mechanisms are used.

    The JIT should only re-enable when ALL instrumentation mechanisms are cleared.
    """

    @run_with_instrumentation
    def test_profiling_and_tracing_callbacks_must_be_cleared_for_reoptimization(
        self,
    ) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        def profile_func(frame: FrameType, event: str, arg: object) -> None:
            return None

        def trace_func(frame: FrameType, event: str, arg: object):
            return trace_func

        sys.setprofile(profile_func)
        sys.settrace(trace_func)

        self.assertFalse(is_jit_compiled(foo))

        sys.setprofile(None)
        self.assertFalse(
            is_jit_compiled(foo),
            "JIT should remain disabled since trace callback is still active",
        )

        sys.settrace(None)
        self.assertTrue(
            is_jit_compiled(foo),
            "JIT should re-enable after all callbacks are cleared",
        )

    @run_with_instrumentation
    def test_monitoring_and_setprofile_combined(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "test_debugger")
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            dummy_callback,
        )

        def profile_func(frame: FrameType, event: str, arg: object) -> None:
            return None

        sys.setprofile(profile_func)

        self.assertFalse(is_jit_compiled(foo))

        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.CALL,
            None,
        )
        self.assertFalse(
            is_jit_compiled(foo),
            "JIT should remain disabled while sys.setprofile callback is active",
        )

        sys.setprofile(None)
        self.assertTrue(
            is_jit_compiled(foo),
            "JIT should re-enable after all callbacks are cleared",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)


@skip_unless_stack_deopt
@skip_if_ft("T250369696: Static Python not yet supported with free-threading")
# pyrefly: ignore [bad-argument-type]
@skip_test_if_oss("Needs the Static Python test harness")
class JitPrimitiveReturnDeoptTest(StaticTestBase):
    """
    A compiled static function returning a primitive returns the primitive to
    its native caller when it is deopted and finished by the interpreter, which
    returns a boxed object.
    """

    CODE = """
        from __static__ import box, cbool, double, int64, uint64

        def returns_int64(start) -> int64:
            start()
            return 0x4141414141

        def returns_uint64(start) -> uint64:
            start()
            return 0xFFFFFFFFFFFFFFFF

        def returns_cbool(start) -> cbool:
            start()
            return False

        def returns_double(start) -> double:
            start()
            return 2.5

        def raises(start) -> int64:
            start()
            raise ValueError("raised after the deopt")

        def calls_returns_int64(start) -> int:
            return box(returns_int64(start) + 1)
    """

    def assert_result_when_instrumentation_starts(
        self, name: str, start: Callable[[], object], expected: object
    ) -> None:
        with self.in_module(self.CODE) as mod:
            func = getattr(mod, name)
            force_compile(func)
            self.assertTrue(is_jit_compiled(func))
            try:
                result = func(start)
            finally:
                sys.settrace(None)
                sys.setprofile(None)
            self.assertEqual(result, expected)

    @run_with_instrumentation
    def test_setprofile(self) -> None:
        self.assert_result_when_instrumentation_starts(
            "returns_int64",
            lambda: sys.setprofile(lambda frame, event, arg: None),
            0x4141414141,
        )

    @passIf(
        sys.version_info >= (3, 14),
        "Static Python line tables trip a CPython 3.14 assertion under tracing",
    )
    @run_with_instrumentation
    def test_settrace(self) -> None:
        self.assert_result_when_instrumentation_starts(
            "returns_int64",
            lambda: sys.settrace(lambda frame, event, arg: None),
            0x4141414141,
        )

    @run_with_instrumentation
    def test_monitoring(self) -> None:
        def start() -> None:
            sys.monitoring.use_tool_id(sys.monitoring.PROFILER_ID, "profiler")
            sys.monitoring.register_callback(
                sys.monitoring.PROFILER_ID,
                sys.monitoring.events.PY_START,
                lambda code, offset: None,
            )
            sys.monitoring.set_events(
                sys.monitoring.PROFILER_ID, sys.monitoring.events.PY_START
            )

        try:
            self.assert_result_when_instrumentation_starts(
                "returns_int64", start, 0x4141414141
            )
        finally:
            sys.monitoring.free_tool_id(sys.monitoring.PROFILER_ID)

    @run_with_instrumentation
    def test_double(self) -> None:
        self.assert_result_when_instrumentation_starts(
            "returns_double",
            lambda: sys.setprofile(lambda frame, event, arg: None),
            2.5,
        )

    @run_with_instrumentation
    def test_uint64(self) -> None:
        self.assert_result_when_instrumentation_starts(
            "returns_uint64",
            lambda: sys.setprofile(lambda frame, event, arg: None),
            0xFFFFFFFFFFFFFFFF,
        )

    @run_with_instrumentation
    def test_cbool(self) -> None:
        self.assert_result_when_instrumentation_starts(
            "returns_cbool",
            lambda: sys.setprofile(lambda frame, event, arg: None),
            False,
        )

    @run_with_instrumentation
    def test_exception(self) -> None:
        with self.assertRaisesRegex(ValueError, "raised after the deopt"):
            self.assert_result_when_instrumentation_starts(
                "raises",
                lambda: sys.setprofile(lambda frame, event, arg: None),
                None,
            )

    @run_with_instrumentation
    def test_static_caller(self) -> None:
        # Both frames are on the stack when instrumentation starts. The callee
        # is not inlined: static calls to it go through LoadFunctionIndirect.
        with self.in_module(self.CODE) as mod:
            force_compile(mod.returns_int64)
            force_compile(mod.calls_returns_int64)
            try:
                result = mod.calls_returns_int64(
                    lambda: sys.setprofile(lambda frame, event, arg: None)
                )
            finally:
                sys.setprofile(None)
            self.assertEqual(result, 0x4141414142)

    @run_in_fresh_process
    def test_guard_failure(self) -> None:
        codestr = """
            from __static__ import box, int64

            def helper():
                return 1

            def returns_int64() -> int64:
                h = helper
                return 0x4141414141

            def calls_returns_int64() -> int:
                return box(returns_int64() + 1)
        """
        with self.in_module(codestr) as mod:
            force_compile(mod.returns_int64)
            force_compile(mod.calls_returns_int64)
            self.assertTrue(is_jit_compiled(mod.returns_int64))
            self.assertEqual(mod.calls_returns_int64(), 0x4141414142)
            # Fails the guard on the global in returns_int64.
            mod.__dict__["helper"] = lambda: 2
            self.assertEqual(mod.calls_returns_int64(), 0x4141414142)

    @run_in_fresh_process
    def test_static_caller_of_double_after_guard_failure(self) -> None:
        # The compiled caller reads the double and its success flag from the
        # callee's double return registers.
        codestr = """
            from __static__ import box, double

            def helper():
                return 1

            def returns_double(fail: bool) -> double:
                h = helper
                if fail:
                    raise ValueError("raised after the deopt")
                return 2.5

            def calls_returns_double(fail: bool) -> float:
                return box(returns_double(fail) + 1.0)
        """
        with self.in_module(codestr) as mod:
            force_compile(mod.returns_double)
            force_compile(mod.calls_returns_double)
            self.assertTrue(is_jit_compiled(mod.calls_returns_double))
            self.assertEqual(mod.calls_returns_double(False), 3.5)
            # Fails the guard on the global in returns_double.
            mod.__dict__["helper"] = lambda: 2
            self.assertEqual(mod.calls_returns_double(False), 3.5)
            with self.assertRaisesRegex(ValueError, "raised after the deopt"):
                mod.calls_returns_double(True)

    @run_in_fresh_process
    def test_module_global_rebound(self) -> None:
        # Rebinding a module global, as a test mocking a module does, fails
        # the guard on it in the compiled function.
        codestr = """
            from __static__ import int64
            import math

            def floor_of_2_5() -> int64:
                return int64(math.floor(2.5))
        """
        with self.in_module(codestr) as mod:
            force_compile(mod.floor_of_2_5)
            self.assertEqual(mod.floor_of_2_5(), 2)
            mod.__dict__["math"] = SimpleNamespace(floor=lambda x: 7)
            self.assertEqual(mod.floor_of_2_5(), 7)

    @run_with_instrumentation
    def test_nested_frames(self) -> None:
        # Three compiled frames returning primitives are on the stack when
        # instrumentation starts, so each is deopted at its call.
        codestr = """
            from __static__ import int64

            def inner(start) -> int64:
                start()
                return 40

            def middle(start) -> int64:
                return inner(start) + 1

            def outer(start) -> int64:
                return middle(start) + 1
        """
        with self.in_module(codestr) as mod:
            for func in (mod.inner, mod.middle, mod.outer):
                force_compile(func)
            try:
                result = mod.outer(
                    lambda: sys.setprofile(lambda frame, event, arg: None)
                )
            finally:
                sys.setprofile(None)
            self.assertEqual(result, 42)

    # (return type, parameter type, argument, result after the deopt, result
    # before it)
    KIND_CASES = [
        ("int8", "int8", -5, -5, -4),
        ("int16", "int16", -300, -300, -299),
        ("int32", "int32", -70000, -70000, -69999),
        ("int64", "int64", -(2**40), -(2**40), -(2**40) + 1),
        ("int64", "int64", 0, 0, 1),
        ("uint8", "uint8", 200, 200, 201),
        ("uint16", "uint16", 60000, 60000, 60001),
        ("uint32", "uint32", 2**31 + 5, 2**31 + 5, 2**31 + 6),
        ("uint64", "uint64", 2**63 + 5, 2**63 + 5, 2**63 + 6),
        ("cbool", "int64", 5, True, False),
        ("cbool", "int64", 0, False, True),
        ("double", "double", 2.5, 2.5, 3.5),
        ("double", "double", 0.0, 0.0, 1.0),
    ]
    DEOPTS = ("via_global", "via_handler", "raises")

    def kind_module(self) -> str:
        code = (
            "from __static__ import box, cbool, double, int8, int16, int32, "
            "int64, uint8, uint16, uint32, uint64\n"
            "G = 1\n"
            "def boom() -> None:\n"
            "    if G is None:\n"
            "        raise ValueError()\n"
        )
        for t, p in sorted({(case[0], case[1]) for case in self.KIND_CASES}):
            before = "n <= 0" if t == "cbool" else "n + 1"
            after = "n > 0" if t == "cbool" else "n"
            code += (
                # Deopts at the load of G once G is rebound.
                f"def via_global_{t}(n: {p}) -> {t}:\n"
                f"    if G is None:\n"
                f"        return {after}\n"
                f"    return {before}\n"
                # Deopts to run the exception handler.
                f"def via_handler_{t}(n: {p}) -> {t}:\n"
                f"    try:\n"
                f"        boom()\n"
                f"    except ValueError:\n"
                f"        return {after}\n"
                f"    return {before}\n"
                # Deopts, then raises in the interpreter.
                f"def raises_{t}(n: {p}) -> {t}:\n"
                f"    if G is None:\n"
                f"        raise ValueError('raised after the deopt')\n"
                f"    return {before}\n"
            )
            for deopt in self.DEOPTS:
                for caller in ("call", "ccall"):
                    code += (
                        f"def {caller}_{deopt}_{t}(n: {p}) -> object:\n"
                        f"    return box({deopt}_{t}(n))\n"
                    )
        return code

    def compile_kind_module(self, mod: typing.Any) -> None:
        for t, *_ in self.KIND_CASES:
            for deopt in self.DEOPTS:
                self.assertTrue(force_compile(getattr(mod, f"{deopt}_{t}")))
                jit_suppress(getattr(mod, f"call_{deopt}_{t}"))
                self.assertTrue(force_compile(getattr(mod, f"ccall_{deopt}_{t}")))

    def kind_callers(
        self, mod: typing.Any, deopt: str, t: str
    ) -> dict[str, Callable[[object], object]]:
        return {
            "interpreted static": getattr(mod, f"call_{deopt}_{t}"),
            "compiled static": getattr(mod, f"ccall_{deopt}_{t}"),
            "generic": getattr(mod, f"{deopt}_{t}"),
        }

    @run_in_fresh_process
    def test_every_kind_and_caller(self) -> None:
        # Narrow kinds need sign and zero extension; zero results catch an
        # error flag derived from the value.
        with self.in_module(self.kind_module()) as mod:
            self.compile_kind_module(mod)
            wrong = []
            for when in ("before", "after"):
                if when == "after":
                    mod.__dict__["G"] = None
                for t, _p, arg, after, before in self.KIND_CASES:
                    expected = after if when == "after" else before
                    for deopt in ("via_global", "via_handler"):
                        for name, call in self.kind_callers(mod, deopt, t).items():
                            got = call(arg)
                            if got != expected or type(got) is not type(expected):
                                wrong.append((when, deopt, t, arg, name, got))
            self.assertEqual(wrong, [])

    @run_in_fresh_process
    def test_every_kind_and_caller_raising_after_the_deopt(self) -> None:
        with self.in_module(self.kind_module()) as mod:
            self.compile_kind_module(mod)
            mod.__dict__["G"] = None
            results = []
            for t, _p, arg, *_ in self.KIND_CASES:
                for name, call in self.kind_callers(mod, "raises", t).items():
                    try:
                        results.append((t, name, call(arg)))
                    except ValueError as e:
                        results.append((t, name, str(e)))
            self.assertEqual(
                results,
                [
                    (t, name, "raised after the deopt")
                    for t, *_ in self.KIND_CASES
                    for name in ("interpreted static", "compiled static", "generic")
                ],
            )

    @run_in_fresh_process
    def test_deopt_releases_the_boxed_result(self) -> None:
        import tracemalloc

        with self.in_module(self.kind_module()) as mod:
            self.compile_kind_module(mod)
            mod.__dict__["G"] = None
            grown = {}
            for t, arg in (("int64", 2**40), ("double", 2.5)):
                call = getattr(mod, f"ccall_via_global_{t}")
                call(arg)
                tracemalloc.start()
                try:
                    before = tracemalloc.get_traced_memory()[0]
                    for _ in range(2000):
                        call(arg)
                    grown[t] = tracemalloc.get_traced_memory()[0] - before
                finally:
                    tracemalloc.stop()
            # 2,000 leaked ints or floats take at least 48,000 bytes.
            self.assertEqual(
                {t: n < 16000 for t, n in grown.items()},
                {"int64": True, "double": True},
                grown,
            )


@skip_unless_stack_deopt
class JitStackFrameDeoptTest(unittest.TestCase):
    """
    Test that JIT frames on the stack are deopted when instrumentation attaches.

    When instrumentation activates mid-execution, the JIT deopts frames currently
    on the stack so they transition to interpreter mode and receive monitoring
    events (LINE, PY_RETURN, etc.). This covers on-stack frames reached via
    return-address patching (deoptAllJitFramesOnStack), suspended generators
    deopted via function-object deopt, and cross-thread frame patching.
    """

    @run_with_instrumentation
    def test_grandparent_frame_receives_line_events_after_parent_returns(self) -> None:
        # The grandparent frame should receive LINE events after the parent
        # (which called register_callback) returns through deopt trampoline
        line_events: list[tuple[str, int]] = []

        def line_callback(code: CodeType, line: int) -> object:
            line_events.append((code.co_name, line))
            return sys.monitoring.DISABLE

        def register_monitoring() -> int:
            sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "line_debugger")
            sys.monitoring.set_events(
                sys.monitoring.DEBUGGER_ID, sys.monitoring.events.LINE
            )
            sys.monitoring.register_callback(
                sys.monitoring.DEBUGGER_ID,
                sys.monitoring.events.LINE,
                line_callback,
            )
            return 1

        def parent() -> int:
            # This frame's return address is patched; when register_monitoring
            # returns, parent transitions to interpreter mode
            a = register_monitoring()
            b = 10  # LINE event should fire here (interpreter mode)
            return a + b

        def grandparent() -> int:
            # This frame's return address is also patched; when parent returns,
            # grandparent transitions to interpreter mode
            x = 100
            y = parent()
            z = 200  # LINE event should fire here (interpreter mode)
            w = 300  # LINE event should fire here too
            return x + y + z + w

        force_compile(register_monitoring)
        force_compile(parent)
        force_compile(grandparent)
        self.assertTrue(is_jit_compiled(register_monitoring))
        self.assertTrue(is_jit_compiled(grandparent))
        self.assertTrue(is_jit_compiled(parent))

        result = grandparent()

        self.assertEqual(result, 611)

        self.assertIn(
            "register_monitoring",
            [name for name, _ in line_events],
            "The frame activating monitoring should receive LINE events after registration",
        )

        # Both parent and grandparent should receive LINE events after deopt.
        # parent is the direct caller of register_monitoring — its return
        # address is patched, so it deopts when register_monitoring returns.
        # grandparent is patched similarly for the call to parent.
        parent_lines = [name for name, _ in line_events if name == "parent"]
        self.assertGreater(
            len(parent_lines),
            0,
            "LINE events should fire for parent after register_monitoring returns "
            "through deopt trampoline, proving parent transitioned to interpreter",
        )

        grandparent_lines = [name for name, _ in line_events if name == "grandparent"]
        self.assertGreater(
            len(grandparent_lines),
            0,
            "LINE events should fire for grandparent after parent returns through "
            "deopt trampoline, proving grandparent transitioned to interpreter",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_deeply_nested_stack_grandparent_receives_events(self) -> None:
        # With deeply nested calls, grandparent frames should receive LINE events
        line_events: list[str] = []

        def line_callback(code: CodeType, line: int) -> object:
            if code.co_name in ("depth_1", "depth_2", "depth_3"):
                line_events.append(code.co_name)
            return sys.monitoring.DISABLE

        def register_monitoring() -> int:
            sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "deep_debugger")
            sys.monitoring.set_events(
                sys.monitoring.DEBUGGER_ID, sys.monitoring.events.LINE
            )
            sys.monitoring.register_callback(
                sys.monitoring.DEBUGGER_ID,
                sys.monitoring.events.LINE,
                line_callback,
            )
            return 1

        def depth_3() -> int:
            # Suspended at call to register_monitoring — deopts when it returns
            x = register_monitoring()
            y = 3  # LINE event fires here (interpreter mode after deopt)
            return x + y

        def depth_2() -> int:
            # Grandparent of register_monitoring - should get LINE events
            a = depth_3()
            b = 20  # LINE event expected here
            return a + b

        def depth_1() -> int:
            # Great-grandparent - should also get LINE events
            c = depth_2()
            d = 100  # LINE event expected here
            return c + d

        # register_monitoring is deliberately NOT force_compiled — it runs as
        # an interpreter frame. This doesn't affect the deopt behavior: depth_3's
        # callsite_deopt_exits_ entry for the call to register_monitoring is
        # determined by depth_3's codegen, not the callee's compile status.
        force_compile(depth_1)
        force_compile(depth_2)
        force_compile(depth_3)

        result = depth_1()

        self.assertEqual(result, 124)

        # All frames in the chain should receive LINE events after deopt.
        self.assertIn(
            "depth_3",
            line_events,
            "depth_3 should receive LINE events (direct caller, deopted)",
        )
        self.assertIn(
            "depth_2",
            line_events,
            "depth_2 should receive LINE events (grandparent, deopted "
            "via multi-frame chaining)",
        )
        self.assertIn(
            "depth_1",
            line_events,
            "depth_1 should receive LINE events (great-grandparent, deopted "
            "via multi-frame chaining)",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_return_event_fires_for_parent_frame(self) -> None:
        # PY_RETURN event should fire when the parent frame returns through deopt
        return_events: list[str] = []

        def py_return_callback(code: CodeType, offset: int, retval: object) -> object:
            return_events.append(code.co_name)
            return None

        def register_return_monitoring() -> int:
            sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "return_debugger")
            sys.monitoring.set_events(
                sys.monitoring.DEBUGGER_ID, sys.monitoring.events.PY_RETURN
            )
            sys.monitoring.register_callback(
                sys.monitoring.DEBUGGER_ID,
                sys.monitoring.events.PY_RETURN,
                py_return_callback,
            )
            return 1

        def parent() -> int:
            x = register_return_monitoring()
            return x + 42

        def grandparent() -> int:
            return parent() + 100

        force_compile(register_return_monitoring)
        force_compile(parent)
        force_compile(grandparent)
        self.assertTrue(is_jit_compiled(register_return_monitoring))

        result = grandparent()

        self.assertEqual(result, 143)

        self.assertIn(
            "register_return_monitoring",
            return_events,
            "The frame activating monitoring should receive PY_RETURN after registration",
        )

        # Both parent and grandparent should trigger PY_RETURN when they
        # return through the deopt trampoline via multi-frame chaining.
        self.assertIn(
            "parent",
            return_events,
            "PY_RETURN should fire for parent when it returns through deopt",
        )
        self.assertIn(
            "grandparent",
            return_events,
            "PY_RETURN should fire for grandparent when it returns",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_suspended_generator_deopted_on_instrumentation_attach(self) -> None:
        # Suspended generators should be deopted when instrumentation attaches
        line_events: list[str] = []

        def line_callback(code: CodeType, line: int) -> object:
            if code.co_name == "my_generator":
                line_events.append(code.co_name)
            return sys.monitoring.DISABLE

        def my_generator() -> Generator[int, None, None]:
            yield 1
            yield 2  # LINE event should fire here after deopt
            yield 3

        force_compile(my_generator)
        self.assertTrue(is_jit_compiled(my_generator))

        gen = my_generator()
        first_value = next(gen)
        self.assertEqual(first_value, 1)

        # Generator is now suspended - attach instrumentation
        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "gen_debugger")
        sys.monitoring.set_events(
            sys.monitoring.DEBUGGER_ID, sys.monitoring.events.LINE
        )
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.LINE,
            line_callback,
        )

        self.assertFalse(
            is_jit_compiled(my_generator),
            "Generator function should be deoptimized after instrumentation attached",
        )

        # Resume generator - LINE events should fire proving generator was deopted
        second_value = next(gen)
        third_value = next(gen)
        self.assertEqual(second_value, 2)
        self.assertEqual(third_value, 3)

        self.assertIn(
            "my_generator",
            line_events,
            "LINE events should fire for resumed generator, proving it was deopted",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_multiple_suspended_generators_all_deopted(self) -> None:
        # Multiple suspended generators should all be deopted
        line_events: list[str] = []

        def line_callback(code: CodeType, line: int) -> object:
            line_events.append(code.co_name)
            return sys.monitoring.DISABLE

        def gen_a() -> Generator[str, None, None]:
            yield "a1"
            yield "a2"  # LINE event proves gen_a deopted

        def gen_b() -> Generator[str, None, None]:
            yield "b1"
            yield "b2"  # LINE event proves gen_b deopted

        force_compile(gen_a)
        force_compile(gen_b)
        self.assertTrue(is_jit_compiled(gen_a))
        self.assertTrue(is_jit_compiled(gen_b))

        # Create and partially consume generators
        iter_a = gen_a()
        iter_b = gen_b()
        self.assertEqual(next(iter_a), "a1")
        self.assertEqual(next(iter_b), "b1")

        # Attach instrumentation while both generators are suspended
        sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "multi_gen_debugger")
        sys.monitoring.set_events(
            sys.monitoring.DEBUGGER_ID, sys.monitoring.events.LINE
        )
        sys.monitoring.register_callback(
            sys.monitoring.DEBUGGER_ID,
            sys.monitoring.events.LINE,
            line_callback,
        )

        self.assertFalse(is_jit_compiled(gen_a))
        self.assertFalse(is_jit_compiled(gen_b))

        # Resume both generators
        self.assertEqual(next(iter_a), "a2")
        self.assertEqual(next(iter_b), "b2")

        self.assertIn("gen_a", line_events, "gen_a should receive LINE events")
        self.assertIn("gen_b", line_events, "gen_b should receive LINE events")

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @run_with_instrumentation
    def test_compound_expression_frame_deopted(self) -> None:
        """
        Test that frames with compound expressions (non-empty operand stack)
        are correctly deopted when instrumentation activates.

        In foo() + bar(), foo()'s result is on the operand stack when bar()
        is called. The post-call guard's DeoptMetadata does not include bar()'s
        return value as a stack entry (it captures the error-case state).
        Deopt handling pushes RAX (bar()'s return value) onto the operand
        stack after reifyStack reconstructs the pre-call values (foo()'s result)
        from stable locations (callee-saved regs / spill slots).
        """
        line_events: list[tuple[str, int]] = []

        def line_callback(code: CodeType, line: int) -> object:
            line_events.append((code.co_name, line))
            return sys.monitoring.DISABLE

        def register_monitoring() -> int:
            sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "compound_debugger")
            sys.monitoring.set_events(
                sys.monitoring.DEBUGGER_ID, sys.monitoring.events.LINE
            )
            sys.monitoring.register_callback(
                sys.monitoring.DEBUGGER_ID,
                sys.monitoring.events.LINE,
                line_callback,
            )
            return 1

        def helper_a() -> int:
            return 100

        def helper_b() -> int:
            a = register_monitoring()
            return a + 50

        def parent_compound() -> int:
            # Compound expression: helper_a()'s result is on the operand stack
            # when helper_b() is called. This frame's return address is patched
            # by deoptAllJitFramesOnStack, so it transitions to interpreter mode
            # when helper_b() returns.
            result = helper_a() + helper_b()
            x = 999  # LINE event should fire here (interpreter mode)
            return result + x

        force_compile(register_monitoring)
        force_compile(helper_a)
        force_compile(helper_b)
        force_compile(parent_compound)

        self.assertTrue(is_jit_compiled(parent_compound))

        result = parent_compound()

        self.assertEqual(result, 1150)

        parent_lines = [name for name, _ in line_events if name == "parent_compound"]
        self.assertGreater(
            len(parent_lines),
            0,
            "parent_compound should receive LINE events after helper_b() "
            "returns through deopt trampoline, proving the compound expression "
            "frame was correctly deopted.",
        )

        sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)

    @passUnless(
        can_read_cross_thread_frames(),
        "Cross-thread stack walking requires process_vm_readv",
    )
    @run_with_instrumentation
    def test_multithread_grandparent_frame_deopted(self) -> None:
        # Worker thread's grandparent frame should receive LINE events
        worker_line_events: list[str] = []
        thread_started: threading.Event = threading.Event()
        thread_continue: threading.Event = threading.Event()
        thread_done: threading.Event = threading.Event()

        def line_callback(code: CodeType, line: int) -> object:
            if code.co_name == "worker_grandparent":
                worker_line_events.append(code.co_name)
            return sys.monitoring.DISABLE

        def worker_parent() -> int:
            # This frame is suspended at wait() when instrumentation attaches.
            # Its return address is patched, so it deopts when wait() returns.
            thread_started.set()
            thread_continue.wait(timeout=5.0)
            return 10

        def worker_grandparent() -> int:
            # This frame's return address is also patched; when worker_parent
            # returns through the deopt trampoline, worker_grandparent
            # transitions to interpreter mode.
            x = worker_parent()
            y = 20  # LINE event expected here (interpreter mode)
            z = 30  # LINE event expected here (interpreter mode)
            return x + y + z

        force_compile(worker_grandparent)
        force_compile(worker_parent)
        self.assertTrue(is_jit_compiled(worker_grandparent))
        self.assertTrue(is_jit_compiled(worker_parent))

        results: list[int] = []

        def thread_target() -> None:
            result = worker_grandparent()
            results.append(result)
            thread_done.set()

        worker_thread = threading.Thread(target=thread_target)
        worker_thread.start()

        try:
            # Wait for worker to start and pause inside worker_parent
            self.assertTrue(
                thread_started.wait(timeout=5.0), "Worker thread didn't start in time"
            )

            # Attach instrumentation from main thread while worker is paused.
            # Both worker_parent and worker_grandparent have their return
            # addresses patched and will deopt when their callees return.
            sys.monitoring.use_tool_id(sys.monitoring.DEBUGGER_ID, "thread_debugger")
            sys.monitoring.set_events(
                sys.monitoring.DEBUGGER_ID, sys.monitoring.events.LINE
            )
            sys.monitoring.register_callback(
                sys.monitoring.DEBUGGER_ID,
                sys.monitoring.events.LINE,
                line_callback,
            )

            # Signal worker to continue
            thread_continue.set()

            self.assertTrue(
                thread_done.wait(timeout=10.0), "Worker thread didn't complete in time"
            )

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0], 60)

            # Verify worker_grandparent received LINE events after
            # worker_parent returned through deopt trampoline via
            # multi-frame deopt chaining.
            self.assertGreater(
                len(worker_line_events),
                0,
                "worker_grandparent should receive LINE events after worker_parent "
                "returns through deopt trampoline",
            )
        finally:
            # Ensure thread isn't stuck waiting
            thread_continue.set()
            worker_thread.join(timeout=5.0)
            if worker_thread.is_alive():
                self.fail("Worker thread didn't terminate")
            try:
                sys.monitoring.free_tool_id(sys.monitoring.DEBUGGER_ID)
            except ValueError:
                pass

    @run_with_instrumentation
    def test_settrace_does_not_trace_frames_already_running(self) -> None:
        # Like CPython, sys.settrace only traces frames that start after it is
        # called: frames already on the stack get no events unless their
        # f_trace is set explicitly. bdb.Bdb.run relies on this so that pdb's
        # first stop is in the code being debugged.
        events: list[tuple[str, str]] = []

        def trace_func(frame: FrameType, event: str, arg: object):
            events.append((frame.f_code.co_name, event))
            return trace_func

        def callee() -> int:
            q = 1
            return q

        def activate_tracing() -> int:
            sys.settrace(trace_func)
            return 1

        def parent() -> int:
            a = activate_tracing()
            b = callee()
            return a + b

        def grandparent() -> int:
            y = parent()
            z = 200
            return y + z

        force_compile(activate_tracing)
        force_compile(parent)
        force_compile(grandparent)
        self.assertTrue(is_jit_compiled(activate_tracing))
        self.assertTrue(is_jit_compiled(parent))
        self.assertTrue(is_jit_compiled(grandparent))

        try:
            result = grandparent()
        finally:
            sys.settrace(None)

        self.assertEqual(result, 202)
        self.assertEqual(
            events,
            [
                ("callee", "call"),
                ("callee", "line"),
                ("callee", "line"),
                ("callee", "return"),
            ],
        )

    @run_with_instrumentation
    def test_settrace_grandparent_receives_line_events(self) -> None:
        # Frames that were on the stack when tracing started receive LINE
        # events once their f_trace is set, as bdb.Bdb.set_trace does.
        line_events: list[tuple[str, str]] = []

        def trace_func(frame: FrameType, event: str, arg: object):
            if (
                frame.f_code.co_name in ("activate_tracing", "grandparent")
                and event == "line"
            ):
                line_events.append((frame.f_code.co_name, event))
            return trace_func

        def activate_tracing() -> int:
            frame = sys._getframe()
            while frame is not None:
                frame.f_trace = trace_func
                frame = frame.f_back
            sys.settrace(trace_func)
            return 1

        def parent() -> int:
            # This frame's return address is patched; when activate_tracing
            # returns, parent transitions to interpreter mode
            a = activate_tracing()
            b = 10  # LINE event should fire here (interpreter mode)
            return a + b

        def grandparent() -> int:
            # This frame's return address is also patched; when parent returns,
            # grandparent transitions to interpreter mode
            x = 100
            y = parent()
            z = 200  # LINE event expected here
            return x + y + z

        force_compile(activate_tracing)
        force_compile(parent)
        force_compile(grandparent)
        self.assertTrue(is_jit_compiled(activate_tracing))
        self.assertTrue(is_jit_compiled(grandparent))
        self.assertTrue(is_jit_compiled(parent))

        try:
            result = grandparent()
        finally:
            sys.settrace(None)

        self.assertEqual(result, 311)

        self.assertIn(
            ("activate_tracing", "line"),
            line_events,
            "The frame activating tracing should receive LINE events after settrace",
        )

        # Grandparent should receive LINE events after parent returns
        # through the deopt trampoline via multi-frame deopt chaining.
        grandparent_line_events = [e for e in line_events if e[0] == "grandparent"]
        self.assertGreater(
            len(grandparent_line_events),
            0,
            "settrace should cause LINE events to fire for grandparent after "
            "parent returns through deopt trampoline",
        )
