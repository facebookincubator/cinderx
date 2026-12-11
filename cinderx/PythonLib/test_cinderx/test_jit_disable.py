# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import dis
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from collections.abc import Generator
from pathlib import Path

from cinderx.jit import (
    disable as disable_jit,
    enable as enable_jit,
    force_compile,
    force_uncompile,
    get_compiled_function,
    is_enabled as is_jit_enabled,
    is_jit_compiled,
    jit_suppress,
    jit_unsuppress,
    lazy_compile,
    pause as pause_jit,
)
from cinderx.test_support import passUnless, skip_if_prefork, subprocess_env


@passUnless(is_jit_enabled(), "Tests functionality on the JIT")
class DisableEnableTests(unittest.TestCase):
    """
    These tests are finicky as they will disable the JIT for the entire
    process.  They must re-enable the JIT on exit otherwise things will get
    weird.
    """

    def test_is_enabled(self) -> None:
        self.assertTrue(is_jit_enabled())
        disable_jit()
        self.assertFalse(is_jit_enabled())
        enable_jit()
        self.assertTrue(is_jit_enabled())

    def test_deopts(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        disable_jit(deopt_all=True)
        self.assertFalse(is_jit_compiled(foo))

        enable_jit()
        self.assertTrue(is_jit_compiled(foo))

    def test_get_compiled_function_while_deopted(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertIsNotNone(get_compiled_function(foo))

        disable_jit(deopt_all=True)
        # The function is off its compiled entry point, so it reports no
        # compile even while one is being held for it.
        self.assertIsNone(get_compiled_function(foo))
        self.assertEqual(foo(3, 4), 7)

        enable_jit()
        self.assertIsNotNone(get_compiled_function(foo))

    def test_deopt_all_preserves_compile(self) -> None:
        """
        Disabling the JIT takes every function off its compiled code, but the
        compiled code itself has to survive the disabled window: re-enabling
        must put the same compile back rather than build it again.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            def foo(a, b):
                return a + b

            cinderx.jit.force_compile(foo)
            compiled = cinderx.jit.get_compiled_function(foo)
            assert compiled is not None
            # Nothing outside the JIT may hold the compile, or the test would
            # pass no matter what the JIT did with it.
            compiled_id = id(compiled)
            del compiled

            cinderx.jit.disable(deopt_all=True)
            assert not cinderx.jit.is_jit_compiled(foo)
            assert foo(3, 4) == 7

            cinderx.jit.enable()
            assert cinderx.jit.is_jit_compiled(foo)
            assert foo(3, 4) == 7
            assert id(cinderx.jit.get_compiled_function(foo)) == compiled_id
            print("OK")
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            # Counting the compiles is what makes this airtight: an identical
            # object address could in principle be a fresh compile that landed
            # in the freed one's memory.
            env = {**subprocess_env(), "CINDERX_JIT_DEBUG": "1"}
            proc = subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                capture_output=True,
                encoding="utf-8",
                env=env,
            )
            self.assertIn("OK", proc.stdout, proc)
            compiles = sum(
                1
                for line in proc.stderr.splitlines()
                if line.startswith("JIT:") and line.endswith("Compiling __main__:foo")
            )
            self.assertEqual(compiles, 1, proc.stderr)

    def test_code_change_while_deopted(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        def bar(a: int, b: int) -> int:
            return a * b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        disable_jit(deopt_all=True)
        self.assertFalse(is_jit_compiled(foo))

        # A function deopted by disabling the JIT is still holding the compile
        # it came off, and giving that up is what stops it going back on
        # machine code built for a code object it no longer has.
        foo.__code__ = bar.__code__
        self.assertEqual(foo(3, 4), 12)

        enable_jit()
        self.assertEqual(foo(3, 4), 12)

    def test_deopt_all_in_awaited_coroutine_that_returns(self) -> None:
        async def inner() -> int:
            disable_jit(deopt_all=True)
            return 1

        async def outer() -> int:
            return await inner()

        force_compile(inner)
        force_compile(outer)
        try:
            with self.assertRaises(StopIteration) as cm:
                outer().send(None)
            self.assertEqual(cm.exception.value, 1)
        finally:
            enable_jit()

    def test_deopt_all_in_awaited_coroutine_that_yields(self) -> None:
        @types.coroutine
        def suspend() -> Generator[str, None, None]:
            yield "suspended"

        async def inner() -> int:
            disable_jit(deopt_all=True)
            await suspend()
            return 1

        async def outer() -> int:
            return await inner()

        force_compile(inner)
        force_compile(outer)
        try:
            coro = outer()
            self.assertEqual(coro.send(None), "suspended")
            with self.assertRaises(StopIteration) as cm:
                coro.send(None)
            self.assertEqual(cm.exception.value, 1)
        finally:
            enable_jit()

    def test_suppress_and_reopt(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        disable_jit(deopt_all=True)
        self.assertFalse(is_jit_compiled(foo))

        jit_suppress(foo)
        self.assertFalse(is_jit_compiled(foo))

        enable_jit()
        self.assertFalse(is_jit_compiled(foo))

        # Code object persists across multiple runs of the test.  Need to reset the
        # suppress flag to support this being run multiple times for refleak detection.
        jit_unsuppress(foo)

    def test_disable_then_deopt(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        disable_jit()
        self.assertTrue(is_jit_compiled(foo))

        disable_jit(deopt_all=True)
        self.assertFalse(is_jit_compiled(foo))

        enable_jit()
        self.assertTrue(is_jit_compiled(foo))

    def test_deopt_all_raise_traceback(self) -> None:
        class Operand:
            def __add__(self, other: object) -> object:
                disable_jit(deopt_all=True)
                raise RuntimeError("add failed")

        def foo(a: Operand, b: object) -> object:
            result = a + b
            return result

        force_compile(foo)
        try:
            foo(Operand(), 1)
        except RuntimeError as error:
            tb = error.__traceback__
        else:
            self.fail("foo should have raised")
        finally:
            enable_jit()

        while tb is not None and tb.tb_frame.f_code is not foo.__code__:
            tb = tb.tb_next
        assert tb is not None
        faulting = [i for i in dis.get_instructions(foo) if i.offset <= tb.tb_lasti]
        self.assertEqual(faulting[-1].opname, "BINARY_OP")

    def test_already_disabled(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        disable_jit(deopt_all=True)
        self.assertFalse(is_jit_compiled(foo))

        disable_jit(deopt_all=True)
        self.assertFalse(is_jit_compiled(foo))

        enable_jit()
        self.assertTrue(is_jit_compiled(foo))

    def test_already_enabled(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        enable_jit()
        self.assertTrue(is_jit_compiled(foo))

        enable_jit()
        self.assertTrue(is_jit_compiled(foo))

        enable_jit()
        self.assertTrue(is_jit_compiled(foo))

    def test_compile_new_after_reenable(self) -> None:
        disable_jit(deopt_all=True)

        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertFalse(is_jit_compiled(foo))

        enable_jit()

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        # The compiled code for `foo` will stay compiled across test runs by default.
        # We need to evict it to support multiple runs of the test for refleak
        # detection.
        force_uncompile(foo)

    def test_pause(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        with pause_jit(deopt_all=False):
            self.assertFalse(is_jit_enabled())
            self.assertTrue(is_jit_compiled(foo))

        self.assertTrue(is_jit_enabled())
        self.assertTrue(is_jit_compiled(foo))

        with pause_jit(deopt_all=True):
            self.assertFalse(is_jit_enabled())

            self.assertFalse(is_jit_compiled(foo))
            self.assertFalse(force_compile(foo))
            self.assertFalse(lazy_compile(foo))
            self.assertFalse(is_jit_compiled(foo))

        self.assertTrue(is_jit_enabled())
        self.assertTrue(is_jit_compiled(foo))

    def test_pause_nested(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))

        with pause_jit(deopt_all=True):
            self.assertFalse(is_jit_enabled())
            self.assertFalse(is_jit_compiled(foo))

            with pause_jit(deopt_all=True):
                self.assertFalse(is_jit_enabled())
                self.assertFalse(is_jit_compiled(foo))

            self.assertFalse(is_jit_enabled())
            self.assertFalse(is_jit_compiled(foo))

        self.assertTrue(is_jit_enabled())
        self.assertTrue(is_jit_compiled(foo))

    def test_pause_between_lazy_compile(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        self.assertFalse(is_jit_compiled(foo))
        self.assertTrue(lazy_compile(foo))

        with pause_jit():
            foo(1, 2)
            self.assertFalse(is_jit_compiled(foo))

        self.assertTrue(is_jit_enabled())
        self.assertFalse(is_jit_compiled(foo))
        foo(3, 4)
        self.assertTrue(is_jit_compiled(foo))

        # The compiled code for `foo` will stay compiled across test runs by default.
        # We need to evict it to support multiple runs of the test for refleak
        # detection.
        force_uncompile(foo)

    def _run_with_background_compile_in_flight(self, body: str) -> None:
        """
        Run `body` right after a background compile of `inc` has been
        scheduled but before it is published.  The huge switch interval keeps
        the worker from taking the GIL to publish the compile until `body`
        calls wait_for_background_compiles().
        """
        prelude = textwrap.dedent("""
            import sys
            import cinderx.jit

            cinderx.jit.compile_after_n_calls(2)
            cinderx.jit.background_compile(True)

            def inc(x):
                return x + 1

            sys.setswitchinterval(1000)
            for i in range(3):
                inc(i)
            assert not cinderx.jit.is_jit_compiled(inc)
        """)
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(prelude + textwrap.dedent(body))
            # Keep handoff deterministic even when testing a free-threaded build.
            gil_args = ["-X", "gil=1"] if hasattr(sys, "_is_gil_enabled") else []
            subprocess.run(
                [sys.executable, *gil_args, str(test_file)],
                check=True,
                env=subprocess_env(),
                timeout=60,
            )

    def test_background_compile_finishing_while_disabled(self) -> None:
        self._run_with_background_compile_in_flight("""
            cinderx.jit.disable()
            cinderx.jit.wait_for_background_compiles()
            assert not cinderx.jit.is_jit_compiled(inc)
            assert inc(3) == 4

            cinderx.jit.enable()
            assert cinderx.jit.is_jit_compiled(inc)
        """)

    def test_background_compile_finishing_while_paused(self) -> None:
        self._run_with_background_compile_in_flight("""
            with cinderx.jit.pause(deopt_all=True):
                cinderx.jit.wait_for_background_compiles()
                assert not cinderx.jit.is_jit_compiled(inc)
                assert inc(3) == 4

            assert cinderx.jit.is_jit_compiled(inc)
            assert inc(4) == 5
        """)

    def test_background_compile_finishing_while_profiling(self) -> None:
        self._run_with_background_compile_in_flight("""
            calls = []

            def profile(frame, event, arg):
                if event == "call" and frame.f_code is inc.__code__:
                    calls.append(frame.f_code.co_name)

            sys.setprofile(profile)
            cinderx.jit.wait_for_background_compiles()
            assert not cinderx.jit.is_jit_compiled(inc)
            assert inc(3) == 4
            sys.setprofile(None)
            assert calls == ["inc"], calls

            assert cinderx.jit.is_jit_compiled(inc)
            assert inc(4) == 5
        """)

    def test_compile_no_config(self) -> None:
        """
        Test how code behaves when it forces compilation without any other
        configuration or options enabled.
        """

        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            def inc(x):
                return x + 1

            assert not cinderx.jit.is_jit_compiled(inc)
            cinderx.jit.force_compile(inc)
            assert cinderx.jit.is_jit_compiled(inc)
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env=subprocess_env(),
            )

    def test_auto(self) -> None:
        """
        Basic test for cinderx.jit.auto().
        """

        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            def predefined(x):
                return x + x

            cinderx.jit.auto()

            assert cinderx.jit.get_compile_after_n_calls() == 1_000
            assert cinderx.jit.get_compile_after_n_bytecodes() == 100_000

            def inc(x):
                return x + 1

            assert not cinderx.jit.is_jit_compiled(inc)
            for i in range(1000):
                inc(i)
            assert not cinderx.jit.is_jit_compiled(inc)

            inc(1001)
            assert cinderx.jit.is_jit_compiled(inc)
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )

    def test_auto_from_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            assert cinderx.jit.get_compile_after_n_calls() == 1_000
            assert cinderx.jit.get_compile_after_n_bytecodes() == 100_000
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={
                    "CINDERX_JIT_AUTO": "1",
                    "CINDERX_JIT_BACKGROUND_COMPILE": "0",
                    **subprocess_env(),
                },
            )

    def test_auto_call_threshold_from_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            assert cinderx.jit.get_compile_after_n_calls() == 2
            assert cinderx.jit.get_compile_after_n_bytecodes() is None
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={
                    "CINDERX_JIT_COMPILE_N_CALLS": "2",
                    "CINDERX_JIT_BACKGROUND_COMPILE": "0",
                    **subprocess_env(),
                },
            )

    def test_auto_disabled_from_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            assert cinderx.jit.get_compile_after_n_calls() is None
            assert cinderx.jit.get_compile_after_n_bytecodes() is None
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={
                    "CINDERX_JIT_AUTO": "0",
                    "CINDERX_JIT_BACKGROUND_COMPILE": "0",
                    **subprocess_env(),
                },
            )

    @skip_if_prefork("Prefork builds don't count interpreted bytecodes")
    def test_auto_interpreted_bytecodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            def loop():
                total = 0
                for value in range(20_000):
                    total += value
                return total

            cinderx.jit.auto()

            assert not cinderx.jit.is_jit_compiled(loop)
            assert loop() == 199_990_000
            assert cinderx.jit.count_interpreted_bytecodes(loop) >= 100_000
            assert not cinderx.jit.is_jit_compiled(loop)
            assert cinderx.jit.count_interpreted_calls(loop) == 1

            assert loop() == 199_990_000
            assert cinderx.jit.is_jit_compiled(loop)
            assert cinderx.jit.count_interpreted_calls(loop) == 1
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )

    @skip_if_prefork("Prefork builds don't count interpreted bytecodes")
    def test_interpreted_bytecodes_yield_from(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import dis
            import cinderx.jit

            cinderx.jit.compile_after_n_calls(1000)
            cinderx.jit.compile_after_n_bytecodes(1_000_000)

            def delegate():
                yield from range(10)

            jump = next(
                instruction for instruction in dis.get_instructions(delegate)
                if instruction.opname == "JUMP_BACKWARD_NO_INTERRUPT"
            )
            assert cinderx.jit.count_interpreted_bytecodes(delegate) == 0
            assert list(delegate()) == list(range(10))
            assert (
                cinderx.jit.count_interpreted_bytecodes(delegate) == jump.arg * 10
            )
            assert not cinderx.jit.is_jit_compiled(delegate)
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )

    @skip_if_prefork("Prefork builds don't count interpreted bytecodes")
    def test_interpreted_bytecodes_after_inlined_frame_exit(self) -> None:
        """
        Backward jumps in the caller must be counted against the caller after
        an inlined callee returns or yields, not against the callee.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import dis
            import cinderx.jit

            cinderx.jit.compile_after_n_calls(1000)
            cinderx.jit.compile_after_n_bytecodes(1_000_000)

            def backward_jump_arg(func):
                return next(
                    instruction.arg for instruction in dis.get_instructions(func)
                    if instruction.opname == "JUMP_BACKWARD"
                )

            class C:
                def __init__(self):
                    self.value = 1

            def init_loop():
                total = 0
                for _ in range(100):
                    total += C().value
                return total

            def gen():
                yield from range(100)

            def yield_loop():
                total = 0
                for value in gen():
                    total += 1
                return total

            for loop in (init_loop, yield_loop):
                assert loop() == 100
                expected = backward_jump_arg(loop) * 100
                actual = cinderx.jit.count_interpreted_bytecodes(loop)
                assert actual == expected, (loop.__name__, actual, expected)
                assert not cinderx.jit.is_jit_compiled(loop)

            assert cinderx.jit.count_interpreted_bytecodes(C.__init__) == 0
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )

    @skip_if_prefork("Prefork builds don't count interpreted bytecodes")
    def test_interpreted_bytecodes_after_exception_unwind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx
            import cinderx.jit

            cinderx.install_frame_evaluator()
            assert cinderx.is_frame_evaluator_installed()

            # Without compile thresholds the interpreter runs raiser() inline in
            # loop()'s eval loop, which is where the unwind happens.
            def raiser():
                raise ValueError

            def loop():
                for _ in range(10):
                    try:
                        raiser()
                    except ValueError:
                        pass

            loop()
            # The backward jumps run in loop() after raiser()'s frame unwinds.
            assert cinderx.jit.count_interpreted_bytecodes(raiser) == 0
            assert cinderx.jit.count_interpreted_bytecodes(loop) > 0
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )

    def test_auto_predefined(self) -> None:
        """
        Test that cinderx.jit.auto() works for functions that were defined
        before it was called.
        """

        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            def predefined(x):
                return x + x

            cinderx.jit.auto()

            assert not cinderx.jit.is_jit_compiled(predefined)
            for i in range(1000):
                predefined(i)
            assert not cinderx.jit.is_jit_compiled(predefined)

            predefined(1001)
            assert cinderx.jit.is_jit_compiled(predefined)
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )

    def test_compile_after_n_calls(self) -> None:
        """
        Basic test for cinderx.jit.compile_after_n_calls().
        """

        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            cinderx.jit.compile_after_n_calls(2)

            def inc(x):
                return x + 1

            assert not cinderx.jit.is_jit_compiled(inc)
            inc(1)
            inc(2)
            assert not cinderx.jit.is_jit_compiled(inc)

            inc(3)
            assert cinderx.jit.is_jit_compiled(inc)

            # Change the setting and see it takes affect.

            cinderx.jit.compile_after_n_calls(5)

            def dec(x):
                return x - 1

            assert not cinderx.jit.is_jit_compiled(dec)
            dec(1)
            dec(2)
            dec(3)
            dec(4)
            dec(5)
            assert not cinderx.jit.is_jit_compiled(dec)

            dec(6)
            assert cinderx.jit.is_jit_compiled(dec)
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )

    @skip_if_prefork("Prefork builds don't count interpreted bytecodes")
    def test_compile_after_n_bytecodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            assert cinderx.jit.get_compile_after_n_bytecodes() is None

            def predefined_loop():
                total = 0
                for value in range(10):
                    total += value
                return total

            cinderx.jit.compile_after_n_calls(1000)
            cinderx.jit.compile_after_n_bytecodes(1_000_000)

            assert not cinderx.jit.is_jit_compiled(predefined_loop)
            assert predefined_loop() == 45
            bytecodes_per_call = cinderx.jit.count_interpreted_bytecodes(
                predefined_loop
            )
            assert 0 < bytecodes_per_call < 1_000_000
            assert not cinderx.jit.is_jit_compiled(predefined_loop)

            threshold = bytecodes_per_call * 2
            cinderx.jit.compile_after_n_bytecodes(threshold)
            assert cinderx.jit.get_compile_after_n_bytecodes() == threshold

            assert predefined_loop() == 45
            assert not cinderx.jit.is_jit_compiled(predefined_loop)
            assert (
                cinderx.jit.count_interpreted_bytecodes(predefined_loop) == threshold
            )
            assert cinderx.jit.count_interpreted_calls(predefined_loop) == 2

            assert predefined_loop() == 45
            assert cinderx.jit.is_jit_compiled(predefined_loop)
            assert (
                cinderx.jit.count_interpreted_bytecodes(predefined_loop) == threshold
            )
            assert cinderx.jit.count_interpreted_calls(predefined_loop) == 2

            cinderx.jit.compile_after_n_bytecodes(1)

            def loop():
                total = 0
                for value in range(10):
                    total += value
                return total

            assert not cinderx.jit.is_jit_compiled(loop)
            assert loop() == 45
            assert not cinderx.jit.is_jit_compiled(loop)
            assert cinderx.jit.count_interpreted_calls(loop) == 1
            assert cinderx.jit.count_interpreted_bytecodes(loop) > 0

            assert loop() == 45
            assert cinderx.jit.is_jit_compiled(loop)
            assert cinderx.jit.count_interpreted_calls(loop) == 1
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )

    @skip_if_prefork("Prefork builds don't count interpreted bytecodes")
    def test_compile_after_n_bytecodes_from_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            assert cinderx.jit.get_compile_after_n_bytecodes() == 1

            def loop():
                for _ in range(10):
                    pass

            assert not cinderx.jit.is_jit_compiled(loop)
            loop()
            assert cinderx.jit.count_interpreted_bytecodes(loop) > 0
            assert not cinderx.jit.is_jit_compiled(loop)

            loop()
            assert cinderx.jit.is_jit_compiled(loop)
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={
                    "CINDERX_JIT_COMPILE_N_BYTECODES": "1",
                    "CINDERX_JIT_BACKGROUND_COMPILE": "0",
                    **subprocess_env(),
                },
            )

    def test_compile_after_n_calls_predefined(self) -> None:
        """
        Test that cinderx.jit.compile_after_n_calls() works for functions that
        were defined before it was called.
        """

        with tempfile.TemporaryDirectory() as tmp_dir:
            code = textwrap.dedent("""
            import cinderx.jit

            def predefined(x):
                return x + x

            cinderx.jit.compile_after_n_calls(2)

            assert not cinderx.jit.is_jit_compiled(predefined)
            predefined(1)
            predefined(2)
            assert not cinderx.jit.is_jit_compiled(predefined)

            predefined(3)
            assert cinderx.jit.is_jit_compiled(predefined)
            """)

            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code)

            subprocess.run(
                [sys.executable, str(test_file)],
                check=True,
                env={"CINDERX_JIT_BACKGROUND_COMPILE": "0", **subprocess_env()},
            )


if __name__ == "__main__":
    unittest.main()
