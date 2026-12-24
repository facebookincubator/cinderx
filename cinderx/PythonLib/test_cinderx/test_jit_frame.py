# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-unsafe

import asyncio
import gc
import subprocess
import sys
import textwrap
import threading
import traceback
import tracemalloc
import unittest
import weakref
from collections.abc import Callable, Iterator

import cinderx.jit
import cinderx.test_support as cinder_support
from cinderx.jit import (
    _has_lightweight_frames,
    force_compile,
    is_jit_compiled,
    jit_suppress,
)
from cinderx.test_support import ENCODING, run_in_fresh_process, subprocess_env

skip_unless_stack_deopt = cinder_support.passUnless(
    sys.version_info >= (3, 14, 5) or _has_lightweight_frames(),
    "JIT frame marker or lightweight frames needed for OSR",
)


def firstlineno(func):
    return func.__code__.co_firstlineno


def _outer(inner):
    return inner()


class GetFrameInFinalizer:
    def __del__(self):
        sys._getframe()


def _create_getframe_cycle():
    a = {"fg": GetFrameInFinalizer()}
    b = {"a": a}
    a["b"] = b
    return a


@cinder_support.failUnlessJITCompiled
def _collect_getframe_cycle():
    cycle = _create_getframe_cycle()
    del cycle
    gc.collect()
    return sys._getframe()


@cinder_support.failUnlessJITCompiled
def _call_collect_getframe_cycle():
    return _collect_getframe_cycle()


@cinder_support.failUnlessJITCompiled
def _code_refcount_in_jit_frame():
    return sys.getrefcount(_code_refcount_in_jit_frame.__code__)


@jit_suppress
def _code_refcount_in_interpreter_frame():
    return sys.getrefcount(_code_refcount_in_interpreter_frame.__code__)


def _code_refcount_in_inlinee():
    return sys.getrefcount(_code_refcount_in_inlinee.__code__)


@cinder_support.failUnlessJITCompiled
def _call_code_refcount_in_inlinee():
    return _code_refcount_in_inlinee()


@cinder_support.failUnlessJITCompiled
def _getframe_in_jit_frame():
    return sys._getframe()


@jit_suppress
def _getframe_in_interpreter_frame():
    return sys._getframe()


def _getframe_in_inlinee():
    return sys._getframe()


@cinder_support.failUnlessJITCompiled
def _call_getframe_in_inlinee():
    return _getframe_in_inlinee()


def _make_closure_in_jit_frame():
    @cinder_support.failUnlessJITCompiled
    def closure():
        return sys.getrefcount(closure.__code__)

    return closure


def _make_closure_in_interpreter_frame():
    @jit_suppress
    def closure():
        return sys.getrefcount(closure.__code__)

    return closure


class TestException(Exception):
    # Tells pytest that this isn't a test case.
    __test__: bool = False


class GetFrameLineNumberTests(unittest.TestCase):
    def assert_code_and_lineno(self, frame, func, line_offset):
        self.assertEqual(frame.f_code, func.__code__)
        self.assertEqual(frame.f_lineno, firstlineno(func) + line_offset)

    def test_line_numbers(self) -> None:
        """Verify that line numbers are correct"""

        @cinder_support.failUnlessJITCompiled
        def g():
            return sys._getframe()

        self.assert_code_and_lineno(g(), g, 2)

    def test_line_numbers_for_running_generators(self) -> None:
        """Verify that line numbers are correct for running generator functions"""

        @cinder_support.failUnlessJITCompiled
        def g(x, y):
            yield sys._getframe()
            z = x + y
            yield sys._getframe()
            yield z

        gen = g(1, 2)
        frame = next(gen)
        self.assert_code_and_lineno(frame, g, 2)
        frame = next(gen)
        self.assert_code_and_lineno(frame, g, 4)
        self.assertEqual(next(gen), 3)

    def test_line_numbers_during_gen_throw(self) -> None:
        """Verify that line numbers are correct for suspended generator functions when
        an exception is thrown into them.
        """

        @cinder_support.failUnlessJITCompiled
        def f1(g):
            yield from g

        @cinder_support.failUnlessJITCompiled
        def f2(g):
            yield from g

        gen1, gen2 = None, None
        gen1_frame, gen2_frame = None, None

        @cinder_support.failUnlessJITCompiled
        def f3():
            nonlocal gen1_frame, gen2_frame
            try:
                yield "hello"
            except TestException:
                gen1_frame = gen1.gi_frame
                gen2_frame = gen2.gi_frame
                raise

        gen3 = f3()
        gen2 = f2(gen3)
        gen1 = f1(gen2)
        gen1.send(None)
        with self.assertRaises(TestException):
            gen1.throw(TestException())
        self.assert_code_and_lineno(gen1_frame, f1, 2)
        self.assert_code_and_lineno(gen2_frame, f2, 2)

    def test_line_numbers_consecutive_calls(self) -> None:
        """Verify line numbers are correct across consecutive calls on different
        lines. This exercises the UpdatePrevInstr dead store elimination: the
        JIT eliminates redundant prev_instr stores between consecutive calls,
        but each call must still see the correct line number."""
        stacks = []

        def capture():
            stacks.append(traceback.extract_stack())

        @cinder_support.failUnlessJITCompiled
        def f():
            capture()
            capture()
            capture()
            capture()

        f()
        self.assertEqual(len(stacks), 4)
        base = firstlineno(f)
        for i, stack in enumerate(stacks):
            self.assertEqual(stack[-2].lineno, base + 2 + i)

    def test_line_number_seen_by_tracemalloc(self) -> None:
        """tracemalloc reads the frame's current instruction when it records an
        allocation, so the line must be up to date even before an allocating
        instruction that cannot run arbitrary code."""

        @cinder_support.failUnlessJITCompiled
        def f():
            n = 100_000
            return b"x" * n

        if cinderx.jit._get_frame_mode(f) == "lazy_root":
            self.skipTest("tracemalloc doesn't see functions without a root frame")
        tracemalloc.start(1)
        try:
            data = f()
            tb = tracemalloc.get_object_traceback(data)
        finally:
            tracemalloc.stop()
        self.assertIsNotNone(tb)
        self.assertEqual(tb[0].lineno, firstlineno(f) + 3)

    @cinder_support.skip_if_ft_not_linux(
        "Releasing a local does not run the finalizer inside `double` under "
        "free-threading on macOS or Windows, so its frame is gone by the time "
        "__del__ runs and stack[-2] is some other frame"
    )
    def test_line_numbers_from_finalizers(self) -> None:
        """Make sure we can get accurate line numbers from finalizers"""
        stack = []

        class StackGetter:
            def __del__(self):
                nonlocal stack
                stack = traceback.extract_stack()

        @cinder_support.failUnlessJITCompiled
        def double(x):
            ret = x
            tmp = StackGetter()
            del tmp
            ret += x
            return ret

        res = double(5)
        self.assertEqual(res, 10)
        self.assertEqual(stack[-1].lineno, firstlineno(StackGetter.__del__) + 2)
        self.assertEqual(stack[-2].lineno, firstlineno(double) + 4)

    def test_line_numbers_after_jit_disabled(self):
        def f():
            frame = sys._getframe(0)
            return f"{frame.f_code.co_name}:{frame.f_lineno}"

        # Depending on which JIT mode is being used, f might not have been
        # compiled on the first call, but it will be after `force_compile`.
        force_compile(f)
        self.assertTrue(is_jit_compiled(f))
        compiled_out = f()

        with cinderx.jit.pause(deopt_all=True):
            self.assertFalse(is_jit_compiled(f))
            uncompiled_out = f()
            self.assertFalse(is_jit_compiled(f))

        expected_out = "f:7"

        self.assertTrue(compiled_out, expected_out)
        self.assertTrue(uncompiled_out, expected_out)


class GetFrameTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def f1(self, leaf):
        return self.f2(leaf)

    @cinder_support.failUnlessJITCompiled
    def f2(self, leaf):
        return self.f3(leaf)

    @cinder_support.failUnlessJITCompiled
    def f3(self, leaf):
        return leaf()

    def assert_frames(self, frame, names):
        actual = []
        for _ in range(len(names)):
            actual.append(frame.f_code.co_name)
            frame = frame.f_back

        self.assertEqual(names, actual)

    @cinder_support.failUnlessJITCompiled
    def simple_getframe(self):
        return sys._getframe()

    def test_simple_getframe(self) -> None:
        stack = ["simple_getframe", "f3", "f2", "f1", "test_simple_getframe"]
        frame = self.f1(self.simple_getframe)
        self.assert_frames(frame, stack)

    @cinder_support.failUnlessJITCompiled
    def consecutive_getframe(self):
        f1 = sys._getframe()
        f2 = sys._getframe()
        return f1, f2

    @cinder_support.failUnlessJITCompiled
    def test_consecutive_getframe(self) -> None:
        stack = ["consecutive_getframe", "f3", "f2", "f1", "test_consecutive_getframe"]
        frame1, frame2 = self.f1(self.consecutive_getframe)
        self.assert_frames(frame1, stack)
        # Make sure the second call to sys._getframe doesn't rematerialize
        # frames
        for _ in range(4):
            self.assertTrue(frame1 is frame2)
            frame1 = frame1.f_back
            frame2 = frame2.f_back

    @cinder_support.failUnlessJITCompiled
    def getframe_then_deopt(self):
        f = sys._getframe()
        try:
            raise Exception("testing 123")
        except:  # noqa: B001
            return f

    def test_getframe_then_deopt(self) -> None:
        # Make sure we correctly unlink a materialized frame after its function
        # deopts into the interpreter
        stack = ["getframe_then_deopt", "f3", "f2", "f1", "test_getframe_then_deopt"]
        frame = self.f1(self.getframe_then_deopt)
        self.assert_frames(frame, stack)

    @cinder_support.failUnlessJITCompiled
    def getframe_in_except(self):
        try:
            raise Exception("testing 123")
        except:  # noqa: B001
            return sys._getframe()

    def test_getframe_after_deopt(self) -> None:
        stack = ["getframe_in_except", "f3", "f2", "f1", "test_getframe_after_deopt"]
        frame = self.f1(self.getframe_in_except)
        self.assert_frames(frame, stack)

    class FrameGetter:
        def __init__(self, box):
            self.box = box

        def __del__(self):
            self.box[0] = sys._getframe()

    def do_raise(self, x):
        # Clear reference held by frame in the traceback that gets created with
        # the exception
        del x
        raise Exception("testing 123")

    @cinder_support.failUnlessJITCompiled
    def getframe_in_dtor_after_deopt(self):
        ref = ["notaframe"]
        frame_getter = self.FrameGetter(ref)  # noqa: F841
        try:
            raise Exception("testing 123")
        except:  # noqa: B001
            return ref

    def test_getframe_in_dtor_after_deopt(self) -> None:
        # Test that we can correctly walk the stack in the interpreter after
        # deopting but before returning to the caller
        frame = self.f1(self.getframe_in_dtor_after_deopt)[0]
        stack = ["__del__", "f3", "f2", "f1", "test_getframe_in_dtor_after_deopt"]
        self.assert_frames(frame, stack)

    def test_get_frame(self):
        def f():
            return sys._getframe()

        def g():
            return f()

        x = g()
        self.assertEqual(x.f_lineno, f.__code__.co_firstlineno + 1)


class FreeThreadedGCFrameTests(unittest.TestCase):
    @jit_suppress
    @cinder_support.passUnless(
        cinder_support.FREE_THREADING_BUILD,
        "Exercises stop-the-world GC reification in free-threaded builds",
    )
    @cinder_support.passUnless(
        cinderx.jit.is_hir_inliner_enabled(),
        "meaningless without HIR inliner enabled",
    )
    def test_gc_collect_in_inlined_function(self) -> None:
        self.assertGreater(
            cinderx.jit.get_num_inlined_functions(_call_collect_getframe_cycle),
            0,
        )
        frame = _call_collect_getframe_cycle()
        self.assertIs(frame.f_code, _collect_getframe_cycle.__code__)
        self.assertIsNotNone(frame.f_back)
        self.assertIs(frame.f_back.f_code, _call_collect_getframe_cycle.__code__)


@cinder_support.passUnless(
    cinder_support.FREE_THREADING_BUILD,
    "Code objects only use deferred reference counting in free-threaded builds",
)
class FreeThreadedCodeRefcountTests(unittest.TestCase):
    """A frame must not add to its code object's reference count.

    The interpreter keeps the code object in `f_executable` as a deferred
    stackref that owns nothing, and a frame object that takes over a finished
    frame carries the same stackref. A JIT frame that took a real reference
    instead would make every thread running the function write to the same
    cache line."""

    def interpreter_frame_refs(self) -> int:
        # What the interpreter's own frame holds is the reference value.
        return _code_refcount_in_interpreter_frame() - sys.getrefcount(
            _code_refcount_in_interpreter_frame.__code__
        )

    def frame_object_refs(self, get_frame: Callable[[], object], code) -> int:
        # What frame objects of finished frames hold, in total.
        before = sys.getrefcount(code)
        frames = [get_frame() for _ in range(8)]
        refs = sys.getrefcount(code) - before
        for frame in frames:
            self.assertIs(frame.f_code, code)
        return refs

    def interpreter_frame_object_refs(self) -> int:
        return self.frame_object_refs(
            _getframe_in_interpreter_frame,
            _getframe_in_interpreter_frame.__code__,
        )

    @jit_suppress
    def test_jit_frame(self) -> None:
        refs = _code_refcount_in_jit_frame() - sys.getrefcount(
            _code_refcount_in_jit_frame.__code__
        )
        self.assertEqual(refs, self.interpreter_frame_refs())

    @jit_suppress
    def test_closure_frame(self) -> None:
        # A frame with free variables is unlinked by rt::unlinkFrame(), which
        # closes f_executable according to its tag rather than the JIT's static
        # decision to skip the incref, so the two have to agree.
        interpreter = _make_closure_in_interpreter_frame()
        closure = _make_closure_in_jit_frame()
        expected = interpreter() - sys.getrefcount(interpreter.__code__)
        self.assertEqual(closure() - sys.getrefcount(closure.__code__), expected)

        before = sys.getrefcount(closure.__code__)
        for _ in range(100):
            closure()
        self.assertEqual(sys.getrefcount(closure.__code__), before)

    @jit_suppress
    @cinder_support.passUnless(
        cinderx.jit.is_hir_inliner_enabled(),
        "meaningless without HIR inliner enabled",
    )
    def test_inlined_frame(self) -> None:
        self.assertGreater(
            cinderx.jit.get_num_inlined_functions(_call_code_refcount_in_inlinee),
            0,
        )
        refs = _call_code_refcount_in_inlinee() - sys.getrefcount(
            _code_refcount_in_inlinee.__code__
        )
        self.assertEqual(refs, self.interpreter_frame_refs())

    @jit_suppress
    def test_frame_object_of_jit_frame(self) -> None:
        refs = self.frame_object_refs(
            _getframe_in_jit_frame, _getframe_in_jit_frame.__code__
        )
        self.assertEqual(refs, self.interpreter_frame_object_refs())

    @jit_suppress
    @cinder_support.passUnless(
        cinderx.jit.is_hir_inliner_enabled(),
        "meaningless without HIR inliner enabled",
    )
    def test_frame_object_of_inlined_frame(self) -> None:
        self.assertGreater(
            cinderx.jit.get_num_inlined_functions(_call_getframe_in_inlinee), 0
        )
        refs = self.frame_object_refs(
            _call_getframe_in_inlinee, _getframe_in_inlinee.__code__
        )
        self.assertEqual(refs, self.interpreter_frame_object_refs())


# Keeps `_cinderx`, and with it the JIT, alive until the interpreter's last GC
# pass, whose finalizer is the first call of `Holder.__del__`.
_FINALIZER_AT_SHUTDOWN = textwrap.dedent(
    """\
    import codecs
    import os

    import _cinderx
    import cinderx.jit


    class Holder:
        def __del__(self, _write=os.write):
            _write(1, b"finalized\\n")

        def search(self, name):
            return None


    def probe():
        pass


    probe()
    print("probe compiled:", cinderx.jit.is_jit_compiled(probe))

    holder = Holder()
    holder.cycle = holder
    holder.module = _cinderx
    codecs.register(holder.search)
    del holder
    """
)


class FinalizerAtShutdownTests(unittest.TestCase):
    @cinder_support.skip_unless_lightweight_frames(
        "Interpreter finalization frees the type of lightweight frame reifiers"
    )
    def test_first_call_in_last_gc_pass(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-X",
                "cinderx-jit-all",
                "-X",
                "cinderx-jit-background-compile=0",
                "-c",
                _FINALIZER_AT_SHUTDOWN,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding=ENCODING,
            env=subprocess_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"child failed\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}",
        )
        self.assertEqual(proc.stdout, "probe compiled: True\nfinalized\n")


# Each daemon thread's function is still in its first call, which scheduled a
# background compile, when the interpreter exits. On 3.12 the threads unwind
# when they next try to take the GIL during finalization.
_DAEMON_THREADS_AT_SHUTDOWN = textwrap.dedent(
    """\
    import _thread
    import time

    import cinderx.jit

    started = []


    def make_heartbeat(i):
        ns = {"time": time, "started": started}
        exec(
            f"def heartbeat_{i}():\\n"
            "    started.append(1)\\n"
            "    while True:\\n"
            "        time.sleep(0.002)\\n",
            ns,
        )
        return ns[f"heartbeat_{i}"]


    for i in range(64):
        _thread.start_new_thread(make_heartbeat(i), ())
    while len(started) < 64:
        time.sleep(0.001)
    time.sleep(0.05)
    print("jit enabled:", cinderx.jit.is_enabled())
    """
)


class DaemonThreadsAtShutdownTests(unittest.TestCase):
    def test_background_compile_entry(self) -> None:
        for _ in range(3):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "cinderx-jit-all",
                    "-c",
                    _DAEMON_THREADS_AT_SHUTDOWN,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding=ENCODING,
                env=subprocess_env(),
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"child failed\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}",
            )
            self.assertEqual(proc.stdout, "jit enabled: True\n")


class GetGenFrameDuringThrowTest(unittest.TestCase):
    def setUp(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop

    def tearDown(self):
        self.loop.close()
        asyncio.set_event_loop(None)

    @cinder_support.failUnlessJITCompiled
    async def outer_propagates_exc(self, inner):
        return await inner

    @cinder_support.failUnlessJITCompiled
    async def outer_handles_exc(self, inner):
        try:
            await inner
        except TestException:
            return 123

    async def inner(self, fut, outer_box):
        try:
            await fut
        except TestException:
            outer_coro = outer_box[0]
            outer_coro.cr_frame
            raise

    def run_test(self, outer_func):
        box = [None]
        fut = asyncio.Future()
        inner = self.inner(fut, box)
        outer = outer_func(inner)
        box[0] = outer
        outer.send(None)
        return outer.throw(TestException())

    def test_unhandled_exc(self) -> None:
        with self.assertRaises(TestException):
            self.run_test(self.outer_propagates_exc)

    def test_handled_exc(self) -> None:
        with self.assertRaises(StopIteration) as cm:
            self.run_test(self.outer_handles_exc)
        self.assertEqual(cm.exception.value, 123)


def start_profiling() -> None:
    sys.setprofile(lambda frame, event, arg: None)


def items_then_profile(items: list[int], profile_at: int) -> Iterator[int]:
    for i, item in enumerate(items):
        if i == profile_at:
            start_profiling()
        yield item
    if profile_at == len(items):
        start_profiling()


class ProfilesWhenExhausted:
    def __init__(self, items: list[int]) -> None:
        self.items = iter(items)

    def __iter__(self) -> "ProfilesWhenExhausted":
        return self

    def __next__(self) -> int:
        try:
            return next(self.items)
        except StopIteration:
            start_profiling()
            raise


class DeoptAtExhaustedForIterTests(unittest.TestCase):
    """
    Instrumentation attaching during the call that exhausts a compiled frame's
    for-loop iterator deopts that frame, which must leave the loop as the
    interpreter would.
    """

    def assert_compiled_result(
        self, func: Callable[[], object], expected: object
    ) -> None:
        self.assertTrue(force_compile(func))
        self.assertTrue(is_jit_compiled(func))
        try:
            self.assertEqual(func(), expected)
        finally:
            sys.setprofile(None)

    @skip_unless_stack_deopt
    @run_in_fresh_process
    def test_generator_exhausted(self) -> None:
        def loop() -> tuple[list[int], str]:
            out = []
            for x in items_then_profile([1, 2, 3], 3):
                out.append(x)
            else:
                return out, "else"
            # pyrefly: ignore [unreachable]
            return out, "no else"

        self.assert_compiled_result(loop, ([1, 2, 3], "else"))

    @skip_unless_stack_deopt
    @run_in_fresh_process
    def test_iterator_raises_stop_iteration(self) -> None:
        def loop() -> list[int]:
            out = []
            for x in ProfilesWhenExhausted([4, 5]):
                out.append(x)
            return out

        self.assert_compiled_result(loop, [4, 5])

    @skip_unless_stack_deopt
    @run_in_fresh_process
    def test_comprehension(self) -> None:
        def comp() -> list[int]:
            return [x * 2 for x in items_then_profile([1, 2], 2)]

        self.assert_compiled_result(comp, [2, 4])

    @skip_unless_stack_deopt
    @run_in_fresh_process
    def test_iterator_not_exhausted(self) -> None:
        def loop() -> list[int]:
            out = []
            for x in items_then_profile([1, 2, 3], 1):
                out.append(x)
            return out

        self.assert_compiled_result(loop, [1, 2, 3])

    @skip_unless_stack_deopt
    @run_in_fresh_process
    def test_jit_paused_from_another_thread(self) -> None:
        exhausting = threading.Event()
        paused = threading.Event()

        def wait_then_finish() -> Iterator[int]:
            yield 1
            exhausting.set()
            paused.wait()

        def loop() -> list[int]:
            out = []
            for x in wait_then_finish():
                out.append(x)
            return out

        self.assertTrue(force_compile(loop))
        results = []
        worker = threading.Thread(target=lambda: results.append(loop()))
        worker.start()
        self.assertTrue(exhausting.wait(timeout=10))
        with cinderx.jit.pause(deopt_all=True):
            paused.set()
            worker.join(timeout=10)
        self.assertEqual(results, [[1]])


class WeakrefCallbackDeoptTests(unittest.TestCase):
    """
    A weakref callback may drop the last other reference to its weakref, which
    a compiled callback only borrows, and then deopt.
    """

    @run_in_fresh_process
    def test_deopt_after_dropping_the_weakref(self) -> None:
        refs = {}
        seen = []

        class Target:
            pass

        def callback(ref: weakref.ref[Target]) -> None:
            if refs.get("key") is ref:
                del refs["key"]
            # Reuse the freed weakref's memory before the deopt reads it.
            filler = [(i,) for i in range(100)]
            try:
                raise ValueError
            except ValueError:
                seen.append(type(ref))
            del filler

        self.assertTrue(force_compile(callback))
        for _ in range(100):
            target = Target()
            refs["key"] = weakref.ref(target, callback)
            del target

        self.assertEqual(refs, {})
        self.assertEqual(seen, [weakref.ReferenceType] * 100)
