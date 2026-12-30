# Copyright (c) Meta Platforms, Inc. and affiliates.

import contextlib
import functools
import gc
import platform
import signal
import sys
import sysconfig
import threading
import time
import types
import unittest
import weakref
from typing import Callable, Iterator

import cinderx.jit
from cinderx.jit import (
    _get_frame_mode,
    _has_lightweight_frames,
    force_compile,
    force_uncompile,
    jit_suppress,
)
from cinderx.test_support import passUnless, run_in_fresh_process, skip_unless_jit

LAZY_ROOT_SUPPORTED: bool = (
    sys.version_info[:2] == (3, 14)
    and _has_lightweight_frames()
    and not sysconfig.get_config_var("Py_GIL_DISABLED")
    and sys.platform == "linux"
    and platform.machine() in ("x86_64", "aarch64")
)


def with_no_frames(func: Callable[..., None]) -> Callable[..., None]:
    return run_in_fresh_process(
        func,
        additional_env={
            "CINDERX_JIT_NO_FRAMES": "1",
            "CINDERX_JIT_UNLINKED_FRAMES": "0",
        },
    )


def with_frames(func: Callable[..., None]) -> Callable[..., None]:
    return run_in_fresh_process(
        func,
        additional_env={
            "CINDERX_JIT_NO_FRAMES": "0",
            "CINDERX_JIT_UNLINKED_FRAMES": "0",
        },
    )


def with_unlinked_frames(func: Callable[..., None]) -> Callable[..., None]:
    return run_in_fresh_process(
        func, additional_env={"CINDERX_JIT_UNLINKED_FRAMES": "1"}
    )


def identity(a: object, b: object) -> object:
    return b


def read_unbound(arg: object) -> object:
    value: object
    # pyre-ignore[61]: Deliberately unbound, so reading it deopts.
    return value  # noqa: F821


_VALUE: list[int] = [1]


def read_value() -> list[int]:
    return _VALUE


def inlined_read_value() -> list[int]:
    return _VALUE


def calls_inlined() -> list[int]:
    return inlined_read_value()


@contextlib.contextmanager
def value_deleted() -> Iterator[None]:
    module_globals = globals()
    old = module_globals.pop("_VALUE")
    try:
        yield
    finally:
        module_globals["_VALUE"] = old


def spin(n: int) -> int:
    i = 0
    acc = 0
    while i < n:
        acc = (acc + i) & 0x7F
        i += 1
    return acc


def spin_reference(n: int) -> int:
    return (n * (n - 1) // 2) & 0x7F


def calls_len(a: list[int]) -> int:
    return len(a)


def makes_closure(a: int) -> Callable[[], int]:
    def inner() -> int:
        return a

    return inner


def raiser(x: int) -> int:
    raise ValueError(x)


# Callees are passed as default arguments so that they aren't inlined.
def calls_int_raiser(x: int, f: Callable[[int], int] = raiser) -> int:
    y = x + 1
    return f(y) + 1


def call_then_read_unbound(arg: list[int]) -> object:
    len(arg)
    value: object
    # Deliberately unbound, so reading it deopts.
    # pyrefly: ignore[unbound-name]
    return value  # noqa: F821


def sleeps(seconds: float) -> int:
    time.sleep(seconds)
    return 1


def own_and_caller_codes() -> tuple[types.CodeType, types.CodeType]:
    frame = sys._getframe(0)
    caller = frame.f_back
    assert caller is not None
    return frame.f_code, caller.f_code


def calls_own_and_caller_codes(
    f: Callable[[], tuple[types.CodeType, types.CodeType]] = own_and_caller_codes,
) -> tuple[types.CodeType, types.CodeType]:
    return f()


def spin_calls(n: int) -> int:
    i = 0
    acc = 0
    while i < n:
        acc = (acc + max(i, 0)) & 0x7F
        i += 1
    return acc


_CALLBACK: list[Callable[[], None]] = []


def calls_callback(n: int) -> int:
    _CALLBACK[0]()
    return n + 1


def caller_name(frame: types.FrameType) -> str:
    caller = frame.f_back
    assert caller is not None
    return caller.f_code.co_name


@jit_suppress
def call_from_interpreter(call: Callable[[], object]) -> object:
    return call()


def raise_value_error() -> None:
    raise ValueError("raised")


jit_suppress(raise_value_error)


def calls_raiser(raiser: Callable[[], None]) -> None:
    # Called through an argument so that it isn't inlined.
    raiser()


def reports_caller() -> str:
    return sys._getframe(1).f_code.co_name


jit_suppress(reports_caller)


def calls_reporter(reporter: Callable[[], str]) -> str:
    return reporter()


def calls_then_reads_unbound(arg: object) -> object:
    len([arg])
    value: object
    # pyre-ignore[61]: Deliberately unbound, so reading it deopts.
    return value  # noqa: F821


def calls_globals() -> dict[str, object]:
    return globals()


def forwards_call(call: Callable[[], object]) -> object:
    return call()


def calls_forwarder(call: Callable[[], object]) -> object:
    return forwards_call(call)


def returns_globals_builtin() -> object:
    return globals


def calls_returns_globals_builtin() -> object:
    return returns_globals_builtin()


def calls_then_adds(call: Callable[[], object], x: object) -> object:
    call()
    return x + 1  # pyre-ignore[58]: Deliberately raises for some arguments.


def calls_adder(call: Callable[[], object], x: object) -> object:
    y = x
    return calls_then_adds(call, y)


def imports_missing_module() -> object:
    # pyre-ignore[21]: Deliberately missing, so the import can't be preloaded.
    import cinderx_test_module_that_does_not_exist

    return cinderx_test_module_that_does_not_exist


def make_free_var_reader(value: list[int]) -> Callable[[], int]:
    def free_var_reader() -> int:
        return len(value)

    return free_var_reader


def counts_with_closure(n: int) -> int:
    total = 0

    def add(i: int) -> None:
        nonlocal total
        total += i

    for i in range(n):
        add(i)
    return total


def make_free_var_then_unbound(y: object) -> Callable[[object], object]:
    def free_var_then_unbound(arg: object) -> object:
        len([y])
        value: object
        # pyre-ignore[61]: Deliberately unbound, so reading it deopts.
        return value  # noqa: F821

    return free_var_then_unbound


def make_spin_with_free_var(marker: list[int]) -> Callable[[int], int]:
    def spin_with_free_var(n: int) -> int:
        i = 0
        acc = 0
        while i < n:
            acc = (acc + i * marker[0]) & 0x7F
            i += 1
        return acc

    return spin_with_free_var


def make_inlined_free_var_reader(y: int) -> Callable[[], tuple[int, list[int]]]:
    def inlined_free_var_reader() -> tuple[int, list[int]]:
        return (y, _VALUE)

    return inlined_free_var_reader


inlined_free_var_reader: Callable[[], tuple[int, list[int]]] = (
    make_inlined_free_var_reader(41)
)


def calls_inlined_free_var_reader() -> tuple[int, list[int]]:
    return inlined_free_var_reader()


class SuperBase:
    def name(self) -> str:
        return "base"


class CallsSuperAttr(SuperBase):
    def name(self) -> str:
        return super().name()


class CallsSuperIndirectly(SuperBase):
    def name(self) -> str:
        call_super = super
        return call_super().name()


class GetFrameOnDel:
    def __init__(self, box: list[str]) -> None:
        self.box = box

    def __del__(self) -> None:
        self.box.append(sys._getframe().f_code.co_name)


def holds_getframe_on_del(box: list[str]) -> None:
    holder = GetFrameOnDel(box)  # noqa: F841  Finalized when this returns.


jit_suppress(holds_getframe_on_del)


def calls_holder(holder: Callable[[list[str]], None], box: list[str]) -> None:
    holder(box)


def innermost_frame(exc: BaseException) -> types.FrameType:
    tb = exc.__traceback__
    assert tb is not None
    while tb.tb_next is not None:
        tb = tb.tb_next
    return tb.tb_frame


@skip_unless_jit("Tests JIT frame management")
@passUnless(LAZY_ROOT_SUPPORTED, "Lazy root frames are not supported here")
class LazyRootFrameTest(unittest.TestCase):
    def compile(self, func: Callable[..., object]) -> None:
        self.assertTrue(force_compile(func))

    @with_frames
    def test_frames_are_kept_by_default(self) -> None:
        self.compile(identity)
        self.assertEqual(_get_frame_mode(identity), "framed")

    @with_no_frames
    def test_function_without_calls_skips_frame(self) -> None:
        self.compile(identity)
        self.assertEqual(_get_frame_mode(identity), "lazy_root")
        self.assertEqual(identity(1, 2), 2)

    @with_no_frames
    def test_function_with_call_hides_frame(self) -> None:
        self.compile(calls_len)
        self.assertEqual(_get_frame_mode(calls_len), "hidden_root")
        self.assertEqual(calls_len([1, 2]), 2)

    @with_no_frames
    def test_function_with_cells_keeps_frame(self) -> None:
        self.compile(makes_closure)
        self.assertEqual(_get_frame_mode(makes_closure), "framed")
        self.assertEqual(makes_closure(3)(), 3)

    def call_and_catch(self, call: Callable[[], object]) -> types.FrameType:
        try:
            call()
        except UnboundLocalError as exc:
            return innermost_frame(exc)
        self.fail("expected UnboundLocalError")

    @with_no_frames
    def test_deopt_builds_root_frame(self) -> None:
        # Reading the unbound local deopts, and the interpreter raises
        # UnboundLocalError from a frame built from metadata.
        self.compile(read_unbound)
        self.assertEqual(_get_frame_mode(read_unbound), "lazy_root")
        frame = self.call_and_catch(lambda: read_unbound(1))
        self.assertIs(frame.f_code, read_unbound.__code__)
        self.assertIs(frame.f_globals, globals())
        self.assertEqual(frame.f_lineno, read_unbound.__code__.co_firstlineno + 3)
        self.assertEqual(frame.f_locals, {"arg": 1})
        # The frame's caller is the frame that was current when the function
        # ran: the lambda that called it.
        self.assertEqual(caller_name(frame), "<lambda>")

    @with_no_frames
    def test_deopt_with_native_caller(self) -> None:
        # map() calls the function from C without pushing a frame of its own,
        # so the frame built on deopt links back to the lambda that called
        # map().
        self.compile(read_unbound)
        self.assertEqual(_get_frame_mode(read_unbound), "lazy_root")
        frame = self.call_and_catch(lambda: list(map(read_unbound, [0])))
        self.assertIs(frame.f_code, read_unbound.__code__)
        self.assertEqual(caller_name(frame), "<lambda>")

    @with_no_frames
    def test_deopt_keeps_function_refcounts(self) -> None:
        # Two functions share one compiled body, so deopt has to build each
        # frame from the function that was actually called, and take its own
        # reference to it.
        other = types.FunctionType(read_unbound.__code__, globals(), "other")
        self.compile(read_unbound)
        self.compile(other)
        self.assertEqual(_get_frame_mode(read_unbound), "lazy_root")
        self.assertEqual(_get_frame_mode(other), "lazy_root")
        before = (sys.getrefcount(read_unbound), sys.getrefcount(other))
        for _ in range(100):
            with self.assertRaises(UnboundLocalError):
                read_unbound(0)
            with self.assertRaises(UnboundLocalError):
                other(0)
        self.assertEqual(
            (sys.getrefcount(read_unbound), sys.getrefcount(other)), before
        )


@skip_unless_jit("Tests JIT frame management")
@passUnless(LAZY_ROOT_SUPPORTED, "Lazy root frames are not supported here")
class UnlinkedRootFrameTest(unittest.TestCase):
    def compile(self, func: Callable[..., object]) -> None:
        self.assertTrue(force_compile(func))

    @with_unlinked_frames
    def test_function_with_call_skips_frame(self) -> None:
        self.compile(calls_len)
        self.assertEqual(_get_frame_mode(calls_len), "lazy_root")
        self.assertEqual(calls_len([1, 2]), 2)

    @with_unlinked_frames
    def test_function_without_calls_skips_frame(self) -> None:
        self.compile(identity)
        self.assertEqual(_get_frame_mode(identity), "lazy_root")

    @with_unlinked_frames
    def test_exception_from_callee_has_complete_traceback(self) -> None:
        # The exception deopts the function, which builds its frame from
        # metadata, so the traceback includes it at the line of the call.
        self.compile(calls_raiser)
        self.assertEqual(_get_frame_mode(calls_raiser), "lazy_root")
        try:
            call_from_interpreter(lambda: calls_raiser(raise_value_error))
        except ValueError as exc:
            tb = exc.__traceback__
        else:
            self.fail("expected ValueError")
        names = []
        frame = None
        while tb is not None:
            names.append(tb.tb_frame.f_code.co_name)
            if tb.tb_frame.f_code is calls_raiser.__code__:
                frame = tb.tb_frame
                # The call, after the def and a comment.
                self.assertEqual(tb.tb_lineno, calls_raiser.__code__.co_firstlineno + 2)
            tb = tb.tb_next
        self.assertEqual(names[-3:], ["<lambda>", "calls_raiser", "raise_value_error"])
        assert frame is not None
        self.assertIs(frame.f_globals, globals())
        self.assertEqual(caller_name(frame), "<lambda>")

    @with_unlinked_frames
    def test_deopt_after_call_links_to_caller(self) -> None:
        self.compile(calls_then_reads_unbound)
        self.assertEqual(_get_frame_mode(calls_then_reads_unbound), "lazy_root")
        try:
            call_from_interpreter(lambda: calls_then_reads_unbound(1))
        except UnboundLocalError as exc:
            frame = innermost_frame(exc)
        else:
            self.fail("expected UnboundLocalError")
        self.assertIs(frame.f_code, calls_then_reads_unbound.__code__)
        self.assertEqual(frame.f_locals, {"arg": 1})
        self.assertEqual(caller_name(frame), "<lambda>")

    @with_unlinked_frames
    def test_callee_sees_callers_frame(self) -> None:
        # The trade-off this option makes: code that the function calls sees
        # the function's caller as the current frame.
        self.compile(calls_reporter)
        self.assertEqual(_get_frame_mode(calls_reporter), "lazy_root")
        self.assertEqual(
            call_from_interpreter(lambda: calls_reporter(reports_caller)), "<lambda>"
        )

    @with_no_frames
    def test_callee_sees_hidden_frame_without_unlinked_option(self) -> None:
        self.compile(calls_reporter)
        self.assertEqual(_get_frame_mode(calls_reporter), "hidden_root")
        self.assertEqual(calls_reporter(reports_caller), "calls_reporter")

    @with_unlinked_frames
    def test_getframe_skips_entry_frame(self) -> None:
        # The interpreted function runs under an interpreter entry frame,
        # because compiled code called it. When it returns, its locals are
        # cleared while that entry frame is current, which runs a finalizer
        # that doesn't link its own frame. sys._getframe() has to skip the
        # entry frame rather than make a frame object of it.
        self.compile(GetFrameOnDel.__del__)
        self.compile(calls_holder)
        self.assertEqual(_get_frame_mode(GetFrameOnDel.__del__), "lazy_root")
        box: list[str] = []
        calls_holder(holds_getframe_on_del, box)
        self.assertEqual(len(box), 1)
        self.assertIsInstance(box[0], str)

    @with_unlinked_frames
    def test_frame_reading_builtin_keeps_frame(self) -> None:
        self.compile(calls_globals)
        self.assertEqual(_get_frame_mode(calls_globals), "framed")
        self.assertIs(call_from_interpreter(calls_globals), globals())

    @with_unlinked_frames
    def test_import_keeps_frame(self) -> None:
        self.compile(imports_missing_module)
        self.assertEqual(_get_frame_mode(imports_missing_module), "framed")
        with self.assertRaises(ModuleNotFoundError):
            imports_missing_module()

    @with_unlinked_frames
    def test_inlined_callee_with_call_skips_frames(self) -> None:
        # The inlined function's frame is built only if the function deopts,
        # so code it calls sees the root function's caller as well.
        self.compile(calls_forwarder)
        self.assertEqual(_get_frame_mode(calls_forwarder), "lazy_root")
        self.assertEqual(cinderx.jit.get_num_inlined_functions(calls_forwarder), 1)
        self.assertEqual(
            call_from_interpreter(lambda: calls_forwarder(reports_caller)), "<lambda>"
        )

    @with_frames
    def test_inlined_callee_with_call_keeps_frame_without_option(self) -> None:
        self.compile(calls_forwarder)
        self.assertEqual(_get_frame_mode(calls_forwarder), "framed")
        self.assertEqual(cinderx.jit.get_num_inlined_functions(calls_forwarder), 1)
        self.assertEqual(calls_forwarder(reports_caller), "forwards_call")

    @with_unlinked_frames
    def test_exception_through_inlined_callee_has_complete_traceback(self) -> None:
        self.compile(calls_forwarder)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(calls_forwarder), 1)
        try:
            call_from_interpreter(lambda: calls_forwarder(raise_value_error))
        except ValueError as exc:
            tb = exc.__traceback__
        else:
            self.fail("expected ValueError")
        names = []
        frames = {}
        while tb is not None:
            names.append(tb.tb_frame.f_code.co_name)
            frames[tb.tb_frame.f_code.co_name] = tb.tb_frame
            tb = tb.tb_next
        self.assertEqual(
            names[-4:],
            ["<lambda>", "calls_forwarder", "forwards_call", "raise_value_error"],
        )
        self.assertEqual(caller_name(frames["forwards_call"]), "calls_forwarder")
        self.assertEqual(caller_name(frames["calls_forwarder"]), "<lambda>")

    @with_unlinked_frames
    def test_deopt_after_call_in_inlined_callee(self) -> None:
        self.compile(calls_adder)
        self.assertEqual(_get_frame_mode(calls_adder), "lazy_root")
        self.assertEqual(cinderx.jit.get_num_inlined_functions(calls_adder), 1)
        self.assertEqual(calls_adder(lambda: None, 1), 2)

        def call() -> None:
            pass

        try:
            call_from_interpreter(lambda: calls_adder(call, "s"))
        except TypeError as exc:
            frame = innermost_frame(exc)
        else:
            self.fail("expected TypeError")
        self.assertIs(frame.f_code, calls_then_adds.__code__)
        self.assertEqual(frame.f_locals, {"call": call, "x": "s"})
        caller = frame.f_back
        assert caller is not None
        self.assertIs(caller.f_code, calls_adder.__code__)
        self.assertEqual(caller.f_locals, {"call": call, "x": "s", "y": "s"})
        self.assertEqual(caller_name(caller), "<lambda>")

    @with_unlinked_frames
    def test_inlined_frame_reading_builtin_keeps_frames(self) -> None:
        # globals() in the inlined function has to find that function's frame,
        # not its caller's, which has different globals.
        callee_ns: dict[str, object] = {"owner": "callee"}
        exec("def callee():\n    return globals()\n", callee_ns)
        caller_ns: dict[str, object] = {
            "owner": "caller",
            "callee": callee_ns["callee"],
        }
        exec("def caller():\n    return callee()['owner']\n", caller_ns)
        caller = caller_ns["caller"]
        assert callable(caller)
        self.compile(caller)
        self.assertEqual(_get_frame_mode(caller), "framed")
        self.assertEqual(cinderx.jit.get_num_inlined_functions(caller), 1)
        self.assertEqual(caller(), "callee")

    @with_unlinked_frames
    def test_inlined_uncalled_frame_reading_builtin_skips_frames(self) -> None:
        # No outside code runs while either function is active, so nothing can
        # call the builtin with their frames missing, as without the option.
        self.compile(calls_returns_globals_builtin)
        self.assertEqual(_get_frame_mode(calls_returns_globals_builtin), "lazy_root")
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(calls_returns_globals_builtin), 1
        )
        self.assertIs(calls_returns_globals_builtin(), globals)

    @with_unlinked_frames
    def test_code_kept_while_suspended_in_call(self) -> None:
        # The compiled code of `outer` keeps the function it inlined alive.
        # While `outer` is suspended in a call, the callee releases that code
        # and drops every other reference to the inlined function, then runs
        # the cleanup that frees released code no frame is running. `outer`
        # isn't on the frame chain, so its code, and with it the inlined
        # function, has to be kept for `outer` to return into.
        ns: dict[str, object] = {}
        exec(
            "def helper(n):\n"
            "    return n\n"
            "def outer(observe, n):\n"
            "    x = helper(n)\n"
            "    return observe(outer) + x\n",
            ns,
        )
        outer = ns["outer"]
        assert callable(outer)
        helper_ref = weakref.ref(ns["helper"])
        self.compile(outer)
        self.assertEqual(_get_frame_mode(outer), "lazy_root")
        self.assertEqual(cinderx.jit.get_num_inlined_functions(outer), 1)

        @jit_suppress
        def observe(func: Callable[..., object]) -> int:
            force_uncompile(func)
            del ns["helper"]
            gc.collect()
            return 100 if helper_ref() is not None else 0

        self.assertEqual(outer(observe, 1), 101)
        self.assertFalse(cinderx.jit.is_jit_compiled(outer))

    @with_unlinked_frames
    def test_function_with_free_variable_skips_frame(self) -> None:
        value = [1, 2, 3]
        reader = make_free_var_reader(value)
        self.compile(reader)
        self.assertEqual(_get_frame_mode(reader), "lazy_root")
        self.assertEqual(reader(), 3)
        closure = reader.__closure__
        assert closure is not None
        refcount = sys.getrefcount(closure[0])
        for _ in range(1000):
            self.assertEqual(reader(), 3)
        self.assertEqual(sys.getrefcount(closure[0]), refcount)

    @with_unlinked_frames
    def test_function_with_cell_variable_skips_frame(self) -> None:
        self.compile(counts_with_closure)
        self.assertEqual(_get_frame_mode(counts_with_closure), "lazy_root")
        self.assertEqual(counts_with_closure(10), 45)

    @with_unlinked_frames
    def test_super_attribute_skips_frame(self) -> None:
        self.compile(CallsSuperAttr.name)
        self.assertEqual(_get_frame_mode(CallsSuperAttr.name), "lazy_root")
        self.assertEqual(CallsSuperAttr().name(), "base")

    @with_unlinked_frames
    def test_indirect_zero_arg_super_is_not_compiled(self) -> None:
        # The call would find the caller's frame in place of the method's.
        with self.assertRaisesRegex(RuntimeError, "PYJIT_RESULT_UNKNOWN_ERROR"):
            force_compile(CallsSuperIndirectly.name)
        self.assertFalse(cinderx.jit.is_jit_compiled(CallsSuperIndirectly.name))
        self.assertEqual(CallsSuperIndirectly().name(), "base")

    @with_unlinked_frames
    def test_deopt_builds_free_variables(self) -> None:
        y = [41]
        func = make_free_var_then_unbound(y)
        self.compile(func)
        self.assertEqual(_get_frame_mode(func), "lazy_root")
        closure = func.__closure__
        assert closure is not None
        refcount = sys.getrefcount(closure[0])
        try:
            call_from_interpreter(lambda: func(1))
        except UnboundLocalError as exc:
            frame = innermost_frame(exc)
        else:
            self.fail("expected UnboundLocalError")
        self.assertIs(frame.f_code, func.__code__)
        self.assertEqual(frame.f_locals, {"arg": 1, "y": y})
        self.assertIs(frame.f_locals["y"], y)
        self.assertEqual(caller_name(frame), "<lambda>")
        del frame
        gc.collect()
        self.assertEqual(sys.getrefcount(closure[0]), refcount)

    @with_unlinked_frames
    def test_inlined_function_with_free_variable_skips_frames(self) -> None:
        self.compile(calls_inlined_free_var_reader)
        self.assertEqual(_get_frame_mode(calls_inlined_free_var_reader), "lazy_root")
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(calls_inlined_free_var_reader), 1
        )
        self.assertEqual(calls_inlined_free_var_reader(), (41, [1]))
        with value_deleted():
            try:
                call_from_interpreter(calls_inlined_free_var_reader)
            except NameError as exc:
                frame = innermost_frame(exc)
            else:
                self.fail("expected NameError")
        self.assertIs(frame.f_code, inlined_free_var_reader.__code__)
        self.assertEqual(frame.f_locals, {"y": 41})
        caller = frame.f_back
        assert caller is not None
        self.assertIs(caller.f_code, calls_inlined_free_var_reader.__code__)
        self.assertEqual(caller_name(caller), "call_from_interpreter")
        self.assertEqual(calls_inlined_free_var_reader(), (41, [1]))


@skip_unless_jit("Tests JIT frame management")
@passUnless(LAZY_ROOT_SUPPORTED, "Lazy root frames are not supported here")
class LazyRootPeriodicTasksTest(unittest.TestCase):
    """Pending work runs with the root frame linked."""

    # Long enough for the interval timer below to fire many times.
    ITERATIONS = 20_000_000

    def compile_spin(self) -> None:
        # Warm up in the interpreter so the loop specializes on ints.
        spin(1000)
        self.assertTrue(force_compile(spin))
        self.assertEqual(_get_frame_mode(spin), "lazy_root")

    def run_with_timer(
        self,
        handler: Callable[[int, types.FrameType | None], None],
        *,
        iterations: int = ITERATIONS,
    ) -> int:
        old = signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, 0.001, 0.001)
        try:
            return spin(iterations)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)

    @with_no_frames
    def test_signal_handler_sees_root_frame(self) -> None:
        self.compile_spin()
        callers: list[types.CodeType] = []

        def handler(signum: int, frame: types.FrameType | None) -> None:
            assert frame is not None
            callers.append(frame.f_code)

        result = self.run_with_timer(handler)
        self.assertEqual(result, spin_reference(self.ITERATIONS))
        self.assertIn(spin.__code__, callers)

    @with_no_frames
    def test_frame_kept_by_signal_handler(self) -> None:
        # The handler keeps the frame object alive after the frame is unlinked
        # again, and the function keeps running in compiled code.
        self.compile_spin()
        kept: list[types.FrameType] = []

        def handler(signum: int, frame: types.FrameType | None) -> None:
            assert frame is not None
            if frame.f_code is spin.__code__:
                kept.append(frame)

        result = self.run_with_timer(handler)
        self.assertEqual(result, spin_reference(self.ITERATIONS))
        self.assertTrue(kept)
        for frame in kept:
            self.assertIs(frame.f_code, spin.__code__)
            self.assertIsNotNone(frame.f_lineno)

    @with_no_frames
    def test_exception_from_signal_handler(self) -> None:
        self.compile_spin()

        class Stop(Exception):
            pass

        def handler(signum: int, frame: types.FrameType | None) -> None:
            raise Stop

        tb: types.TracebackType | None = None
        try:
            self.run_with_timer(handler)
        except Stop as exc:
            tb = exc.__traceback__
        self.assertIsNotNone(tb, "expected Stop")
        codes = []
        while tb is not None:
            codes.append(tb.tb_frame.f_code)
            tb = tb.tb_next
        self.assertIn(spin.__code__, codes)

    @with_no_frames
    def test_forced_deopt_from_signal_handler(self) -> None:
        # Disabling the JIT patches the return address of every compiled call
        # on the stack, including the pending-work call the loop is in.
        self.compile_spin()
        disabled: list[bool] = []
        iterations = 1_000_000

        def handler(signum: int, frame: types.FrameType | None) -> None:
            if frame is not None and frame.f_code is spin.__code__ and not disabled:
                disabled.append(True)
                cinderx.jit.disable(deopt_all=True)

        result = self.run_with_timer(handler, iterations=iterations)
        self.assertEqual(result, spin_reference(iterations))
        self.assertTrue(disabled)

    @with_no_frames
    def test_finalizer_during_periodic_tasks(self) -> None:
        self.compile_spin()
        seen: list[bool] = []

        class Finalized:
            def __init__(self) -> None:
                self.cycle = self

            def __del__(self) -> None:
                seen.append(spin.__code__ in _stack_codes())

        def handler(signum: int, frame: types.FrameType | None) -> None:
            # Collect once; a full collection can take longer than the timer
            # interval.
            if not seen:
                Finalized()
                gc.collect()

        result = self.run_with_timer(handler)
        self.assertEqual(result, spin_reference(self.ITERATIONS))
        self.assertTrue(seen)
        self.assertTrue(any(seen))

    @with_unlinked_frames
    def test_signal_handler_sees_free_variables(self) -> None:
        # Linking the root frame for pending work fills in its free variables,
        # and unlinking it again releases them.
        marker = [1]
        spin_with_free_var = make_spin_with_free_var(marker)
        spin_with_free_var(1000)
        self.assertTrue(force_compile(spin_with_free_var))
        self.assertEqual(_get_frame_mode(spin_with_free_var), "lazy_root")
        seen: list[bool] = []

        def handler(signum: int, frame: types.FrameType | None) -> None:
            assert frame is not None
            if frame.f_code is spin_with_free_var.__code__:
                seen.append(frame.f_locals["marker"] is marker)

        closure = spin_with_free_var.__closure__
        assert closure is not None
        refcount = sys.getrefcount(closure[0])
        old = signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, 0.001, 0.001)
        try:
            result = spin_with_free_var(self.ITERATIONS)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
        self.assertEqual(result, spin_reference(self.ITERATIONS))
        self.assertTrue(seen)
        self.assertTrue(all(seen))
        gc.collect()
        self.assertEqual(sys.getrefcount(closure[0]), refcount)

    @with_no_frames
    def test_gil_handoff(self) -> None:
        self.compile_spin()
        stop = threading.Event()

        def other() -> None:
            count = 0
            while not stop.is_set():
                count += 1

        thread = threading.Thread(target=other)
        thread.start()
        try:
            result = spin(self.ITERATIONS)
        finally:
            stop.set()
            thread.join()
        self.assertEqual(result, spin_reference(self.ITERATIONS))

    @with_no_frames
    def test_global_guard_deopt(self) -> None:
        self.assertTrue(force_compile(read_value))
        self.assertEqual(_get_frame_mode(read_value), "lazy_root")
        self.assertEqual(read_value(), [1])
        with value_deleted(), self.assertRaises(NameError):
            read_value()
        self.assertEqual(read_value(), [1])

    @with_no_frames
    def test_deopt_through_inlined_frame(self) -> None:
        self.assertTrue(force_compile(calls_inlined))
        self.assertEqual(_get_frame_mode(calls_inlined), "lazy_root")
        self.assertGreater(cinderx.jit.get_num_inlined_functions(calls_inlined), 0)
        self.assertEqual(calls_inlined(), [1])
        with value_deleted():
            try:
                calls_inlined()
            except NameError as exc:
                frame = innermost_frame(exc)
            else:
                self.fail("expected NameError")
        self.assertIs(frame.f_code, inlined_read_value.__code__)
        caller = frame.f_back
        assert caller is not None
        self.assertIs(caller.f_code, calls_inlined.__code__)
        self.assertEqual(caller_name(caller), "test_deopt_through_inlined_frame")


@skip_unless_jit("Tests JIT frame management")
@passUnless(LAZY_ROOT_SUPPORTED, "Lazy root frames are not supported here")
class HiddenRootFrameTest(unittest.TestCase):
    """Functions that can run arbitrary code link their root frame hidden."""

    def compile(self, func: Callable[..., object]) -> None:
        self.assertTrue(force_compile(func))
        self.assertEqual(_get_frame_mode(func), "hidden_root")

    def tearDown(self) -> None:
        _CALLBACK.clear()

    @with_no_frames
    def test_getframe_reveals_hidden_frames(self) -> None:
        # sys._getframe() reveals hidden frames, including the frame of a
        # hidden function that calls it directly.
        self.compile(own_and_caller_codes)
        self.compile(calls_own_and_caller_codes)
        self.assertEqual(
            calls_own_and_caller_codes(),
            (own_and_caller_codes.__code__, calls_own_and_caller_codes.__code__),
        )

    @with_no_frames
    def test_exception_through_hidden_frame(self) -> None:
        self.compile(calls_int_raiser)
        try:
            calls_int_raiser(1)
        except ValueError as exc:
            frame = innermost_frame(exc)
            tb = exc.__traceback__
        else:
            self.fail("expected ValueError")
        codes = []
        lines = []
        while tb is not None:
            codes.append(tb.tb_frame.f_code)
            lines.append(tb.tb_lineno)
            tb = tb.tb_next
        self.assertEqual(
            codes[-2:], [calls_int_raiser.__code__, raiser.__code__], codes
        )
        # The `return` line, after the def and the assignment.
        self.assertEqual(lines[-2], calls_int_raiser.__code__.co_firstlineno + 2)
        # The raising frame was cleared while calls_int_raiser was still hidden,
        # so CPython linked its f_back past calls_int_raiser.
        self.assertEqual(caller_name(frame), "test_exception_through_hidden_frame")

    @with_no_frames
    def test_deopt_after_call(self) -> None:
        self.compile(call_then_read_unbound)
        try:
            call_then_read_unbound([1])
        except UnboundLocalError as exc:
            frame = innermost_frame(exc)
        else:
            self.fail("expected UnboundLocalError")
        self.assertIs(frame.f_code, call_then_read_unbound.__code__)
        self.assertEqual(frame.f_locals, {"arg": [1]})
        self.assertEqual(caller_name(frame), "test_deopt_after_call")

    @with_no_frames
    def test_frame_object_outlives_call(self) -> None:
        # A callee reveals the frame by asking for it through the traceback of
        # an exception it catches, keeps the frame object, and the hidden
        # function then returns normally.
        self.compile(calls_callback)
        kept: list[types.FrameType] = []

        def callback() -> None:
            try:
                raise KeyError
            except KeyError:
                frame = sys._getframe(1)
                while frame is not None and frame.f_code is not calls_callback.__code__:
                    frame = frame.f_back
                if frame is not None:
                    kept.append(frame)

        _CALLBACK.append(callback)
        self.assertEqual(calls_callback(1), 2)
        for frame in kept:
            self.assertIs(frame.f_code, calls_callback.__code__)

    @with_no_frames
    def test_forced_deopt_from_callee(self) -> None:
        self.compile(calls_callback)
        _CALLBACK.append(lambda: cinderx.jit.disable(deopt_all=True))
        self.assertEqual(calls_callback(1), 2)
        self.assertEqual(calls_callback(2), 3)

    @with_no_frames
    def test_compilation_retired_while_running(self) -> None:
        # The callee retires the hidden function's compiled code, and a full
        # collection frees retired code that no frame is running. The hidden
        # function then returns through its code.
        self.compile(calls_callback)

        def callback() -> None:
            self.assertTrue(cinderx.jit.force_uncompile(calls_callback))
            gc.collect()

        _CALLBACK.append(callback)
        self.assertEqual(calls_callback(1), 2)
        _CALLBACK.clear()
        _CALLBACK.append(lambda: None)
        self.assertEqual(calls_callback(2), 3)

    @functools.partial(
        run_in_fresh_process,
        additional_env={
            "CINDERX_JIT_NO_FRAMES": "1",
            "CINDERX_JIT_RECOMPILE_THRESHOLD": "10",
        },
    )
    def test_recompile_from_hidden_frame(self) -> None:
        # The recompile check in the prologue finds the compilation through
        # the hidden frame, and schedules a background recompile.
        self.compile(calls_len)
        compiled = cinderx.jit.get_compiled_function(calls_len)
        deadline = time.monotonic() + 30
        while cinderx.jit.get_compiled_function(calls_len) is compiled:
            self.assertEqual(calls_len([1, 2]), 2)
            self.assertLess(time.monotonic(), deadline, "never recompiled")
            time.sleep(0.01)
        self.assertEqual(_get_frame_mode(calls_len), "hidden_root")
        self.assertEqual(calls_len([1, 2, 3]), 3)

    def run_spin_calls(
        self, handler: Callable[[int, types.FrameType | None], None]
    ) -> int:
        spin_calls(1000)
        self.compile(spin_calls)
        old = signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, 0.001, 0.001)
        try:
            return spin_calls(LazyRootPeriodicTasksTest.ITERATIONS)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)

    @with_no_frames
    def test_signal_handler_sees_hidden_frame(self) -> None:
        callers: list[types.CodeType] = []
        kept: list[types.FrameType] = []

        def handler(signum: int, frame: types.FrameType | None) -> None:
            assert frame is not None
            callers.append(frame.f_code)
            if len(kept) < 3:
                kept.append(frame)

        result = self.run_spin_calls(handler)
        self.assertEqual(result, spin_reference(LazyRootPeriodicTasksTest.ITERATIONS))
        self.assertIn(spin_calls.__code__, callers)
        for frame in kept:
            self.assertIsNotNone(frame.f_lineno)

    @with_no_frames
    def test_signal_handler_in_c_call(self) -> None:
        # Pending work that runs inside a C function called by the hidden
        # function doesn't reveal its frame, so the handler gets the hidden
        # function's caller as its frame. sys._getframe() reveals it.
        self.compile(sleeps)
        frames: list[types.CodeType] = []
        callers: list[types.CodeType] = []

        def handler(signum: int, frame: types.FrameType | None) -> None:
            assert frame is not None
            frames.append(frame.f_code)
            callers.append(sys._getframe(1).f_code)

        old = signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, 0.01)
        try:
            self.assertEqual(sleeps(0.2), 1)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
        self.assertEqual(
            [code.co_name for code in frames], ["test_signal_handler_in_c_call"]
        )
        self.assertEqual(callers, [sleeps.__code__])

    @with_no_frames
    def test_exception_from_signal_handler(self) -> None:
        class Stop(Exception):
            pass

        def handler(signum: int, frame: types.FrameType | None) -> None:
            raise Stop

        tb: types.TracebackType | None = None
        try:
            self.run_spin_calls(handler)
        except Stop as exc:
            tb = exc.__traceback__
        self.assertIsNotNone(tb, "expected Stop")
        codes = []
        while tb is not None:
            codes.append(tb.tb_frame.f_code)
            tb = tb.tb_next
        self.assertIn(spin_calls.__code__, codes)


def _stack_codes() -> list[types.CodeType]:
    codes = []
    frame = sys._getframe()
    while frame is not None:
        codes.append(frame.f_code)
        frame = frame.f_back
    return codes


if __name__ == "__main__":
    unittest.main()
