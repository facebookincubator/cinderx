# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import platform
import sys
import sysconfig
import types
import unittest
from typing import Callable

from cinderx.jit import _get_frame_mode, _has_lightweight_frames, force_compile
from cinderx.test_support import passUnless, run_in_fresh_process, skip_unless_jit

LAZY_ROOT_SUPPORTED: bool = (
    sys.version_info[:2] == (3, 14)
    and _has_lightweight_frames()
    and not sysconfig.get_config_var("Py_GIL_DISABLED")
    and sys.platform == "linux"
    and platform.machine() in ("x86_64", "aarch64")
)


def with_no_frames(func: Callable[..., None]) -> Callable[..., None]:
    return run_in_fresh_process(func, additional_env={"CINDERX_JIT_NO_FRAMES": "1"})


def with_frames(func: Callable[..., None]) -> Callable[..., None]:
    return run_in_fresh_process(func, additional_env={"CINDERX_JIT_NO_FRAMES": "0"})


def identity(a: object, b: object) -> object:
    return b


def read_unbound(arg: object) -> object:
    value: object
    # pyre-ignore[61]: Deliberately unbound, so reading it deopts.
    return value  # noqa: F821


def calls_len(a: list[int]) -> int:
    return len(a)


def caller_name(frame: types.FrameType) -> str:
    caller = frame.f_back
    assert caller is not None
    return caller.f_code.co_name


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
    def test_function_with_call_keeps_frame(self) -> None:
        self.compile(calls_len)
        self.assertEqual(_get_frame_mode(calls_len), "framed")
        self.assertEqual(calls_len([1, 2]), 2)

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


if __name__ == "__main__":
    unittest.main()
