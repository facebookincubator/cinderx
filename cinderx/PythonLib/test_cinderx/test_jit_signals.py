# Copyright (c) Meta Platforms, Inc. and affiliates.

import signal
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType

import cinderx.jit
from cinderx.test_support import passUnless, run_in_fresh_process


def _spin(
    state: dict[str, bool], cleanup: list[tuple[str, int, int]]
) -> tuple[int, int]:
    iterations = 0
    total = 7
    try:
        # No Python calls in the loop: delivery depends on the eval breaker.
        while state["running"]:
            iterations += 1
            total += 3
    finally:
        cleanup.append(("inner", iterations, total))
    return iterations, total


def _caller(
    state: dict[str, bool], cleanup: list[tuple[str, int, int]]
) -> tuple[int, int]:
    try:
        return _spin(state, cleanup)
    finally:
        cleanup.append(("outer", 0, 0))


@contextmanager
def _alarm(handler: Callable[[int, FrameType | None], None]) -> Iterator[None]:
    previous = signal.signal(signal.SIGVTALRM, handler)
    try:
        # CPU time avoids firing while the process is descheduled before _spin.
        signal.setitimer(signal.ITIMER_VIRTUAL, 0.05)
        yield
    finally:
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)
        signal.signal(signal.SIGVTALRM, previous)


@passUnless(hasattr(signal, "ITIMER_VIRTUAL"), "requires POSIX interval timers")
class JitSignalsTest(unittest.TestCase):
    def _compile_targets(self) -> None:
        cinderx.jit.enable()
        cinderx.jit.background_compile(False)
        cinderx.jit.disable_hir_inliner()
        for target in (_spin, _caller):
            cinderx.jit.force_uncompile(target)
            cinderx.jit.force_compile(target)
            self.assertTrue(cinderx.jit.is_jit_compiled(target))
        self.assertEqual(cinderx.jit.get_num_inlined_functions(_caller), 0)

    @run_in_fresh_process
    def test_signal_delivered_in_compiled_loop(self) -> None:
        self._compile_targets()
        state = {"running": True}
        cleanup: list[tuple[str, int, int]] = []
        received: list[int] = []

        def handler(signum: int, frame: FrameType | None) -> None:
            self.assertIsNotNone(frame)
            self.assertIs(frame.f_code, _spin.__code__)
            received.append(signum)
            state["running"] = False

        with _alarm(handler):
            iterations, total = _spin(state, cleanup)

        self.assertEqual(received, [signal.SIGVTALRM])
        self.assertGreater(iterations, 0)
        self.assertEqual(total, 7 + 3 * iterations)
        self.assertEqual(cleanup, [("inner", iterations, total)])

    @run_in_fresh_process
    def test_handler_exception_unwinds_compiled_frames(self) -> None:
        self._compile_targets()
        cleanup: list[tuple[str, int, int]] = []
        error = KeyboardInterrupt("signal interrupted compiled loop")

        def handler(signum: int, frame: FrameType | None) -> None:
            self.assertEqual(signum, signal.SIGVTALRM)
            self.assertIsNotNone(frame)
            self.assertIs(frame.f_code, _spin.__code__)
            raise error

        with _alarm(handler), self.assertRaises(KeyboardInterrupt) as raised:
            _caller({"running": True}, cleanup)

        self.assertIs(raised.exception, error)
        self.assertEqual([entry[0] for entry in cleanup], ["inner", "outer"])
        _, iterations, total = cleanup[0]
        self.assertGreater(iterations, 0)
        self.assertEqual(total, 7 + 3 * iterations)

    @run_in_fresh_process
    def test_handler_disables_jit_with_active_compiled_frames(self) -> None:
        self._compile_targets()
        state = {"running": True}
        cleanup: list[tuple[str, int, int]] = []

        def handler(signum: int, frame: FrameType | None) -> None:
            self.assertEqual(signum, signal.SIGVTALRM)
            self.assertIsNotNone(frame)
            self.assertIs(frame.f_code, _spin.__code__)
            cinderx.jit.disable(deopt_all=True)
            state["running"] = False

        with _alarm(handler):
            iterations, total = _caller(state, cleanup)

        self.assertFalse(cinderx.jit.is_enabled())
        for target in (_spin, _caller):
            self.assertFalse(cinderx.jit.is_jit_compiled(target))
        self.assertGreater(iterations, 0)
        self.assertEqual(total, 7 + 3 * iterations)
        self.assertEqual(cleanup, [("inner", iterations, total), ("outer", 0, 0)])

        cinderx.jit.enable()
        for target in (_spin, _caller):
            self.assertTrue(cinderx.jit.is_jit_compiled(target))
        self.assertEqual(_caller({"running": False}, []), (0, 7))
