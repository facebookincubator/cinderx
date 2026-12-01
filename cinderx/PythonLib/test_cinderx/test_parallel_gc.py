# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-unsafe

import gc
import importlib
import os
import signal
import sys
import threading
import tracemalloc
import unittest
import warnings
import weakref
from typing import Callable
from unittest.mock import patch

try:
    _testcapi = importlib.import_module("_testcapi")
except ImportError:
    _testcapi = None

import cinderx
import cinderx.jit
from cinderx.test_support import (
    has_cpython_test_package,
    is_sanitizer_build,
    passIf,
    passUnless,
    run_in_fresh_process,
)

if has_cpython_test_package():
    # pyrefly: ignore [missing-import]
    import test.test_gc as test_gc_module
else:
    test_gc_module = None


def _restore_parallel_gc(settings: dict[str, int] | None) -> None:
    cinderx.disable_parallel_gc()
    if settings is not None:
        cinderx.enable_parallel_gc(
            settings["min_generation"],
            settings["num_threads"],
        )


@passUnless(cinderx.has_parallel_gc(), "Testing the Parallel GC")
class ParallelGCAPITests(unittest.TestCase):
    def setUp(self) -> None:
        self.old_par_gc_settings = cinderx.get_parallel_gc_settings()
        cinderx.disable_parallel_gc()

    def tearDown(self) -> None:
        _restore_parallel_gc(self.old_par_gc_settings)

    def test_get_settings_when_disabled(self) -> None:
        self.assertEqual(cinderx.get_parallel_gc_settings(), None)

    def test_get_settings_when_enabled(self) -> None:
        cinderx.enable_parallel_gc(2, 8)
        settings = cinderx.get_parallel_gc_settings()
        expected = {
            "min_generation": 2,
            "num_threads": 8,
        }
        self.assertEqual(settings, expected)

    def test_set_invalid_generation(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid generation"):
            cinderx.enable_parallel_gc(4, 8)

    def test_set_invalid_num_threads(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid num_threads"):
            cinderx.enable_parallel_gc(2, -1)


NUM_CYCLES = 1000
PARALLEL_SETTINGS = {"min_generation": 0, "num_threads": 4}


def _make_cycles() -> None:
    for _ in range(NUM_CYCLES):
        cycle: list[object] = []
        cycle.append(cycle)


def _enable_parallel_gc_and_disable_automatic_gc() -> None:
    # Keep automatic collections from collecting the cycles first.
    gc.disable()
    _restore_parallel_gc(PARALLEL_SETTINGS)


def _collect_calling_on_start(func: Callable[[], None]) -> int:
    def callback(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            func()

    gc.callbacks.append(callback)
    try:
        _make_cycles()
        return gc.collect()
    finally:
        gc.callbacks.remove(callback)


class DisablesParallelGCOnWrite:
    def write(self, s: str) -> int:
        cinderx.disable_parallel_gc()
        return len(s)

    def flush(self) -> None:
        pass


class DisablesParallelGCOnDel:
    def __init__(self) -> None:
        self.cycle: object = self

    def __del__(self) -> None:
        cinderx.disable_parallel_gc()


# Python code run by a collection (gc.callbacks, gc.DEBUG_STATS output,
# finalizers) changes the parallel GC settings. Each test runs in a fresh
# process so that a crash is reported as a failure and leaves no settings
# behind.
@passUnless(cinderx.has_parallel_gc(), "Testing the Parallel GC")
class ParallelGCSettingsChangedDuringCollectionTest(unittest.TestCase):
    @run_in_fresh_process
    def test_disable_from_start_callback(self) -> None:
        _enable_parallel_gc_and_disable_automatic_gc()
        collected = _collect_calling_on_start(cinderx.disable_parallel_gc)

        self.assertGreaterEqual(collected, NUM_CYCLES)
        self.assertIsNone(cinderx.get_parallel_gc_settings())

    @run_in_fresh_process
    def test_reenable_from_start_callback(self) -> None:
        def reenable() -> None:
            cinderx.disable_parallel_gc()
            cinderx.enable_parallel_gc(0, 2)

        _enable_parallel_gc_and_disable_automatic_gc()
        collected = _collect_calling_on_start(reenable)

        self.assertGreaterEqual(collected, NUM_CYCLES)
        self.assertEqual(
            cinderx.get_parallel_gc_settings(),
            {"min_generation": 0, "num_threads": 2},
        )
        _make_cycles()
        self.assertGreaterEqual(gc.collect(), NUM_CYCLES)

    @run_in_fresh_process
    def test_disable_from_debug_stats_write(self) -> None:
        _enable_parallel_gc_and_disable_automatic_gc()
        _make_cycles()
        with patch("sys.stderr", DisablesParallelGCOnWrite()):
            gc.set_debug(gc.DEBUG_STATS)
            try:
                collected = gc.collect()
            finally:
                gc.set_debug(0)

        self.assertGreaterEqual(collected, NUM_CYCLES)
        self.assertIsNone(cinderx.get_parallel_gc_settings())

    @run_in_fresh_process
    def test_disable_from_finalizer(self) -> None:
        _enable_parallel_gc_and_disable_automatic_gc()
        DisablesParallelGCOnDel()
        _make_cycles()

        collected = gc.collect()

        self.assertGreaterEqual(collected, NUM_CYCLES + 1)
        self.assertIsNone(cinderx.get_parallel_gc_settings())

    @run_in_fresh_process
    def test_collect_after_enabling_thread_exited(self) -> None:
        thread = threading.Thread(target=_enable_parallel_gc_and_disable_automatic_gc)
        thread.start()
        thread.join()
        _make_cycles()

        self.assertGreaterEqual(gc.collect(), NUM_CYCLES)


@passUnless(cinderx.has_parallel_gc(), "Testing the Parallel GC")
class ParallelGCWorkStealingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.old_par_gc_settings = cinderx.get_parallel_gc_settings()
        cinderx.disable_parallel_gc()

    def tearDown(self) -> None:
        _restore_parallel_gc(self.old_par_gc_settings)

    def test_collect_while_mark_deques_grow(self) -> None:
        # Enough live objects that a worker's mark deque outgrows its initial
        # 4096 slots while the other workers steal from it. The ordering this
        # depends on is only observable on weakly ordered CPUs or under TSAN.
        cinderx.enable_parallel_gc(0, 32)
        # An automatic collection would find some of the cycles before the
        # explicit one does.
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        live = [[i] for i in range(20000)]
        for _ in range(20):
            for _ in range(2000):
                cycle = []
                cycle.append(cycle)
            del cycle
            self.assertGreaterEqual(gc.collect(), 2000)
        self.assertEqual([item[0] for item in live], list(range(20000)))


@passUnless(cinderx.has_parallel_gc(), "Testing the Parallel GC")
class ParallelGCForkTest(unittest.TestCase):
    # TSAN does not let the child of a multi-threaded fork start threads.
    @passIf(is_sanitizer_build(), "the child cannot start threads")
    def test_collect_in_child_forked_from_another_thread(self) -> None:
        # The child's workers must not use the thread state of the parent's
        # main thread, which does not survive the fork.
        self.addCleanup(_restore_parallel_gc, cinderx.get_parallel_gc_settings())
        _restore_parallel_gc(PARALLEL_SETTINGS)
        statuses: list[int] = []

        def fork_and_collect() -> None:
            pid = os.fork()
            if pid == 0:
                signal.alarm(30)
                _make_cycles()
                gc.collect()
                os._exit(0)
            statuses.append(os.waitpid(pid, 0)[1])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            thread = threading.Thread(target=fork_and_collect)
            thread.start()
            thread.join()

        self.assertEqual([os.waitstatus_to_exitcode(s) for s in statuses], [0])


@passUnless(cinderx.has_parallel_gc(), "Testing the Parallel GC")
class ParallelGCWorkerStartFailureTest(unittest.TestCase):
    @passUnless(sys.platform == "linux", "requires RLIMIT_NPROC")
    @run_in_fresh_process
    def test_collect_when_workers_cannot_start(self) -> None:
        import resource

        _enable_parallel_gc_and_disable_automatic_gc()
        resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
        try:
            threading.Thread(target=lambda: None).start()
        except RuntimeError:
            pass
        else:
            self.skipTest("the process limit does not apply to this user")
        _make_cycles()

        self.assertGreaterEqual(gc.collect(), NUM_CYCLES)
        self.assertEqual(cinderx.get_parallel_gc_settings(), PARALLEL_SETTINGS)

    @passIf(_testcapi is None, "requires _testcapi")
    @run_in_fresh_process
    def test_collect_when_some_workers_cannot_start(self) -> None:
        assert _testcapi is not None
        _enable_parallel_gc_and_disable_automatic_gc()
        live: list[object] = [[]]
        # Fail one allocation at a time. On 3.12 starting a worker allocates,
        # so this makes the first, a middle or the last worker fail to start
        # after the others started.
        for failing_allocation in range(16):
            _make_cycles()
            _testcapi.set_nomemory(failing_allocation, failing_allocation + 1)
            try:
                collected = gc.collect()
            except MemoryError:
                continue
            finally:
                _testcapi.remove_mem_hooks()
            self.assertGreaterEqual(collected, NUM_CYCLES)

        self.assertEqual(live, [[]])
        self.assertEqual(cinderx.get_parallel_gc_settings(), PARALLEL_SETTINGS)


class Referent:
    pass


def _run_with_failing_queues(
    mode: str,
) -> Callable[[Callable[..., None]], Callable[..., None]]:
    # Debug builds of the parallel GC read this when it is enabled: "grow"
    # makes every work queue growth fail, "enable" makes the initial queue
    # allocations fail.
    def decorate(func: Callable[..., None]) -> Callable[..., None]:
        return run_in_fresh_process(
            func, additional_env={"CINDERX_PARALLEL_GC_TEST_FAIL_QUEUES": mode}
        )

    return decorate


@passUnless(cinderx.has_parallel_gc(), "Testing the Parallel GC")
class ParallelGCAllocationFailureTest(unittest.TestCase):
    @passUnless(hasattr(sys, "gettotalrefcount"), "needs a debug build")
    @_run_with_failing_queues("grow")
    def test_collect_when_mark_queue_cannot_grow(self) -> None:
        _enable_parallel_gc_and_disable_automatic_gc()
        # Marking from this list pushes its items on one worker's queue faster
        # than other workers steal them, so the queue has to grow. Each item
        # holds an object that is reachable only through it; a collection that
        # missed it would clear the weak reference to it.
        items = [[Referent()] for _ in range(50_000)]
        refs = [weakref.ref(item[0]) for item in items]
        for _ in range(3):
            _make_cycles()
            self.assertGreaterEqual(gc.collect(), NUM_CYCLES)

        self.assertTrue(all(ref() is not None for ref in refs))

    @passUnless(hasattr(sys, "gettotalrefcount"), "needs a debug build")
    @_run_with_failing_queues("enable")
    def test_enable_when_queues_cannot_be_allocated(self) -> None:
        with self.assertRaises(MemoryError):
            cinderx.enable_parallel_gc(0, 4)

        self.assertIsNone(cinderx.get_parallel_gc_settings())
        _make_cycles()
        self.assertGreaterEqual(gc.collect(), NUM_CYCLES)

    @run_in_fresh_process
    def test_collect_with_tracemalloc(self) -> None:
        # Queue growth runs on worker threads, which must not call allocator
        # hooks that need the GIL.
        tracemalloc.start()
        _enable_parallel_gc_and_disable_automatic_gc()
        items = [[] for _ in range(50_000)]
        _make_cycles()

        self.assertGreaterEqual(gc.collect(), NUM_CYCLES)
        self.assertEqual(len(items), 50_000)


# Run all the GC tests with parallel GC enabled


if test_gc_module is not None:

    @passUnless(cinderx.has_parallel_gc(), "Testing the Parallel GC")
    class ParallelGCTests(test_gc_module.GCTests):
        @passIf(cinderx.jit.is_enabled(), "Implementation detail of the interpreter")
        def test_frame(self) -> None:
            pass

        @passIf(cinderx.jit.is_enabled(), "Implementation detail of the interpreter")
        def test_get_objects_arguments(self) -> None:
            pass

        def test_get_count(self) -> None:
            background_compile = cinderx.jit.get_background_compile()
            try:
                cinderx.jit.background_compile(False)
                cinderx.jit.wait_for_background_compiles()
                super().test_get_count()
            finally:
                cinderx.jit.background_compile(background_compile)

    if cinderx.has_parallel_gc():

        class ParallelGCCallbackTests(test_gc_module.GCCallbackTests):
            # Tests implementation details of serial collector
            def test_refcount_errors(self) -> None:
                # necessary for tearDown to succeed
                self.visit = None

    @passUnless(cinderx.has_parallel_gc(), "Testing the Parallel GC")
    class ParallelGCFinalizationTests(test_gc_module.PythonFinalizationTests):
        pass


OLD_PAR_GC_SETTINGS: dict[str, int] | None = None


def setUpModule() -> None:
    if test_gc_module is not None:
        test_gc_module.setUpModule()

    global OLD_PAR_GC_SETTINGS
    OLD_PAR_GC_SETTINGS = cinderx.get_parallel_gc_settings()
    try:
        cinderx.enable_parallel_gc(0, 8)
    except RuntimeError:
        # Parallel GC isn't available on this build
        pass
    except MemoryError:
        # CINDERX_PARALLEL_GC_TEST_FAIL_QUEUES=enable
        pass


def tearDownModule() -> None:
    if test_gc_module is not None:
        test_gc_module.tearDownModule()

    _restore_parallel_gc(OLD_PAR_GC_SETTINGS)


if __name__ == "__main__":
    unittest.main()
