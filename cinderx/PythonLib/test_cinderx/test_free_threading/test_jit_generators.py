# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

"""Free-threaded JIT regression tests for generators."""

import sys
import threading
import unittest
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from types import FrameType, GeneratorType
from typing import Any, cast

import cinderx.jit
from cinderx.test_support import run_in_fork


class JITGeneratorTest(unittest.TestCase):
    """Exercises JIT generators shared by concurrently running threads."""

    @run_in_fork
    def test_create_while_replacing_name_and_qualname(self) -> None:
        """A new generator must copy a published function name and qualname."""
        worker_count = 4
        iterations = 2_000
        start = threading.Barrier(worker_count)

        def gen() -> Generator[int, None, None]:
            yield 1

        self.assertTrue(cinderx.jit.force_compile(gen))

        def creator() -> bool:
            start.wait()
            for _ in range(iterations):
                g = cast(GeneratorType[int, None, None], gen())
                names = (g.__name__, g.__qualname__)
                if not all(name.startswith("gen") for name in names):
                    return False
            return True

        @cinderx.jit.jit_suppress
        def renamer(worker: int) -> None:
            start.wait()
            for i in range(iterations):
                gen.__name__ = f"gen_{worker}_{i}"
                gen.__qualname__ = f"gen_q_{worker}_{i}"

        creator_count = worker_count // 2
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            creators = [executor.submit(creator) for _ in range(creator_count)]
            renamers = [
                executor.submit(renamer, worker)
                for worker in range(worker_count - creator_count)
            ]
            self.assertEqual(
                [future.result() for future in creators], [True] * creator_count
            )
            for future in renamers:
                future.result()

    @run_in_fork
    def test_iterate_while_toggling_profiler(self) -> None:
        """Iteration must keep working while the JIT is disabled and re-enabled."""
        consumer_count = 2
        toggles = 50
        stop = threading.Event()

        def gen() -> Generator[int, None, None]:
            yield 1
            yield 2

        def consumer() -> bool:
            while not stop.is_set():
                if sum(gen()) != 3:
                    return False
            return True

        def profiler(frame: FrameType, event: str, arg: Any) -> None:
            pass

        self.assertTrue(cinderx.jit.force_compile(gen))
        self.assertTrue(cinderx.jit.force_compile(consumer))

        with ThreadPoolExecutor(max_workers=consumer_count) as executor:
            consumers = [executor.submit(consumer) for _ in range(consumer_count)]
            try:
                # Installing a profiler disables the JIT and switches JIT
                # generators to a deopting am_send; removing it switches back.
                for _ in range(toggles):
                    sys.setprofile(profiler)
                    sys.setprofile(None)
            finally:
                stop.set()
            self.assertEqual(
                [future.result() for future in consumers], [True] * consumer_count
            )
