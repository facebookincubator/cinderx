# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

"""Free-threaded JIT regression tests for list subscripts."""

import dis
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import cast

import cinderx.jit
from cinderx.compiler.static import exec_static
from cinderx.test_support import (
    CinderXTestCase,
    FREE_THREADING_BUILD,
    passUnless,
    run_in_fork,
)


@dataclass(eq=False)
class Marker:
    index: int


class JITListTest(CinderXTestCase):
    def warm_up_list_opcode(
        self,
        read_item: Callable[[list[str]], str],
    ) -> None:
        values = ["w"]
        cinderx.jit.jit_suppress(read_item)
        for _ in range(100):
            read_item(values)
        cinderx.jit.jit_unsuppress(read_item)
        opnames = {
            instruction.opname
            for instruction in dis.get_instructions(read_item, adaptive=True)
        }
        self.assertIn("BINARY_OP_SUBSCR_LIST_INT", opnames)

    def exercise_concurrent_access(
        self,
        read_item: Callable[[list[str]], str],
    ) -> None:
        worker_count = 10
        reader_count = worker_count // 2
        writer_count = worker_count - reader_count
        iterations = 10_000
        start = threading.Barrier(worker_count)
        values = ["w"]

        @cinderx.jit.jit_suppress
        def reader() -> bool:
            start.wait()
            for _ in range(iterations):
                if not read_item(values).startswith("w"):
                    return False
            return True

        @cinderx.jit.jit_suppress
        def writer(prefix: str) -> None:
            start.wait()
            for i in range(iterations):
                values[0] = f"w{prefix}_{i}"

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            reader_futures = [executor.submit(reader) for _ in range(reader_count)]
            writer_futures = [
                executor.submit(writer, str(worker)) for worker in range(writer_count)
            ]

            self.assertEqual(
                [future.result() for future in reader_futures],
                [True] * reader_count,
            )
            for future in writer_futures:
                future.result()

        self.assertTrue(values[0].startswith("w"))

    @run_in_fork
    def test_concurrent_static_python_subscript(self) -> None:
        """Read with compiled Static Python while other threads replace items."""
        namespace: dict[str, object] = {}
        exec_static(
            "from __static__ import int64\n"
            "def read_at(l: list, i: int64) -> str:\n"
            "    return l[i]\n",
            namespace,
            namespace,
        )
        read_at = cast(Callable[[list[str], int], str], namespace["read_at"])
        self.assertTrue(cinderx.jit.force_compile(read_at))
        self.exercise_concurrent_access(lambda values: read_at(values, 0))

    def read_while_resizing(self, resize: Callable[[list[object]], None]) -> None:
        """Read index 6 and -1 with compiled Static Python while lists resize.

        Each list starts as Marker(0)..Marker(7) or Marker(0)..Marker(3), and
        `resize` turns it into the other one.  A read returns the marker at the
        index it asked for in either shape, or raises IndexError.
        """
        namespace: dict[str, object] = {}
        exec_static(
            "from __static__ import int64\n"
            "def read_at(l: list, i: int64) -> object:\n"
            "    return l[i]\n",
            namespace,
            namespace,
        )
        read_at = cast(Callable[[list[object], int], object], namespace["read_at"])
        self.assertTrue(cinderx.jit.force_compile(read_at))
        reader_count = 4
        start = threading.Barrier(reader_count + 1)
        stop = threading.Event()
        current: list[list[object]] = [[Marker(i) for i in range(8)]]
        progress: list[int] = [0] * reader_count

        def reader(index: int) -> int:
            start.wait()
            reads = 0
            while not stop.is_set():
                values = current[0]
                for index_, expected in ((6, {6}), (-1, {3, 7})):
                    try:
                        item = read_at(values, index_)
                    except IndexError:
                        continue
                    self.assertIsInstance(item, Marker)
                    self.assertIn(cast(Marker, item).index, expected)
                reads += 1
                progress[index] = reads
            return reads

        readers: list[Future[int]] = []

        def resizer() -> None:
            start.wait()
            # Run for a fixed time so readers get scheduled on GIL builds too.
            deadline = time.monotonic() + 1.0
            while True:
                values: list[object] = [Marker(i) for i in range(8)]
                current[0] = values
                resize(values)
                if time.monotonic() < deadline:
                    continue
                if all(progress):
                    break
                # A reader finishing before stop is set means it failed.
                if any(future.done() for future in readers):
                    break
            stop.set()

        with ThreadPoolExecutor(max_workers=reader_count + 1) as executor:
            readers = [executor.submit(reader, index) for index in range(reader_count)]
            executor.submit(resizer).result()
            for future in readers:
                self.assertGreater(future.result(), 0)

    @run_in_fork
    def test_static_python_subscript_with_narrow_index(self) -> None:
        """Compiled reads with every signed index width match `list.__getitem__`."""
        codestr = "from __static__ import int8, int16, int32, int64\n"
        widths = ("int8", "int16", "int32", "int64")
        for width in widths:
            codestr += (
                f"def get_{width}(l: list, i: int) -> object:\n"
                f"    return l[{width}(i)]\n"
            )
        namespace: dict[str, object] = {}
        exec_static(codestr, namespace, namespace)
        values: list[object] = [Marker(i) for i in range(300)]
        short: list[object] = values[:100]
        for width in widths:
            compiled = cast(
                Callable[[list[object], int], object], namespace[f"get_{width}"]
            )
            self.assertTrue(cinderx.jit.force_compile(compiled))
            for index in (-1, -3, 5, 127):
                self.assertIs(compiled(values, index), values[index], (width, index))
            with self.assertRaises(IndexError):
                compiled(short, -101)
            with self.assertRaises(IndexError):
                compiled(short, 100)

    @run_in_fork
    def test_static_python_subscript_while_list_shrinks(self) -> None:
        """A read can find the index in range and then lose the item."""

        def shrink(values: list[object]) -> None:
            del values[4:]

        self.read_while_resizing(shrink)

    @run_in_fork
    def test_static_python_subscript_while_list_grows(self) -> None:
        """A read can find the index out of range and then find the item."""

        def grow(values: list[object]) -> None:
            del values[4:]
            values.extend([Marker(i) for i in range(4, 8)])

        self.read_while_resizing(grow)

    @run_in_fork
    def test_concurrent_subscript_without_specialized_opcodes(self) -> None:
        """Keep generic HIR when compiling an adaptive list opcode."""
        cinderx.jit.disable_specialized_opcodes()

        def read_item(values: list[str]) -> str:
            return values[0]

        self.warm_up_list_opcode(read_item)
        self.assertHIROpcodes(
            read_item,
            present=["BinaryOp"],
            absent=["ListSubscr", "LoadArrayItem"],
        )

        self.exercise_concurrent_access(read_item)

    @passUnless(FREE_THREADING_BUILD, "requires free-threaded build")
    @run_in_fork
    def test_concurrent_subscript_with_simplify(self) -> None:
        """Use the owned-reference ListSubscr path for exact lists."""
        cinderx.jit.enable_specialized_opcodes()

        def read_item(values: list[str]) -> str:
            return values[0]

        self.warm_up_list_opcode(read_item)
        self.assertHIROpcodes(
            read_item,
            present=["ListSubscr"],
            absent=["LoadArrayItem"],
        )

        self.exercise_concurrent_access(read_item)
