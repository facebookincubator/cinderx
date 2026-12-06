# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import sys
from collections.abc import Callable

import cinderx.jit
from cinderx.test_support import run_in_fork, skip_unless_jit

from .common import StaticTestBase


class SequenceTests(StaticTestBase):
    def test_exact_list_int_index_sequence_get_set(self) -> None:
        codestr = """
            def f(x: int) -> int:
                l = [0, 1, 2]
                l[0] = x
                return l[0]
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.f, "SEQUENCE_GET")
            self.assertInBytecode(mod.f, "SEQUENCE_SET")
            self.assertEqual(mod.f(2), 2)

    def test_list_store_out_of_range_keeps_value_alive(self) -> None:
        codestr = """
            from __static__ import int64

            def f(l: list, i: int64, v: object) -> None:
                l[i] = v
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.f, "SEQUENCE_SET")
            v = object()
            # Extra references keep v alive if a failed store over-releases it.
            extra_refs = [v] * 4
            with self.assertRaises(IndexError):
                mod.f([], 5, v)
            refcount = sys.getrefcount(v)
            with self.assertRaises(IndexError):
                mod.f([], 5, v)
            self.assertEqual(sys.getrefcount(v), refcount)
            del extra_refs

    def test_list_subclass_int_index(self) -> None:
        codestr = """
            from typing import List

            def f(l: List[int]) -> int:
                l[1] = 3
                return l[0]
        """
        with self.in_module(codestr) as mod:
            self.assertNotInBytecode(mod.f, "SEQUENCE_GET")
            self.assertNotInBytecode(mod.f, "SEQUENCE_SET")
            li = [1, 2]
            self.assertEqual(mod.f(li), 1)
            self.assertEqual(li, [1, 3])

            class MyList(list):
                def __getitem__(self, idx):
                    return super().__getitem__(idx) * 10

                def __setitem__(self, idx, val):
                    super().__setitem__(idx, val + 1)

            myl = MyList([1, 2])
            self.assertEqual(mod.f(myl), 10)
            self.assertEqual(list(myl), [1, 4])

    def test_negative_index(self) -> None:
        codestr = """
            def f() -> int:
                l = [0, 1, 2]
                l[-1] = 3
                return l[-1]
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.f, "SEQUENCE_GET")
            self.assertInBytecode(mod.f, "SEQUENCE_SET")
            self.assertEqual(mod.f(), 3)

    @run_in_fork
    @skip_unless_jit("Tests the JIT's sequence bounds check")
    def test_jitted_index_below_negative_length(self) -> None:
        codestr = """
            from __static__ import Array, int64

            def get_list(l: list[int], i: int64) -> int:
                return l[i]

            def set_list(l: list[int], i: int64) -> None:
                l[i] = 3

            def get_array(a: Array[int64], i: int64) -> int64:
                return a[i]

            def set_array(a: Array[int64], i: int64) -> None:
                a[i] = 3

            def make_array() -> Array[int64]:
                a = Array[int64](3)
                a[0] = 10
                a[1] = 11
                a[2] = 12
                return a
        """
        with self.in_module(codestr) as mod:
            # Building the Array in JIT-compiled code trips a separate
            # loadFunctionIndirect use-after-free.
            cinderx.jit.jit_suppress(mod.make_array)
            for f, opname, make_seq, msg in (
                (mod.get_list, "SEQUENCE_GET", lambda: [10, 11, 12], "list index"),
                # The interpreter says "list assignment index" here.
                (
                    mod.set_list,
                    "SEQUENCE_SET",
                    lambda: [10, 11, 12],
                    "list (assignment )?index",
                ),
                (mod.get_array, "SEQUENCE_GET", mod.make_array, "array index"),
                (mod.set_array, "SEQUENCE_SET", mod.make_array, "array index"),
            ):
                self.assertInBytecode(f, opname)
                self.assertTrue(cinderx.jit.force_compile(f), f.__name__)
                for i in (3, -4, -6):
                    with self.assertRaisesRegex(
                        IndexError, f"^{msg} out of range$", msg=f"{f.__name__}({i})"
                    ):
                        f(make_seq(), i)
                seq = make_seq()
                if opname == "SEQUENCE_GET":
                    self.assertEqual(f(seq, -3), 10)
                else:
                    f(seq, -3)
                    self.assertEqual(list(seq), [3, 11, 12])

    @run_in_fork
    @skip_unless_jit("Tests the JIT's sequence bounds check")
    def test_jitted_str_index_below_negative_length(self) -> None:
        # Not Static Python: the JIT lowers a str subscript with a known int
        # index to the same bounds check.
        def f(x: list[int]) -> str:
            return "abc"[len(x) - 7]

        self.assertTrue(cinderx.jit.force_compile(f))
        for x in ([0, 0, 0], [0]):
            with self.assertRaisesRegex(
                IndexError, "^string index out of range$", msg=f"index {len(x) - 7}"
            ):
                f(x)

    @run_in_fork
    @skip_unless_jit("Tests the JIT's sequence bounds check")
    def test_jitted_bounds_errors_match_interpreter(self) -> None:
        codestr = """
            from __static__ import Array, int64

            def get_list(l: list[int], i: int64) -> int:
                return l[i]

            def get_array(a: Array[int64], i: int64) -> int64:
                return a[i]

            def set_array(a: Array[int64], i: int64) -> None:
                a[i] = 3

            def make_array() -> Array[int64]:
                return Array[int64](3)
        """
        names = ("get_list", "get_array", "set_array")

        def get_str(x: list[int]) -> str:
            return "abc"[len(x) - 7]

        def get_str_interp(x: list[int]) -> str:
            return "abc"[len(x) - 7]

        def index_error(f: Callable[..., object], *args: object) -> str:
            with self.assertRaises(IndexError) as cm:
                f(*args)
            return str(cm.exception)

        # List stores are left out: the interpreter says "list assignment
        # index", while the JIT reports the runtime's error for a load.
        with self.in_module(codestr) as interp, self.in_module(codestr) as jitted:
            for name in (*names, "make_array"):
                cinderx.jit.jit_suppress(getattr(interp, name))
            cinderx.jit.jit_suppress(jitted.make_array)
            cinderx.jit.jit_suppress(get_str_interp)
            self.assertTrue(cinderx.jit.force_compile(get_str))
            for name in names:
                f = getattr(jitted, name)
                self.assertTrue(cinderx.jit.force_compile(f), name)
            for i in (3, -4, -6):
                for name, make_seq in (
                    ("get_list", lambda m: [10, 11, 12]),
                    ("get_array", lambda m: m.make_array()),
                    ("set_array", lambda m: m.make_array()),
                ):
                    self.assertEqual(
                        index_error(getattr(jitted, name), make_seq(jitted), i),
                        index_error(getattr(interp, name), make_seq(interp), i),
                        f"{name}({i})",
                    )
            for x in ([0, 0, 0], [0]):
                self.assertEqual(
                    index_error(get_str, x),
                    index_error(get_str_interp, x),
                    f"get_str index {len(x) - 7}",
                )
