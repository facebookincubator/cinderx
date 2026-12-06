# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import sys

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
