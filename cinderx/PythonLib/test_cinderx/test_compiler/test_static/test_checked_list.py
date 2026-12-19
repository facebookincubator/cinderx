# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import __static__
from __static__ import CheckedList

import ctypes
import sys
from collections.abc import Iterator
from unittest.mock import patch

import cinderx.jit
from cinderx.static import SEQ_CHECKED_LIST, SEQ_SUBSCR_UNCHECKED

from .common import bad_ret_type, StaticTestBase, type_mismatch


class CheckedListTests(StaticTestBase):
    def test_checked_list(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.append(1)
        self.assertEqual(repr(x), "[1]")
        # pyrefly: ignore [unsupported-operation]
        self.assertEqual(CheckedList[int].__module__, "__static__")

    def test_checked_list_forward_reference(self) -> None:
        codestr = """
            from __static__ import CheckedList

            def f() -> None:
                CheckedList[T]()

            try:
                f()
            except AttributeError as exc:
                error = str(exc)

            class T:
                pass

            f()
        """
        with self.in_strict_module(codestr) as mod:
            self.assertIn("has no attribute 'T'", mod.error)

    def test_checked_list_append_bad_type(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        # No error
        x.append(42)
        self.assertEqual(x[0], 42)
        with self.assertRaisesRegex(TypeError, "int"):
            # pyrefly: ignore [bad-argument-type]
            x.append("A")

    def test_checked_list_free_list(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        t1 = CheckedList[str]
        # pyrefly: ignore [unsupported-operation]
        t2 = CheckedList[str]
        x = t1()
        x_id1 = id(x)
        del x
        x = t2()
        x_id2 = id(x)
        self.assertEqual(x_id1, x_id2)

    def test_checked_list_insert(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.insert(0, 12)
        x.insert(0, 23)
        self.assertEqual(repr(x), "[23, 12]")
        with self.assertRaisesRegex(TypeError, "argument 2 expected int"):
            # pyrefly: ignore [bad-argument-type]
            x.insert(1, "ASD")

    def test_checked_list_extend_huge_length_hint(self) -> None:
        class HugeLengthHint:
            def __iter__(self) -> Iterator[int]:
                return iter(range(64))

            def __length_hint__(self) -> int:
                return 2**61

        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1])
        with self.assertRaises(MemoryError):
            x.extend(HugeLengthHint())
        self.assertEqual(repr(x), "[1]")

    def test_checked_list_inplace_repeat(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2])
        x *= 2
        self.assertEqual(repr(x), "[1, 2, 1, 2]")
        # pyrefly: ignore [unsupported-operation]
        y = CheckedList[int]([1])
        with self.assertRaises(MemoryError):
            y *= 2**61 + 1
        self.assertEqual(repr(y), "[1]")

    def test_checked_list_reversed(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.append(12)
        x.append(23)
        y = x.__reversed__()
        # TASK(T96351329): This should be a generic CheckedList_reverseiterator[int].
        self.assertEqual(repr(type(y)), "<class '_static.list_reverseiterator'>")
        self.assertEqual(repr(list(y)), "[23, 12]")

    def test_checked_list_sizeof(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.append(12)
        x.append(23)
        # Ensure that the list is a reasonable size, and that the `__sizeof__` call succeeds.
        self.assertGreater(x.__sizeof__(), 20)
        self.assertLess(x.__sizeof__(), 100)

    def test_checked_list_clear(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.append(12)
        x.append(23)
        self.assertEqual(repr(x), "[12, 23]")
        x.clear()
        self.assertEqual(repr(x), "[]")
        self.assertEqual(str(type(x)), "<class '__static__.chklist[int]'>")

    def test_checked_list_concat_repeat_and_self_slice(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2])
        self.assertEqual(x + [3], [1, 2, 3])
        self.assertEqual(x * 2, [1, 2, 1, 2])
        x[0:1] = x
        self.assertEqual(repr(x), "[1, 2, 2]")
        # Free-threaded release builds corrupt the heap silently here; the
        # repeated large results make the damage visible in their contents.
        for _ in range(100):
            self.assertEqual(sum(x + list(range(10000))), 5 + 49995000)
            self.assertEqual(sum(x * 1000), 5000)

    def test_checked_list_copy(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.append(12)
        x.append(23)
        self.assertEqual(repr(x), "[12, 23]")
        y = x.copy()
        y.append(34)
        self.assertEqual(repr(x), "[12, 23]")
        self.assertEqual(repr(y), "[12, 23, 34]")
        self.assertEqual(str(type(y)), "<class '__static__.chklist[int]'>")

        # Test that the copy is shallow.
        class C:
            x: int = 0

        # pyrefly: ignore [unsupported-operation]
        clist = CheckedList[C]()
        clist.append(C())
        clist_copy = clist.copy()
        self.assertEqual(clist[0].x, 0)
        clist_copy[0].x = 1
        self.assertEqual(clist[0].x, 1)

    def test_checked_list_extend(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.append(3)
        x.extend([1, 2])
        self.assertEqual(repr(x), "[3, 1, 2]")
        self.assertEqual(repr(type(x)), "<class '__static__.chklist[int]'>")

    def test_checked_list_extend_type_error(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.append(3)
        with self.assertRaisesRegex(TypeError, r"bad value 'str' for chklist\[int\]"):
            # pyrefly: ignore [bad-argument-type]
            x.extend([1, "hi"])
        # Ensure that we leave the CheckedList in its old state when extend fails.
        self.assertEqual(repr(x), "[3]")

    def test_checked_list_extend_with_non_list(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        d: dict[int | str, int] = {1: 2, 2: 3}
        # pyrefly: ignore [bad-argument-type]
        x.extend(d.keys())
        self.assertEqual(repr(x), "[1, 2]")
        d["a"] = 4
        with self.assertRaisesRegex(TypeError, r"bad value 'str' for chklist\[int\]"):
            # pyrefly: ignore [bad-argument-type]
            x.extend(d.keys())
        self.assertEqual(repr(x), "[1, 2, 1, 2]")

    def test_checked_list_inplace_concat(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1])
        x += [2]
        x += (3,)
        x += (i for i in [4])
        x.__iadd__([5])
        self.assertEqual(repr(x), "[1, 2, 3, 4, 5]")
        self.assertEqual(repr(type(x)), "<class '__static__.chklist[int]'>")

    def test_checked_list_inplace_concat_type_error(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1])
        for bad in (["a"], ("a",), (s for s in ["a"])):
            with self.assertRaisesRegex(
                TypeError, r"bad value 'str' for chklist\[int\]"
            ):
                # pyrefly: ignore [unsupported-operation]
                x += bad
        with self.assertRaisesRegex(
            TypeError, r"bad value 'object' for chklist\[int\]"
        ):
            # pyrefly: ignore [bad-argument-type]
            x.__iadd__([object()])
        self.assertEqual(repr(x), "[1]")

    def test_checked_list_sequence_setitem_type_error(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1])
        set_item = ctypes.PYFUNCTYPE(
            ctypes.c_int, ctypes.py_object, ctypes.c_ssize_t, ctypes.py_object
        )(("PySequence_SetItem", ctypes.pythonapi))
        with self.assertRaisesRegex(TypeError, r"bad value 'str' for chklist\[int\]"):
            set_item(x, 0, "a")
        set_item(x, 0, 2)
        self.assertEqual(repr(x), "[2]")
        del_item = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, ctypes.c_ssize_t)(
            ("PySequence_DelItem", ctypes.pythonapi)
        )
        del_item(x, 0)
        self.assertEqual(repr(x), "[]")

    def test_checked_list_pop(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.extend([1, 2, 3, 4])
        self.assertEqual(x.pop(), 4)
        self.assertEqual(x.pop(), 3)
        self.assertEqual(x.pop(), 2)
        self.assertEqual(x.pop(), 1)
        with self.assertRaises(IndexError):
            x.pop()

    def test_checked_list_pop_compile(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def foo(cl: CheckedList[int]) -> int:
                return cl.pop()
        """
        with self.in_module(codestr) as mod:
            f = mod.foo
            self.assertInBytecode(f, "INVOKE_FUNCTION")
            self.assertNotInBytecode(f, "CAST")
            # pyrefly: ignore [unsupported-operation]
            cl = CheckedList[int]([1, 2, 3])
            self.assertEqual(f(cl), 3)

    def test_checked_list_remove(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.extend([1, 2, 3, 1, 2, 3])
        x.remove(1)
        self.assertEqual(repr(x), "[2, 3, 1, 2, 3]")
        x.remove(1)
        self.assertEqual(repr(x), "[2, 3, 2, 3]")
        with self.assertRaises(ValueError):
            x.remove(1)
        self.assertEqual(repr(x), "[2, 3, 2, 3]")

    def test_checked_list_index(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.extend([1, 2, 3, 1, 2, 3])
        self.assertEqual(x.index(1), 0)
        x.remove(1)
        self.assertEqual(x.index(1), 2)
        x.remove(1)
        with self.assertRaises(ValueError):
            x.index(1)

    def test_checked_list_contains(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2, 3])
        self.assertIn(3, x)
        self.assertNotIn(4, x)

    def test_checked_list_getitem_negative_index(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2, 3])
        self.assertEqual(x[-1], 3)

    def test_checked_list_assign_reversed_self_slice(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2, 3])
        x[::-1] = x
        self.assertEqual(repr(x), "[3, 2, 1]")

    def test_checked_list_iter_setstate(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2, 3])
        it = iter(x)
        # pyrefly: ignore [missing-attribute]
        it.__setstate__(10)
        self.assertEqual(list(it), [])
        it = iter(x)
        # pyrefly: ignore [missing-attribute]
        it.__setstate__(1)
        self.assertEqual(list(it), [2, 3])

    def test_checked_list_reversed_iter_setstate(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2, 3])
        it = reversed(x)
        # pyrefly: ignore [missing-attribute]
        it.__setstate__(10)
        self.assertEqual(list(it), [3, 2, 1])

    def test_checked_list_count(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.extend([1, 2, 3, 1, 2, 3])
        self.assertEqual(x.count(1), 2)
        x.remove(1)
        self.assertEqual(x.count(1), 1)

    def test_checked_list_reverse(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.extend([1, 2, 3, 4])
        self.assertEqual(repr(x), "[1, 2, 3, 4]")
        self.assertEqual(x.reverse(), None)
        self.assertEqual(repr(type(x)), "<class '__static__.chklist[int]'>")
        self.assertEqual(repr(x), "[4, 3, 2, 1]")

    def test_checked_list_sort(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.extend([3, 1, 2, 4])
        self.assertEqual(x.sort(), None)
        self.assertEqual(repr(type(x)), "<class '__static__.chklist[int]'>")
        self.assertEqual(repr(x), "[1, 2, 3, 4]")

    def test_checked_list_richcompare(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        x.extend([1, 2, 3])
        self.assertIs(x < x, False)
        self.assertIs(x <= x, True)
        self.assertIs(x == x, True)
        self.assertIs(x != x, False)
        # pyrefly: ignore [unsupported-operation]
        y = CheckedList[int]()
        y.extend([2, 2, 3])
        self.assertIs(y <= x, False)
        self.assertIs(x < y, True)
        self.assertIs(y > x, True)
        self.assertIs(x >= y, False)
        self.assertIs(x == y, False)
        self.assertIs(x != y, True)

        # A list that is a prefix of another orders before it and is unequal.
        # pyrefly: ignore [unsupported-operation]
        w = CheckedList[int]()
        w.extend([1, 2])
        self.assertIs(w < x, True)
        self.assertIs(x <= w, False)
        self.assertIs(w == x, False)
        self.assertIs(w != x, True)

        # Compare CheckedLists of different types.
        # pyrefly: ignore [unsupported-operation]
        z = CheckedList[str]()
        z.extend(["a", "a"])
        with self.assertRaises(TypeError):
            # pyrefly: ignore [unsupported-operation]
            x < z  # noqa: B015

        # Compare CheckedLists to lists.
        self.assertIs(x < [2, 2, 3], True)
        self.assertIs([1, 2, 2] < x, True)

        # This is a bit weird, but consistent with our chkdict semantics.
        self.assertIs(x == [1, 2, 3], True)
        self.assertIs(x != [1, 2, 3], False)

    def test_checked_list_assign_subscript(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2, 3, 4])
        self.assertEqual(x[2], 3)
        x[2] = 2
        self.assertEqual(x[2], 2)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [unsupported-operation]
            x[2] = "A"
        self.assertEqual(x[2], 2)

    def test_checked_list_del_subscript(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2, 3, 4, 5, 6])
        del x[0]
        self.assertEqual(repr(x), "[2, 3, 4, 5, 6]")
        del x[-1]
        self.assertEqual(repr(x), "[2, 3, 4, 5]")
        del x[1:3]
        self.assertEqual(repr(x), "[2, 5]")
        del x[::2]
        self.assertEqual(repr(x), "[5]")
        with self.assertRaises(IndexError):
            del x[1]
        self.assertEqual(repr(x), "[5]")
        x[-1] = 7
        self.assertEqual(repr(x), "[7]")

    def test_checked_list_compile_delitem(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def del_index_0(x: CheckedList[int]) -> None:
                del x[0]
            def del_slice(x: CheckedList[int]) -> None:
                del x[0:2]
        """
        with self.in_module(codestr) as mod:
            # pyrefly: ignore [unsupported-operation]
            li = CheckedList[int]([1, 2, 3, 4])
            mod.del_index_0(li)
            self.assertEqual(repr(li), "[2, 3, 4]")
            mod.del_slice(li)
            self.assertEqual(repr(li), "[4]")

    def test_checked_list_init(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]()
        self.assertEqual(repr(x), "[]")
        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]([1, 2, 3])
        self.assertEqual(repr(x), "[1, 2, 3]")
        self.assertEqual(repr(type(x)), "<class '__static__.chklist[int]'>")
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type, unsupported-operation]
            CheckedList[str]([1, 2, 3])

        # pyrefly: ignore [unsupported-operation]
        x = CheckedList[int]({3: "a", 2: "b", 1: "c"})
        self.assertEqual(repr(x), "[3, 2, 1]")
        with self.assertRaisesRegex(
            TypeError, r"chklist\(\) takes no keyword arguments"
        ):
            # pyrefly: ignore [no-matching-overload, unsupported-operation]
            CheckedList[int](iterable=[1, 2, 3])

        with self.assertRaisesRegex(
            TypeError, "chklist expected at most 1 argument, got 2"
        ):
            # pyrefly: ignore [no-matching-overload, unsupported-operation]
            CheckedList[int]([], [])

    def test_checked_list_getitem_bad_return_type(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc(x: CheckedList[int]) -> CheckedList[int]:
                return x[1]
        """
        self.type_error(codestr, bad_ret_type("int", "chklist[int]"))

    def test_checked_list_getitem_slice_bad_return_type(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc(x: CheckedList[int]) -> int:
                return x[1:2]
        """
        self.type_error(codestr, bad_ret_type("chklist[int]", "int"))

    def test_checked_list_compile_getitem(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc(x: CheckedList[int]) -> int:
                return x[1]
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            li = CheckedList[int]([1, 2, 3])
            self.assertEqual(f(li), 2)

        codestr = """
            from __static__ import CheckedList
            def testfunc(x: CheckedList[int]) -> CheckedList[int]:
                return x[1:2]
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            li = CheckedList[int]([1, 2, 3])
            self.assertEqual(f(li), [2])

    def test_checked_list_compile_setitem(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def assign_to_index_1(x: CheckedList[int]) -> None:
                x[1] = 2
        """
        with self.in_module(codestr) as mod:
            f = mod.assign_to_index_1
            # pyrefly: ignore [unsupported-operation]
            li = CheckedList[int]([1, 1, 1])
            self.assertEqual(f(li), None)
            self.assertEqual(repr(li), "[1, 2, 1]")

    def test_checked_list_compile_setitem_bad_type(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def assign_to_index_1(x: CheckedList[int]) -> None:
                x[1] = "a"
        """
        self.type_error(codestr, type_mismatch("str", "int"))

    def test_checked_list_compile_setitem_slice(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def assign_to_slice(x: CheckedList[int]) -> None:
                x[1:3] = CheckedList[int]([2, 3])
         """
        with self.in_module(codestr) as mod:
            f = mod.assign_to_slice
            # pyrefly: ignore [unsupported-operation]
            li = CheckedList[int]([1, 1, 1])
            self.assertEqual(f(li), None)
            self.assertEqual(repr(li), "[1, 2, 3]")

    def test_checked_list_compile_setitem_slice_list(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def assign_to_slice(x: CheckedList[int]) -> None:
                x[1:3] = [2, 3]
         """
        with self.in_module(codestr) as mod:
            f = mod.assign_to_slice
            # pyrefly: ignore [unsupported-operation]
            li = CheckedList[int]([1, 1, 1])
            self.assertEqual(f(li), None)
            self.assertEqual(repr(li), "[1, 2, 3]")

    def test_checked_list_compile_setitem_slice_list_bad_index_type(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def assign_to_slice(x: CheckedList[int]) -> None:
                x["A"] = [2, 3]
         """
        self.type_error(codestr, type_mismatch("str", "int"))

    def test_checked_list_compile_jumpif(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc(x: CheckedList[int]) -> int:
                if x:
                    return 1
                return 2
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            li = CheckedList[int]([])
            self.assertEqual(f(li), 2)
            li.append(1)
            self.assertEqual(f(li), 1)

    def test_checked_list_compile_len(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc(x: CheckedList[int]) -> int:
                return len(x)
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            li = CheckedList[int]([])
            self.assertEqual(f(li), 0)
            li.append(1)
            self.assertEqual(f(li), 1)

    def test_checked_list_getitem_with_c_ints(self) -> None:
        codestr = """
            from __static__ import CheckedList, int64, unbox
            from typing import List
            def testfunc(x: CheckedList[int]) -> int:
                i: int64 = 0
                j: int64 = 1
                return x[i] + x[j]
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            cl = CheckedList[int]([1, 42, 3, 4, 5, 6])
            self.assertInBytecode(f, "SEQUENCE_GET", SEQ_CHECKED_LIST)
            self.assertEqual(f(cl), 43)

    def test_checked_list_literal_basic(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc():
                a: CheckedList[int] = [1, 2, 3, 4]
                return a
        """

        with self.in_module(codestr) as mod:
            f = mod.testfunc
            li = f()
            self.assertInBytecode(f, "BUILD_CHECKED_LIST")
            self.assertEqual(repr(li), "[1, 2, 3, 4]")
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(li), CheckedList[int])

    def test_checked_list_literal_refcount(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc(x: object) -> CheckedList[object]:
                a: CheckedList[object] = [x, x]
                return a
        """
        with self.in_module(codestr) as mod:
            x = object()
            before = sys.getrefcount(x)
            li = mod.testfunc(x)
            self.assertInBytecode(mod.testfunc, "BUILD_CHECKED_LIST")
            self.assertEqual(sys.getrefcount(x), before + 2)
            del li
            self.assertEqual(sys.getrefcount(x), before)

    def test_checked_list_literal_unresolvable_type(self) -> None:
        codestr = """
            from __static__ import CheckedList
            freed = []
            class C:
                def __del__(self):
                    freed.append(1)
            def mk() -> C:
                return C()
            def testfunc() -> int:
                a: CheckedList[C] = [mk(), mk()]
                return len(a)
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.testfunc, "BUILD_CHECKED_LIST")
            # Break the container type before the first call so that it is not
            # cached. The JIT resolves the type when compiling; test the
            # interpreter.
            with patch.object(__static__, "chklist", None), cinderx.jit.pause():
                for _ in range(10):
                    with self.assertRaisesRegex(TypeError, "not a class"):
                        mod.testfunc()
            self.assertEqual(len(mod.freed), 20)

    def test_checked_list_literal_type_error(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc():
                a: CheckedList[int] = [1, 2, 3, "a"]
                return a
        """
        self.type_error(
            codestr,
            type_mismatch("chklist[Union[int, str]]", "chklist[int]"),
        )

    def test_checked_list_literal_basic_unpack(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc():
                a: CheckedList[int] = [1, 2, 3, 4]
                b: CheckedList[int] = [*a]
                return b
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            li = f()
            self.assert_jitted(f)
            self.assertInBytecode(f, "BUILD_CHECKED_LIST")
            self.assertEqual(repr(li), "[1, 2, 3, 4]")
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(li), CheckedList[int])

    def test_checked_list_literal_unpack_with_elements(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc():
                a: CheckedList[int] = [1, 2, 3, 4]
                b: CheckedList[int] = [5, *a]
                return b
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            li = f()
            self.assertInBytecode(f, "BUILD_CHECKED_LIST")
            self.assertEqual(repr(li), "[5, 1, 2, 3, 4]")
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(li), CheckedList[int])

    def test_checked_list_literal_unpack_with_trailing_elements(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc():
                a: CheckedList[int] = [1, 2, 3, 4]
                b: CheckedList[int] = [*a, 5]
                return b
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            li = f()
            self.assertInBytecode(f, "BUILD_CHECKED_LIST")
            self.assertEqual(repr(li), "[1, 2, 3, 4, 5]")
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(li), CheckedList[int])

    def test_checked_list_literal_unpack_with_leading_and_trailing(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc():
                a: CheckedList[int] = [1, 2]
                b: CheckedList[int] = [0, *a, 3, 4]
                return b
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            li = f()
            self.assertInBytecode(f, "BUILD_CHECKED_LIST")
            self.assertEqual(repr(li), "[0, 1, 2, 3, 4]")
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(li), CheckedList[int])

    def test_checked_list_literal_comprehension(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc():
                a: CheckedList[int] = [int(x + 1) for x in [1, 2, 3, 4]]
                return a
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            li = f()
            self.assertEqual(repr(li), "[2, 3, 4, 5]")
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(li), CheckedList[int])

    def test_checked_list_comprehension_invokes_append(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc(n: int):
                a: CheckedList[int] = [
                    int(x * 10 + y) for x in range(n) if x != 1 for y in range(2)
                ]
                return a
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            self.assertNotInBytecode(f, "LIST_APPEND")
            self.assertInBytecode(
                f,
                "INVOKE_FUNCTION",
                (
                    (("__static__", "chklist", (("builtins", "int"),), "!"), "append"),
                    2,
                ),
            )
            self.assertEqual(f(3), [0, 1, 20, 21])
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(f(3)), CheckedList[int])

    def test_checked_list_literal_comprehension_type_error(self) -> None:
        codestr = """
            from __static__ import CheckedList
            def testfunc():
                a: CheckedList[int] = [str(x + 1) for x in [1, 2, 3, 4]]
                return a
        """
        self.type_error(codestr, type_mismatch("chklist[str]", "chklist[int]"))

    def test_checked_list_literal_opt_in(self) -> None:
        codestr = """
            from __static__.compiler_flags import checked_lists

            def testfunc():
                a = [1, 2, 3, 4]
                return a
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            li = f()
            self.assertInBytecode(f, "BUILD_CHECKED_LIST")
            self.assertEqual(repr(li), "[1, 2, 3, 4]")
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(li), CheckedList[int])

    def test_checked_list_call_opt_in(self) -> None:
        codestr = """
            from __static__.compiler_flags import checked_lists

            def testfunc():
                a = list[int]((1, 2))
                return a
        """
        with self.in_module(codestr) as mod:
            li = mod.testfunc()
            self.assertEqual(repr(li), "[1, 2]")
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(li), CheckedList[int])

    def test_checked_list_getitem_error(self) -> None:
        codestr = """
            from __static__ import CheckedList, int64

            def testfunc():
                a: CheckedList[int] = [int(x + 1) for x in [1, 2, 3, 4]]
                return a[int64(25)]
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            self.assertInBytecode(f, "SEQUENCE_GET", SEQ_CHECKED_LIST)
            with self.assertRaises(IndexError):
                self.assertEqual(f(), 3)

    def test_checked_list_literal_opt_in_with_explicit_list_annotation_type_error(
        self,
    ) -> None:
        codestr = """
            from __static__.compiler_flags import checked_lists
            from typing import List

            def testfunc():
                a: List[int] = [1, 2, 3, 4]
                return a
        """
        self.type_error(codestr, type_mismatch("chklist[int]", "list"))

    def test_checked_list_iter(self) -> None:
        codestr = """
            from __static__ import CheckedList

            def testfunc() -> int:
                a: CheckedList[int] = [0, 1, 2]
                for x in a:
                    reveal_type(x)
                return 0
        """
        self.type_error(codestr, r"reveal_type\(x\): 'int'", at="reveal_type")

    def test_fast_forloop(self) -> None:
        codestr = """
            from __static__ import CheckedList

            def f() -> int:
                a: CheckedList[int] = [1, 2, 3]
                sum: int = 0
                for el in a:
                    sum += el
                return sum
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(
                mod.f, "SEQUENCE_GET", SEQ_CHECKED_LIST | SEQ_SUBSCR_UNCHECKED
            )
            self.assertEqual(mod.f(), 6)

    def test_build_checked_list_cached(self) -> None:
        codestr = """
            from __static__ import CheckedList

            def f() -> int:
                a: CheckedList[int] = [1, 2, 3]
                return sum(a)
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.f, "BUILD_CHECKED_LIST")
            for _ in range(50):
                mod.f()
            self.assertEqual(mod.f(), 6)

    def test_checked_list_slice(self) -> None:
        # pyrefly: ignore [unsupported-operation]
        original = CheckedList[int]([1, 2, 3])
        for index in (
            slice(0, 2),
            slice(None, 0),
            slice(3, 1),
            slice(None, None, 2),
            slice(None, None, -1),
        ):
            with self.subTest(index=index):
                result = original[index]
                self.assertIs(type(result), type(original))
                self.assertEqual(list(result), [1, 2, 3][index])
                result.append(4)
                self.assertEqual(list(result), [1, 2, 3][index] + [4])
                self.assertEqual(list(original), [1, 2, 3])
                with self.assertRaisesRegex(TypeError, "int"):
                    # pyrefly: ignore [bad-argument-type]
                    result.append("bad")

    def test_checked_list_compile_slice_append(self) -> None:
        for index in ("0:2", ":0", "3:1", "::2", "::-1"):
            with self.subTest(index=index):
                codestr = f"""
                    from __static__ import CheckedList
                    def testfunc() -> CheckedList[int]:
                        a: CheckedList[int] = [1, 2, 3]
                        a[{index}].append(3)
                        return a
                """
                with self.in_strict_module(codestr) as mod:
                    self.assertEqual(list(mod.testfunc()), [1, 2, 3])

    def test_checked_list_del_primitive_index(self) -> None:
        codestr = """
            from __static__ import CheckedList, int64

            def f(x: CheckedList[int]) -> None:
                i: int64 = 1
                del x[i]
        """
        with self.in_module(codestr) as mod:
            # The delete itself is checked everywhere; only the assertion that
            # the JIT took the function needs the JIT.
            if cinderx.jit.force_compile(mod.f):
                self.assertTrue(cinderx.jit.is_jit_compiled(mod.f))
            # pyrefly: ignore [unsupported-operation]
            x = CheckedList[int]([1, 2, 3])
            mod.f(x)
            self.assertEqual(list(x), [1, 3])
