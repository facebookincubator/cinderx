# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import __static__
from __static__ import chkdict

from unittest.mock import patch

import cinderx.jit
from cinderx.compiler.static.types import FAST_LEN_DICT, TypedSyntaxError

from .common import StaticTestBase, type_mismatch


class CheckedDictTests(StaticTestBase):
    def test_invoke_chkdict_method(self) -> None:
        codestr = """
        from __static__ import CheckedDict
        def dict_maker() -> CheckedDict[int, int]:
            return CheckedDict[int, int]({2:2})
        def func():
            a = dict_maker()
            return a.keys()

        """
        with self.in_module(codestr) as mod:
            f = mod.func

            self.assertInBytecode(
                f,
                "INVOKE_FUNCTION",
                (
                    (
                        (
                            "__static__",
                            "chkdict",
                            (("builtins", "int"), ("builtins", "int")),
                            "!",
                        ),
                        "keys",
                    ),
                    1,
                ),
            )
            self.assertEqual(list(f()), [2])
            self.assert_jitted(f)

    def test_generic_method_ret_type(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            from typing import Optional
            MAP: CheckedDict[str, Optional[str]] = CheckedDict[str, Optional[str]]({'abc': 'foo', 'bar': None})
            def f(x: str) -> Optional[str]:
                return MAP.get(x)
        """

        with self.in_module(codestr) as mod:
            f = mod.f
            self.assertInBytecode(
                f,
                "INVOKE_FUNCTION",
                (
                    (
                        (
                            "__static__",
                            "chkdict",
                            (("builtins", "str"), ("builtins", "str", "?")),
                            "!",
                        ),
                        "get",
                    ),
                    3,
                ),
            )
            self.assertEqual(f("abc"), "foo")
            self.assertEqual(f("bar"), None)

    def test_generic_method_get_non_optional(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            from typing import Optional
            MAP: CheckedDict[str, str] = CheckedDict[str, str]({'abc': 'foo'})
            def f(x: str) -> Optional[str]:
                return MAP.get(x)
        """

        with self.in_module(codestr) as mod:
            f = mod.f
            self.assertEqual(f("abc"), "foo")
            self.assertEqual(f("bar"), None)

    def test_compile_nested_dict(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            class B: pass
            class D(B): pass

            def testfunc():
                x = CheckedDict[B, int]({B():42, D():42})
                y = CheckedDict[int, CheckedDict[B, int]]({42: x})
                return y
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            B = mod.B
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[int, chkdict[B, int]])

    def test_compile_dict_setdefault(self) -> None:
        codestr = """
            from __static__ import CheckedDict
            def testfunc():
                x = CheckedDict[int, str]({42: 'abc', })
                x.setdefault(100, 43)
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            r"Literal\[43\] received for positional arg 2, expected Optional\[str\]",
        ):
            self.compile(codestr, modname="foo")

    def test_compile_dict_get(self) -> None:
        codestr = """
            from __static__ import CheckedDict
            def testfunc():
                x = CheckedDict[int, str]({42: 'abc', })
                x.get(42, 42)
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            r"Literal\[42\] received for positional arg 2, expected Optional\[str\]",
        ):
            self.compile(codestr, modname="foo")

        codestr = """
            from __static__ import CheckedDict

            class B: pass
            class D(B): pass

            def testfunc():
                x = CheckedDict[B, int]({B():42, D():42})
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            B = mod.B
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[B, int])

    def test_chkdict_literal(self) -> None:
        codestr = """
            from __static__ import CheckedDict
            def testfunc():
                x: CheckedDict[int,str]  = {}
                return x
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(f()), chkdict[int, str])

    def test_compile_dict_get_typed(self) -> None:
        codestr = """
            from __static__ import CheckedDict
            def testfunc():
                x = CheckedDict[int, str]({42: 'abc', })
                y: str | None = x.get(42)
        """
        self.compile(codestr)

    def test_compile_dict_setdefault_typed(self) -> None:
        codestr = """
            from __static__ import CheckedDict
            def testfunc():
                x = CheckedDict[int, str]({42: 'abc', })
                y: str | None = x.setdefault(100, 'foo')
        """
        self.compile(codestr)

    def test_compile_dict_setitem(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x = CheckedDict[int, str]({1:'abc'})
                x.__setitem__(2, 'def')
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            x = test()
            self.assertInBytecode(
                test,
                "INVOKE_FUNCTION",
                (
                    (
                        (
                            "__static__",
                            "chkdict",
                            (("builtins", "int"), ("builtins", "str")),
                            "!",
                        ),
                        "__setitem__",
                    ),
                    3,
                ),
            )
            self.assertEqual(x, {1: "abc", 2: "def"})

    def test_compile_dict_setitem_subscr(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x = CheckedDict[int, str]({1:'abc'})
                x[2] = 'def'
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            x = test()
            self.assertInBytecode(
                test,
                "INVOKE_FUNCTION",
                (
                    (
                        (
                            "__static__",
                            "chkdict",
                            (("builtins", "int"), ("builtins", "str")),
                            "!",
                        ),
                        "__setitem__",
                    ),
                    3,
                ),
            )
            self.assertEqual(x, {1: "abc", 2: "def"})

    def test_compile_generic_dict_getitem_bad_type(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x = CheckedDict[str, int]({"abc": 42})
                return x[42]
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            type_mismatch("Literal[42]", "str"),
        ):
            self.compile(codestr, modname="foo")

    def test_compile_generic_dict_setitem_bad_type(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x = CheckedDict[str, int]({"abc": 42})
                x[42] = 42
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            type_mismatch("Literal[42]", "str"),
        ):
            self.compile(codestr, modname="foo")

    def test_compile_generic_dict_setitem_bad_type_2(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x = CheckedDict[str, int]({"abc": 42})
                x["foo"] = "abc"
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            type_mismatch("str", "int"),
        ):
            self.compile(codestr, modname="foo")

    def test_compile_checked_dict_optional(self) -> None:
        codestr = """
            from __static__ import CheckedDict
            from typing import Optional

            def testfunc():
                x = CheckedDict[str, str | None]({
                    'x': None,
                    'y': 'z'
                })
                return x
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            x = f()
            x["z"] = None
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(x), chkdict[str, str | None])

    def test_compile_checked_dict_bad_annotation(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x: 42 = CheckedDict[str, str]({'abc':'abc'})
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[str, str])

    def test_compile_checked_dict_ann_differs(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x: CheckedDict[int, int] = CheckedDict[str, str]({'abc':'abc'})
                return x
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            type_mismatch(
                "chkdict[str, str]",
                "chkdict[int, int]",
            ),
        ):
            self.compile(codestr, modname="foo")

    def test_compile_checked_dict_ann_differs_2(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x: int = CheckedDict[str, str]({'abc':'abc'})
                return x
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            type_mismatch("chkdict[str, str]", "int"),
        ):
            self.compile(codestr, modname="foo")

    def test_compile_checked_dict_opt_out_by_default(self) -> None:
        codestr = """
            class B: pass
            class D(B): pass

            def testfunc():
                x = {B():42, D():42}
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            self.assertEqual(type(test()), dict)

    def test_compile_checked_dict_opt_in(self) -> None:
        codestr = """
            from __static__.compiler_flags import checked_dicts
            class B: pass
            class D(B): pass

            def testfunc():
                x = {B():42, D():42}
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            B = mod.B
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[B, int])

    def test_compile_checked_dict_explicit_dict(self) -> None:
        codestr = """
            from __static__ import pydict
            class B: pass
            class D(B): pass

            def testfunc():
                x: pydict = {B():42, D():42}
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            self.assertEqual(type(test()), dict)

    def test_compile_checked_dict_reversed(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            class B: pass
            class D(B): pass

            def testfunc():
                x = CheckedDict[B, int]({D():42, B():42})
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            B = mod.B
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[B, int])

    def test_compile_checked_dict_type_specified(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            class B: pass
            class D(B): pass

            def testfunc():
                x: CheckedDict[B, int] = CheckedDict[B, int]({D():42})
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            B = mod.B
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[B, int])

    def test_compile_checked_dict_with_annotation_comprehension(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x: CheckedDict[int, object] = {int(i): object() for i in range(1, 5)}
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[int, object])

    def test_checked_dict_comprehension_invokes_setitem(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc(n: int):
                x: CheckedDict[int, str] = {
                    int(i * 10 + j): str(j) for i in range(n) for j in range(2)
                }
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            self.assertNotInBytecode(test, "MAP_ADD")
            self.assertInBytecode(
                test,
                "INVOKE_FUNCTION",
                (
                    (
                        (
                            "__static__",
                            "chkdict",
                            (("builtins", "int"), ("builtins", "str")),
                            "!",
                        ),
                        "__setitem__",
                    ),
                    3,
                ),
            )
            self.assertEqual(test(2), {0: "0", 1: "1", 10: "0", 11: "1"})
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test(2)), chkdict[int, str])

    def test_compile_checked_dict_with_annotation(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            class B: pass

            def testfunc():
                x: CheckedDict[B, int] = {B():42}
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            B = mod.B
            test()
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[B, int])

    def test_compile_checked_dict_with_annotation_wrong_value_type(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            class B: pass

            def testfunc():
                x: CheckedDict[B, int] = {B():'hi'}
                return x
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            type_mismatch(
                "chkdict[foo.B, str]",
                "chkdict[foo.B, int]",
            ),
        ):
            self.compile(codestr, modname="foo")

    def test_compile_checked_dict_with_annotation_wrong_key_type(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            class B: pass

            def testfunc():
                x: CheckedDict[B, int] = {object():42}
                return x
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            type_mismatch(
                "chkdict[object, Literal[42]]",
                "chkdict[foo.B, int]",
            ),
        ):
            self.compile(codestr, modname="foo")

    def test_compile_checked_dict_wrong_unknown_type(self) -> None:
        codestr = """
            def f(x: int):
                return x

            def testfunc(iter):
                return f({x:42 for x in iter})

        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            r"dict received for positional arg 'x', expected int",
        ):
            self.compile(codestr, modname="foo")

    def test_compile_checked_dict_explicit_dict_as_dict(self) -> None:
        codestr = """
            from __static__ import pydict as dict
            class B: pass
            class D(B): pass

            def testfunc():
                x: dict = {B():42, D():42}
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            self.assertEqual(type(test()), dict)

    def test_compile_checked_dict_from_dict_call(self) -> None:
        codestr = """
            from __static__.compiler_flags import checked_dicts

            def testfunc():
                x = dict(x=42)
                return x
        """
        with self.assertRaisesRegex(
            TypeError, "cannot create '__static__.chkdict\\[K, V\\]' instances"
        ):
            with self.in_module(codestr) as mod:
                test = mod.testfunc
                test()

    def test_compile_checked_dict_from_dict_call_2(self) -> None:
        codestr = """
            from __static__.compiler_flags import checked_dicts

            def testfunc():
                x = dict[str, int](x=42)
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[str, int])

    def test_compile_checked_dict_from_dict_call_3(self) -> None:
        # we emit the chkdict import first before future annotations, but that
        # should be fine as we're the compiler.
        codestr = """
            from __future__ import annotations
            from __static__.compiler_flags import checked_dicts

            def testfunc():
                x = dict[str, int](x=42)
                return x
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            # pyrefly: ignore [unsupported-operation]
            self.assertEqual(type(test()), chkdict[str, int])

    def test_compile_checked_dict_len(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def testfunc():
                x = CheckedDict[int, str]({1:'abc'})
                return len(x)
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            self.assertInBytecode(test, "FAST_LEN", FAST_LEN_DICT)

            cinderx.jit.get_and_clear_runtime_stats()

            stats = cinderx.jit.get_and_clear_runtime_stats().get("deopt")
            self.assertFalse(stats)

    def test_compile_checked_dict_clen(self) -> None:
        codestr = """
            from __static__ import CheckedDict, clen, int64

            def testfunc() -> int64:
                x = CheckedDict[int, str]({1:'abc'})
                return clen(x)
        """
        with self.in_module(codestr) as mod:
            test = mod.testfunc
            self.assertInBytecode(test, "FAST_LEN", FAST_LEN_DICT)

            cinderx.jit.get_and_clear_runtime_stats()
            self.assertEqual(test(), 1)

            stats = cinderx.jit.get_and_clear_runtime_stats().get("deopt")
            self.assertFalse(stats)

    def test_compile_checked_dict_create_with_dictcomp(self) -> None:
        codestr = """
            from __static__ import CheckedDict, clen, int64

            def testfunc() -> None:
                x = CheckedDict[int, str]({int(i): int(i) for i in
                               range(1, 5)})
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            type_mismatch("chkdict[int, int]", "chkdict[int, str]"),
        ):
            self.compile(codestr)

    def test_chkdict_float_is_dynamic(self) -> None:
        codestr = """
        from __static__ import CheckedDict

        def main():
            d = CheckedDict[float, str]({2.0: "hello", 2.3: "foobar"})
            reveal_type(d)
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            r"reveal_type\(d\): 'Exact\[chkdict\[dynamic, str\]\]'",
        ):
            self.compile(codestr)

    def test_checked_dict_literal_unresolvable_type(self) -> None:
        codestr = """
        from __static__ import CheckedDict
        freed = []
        class C:
            def __del__(self):
                freed.append(1)
        def mk() -> C:
            return C()
        def testfunc() -> int:
            a: CheckedDict[str, C] = {"a": mk(), "b": mk()}
            return len(a)
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.testfunc, "BUILD_CHECKED_MAP")
            # Break the container type before the first call so that it is not
            # cached. The JIT resolves the type when compiling; test the
            # interpreter.
            with patch.object(__static__, "chkdict", None), cinderx.jit.pause():
                for _ in range(10):
                    with self.assertRaisesRegex(TypeError, "not a class"):
                        mod.testfunc()
            self.assertEqual(len(mod.freed), 20)

    def test_checked_dict_literal_unpack(self) -> None:
        codestr = """
        from __static__ import CheckedDict
        def testfunc():
            a: CheckedDict[str, int] = {"x": 1, "y": 2}
            b: CheckedDict[str, int] = {**a}
            return b
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            d = f()
            self.assertInBytecode(f, "BUILD_CHECKED_MAP")
            self.assertEqual(d, {"x": 1, "y": 2})

    def test_checked_dict_literal_unpack_with_trailing(self) -> None:
        codestr = """
        from __static__ import CheckedDict
        def testfunc():
            a: CheckedDict[str, int] = {"x": 1}
            b: CheckedDict[str, int] = {**a, "y": 2, "z": 3}
            return b
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            d = f()
            self.assertInBytecode(f, "BUILD_CHECKED_MAP")
            self.assertEqual(d, {"x": 1, "y": 2, "z": 3})

    def test_checked_dict_literal_unpack_multiple(self) -> None:
        codestr = """
        from __static__ import CheckedDict
        def testfunc():
            a: CheckedDict[str, int] = {"x": 1}
            b: CheckedDict[str, int] = {"y": 2}
            c: CheckedDict[str, int] = {**a, **b}
            return c
        """
        with self.in_module(codestr) as mod:
            f = mod.testfunc
            d = f()
            self.assertInBytecode(f, "BUILD_CHECKED_MAP")
            self.assertEqual(d, {"x": 1, "y": 2})

    def test_build_checked_dict_cached(self) -> None:
        codestr = """
        from __static__ import CheckedDict

        def f() -> str:
            d: CheckedDict[float, str] = {2.0: "hello", 2.3: "foobar"}
            return d[2.0]
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.f, "BUILD_CHECKED_MAP")
            for _ in range(50):
                self.assertEqual(mod.f(), "hello")
            self.assertEqual(mod.f(), "hello")
