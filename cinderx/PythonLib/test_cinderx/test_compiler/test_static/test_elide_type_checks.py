# Copyright (c) Meta Platforms, Inc. and affiliates.
from __static__ import StaticTypeError

import cinderx.jit
from cinderx.static import set_type_code, TYPED_INT64
from cinderx.test_support import skip_test_if_oss, skip_unless_jit

from .common import StaticTestBase


class ElideTypeChecksTests(StaticTestBase):
    @skip_test_if_oss("Uses xxclassloader")
    @skip_unless_jit("Testing Static Python + JIT behavior")
    def test_invoke_function_skips_arg_type_checks(self) -> None:
        codestr = """
            from xxclassloader import unsafe_change_type

            class A:
                pass

            class B:
                pass

            def g(a: A) -> str:
                return a.__class__.__name__

            def f() -> str:
                a = A()
                # compiler is unaware that this changes the type of `a`,
                # so it unsafely allows the following call g(a)
                unsafe_change_type(a, B)
                return g(a)
        """
        with self.in_strict_module(codestr) as mod:
            self.assertInBytecode(mod.f, "INVOKE_FUNCTION", (((mod.__name__,), "g"), 1))
            # Non-static call should always check arg types
            with self.assertRaisesRegex(
                StaticTypeError, "g expected 'A' for argument a, got 'B'"
            ):
                mod.g(mod.B())

            cinderx.jit.force_compile(mod.f)
            cinderx.jit.force_compile(mod.g)

            self.assertTrue(cinderx.jit.is_jit_compiled(mod.f))
            self.assertTrue(cinderx.jit.is_jit_compiled(mod.g))

            # Should not raise a TypeError because static invokes skip arg
            # checks in JITed code.  This results in an unsound call in this case,
            # but only because we are using an unsound C extension method.
            self.assertEqual(mod.f(), "B")

    @skip_test_if_oss("Uses xxclassloader")
    @skip_unless_jit("Testing Static Python + JIT behavior")
    def test_invoke_method_skips_arg_type_checks(self) -> None:
        codestr = """
            from xxclassloader import unsafe_change_type

            class A:
                pass

            class B:
                pass

            class C:
                def g(self, a: A) -> str:
                    return a.__class__.__name__

            def f(c: C) -> str:
                a = A()
                # compiler is unaware that this changes the type of `a`,
                # so it unsafely allows the following call C.g(a)
                unsafe_change_type(a, B)
                return c.g(a)
        """
        with self.in_strict_module(codestr) as mod:
            self.assertInBytecode(
                mod.f, "INVOKE_METHOD", (((mod.__name__, "C"), "g"), 1)
            )
            # Non-static call should always check arg types
            with self.assertRaisesRegex(
                StaticTypeError, "g expected 'A' for argument a, got 'B'"
            ):
                mod.C().g(mod.B())

            cinderx.jit.force_compile(mod.f)
            cinderx.jit.force_compile(mod.C.g)

            self.assertTrue(cinderx.jit.is_jit_compiled(mod.f))
            self.assertTrue(cinderx.jit.is_jit_compiled(mod.C.g))

            # Should not raise a TypeError because static invokes skip arg
            # checks in JITed code.  This results in an unsound call in this case,
            # but only because we are using an unsound C extension method.
            self.assertEqual(mod.f(mod.C()), "B")

    @skip_unless_jit("Testing Static Python + JIT behavior")
    def test_typed_args_info_counts_class_with_primitive_type_code(self) -> None:
        params = ", ".join(f"a{i}: C" for i in range(6))
        codestr = f"""
            from __static__ import box, int64

            class C(int):
                pass

            def f({params}, n: int64) -> int:
                return box(n)
        """
        with self.in_module(codestr) as mod:
            # Look like a __static__ primitive type so set_type_code accepts it.
            mod.C.__module__ = "__static__"
            set_type_code(mod.C, TYPED_INT64)
            cinderx.jit.force_compile(mod.f)
            self.assertTrue(cinderx.jit.is_jit_compiled(mod.f))
            c = mod.C(1)
            self.assertEqual(mod.f(c, c, c, c, c, c, 42), 42)

    def test_elide_check_with_one_optional(self) -> None:
        codestr = """
            from typing import Optional
            def foo() -> int:
                def bar(g: Optional[str] = None) -> int:
                    return int(g or "42")
                return bar()
        """
        with self.in_module(codestr) as mod:
            f = mod.foo
            self.assertEqual(f(), 42)

    def test_type_error_raised_when_eliding_defaults(self) -> None:
        codestr = """
            from typing import Optional
            def foo(f: int, g: Optional[str] = None) -> int:
                return int(g or "42")
        """
        with self.in_module(codestr) as mod:
            f = mod.foo
            with self.assertRaises(TypeError):
                f("1")
