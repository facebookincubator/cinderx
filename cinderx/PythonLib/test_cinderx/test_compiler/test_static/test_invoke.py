# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import asyncio
import platform
from collections.abc import Sequence
from typing import cast

import cinderx
import cinderx.jit
from cinderx import cached_property
from cinderx.test_support import passIf, run_in_fork, skip_if_ft, skip_unless_jit

from .common import StaticTestBase


class InvokeTests(StaticTestBase):
    def test_invoke_simple(self) -> None:
        codestr = """
            class C:
                def f(self):
                    return 1

            def x(c: C):
                return c.f()
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "LOAD_METHOD_STATIC", ((("foo", "C"), "f"),))
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 1)
            self.assertEqual(mod.x(c), 1)

    def test_invoke_custom_descr(self) -> None:
        class Desc:
            def __get__(self, inst, ctx):
                return lambda: 42

        codestr = """
            class C:
                def f(self):
                    return 1

            def x(c: C):
                return c.f()
        """

        with self.in_module(codestr) as mod:

            class D(mod.C):
                f = Desc()

            c = D()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_str_wrapper_dunder_dispatches_dynamically(self) -> None:
        codestr = """
            def func() -> str:
                a = 'hello'
                return a.__str__()
        """
        with self.in_module(codestr) as mod:
            f = mod.func
            self.assertNotInBytecode(f, "INVOKE_FUNCTION")
            self.assertNotInBytecode(f, "INVOKE_METHOD")
            self.assertEqual(f(), "hello")

        codestr = """
            class C(Exception):
                def f(self):
                    return 1

            def x(c: C):
                return c.f()
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "LOAD_METHOD_STATIC", ((("foo", "C"), "f"),))
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 1)
            self.assertEqual(mod.x(c), 1)

    def test_invoke_classmethod_simple(self) -> None:
        codestr = """
            class C:
                @classmethod
                def f(cls):
                    return 1

            def x(c: C):
                return c.f()
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 1)
            self.assertEqual(mod.x(c), 1)

    def test_invoke_cached_property_simple(self) -> None:
        codestr = """
            from cinderx import cached_property
            class C:
                @cached_property
                def f(self):
                    return 42

            def x(c: C):
                return c.f
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "C"), ("f", "fget")), 0)))

        with self.in_strict_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_simple_load_field(self) -> None:
        codestr = """
            class C:
                def __init__(self):
                    self.x = 42

                def f(self):
                    return self.x

            def x(c: C):
                return c.f()
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_super(self) -> None:
        """tests invoke against a function which has a free var which
        gets introduced due to the super() call"""
        codestr = """
            class B:
                def f(self):
                    return 42

            class C(B):
                def f(self):
                    return super().f()

            def x(b: B):
                return b.f()
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "B"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.C.f.__code__.co_freevars, ("__class__",))
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_primitive(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                def f(self, a: int64):
                    return box(a)

            def x(c: C, a: int64):
                return c.f(a)
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 1))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c, 42), 42)
            self.assertEqual(mod.x(c, 43), 43)

    def test_invoke_cached_property_override_property(self) -> None:
        codestr = """
            from cinderx import cached_property
            class B:
                @property
                def f(self):
                    return 0

            class D(B):
                @cached_property
                def f(self):
                    return 42

            def x(c: B):
                return c.f
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "B"), ("f", "fget")), 0)))

        with self.in_strict_module(codestr) as mod:
            d = mod.D()
            self.assertEqual(mod.x(d), 42)
            self.assertEqual(mod.x(d), 42)

    def test_invoke_typed_descriptor_override_property(self) -> None:
        codestr = """
            from cinderx import cached_property
            class B:
                @property
                def f(self) -> int:
                    return 0

            class D(B):
                f: int = 42

            def x(c: B):
                return c.f
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "B"), ("f", "fget")), 0)))

        with self.in_module(codestr) as mod:
            d = mod.D()
            self.assertEqual(mod.x(d), 42)
            self.assertEqual(mod.x(d), 42)

    def test_native_property(self) -> None:
        codestr = """
            from __static__ import int64, box
            class B:
                @property
                def f(self) -> int64:
                    return 42

            def x(c: B):
                return box(c.f)
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "B"), ("f", "fget")), 0)))

        with self.in_strict_module(codestr) as mod:
            d = mod.B()
            self.assertEqual(mod.x(d), 42)
            self.assertEqual(mod.x(d), 42)

    def test_native_property_setter(self) -> None:
        codestr = """
            from __static__ import int64, box
            class B:
                def __init__(self):
                    self.x: int64 = 0

                @property
                def f(self) -> int64:
                    return self.x

                @f.setter
                def f(self, value: int64):
                    self.x = value

            def x(c: B):
                return box(c.f)
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "B"), ("f", "fget")), 0)))

        with self.in_strict_module(codestr) as mod:
            d = mod.B()
            d.f = 42
            self.assertEqual(mod.x(d), 42)
            self.assertEqual(mod.x(d), 42)

    def test_invoke_cached_property_override_property_nonstatic(self) -> None:
        codestr = """
            class B:
                @property
                def f(self):
                    return 0

            def x(c: B):
                return c.f
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "B"), ("f", "fget")), 0)))

        with self.in_strict_module(codestr) as mod:

            class D(mod.B):
                @cached_property
                def f(self):
                    return 42

            d = D()
            self.assertEqual(mod.x(d), 42)
            self.assertEqual(mod.x(d), 42)

    def test_invoke_cached_property_override_typed_descriptor_nonstatic_class_value(
        self,
    ) -> None:
        codestr = """
            class B:
                @property
                def f(self) -> int:
                    return 0

            class D(B):
                f: int = 100

            def x(c: B):
                return c.f
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "B"), ("f", "fget")), 0)))

        with self.in_strict_module(codestr) as mod:

            class D(mod.D):
                f: int = 42

            d = D()
            self.assertEqual(mod.x(d), 42)
            self.assertEqual(mod.x(d), 42)

    def test_invoke_cached_mixed_overrides(
        self,
    ) -> None:
        base_prop = """
            class B:
                @property
                def f(self) -> int:
                    return 0
        """

        base_cachedprop = """
            from cinderx import cached_property
            class B:
                @cached_property
                def f(self) -> int:
                    return 0
        """

        base_td = """
            class B:
                f: int = 0
        """

        derived_prop = """
            class D(B):
                @property
                def f(self) -> int:
                    return 42
        """

        derived_cachedprop = """
            from cinderx import cached_property
            class D(B):
                @cached_property
                def f(self) -> int:
                    return 42
        """

        derived_td = """
            class D(B):
                f: int = 42
        """

        caller = """
            def x(c: B):
                return c.f
        """

        for base in [base_prop, base_cachedprop, base_td]:
            for derived in [derived_prop, derived_td, derived_cachedprop]:
                for nonstatic_subclass in [None, "td", "cached_prop", "prop"]:
                    for base_class_names in [
                        ("D", "B") if nonstatic_subclass else None
                    ]:
                        with self.subTest(
                            base=base,
                            derived=derived,
                            nonstatic_subclass=nonstatic_subclass,
                            base_class_names=base_class_names,
                        ):
                            codestr = f"""
                                {base}
                                {derived}
                                {caller}
                            """

                            self.mixed_override_test(
                                codestr, nonstatic_subclass, base_class_names
                            )

    def mixed_override_test(
        self,
        test_case: str,
        nonstatic_subclass: str | None,
        base_class_names: Sequence[str] | None,
    ) -> None:
        code = self.compile(test_case, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "B"), ("f", "fget")), 0)))

        with self.in_strict_module(test_case) as mod:
            if nonstatic_subclass:
                assert base_class_names is not None
                for bc_name in base_class_names:
                    base_class = getattr(mod, bc_name)
                    if nonstatic_subclass == "td":

                        class D2(base_class):
                            f: int = 100

                    elif nonstatic_subclass == "cached_prop":

                        class D2(base_class):
                            @cached_property
                            def f(self):
                                return 100

                    elif nonstatic_subclass == "prop":

                        class D2(base_class):
                            @property
                            def f(self):
                                return 100

                    else:
                        raise Exception("unexpected test case")

                    d = D2()
                    self.assertEqual(mod.x(d), 100)
                    self.assertEqual(mod.x(d), 100)
            else:
                d = mod.D()

                self.assertEqual(mod.x(d), 42)
                self.assertEqual(mod.x(d), 42)

    def test_invoke_primitive_property(self) -> None:
        codestr = """
            from __static__ import int64, box


            class C:
                @property
                def f(self) -> int64:
                    return 42

            def x(c: C):
                return box(c.f)
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", (((("foo", "C"), ("f", "fget")), 0)))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_primitive_ret(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                def f(self) -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "LOAD_METHOD_STATIC", ((("foo", "C"), "f"),))
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_primitive_ret_non_jittable(self) -> None:
        codestr = """
            from __static__ import cbool, box

            class C:
                def f(self) -> cbool:
                    return False

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            cinderx.jit.jit_suppress(mod.C.f)
            c = mod.C()
            self.assertEqual(mod.x(c), False)
            self.assertEqual(mod.x(c), False)

    def test_invoke_primitive_ret_raises(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                def f(self) -> int64:
                    raise ValueError()

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertRaises(ValueError, mod.x, c)
            self.assertRaises(ValueError, mod.x, c)

    def test_invoke_primitive_ret_non_jittable_raises(self) -> None:
        codestr = """
            from __static__ import cbool, box

            class C:
                def f(self) -> cbool:
                    raise ValueError()

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            cinderx.jit.jit_suppress(mod.C.f)
            c = mod.C()
            self.assertRaises(ValueError, mod.x, c)
            self.assertRaises(ValueError, mod.x, c)

    def test_invoke_primitive_ret_override(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                def f(self) -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:

            class D(mod.C):
                def f(self):
                    return 23

            d = D()
            self.assertEqual(mod.x(d), 23)
            self.assertEqual(mod.x(d), 23)

    def test_invoke_primitive_ret_override_nonfunc(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                def f(self) -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:

            class Callable:
                def __call__(self, *args):
                    return 23

            class D(mod.C):
                f = Callable()

            d = D()
            self.assertEqual(mod.x(d), 23)
            self.assertEqual(mod.x(d), 23)

    def test_invoke_primitive_ret_override_nonfunc_instance(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                def f(self) -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:

            class Callable:
                def __call__(self, *args):
                    return 23

            class D(mod.C):
                def __init__(self):
                    def f(*args):
                        if len(args):
                            raise Exception("no-way")
                        return 100

                    self.f = f

                f = Callable()

            d = D()
            self.assertEqual(mod.x(d), 100)
            self.assertEqual(mod.x(d), 100)

    def test_invoke_primitive_ret_classmethod(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                @classmethod
                def f(cls) -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_async_many_args_error(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                async def f(self, a, b, c, d, e, f, g, h) -> object:
                    raise ValueError()

                async def g(self):
                    return await self.f(1, 2, 3, 4, 5, 6, 7, 8)


            def x(c: C):
                return await c.g()
        """

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertRaises(ValueError, asyncio.run, mod.x(c))
            self.assertRaises(ValueError, asyncio.run, mod.x(c))

    def test_async_override(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C(Exception):
                async def f(self, a: int) -> object:
                    return a


            def x(c: C):
                return await c.f(42)
        """

        with self.in_module(codestr) as mod:
            c = mod.C()

            async def new_f(a: int) -> int:
                return a + 1

            c.f = new_f
            self.assertEqual(43, asyncio.run(mod.x(c)))
            self.assertEqual(43, asyncio.run(mod.x(c)))

    def test_override_instance(self) -> None:
        codestr = """
            class C:
                def f(self, a: int) -> object:
                    return a

            def x(c: C):
                return c.f(42)
        """

        with self.in_module(codestr) as mod:

            class D(mod.C):
                def __init__(self):
                    self.f = lambda x: 43

            d = D()
            self.assertEqual(43, mod.x(d))
            self.assertEqual(43, mod.x(d))

    def test_override_instance_lookup_replaces_method(self) -> None:
        codestr = """
            class C:
                def f(self) -> int:
                    return 1

            def x(c: C) -> int:
                return c.f()
        """

        with self.in_module(codestr) as mod:

            class D(mod.C):
                pass

            armed = False

            class ReplacesMethodOnEq(str):
                def __hash__(self) -> int:
                    return hash("f")

                def __eq__(self, other: object) -> bool:
                    nonlocal armed
                    if armed:
                        armed = False
                        D.f = lambda self: 2
                    return False

            d = D()
            self.assertEqual(mod.x(d), 1)
            # The instance dict lookup for "f" compares against this key, which
            # replaces D.f while the old vtable entry is being loaded.
            d.__dict__[ReplacesMethodOnEq("g")] = None
            armed = True
            self.assertEqual(mod.x(d), 1)
            self.assertEqual(mod.x(d), 2)

    def test_override_instance_lookup_replaces_instance_dict(self) -> None:
        codestr = """
            class C:
                def f(self) -> int:
                    return 1

            def x(c: C) -> int:
                return c.f()
        """

        with self.in_module(codestr) as mod:

            class D(mod.C):
                pass

            d = D()
            armed = False

            class ReplacesDictOnEq(str):
                def __hash__(self) -> int:
                    return hash("f")

                def __eq__(self, other: object) -> bool:
                    nonlocal armed
                    if armed:
                        armed = False
                        d.__dict__ = {}
                    return False

            self.assertEqual(mod.x(d), 1)
            # The instance dict lookup for "f" compares against this key, which
            # replaces (and frees) the dict being searched.
            d.__dict__[ReplacesDictOnEq("g")] = None
            for i in range(8):
                d.__dict__[f"pad{i}"] = i
            armed = True
            self.assertEqual(mod.x(d), 1)

    def test_override_property_lookup_replaces_instance_dict(self) -> None:
        codestr = """
            class C:
                @property
                def p(self) -> int:
                    return 1

            def x(c: C) -> int:
                return c.p
        """

        with self.in_module(codestr) as mod:

            class NonDataDescriptor:
                def __get__(self, obj: object, typ: object = None) -> int:
                    return 5

            class D(mod.C):
                p = NonDataDescriptor()

            d = D()
            armed = False

            class ReplacesDictOnEq(str):
                def __hash__(self) -> int:
                    return hash("p")

                def __eq__(self, other: object) -> bool:
                    nonlocal armed
                    if armed:
                        armed = False
                        d.__dict__ = {}
                    return False

            self.assertEqual(mod.x(d), 5)
            d.__dict__[ReplacesDictOnEq("q")] = None
            for i in range(8):
                d.__dict__[f"pad{i}"] = i
            armed = True
            self.assertEqual(mod.x(d), 5)

    def test_override_descriptor_get_replaces_method(self) -> None:
        codestr = """
            class C:
                def f(self) -> int:
                    return 1

            def x(c: C) -> int:
                return c.f()
        """

        with self.in_module(codestr) as mod:
            armed = False

            class ReplacesMethodOnGet:
                def __get__(self, obj: object, typ: object = None) -> object:
                    nonlocal armed
                    if armed:
                        armed = False
                        D.f = lambda self: 2
                    return lambda: 3

            class D(mod.C):
                f: object = ReplacesMethodOnGet()

            d = D()
            self.assertEqual(mod.x(d), 3)
            # The load of D.f runs __get__, which replaces the slot (and frees
            # its state) while the load is still using it.
            armed = True
            self.assertEqual(mod.x(d), 3)
            self.assertEqual(mod.x(d), 2)

    def test_override_classmethod_lookup_replaces_classmethod(self) -> None:
        codestr = """
            class C:
                @classmethod
                def m(cls) -> int:
                    return 1

            def x(c: C) -> int:
                return c.m()
        """

        with self.in_module(codestr) as mod:

            class D(mod.C):
                pass

            d = D()
            armed = False

            class ReplacesClassmethodOnEq(str):
                def __hash__(self) -> int:
                    return hash("m")

                def __eq__(self, other: object) -> bool:
                    nonlocal armed
                    if armed:
                        armed = False
                        D.m = classmethod(lambda cls: 2)
                    return False

            self.assertEqual(mod.x(d), 1)
            d.__dict__[ReplacesClassmethodOnEq("g")] = None
            armed = True
            self.assertEqual(mod.x(d), 1)
            self.assertEqual(mod.x(d), 2)

    def test_override_instance_mutate_in_args(self) -> None:
        codestr = """
            class C:
                def f(self, a: int) -> object:
                    return a

            def x(c: C, x):
                return c.f(x())
        """

        with self.in_module(codestr) as mod:

            class D(mod.C):
                def __init__(self):
                    def f(x):
                        return 43

                    self.f = f

            d = D()

            # dynamically compiled.
            def mutate() -> int:
                del d.f
                return 42

            self.assertEqual(43, mod.x(d, mutate))
            d = D()
            self.assertEqual(43, mod.x(d, mutate))

    def test_async_coroutine_call_with_cls(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C(Exception):
                @classmethod
                async def f(cls, a: int) -> object:
                    return a

                @classmethod
                async def g(cls, a: int) -> object:
                    return await cls.f(a)


            def x(c: C):
                return await c.g(42)
        """

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(42, asyncio.run(mod.x(c)))
            self.assertEqual(42, asyncio.run(mod.x(c)))

    def test_async_static_method(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C(Exception):
                @staticmethod
                async def f(a: int) -> object:
                    return a


            def x(c: C):
                return await c.f(42)
        """

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(42, asyncio.run(mod.x(c)))
            self.assertEqual(42, asyncio.run(mod.x(c)))

    def test_async_static_method_override(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C(Exception):
                @staticmethod
                async def f(a: int) -> object:
                    return a


            def x(c: C):
                return await c.f(42)
        """

        with self.in_module(codestr) as mod:
            c = mod.C()

            async def new_f(a: int) -> int:
                return a + 1

            c.f = new_f
            self.assertEqual(43, asyncio.run(mod.x(c)))
            self.assertEqual(43, asyncio.run(mod.x(c)))

    def test_async_classmethod_override(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C(Exception):
                @classmethod
                async def f(cls, a: int) -> object:
                    return a


            def x(c: C):
                return await c.f(42)
        """

        with self.in_module(codestr) as mod:
            c = mod.C()

            async def new_f(a: int) -> int:
                return a + 1

            c.f = new_f
            self.assertEqual(43, asyncio.run(mod.x(c)))
            self.assertEqual(43, asyncio.run(mod.x(c)))

    def test_async_static_method_override_noncallable(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C(Exception):
                @staticmethod
                async def f(a: int) -> object:
                    return a


            def x(c: C):
                return await c.f(42)
        """

        with self.in_module(codestr) as mod:
            c = mod.C()
            c.f = 42
            with self.assertRaises(TypeError):
                asyncio.run(mod.x(c))
            with self.assertRaises(TypeError):
                asyncio.run(mod.x(c))

    def test_invoke_primitive_ret_override_classmethod(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                @classmethod
                def f(cls) -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:

            class D(mod.C):
                @classmethod
                def f(cls):
                    return 23

            c = D()

            self.assertEqual(mod.x(c), 23)
            self.assertEqual(mod.x(c), 23)

    def test_invoke_primitive_ret_staticmethod(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                @staticmethod
                def f() -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_primitive_ret_override_staticmethod(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                @staticmethod
                def f() -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:

            class D(mod.C):
                @staticmethod
                def f():
                    return 23

            c = D()

            self.assertEqual(mod.x(c), 23)
            self.assertEqual(mod.x(c), 23)

    def test_invoke_primitive_ret_override_staticmethod_instance(self) -> None:
        return

        # pyrefly: ignore [unreachable]
        codestr = """
            from __static__ import int64, box

            class C:
                @staticmethod
                def f() -> int64:
                    return 42

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:

            class D(mod.C):
                def __init__(self):
                    self.f = lambda: 23

            c = D()
            self.assertEqual(mod.x(c), 23)
            self.assertEqual(mod.x(c), 23)

    def test_invoke_staticmethod_args(self) -> None:
        codestr = """
            class C:
                @staticmethod
                def f(a, b):
                    return a + b

            def x(c: C):
                return c.f(21, 21)
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 2))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_staticmethod_with_only_keyword_only_args(self) -> None:
        codestr = """
            from __static__ import box, int64

            class C:
                @staticmethod
                def m(*, a: int64) -> int64:
                    return a

            def f() -> object:
                return box(C.m(a=3))
        """
        with self.in_module(codestr) as mod:
            self.assertEqual(mod.f(), 3)

    def test_staticmethod_with_positional_only_args(self) -> None:
        codestr = """
            class C:
                @staticmethod
                def m(a, /) -> int:
                    return a

            def f() -> int:
                return C.m(3)
        """
        with self.in_module(codestr) as mod:
            self.assertEqual(mod.f(), 3)

    def test_positional_only_cls_in_init_subclass(self) -> None:
        codestr = """
            class C:
                def __init_subclass__(cls, /) -> None:
                    pass

            class D(C):
                pass

            def f() -> object:
                return D()
        """
        with self.in_module(codestr) as mod:
            self.assertIsInstance(mod.f(), mod.D)

    def test_invoke_classmethod_to_staticmethod_args(self) -> None:
        codestr = """
            class C:
                @staticmethod
                def f(a, b):
                    return a + b

                @classmethod
                def g(cls, a, b):
                    return cls.f(a, b)

            def x(c: C):
                return c.g(21, 21)
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "g"), 2))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    def test_invoke_primitive_ret_override_typeddescriptor(self) -> None:
        codestr = """
            from __static__ import int64, box

            class C:
                x: int = 42

            def x(c: C):
                return c.x
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), ("x", "fget")), 0))

        with self.in_module(codestr) as mod:

            class D(mod.C):
                @property
                def x(self):
                    return 23

            c = D()
            self.assertEqual(mod.x(c), 23)

            self.assertEqual(mod.x(c), 23)

    def test_invoke_primitive_ret_double_raise(self) -> None:
        codestr = """
            from __static__ import double, box

            class C:
                def f(self) -> double:
                    raise ValueError()

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertRaises(ValueError, mod.x, c)
            self.assertRaises(ValueError, mod.x, c)

    def test_invoke_primitive_ret_double(self) -> None:
        codestr = """
            from __static__ import double, box

            class C:
                def f(self) -> double:
                    return 42.0

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c), 42.0)
            self.assertEqual(mod.x(c), 42.0)

    def test_invoke_primitive_ret_non_jittable_double(self) -> None:
        codestr = """
            from __static__ import double, box

            class C:
                def f(self) -> double:
                    return 42.0

            def x(c: C):
                return box(c.f())
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_METHOD", ((("foo", "C"), "f"), 0))

        with self.in_module(codestr) as mod:
            cinderx.jit.jit_suppress(mod.C.f)
            c = mod.C()
            self.assertEqual(mod.x(c), 42.0)
            self.assertEqual(mod.x(c), 42.0)

    def test_invoke_method_takes_primitive(self) -> None:
        codestr = """
            from __static__ import int64

            class C:
                def __init__(self, x: int64) -> None:
                    self.x: int64 = x

                def incr(self, by: int64) -> None:
                    self.x += by

            def f() -> int64:
                c = C(2)
                by: int64 = 2
                c.incr(by)
                return c.x
        """
        with self.in_module(codestr) as mod:
            self.assertEqual(mod.f(), 4)

    def test_invoke_primitive_many_args(self) -> None:
        codestr = """
            from __static__ import int64, box
            class C:
                def f(self, a, b, c, d, e, idx: int64):
                    return box(idx)

            def x(c: C, o: int64):
                return c.f(None, None, None, None, None, o)
        """
        with self.in_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.x(c, 42), 42)

    def test_invoke_method_takes_2_primitives(self) -> None:
        codestr = """
            from __static__ import cbool, box

            class C:
                def __init__(self, x: cbool, y: cbool) -> None:
                    self.x: cbool = x
                    self.y: cbool = y

            def f():
                c = C(True, False)
                return (box(c.x), box(c.y))
        """
        with self.in_module(codestr) as mod:
            self.assertEqual(mod.f(), (True, False))

    def test_cannot_use_keyword_for_posonly_arg(self) -> None:
        codestr = """
            def f(x: int, /):
                pass

            def g():
                f(x=1)
        """
        self.type_error(
            codestr,
            r"Missing value for positional-only arg 0",
            at="f(x=1)",
        )

    def test_dynamic_call_with_primitive_return_type(self) -> None:
        # A call the compiler cannot make statically (keyword-only argument,
        # non-constant default, *args) is emitted as a plain Python call, so
        # its result is an object; the call site is still typed by the
        # callee's primitive return type and has to unbox it.
        cases = [
            (
                "kwonly",
                """
                    from __static__ import box, int64

                    class C:
                        def f(self, *, a: int64) -> int64:
                            return a

                    def call_f(c: C) -> object:
                        x: int64 = c.f(a=3)
                        return box(x + 1)
                """,
                4,
            ),
            (
                "nonconst_default",
                """
                    from __static__ import box, int64

                    class C:
                        def f(self, a: int = int("1")) -> int64:
                            return 7

                    def call_f(c: C) -> object:
                        x: int64 = c.f()
                        return box(x + 1)
                """,
                8,
            ),
            (
                "varargs",
                """
                    from __static__ import box, int64

                    class C:
                        def f(self, *args) -> int64:
                            return 7

                    def call_f(c: C) -> object:
                        x: int64 = c.f(1, 2)
                        return box(x + 1)
                """,
                8,
            ),
            (
                "classmethod_kwonly",
                """
                    from __static__ import box, int64

                    class C:
                        @classmethod
                        def f(cls, *, a: int) -> int64:
                            return 3

                    def call_f(c: C) -> object:
                        x: int64 = c.f(a=3)
                        return box(x + 1)
                """,
                4,
            ),
            (
                "classmethod_kwonly_on_type",
                """
                    from __static__ import box, int64

                    class C:
                        @classmethod
                        def f(cls, *, a: int) -> int64:
                            return 3

                    def call_f(c: C) -> object:
                        x: int64 = C.f(a=3)
                        return box(x + 1)
                """,
                4,
            ),
        ]
        for name, codestr, expected in cases:
            with self.subTest(callee=name):
                with self.in_module(codestr) as mod:
                    call_f = mod.call_f
                    self.assertEqual(call_f(mod.C()), expected)
                    if cinderx.jit.is_enabled():
                        # Compiling the function is what aborts without the
                        # unbox: the JIT sees an object where the call site
                        # promises a primitive.
                        cinderx.jit.force_compile(call_f)
                        self.assertTrue(cinderx.jit.is_jit_compiled(call_f))
                        self.assertEqual(call_f(mod.C()), expected)
                    self.assertInBytecode(call_f, "PRIMITIVE_UNBOX")

    def test_dynamic_call_primitive_return_overflowing_override(self) -> None:
        # The unboxed result goes through the normal checked unbox, so an
        # override returning a value that does not fit raises OverflowError
        # instead of corrupting the primitive. (The loop form of this shape
        # needs the JIT error-path fix in D134216067.)
        codestr = """
            from __static__ import box, int64

            class C:
                def f(self, *, a: int) -> int64:
                    return 3

            def call_f(c: C) -> object:
                x: int64 = c.f(a=3)
                return box(x + 1)
        """
        with self.in_module(codestr) as mod:
            call_f = mod.call_f

            class D(mod.C):
                def f(self, *, a: int) -> int:
                    return 10**30

            self.assertEqual(call_f(mod.C()), 4)
            with self.assertRaises(OverflowError):
                call_f(D())
            if cinderx.jit.is_enabled():
                cinderx.jit.force_compile(call_f)
                self.assertTrue(cinderx.jit.is_jit_compiled(call_f))
                self.assertEqual(call_f(mod.C()), 4)
                # The JIT's OverflowError message differs from the
                # interpreter's; both raise OverflowError (pre-existing).
                with self.assertRaises(OverflowError):
                    call_f(D())

    def test_invoke_super_final(self) -> None:
        """tests invoke against a function which has a free var which
        gets introduced due to the super() call"""
        codestr = """
            from typing import final
            import sys

            class B:
                def f(self):
                    return 42

            @final
            class C(B):
                def f(self):
                    return super().f()

            def x(c: C):
                return c.f()
        """

        code = self.compile(codestr, modname="foo")
        x = self.find_code(code, "x")
        self.assertInBytecode(x, "INVOKE_FUNCTION", ((("foo", "C"), "f"), 1))

        with self.in_strict_module(codestr) as mod:
            c = mod.C()
            self.assertEqual(mod.C.f.__code__.co_freevars, ("__class__",))
            self.assertEqual(mod.x(c), 42)
            self.assertEqual(mod.x(c), 42)

    @passIf(
        platform.system() == "Windows",
        "Crashes on Windows, might be the same as T272946813",
    )
    def test_invoke_static_function_frame_globals(self) -> None:
        """Regression test for a register allocator spill slot reuse bug.

        With 17+ parameters and a mix of unbox/conditional operations,
        emitLoadFrame() creates enough register pressure that the allocator
        spills asm_func to a stack slot. A boundary condition bug (using <=
        instead of < when freeing slots) can cause a LoadArg to reuse that
        slot, corrupting either the function arguments (TypeError on unbox)
        or FrameHeader.func (SIGSEGV on f_globals access).

        Note: the exact register allocation is non-deterministic, so this
        test exercises the code path but may not always crash without the
        fix."""
        codestr = """
            import sys
            from __static__ import int64, int32, unbox
            from typing import Optional, Sequence

            class C:
                expiration: int64
                state: int32
                creation_time: int64
                is_canary: bool
                holdout_name: Optional[str]

                def __init__(
                    self,
                    p1: str,
                    p2: str,
                    p3: int,
                    p4: str,
                    p5: Sequence[object],
                    p6: int,
                    p7: bool,
                    p8: Optional[int],
                    p9: object,
                    p10: object,
                    p11: Optional[bool],
                    p12: int,
                    p13: Optional[str],
                    p14: Optional[int],
                    p15: object,
                    p16: Optional[str] = None,
                    **p17: object,
                ) -> None:
                    self.p1: str = p1
                    self.p2: str = p2
                    self.fbid: int64 = unbox(p3)
                    self.p4: str = p4
                    self.p5: Sequence[object] = p5
                    if p6 is not None:
                        self.expiration = unbox(p6)
                    self.auto_expose: bool = False
                    if p7:
                        self.auto_expose = True
                    self.state = unbox(int(p8)) if p8 is not None else 0
                    self.p9: object = p9
                    self.p10: Optional[object] = p10
                    self.is_canary = p11 if p11 is not None else False
                    self.p13: Optional[str] = p13
                    self.creation_time = (
                        unbox(p14) if p14 is not None else 0
                    )
                    self.p15 = p15
                    self.p12 = p12
                    self.holdout_name = p16
                    raise RuntimeError("trigger frame materialization")

            def make_c() -> None:
                C(
                    "", "", 42, "", [], 42, True, 42,
                    None, None, True, 42, "", 42, None,
                )

            def caller() -> str:
                try:
                    make_c()
                except RuntimeError:
                    tb = sys.exc_info()[2]
                    result: str = ""
                    while tb is not None:
                        result = tb.tb_frame.f_globals["__name__"]
                        tb = tb.tb_next
                    return result
                return ""
        """
        with self.in_strict_module(codestr) as mod:
            cinderx.jit.force_compile(mod.C.__init__)
            self.assertTrue(cinderx.jit.is_jit_compiled(mod.C.__init__))
            result = mod.caller()
            self.assertEqual(result, mod.__name__)

    @skip_unless_jit("Compiles the function on its first call")
    def test_failed_compile_on_call_leaves_no_error_pending(self) -> None:
        # Preloading resolves every static call, also one this call doesn't
        # reach, and the v-table lookup in the nested class fails.
        codestr = """
            class Outer:
                class Inner:
                    def p(self) -> int:
                        return 4

                    def callp(self, flag: bool) -> int:
                        if flag:
                            return self.p()
                        return 1
        """
        with self.in_module(codestr) as mod:
            callp = mod.Outer.Inner.callp
            cinderx.jit.lazy_compile(callp)
            self.assertEqual(callp(mod.Outer.Inner(), False), 1)
            with self.assertRaisesRegex(
                RuntimeError, "unable to resolve v-table slot 'p'"
            ):
                callp(mod.Outer.Inner(), True)

    @skip_if_ft("Free threading doesn't support heap immortalization")
    @run_in_fork
    def test_invoke_function_immortal_module_non_str_key(self) -> None:
        codestr = """
            def f() -> int:
                return 42

            def g() -> int:
                return f()
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.g, "INVOKE_FUNCTION")
            # A non-str key stops the class loader from caching an indirect
            # pointer into the module's dict.
            cast(dict[object, object], mod.__dict__)[0] = 0
            cinderx.immortalize_heap()
            for _ in range(100):
                self.assertEqual(mod.g(), 42)

    @skip_if_ft("Free threading doesn't support heap immortalization")
    @run_in_fork
    def test_invoke_function_immortal_module_callee_raises(self) -> None:
        codestr = """
            import sys

            def f() -> int:
                # The class loader can no longer resolve f after this.
                del sys.modules[__name__].__dict__["f"]
                raise ValueError("boom")

            def g() -> int:
                return f()
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(mod.g, "INVOKE_FUNCTION")
            cinderx.immortalize_heap()
            with self.assertRaisesRegex(ValueError, "boom"):
                mod.g()
