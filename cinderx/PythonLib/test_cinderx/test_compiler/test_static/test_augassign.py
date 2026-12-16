# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import cinderx.jit
from cinderx.test_support import compiles_after_one_call, passIf

from .common import StaticTestBase


# `cbool`'s type code is not a width the convert opcode can name, so a value of
# another int type must not be converted to it.
CBOOL_AUG_ASSIGN_CASES: list[tuple[str, str]] = [
    (op, value_type)
    for value_type in ("uint8", "uint16", "uint32")
    for op in ("|=", "+=", "&=", "^=")
]


class AugAssignTests(StaticTestBase):
    def test_aug_assign(self) -> None:
        codestr = """
        def f(l):
            l[0] += 1
        """
        with self.in_module(codestr) as mod:
            f = mod.f
            li = [1]
            f(li)
            self.assertEqual(li[0], 2)

    def test_field(self) -> None:
        codestr = """
        class C:
            def __init__(self):
                self.x = 1

        def f(a: C):
            a.x += 1
        """
        code = self.compile(codestr, modname="foo")
        code = self.find_code(code, name="f")
        self.assertInBytecode(code, "LOAD_FIELD", (("foo", "C"), "x"))
        self.assertInBytecode(code, "STORE_FIELD", (("foo", "C"), "x"))

    def test_primitive_int(self) -> None:
        codestr = """
        from __static__ import int8, box, unbox

        def a(i: int) -> int:
            j: int8 = unbox(i)
            j += 2
            return box(j)
        """
        with self.in_module(codestr) as mod:
            a = mod.a
            self.assertInBytecode(a, "PRIMITIVE_BINARY_OP", 0)
            self.assertEqual(a(3), 5)

    def test_primitive_aug_assign_widens_narrower_value(self) -> None:
        # `t += int8(x)` has to convert the value to the target's width, the
        # same as `t = t + int8(x)`; without it the JIT gets mismatched
        # operand sizes and aborts while compiling.
        cases = [
            ("int64", "int8", [1, -1, 3], 3),
            ("int64", "int16", [1, -1, 3], 3),
            ("int64", "int32", [1, -1, 3], 3),
            ("uint64", "uint8", [1, 2, 3], 6),
            ("uint64", "uint32", [1, 2, 3], 6),
        ]
        for target, value, args, expected in cases:
            with self.subTest(target=target, value=value):
                codestr = f"""
                    from __static__ import box, int8, int16, int32, int64, uint8, uint32, uint64

                    def loop(xs: list) -> int:
                        t: {target} = 0
                        for x in xs:
                            t += {value}(x)
                        return box(t)

                    def straight_line(x: int) -> int:
                        t: {target} = 1
                        t += {value}(x)
                        return box(t)

                    def binop_loop(xs: list) -> int:
                        t: {target} = 0
                        for x in xs:
                            t = t + {value}(x)
                        return box(t)
                """
                with self.in_module(codestr) as mod:
                    self.assertInBytecode(mod.loop, "CONVERT_PRIMITIVE")
                    self.assertEqual(mod.loop(args), expected)
                    self.assertEqual(mod.loop(args), mod.binop_loop(args))
                    self.assertEqual(mod.straight_line(args[0]), 1 + args[0])
                    if cinderx.jit.is_enabled():
                        # Compiling these is what aborts without the
                        # conversion (OperandSizeMismatch in the assembler).
                        for fn in (mod.loop, mod.binop_loop, mod.straight_line):
                            cinderx.jit.force_compile(fn)
                            self.assertTrue(cinderx.jit.is_jit_compiled(fn))
                        self.assertEqual(mod.loop(args), expected)
                        self.assertEqual(mod.loop(args), mod.binop_loop(args))
                        self.assertEqual(mod.straight_line(args[0]), 1 + args[0])

    def test_primitive_int_dynamic_rhs(self) -> None:
        codestr = """
        from __static__ import int64

        class C:
            def __init__(self) -> None:
                self.total: int64 = 0

            def add_values(self, values: dict[str, int]) -> None:
                for _, value in values.items():
                    self.total += value
        """
        self.type_error(codestr, r"cannot add int64 and dynamic", at="value")

    def test_primitive_int_dynamic_rhs_explicit_cast(self) -> None:
        codestr = """
        from __static__ import box, int64

        class C:
            def __init__(self) -> None:
                self.total: int64 = 0

            def add_values(self, values: dict[str, int]) -> int:
                for _, value in values.items():
                    self.total += int64(value)
                return box(self.total)
        """
        with self.in_module(codestr) as mod:
            instance = mod.C()
            self.assertEqual(instance.add_values({"a": 2, "b": 3}), 5)

    def test_inexact(self) -> None:
        codestr = """
        def something():
            return 3

        def t():
            a: int = something()

            b = 0
            b += a
            return b
        """
        with self.in_module(codestr) as mod:
            t = mod.t
            self.assertBinOpInBytecode(t, "INPLACE_ADD")
            self.assertEqual(t(), 3)

    def test_list(self) -> None:
        for prim_idx in [True, False]:
            with self.subTest(prim_idx=prim_idx):
                codestr = f"""
                    from __static__ import int32

                    def f(x: int):
                        l = [x]
                        i: {"int32" if prim_idx else "int"} = 0
                        l[i] += 1
                        return l[i]
                """
                with self.in_module(codestr) as mod:
                    self.assertEqual(mod.f(3), 4)

    def test_checked_list(self) -> None:
        for prim_idx in [True, False]:
            with self.subTest(prim_idx=prim_idx):
                codestr = f"""
                    from __static__ import CheckedList, int32

                    def f(x: int):
                        l: CheckedList[int] = [x]
                        i: {"int32" if prim_idx else "int"} = 0
                        l[i] += 1
                        return l[i]
                """
                with self.in_module(codestr) as mod:
                    self.assertEqual(mod.f(3), 4)

    @passIf(
        compiles_after_one_call(),
        "compiling a cbool in-place op with an unsigned value aborts the JIT, "
        "at this diff's parent too",
    )
    def test_primitive_aug_assign_to_cbool_emits_no_convert(self) -> None:
        # `cbool`'s type code is not a width the convert opcode can name: the
        # interpreter would index its truncation table out of bounds and the
        # value would come back false. The conversion is skipped for a `cbool`
        # target, which is what `bind_binop` does by refusing one outright.
        for op, value_type in CBOOL_AUG_ASSIGN_CASES:
            with self.subTest(op=op, value_type=value_type):
                codestr = f"""
                    from __static__ import box, cbool, {value_type}

                    def f(x: {value_type}) -> bool:
                        b: cbool = False
                        b {op} {value_type}(x)
                        return box(b)
                """
                with self.in_module(codestr) as mod:
                    self.assertNotInBytecode(mod.f, "CONVERT_PRIMITIVE")
                    # Starting from False, only `&=` stays False for a true
                    # value, and every op stays False for a false one.
                    self.assertEqual(mod.f(1), op != "&=")
                    self.assertFalse(mod.f(0))

    def test_primitive_aug_assign_widens_field_and_array_element(self) -> None:
        # A primitive field and an Array element take the same `emit_aug_rhs`
        # path as a local, so the narrower value is widened there too. The
        # element rows use a non-negative value: a negative value stored into
        # an `Array[int64]` raises OverflowError at this diff's parent as well,
        # for `a[0] = a[0] + v` too.
        codestr = """
            from __static__ import Array, box, int8, int64

            class C:
                def __init__(self) -> None:
                    self.t: int64 = 1

            def add_field(x: int) -> int:
                c = C()
                c.t += int8(x)
                return box(c.t)

            def or_field(x: int) -> int:
                c = C()
                c.t |= int8(x)
                return box(c.t)

            def add_element(x: int) -> int:
                a: Array[int64] = Array[int64](1)
                a[0] = 1
                a[0] += int8(x)
                return box(a[0])

            def or_element(x: int) -> int:
                a: Array[int64] = Array[int64](1)
                a[0] = 1
                a[0] |= int8(x)
                return box(a[0])
        """
        with self.in_module(codestr) as mod:
            cases = [
                (mod.add_field, -3, -2),
                (mod.or_field, -3, -3),
                (mod.add_element, 2, 3),
                (mod.or_element, 2, 3),
            ]
            for fn, x, expected in cases:
                self.assertInBytecode(fn, "CONVERT_PRIMITIVE")
                self.assertEqual(fn(x), expected)
            if cinderx.jit.is_enabled():
                # Compiling these aborts without the conversion, as for a
                # local target.
                for fn, x, expected in cases:
                    cinderx.jit.force_compile(fn)
                    self.assertTrue(cinderx.jit.is_jit_compiled(fn))
                    self.assertEqual(fn(x), expected)

    def test_checked_dict(self) -> None:
        codestr = """
            from __static__ import CheckedDict

            def f(x: int):
                d: CheckedDict[int, int] = {0: x}
                d[0] += 1
                return d[0]
        """
        with self.in_module(codestr) as mod:
            self.assertEqual(mod.f(3), 4)
