# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-unsafe
from __static__ import Array, int64, StaticTypeError

import re

import cinderx.jit
from cinderx.compiler.static.types import (
    FAST_LEN_ARRAY,
    SEQ_ARRAY_INT64,
    TypedSyntaxError,
)
from cinderx.static import SEQ_SUBSCR_UNCHECKED, TYPED_INT64
from cinderx.test_support import (
    is_sanitizer_build,
    passIf,
    run_in_fork,
    skip_unless_jit,
)

from .common import StaticTestBase


# Index an Array[int64] with every primitive int kind, each holding 1.
ARRAY_INT_INDEX_KINDS = (
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "cbool",
)
# The same shapes with the index as a parameter, so the conversion survives
# into the JIT's HIR instead of being folded into a constant.
ARRAY_PARAM_INDEX = (
    "from __static__ import Array, box, cbool, double, "
    + ", ".join(k for k in ARRAY_INT_INDEX_KINDS if k != "cbool")
    + "\n"
    + "".join(
        f"""
def param_{kind}(x: Array[int64], i: {kind}) -> int:
    return box(x[i])
"""
        for kind in ARRAY_INT_INDEX_KINDS
    )
)

ARRAY_PRIMITIVE_INDEX = (
    "from __static__ import Array, box, cbool, double, "
    + ", ".join(k for k in ARRAY_INT_INDEX_KINDS if k != "cbool")
    + "\n"
    + "".join(
        f"""
def load_{kind}(x: Array[int64]) -> int:
    i: {kind} = {"True" if kind == "cbool" else "1"}
    return box(x[i])

def store_{kind}(x: Array[int64]) -> None:
    i: {kind} = {"True" if kind == "cbool" else "1"}
    x[i] = 42
"""
        for kind in ARRAY_INT_INDEX_KINDS
    )
    + """
def load_double(x: Array[int64]) -> int:
    d: double = 1.0
    return box(x[d])

def store_double(x: Array[int64]) -> None:
    d: double = 1.0
    x[d] = 5

def del_double(x: Array[int64]) -> None:
    d: double = 1.0
    del x[d]
"""
)


class ArrayTests(StaticTestBase):
    def test_array_import(self):
        codestr = """
            from __static__ import int64, Array

            def test() -> Array[int64]:
                x: Array[int64] = Array[int64](1)
                x[0] = 1
                return x
        """

        with self.in_module(codestr) as mod:
            self.assertEqual(list(mod.test()), [1])

    def test_array_create(self):
        codestr = """
            from __static__ import int64, Array

            def test() -> Array[int64]:
                x: Array[int64] = Array[int64](3)
                return x
        """

        with self.in_module(codestr) as mod:
            test = mod.test
            self.assertNotInBytecode(test, "TP_ALLOC")
            # Elements must be initialized to zeros
            self.assertEqual(list(test()), [0, 0, 0])

    def test_array_create_failure(self):
        codestr = """
            from __static__ import Array

            class C: pass

            def test() -> Array[C]:
                return Array[C](10)
        """
        with self.assertRaisesRegex(
            TypedSyntaxError, "Invalid Array element type: foo.C"
        ):
            self.compile(codestr, modname="foo")

    def test_array_call_unbound(self):
        codestr = """
            from __static__ import Array

            def f() -> Array:
                return Array(10)
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            r"create instances of a generic Type\[Array\[T\]\]",
        ):
            self.compile(codestr, modname="foo")

    def test_array_slice_load_unsupported(self):
        codestr = """
            from __static__ import Array, int64

            def m():
                a = Array[int64](6)
                a[1:3]
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            r"Static arrays cannot be sliced",
        ):
            self.compile(codestr, modname="foo")

    def test_array_slice_store_unsupported(self):
        codestr = """
            from __static__ import Array, int64

            def m():
                a = Array[int64](6)
                a[1:3] = [1, 2]
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            r"Static arrays cannot be sliced",
        ):
            self.compile(codestr, modname="foo")

    def test_array_slice_load_unsupported_nonstatic(self):
        v = Array[int64](10)
        with self.assertRaisesRegex(
            TypeError, "sequence index must be integer, not 'slice'"
        ):
            v[1:4]

    def test_array_slice_store_unsupported_nonstatic(self):
        v = Array[int64](10)
        with self.assertRaisesRegex(
            TypeError, "sequence index must be integer, not 'slice'"
        ):
            v[1:4] = [1, 2, 3]

    def test_array_len(self):
        codestr = """
            from __static__ import int64, char, double, Array

            def y():
                return len(Array[int64](5))
        """
        y = self.find_code(self.compile(codestr, modname="foo"), name="y")
        self.assertInBytecode(y, "FAST_LEN", FAST_LEN_ARRAY)
        with self.in_module(codestr) as mod:
            y = mod.y
            self.assertEqual(y(), 5)

    def test_array_isinstance(self):
        x = Array[int64](0)
        self.assertTrue(isinstance(x, Array[int64]))
        self.assertTrue(issubclass(Array[int64], Array[int64]))

    def test_array_weird_type_construction(self):
        self.assertIs(
            Array[int64],
            Array[int64,],
        )

    def test_array_not_subclassable(self):
        with self.assertRaisesRegex(
            TypeError, "type '__static__.staticarray' is not an acceptable base type"
        ):

            class C1(Array[int64]):
                pass

        with self.assertRaisesRegex(
            TypeError, "type '__static__.staticarray' is not an acceptable base type"
        ):

            class C2(Array):
                pass

    @passIf(is_sanitizer_build(), "T199794603 - Triggers ASAN error")
    def test_array_enum(self):
        codestr = """
            from __static__ import Array, clen, int64, box

            def f(x: Array[int64]):
                i: int64 = 0
                j: int64 = 0
                while i < clen(x):
                    j = j + x[i]
                    i+=1
                return box(j)
        """
        with self.in_module(codestr) as mod:
            f = mod.f
            a = Array[int64](4)
            a[0] = 1
            a[1] = 2
            a[2] = 3
            a[3] = 4
            self.assertEqual(f(a), 10)
            with self.assertRaises(StaticTypeError):
                f(None)

    def test_optional_array_enum(self):
        codestr = """
            from __static__ import Array, clen, int64, box
            from typing import Optional

            def f(x: Optional[Array[int64]]):
                if x is None:
                    return 42

                i: int64 = 0
                j: int64 = 0
                while i < clen(x):
                    j += x[i]
                    i+=1
                return box(j)
        """
        with self.in_module(codestr) as mod:
            f = mod.f
            a = Array[int64](4)
            a[0] = 1
            a[1] = 2
            a[2] = 3
            a[3] = 4
            self.assertEqual(f(a), 10)
            self.assertEqual(f(None), 42)

    def test_array_get_primitive_idx(self):
        codestr = """
            from __static__ import Array, int64, box

            def m() -> int:
                n: int = 121
                content = list(range(n))
                a = Array[int64](n)
                for i, c in enumerate(content):
                    a[i] = int64(c)
                return box(a[int64(111)])
        """
        c = self.compile(codestr, modname="foo.py")
        m = self.find_code(c, "m")
        self.assertInBytecode(m, "PRIMITIVE_LOAD_CONST", (111, TYPED_INT64))
        self.assertInBytecode(m, "SEQUENCE_GET", SEQ_ARRAY_INT64)
        with self.in_module(codestr) as mod:
            m = mod.m
            actual = m()
            self.assertEqual(actual, 111)

    def test_array_get_nonprimitive_idx(self):
        codestr = """
            from __static__ import Array, int64, box

            def m() -> int:
                n: int = 121
                content = list(range(n))
                a = Array[int64](n)
                for i, c in enumerate(content):
                    a[i] = int64(c)

                return box(a[111])
        """
        c = self.compile(codestr, modname="foo.py")
        m = self.find_code(c, "m")
        self.assertLoadConstInBytecode(m, 111)
        self.assertNotInBytecode(m, "PRIMITIVE_LOAD_CONST")
        self.assertInBytecode(m, "PRIMITIVE_UNBOX")
        self.assertInBytecode(m, "SEQUENCE_GET", SEQ_ARRAY_INT64)
        with self.in_module(codestr) as mod:
            m = mod.m
            actual = m()
            self.assertEqual(actual, 111)

    def test_array_get_dynamic_idx(self):
        codestr = """
            from __static__ import Array, int64, box

            def x():
                return 33

            def m() -> int:
                n: int = 121
                content = list(range(n))
                a = Array[int64](n)
                for i, c in enumerate(content):
                    a[i] = int64(c)
                return box(a[x()])
        """
        with self.in_module(codestr) as mod:
            m = mod.m
            actual = m()
            self.assertEqual(actual, 33)

    def test_array_get_failure(self):
        codestr = """
            from __static__ import Array, int64, box

            def m() -> int:
                a = Array[int64](3)
                return box(a[20])
        """
        with self.in_module(codestr) as mod:
            m = mod.m
            with self.assertRaisesRegex(IndexError, "index out of range"):
                m()

    def test_array_get_negative_idx(self):
        codestr = """
            from __static__ import Array, int64, box

            def m() -> int:
                content = [1, 3, -5]
                a = Array[int64](3)
                for i, c in enumerate(content):
                    a[i] = int64(c)
                return box(a[-1])
        """
        with self.in_module(codestr) as mod:
            m = mod.m
            self.assertEqual(m(), -5)

    # Note: This testcase actually ensures that we don't crash when the JIT is enabled and
    # such an error occurs
    def test_array_call_typecheck(self):
        codestr = """
            from __static__ import Array, int64
            def h(x: Array[int64]) -> int64:
                return x[0]
        """
        error_msg = re.escape(
            "h expected '__static__.staticarray' for argument x, got 'list'"
        )
        with self.in_module(codestr) as mod:
            with self.assertRaisesRegex(StaticTypeError, error_msg):
                mod.h(["B"])

    # Note: This testcase actually ensures that we don't crash when the JIT is enabled and
    # such an error occurs
    def test_array_call_typecheck_double(self):
        codestr = """
            from __static__ import Array, int64, double, box
            def h(x: Array[int64]) -> double:
                return double(float(box(x[0])))
        """
        error_msg = re.escape(
            "h expected '__static__.staticarray' for argument x, got 'list'"
        )
        with self.in_module(codestr) as mod:
            with self.assertRaisesRegex(StaticTypeError, error_msg):
                mod.h(["B"])

    def test_array_set_signed(self):
        signs = ["-", ""]
        value = 77

        for sign in signs:
            codestr = f"""
                from __static__ import Array, int64

                def m() -> Array[int64]:
                    a = Array[int64](3)
                    a[0] = 1
                    a[1] = 3
                    a[2] = -5

                    a[1] = {sign}{value}
                    return a
            """
            with self.subTest(type=type, sign=sign):
                val = -value if sign else value
                c = self.compile(codestr, modname="foo.py")
                m = self.find_code(c, "m")
                self.assertInBytecode(m, "PRIMITIVE_LOAD_CONST", (val, TYPED_INT64))
                self.assertLoadConstInBytecode(m, 1)
                self.assertInBytecode(m, "SEQUENCE_SET", SEQ_ARRAY_INT64)
                with self.in_module(codestr) as mod:
                    m = mod.m
                    if sign:
                        expected = -value
                    else:
                        expected = value
                    result = m()
                    self.assertEqual(
                        list(result),
                        [1, expected, -5],
                        f"Failing case: {type}, {sign}",
                    )

    def test_array_set_negative_idx(self):
        codestr = """
            from __static__ import Array, int64

            def m() -> Array[int64]:
                a = Array[int64](3)
                a[0] = 1
                a[1] = 3
                a[2] = -5

                a[-2] = 7
                return a
        """
        c = self.compile(codestr, modname="foo.py")
        m = self.find_code(c, "m")
        self.assertInBytecode(m, "PRIMITIVE_LOAD_CONST", (7, TYPED_INT64))
        self.assertInBytecode(m, "LOAD_CONST", -2)
        self.assertInBytecode(m, "SEQUENCE_SET", SEQ_ARRAY_INT64)
        with self.in_module(codestr) as mod:
            m = mod.m
            self.assertEqual(list(m()), [1, 7, -5])

    def test_array_set_failure(self) -> object:
        codestr = """
            from __static__ import Array, int64

            def m() -> Array[int64]:
                a = Array[int64](3)
                a[-100] = 7
                return a
        """
        c = self.compile(codestr, modname="foo.py")
        m = self.find_code(c, "m")
        self.assertInBytecode(m, "PRIMITIVE_LOAD_CONST", (7, TYPED_INT64))
        self.assertInBytecode(m, "SEQUENCE_SET", SEQ_ARRAY_INT64)
        with self.in_module(codestr) as mod:
            m = mod.m
            with self.assertRaisesRegex(IndexError, "index out of range"):
                m()

    def test_array_negative_idx_below_length(self):
        codestr = """
            from __static__ import Array, int64, box

            def load(a: Array[int64], i: int64) -> int:
                return box(a[i])

            def store(a: Array[int64], i: int64) -> None:
                a[i] = 7
        """
        with self.in_module(codestr) as mod:
            # Exercise the interpreter's SEQUENCE_GET/SEQUENCE_SET; the JIT's
            # bounds check is tested separately.
            load = cinderx.jit.jit_suppress(mod.load)
            store = cinderx.jit.jit_suppress(mod.store)
            a = Array[int64](3)
            for i in (-4, -6):
                with self.subTest(i=i):
                    with self.assertRaisesRegex(IndexError, "index out of range"):
                        load(a, i)
                    with self.assertRaisesRegex(IndexError, "index out of range"):
                        store(a, i)
            self.assertEqual(list(a), [0, 0, 0])

    def test_array_set_failure_invalid_subscript(self):
        codestr = """
            from __static__ import Array, int64

            def x():
                return object()

            def m() -> Array[int64]:
                a = Array[int64](6)
                a[x()] = 7
                return a
        """
        c = self.compile(codestr, modname="foo.py")
        m = self.find_code(c, "m")
        self.assertInBytecode(m, "PRIMITIVE_LOAD_CONST", (7, TYPED_INT64))
        with self.in_module(codestr) as mod:
            m = mod.m
            with self.assertRaisesRegex(
                TypeError, "sequence index must be integer, not 'object'"
            ):
                m()

    def test_array_set_success_dynamic_subscript(self):
        codestr = """
            from __static__ import Array, int64

            def x():
                return 1

            def m() -> Array[int64]:
                a = Array[int64](3)
                a[x()] = 37
                return a
        """
        c = self.compile(codestr, modname="foo.py")
        m = self.find_code(c, "m")
        self.assertInBytecode(m, "PRIMITIVE_LOAD_CONST", (37, TYPED_INT64))
        with self.in_module(codestr) as mod:
            m = mod.m
            r = m()
            self.assertEqual(list(r), [0, 37, 0])

    def test_array_set_success_dynamic_subscript_2(self):
        codestr = """
            from __static__ import Array, int64

            def x():
                return 1

            def m() -> Array[int64]:
                a = Array[int64](3)
                v: int64 = 37
                a[x()] = v
                return a
        """
        c = self.compile(codestr, modname="foo.py")
        m = self.find_code(c, "m")
        self.assertInBytecode(m, "PRIMITIVE_LOAD_CONST", (37, TYPED_INT64))
        with self.in_module(codestr) as mod:
            m = mod.m
            r = m()
            self.assertEqual(list(r), [0, 37, 0])

    def test_array_del_primitive_index_boxes_index(self):
        for index_type in ("int64", "int8"):
            with self.subTest(index_type=index_type):
                codestr = f"""
                    from __static__ import Array, int8, int64

                    def f(x: Array[int64]) -> None:
                        i: {index_type} = 1
                        del x[i]
                """
                f = self.find_code(self.compile(codestr, modname="foo"), name="f")
                self.assertInBytecode(f, "PRIMITIVE_BOX")

    def check_primitive_index(self, mod):
        # Unannotated like the other Array tests in this file: `Array[int64]`
        # is a static type the type checker does not model.
        def make():
            a = Array[int64](3)
            a[0], a[1], a[2] = 10, 11, 12
            return a

        for kind in ARRAY_INT_INDEX_KINDS:
            load, store = getattr(mod, f"load_{kind}"), getattr(mod, f"store_{kind}")
            self.assertEqual(load(make()), 11, kind)
            array = make()
            store(array)
            self.assertEqual(list(array), [10, 42, 12], kind)
        # A double is not a valid index; the generic subscript opcodes raise
        # the same error the interpreter does.
        for name in ("load_double", "store_double", "del_double"):
            array = make()
            with self.assertRaises(TypeError, msg=name):
                getattr(mod, name)(array)
            self.assertEqual(list(array), [10, 11, 12], name)

    def test_non_int64_primitive_index(self):
        with self.in_module(ARRAY_PRIMITIVE_INDEX) as mod:
            self.check_primitive_index(mod)
            # SEQUENCE_GET/SET take an int64 index, so every other primitive
            # int is converted to one first.
            for kind in ARRAY_INT_INDEX_KINDS:
                if kind != "int64":
                    for f in (
                        getattr(mod, f"load_{kind}"),
                        getattr(mod, f"store_{kind}"),
                    ):
                        self.assertInBytecode(f, "CONVERT_PRIMITIVE")

    @skip_unless_jit("compiles each function with the JIT")
    @run_in_fork
    def test_non_int64_primitive_index_converts_in_hir(self):
        # The JIT's results are the same either way for most kinds, because
        # it keeps a narrow int extended, so assert the conversion itself:
        # every non-int64 index reaches HIR as a PrimitiveConvert.
        with self.in_module(ARRAY_PARAM_INDEX) as mod:
            for kind in ARRAY_INT_INDEX_KINDS:
                f = getattr(mod, f"param_{kind}")
                self.assertTrue(cinderx.jit.force_compile(f), kind)
                counts = cinderx.jit.get_function_hir_opcode_counts(f)
                self.assertIsNotNone(counts, kind)
                if kind == "int64":
                    self.assertNotIn("PrimitiveConvert", counts, kind)
                else:
                    self.assertIn("PrimitiveConvert", counts, kind)

    @skip_unless_jit("compiles each function with the JIT")
    @run_in_fork
    def test_non_int64_primitive_index_jit(self):
        # Without the conversion the JIT gets an index that is not an int64,
        # and aborts compiling (cbool) or uses the raw register (double).
        with self.in_module(ARRAY_PRIMITIVE_INDEX) as mod:
            names = [
                f"{op}_{kind}"
                for kind in ARRAY_INT_INDEX_KINDS
                for op in ("load", "store")
            ]
            names += ["load_double", "store_double", "del_double"]
            for name in names:
                self.assertTrue(cinderx.jit.force_compile(getattr(mod, name)), name)
            self.check_primitive_index(mod)

    def test_fast_forloop(self):
        codestr = """
            from __static__ import Array, int64

            def f() -> int64:
                a: Array[int64] = Array[int64](3)

                a[0] = 1
                a[1] = 2
                a[2] = 3

                sum: int64 = 0
                for el in a:
                    sum += el
                return sum
        """
        with self.in_module(codestr) as mod:
            self.assertInBytecode(
                mod.f, "SEQUENCE_GET", SEQ_ARRAY_INT64 | SEQ_SUBSCR_UNCHECKED
            )
            self.assertEqual(mod.f(), 6)

    def test_no_forloop_unpack_fails(self):
        codestr = """
            from __static__ import Array, int64

            def f() -> int64:
                a: Array[int64] = Array[int64](3)

                a[0] = 1
                a[1] = 2
                a[2] = 3

                sum: int64 = 0
                for el, b in a:
                    sum += el
                return sum
        """
        with self.assertRaisesRegex(
            TypedSyntaxError,
            r"cannot unpack multiple values from Array\[int64] while iterating",
        ):
            self.compile(codestr, modname="foo.py")
