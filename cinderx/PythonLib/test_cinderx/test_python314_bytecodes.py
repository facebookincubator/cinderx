# Copyright (c) Meta Platforms, Inc. and affiliates.

import dis
import opcode
import sys
import types
import unittest
from typing import Callable

import cinderx.jit
import cinderx.test_support as cinder_support
from cinderx.test_support import passUnless, undo_fail_decorators


def one():
    return 1


def _reassemble_for_jit(ops, shell_function):
    """
    Takes a list of (opcode: str, arg: int) pairs and and replaces the
    shell_function's code with these. Returns the shell_function
    wrapped up using the cinder_support functions failUnlessJITCompiled
    and fail_if_deopt. The shell function is modified.
    """
    code_list = []
    cache_op = opcode.opmap["CACHE"]
    for op, arg in ops:
        code_list.append(opcode.opmap[op])
        code_list.append(arg)
        # Emit the inline-cache (CACHE) code units the runtime expects after
        # this opcode. The count is version-dependent (e.g. RESUME gained an
        # inline cache in 3.15), so query it dynamically rather than hardcoding.
        for _ in range(dis._get_cache_size(op)):
            code_list.append(cache_op)
            code_list.append(0)
    co = shell_function.__code__
    new_code = types.CodeType(
        co.co_argcount,
        co.co_posonlyargcount,
        co.co_kwonlyargcount,
        co.co_nlocals,
        co.co_stacksize,
        co.co_flags,
        bytes(code_list),
        co.co_consts,
        co.co_names,
        co.co_varnames,
        co.co_filename,
        co.co_name,
        co.co_qualname,
        co.co_firstlineno,
        co.co_linetable,
        co.co_exceptiontable,
        co.co_freevars,
        co.co_cellvars,
    )
    shell_function.__code__ = new_code
    f = cinder_support.failUnlessJITCompiled(shell_function)
    f = cinder_support.fail_if_deopt(f)
    return f


def _patch_oparg(func, opname, oparg):
    """Replace the oparg of func's first `opname` instruction."""
    code = func.__code__
    raw = bytearray(code.co_code)
    op = opcode.opmap[opname]
    idx = next(i for i in range(0, len(raw), 2) if raw[i] == op)
    raw[idx + 1] = oparg
    func.__code__ = code.replace(co_code=bytes(raw))
    return func


def _with_invalid_compare_op(func):
    """
    Replace func's first COMPARE_OP with an invalid comparison (op 6; Py_GE is
    5). Callers put it on a branch that never runs, so the function still works
    interpreted.
    """
    return _patch_oparg(func, "COMPARE_OP", 6 << 5)


def _valid_compare_callee(a, b):
    if a:
        return a < b
    return b


@_with_invalid_compare_op
def _invalid_compare_callee(a, b):
    if a:
        return a < b
    return b


# Myself and LLMs tried really hard but we couldn't figure out a way to
# write a function in pure Python that has LOAD_FAST_LOAD_FAST. It
# still might be possible to generate though so here's a bytecode-level
# test.
def x(a, b):
    pass


x_prime: Callable[[object, object], object] = lambda x, y: None
interpolation: Callable[[], object] = lambda: None
exception_group: Callable[[], object] = lambda: None
build_template: Callable[[], object] = lambda: None

if sys.version_info >= (3, 14):
    x_prime: Callable[[object, object], object] = _reassemble_for_jit(
        [
            ("RESUME", 0),
            ("LOAD_FAST_LOAD_FAST", 1),  # pushes a (arg 0) then b (arg 1)
            ("BUILD_TUPLE", 2),
            ("RETURN_VALUE", 0),
        ],
        x,
    )

    # Wrap this in an exec() to avoid breaking tests for earlier versions
    # of Python which don't support the new syntax.
    exec(
        """
@cinder_support.fail_if_deopt
@cinder_support.failUnlessJITCompiled
def interpolation():
    return t"The value is {42} {42!r} {42.:.2f}"

@cinder_support.failUnlessJITCompiled
def exception_group():
    try:
        raise ExceptionGroup(
            "test", [ValueError("error1"), TypeError("error2")]
        )
    except* ValueError:
        pass
    except* TypeError:
        pass

@cinder_support.fail_if_deopt
@cinder_support.failUnlessJITCompiled
def build_template():
    return t"foo"

""",
        globals(),
        globals(),
    )


@passUnless(sys.version_info >= (3, 14), "Python 3.14+ only")
class Python314Bytecodes(cinder_support.CinderXTestCase):
    def test_LOAD_SMALL_INT(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            return 1

        self.assertEqual(x(), 1)
        self.assertBytecodeContains(x, "LOAD_SMALL_INT")

    def test_LOAD_FAST_BORROW(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            a = 1
            return a

        self.assertEqual(x(), 1)
        self.assertBytecodeContains(x, "LOAD_FAST_BORROW")

    def test_LOAD_FAST_BORROW_LOAD_FAST_BORROW(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            a = 1
            b = 2
            return a + b

        self.assertEqual(x(), 3)
        self.assertBytecodeContains(x, "LOAD_FAST_BORROW_LOAD_FAST_BORROW")

    def test_STORE_FAST_LOAD_FAST(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            # Store the loaded value so it needs a strong reference: since 3.16
            # a borrowable LOAD_FAST is not fused into STORE_FAST_LOAD_FAST.
            return [(j := i) + j for i in [1, 2]]

        self.assertEqual(sum(x()), 6)
        self.assertBytecodeContains(x, "STORE_FAST_LOAD_FAST")

    def test_STORE_FAST_STORE_FAST(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            x, y = (1, 2)
            return x + y

        self.assertEqual(x(), 3)
        self.assertBytecodeContains(x, "STORE_FAST_STORE_FAST")

    def test_LOAD_FAST_LOAD_FAST(self):
        self.assertEqual(x_prime(1, 2), (1, 2))
        self.assertBytecodeContains(x, "LOAD_FAST_LOAD_FAST")

    @cinder_support.skip_unless_jit("SWAP 1 asserts in debug interpreters")
    def test_SWAP_1(self):
        # TorchDynamo emits SWAP 1, which CPython runs as a no-op.
        def shell(a, b):
            return a, b

        f = _reassemble_for_jit(
            [
                ("RESUME", 0),
                ("LOAD_FAST", 0),
                ("LOAD_FAST", 1),
                ("SWAP", 1),
                ("BUILD_TUPLE", 2),
                ("RETURN_VALUE", 0),
            ],
            shell,
        )
        self.assertEqual(f(1, 2), (1, 2))
        self.assertBytecodeContains(f, "SWAP", 1)

    def test_BINARY_OP_oparg_SUBSCR(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            return [1, 2][0]

        self.assertEqual(x(), 1)
        self.assertBytecodeContains(x, "BINARY_OP")

    def test_LOAD_ATTR_CALL_unbound(self):
        class C:
            def m(self, v):
                return 1 + v

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(o):
            return o.m(2)

        self.assertEqual(x(C()), 3)
        self.assertBytecodeContains(x, "LOAD_ATTR")
        self.assertBytecodeContains(x, "CALL")

    def test_LOAD_ATTR_CALL_bound(self):
        class C:
            def m(self, v):
                return 1 + v

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(o):
            return o.m(2)

        self.assertEqual(x(C()), 3)
        self.assertBytecodeContains(x, "LOAD_ATTR")
        self.assertBytecodeContains(x, "CALL")

    def test_LOAD_ATTR_CALL_bound_via_attr(self):
        class C:
            def m(self, v):
                return 1 + v

            def __getattr__(self, name):
                return self.m  # Returns bound method

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(o):
            return o.m_attr(2)

        self.assertEqual(x(C()), 3)
        self.assertBytecodeContains(x, "LOAD_ATTR")
        self.assertBytecodeContains(x, "CALL")

    def test_LOAD_ATTR_CALL_err(self):
        class C:
            def m(self, v):
                return 1 + v

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(o):
            return o.err(2)

        with self.assertRaises(AttributeError):
            x(C())

        self.assertBytecodeContains(x, "LOAD_ATTR")
        self.assertBytecodeContains(x, "CALL")

    def test_DICT_MERGE(self):
        def y(i=1, j=2):
            return i * j

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(k):
            return y(i=2, **k)

        self.assertEqual(x({"j": 3}), 6)
        self.assertBytecodeContains(x, "DICT_MERGE")

    @cinder_support.skip_unless_jit("Checks JIT handling of a hand-built oparg")
    def test_DICT_MERGE_oparg_2(self):
        # CPython accepts any DICT_MERGE oparg >= 1; codegen only emits 1.
        def shell(fn, a, base_kw, kw):
            return [a, a, a, a, a, a]

        f = _reassemble_for_jit(
            [
                ("RESUME", 0),
                ("LOAD_FAST", 0),
                ("PUSH_NULL", 0),
                ("LOAD_FAST", 1),
                ("BUILD_MAP", 0),
                ("LOAD_FAST", 2),
                ("DICT_MERGE", 1),
                ("LOAD_FAST", 1),
                ("LOAD_FAST", 3),
                ("DICT_MERGE", 2),
                ("POP_TOP", 0),
                ("CALL_FUNCTION_EX", 0),
                ("RETURN_VALUE", 0),
            ],
            shell,
        )

        def target(*a, **k):
            return a, k

        self.assertEqual(f(target, (1,), {"x": 2}, {"y": 3}), ((1,), {"x": 2, "y": 3}))
        self.assertBytecodeContains(f, "DICT_MERGE", 2)
        # Duplicate-key errors still name the callable on 3.15+.
        with self.assertRaisesRegex(
            TypeError, r"target\(\) got multiple values for keyword argument 'x'"
        ):
            undo_fail_decorators(f)(target, (), {"x": 2}, {"x": 3})

    @cinder_support.skip_unless_jit("Checks JIT handling of a hand-built oparg")
    def test_COPY_FREE_VARS_0(self):
        # CPython runs COPY_FREE_VARS 0 as a no-op in a function without free
        # variables.
        def shell(a):
            return a

        f = _reassemble_for_jit(
            [
                ("COPY_FREE_VARS", 0),
                ("RESUME", 0),
                ("LOAD_FAST", 0),
                ("RETURN_VALUE", 0),
            ],
            shell,
        )
        self.assertEqual(f(1), 1)
        self.assertBytecodeContains(f, "COPY_FREE_VARS", 0)

    @cinder_support.skip_unless_jit("Checks JIT compile failure")
    def test_invalid_COMPARE_OP_fails_compile(self):
        @_with_invalid_compare_op
        def f(a, b):
            if a:
                return a < b
            return b

        with self.assertRaisesRegex(RuntimeError, "PYJIT_RESULT_UNKNOWN_ERROR"):
            cinderx.jit.force_compile(f)
        self.assertFalse(cinderx.jit.is_jit_compiled(f))
        self.assertEqual(f(0, 2), 2)

    @cinder_support.skip_unless_jit("Checks JIT compile failure")
    def test_stack_depth_beyond_stack_fails_compile(self):
        for opname in ("COPY", "SWAP"):
            with self.subTest(opname=opname):

                def f(a, b):
                    if a:
                        return 0 < a < b
                    return b

                # The chained comparison uses COPY and SWAP on a branch that
                # never runs; point them far below the bottom of the stack.
                _patch_oparg(f, opname, 50)
                with self.assertRaisesRegex(RuntimeError, "PYJIT_RESULT_UNKNOWN_ERROR"):
                    cinderx.jit.force_compile(f)
                self.assertFalse(cinderx.jit.is_jit_compiled(f))
                self.assertEqual(f(0, 2), 2)

    @cinder_support.skip_unless_jit("Checks JIT compile failure")
    def test_pop_beyond_stack_fails_compile(self):
        def f(a, b):
            if a:
                return (a, b)
            return b

        # BUILD_TUPLE on a branch that never runs pops far more values than the
        # stack holds.
        _patch_oparg(f, "BUILD_TUPLE", 50)
        with self.assertRaisesRegex(RuntimeError, "PYJIT_RESULT_UNKNOWN_ERROR"):
            cinderx.jit.force_compile(f)
        self.assertFalse(cinderx.jit.is_jit_compiled(f))
        self.assertEqual(f(0, 2), 2)

    @cinder_support.skip_unless_jit("Checks JIT inlining failure")
    def test_invalid_COMPARE_OP_callee_not_inlined(self):
        def valid_caller(b):
            return _valid_compare_callee(0, b) + 1

        def invalid_caller(b):
            return _invalid_compare_callee(0, b) + 1

        was_enabled = cinderx.jit.is_hir_inliner_enabled()
        cinderx.jit.enable_hir_inliner()
        try:
            cinderx.jit.force_compile(valid_caller)
            cinderx.jit.force_compile(invalid_caller)
        finally:
            if not was_enabled:
                cinderx.jit.disable_hir_inliner()

        self.assertEqual(cinderx.jit.get_num_inlined_functions(valid_caller), 1)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(invalid_caller), 0)
        self.assertTrue(cinderx.jit.is_jit_compiled(invalid_caller))
        self.assertEqual(invalid_caller(2), 3)

    def test_LOAD_SUPER_ATTR_CALL_bound(self):
        class A:
            attr = lambda _: 1  # noqa: E731

        class B(A):
            pass

            @cinder_support.fail_if_deopt
            @cinder_support.failUnlessJITCompiled
            def m(self):
                return super().attr()

        self.assertEqual(B().m(), 1)
        self.assertBytecodeContains(B.m, "LOAD_SUPER_ATTR")
        self.assertBytecodeContains(B.m, "CALL")

    def test_LOAD_GLOBAL_CALL(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def f():
            return one()

        self.assertEqual(f(), 1)
        self.assertBytecodeContains(f, "LOAD_GLOBAL")
        self.assertBytecodeContains(f, "CALL")

    def test_CALL_INTRINSIC_1(self):
        def y(*args):
            return sum(args)

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(*args):
            return y(1, *args)

        self.assertEqual(x(2), 3)

        self.assertBytecodeContains(x, "CALL_INTRINSIC_1")

    def test_CALL_INTRINSIC_2(self):
        # This test actually only tests JIT compilation of CALL_INTRINSIC_2.
        # The code below will deopt when the exception is raised so the
        # CALL_INTRINSIC_2 will never be executed by the JIT.
        #
        # In theory we should be able execute CALL_INTRINSIC_2 in the JIT but I
        # don't think it's possible for us to create a function which will do
        # this with 3.14. CALL_INTRINSIC_2 is mostly used as part of evaluating
        # generic type args and in handling exceptions, neither of which we do
        # in the JIT.

        try:
            exception_group()
        except ExceptionGroup:
            pass
        self.assertBytecodeContains(exception_group, "CALL_INTRINSIC_2")

    def test_COMPARE_OP(self):
        # This is just a very quick test to verify we're now basically using
        # the correct comparison operations. The comparison operator value was
        # off by 1 bit before we took into account the new coercion flag.

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            return 1 == 1

        self.assertEqual(x(), True)
        self.assertBytecodeContains(x, "COMPARE_OP")

    def test_COMPARE_OP_with_bool_coercion(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            if 1 == 2:
                return 2
            return 1

        self.assertEqual(x(), 1)
        self.assertBytecodeContains(x, "COMPARE_OP", 88)  # bit 5 set

    def test_COMPARE_OP_without_bool_coercion(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            return 1 == 2

        self.assertEqual(x(), False)
        self.assertBytecodeContains(x, "COMPARE_OP", 72)  # bit 5 not set

    def test_TO_BOOL_and_POP_JUMP_IF_FALSE(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(a):
            if a:
                return 1

        self.assertEqual(x(2), 1)
        self.assertBytecodeContains(x, "TO_BOOL")
        self.assertBytecodeContains(x, "POP_JUMP_IF_FALSE")

    def test_POP_ITER(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            for y in range(2):
                return y

        self.assertEqual(x(), 0)
        self.assertBytecodeContains(x, "POP_ITER")

    def test_BUILD_TEMPLATE(self):
        # Wrap this in an exec() to avoid breaking tests for earlier versions
        # of Python which don't support the new syntax.
        t = build_template()
        self.assertEqual(t.strings, ("foo",))
        self.assertEqual(t.interpolations, ())
        self.assertBytecodeContains(build_template, "BUILD_TEMPLATE")

    def test_FORMAT_WITH_SPEC(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            value = 42
            return f"{value:.2f}"

        self.assertEqual(x(), "42.00")
        self.assertBytecodeContains(x, "FORMAT_WITH_SPEC")

    def test_FORMAT_SIMPLE(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(forty_two):
            return f"{'42'} {42} {forty_two}"

        self.assertEqual(x("42"), "42 42 42")
        self.assertBytecodeContains(x, "FORMAT_SIMPLE")

    def test_BUILD_INTERPOLATION(self):
        from string.templatelib import Interpolation

        t = interpolation()
        self.assertEqual(t.strings, ("The value is ", " ", " ", ""))
        match t.interpolations:
            case (
                Interpolation(42, "42", None, ""),
                Interpolation(42, "42", "r", ""),
                Interpolation(42.0, "42.", None, ".2f"),
            ):
                pass
            case _:
                self.fail(f"interpolations mismatch: {t.interpolations}")
        self.assertBytecodeContains(interpolation, "BUILD_INTERPOLATION")

    def test_LOAD_COMMON_CONSTANT(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x(a):
            assert a

        x(True)

        # pytest overwrites assert statements and destroys LOAD_COMMON_CONSTANT
        # bytecodes.
        inner_x = undo_fail_decorators(x)
        for inst in dis.get_instructions(inner_x):
            if inst.opname == "LOAD_GLOBAL" and "pytest" in inst.argval:
                return

        self.assertBytecodeContains(x, "LOAD_COMMON_CONSTANT")

    def test_LOAD_SPECIAL(self):
        class DummyCM:
            def __exit__(self, *_args):
                pass

            def __enter__(self):
                return self

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            with DummyCM():
                pass

        self.assertEqual(x(), None)
        self.assertBytecodeContains(x, "LOAD_SPECIAL")

    def test_LOAD_SPECIAL_fail(self):
        class InvalidCM:
            pass

        @cinder_support.failUnlessJITCompiled
        def x():
            with InvalidCM():
                pass

        with self.assertRaises(TypeError):
            x()
        self.assertBytecodeContains(x, "LOAD_SPECIAL")

    def test_CONVERT_VALUE(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            return f"{'42'!r}"

        self.assertEqual(x(), "'42'")
        self.assertBytecodeContains(x, "CONVERT_VALUE")

    def test_SET_FUNCTION_ATTRIBUTE(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            def inner(a=1, b=2, *args, **kwargs):
                return a + b

            return inner()

        self.assertEqual(x(), 3)
        self.assertBytecodeContains(x, "SET_FUNCTION_ATTRIBUTE")

    def test_SET_FUNCTION_ATTRIBUTE_annotate_qualname(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            def inner(a: int) -> int:
                return a

            return inner

        inner = x()
        self.assertEqual(
            inner.__annotate__.__qualname__,
            f"{undo_fail_decorators(x).__qualname__}.<locals>.inner.__annotate__",
        )
        self.assertEqual(inner.__annotations__, {"a": int, "return": int})

    def test_CALL_KW(self):
        def one(a=0):
            return a

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            return one(a=1)

        self.assertEqual(x(), 1)
        self.assertBytecodeContains(x, "CALL_KW")

    def test_LOAD_BUILD_CLASS(self):
        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            class TestClass:
                pass

            return TestClass()

        result = x()
        self.assertIsNotNone(result)
        self.assertEqual(result.__class__.__name__, "TestClass")
        self.assertBytecodeContains(x, "LOAD_BUILD_CLASS")

    def test_STORE_GLOBAL(self):
        global test_STORE_GLOBAL_v

        test_STORE_GLOBAL_v = 1

        @cinder_support.fail_if_deopt
        @cinder_support.failUnlessJITCompiled
        def x():
            global test_STORE_GLOBAL_v
            test_STORE_GLOBAL_v = 42

        x()
        self.assertEqual(test_STORE_GLOBAL_v, 42)
        self.assertBytecodeContains(x, "STORE_GLOBAL")


if __name__ == "__main__":
    unittest.main()
