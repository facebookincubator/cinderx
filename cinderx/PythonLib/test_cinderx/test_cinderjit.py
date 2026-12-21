# Copyright (c) Meta Platforms, Inc. and affiliates.

import asyncio
import builtins
import copy
import dis
import faulthandler
import gc
import importlib
import inspect
import pickle
import re
import subprocess
import sys
import tempfile
import textwrap
import traceback
import types
import unittest
import weakref
from collections.abc import Iterable
from typing import Any, Callable, cast, NoReturn, TYPE_CHECKING

try:
    _testcapi = importlib.import_module("_testcapi")
except ImportError:
    _testcapi = None

import cinderx.jit
import cinderx.test_support as cinder_support
from cinderx import freeze_type
from cinderx.compiler.consts import CO_SUPPRESS_JIT
from cinderx.jit import (
    compile_after_n_bytecodes,
    compile_after_n_calls,
    disable as disable_jit,
    force_compile,
    force_uncompile,
    is_jit_compiled,
    jit_suppress,
    jit_unsuppress,
)
from cinderx.test_support import (
    compiles_after_one_call,
    ENCODING,
    is_jit_compiled_after_call,
    is_oss,
    passIf,
    passUnless,
    run_in_fork,
    run_in_fresh_process,
    skip_if_ft,
    skip_if_prefork,
    skip_test_if_oss,
    skip_unless_jit,
    subprocess_env,
)

from .common import failUnlessHasOpcodes, with_globals

if TYPE_CHECKING:
    from .test_compiler.test_static.common import StaticTestBase
elif not is_oss():
    from .test_compiler.test_static.common import StaticTestBase
else:

    class StaticTestBase(unittest.TestCase):
        def in_module(self, *args: object, **kwargs: object) -> NoReturn:
            raise unittest.SkipTest("StaticTestBase is not available in OSS")


class ExampleException(Exception):
    pass


def firstlineno(func: Callable[..., object]) -> int:
    return func.__code__.co_firstlineno


@cinder_support.failUnlessJITCompiled
def func_to_be_inlined(x: int, y: int) -> int:
    return x + y


@cinder_support.failUnlessJITCompiled
def func_with_defaults(x: int = 1, y: int = 2) -> int:
    return x + y


@cinder_support.failUnlessJITCompiled
def func_with_varargs(x: int, *args: int) -> int:
    return x


@cinder_support.failUnlessJITCompiled
def func() -> int:
    a = func_to_be_inlined(2, 3)
    b = func_with_defaults()
    c = func_with_varargs(1, 2, 3)
    return a + b + c


def _compact_guard_calculate_ratio(matches: int, length: int) -> float:
    if length:
        return 2.0 * matches / length
    return 1.0


def _compact_guard_quick_ratio_like(a: list[int], b: list[int]) -> float:
    matches = 0
    for _elt in a:
        matches = matches + 1
    return _compact_guard_calculate_ratio(matches, len(a) + len(b))


def compiled_code_func() -> None:
    pass


def compiled_code_func_with_nested() -> Callable[[], int]:
    def nested():
        return 42

    return nested


def compiled_code_func_with_nested_global() -> Callable[[], object]:
    def nested():
        return NESTED_GLOBAL  # noqa: F821

    return nested


def compiled_code_func_with_nested_builtin() -> Callable[[], int]:
    def nested():
        return len(())

    return nested


def make_runtime_reference_functions() -> tuple[dict[str, Any], Any, Any]:
    namespace: dict[str, Any] = {}
    exec(
        """
def callee():
    return 42

def caller():
    return callee()
""",
        namespace,
    )
    return namespace, namespace["callee"], namespace["caller"]


class InlineCacheStatsTests(unittest.TestCase):
    @jit_suppress
    @passIf(
        not cinderx.jit.is_inline_cache_stats_collection_enabled(),
        "meaningless without inline cache stats collection enabled",
    )
    @skip_if_ft("T250369692: Inline caches disabled with free-threading")
    def test_load_method_cache_stats(self) -> None:
        # Clear inline cache stats of any collected data from importing
        # builtin modules
        cinderx.jit.get_and_clear_inline_cache_stats()

        import linecache

        class BinOps:
            def instance_mul(self, x, y):
                return x * y

            @staticmethod
            def mul(x, y):
                return x * y

        @cinder_support.failUnlessJITCompiled
        def trigger_load_method_with_stats():
            a = BinOps()
            a.instance_mul(100, 1)
            # Staticmethods are cached, but not when shadowed by an instance
            # attribute.  This should be a cache miss.
            a.mul = BinOps.mul
            a.mul(100, 1)

            # This should be a cache miss.
            b = linecache.getline("abc", 123)  # noqa: F841

            return a

        trigger_load_method_with_stats()
        stats = cinderx.jit.get_and_clear_inline_cache_stats()

        load_method_stats = stats["load_method_stats"]
        assert isinstance(load_method_stats, list)
        relevant_load_method_stats = list(
            filter(
                lambda stat: "test_cinderjit" in stat["filename"]
                and stat["method"] == "trigger_load_method_with_stats",
                load_method_stats,
            )
        )
        self.assertTrue(len(relevant_load_method_stats) == 3)
        misses = [cache["cache_misses"] for cache in relevant_load_method_stats]
        load_method_cache_misses = {k: v for miss in misses for k, v in miss.items()}

        self.assertEqual(
            load_method_cache_misses.get("module.getline"),
            {"count": 1, "reason": "WrongTpGetAttro"},
        )

        self.assertEqual(
            len(load_method_cache_misses), 2, repr(load_method_cache_misses)
        )
        del load_method_cache_misses["module.getline"]

        binops_mul = next(iter(load_method_cache_misses.items()))
        self.assertIn("test_cinderx.test_cinderjit:BinOps.mul", binops_mul[0])
        self.assertEqual(
            binops_mul[1],
            {"count": 1, "reason": "Uncategorized"},
        )


class FaulthandlerTracebackTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def f1(self, fd: int) -> None:
        self.f2(fd)

    @cinder_support.failUnlessJITCompiled
    def f2(self, fd: int) -> None:
        self.f3(fd)

    @cinder_support.failUnlessJITCompiled
    def f3(self, fd: int) -> None:
        faulthandler.dump_traceback(fd)

    def test_dumptraceback(self) -> None:
        expected = [
            f'  File "{__file__}", line {firstlineno(self.f3) + 2} in f3',
            f'  File "{__file__}", line {firstlineno(self.f2) + 2} in f2',
            f'  File "{__file__}", line {firstlineno(self.f1) + 2} in f1',
        ]
        with tempfile.TemporaryFile() as f:
            self.f1(f.fileno())
            f.seek(0)
            output = f.read().decode("ascii")
            lines = output.split("\n")
            # dump_traceback() dumps every thread, and other threads (e.g. the
            # JIT's background compile worker) can come first, so look for this
            # thread's section rather than assuming it's at the top.
            header = next(
                i for i, line in enumerate(lines) if line.startswith("Current thread")
            )
            self.assertEqual(lines[header + 1 : header + 1 + len(expected)], expected)


def _simpleFunc(a: object, b: object) -> tuple[object, object]:
    return a, b


class _CallableObj:
    def __call__(self, a: object, b: object) -> tuple[object, object, object]:
        return self, a, b


class CallKWArgsTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def test_call_basic_function_pos_and_kw(self) -> None:
        r = _simpleFunc(1, b=2)
        self.assertEqual(r, (1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_basic_function_kw_only(self) -> None:
        r = _simpleFunc(b=2, a=1)
        self.assertEqual(r, (1, 2))

        r = _simpleFunc(a=1, b=2)
        self.assertEqual(r, (1, 2))

    @staticmethod
    def _f1(a: object, b: object) -> tuple[object, object]:
        return a, b

    @cinder_support.failUnlessJITCompiled
    def test_call_class_static_pos_and_kw(self) -> None:
        r = CallKWArgsTests._f1(1, b=2)
        self.assertEqual(r, (1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_class_static_kw_only(self) -> None:
        r = CallKWArgsTests._f1(b=2, a=1)
        self.assertEqual(r, (1, 2))

    def _f2(self, a: object, b: object) -> tuple[object, object, object]:
        return self, a, b

    @cinder_support.failUnlessJITCompiled
    def test_call_method_kw_and_pos(self) -> None:
        r = self._f2(1, b=2)
        self.assertEqual(r, (self, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_method_kw_only(self) -> None:
        r = self._f2(b=2, a=1)
        self.assertEqual(r, (self, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_bound_method_kw_and_pos(self) -> None:
        f = self._f2
        r = f(1, b=2)
        self.assertEqual(r, (self, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_bound_method_kw_only(self) -> None:
        f = self._f2
        r = f(b=2, a=1)
        self.assertEqual(r, (self, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_obj_kw_and_pos(self) -> None:
        o = _CallableObj()
        r = o(1, b=2)
        self.assertEqual(r, (o, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_obj_kw_only(self) -> None:
        o = _CallableObj()
        r = o(b=2, a=1)
        self.assertEqual(r, (o, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_c_func(self) -> None:
        self.assertEqual(__import__("sys", globals=None), sys)

    @staticmethod
    @cinder_support.failUnlessJITCompiled
    def _f3(a: int, b: int = 2, c: int = 3, d: int = 4, e: int = 5) -> tuple[int, ...]:
        return a, b, c, d, e

    def test_call_kw_order(self) -> None:
        f = CallKWArgsTests._f3
        for _ in range(3):
            self.assertEqual(f(1, b=20, d=40), (1, 20, 3, 40, 5))
            self.assertEqual(f(1, d=40, b=20), (1, 20, 3, 40, 5))
            self.assertEqual(f(e=50, a=1, c=30), (1, 2, 30, 4, 50))
            self.assertEqual(f(1, e=50, b=20, d=40, c=30), (1, 20, 30, 40, 50))

    def test_call_kw_not_interned(self) -> None:
        f = CallKWArgsTests._f3
        # Keyword names built at runtime aren't interned.
        kwargs = {"".join(["c"]): 30, "".join(["b"]): 20}
        for _ in range(3):
            self.assertEqual(f(1, **kwargs), (1, 20, 30, 4, 5))

    def test_call_kw_errors(self) -> None:
        f = CallKWArgsTests._f3
        for _ in range(3):
            with self.assertRaisesRegex(TypeError, "multiple values"):
                f(1, 2, b=20)
            with self.assertRaisesRegex(TypeError, "multiple values"):
                f(1, c=30, **{"c": 31})
            with self.assertRaisesRegex(TypeError, "unexpected keyword"):
                f(1, c=30, z=0)
            with self.assertRaisesRegex(TypeError, "missing"):
                f(b=20, c=30)


class CallExTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def test_call_dynamic_kw_dict(self) -> None:
        r = _simpleFunc(**{"b": 2, "a": 1})
        self.assertEqual(r, (1, 2))

    class _DummyMapping:
        def keys(self):
            return ("a", "b")

        def __getitem__(self, k):
            return {"a": 1, "b": 2}[k]

    @cinder_support.failUnlessJITCompiled
    def test_call_dynamic_kw_dict_dummy(self) -> None:
        # pyrefly: ignore [bad-unpacking, missing-argument]
        r = _simpleFunc(**CallExTests._DummyMapping())
        self.assertEqual(r, (1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_dynamic_pos_tuple(self) -> None:
        r = _simpleFunc(*(1, 2))
        self.assertEqual(r, (1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_dynamic_pos_list(self) -> None:
        r = _simpleFunc(*[1, 2])
        self.assertEqual(r, (1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_dynamic_pos_and_kw(self) -> None:
        r = _simpleFunc(*(1,), **{"b": 2})
        self.assertEqual(r, (1, 2))

    @cinder_support.failUnlessJITCompiled
    def _doCall(self, args, kwargs):
        return _simpleFunc(*args, **kwargs)

    def test_invalid_kw_type(self) -> None:
        if sys.version_info >= (3, 15):
            err = r"Value after \*\* must be a mapping, not int"
        else:
            err = r"_simpleFunc\(\) argument after \*\* must be a mapping, not int"
        with self.assertRaisesRegex(TypeError, err):
            self._doCall([], 1)

    @skip_unless_jit("Exposes interpreter reference leak")
    def test_invalid_pos_type(self) -> None:
        err = r"_simpleFunc\(\) argument after \* must be an iterable, not int"
        with self.assertRaisesRegex(TypeError, err):
            self._doCall(1, {})

    @staticmethod
    def _f1(a: object, b: object) -> tuple[object, object]:
        return a, b

    @cinder_support.failUnlessJITCompiled
    def test_call_class_static_pos_and_kw(self) -> None:
        r = CallExTests._f1(*(1,), **{"b": 2})
        self.assertEqual(r, (1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_class_static_kw_only(self) -> None:
        r = CallKWArgsTests._f1(**{"b": 2, "a": 1})
        self.assertEqual(r, (1, 2))

    def _f2(self, a: object, b: object) -> tuple[object, object, object]:
        return self, a, b

    @cinder_support.failUnlessJITCompiled
    def test_call_method_kw_and_pos(self) -> None:
        r = self._f2(*(1,), **{"b": 2})
        self.assertEqual(r, (self, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_method_kw_only(self) -> None:
        r = self._f2(**{"b": 2, "a": 1})
        self.assertEqual(r, (self, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_bound_method_kw_and_pos(self) -> None:
        f = self._f2
        r = f(*(1,), **{"b": 2})
        self.assertEqual(r, (self, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_bound_method_kw_only(self) -> None:
        f = self._f2
        r = f(**{"b": 2, "a": 1})
        self.assertEqual(r, (self, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_obj_kw_and_pos(self) -> None:
        o = _CallableObj()
        r = o(*(1,), **{"b": 2})
        self.assertEqual(r, (o, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_obj_kw_only(self) -> None:
        o = _CallableObj()
        r = o(**{"b": 2, "a": 1})
        self.assertEqual(r, (o, 1, 2))

    @cinder_support.failUnlessJITCompiled
    def test_call_c_func_pos_only(self) -> None:
        self.assertEqual(len(*([2],)), 1)

    @cinder_support.failUnlessJITCompiled
    def test_call_c_func_pos_and_kw(self) -> None:
        self.assertEqual(__import__(*("sys",), **{"globals": None}), sys)


class SetNonDataDescrAttrTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("STORE_ATTR")
    def set_foo(self, obj: Any, val: object) -> None:
        obj.foo = val

    def setUp(self) -> None:
        class Descr:
            def __init__(self, name):
                self.name = name

            def __get__(self, obj, typ):
                return obj.__dict__[self.name]

        self.descr_type = Descr
        self.descr: Any = Descr("foo")

        class Test:
            foo = self.descr

        self.obj = Test()

    def test_set_when_changed_to_data_descr(self) -> None:
        # uncached
        self.set_foo(self.obj, 100)
        self.assertEqual(self.obj.foo, 100)

        # cached
        self.set_foo(self.obj, 200)
        self.assertEqual(self.obj.foo, 200)

        # convert into a data descriptor
        def setter(self, obj, val):
            self.invoked = True

        self.descr.__class__.__set__ = setter

        # setter doesn't modify the object, so obj.foo shouldn't change
        self.set_foo(self.obj, 300)
        self.assertEqual(self.obj.foo, 200)
        # Pyre can't follow through setter to see this dynamic
        # attribute.
        self.assertTrue(self.descr.invoked)


class GetSetNonDataDescrAttrTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("LOAD_ATTR")
    def get_foo(self, obj: Any) -> object:
        return obj.foo

    def setUp(self) -> None:
        class NonDataDescr:
            def __init__(self, val):
                self.val = val
                self.invoked_count = 0
                self.set_dict = True

            def __get__(self, obj, typ):
                self.invoked_count += 1
                if self.set_dict:
                    obj.__dict__["foo"] = self.val
                return self.val

        self.descr_type = NonDataDescr
        self.descr: Any = NonDataDescr("testing 123")

        class Test:
            foo = self.descr

        self.obj = Test()

    def test_get(self) -> None:
        # uncached
        self.assertEqual(self.get_foo(self.obj), "testing 123")
        self.assertEqual(self.descr.invoked_count, 1)

        # cached; __get__ should not be invoked as there is now a shadowing
        # entry in obj's __dict__
        self.assertEqual(self.get_foo(self.obj), "testing 123")
        self.assertEqual(self.descr.invoked_count, 1)

        # cached; __get__ should be invoked as there is not a shadowing
        # entry in obj2's __dict__
        obj2 = self.obj.__class__()
        self.assertEqual(self.get_foo(obj2), "testing 123")
        self.assertEqual(self.descr.invoked_count, 2)

    def test_get_when_changed_to_data_descr(self) -> None:
        # uncached
        self.assertEqual(self.get_foo(self.obj), "testing 123")
        self.assertEqual(self.descr.invoked_count, 1)

        # cached; __get__ should not be invoked as there is now a shadowing
        # entry in obj's __dict__
        self.assertEqual(self.get_foo(self.obj), "testing 123")
        self.assertEqual(self.descr.invoked_count, 1)

        # Convert descriptor into a data descr by modifying its type
        def setter(self, obj, val):
            pass

        self.descr.__class__.__set__ = setter

        # cached; __get__ should be invoked as self.descr is now a data descr
        self.assertEqual(self.get_foo(self.obj), "testing 123")
        self.assertEqual(self.descr.invoked_count, 2)

    def test_get_when_changed_to_classvar(self) -> None:
        # Don't set anything in the instance dict when the descriptor is
        # invoked. This ensures we don't early exit and bottom out into the
        # descriptor case.
        self.descr.set_dict = False

        # uncached
        self.assertEqual(self.get_foo(self.obj), "testing 123")
        self.assertEqual(self.descr.invoked_count, 1)

        # cached
        self.assertEqual(self.get_foo(self.obj), "testing 123")
        self.assertEqual(self.descr.invoked_count, 2)

        # Convert descriptor into a plain old value by changing the
        # descriptor's type
        class ClassVar:
            pass

        self.descr.__class__ = ClassVar

        # Cached; type check on descriptor's type should fail
        self.assertIs(self.get_foo(self.obj), self.descr)
        self.assertEqual(self.descr.invoked_count, 2)


class ClosureTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def test_cellvar(self) -> None:
        a = 1

        def foo():
            return a

        self.assertEqual(foo(), 1)

    @cinder_support.failUnlessJITCompiled
    def test_two_cellvars(self) -> None:
        a = 1
        b = 2

        def g():
            return a + b

        self.assertEqual(g(), 3)

    @cinder_support.failUnlessJITCompiled
    def test_cellvar_argument(self) -> None:
        def foo():
            self.assertEqual(1, 1)

        foo()

    @cinder_support.failUnlessJITCompiled
    def test_cellvar_argument_modified(self) -> None:
        self_ = self

        def foo():
            nonlocal self
            self = 1

        self_.assertIs(self, self_)

        foo()

        self_.assertEqual(self, 1)

    @cinder_support.failUnlessJITCompiled
    def _cellvar_unbound(self):
        b = a  # noqa: F821, F841
        a = 1

        def g():
            return a

    def test_cellvar_unbound(self) -> None:
        with self.assertRaises(UnboundLocalError) as ctx:
            self._cellvar_unbound()

        self.assertEqual(
            str(ctx.exception),
            "cannot access local variable 'a' where it is not associated with a value",
        )

    def test_freevars(self) -> None:
        x = 1

        @cinder_support.failUnlessJITCompiled
        def nested():
            return x

        x = 2

        self.assertEqual(nested(), 2)

    def test_freevars_multiple_closures(self) -> None:
        def get_func(a):
            @cinder_support.failUnlessJITCompiled
            def f():
                return a

            return f

        f1 = get_func(1)
        f2 = get_func(2)

        self.assertEqual(f1(), 1)
        self.assertEqual(f2(), 2)

    def test_nested_func(self) -> None:
        @cinder_support.failUnlessJITCompiled
        def add(a, b):
            return a + b

        self.assertEqual(add(1, 2), 3)
        self.assertEqual(add("eh", "bee"), "ehbee")

    @staticmethod
    def make_adder(a):
        @cinder_support.failUnlessJITCompiled
        def add(b):
            return a + b

        return add

    def test_nested_func_with_closure(self) -> None:
        add_3 = self.make_adder(3)
        add_7 = self.make_adder(7)

        self.assertEqual(add_3(10), 13)
        self.assertEqual(add_7(12), 19)
        self.assertEqual(add_3(add_7(-100)), -90)
        with self.assertRaises(TypeError):
            add_3("ok")

    def test_nested_func_with_different_globals(self) -> None:
        @cinder_support.failUnlessJITCompiled
        @with_globals({"A_GLOBAL_CONSTANT": 0xDEADBEEF})
        def return_global():
            return A_GLOBAL_CONSTANT  # noqa: F821

        self.assertEqual(return_global(), 0xDEADBEEF)

        return_other_global = with_globals({"A_GLOBAL_CONSTANT": 0xFACEB00C})(
            return_global
        )
        self.assertEqual(return_other_global(), 0xFACEB00C)

        self.assertEqual(return_global(), 0xDEADBEEF)
        self.assertEqual(return_other_global(), 0xFACEB00C)

    def test_nested_func_outlives_parent(self) -> None:
        @cinder_support.failUnlessJITCompiled
        def nested(x):
            @cinder_support.failUnlessJITCompiled
            def inner(y):
                return x + y

            return inner

        nested_ref = weakref.ref(nested)
        add_5 = nested(5)
        nested = None
        self.assertIsNone(nested_ref())
        self.assertEqual(add_5(10), 15)


class TempNameTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def _tmp_name(self, a: int, b: int) -> str:
        tmp1 = "hello"
        c = a + b  # noqa: F841
        return tmp1

    def test_tmp_name(self) -> None:
        self.assertEqual(self._tmp_name(1, 2), "hello")

    @cinder_support.failUnlessJITCompiled
    def test_tmp_name2(self) -> None:
        v0 = 5
        self.assertEqual(v0, 5)


# pyrefly: ignore [bad-argument-type]
@skip_test_if_oss("xxclassloader")
class JITCompileCrasherRegressionTests(StaticTestBase):
    @cinder_support.failUnlessJITCompiled
    def isinstance_optimization(self) -> bool:
        return isinstance(None, int) and True

    def test_isinstance_optimization(self) -> None:
        self.assertFalse(self.isinstance_optimization())

    @cinder_support.failUnlessJITCompiled
    def _fstring(self, flag: bool, it1: list[int], it2: list[int]) -> str | None:
        for a in it1:
            for b in it2:  # noqa: B007
                if flag:
                    return f"{a}"

    def test_fstring_no_fmt_spec_in_nested_loops_and_if(self) -> None:
        self.assertEqual(self._fstring(True, [1], [1]), "1")

    @cinder_support.failUnlessJITCompiled
    async def _sharedAwait(self, x, y, z):
        return await (x() if y else z())

    def test_shared_await(self) -> None:
        async def zero():
            return 0

        async def one():
            return 1

        with self.assertRaises(StopIteration) as exc:
            self._sharedAwait(zero, True, one).send(None)
        self.assertEqual(exc.exception.value, 0)

        with self.assertRaises(StopIteration) as exc:
            self._sharedAwait(zero, False, one).send(None)
        self.assertEqual(exc.exception.value, 1)

    @cinder_support.failUnlessJITCompiled
    def load_method_on_maybe_defined_value(self):
        # This function exists to make sure that we don't crash the compiler
        # when attempting to optimize load methods that occur on maybe-defined
        # values.
        try:
            pass
        except:  # noqa: B001
            x = 1
        return x.__index__()

    def test_load_method_on_maybe_defined_value(self) -> None:
        with self.assertRaises(NameError):
            self.load_method_on_maybe_defined_value()

    @run_in_fork
    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    def test_condbranch_codegen(self) -> None:
        codestr = """
            from __static__ import cbool
            from typing import Optional


            class Foo:
                def __init__(self, x: bool) -> None:
                    y = cbool(x)
                    self.start_offset_us: float = 0.0
                    self.y: cbool = y
        """
        with self.in_module(codestr) as mod:
            if hasattr(gc, "immortalize_heap"):
                gc.immortalize_heap()
            force_compile(mod.Foo.__init__)
            mod.Foo(True)

    @run_in_fork
    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    def test_double_undefined_on_loop_entry(self) -> None:
        # `step` is never read, so Static Python skips the zero-initializer it
        # emits for primitives that are read while possibly-undefined (see
        # test_uninit_for).  Its loop-header Phi then merges a double with the
        # undefined-local sentinel, which used to leave the Phi in an integer
        # register while its input stayed in a vector one.
        codestr = """
            from __static__ import box, double

            def f(n: int) -> float:
                total: double = 0.0
                for _ in range(n):
                    step: double = 1.5
                    total += step

                return box(total)
        """
        with self.in_module(codestr) as mod:
            force_compile(mod.f)
            self.assertEqual(mod.f(0), 0.0)
            self.assertEqual(mod.f(3), 4.5)

    def test_restore_materialized_parent_pyframe_in_gen_throw(self) -> None:
        # This reproduces a bug that causes the top frame in the shadow stack
        # to be out of sync with the top frame on the Python stack.
        #
        # When a generator that is thrown into is yielding from another generator
        # it does the following (see `_gen_throw` in genobject.c):
        #
        # 1. Save the top of the Python and shadow stacks to local variables.
        # 2. Set the top of Python and shadow stacks to the respective frames
        #    belonging to the generator.
        # 3. Throw the exception into the value from which it is yielding.
        # 4. Restore the top of the Python and shadow stacks to the values
        #    that were saved locally in (1).
        #
        # When running in shadow frame mode the Python frame for the shadow
        # frame at the top of the stack in (1) may be materialized in (3).
        # When the frame is materialized, the local copy that is used in (4)
        # will be incorrect and needs to be updated to match the materialized
        # frame.
        #
        # When run under shadow-frame mode when the CancelledError is thrown
        # into c, the following happens:
        #
        # 1. Execution enters `awaitable_throw` in classloader.c.
        # 2. `awaitable_throw` ends up calling `_gen_throw` for `c`.
        # 3. At this point, the top of the shadow stack is the shadow
        #    frame for `a` (not `b`, since `b` awaits a non-coroutine it
        #    does not do the save/restore dance for TOS). The top
        #    of the Python stack is NULL, since `a` has not had its
        #    frame materialized. These are saved as locals in `_gen_throw`.
        # 4. `c` throws into `d`, which materializes the Python frame
        #    for `a`.
        # 5. Execution returns to `_gen_throw` for `c`, which goes about
        #    restoring the top of the shadow stack and python stack. The top of
        #    the shadow stack hasn't changed, however, the top of Python stack
        #    has. We need to be careful to update the top of the Python stack
        #    to the materialized Python frame. Otherwise we'd restore it
        #    to the saved value, NULL, and the shadow stack and Python stack
        #    would be out of sync.
        # 6. `awaitable_throw` ends up invoking `ctxmgrwrp_exit`, which calls
        #    `PyEval_GetFrame`. `PyEval_GetFrame` materializes the Python
        #    frames for the shadow stack and returns `tstate->frame`.
        #    If the TOS gets out of sync in 5, we'll either fail consistency
        #    checks in debug mode, or return NULL from `PyEval_GetFrame`.
        #
        # Note that this particular repro requires using ContextDecorator
        # in non-static code.
        from __static__ import ContextDecorator

        async def a(child_fut, main_fut, box):
            return await b(child_fut, main_fut, box)

        async def b(child_fut, main_fut, box):
            return await c(child_fut, main_fut, box)

        @ContextDecorator()
        async def c(child_fut, main_fut, box):
            return await d(child_fut, main_fut, box)

        async def d(child_fut, main_fut, box):
            main_fut.set_result(True)
            try:
                await child_fut
            except:  # noqa: B001
                # force the frame to be materialized
                box[0].cr_frame
                raise

        async def main():
            child_fut = asyncio.Future()
            main_fut = asyncio.Future()
            box = [None]
            coro = a(child_fut, main_fut, box)
            box[0] = coro
            t = asyncio.create_task(coro)
            # wait for d to have started
            await main_fut

            t.cancel()
            await t

        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(main())

        if compiles_after_one_call():
            self.assertTrue(is_jit_compiled_after_call(a))
            self.assertTrue(is_jit_compiled_after_call(b))
            self.assertTrue(is_jit_compiled_after_call(c.__wrapped__))
            self.assertTrue(is_jit_compiled_after_call(d))

    def test_delete_fast_return(self) -> None:
        def foo(hmm):
            try:
                return hmm
            finally:
                del hmm

        force_compile(foo)
        self.assertEqual(foo([5]), [5])

    def test_compact_long_guard_codegen(self) -> None:
        # Inlining _compact_guard_calculate_ratio produces a float/int
        # BinaryOp with exact types, which simplifies to
        # GuardType<LongCompact>. Lowering that guard used to emit a Compare
        # without an output operand, crashing codegen when it tried to
        # materialize the result into a register.
        force_compile(_compact_guard_quick_ratio_like)
        self.assertEqual(_compact_guard_quick_ratio_like([1, 2, 3], [4, 5]), 1.2)


class TypeCallSimplificationTests(unittest.TestCase):
    def _namespace(self, src: str) -> dict[str, Any]:
        namespace: dict[str, Any] = {}
        exec(textwrap.dedent(src), namespace)
        return namespace

    def test_plain_type_call(self) -> None:
        ns = self._namespace(
            """
            class Widget:
                pass

            def make():
                return Widget()

            def make_and_set(value):
                widget = Widget()
                widget.value = value
                return widget
        """
        )
        self.assertTrue(force_compile(ns["make"]))
        self.assertTrue(force_compile(ns["make_and_set"]))
        first, second = ns["make"](), ns["make"]()
        self.assertIs(type(first), ns["Widget"])
        self.assertIsNot(first, second)
        widget = ns["make_and_set"](7)
        self.assertEqual(widget.value, 7)
        self.assertEqual(widget.__dict__, {"value": 7})

    def test_object_call(self) -> None:
        ns = self._namespace(
            """
            def make():
                return object()
        """
        )
        self.assertTrue(force_compile(ns["make"]))
        first, second = ns["make"](), ns["make"]()
        self.assertIs(type(first), object)
        self.assertIsNot(first, second)

    def test_new_override(self) -> None:
        ns = self._namespace(
            """
            calls = []
            SENTINEL = object()

            class Recording:
                def __new__(cls):
                    calls.append("new")
                    return super().__new__(cls)

            class Returning:
                def __new__(cls):
                    return SENTINEL

            def make_recording():
                return Recording()

            def make_returning():
                return Returning()
        """
        )
        self.assertTrue(force_compile(ns["make_recording"]))
        self.assertTrue(force_compile(ns["make_returning"]))
        self.assertIs(type(ns["make_recording"]()), ns["Recording"])
        self.assertEqual(ns["calls"], ["new"])
        self.assertIs(ns["make_returning"](), ns["SENTINEL"])

    def test_init_override(self) -> None:
        ns = self._namespace(
            """
            class Widget:
                def __init__(self):
                    self.value = 42

            def make():
                return Widget()
        """
        )
        self.assertTrue(force_compile(ns["make"]))
        self.assertEqual(ns["make"]().value, 42)

    def test_new_and_init_overrides(self) -> None:
        ns = self._namespace(
            """
            calls = []

            class Widget:
                def __new__(cls):
                    calls.append("new")
                    return super().__new__(cls)

                def __init__(self):
                    calls.append("init")
                    self.value = 42

            def make():
                return Widget()
        """
        )
        self.assertTrue(force_compile(ns["make"]))
        self.assertEqual(ns["make"]().value, 42)
        self.assertEqual(ns["calls"], ["new", "init"])

    def test_list_and_tuple_subclass_calls(self) -> None:
        ns = self._namespace(
            """
            class ListWidget(list):
                pass

            class TupleWidget(tuple):
                pass

            def make_list():
                return ListWidget((1, 2))

            def make_list_empty():
                return ListWidget()

            def make_tuple():
                return TupleWidget((1, 2))

            def make_tuple_empty():
                return TupleWidget()
        """
        )
        for name in (
            "make_list",
            "make_list_empty",
            "make_tuple",
            "make_tuple_empty",
        ):
            self.assertTrue(force_compile(ns[name]))
        self.assertEqual(ns["make_list"](), [1, 2])
        self.assertIs(type(ns["make_list"]()), ns["ListWidget"])
        self.assertEqual(ns["make_list_empty"](), [])
        self.assertEqual(ns["make_tuple"](), (1, 2))
        self.assertIs(type(ns["make_tuple"]()), ns["TupleWidget"])
        self.assertEqual(ns["make_tuple_empty"](), ())

    def test_plain_type_call_with_args_raises(self) -> None:
        ns = self._namespace(
            """
            class Widget:
                pass

            def make_one():
                return Widget(1)

            def make_kw():
                return Widget(x=1)
        """
        )
        self.assertTrue(force_compile(ns["make_one"]))
        self.assertTrue(force_compile(ns["make_kw"]))
        with self.assertRaises(TypeError):
            ns["make_one"]()
        with self.assertRaises(TypeError):
            ns["make_kw"]()

    def test_abstract_type_call_raises(self) -> None:
        ns = self._namespace(
            """
            from abc import ABCMeta, abstractmethod

            class Widget(metaclass=ABCMeta):
                @abstractmethod
                def run(self):
                    pass

            def make():
                return Widget()
        """
        )
        self.assertTrue(force_compile(ns["make"]))
        with self.assertRaises(TypeError):
            ns["make"]()

    def test_adding_init_after_compile(self) -> None:
        ns = self._namespace(
            """
            class Widget:
                pass

            def make():
                return Widget()
        """
        )
        make = ns["make"]
        self.assertTrue(force_compile(make))
        self.assertTrue(is_jit_compiled(make))
        self.assertFalse(hasattr(make(), "marked"))
        ns["Widget"].__init__ = lambda self: setattr(self, "marked", True)
        self.assertTrue(make().marked)
        self.assertTrue(make().marked)

    def test_adding_new_after_compile(self) -> None:
        ns = self._namespace(
            """
            calls = []

            class Widget:
                pass

            def make():
                return Widget()
        """
        )
        make = ns["make"]
        self.assertTrue(force_compile(make))
        self.assertTrue(is_jit_compiled(make))
        self.assertEqual(ns["calls"], [])
        calls = ns["calls"]

        def _new(cls):
            calls.append("new")
            return object.__new__(cls)

        ns["Widget"].__new__ = _new
        self.assertIs(type(make()), ns["Widget"])
        self.assertEqual(ns["calls"], ["new"])

    def test_metaclass_call(self) -> None:
        ns = self._namespace(
            """
            calls = []

            class PlainMeta(type):
                pass

            class CountingMeta(type):
                def __call__(cls, *args, **kwargs):
                    calls.append("call")
                    return super().__call__(*args, **kwargs)

            class PlainWidget(metaclass=PlainMeta):
                pass

            class CountedWidget(metaclass=CountingMeta):
                pass

            def make_plain():
                return PlainWidget()

            def make_counted():
                return CountedWidget()
        """
        )
        self.assertTrue(force_compile(ns["make_plain"]))
        self.assertTrue(force_compile(ns["make_counted"]))
        self.assertIs(type(ns["make_plain"]()), ns["PlainWidget"])
        self.assertIs(type(ns["make_counted"]()), ns["CountedWidget"])
        self.assertEqual(ns["calls"], ["call"])

    def test_init_with_args_and_kwargs(self) -> None:
        ns = self._namespace(
            """
            class Widget:
                def __init__(self, x, y=2, *, z=3):
                    self.values = (x, y, z)

            def make_pos(x):
                return Widget(x)

            def make_kw(x):
                return Widget(x, y=20)

            def make_all(x):
                return Widget(x, 20, z=30)

            def make_kwonly(x):
                return Widget(x, z=30)

            def make_missing():
                return Widget()
        """
        )
        for name in ("make_pos", "make_kw", "make_all", "make_kwonly", "make_missing"):
            self.assertTrue(force_compile(ns[name]))
        self.assertEqual(ns["make_pos"](1).values, (1, 2, 3))
        self.assertEqual(ns["make_kw"](1).values, (1, 20, 3))
        self.assertEqual(ns["make_all"](1).values, (1, 20, 30))
        self.assertEqual(ns["make_kwonly"](1).values, (1, 2, 30))
        with self.assertRaises(TypeError):
            ns["make_missing"]()

    def test_init_returning_non_none_raises(self) -> None:
        ns = self._namespace(
            """
            class Returning:
                def __init__(self):
                    return 1

            class Raising:
                def __init__(self):
                    raise ValueError("boom")

            def make_returning():
                return Returning()

            def make_raising():
                return Raising()
        """
        )
        self.assertTrue(force_compile(ns["make_returning"]))
        self.assertTrue(force_compile(ns["make_raising"]))
        with self.assertRaisesRegex(
            TypeError, "__init__\\(\\) should return None, not 'int'"
        ):
            ns["make_returning"]()
        with self.assertRaisesRegex(ValueError, "boom"):
            ns["make_raising"]()

    def test_inherited_init(self) -> None:
        ns = self._namespace(
            """
            class Base:
                def __init__(self, x=7):
                    self.value = x

            class Sub(Base):
                pass

            def make():
                return Sub()

            def make_arg(x):
                return Sub(x)
        """
        )
        self.assertTrue(force_compile(ns["make"]))
        self.assertTrue(force_compile(ns["make_arg"]))
        made = ns["make"]()
        self.assertIs(type(made), ns["Sub"])
        self.assertEqual(made.value, 7)
        self.assertEqual(ns["make_arg"](3).value, 3)

    def test_list_and_tuple_subclass_with_init_override(self) -> None:
        ns = self._namespace(
            """
            class ListWidget(list):
                def __init__(self, items):
                    super().__init__(items)
                    self.tag = "list"

            class TupleWidget(tuple):
                def __init__(self, items):
                    self.tag = "tuple"

            def make_list(items):
                return ListWidget(items)

            def make_tuple(items):
                return TupleWidget(items)
        """
        )
        self.assertTrue(force_compile(ns["make_list"]))
        self.assertTrue(force_compile(ns["make_tuple"]))
        listed = ns["make_list"]([1, 2])
        self.assertIs(type(listed), ns["ListWidget"])
        self.assertEqual(listed, [1, 2])
        self.assertEqual(listed.tag, "list")
        tupled = ns["make_tuple"]((1, 2))
        self.assertIs(type(tupled), ns["TupleWidget"])
        self.assertEqual(tupled, (1, 2))
        self.assertEqual(tupled.tag, "tuple")

    def test_replacing_init_after_compile(self) -> None:
        ns = self._namespace(
            """
            class Widget:
                def __init__(self):
                    self.marker = "v1"

            def make():
                return Widget()
        """
        )
        make = ns["make"]
        self.assertTrue(force_compile(make))
        self.assertTrue(is_jit_compiled(make))
        self.assertEqual(make().marker, "v1")
        ns["Widget"].__init__ = lambda self: setattr(self, "marker", "v2")
        self.assertEqual(make().marker, "v2")
        del ns["Widget"].__init__
        self.assertFalse(hasattr(make(), "marker"))

    def test_adding_new_after_compile_with_init(self) -> None:
        ns = self._namespace(
            """
            calls = []
            SENTINEL = object()

            class Widget:
                def __init__(self):
                    calls.append("init")

            def make():
                return Widget()
        """
        )
        make = ns["make"]
        self.assertTrue(force_compile(make))
        self.assertTrue(is_jit_compiled(make))
        self.assertIs(type(make()), ns["Widget"])
        self.assertEqual(ns["calls"], ["init"])
        calls = ns["calls"]
        sentinel = ns["SENTINEL"]

        def _new(cls):
            calls.append("new")
            return sentinel

        ns["Widget"].__new__ = _new
        self.assertIs(make(), sentinel)
        self.assertEqual(ns["calls"], ["init", "new"])


class DelObserver:
    def __init__(self, id: int, cb: Callable[[int], object]) -> None:
        self.id = id
        self.cb = cb

    def __del__(self) -> None:
        self.cb(self.id)


class DeoptGuiltyValueTests(unittest.TestCase):
    def test_guard_deopt_does_not_retain_guilty_value(self) -> None:
        namespace: dict[str, Any] = {}
        exec(
            textwrap.dedent(
                """
                finalized = False
                use_subclass = False

                class FinalizableDict(dict):
                    def __del__(self):
                        global finalized
                        finalized = True

                def make_values():
                    if use_subclass:
                        return FinalizableDict(key=1)
                    return {"key": 1}

                def probe():
                    # Called through globals() so the HIR inliner cannot
                    # fold make_values() into probe(): the guard must be
                    # on the VectorCall result, as in foo.py with the
                    # inliner disabled.
                    values = globals()["make_values"]()
                    _ = values["key"]
                    del values
                    return finalized
                """
            ),
            namespace,
        )
        probe = namespace["probe"]
        # Profile the subscript on exact dicts, as in foo.py, so compiling
        # probe guards the result of make_values() with DictExact and the
        # subclass call deopts on that guard.
        jit_suppress(probe)
        for _ in range(100):
            probe()
        self.assertFalse(namespace["finalized"])
        jit_unsuppress(probe)
        self.assertTrue(force_compile(probe))
        self.assertTrue(is_jit_compiled(probe))

        namespace["use_subclass"] = True
        cinderx.jit.clear_runtime_stats()
        # probe() returns the value of `finalized` read after `del values`,
        # so this is True only if the dict was finalized by the del rather
        # than held alive until the deopted frame finished resuming.
        self.assertTrue(probe())
        self.assertTrue(namespace["finalized"])
        deopts = cast(
            list[dict[str, dict[str, Any]]],
            cinderx.jit.get_and_clear_runtime_stats().get("deopt") or (),
        )
        guard_deopts = sum(
            event["int"]["count"]
            for event in deopts
            if event["normal"]["func_qualname"] == probe.__qualname__
            and event["normal"]["reason"] == "GuardFailure"
        )
        self.assertGreater(guard_deopts, 0)


class DeoptInstrumentationErrorTests(unittest.TestCase):
    @unittest.skipIf(_testcapi is None, "requires _testcapi")
    @run_in_fork
    def test_instrument_failure_on_deopt_raises(self) -> None:
        assert _testcapi is not None

        def f(x: int) -> object:
            try:
                return 1 // x
            except ZeroDivisionError:
                return "caught"

        self.assertTrue(force_compile(f))

        # Bump the interpreter's instrumentation version. f has never run in
        # the interpreter, so its code has to be instrumented when it deopts.
        tool = sys.monitoring.PROFILER_ID
        sys.monitoring.use_tool_id(tool, "test")
        sys.monitoring.set_events(tool, sys.monitoring.events.PY_START)
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.free_tool_id(tool)
        self.assertTrue(is_jit_compiled(f))

        # The exception deopts f, and instrumenting its code fails.
        _testcapi.set_nomemory(0)
        try:
            f(0)
        except MemoryError:
            raised = True
        else:
            raised = False
        finally:
            _testcapi.remove_mem_hooks()
        self.assertTrue(raised)
        self.assertEqual(f(0), "caught")


class UnwindStateTests(unittest.TestCase):
    DELETED: list[int] = []

    def setUp(self) -> None:
        self.DELETED.clear()
        self.addCleanup(lambda: self.DELETED.clear())

    def get_del_observer(self, id: int) -> DelObserver:
        return DelObserver(id, lambda i: self.DELETED.append(i))

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _copied_locals(self, a: str) -> None:
        b = c = a  # noqa: F841
        raise RuntimeError()

    def test_copied_locals_in_frame(self) -> None:
        try:
            self._copied_locals("hello")
        except RuntimeError as re:
            # pyrefly: ignore [missing-attribute]
            f_locals = re.__traceback__.tb_next.tb_frame.f_locals
            self.assertEqual(
                f_locals, {"self": self, "a": "hello", "b": "hello", "c": "hello"}
            )

    @cinder_support.failUnlessJITCompiled
    def _raise_with_del_observer_on_stack(self) -> None:
        for x in (1 for i in [self.get_del_observer(1)]):  # noqa: B007
            raise RuntimeError()

    def test_decref_stack_objects(self) -> None:
        """Items on stack should be decrefed on unwind."""
        deleted = []
        try:
            self._raise_with_del_observer_on_stack()
        except RuntimeError:
            deleted = list(self.DELETED)
        else:
            self.fail("should have raised RuntimeError")
        self.assertEqual(deleted, [1])

    @cinder_support.failUnlessJITCompiled
    def _raise_with_del_observer_on_stack_and_cell_arg(self) -> None:
        for x in (self for i in [self.get_del_observer(1)]):  # noqa: B007
            raise RuntimeError()

    def test_decref_stack_objs_with_cell_args(self) -> None:
        # Regression test for a JIT bug in which the unused locals slot for a
        # local-which-is-a-cell would end up getting populated on unwind with
        # some unrelated stack object, preventing it from being decrefed.
        deleted = []
        try:
            self._raise_with_del_observer_on_stack_and_cell_arg()
        except RuntimeError:
            deleted = list(self.DELETED)
        else:
            self.fail("should have raised RuntimeError")
        self.assertEqual(deleted, [1])


HAS_EAGER_IMPORT_NAME: bool = (
    sys.version_info < (3, 15) and "EAGER_IMPORT_NAME" in dis.opmap
)


# pyrefly: ignore [bad-argument-type]
@skip_unless_jit("Requires JIT import-cache inspection")
class ImportTests(unittest.TestCase):
    _MISSING = object()

    def _install_module(self, name: str, module: types.ModuleType) -> None:
        previous = sys.modules.get(name, self._MISSING)
        sys.modules[name] = module

        def restore():
            if previous is self._MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

        self.addCleanup(restore)

    @unittest.skipIf(sys.version_info < (3, 15), "lazy imports (PEP 810) are 3.15+")
    def test_module_attr_holding_lazy_import(self) -> None:
        # A lazy import in a module's dict is only resolved by the module's
        # getattr; the JIT's module attribute caches must not hand out the
        # unresolved proxy, for plain loads or method-style calls. Like the
        # interpreter, the load replaces the proxy in the module dict, and
        # later loads see the imported object.
        class Thing:
            pass

        dep_name = "_cinderx_jit_lazy_attr_dep"
        cases = [("load_attr", "mod.Thing"), ("call_attr", "mod.Thing()")]
        funcs = {}
        mods = {}
        for name, expr in cases:
            mod = types.ModuleType(f"_cinderx_jit_lazy_attr_{name}")
            mods[name] = mod
            exec(f"lazy from {dep_name} import Thing", mod.__dict__)
            self.assertEqual(type(mod.__dict__["Thing"]).__name__, "lazy_import")
            namespace: dict[str, Any] = {
                "__builtins__": builtins.__dict__,
                "__name__": __name__,
                "mod": mod,
            }
            exec(f"def {name}():\n    return {expr}\n", namespace, namespace)
            funcs[name] = namespace[name]
            self.assertTrue(force_compile(funcs[name]))

        dep = types.ModuleType(dep_name)
        dep.__dict__["Thing"] = Thing
        self._install_module(dep_name, dep)
        for _ in range(2):
            self.assertIs(funcs["load_attr"](), Thing)
            self.assertIsInstance(funcs["call_attr"](), Thing)
        for mod in mods.values():
            self.assertIs(mod.__dict__["Thing"], Thing)

    def _make_import_name(
        self, module_name: str, return_expr: str = "imported"
    ) -> Callable[[], object]:
        namespace: dict[str, Any] = {
            "__builtins__": builtins.__dict__,
            "__name__": __name__,
        }
        source = f"""
def load():
    import {module_name} as imported
    return {return_expr}
"""
        exec(compile(source, f"<{module_name}>", "exec"), namespace, namespace)
        load = namespace["load"]
        self.assertTrue(force_compile(load))
        self.assertTrue(is_jit_compiled(load))
        return load

    def _make_import_from(
        self, module_name: str, member: str = "value"
    ) -> Callable[[], object]:
        namespace: dict[str, Any] = {
            "__builtins__": builtins.__dict__,
            "__name__": __name__,
        }
        source = f"""
def load():
    from {module_name} import {member} as imported
    return imported
"""
        exec(compile(source, f"<{module_name}>", "exec"), namespace, namespace)
        load = namespace["load"]
        self.assertTrue(force_compile(load))
        self.assertTrue(is_jit_compiled(load))
        return load

    def _hir_opcodes(self, func: Callable[..., object]) -> dict[str, int]:
        opcodes = cinderx.jit.get_function_hir_opcode_counts(func)
        self.assertIsNotNone(opcodes)
        assert opcodes is not None
        return opcodes

    def _assert_import_name_cached(self, func: Callable[..., object]) -> None:
        opcodes = self._hir_opcodes(func)
        self.assertGreaterEqual(opcodes.get("LoadGlobalCached", 0), 1)
        self.assertGreaterEqual(opcodes.get("GuardIs", 0), 1)
        self.assertEqual(opcodes.get("ImportName", 0), 0)
        self.assertEqual(opcodes.get("EagerImportName", 0), 0)

    def _assert_import_from_cached(self, func: Callable[..., object]) -> None:
        opcodes = self._hir_opcodes(func)
        self.assertGreaterEqual(opcodes.get("LoadGlobalCached", 0), 2)
        self.assertGreaterEqual(opcodes.get("Guard", 0), 1)
        self.assertEqual(opcodes.get("ImportFrom", 0), 0)
        self.assertEqual(opcodes.get("ImportName", 0), 0)
        self.assertEqual(opcodes.get("EagerImportName", 0), 0)

    def _assert_generic_import_name(self, func: Callable[..., object]) -> None:
        opcodes = self._hir_opcodes(func)
        self.assertGreater(
            opcodes.get("ImportName", 0) + opcodes.get("EagerImportName", 0),
            0,
        )

    def _guard_deopts(self, func):
        deopts = cinderx.jit.get_and_clear_runtime_stats().get("deopt") or ()
        return sum(
            event["int"]["count"]
            for event in deopts
            if event["normal"]["func_qualname"] == func.__qualname__
            and event["normal"]["reason"] == "GuardFailure"
        )

    def _assert_eager_import_name(self, func: Callable[..., object]) -> None:
        self.assertIn(
            "EAGER_IMPORT_NAME",
            {instruction.opname for instruction in dis.get_instructions(func)},
        )

    def test_import_name_uses_cache(self) -> None:
        name = "_cinderx_import_cache_basic"
        module = types.ModuleType(name)
        self._install_module(name, module)
        load = self._make_import_name(name)

        self.assertIs(load(), module)
        self._assert_import_name_cached(load)

    def test_import_name_spec_getattr_drops_imported_submodule(self) -> None:
        name = "_cinderx_import_cache_spec_getattr"
        sub_name = f"{name}.sub"

        class Spec:
            def __getattr__(self, attr: str) -> object:
                if attr != "_initializing":
                    raise AttributeError(attr)
                # Drops the only reference to the submodule while the JIT
                # preloads `import name.sub`.
                sys.modules.pop(sub_name, None)
                return False

        package = types.ModuleType(name)
        package.__dict__["__spec__"] = Spec()
        self._install_module(name, package)
        self._install_module(sub_name, types.ModuleType(sub_name))
        load = self._make_import_name(sub_name)

        with self.assertRaises(ModuleNotFoundError):
            load()

    def test_import_name_guard_failure_description(self) -> None:
        name = "_cinderx_import_cache_descr"
        self._install_module(name, types.ModuleType(name))
        load = self._make_import_name(name)
        load()

        replacement = types.ModuleType(name)
        sys.modules[name] = replacement
        cinderx.jit.clear_runtime_stats()
        self.assertIs(load(), replacement)
        deopts = cinderx.jit.get_and_clear_runtime_stats().get("deopt") or []
        if not isinstance(deopts, list):
            self.fail("Deopt runtime stats are not a list")
        self.assertIn(
            (f"IMPORT_NAME full: {name}", "module"),
            {
                (event["normal"]["description"], event["normal"]["guilty_type"])
                for event in deopts
                if event["normal"]["func_qualname"] == load.__qualname__
                and event["normal"]["reason"] == "GuardFailure"
            },
        )

    @skip_if_ft("Inline attribute caches are not supported in free-threaded builds")
    def test_module_attr_guard_failure_description(self) -> None:
        name = "_cinderx_import_cache_descr"
        module = types.ModuleType(name)
        child = types.ModuleType(f"{name}.child")
        module.__dict__["child"] = child
        self._install_module(name, module)
        load = self._make_import_name(name, "imported.child")
        self.assertIs(load(), child)

        replacement = types.ModuleType(f"{name}.child")
        module.__dict__["child"] = replacement
        cinderx.jit.clear_runtime_stats()
        self.assertIs(load(), replacement)
        deopts = cinderx.jit.get_and_clear_runtime_stats().get("deopt") or []
        if not isinstance(deopts, list):
            self.fail("Deopt runtime stats are not a list")
        self.assertIn(
            ("GuardIs<module instance>", "module"),
            {
                (event["normal"]["description"], event["normal"]["guilty_type"])
                for event in deopts
                if event["normal"]["func_qualname"] == load.__qualname__
                and event["normal"]["reason"] == "GuardFailure"
            },
        )

    def test_import_name_sys_modules_mutations_deopt(self) -> None:
        for mutation in ("replace", "delete", "readd"):
            with self.subTest(mutation=mutation):
                name = f"_cinderx_import_cache_{mutation}"
                original = types.ModuleType(name)
                replacement = types.ModuleType(name)
                self._install_module(name, original)
                load = self._make_import_name(name)
                self.assertIs(load(), original)

                if mutation == "replace":
                    sys.modules[name] = replacement
                elif mutation == "delete":
                    del sys.modules[name]
                else:
                    del sys.modules[name]
                    sys.modules[name] = replacement
                cinderx.jit.clear_runtime_stats()

                if mutation == "delete":
                    with self.assertRaises(ModuleNotFoundError):
                        load()
                else:
                    self.assertIs(load(), replacement)
                self.assertGreater(self._guard_deopts(load), 0)

    @run_in_fork
    def test_import_name_sys_modules_clear_deopts(self) -> None:
        name = "_cinderx_import_cache_clear"
        original = types.ModuleType(name)
        replacement = types.ModuleType(name)
        self._install_module(name, original)
        load = self._make_import_name(name)
        self.assertIs(load(), original)

        saved_modules = sys.modules.copy()
        try:
            sys.modules.clear()
            sys.modules.update(saved_modules)
            sys.modules[name] = replacement
            cinderx.jit.clear_runtime_stats()

            self.assertIs(load(), replacement)
            self.assertGreater(self._guard_deopts(load), 0)
        finally:
            sys.modules.clear()
            sys.modules.update(saved_modules)

    def test_import_from_member_rebinding_does_not_deopt(self) -> None:
        name = "_cinderx_import_cache_member_rebind"
        original = object()
        replacement = object()
        module = types.ModuleType(name)
        cast(Any, module).value = original
        self._install_module(name, module)
        load = self._make_import_from(name)
        self.assertIs(load(), original)

        cast(Any, module).value = replacement
        cinderx.jit.clear_runtime_stats()

        self.assertIs(load(), replacement)
        self.assertEqual(self._guard_deopts(load), 0)
        self._assert_import_from_cached(load)

    def test_import_from_member_deletion_deopts_to_import_error(self) -> None:
        name = "_cinderx_import_cache_member_delete"
        module = types.ModuleType(name)
        cast(Any, module).value = object()
        self._install_module(name, module)
        load = self._make_import_from(name)
        self.assertIs(load(), cast(Any, module).value)

        del cast(Any, module).value
        cinderx.jit.clear_runtime_stats()

        with self.assertRaises(ImportError):
            load()
        self.assertGreater(self._guard_deopts(load), 0)

    def test_import_from_pinned_member_rebinding_deopts(self) -> None:
        def original() -> int:
            return 1

        def replacement() -> int:
            return 2

        for value in (original, int):
            with self.subTest(value=value):
                name = "_cinderx_import_cache_pinned_member_rebind"
                module = types.ModuleType(name)
                cast(Any, module).value = value
                self._install_module(name, module)
                load = self._make_import_from(name)
                opcodes = self._hir_opcodes(load)
                self.assertEqual(opcodes.get("ImportFrom", 0), 0)
                self.assertEqual(opcodes.get("Guard", 0), 0)
                self.assertIs(load(), value)

                cast(Any, module).value = replacement
                cinderx.jit.clear_runtime_stats()
                self.assertIs(load(), replacement)
                self.assertGreater(self._guard_deopts(load), 0)

    def test_import_from_pinned_member_deletion_deopts_to_import_error(
        self,
    ) -> None:
        def value() -> None:
            pass

        name = "_cinderx_import_cache_pinned_member_delete"
        module = types.ModuleType(name)
        cast(Any, module).value = value
        self._install_module(name, module)
        load = self._make_import_from(name)
        self.assertIs(load(), value)

        del cast(Any, module).value
        cinderx.jit.clear_runtime_stats()
        with self.assertRaises(ImportError):
            load()
        self.assertGreater(self._guard_deopts(load), 0)

    def test_import_from_member_deletion_deopts_to_module_getattr(self) -> None:
        name = "_cinderx_import_cache_module_getattr"
        original = object()
        fallback = object()
        module = types.ModuleType(name)
        cast(Any, module).value = original

        def module_getattr(name: str) -> object:
            if name == "value":
                return fallback
            raise AttributeError(name)

        cast(Any, module).__getattr__ = module_getattr
        self._install_module(name, module)
        load = self._make_import_from(name)
        self.assertIs(load(), original)

        del cast(Any, module).value
        cinderx.jit.clear_runtime_stats()

        self.assertIs(load(), fallback)
        self.assertGreater(self._guard_deopts(load), 0)

    def test_import_from_same_member_uses_distinct_caches(self) -> None:
        left_name = "_cinderx_import_cache_left"
        right_name = "_cinderx_import_cache_right"
        left = types.ModuleType(left_name)
        right = types.ModuleType(right_name)
        cast(Any, left).value = object()
        cast(Any, right).value = object()
        self._install_module(left_name, left)
        self._install_module(right_name, right)

        namespace: dict[str, Any] = {
            "__builtins__": builtins.__dict__,
            "__name__": __name__,
        }
        source = f"""
def load():
    from {left_name} import value as left_value
    from {right_name} import value as right_value
    return left_value, right_value
"""
        exec(compile(source, "<distinct_import_caches>", "exec"), namespace, namespace)
        load = namespace["load"]
        self.assertTrue(force_compile(load))

        self.assertEqual(load(), (cast(Any, left).value, cast(Any, right).value))
        self._assert_import_from_cached(load)

    @run_in_fork
    def test_custom_import_uses_generic_path(self) -> None:
        calls = []
        imported = object()

        def custom_import(name, globals, locals, fromlist, level):
            calls.append((name, globals, locals, fromlist, level))
            return imported

        source = """
def load():
    import _cinderx_import_cache_custom as result
    return result
"""
        namespace: dict[str, Any] = {
            "__builtins__": builtins.__dict__,
            "__name__": __name__,
        }
        exec(compile(source, "<custom_import>", "exec"), namespace, namespace)
        load = namespace["load"]
        original_import = builtins.__import__
        try:
            cast(Any, builtins).__import__ = custom_import
            self.assertTrue(force_compile(load))

            self._assert_generic_import_name(load)
            self.assertIs(load(), imported)
            self.assertEqual(calls[0][0], "_cinderx_import_cache_custom")
        finally:
            cast(Any, builtins).__import__ = original_import

    def test_relative_import_uses_generic_path(self) -> None:
        package_name = "_cinderx_import_cache_package"
        target_name = f"{package_name}.target"
        value = object()
        package = types.ModuleType(package_name)
        package.__path__ = []
        target = types.ModuleType(target_name)
        cast(Any, target).value = value
        cast(Any, package).target = target
        self._install_module(package_name, package)
        self._install_module(target_name, target)

        namespace: dict[str, Any] = {
            "__builtins__": builtins.__dict__,
            "__name__": f"{package_name}.user",
            "__package__": package_name,
        }
        source = """
def load():
    from .target import value as imported
    return imported
"""
        exec(compile(source, "<relative_import>", "exec"), namespace, namespace)
        load = namespace["load"]
        self.assertTrue(force_compile(load))

        self._assert_generic_import_name(load)
        self.assertIs(load(), value)

    @unittest.skipUnless(HAS_EAGER_IMPORT_NAME, "requires EAGER_IMPORT_NAME")
    def test_eager_import_name_cache_and_sys_modules_mutations(self) -> None:
        for mutation in ("unchanged", "replace", "delete", "readd"):
            with self.subTest(mutation=mutation):
                name = f"_cinderx_eager_import_cache_{mutation}"
                original = types.ModuleType(name)
                replacement = types.ModuleType(name)
                self._install_module(name, original)
                load = self._make_import_name(name)
                self._assert_eager_import_name(load)
                self.assertIs(load(), original)

                if mutation == "unchanged":
                    self._assert_import_name_cached(load)
                    continue
                if mutation == "replace":
                    sys.modules[name] = replacement
                elif mutation == "delete":
                    del sys.modules[name]
                else:
                    del sys.modules[name]
                    sys.modules[name] = replacement
                cinderx.jit.clear_runtime_stats()

                if mutation == "delete":
                    with self.assertRaises(ModuleNotFoundError):
                        load()
                else:
                    self.assertIs(load(), replacement)
                self.assertGreater(self._guard_deopts(load), 0)

    @unittest.skipUnless(HAS_EAGER_IMPORT_NAME, "requires EAGER_IMPORT_NAME")
    @run_in_fork
    def test_eager_import_name_sys_modules_clear_deopts(self) -> None:
        name = "_cinderx_eager_import_cache_clear"
        original = types.ModuleType(name)
        replacement = types.ModuleType(name)
        self._install_module(name, original)
        load = self._make_import_name(name)
        self._assert_eager_import_name(load)
        self.assertIs(load(), original)

        saved_modules = sys.modules.copy()
        try:
            sys.modules.clear()
            sys.modules.update(saved_modules)
            sys.modules[name] = replacement
            cinderx.jit.clear_runtime_stats()

            self.assertIs(load(), replacement)
            self.assertGreater(self._guard_deopts(load), 0)
        finally:
            sys.modules.clear()
            sys.modules.update(saved_modules)

    @unittest.skipUnless(HAS_EAGER_IMPORT_NAME, "requires EAGER_IMPORT_NAME")
    def test_eager_import_from_member_mutations(self) -> None:
        for mutation in ("rebind", "delete"):
            with self.subTest(mutation=mutation):
                name = f"_cinderx_eager_import_member_{mutation}"
                original = object()
                replacement = object()
                module = types.ModuleType(name)
                cast(Any, module).value = original
                self._install_module(name, module)
                load = self._make_import_from(name)
                self._assert_eager_import_name(load)
                self.assertIs(load(), original)

                cinderx.jit.clear_runtime_stats()
                if mutation == "rebind":
                    cast(Any, module).value = replacement
                    self.assertIs(load(), replacement)
                    self.assertEqual(self._guard_deopts(load), 0)
                    self._assert_import_from_cached(load)
                else:
                    del cast(Any, module).value
                    with self.assertRaises(ImportError):
                        load()
                    self.assertGreater(self._guard_deopts(load), 0)

    @unittest.skipUnless(HAS_EAGER_IMPORT_NAME, "requires EAGER_IMPORT_NAME")
    def test_eager_import_from_module_getattr_fallback(self) -> None:
        name = "_cinderx_eager_import_module_getattr"
        original = object()
        fallback = object()
        module = types.ModuleType(name)
        cast(Any, module).value = original

        def module_getattr(name: str) -> object:
            if name == "value":
                return fallback
            raise AttributeError(name)

        cast(Any, module).__getattr__ = module_getattr
        self._install_module(name, module)
        load = self._make_import_from(name)
        self._assert_eager_import_name(load)
        self.assertIs(load(), original)

        del cast(Any, module).value
        cinderx.jit.clear_runtime_stats()

        self.assertIs(load(), fallback)
        self.assertGreater(self._guard_deopts(load), 0)

    @unittest.skipUnless(HAS_EAGER_IMPORT_NAME, "requires EAGER_IMPORT_NAME")
    @run_in_fork
    def test_eager_import_custom_import_uses_generic_path(self) -> None:
        imported = object()

        def custom_import(name, globals, locals, fromlist, level):
            return imported

        namespace: dict[str, Any] = {
            "__builtins__": builtins.__dict__,
            "__name__": __name__,
        }
        exec(
            compile(
                "def load():\n"
                "    import _cinderx_eager_import_custom as result\n"
                "    return result\n",
                "<eager_custom_import>",
                "exec",
            ),
            namespace,
            namespace,
        )
        load = namespace["load"]
        self._assert_eager_import_name(load)
        original_import = builtins.__import__
        try:
            cast(Any, builtins).__import__ = custom_import
            self.assertTrue(force_compile(load))

            self._assert_generic_import_name(load)
            self.assertIs(load(), imported)
        finally:
            cast(Any, builtins).__import__ = original_import

    @unittest.skipUnless(HAS_EAGER_IMPORT_NAME, "requires EAGER_IMPORT_NAME")
    def test_eager_import_relative_uses_generic_path(self) -> None:
        package_name = "_cinderx_eager_import_package"
        target_name = f"{package_name}.target"
        value = object()
        package = types.ModuleType(package_name)
        package.__path__ = []
        target = types.ModuleType(target_name)
        cast(Any, target).value = value
        cast(Any, package).target = target
        self._install_module(package_name, package)
        self._install_module(target_name, target)

        namespace: dict[str, Any] = {
            "__builtins__": builtins.__dict__,
            "__name__": f"{package_name}.user",
            "__package__": package_name,
        }
        exec(
            compile(
                "def load():\n"
                "    from .target import value as imported\n"
                "    return imported\n",
                "<eager_relative_import>",
                "exec",
            ),
            namespace,
            namespace,
        )
        load = namespace["load"]
        self._assert_eager_import_name(load)
        self.assertTrue(force_compile(load))

        self._assert_generic_import_name(load)
        self.assertIs(load(), value)

    @cinder_support.failUnlessJITCompiled
    def test_import_name(self) -> None:
        import math

        self.assertEqual(int(math.pow(1, 2)), 1)

    @cinder_support.failUnlessJITCompiled
    def _fail_to_import_name(self):
        import non_existent_module  # noqa: F401

    def test_import_name_failure(self) -> None:
        with self.assertRaises(ModuleNotFoundError):
            self._fail_to_import_name()

    @cinder_support.failUnlessJITCompiled
    def test_import_from(self) -> None:
        from math import pow as math_pow

        self.assertEqual(int(math_pow(1, 2)), 1)

    @cinder_support.failUnlessJITCompiled
    def _fail_to_import_from(self):
        from math import non_existent_attr  # noqa: F401

    def test_import_from_failure(self) -> None:
        with self.assertRaises(ImportError):
            self._fail_to_import_from()


class RaiseTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaise(self, exc: BaseException | type[BaseException]) -> None:
        raise exc

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaiseCause(self, exc: BaseException, cause: BaseException) -> None:
        raise exc from cause

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitReraise(self) -> None:
        raise

    def test_raise_type(self) -> None:
        with self.assertRaises(ValueError):
            self._jitRaise(ValueError)

    def test_raise_value(self) -> None:
        with self.assertRaises(ValueError) as exc:
            self._jitRaise(ValueError(1))
        self.assertEqual(exc.exception.args, (1,))

    def test_raise_with_cause(self) -> None:
        cause = ValueError(2)
        cause_tb_str = f"{cause.__traceback__}"
        with self.assertRaises(ValueError) as exc:
            self._jitRaiseCause(ValueError(1), cause)
        self.assertIs(exc.exception.__cause__, cause)
        self.assertEqual(f"{exc.exception.__cause__.__traceback__}", cause_tb_str)

    def test_reraise(self) -> None:
        original_raise = ValueError(1)
        with self.assertRaises(ValueError) as exc:
            try:
                raise original_raise
            except ValueError:
                self._jitReraise()
        self.assertIs(exc.exception, original_raise)

    def test_reraise_of_nothing(self) -> None:
        with self.assertRaises(RuntimeError) as exc:
            self._jitReraise()
        self.assertEqual(exc.exception.args, ("No active exception to reraise",))

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitReraiseWith(self, exc: BaseException) -> None:
        raise

    def test_reraise_adds_no_traceback_entry(self) -> None:
        try:
            try:
                raise ValueError(1)
            except ValueError as exc:
                self._jitReraiseWith(exc)
        except ValueError as exc:
            names = []
            tb = exc.__traceback__
            while tb is not None:
                names.append(tb.tb_frame.f_code.co_name)
                tb = tb.tb_next
            self.assertNotIn("_jitReraiseWith", names)
        else:
            self.fail("should have raised ValueError")

    def test_reraise_does_not_keep_exception_alive(self) -> None:
        class Error(Exception):
            pass

        error = Error()
        error_ref = weakref.ref(error)
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            try:
                try:
                    raise error
                except Error as exc:
                    self._jitReraiseWith(exc)
            except Error:
                pass
            del error
            self.assertIsNone(error_ref())
        finally:
            if gc_was_enabled:
                gc.enable()

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitReraiseIf(self, flag: bool) -> int:
        if flag:
            raise
        return 0

    def _callReraiseIf(self, flag: bool) -> int:
        try:
            raise ValueError(1)
        except ValueError:
            return self._jitReraiseIf(flag)

    def _assertReraisesWithoutTracebackEntry(self) -> None:
        try:
            self._callReraiseIf(True)
        except ValueError as exc:
            names = [frame.name for frame in traceback.extract_tb(exc.__traceback__)]
        else:
            self.fail("should have raised ValueError")
        self.assertIn("_callReraiseIf", names)
        self.assertNotIn("_jitReraiseIf", names)

    # Code run by the interpreter while tracing stays instrumented after the
    # tracing stops, until the interpreter runs it again.
    @run_in_fresh_process
    def test_reraise_after_line_tracing(self) -> None:
        def tracer(frame: types.FrameType, event: str, arg: object) -> Any:
            return tracer

        sys.settrace(tracer)
        try:
            self.assertEqual(self._callReraiseIf(False), 0)
        finally:
            sys.settrace(None)
        self._assertReraisesWithoutTracebackEntry()

    @run_in_fresh_process
    def test_reraise_after_instruction_monitoring(self) -> None:
        tool = sys.monitoring.OPTIMIZER_ID
        event = sys.monitoring.events.INSTRUCTION
        sys.monitoring.use_tool_id(tool, "test")
        try:
            sys.monitoring.register_callback(tool, event, lambda code, offset: None)
            sys.monitoring.set_events(tool, event)
            self.assertEqual(self._callReraiseIf(False), 0)
            sys.monitoring.set_events(tool, 0)
            sys.monitoring.register_callback(tool, event, None)
        finally:
            sys.monitoring.free_tool_id(tool)
        self._assertReraisesWithoutTracebackEntry()

    def test_raise_traceback_records_raise_instruction(self) -> None:
        exc = ValueError(1)
        try:
            self._jitRaise(exc)
        except ValueError:
            pass
        tb = exc.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_name != "_jitRaise":
            tb = tb.tb_next
        self.assertIsNotNone(tb)
        opnames = {
            instr.offset: instr.opname
            for instr in dis.get_instructions(tb.tb_frame.f_code)
        }
        self.assertEqual(opnames[tb.tb_lasti], "RAISE_VARARGS")

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaiseTraceback(self):
        raise ValueError(1)

    def test_raise_traceback_frame(self) -> None:
        try:
            self._jitRaiseTraceback()
        except ValueError as exc:
            frames = []
            tb = exc.__traceback__
            while tb is not None:
                frames.append(tb)
                tb = tb.tb_next
            raise_frames = [
                tb
                for tb in frames
                if tb.tb_frame.f_code.co_name == "_jitRaiseTraceback"
            ]
            self.assertEqual(len(raise_frames), 1)
            lines, start = inspect.getsourcelines(self._jitRaiseTraceback)
            raise_lineno = start + next(
                i for i, line in enumerate(lines) if "raise ValueError" in line
            )
            self.assertEqual(raise_frames[0].tb_lineno, raise_lineno)
        else:
            self.fail("should have raised ValueError")

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaiseClassCause(self, exc):
        raise exc from ValueError

    def test_raise_class_cause(self) -> None:
        with self.assertRaises(ValueError) as exc:
            self._jitRaiseClassCause(ValueError(1))
        self.assertIsInstance(exc.exception.__cause__, ValueError)
        self.assertTrue(exc.exception.__suppress_context__)

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaiseFromNone(self, exc):
        raise exc from None

    def test_raise_from_none(self) -> None:
        with self.assertRaises(ValueError) as exc:
            self._jitRaiseFromNone(ValueError(1))
        self.assertIsNone(exc.exception.__cause__)
        self.assertTrue(exc.exception.__suppress_context__)

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaiseInvalid(self):
        raise 42  # noqa: B016

    def test_raise_invalid(self) -> None:
        with self.assertRaises(TypeError) as exc:
            self._jitRaiseInvalid()
        self.assertEqual(
            exc.exception.args, ("exceptions must derive from BaseException",)
        )

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaiseInvalidCause(self):
        raise ValueError(1) from 42

    def test_raise_invalid_cause(self) -> None:
        with self.assertRaises(TypeError) as exc:
            self._jitRaiseInvalidCause()
        self.assertEqual(
            exc.exception.args,
            ("exception causes must derive from BaseException",),
        )

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaiseHandled(self):
        try:
            raise ValueError(1)
        except ValueError:
            return "caught"

    def test_raise_handled(self) -> None:
        self.assertEqual(self._jitRaiseHandled(), "caught")

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("RAISE_VARARGS")
    def _jitRaiseFinally(self, flag):
        try:
            raise ValueError(1)
        finally:
            flag.append(True)

    def test_raise_finally(self) -> None:
        flag = []
        with self.assertRaises(ValueError):
            self._jitRaiseFinally(flag)
        self.assertEqual(flag, [True])

    def _jitGenRaise(self):
        yield 1
        raise RuntimeError("boom")

    def test_gen_raise(self) -> None:
        force_compile(self._jitGenRaise)
        gen = self._jitGenRaise()
        self.assertEqual(next(gen), 1)
        with self.assertRaises(RuntimeError):
            next(gen)


_METHOD_DESCR_STR_UPPER = str.upper
_METHOD_DESCR_STR_JOIN = str.join
_METHOD_DESCR_LIST_APPEND = list.append
_METHOD_DESCR_DICT_GET = dict.get
_METHOD_DESCR_STR_SPLIT = str.split
_METHOD_DESCR_LIST_SORT = list.sort
_METHOD_DESCR_PATTERN = re.compile("a+")
_METHOD_DESCR_PATTERN_MATCH = re.Pattern.match
_METHOD_DESCR_SET_UNION = set.union


class MethodDescrCallTests(unittest.TestCase):
    """
    Calls through method descriptors held in module globals are not
    static calls, so the HIR leaves them as VectorCalls and the LIR
    generator specializes METH_NOARGS/METH_O/METH_FASTCALL/
    METH_FASTCALL|METH_KEYWORDS/METH_VARARGS/
    METH_VARARGS|METH_KEYWORDS calls to them directly,
    passing the receiver as the C function's `self` argument.
    """

    @cinder_support.failUnlessJITCompiled
    def _method_descr_noargs(self, s):
        return _METHOD_DESCR_STR_UPPER(s)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_noargs_literal(self):
        return _METHOD_DESCR_STR_UPPER("abc")

    @cinder_support.failUnlessJITCompiled
    def _method_descr_o(self, sep, items):
        return _METHOD_DESCR_STR_JOIN(sep, items)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_o_list(self, lst, value):
        _METHOD_DESCR_LIST_APPEND(lst, value)
        return lst

    @cinder_support.failUnlessJITCompiled
    def _method_descr_noargs_wrong_receiver(self):
        return _METHOD_DESCR_STR_UPPER(123)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_o_wrong_count(self):
        return _METHOD_DESCR_STR_JOIN(",")

    @cinder_support.failUnlessJITCompiled
    def _method_descr_noargs_kwargs(self):
        return _METHOD_DESCR_STR_UPPER("abc", x=1)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall(self, d, k):
        return _METHOD_DESCR_DICT_GET(d, k)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_default(self, d, k):
        return _METHOD_DESCR_DICT_GET(d, k, 99)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_keywords(self, s, sep):
        return _METHOD_DESCR_STR_SPLIT(s, sep=sep)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_keywords_no_kw(self, s, sep):
        return _METHOD_DESCR_STR_SPLIT(s, sep)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_keywords_sort(self, lst):
        _METHOD_DESCR_LIST_SORT(lst, reverse=True)
        return lst

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_wrong_receiver(self):
        return _METHOD_DESCR_DICT_GET(123, "k")

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_keywords_wrong_receiver(self):
        return _METHOD_DESCR_STR_SPLIT(123, sep=",")

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_too_few(self, d):
        return _METHOD_DESCR_DICT_GET(d)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_subclass_receiver(self, d, k):
        return _METHOD_DESCR_DICT_GET(d, k)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_tuple_index(self):
        return (1, 2).index(2)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_tuple_index_start(self):
        return (1, 2, 2).index(2, 2)

    def _method_descr_fastcall_literal(self):
        return _METHOD_DESCR_DICT_GET({"a": 1}, "a")

    @cinder_support.failUnlessJITCompiled
    def _method_descr_fastcall_default_literal(self):
        return _METHOD_DESCR_DICT_GET({}, "a", 99)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_varargs_literal(self):
        return _METHOD_DESCR_SET_UNION({1, 2}, {2, 3})

    @cinder_support.failUnlessJITCompiled
    def _method_descr_varargs_multi_literal(self):
        return _METHOD_DESCR_SET_UNION({1}, {2}, {3})

    @cinder_support.failUnlessJITCompiled
    def _method_descr_varargs_keywords(self, receiver, a, b):
        return _METHOD_DESCR_VARARGS_KEYWORDS(receiver, a, x=b)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_varargs_keywords_no_kwargs(self, receiver, a):
        return _METHOD_DESCR_VARARGS_KEYWORDS(receiver, a)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_varargs_keywords_wrong_receiver(self):
        return _METHOD_DESCR_VARARGS_KEYWORDS(123, 1, x=2)

    def test_method_descr_results(self) -> None:
        self.assertEqual(self._method_descr_noargs("abc"), "ABC")
        self.assertEqual(self._method_descr_noargs_literal(), "ABC")
        self.assertEqual(self._method_descr_o(",", ["a", "b"]), "a,b")
        self.assertEqual(self._method_descr_o_list([1], 2), [1, 2])
        self.assertEqual(self._method_descr_fastcall({"a": 1}, "a"), 1)
        self.assertEqual(self._method_descr_fastcall_default({}, "a"), 99)
        self.assertEqual(self._method_descr_fastcall_keywords("a,b", ","), ["a", "b"])
        self.assertEqual(
            self._method_descr_fastcall_keywords_no_kw("a,b", ","), ["a", "b"]
        )
        self.assertEqual(
            self._method_descr_fastcall_keywords_sort([3, 1, 2]), [3, 2, 1]
        )

    def test_method_descr_fastcall_constant_receiver(self) -> None:
        # Tuple literals are constants, so the method lookup folds to a
        # method-descriptor VectorCall and the LIR generator takes the
        # specialized METH_FASTCALL path instead of the generic
        # vectorcall.
        self.assertEqual(self._method_descr_fastcall_tuple_index(), 1)
        self.assertEqual(self._method_descr_fastcall_tuple_index_start(), 2)

    def test_method_descr_literal_receivers(self) -> None:
        # Literal receivers prove the receiver's type, so the LIR
        # generator takes the specialized METH_FASTCALL/METH_VARARGS
        # paths instead of the generic vectorcall.
        self.assertEqual(self._method_descr_fastcall_literal(), 1)
        self.assertEqual(self._method_descr_fastcall_default_literal(), 99)
        self.assertEqual(self._method_descr_varargs_literal(), {1, 2, 3})
        self.assertEqual(self._method_descr_varargs_multi_literal(), {1, 2, 3})

    @passIf(_testcapi is None, "requires _testcapi")
    def test_method_descr_varargs_keywords_results(self) -> None:
        self.assertIs(type(_METHOD_DESCR_VARARGS_KEYWORDS), type(str.upper))
        self.assertEqual(
            self._method_descr_varargs_keywords(_VARARGS_INSTANCE, 1, 2),
            (_VARARGS_INSTANCE, (1,), {"x": 2}),
        )
        self.assertEqual(
            self._method_descr_varargs_keywords_no_kwargs(_VARARGS_INSTANCE, 1),
            (_VARARGS_INSTANCE, (1,), None),
        )
        with self.assertRaises(TypeError):
            self._method_descr_varargs_keywords_wrong_receiver()

    def test_method_descr_subclass_receiver(self) -> None:
        class DictSubclass(dict):
            pass

        self.assertEqual(
            self._method_descr_fastcall_subclass_receiver(DictSubclass(a=1), "a"),
            1,
        )

    def test_method_descr_errors_raise(self) -> None:
        with self.assertRaises(TypeError):
            self._method_descr_noargs_wrong_receiver()
        with self.assertRaises(TypeError):
            self._method_descr_o_wrong_count()
        with self.assertRaises(TypeError):
            self._method_descr_noargs_kwargs()
        with self.assertRaises(TypeError):
            self._method_descr_fastcall_wrong_receiver()
        with self.assertRaises(TypeError):
            self._method_descr_fastcall_keywords_wrong_receiver()
        with self.assertRaises(TypeError):
            self._method_descr_fastcall_too_few({})

    @cinder_support.failUnlessJITCompiled
    def _method_descr_meth_method(self):
        return _METHOD_DESCR_PATTERN.match("baa", 1)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_meth_method_keywords(self):
        return _METHOD_DESCR_PATTERN.match(string="baa", pos=1)

    def test_method_descr_meth_method(self) -> None:
        match = self._method_descr_meth_method()
        self.assertIsNotNone(match)
        self.assertEqual(match.group(), "aa")

    def test_method_descr_meth_method_keywords(self) -> None:
        match = self._method_descr_meth_method_keywords()
        self.assertIsNotNone(match)
        self.assertEqual(match.group(), "aa")

    @cinder_support.failUnlessJITCompiled
    def _method_descr_meth_method_unbound(self):
        return _METHOD_DESCR_PATTERN_MATCH(_METHOD_DESCR_PATTERN, "baa", 1)

    @cinder_support.failUnlessJITCompiled
    def _method_descr_meth_method_unbound_keywords(self):
        return _METHOD_DESCR_PATTERN_MATCH(_METHOD_DESCR_PATTERN, string="baa", pos=1)

    def test_method_descr_meth_method_unbound(self) -> None:
        match = self._method_descr_meth_method_unbound()
        self.assertIsNotNone(match)
        self.assertEqual(match.group(), "aa")

    def test_method_descr_meth_method_unbound_keywords(self) -> None:
        match = self._method_descr_meth_method_unbound_keywords()
        self.assertIsNotNone(match)
        self.assertEqual(match.group(), "aa")

    @skip_unless_jit("Requires inspecting JIT-compiled HIR")
    def test_method_descr_stays_vector_call(self) -> None:
        opcodes = cinderx.jit.get_function_hir_opcode_counts(
            MethodDescrCallTests._method_descr_noargs_literal
        )
        self.assertIsNotNone(opcodes)
        self.assertIn("VectorCall", opcodes)
        self.assertNotIn("CallStatic", opcodes)


# CPython's calling-convention fixture keeps METH_VARARGS across versions.
_VARARGS_INSTANCE = _testcapi.MethInstance() if _testcapi is not None else None
if _VARARGS_INSTANCE is not None:
    _METHOD_DESCR_VARARGS_KEYWORDS = type(_VARARGS_INSTANCE).meth_varargs_keywords
else:
    _METHOD_DESCR_VARARGS_KEYWORDS = None
_VARARGS_PROPERTY: property = property()


class SpecializeCCallTests(unittest.TestCase):
    """
    The JIT performs direct calls of C functions with CallStatic when possible.
    """

    @cinder_support.failUnlessJITCompiled
    def _c_func_that_sets_pyerr(self):
        s = "abc"
        return s.removeprefix(1)

    def test_c_call_error_raised(self) -> None:
        with self.assertRaises(TypeError):
            self._c_func_that_sets_pyerr()

    @cinder_support.failUnlessJITCompiled
    def _varargs_call(self, a, b, c):
        return _VARARGS_INSTANCE.meth_varargs(a, b, c)

    @cinder_support.failUnlessJITCompiled
    def _varargs_no_args(self):
        return _VARARGS_INSTANCE.meth_varargs()

    @cinder_support.failUnlessJITCompiled
    def _varargs_keyword(self):
        return _VARARGS_INSTANCE.meth_varargs(a=None)

    @cinder_support.failUnlessJITCompiled
    def _varargs_keywords_call(self, a, b, c):
        return _VARARGS_INSTANCE.meth_varargs_keywords(a, b, c)

    @cinder_support.failUnlessJITCompiled
    def _varargs_keywords_no_args(self):
        return _VARARGS_INSTANCE.meth_varargs_keywords()

    @cinder_support.failUnlessJITCompiled
    def _varargs_keywords_kwargs(self, a, b):
        return _VARARGS_INSTANCE.meth_varargs_keywords(a, x=b)

    @cinder_support.failUnlessJITCompiled
    def _varargs_keywords_only_kwargs(self, b):
        return _VARARGS_INSTANCE.meth_varargs_keywords(x=b)

    @cinder_support.failUnlessJITCompiled
    def _varargs_keywords_empty_kwargs(self):
        return _VARARGS_INSTANCE.meth_varargs_keywords(**{})

    @cinder_support.failUnlessJITCompiled
    def _varargs_keywords_unpack(self, d):
        return _VARARGS_INSTANCE.meth_varargs_keywords(**d)

    @cinder_support.failUnlessJITCompiled
    def _varargs_keywords_refcount_call(self, key):
        return _VARARGS_INSTANCE.meth_varargs_keywords(key, x=key)

    @cinder_support.failUnlessJITCompiled
    def _varargs_property_set_name(self, owner, name):
        return _VARARGS_PROPERTY.__set_name__(owner, name)

    @cinder_support.failUnlessJITCompiled
    def _varargs_property_set_name_wrong_count(self):
        return _VARARGS_PROPERTY.__set_name__(int)

    @cinder_support.failUnlessJITCompiled
    def _varargs_refcount_call(self, key):
        return _VARARGS_INSTANCE.meth_varargs(key, None, None)

    @unittest.skipUnless(_testcapi is not None, "requires _testcapi")
    def test_varargs_returns_correct_results(self) -> None:
        self.assertEqual(
            self._varargs_call(None, None, None),
            (_VARARGS_INSTANCE, (None, None, None)),
        )
        self.assertEqual(self._varargs_no_args(), (_VARARGS_INSTANCE, ()))
        self.assertIsNone(self._varargs_property_set_name(int, "x"))

    def test_varargs_wrong_arg_count_raises(self) -> None:
        with self.assertRaises(TypeError):
            self._varargs_property_set_name_wrong_count()

    @unittest.skipUnless(_testcapi is not None, "requires _testcapi")
    def test_varargs_keyword_arg_raises(self) -> None:
        with self.assertRaises(TypeError):
            self._varargs_keyword()

    @passIf(_testcapi is None, "requires _testcapi")
    def test_varargs_keywords_returns_correct_results(self) -> None:
        self.assertEqual(
            self._varargs_keywords_call(None, None, None),
            (_VARARGS_INSTANCE, (None, None, None), None),
        )
        self.assertEqual(
            self._varargs_keywords_no_args(), (_VARARGS_INSTANCE, (), None)
        )
        self.assertEqual(
            self._varargs_keywords_kwargs(1, 2),
            (_VARARGS_INSTANCE, (1,), {"x": 2}),
        )
        self.assertEqual(
            self._varargs_keywords_only_kwargs(2),
            (_VARARGS_INSTANCE, (), {"x": 2}),
        )
        # `**{}` passes the empty dict itself, unlike a call with no
        # keyword arguments at all, which passes no kwargs dict.
        self.assertEqual(
            self._varargs_keywords_empty_kwargs(), (_VARARGS_INSTANCE, (), {})
        )
        self.assertEqual(
            self._varargs_keywords_unpack({"x": 1, "y": 2}),
            (_VARARGS_INSTANCE, (), {"x": 1, "y": 2}),
        )

    @passIf(_testcapi is None, "requires _testcapi")
    def test_varargs_keywords_refcounts_stable(self) -> None:
        # The argument tuple and kwargs dict are built for the call and
        # released after it, so repeatedly calling with the same argument
        # must neither leak nor drop a reference.
        key = "".join(["ab", "c"])
        before = sys.getrefcount(key)
        for _ in range(100):
            self.assertEqual(
                self._varargs_keywords_refcount_call(key),
                (_VARARGS_INSTANCE, (key,), {"x": key}),
            )
        self.assertEqual(sys.getrefcount(key), before)
        self.assertEqual(key, "abc")

    # disable_jit(deopt_all=True) deopts this frame too, and a JIT frame passes
    # `flag` to the call without the reference the interpreter adds, so the
    # refcounts are only comparable if this method is never JIT-compiled.
    @jit_suppress
    def test_varargs_keywords_deopt_releases_arguments(self) -> None:
        class Flag:
            def __bool__(self) -> bool:
                return True

        def disable_and_return(flag):
            disable_jit(deopt_all=flag)
            return 7

        force_compile(disable_and_return)
        self.assertTrue(is_jit_compiled(disable_and_return))
        flag = Flag()
        before = sys.getrefcount(flag)
        try:
            result = disable_and_return(flag)
        finally:
            cinderx.jit.enable()
        self.assertEqual(result, 7)
        self.assertEqual(sys.getrefcount(flag), before)

    @unittest.skipUnless(_testcapi is not None, "requires _testcapi")
    def test_varargs_arg_refcount_stable(self) -> None:
        # The argument tuple is built for the call and released after it,
        # so repeatedly calling with the same argument must neither leak
        # nor drop a reference.
        key = "".join(["ab", "c"])
        before = sys.getrefcount(key)
        for _ in range(100):
            self.assertEqual(
                self._varargs_refcount_call(key),
                (_VARARGS_INSTANCE, (key, None, None)),
            )
        self.assertEqual(sys.getrefcount(key), before)
        self.assertEqual(key, "abc")

    @unittest.skipUnless(_testcapi is not None, "requires _testcapi")
    @skip_unless_jit("Requires inspecting JIT-compiled HIR")
    def test_varargs_stays_vector_call(self) -> None:
        # METH_VARARGS calls are specialized by the LIR generator, so the
        # HIR keeps a VectorCall and builds no argument tuple.
        opcodes = cinderx.jit.get_function_hir_opcode_counts(
            SpecializeCCallTests._varargs_call
        )
        self.assertIsNotNone(opcodes)
        self.assertIn("VectorCall", opcodes)
        self.assertNotIn("CallStatic", opcodes)
        self.assertNotIn("MakeTuple", opcodes)
        self.assertNotIn("InitTupleElements", opcodes)
        self.assertNotIn("ReserveStack", opcodes)
        self.assertNotIn("StoreArrayItem", opcodes)

        opcodes = cinderx.jit.get_function_hir_opcode_counts(
            SpecializeCCallTests._varargs_keyword
        )
        self.assertIsNotNone(opcodes)
        self.assertIn("VectorCall", opcodes)
        self.assertNotIn("CallStatic", opcodes)


# Staticmethods held in module globals: calling one forwards to the
# wrapped callable with no extra argument. The fixtures cover each
# calling convention the LIR generator specializes for a wrapped
# PyCFunction (METH_O, METH_NOARGS, METH_FASTCALL, METH_VARARGS,
# METH_VARARGS|METH_KEYWORDS), plus wrapped callables that are not
# PyCFunctions, which must stay on the generic path.
_STATICMETHOD_LEN = staticmethod(len)
_STATICMETHOD_GETRECURSIONLIMIT = staticmethod(sys.getrecursionlimit)
_STATICMETHOD_MAKETRANS = str.__dict__["maketrans"]
if _VARARGS_INSTANCE is not None:
    _STATICMETHOD_VARARGS = staticmethod(_VARARGS_INSTANCE.meth_varargs)
    _STATICMETHOD_VARARGS_KEYWORDS = staticmethod(
        _VARARGS_INSTANCE.meth_varargs_keywords
    )
else:
    _STATICMETHOD_VARARGS = None
    _STATICMETHOD_VARARGS_KEYWORDS = None
_STATICMETHOD_PYFUNC = staticmethod(lambda x: x * 2)
_STATICMETHOD_METHOD_DESCR = staticmethod(str.upper)
_STATICMETHOD_NONCALLABLE = staticmethod(cast(Any, None))


class StaticMethodCallTests(unittest.TestCase):
    """
    Calls through staticmethod objects held in module globals are not
    static calls, so the HIR leaves them as VectorCalls and the LIR
    generator specializes calls to a wrapped PyCFunction directly,
    passing the wrapped function's bound self.
    """

    @cinder_support.failUnlessJITCompiled
    def _sm_o(self, s):
        return _STATICMETHOD_LEN(s)

    @cinder_support.failUnlessJITCompiled
    def _sm_o_wrong_count(self):
        return _STATICMETHOD_LEN()

    @cinder_support.failUnlessJITCompiled
    def _sm_o_kwargs(self):
        return _STATICMETHOD_LEN("abc", x=1)

    @cinder_support.failUnlessJITCompiled
    def _sm_noargs(self):
        return _STATICMETHOD_GETRECURSIONLIMIT()

    @cinder_support.failUnlessJITCompiled
    def _sm_noargs_wrong_count(self):
        return _STATICMETHOD_GETRECURSIONLIMIT(1)

    @cinder_support.failUnlessJITCompiled
    def _sm_fastcall(self, a, b):
        return _STATICMETHOD_MAKETRANS(a, b)

    @cinder_support.failUnlessJITCompiled
    def _sm_fastcall_dict(self, d):
        return _STATICMETHOD_MAKETRANS(d)

    @cinder_support.failUnlessJITCompiled
    def _sm_varargs(self, a, b, c):
        return _STATICMETHOD_VARARGS(a, b, c)

    @cinder_support.failUnlessJITCompiled
    def _sm_varargs_keywords(self, a, b):
        return _STATICMETHOD_VARARGS_KEYWORDS(a, x=b)

    @cinder_support.failUnlessJITCompiled
    def _sm_varargs_keywords_no_kwargs(self, a):
        return _STATICMETHOD_VARARGS_KEYWORDS(a)

    @cinder_support.failUnlessJITCompiled
    def _sm_pyfunc(self, x):
        return _STATICMETHOD_PYFUNC(x)

    @cinder_support.failUnlessJITCompiled
    def _sm_method_descr(self, s):
        return _STATICMETHOD_METHOD_DESCR(s)

    @cinder_support.failUnlessJITCompiled
    def _sm_noncallable(self):
        return _STATICMETHOD_NONCALLABLE()

    def test_staticmethod_fixtures(self) -> None:
        self.assertIs(type(_STATICMETHOD_MAKETRANS), staticmethod)
        self.assertIs(type(cast(staticmethod, _STATICMETHOD_LEN).__func__), type(len))
        self.assertIs(
            type(cast(staticmethod, _STATICMETHOD_GETRECURSIONLIMIT).__func__),
            type(len),
        )

    def test_staticmethod_results(self) -> None:
        self.assertEqual(self._sm_o("abc"), 3)
        self.assertIsInstance(self._sm_noargs(), int)
        self.assertEqual(self._sm_fastcall("ab", "cd"), {97: 99, 98: 100})
        self.assertEqual(self._sm_fastcall_dict({"a": "b"}), {97: "b"})
        self.assertEqual(self._sm_pyfunc(2), 4)
        self.assertEqual(self._sm_method_descr("abc"), "ABC")

    @passIf(_testcapi is None, "requires _testcapi")
    def test_staticmethod_varargs_result(self) -> None:
        self.assertEqual(
            self._sm_varargs(None, None, None),
            (_VARARGS_INSTANCE, (None, None, None)),
        )

    @passIf(_testcapi is None, "requires _testcapi")
    def test_staticmethod_varargs_keywords_result(self) -> None:
        self.assertEqual(
            self._sm_varargs_keywords(1, 2),
            (_VARARGS_INSTANCE, (1,), {"x": 2}),
        )
        self.assertEqual(
            self._sm_varargs_keywords_no_kwargs(1),
            (_VARARGS_INSTANCE, (1,), None),
        )

    def test_staticmethod_errors_raise(self) -> None:
        with self.assertRaises(TypeError):
            self._sm_o_wrong_count()
        with self.assertRaises(TypeError):
            self._sm_o_kwargs()
        with self.assertRaises(TypeError):
            self._sm_noargs_wrong_count()
        with self.assertRaises(TypeError):
            self._sm_noncallable()

    def test_staticmethod_stays_vector_call(self) -> None:
        # Staticmethod calls are specialized by the LIR generator, so the
        # HIR keeps a VectorCall and builds no static call.
        opcodes = cinderx.jit.get_function_hir_opcode_counts(
            StaticMethodCallTests._sm_o
        )
        self.assertIsNotNone(opcodes)
        self.assertIn("VectorCall", opcodes)
        self.assertNotIn("CallStatic", opcodes)


def _resolve_varargs_callee(x, *args):
    return (x, args)


def _resolve_varargs_defaults_callee(a, b=10, *args):
    return (a, b, args)


def _resolve_varargs_gen_callee(a, *args):
    yield args
    yield a


def _resolve_varargs_gen_defaults_callee(a, b=10, *args):
    yield (a, b, args)


def _resolve_no_varargs_callee(a, b):
    return (a, b)


class ResolveVarargsTests(unittest.TestCase):
    """
    simplifyVectorCall resolves calls to known functions with *args by
    filling defaults and passing surplus arguments through flat; the
    callee entry binds them into the *args tuple.
    """

    @cinder_support.failUnlessJITCompiled
    def _resolve_varargs_surplus(self):
        return _resolve_varargs_callee(1, 2, 3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varargs_empty(self):
        return _resolve_varargs_callee(1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varargs_defaults_empty(self):
        return _resolve_varargs_defaults_callee(1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varargs_defaults_surplus(self):
        return _resolve_varargs_defaults_callee(1, 2, 3, 4)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varargs_too_few(self):
        return _resolve_varargs_callee()

    @cinder_support.failUnlessJITCompiled
    def _resolve_no_varargs_too_many(self):
        return _resolve_no_varargs_callee(1, 2, 3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varargs_gen(self):
        return _resolve_varargs_gen_callee(1, 2, 3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varargs_gen_defaults(self):
        return _resolve_varargs_gen_defaults_callee(1)

    def test_resolve_varargs_results(self) -> None:
        self.assertEqual(self._resolve_varargs_surplus(), (1, (2, 3)))
        self.assertEqual(self._resolve_varargs_empty(), (1, ()))
        self.assertEqual(self._resolve_varargs_defaults_empty(), (1, 10, ()))
        self.assertEqual(self._resolve_varargs_defaults_surplus(), (1, 2, (3, 4)))
        self.assertEqual(list(self._resolve_varargs_gen()), [(2, 3), 1])

    def test_resolve_varargs_wrong_counts_raise(self) -> None:
        with self.assertRaises(TypeError):
            self._resolve_varargs_too_few()
        with self.assertRaises(TypeError):
            self._resolve_no_varargs_too_many()

    @skip_unless_jit("Requires inspecting JIT-compiled HIR")
    def test_resolve_varargs_gen_emits_resolved_call(self) -> None:
        # Generator callees are not inlined, so the call stays a
        # VectorCall; resolving it with a filled default emits the
        # func_defaults guard.
        self.assertEqual(list(self._resolve_varargs_gen_defaults()), [(1, 10, ())])
        self.assertTrue(
            force_compile(ResolveVarargsTests._resolve_varargs_gen_defaults)
        )
        opcodes = cinderx.jit.get_function_hir_opcode_counts(
            ResolveVarargsTests._resolve_varargs_gen_defaults
        )
        self.assertIsNotNone(opcodes)
        self.assertIn("VectorCall", opcodes)
        self.assertIn("LoadField", opcodes)
        self.assertNotIn("BeginInlinedFunction", opcodes)


def _resolve_varkw_callee(a, b, **kw):
    return (a, b, kw)


def _resolve_varkw_defaults_callee(a, b=10, **kw):
    return (a, b, kw)


def _resolve_varkw_varargs_callee(a, *args, **kw):
    return (a, args, kw)


def _resolve_varkw_kwonly_callee(a, *, k, **kw):
    return (a, k, kw)


def _resolve_varkw_kwonly_defaults_callee(a, *, k=5, **kw):
    return (a, k, kw)


def _resolve_varkw_posonly_callee(a, /, b, **kw):
    return (a, b, kw)


def _resolve_varkw_gen_callee(a, b, **kw):
    yield (a, b, kw)


def _resolve_varkw_gen_defaults_callee(a, b=10, **kw):
    yield (a, b, kw)


def _resolve_no_varkw_callee(a, b):
    return (a, b)


class ResolveVarKeywordsTests(unittest.TestCase):
    """
    simplifyVectorCall resolves calls to known functions with **kwargs by
    binding keyword arguments to named parameters, filling positional
    defaults, and passing the remaining keywords through with a new
    kwnames tuple; the callee entry collects them into the **kwargs dict.
    """

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_bound(self):
        return _resolve_varkw_callee(1, b=2, extra=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_keywords_only(self):
        return _resolve_varkw_callee(a=1, b=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_excess(self):
        return _resolve_varkw_callee(1, 2, extra=3, other=4)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_defaults_excess(self):
        return _resolve_varkw_defaults_callee(1, extra=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_defaults_bound(self):
        return _resolve_varkw_defaults_callee(1, b=2, z=9)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_varargs(self):
        return _resolve_varkw_varargs_callee(1, 2, 3, extra=4)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_varargs_keyword(self):
        return _resolve_varkw_varargs_callee(a=1, extra=4)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_kwonly(self):
        return _resolve_varkw_kwonly_callee(1, k=2, extra=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_kwonly_keywords(self):
        return _resolve_varkw_kwonly_callee(a=1, k=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_kwonly_default(self):
        return _resolve_varkw_kwonly_defaults_callee(1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_kwonly_default_provided(self):
        return _resolve_varkw_kwonly_defaults_callee(1, k=9)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_posonly(self):
        return _resolve_varkw_posonly_callee(1, 2, a=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_args_name(self):
        return _resolve_varkw_varargs_callee(1, args=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_gen(self):
        return _resolve_varkw_gen_callee(1, b=2, extra=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_gen_defaults(self):
        return _resolve_varkw_gen_defaults_callee(1, extra=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_duplicate(self):
        return _resolve_varkw_callee(1, a=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_duplicate_positional(self):
        return _resolve_varkw_callee(1, 2, b=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_too_few(self):
        return _resolve_varkw_callee()

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_too_few_keyword(self):
        return _resolve_varkw_callee(a=1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_missing_leading(self):
        return _resolve_varkw_defaults_callee(b=2, extra=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_no_varkw_unknown(self):
        return _resolve_no_varkw_callee(1, b=2, extra=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_too_many_positional(self):
        return _resolve_varkw_callee(1, 2, 3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_varkw_kwonly_missing(self):
        return _resolve_varkw_kwonly_callee(1)

    def test_resolve_varkw_results(self) -> None:
        self.assertEqual(self._resolve_varkw_bound(), (1, 2, {"extra": 3}))
        self.assertEqual(self._resolve_varkw_keywords_only(), (1, 2, {}))
        self.assertEqual(self._resolve_varkw_excess(), (1, 2, {"extra": 3, "other": 4}))
        self.assertEqual(self._resolve_varkw_defaults_excess(), (1, 10, {"extra": 3}))
        self.assertEqual(self._resolve_varkw_defaults_bound(), (1, 2, {"z": 9}))
        self.assertEqual(self._resolve_varkw_varargs(), (1, (2, 3), {"extra": 4}))
        self.assertEqual(self._resolve_varkw_varargs_keyword(), (1, (), {"extra": 4}))
        self.assertEqual(self._resolve_varkw_kwonly(), (1, 2, {"extra": 3}))
        self.assertEqual(self._resolve_varkw_kwonly_keywords(), (1, 2, {}))
        self.assertEqual(self._resolve_varkw_kwonly_default(), (1, 5, {}))
        self.assertEqual(self._resolve_varkw_kwonly_default_provided(), (1, 9, {}))
        self.assertEqual(self._resolve_varkw_posonly(), (1, 2, {"a": 3}))
        self.assertEqual(self._resolve_varkw_args_name(), (1, (), {"args": 2}))
        self.assertEqual(list(self._resolve_varkw_gen()), [(1, 2, {"extra": 3})])

    def test_resolve_varkw_errors_raise(self) -> None:
        with self.assertRaises(TypeError):
            self._resolve_varkw_duplicate()
        with self.assertRaises(TypeError):
            self._resolve_varkw_duplicate_positional()
        with self.assertRaises(TypeError):
            self._resolve_varkw_too_few()
        with self.assertRaises(TypeError):
            self._resolve_varkw_too_few_keyword()
        with self.assertRaises(TypeError):
            self._resolve_no_varkw_unknown()
        with self.assertRaises(TypeError):
            self._resolve_varkw_too_many_positional()
        with self.assertRaises(TypeError):
            self._resolve_varkw_kwonly_missing()
        with self.assertRaises(TypeError):
            self._resolve_varkw_missing_leading()

    @skip_unless_jit("Requires inspecting JIT-compiled HIR")
    def test_resolve_varkw_gen_emits_resolved_call(self) -> None:
        # Generator callees are not inlined, so the call stays a
        # VectorCall; resolving it with a filled default emits the
        # func_defaults guard.
        self.assertEqual(
            list(self._resolve_varkw_gen_defaults()), [(1, 10, {"extra": 3})]
        )
        self.assertTrue(
            force_compile(ResolveVarKeywordsTests._resolve_varkw_gen_defaults)
        )
        opcodes = cinderx.jit.get_function_hir_opcode_counts(
            ResolveVarKeywordsTests._resolve_varkw_gen_defaults
        )
        self.assertIsNotNone(opcodes)
        self.assertIn("VectorCall", opcodes)
        self.assertIn("LoadField", opcodes)
        self.assertNotIn("BeginInlinedFunction", opcodes)


def _resolve_kwargs_callee(a, b):
    return (a, b)


def _resolve_kwargs_defaults_callee(a, b=10):
    return (a, b)


def _resolve_kwargs_kwonly_callee(a, *, k):
    return (a, k)


def _resolve_kwargs_kwonly_defaults_callee(a, b=10, *, k):
    return (a, b, k)


def _resolve_kwargs_kwonly_default_callee(a, *, k=5):
    return (a, k)


def _resolve_kwargs_varargs_callee(a, *args, k):
    return (a, args, k)


def _resolve_kwargs_posonly_callee(a, /, b):
    return (a, b)


def _resolve_kwargs_gen_callee(a, b):
    yield (a, b)


def _resolve_kwargs_gen_defaults_callee(a, b=10):
    yield (a, b)


class ResolveKwargsTests(unittest.TestCase):
    """
    simplifyVectorCall resolves keyword calls to known functions without
    **kwargs when every keyword binds to a named parameter, filling
    positional defaults; calls with leftover keywords keep the generic
    path.
    """

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_bound(self):
        return _resolve_kwargs_callee(a=1, b=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_mixed(self):
        return _resolve_kwargs_callee(1, b=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_reversed(self):
        return _resolve_kwargs_callee(b=2, a=1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_defaults(self):
        return _resolve_kwargs_defaults_callee(a=1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_defaults_reversed(self):
        return _resolve_kwargs_defaults_callee(b=2, a=1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_kwonly(self):
        return _resolve_kwargs_kwonly_callee(1, k=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_kwonly_keywords(self):
        return _resolve_kwargs_kwonly_callee(a=1, k=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_kwonly_defaults(self):
        return _resolve_kwargs_kwonly_defaults_callee(a=1, k=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_kwonly_defaults_mixed(self):
        return _resolve_kwargs_kwonly_defaults_callee(1, b=2, k=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_kwonly_default(self):
        return _resolve_kwargs_kwonly_default_callee(1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_varargs(self):
        return _resolve_kwargs_varargs_callee(1, 2, 3, k=4)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_varargs_keyword(self):
        return _resolve_kwargs_varargs_callee(a=1, k=4)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_gen(self):
        return _resolve_kwargs_gen_callee(a=1, b=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_gen_defaults(self):
        return _resolve_kwargs_gen_defaults_callee(a=1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_unknown(self):
        return _resolve_kwargs_callee(1, b=2, extra=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_duplicate(self):
        return _resolve_kwargs_callee(1, a=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_too_few(self):
        return _resolve_kwargs_callee(a=1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_missing_leading(self):
        return _resolve_kwargs_defaults_callee(b=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_missing_leading_kwonly(self):
        return _resolve_kwargs_kwonly_defaults_callee(b=2, k=3)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_kwonly_missing(self):
        return _resolve_kwargs_kwonly_callee(1)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_posonly(self):
        return _resolve_kwargs_posonly_callee(a=1, b=2)

    @cinder_support.failUnlessJITCompiled
    def _resolve_kwargs_posonly_filled(self):
        return _resolve_kwargs_posonly_callee(1, 2, a=3)

    def test_resolve_kwargs_results(self) -> None:
        self.assertEqual(self._resolve_kwargs_bound(), (1, 2))
        self.assertEqual(self._resolve_kwargs_mixed(), (1, 2))
        self.assertEqual(self._resolve_kwargs_reversed(), (1, 2))
        self.assertEqual(self._resolve_kwargs_defaults(), (1, 10))
        self.assertEqual(self._resolve_kwargs_defaults_reversed(), (1, 2))
        self.assertEqual(self._resolve_kwargs_kwonly(), (1, 2))
        self.assertEqual(self._resolve_kwargs_kwonly_keywords(), (1, 2))
        self.assertEqual(self._resolve_kwargs_kwonly_defaults(), (1, 10, 3))
        self.assertEqual(self._resolve_kwargs_kwonly_defaults_mixed(), (1, 2, 3))
        self.assertEqual(self._resolve_kwargs_kwonly_default(), (1, 5))
        self.assertEqual(self._resolve_kwargs_varargs(), (1, (2, 3), 4))
        self.assertEqual(self._resolve_kwargs_varargs_keyword(), (1, (), 4))
        self.assertEqual(list(self._resolve_kwargs_gen()), [(1, 2)])

    def test_resolve_kwargs_errors_raise(self) -> None:
        with self.assertRaises(TypeError):
            self._resolve_kwargs_unknown()
        with self.assertRaises(TypeError):
            self._resolve_kwargs_duplicate()
        with self.assertRaises(TypeError):
            self._resolve_kwargs_too_few()
        with self.assertRaises(TypeError):
            self._resolve_kwargs_kwonly_missing()
        with self.assertRaises(TypeError):
            self._resolve_kwargs_posonly()
        with self.assertRaises(TypeError):
            self._resolve_kwargs_posonly_filled()
        with self.assertRaises(TypeError):
            self._resolve_kwargs_missing_leading()
        with self.assertRaises(TypeError):
            self._resolve_kwargs_missing_leading_kwonly()

    @skip_unless_jit("Requires inspecting JIT-compiled HIR")
    def test_resolve_kwargs_gen_emits_resolved_call(self) -> None:
        # Generator callees are not inlined, so the call stays a
        # VectorCall; resolving it with a filled default emits the
        # func_defaults guard.
        self.assertEqual(list(self._resolve_kwargs_gen_defaults()), [(1, 10)])
        self.assertTrue(force_compile(ResolveKwargsTests._resolve_kwargs_gen_defaults))
        opcodes = cinderx.jit.get_function_hir_opcode_counts(
            ResolveKwargsTests._resolve_kwargs_gen_defaults
        )
        self.assertIsNotNone(opcodes)
        self.assertIn("VectorCall", opcodes)
        self.assertIn("LoadField", opcodes)
        self.assertNotIn("BeginInlinedFunction", opcodes)


class UnpackSequenceTests(unittest.TestCase):
    @failUnlessHasOpcodes("UNPACK_SEQUENCE")
    @cinder_support.failUnlessJITCompiled
    def _unpack_arg(self, seq: Iterable[object], which: str) -> object:
        a, b, c, d = seq
        if which == "a":
            return a
        if which == "b":
            return b
        if which == "c":
            return c
        return d

    @failUnlessHasOpcodes("UNPACK_EX")
    @cinder_support.failUnlessJITCompiled
    def _unpack_ex_arg(self, seq: Iterable[object], which: str) -> object:
        a, b, *c, d = seq
        if which == "a":
            return a
        if which == "b":
            return b
        if which == "c":
            return c
        return d

    def test_unpack_tuple(self) -> None:
        self.assertEqual(self._unpack_arg(("eh", "bee", "see", "dee"), "b"), "bee")
        self.assertEqual(self._unpack_arg((3, 2, 1, 0), "c"), 1)

    def test_unpack_tuple_wrong_size(self) -> None:
        with self.assertRaises(ValueError):
            self._unpack_arg((1, 2, 3, 4, 5), "a")

    def test_unpack_list(self) -> None:
        self.assertEqual(self._unpack_arg(["one", "two", "three", "four"], "a"), "one")

    def test_unpack_gen(self) -> None:
        def gen():
            yield "first"
            yield "second"
            yield "third"
            yield "fourth"

        self.assertEqual(self._unpack_arg(gen(), "d"), "fourth")

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("UNPACK_EX")
    def _unpack_not_iterable(self):
        (a, b, *c) = 1

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("UNPACK_EX")
    def _unpack_insufficient_values(self):
        (a, b, *c) = [1]  # noqa: F841

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("UNPACK_EX")
    def _unpack_insufficient_values_after(self):
        (a, *b, c, d) = [1, 2]  # noqa: F841

    def test_unpack_ex(self) -> None:
        with self.assertRaises(TypeError):
            self._unpack_not_iterable()
        with self.assertRaises(ValueError):
            self._unpack_insufficient_values()
        with self.assertRaises(ValueError):
            self._unpack_insufficient_values_after()

        seq = [1, 2, 3, 4, 5, 6]
        self.assertEqual(self._unpack_ex_arg(seq, "a"), 1)
        self.assertEqual(self._unpack_ex_arg(seq, "b"), 2)
        self.assertEqual(self._unpack_ex_arg(seq, "c"), [3, 4, 5])
        self.assertEqual(self._unpack_ex_arg(seq, "d"), 6)

    def test_unpack_sequence_with_iterable(self) -> None:
        class C:
            def __init__(self, value):
                self.value = value

            def __iter__(self):
                return iter(self.value)

        seq = (1, 2, 3, 4)
        self.assertEqual(self._unpack_arg(C(seq), "a"), 1)
        self.assertEqual(self._unpack_arg(C(seq), "b"), 2)
        self.assertEqual(self._unpack_arg(C(seq), "c"), 3)
        self.assertEqual(self._unpack_arg(C(seq), "d"), 4)
        with self.assertRaisesRegex(ValueError, "not enough values to unpack"):
            self._unpack_arg(C(()), "a")

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("UNPACK_SEQUENCE")
    def _unpack_twice(
        self, first: Iterable[object], second: Iterable[object]
    ) -> tuple[object, ...]:
        a, b, c, d = first
        a, b, c, d = second
        return (a, b, c, d)

    def test_unpack_sequence_reassigning_locals(self) -> None:
        """The items array must survive the decrefs of the old locals.

        The second unpack has to release the four values the first one
        bound, which the JIT can batch into a single call.  That call and
        the unpacked items must not share stack space, or the items are
        overwritten before they are read back.
        """

        class C:
            def __init__(self, value):
                self.value = value

            def __iter__(self):
                return iter(self.value)

        first = (object(), object(), object(), object())
        second = (object(), object(), object(), object())
        # Custom iterables take the slow path, which writes the unpacked
        # items into a stack array.
        self.assertEqual(self._unpack_twice(C(first), C(second)), second)

    def test_unpack_sequence_iterable_refcount(self) -> None:
        """Verify no reference leak when unpacking a custom iterable."""
        import sys

        class C:
            def __init__(self, value):
                self.value = value

            def __iter__(self):
                return iter(self.value)

        obj = object()
        base_refcount = sys.getrefcount(obj)
        # Unpack via the slow path (custom iterable, not tuple/list).
        self._unpack_arg(C((obj, 2, 3, 4)), "a")
        self.assertEqual(sys.getrefcount(obj), base_refcount)

    def test_unpack_ex_with_iterable(self) -> None:
        class C:
            def __init__(self, value):
                self.value = value

            def __iter__(self):
                return iter(self.value)

        seq = (1, 2, 3, 4, 5, 6)
        self.assertEqual(self._unpack_ex_arg(C(seq), "a"), 1)
        self.assertEqual(self._unpack_ex_arg(C(seq), "b"), 2)
        self.assertEqual(self._unpack_ex_arg(C(seq), "c"), [3, 4, 5])
        self.assertEqual(self._unpack_ex_arg(C(seq), "d"), 6)
        with self.assertRaisesRegex(ValueError, "not enough values to unpack"):
            self._unpack_ex_arg(C(()), "a")


class DeleteSubscrTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("DELETE_SUBSCR")
    def _delit(self, container: Any, key: object) -> None:
        del container[key]

    def test_builtin_types(self) -> None:
        li = [1, 2, 3]
        self._delit(li, 1)
        self.assertEqual(li, [1, 3])

        d = {"foo": 1, "bar": 2}
        self._delit(d, "foo")
        self.assertEqual(d, {"bar": 2})

    def test_custom_type(self) -> None:
        class CustomContainer:
            def __init__(self):
                self.item = None

            def __delitem__(self, item):
                self.item = item

        c = CustomContainer()
        self._delit(c, "foo")
        self.assertEqual(c.item, "foo")

    def test_missing_key(self) -> None:
        d = {"foo": 1}
        with self.assertRaises(KeyError):
            self._delit(d, "bar")

    def test_custom_error(self) -> None:
        class CustomContainer:
            def __delitem__(self, item):
                raise Exception("testing 123")

        c = CustomContainer()
        with self.assertRaisesRegex(Exception, "testing 123"):
            self._delit(c, "foo")


class DeleteFastTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("DELETE_FAST")
    def _del(self) -> None:
        x = 2
        del x

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("DELETE_FAST")
    def _del_arg(self, a: object) -> None:
        del a

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("DELETE_FAST")
    def _del_and_raise(self):
        x = 2
        del x
        return x

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("DELETE_FAST")
    def _del_arg_and_raise(self, a):
        del a
        return a  # noqa: F821

    @failUnlessHasOpcodes("DELETE_FAST")
    @cinder_support.failUnlessJITCompiled
    def _del_ex_no_raise(self) -> int | None:
        try:
            return min(1, 2)
        except Exception as e:  # noqa: F841
            pass

    @failUnlessHasOpcodes("DELETE_FAST")
    @cinder_support.failUnlessJITCompiled
    def _del_ex_raise(self):
        try:
            raise Exception()
        except Exception as e:  # noqa: F841
            pass
        return e  # noqa: F821

    def test_del_local(self) -> None:
        self.assertEqual(self._del(), None)

    def test_del_arg(self) -> None:
        self.assertEqual(self._del_arg(42), None)

    def test_del_and_raise(self) -> None:
        with self.assertRaises(NameError):
            self._del_and_raise()

    def test_del_arg_and_raise(self) -> None:
        with self.assertRaises(NameError):
            self.assertEqual(self._del_arg_and_raise(42), None)

    def test_del_ex_no_raise(self) -> None:
        self.assertEqual(self._del_ex_no_raise(), 1)

    def test_del_ex_raise(self) -> None:
        with self.assertRaises(NameError):
            self.assertEqual(self._del_ex_raise(), 42)


class DictSubscrTests(unittest.TestCase):
    def test_int_custom_class(self) -> None:
        class C:
            def __init__(self, value):
                self.value = value

            def __eq__(self, other):
                raise RuntimeError("no way!!")

            def __hash__(self):
                return hash(self.value)

        c = C(333)
        d = {}
        d[c] = 1
        with self.assertRaises(RuntimeError):
            # pyrefly: ignore [bad-index]
            d[333]

    def test_unicode_custom_class(self) -> None:
        class C:
            def __init__(self, value):
                self.value = value

            def __eq__(self, other):
                raise RuntimeError("no way!!")

            def __hash__(self):
                return hash(self.value)

        c = C("x")
        d = {}
        d[c] = 1
        with self.assertRaises(RuntimeError):
            # pyrefly: ignore [bad-index]
            d["x"]


class KeywordOnlyArgTests(unittest.TestCase):
    @unittest.skipIf(
        cinder_support.FREE_THREADING_BUILD and sys.platform == "win32",
        "T300137953: on Windows free-threaded builds, JIT functions with 9+ "
        "parameters can see a wrong value in a high parameter slot",
    )
    def test_more_argument_slots_than_stack_space(self) -> None:
        # 9 parameter slots plus one per keyword-only default: 17, more than
        # the 16 the binding helpers keep on the stack.
        def f(a, *, k0=0, k1=1, k2=2, k3=3, k4=4, k5=5, k6=6, k7=7):
            return (a, k0, k1, k2, k3, k4, k5, k6, k7)

        self.assertTrue(force_compile(f))
        self.assertEqual(f(1, k3="k"), (1, 0, 1, 2, "k", 4, 5, 6, 7))

    @cinder_support.failUnlessJITCompiled
    def f1(self, *, val: int = 10) -> int:
        return val

    @cinder_support.failUnlessJITCompiled
    def f2(self, which, *, y=10, z=20):
        if which == 0:
            return y
        elif which == 1:
            return z
        return which

    @cinder_support.failUnlessJITCompiled
    def f3(self, which, *, y, z=20):
        if which == 0:
            return y
        elif which == 1:
            return z
        return which

    @cinder_support.failUnlessJITCompiled
    def f4(self, which, *, y, z=20, **kwargs):
        if which == 0:
            return y
        elif which == 1:
            return z
        elif which == 2:
            return kwargs
        return which

    def test_kwonly_arg_passed_as_positional(self) -> None:
        msg = "takes 1 positional argument but 2 were given"
        with self.assertRaisesRegex(TypeError, msg):
            self.f1(100)
        msg = "takes 2 positional arguments but 3 were given"
        with self.assertRaisesRegex(TypeError, msg):
            self.f3(0, 1)

    def test_kwonly_args_with_kwdefaults(self) -> None:
        self.assertEqual(self.f1(), 10)
        self.assertEqual(self.f1(val=20), 20)
        self.assertEqual(self.f2(0), 10)
        self.assertEqual(self.f2(0, y=20), 20)
        self.assertEqual(self.f2(1), 20)
        self.assertEqual(self.f2(1, z=30), 30)

    def test_kwonly_args_without_kwdefaults(self) -> None:
        self.assertEqual(self.f3(0, y=10), 10)
        self.assertEqual(self.f3(1, y=10), 20)
        self.assertEqual(self.f3(1, y=10, z=30), 30)

    def test_kwonly_args_and_varkwargs(self) -> None:
        self.assertEqual(self.f4(0, y=10), 10)
        self.assertEqual(self.f4(1, y=10), 20)
        self.assertEqual(self.f4(1, y=10, z=30, a=40), 30)
        self.assertEqual(self.f4(2, y=10, z=30, a=40, b=50), {"a": 40, "b": 50})


class PositionalDefaultsWithKeywordCallTest(unittest.TestCase):
    """Test that positional args with defaults are filled correctly
    when the function is called with keyword arguments."""

    @cinder_support.failUnlessJITCompiled
    def f(self, a: int, b: int = 2, c: int = 3) -> tuple[int, int, int]:
        return (a, b, c)

    def test_skip_default_with_kwarg(self) -> None:
        self.assertEqual(self.f(1, b=20), (1, 20, 3))
        self.assertEqual(self.f(1, c=30), (1, 2, 30))

    def test_override_defaults_with_kwargs(self) -> None:
        self.assertEqual(self.f(1, b=20, c=30), (1, 20, 30))

    def test_missing_required_arg_with_kwargs(self) -> None:
        with self.assertRaises(TypeError):
            self.f(b=20, c=30)


class DefaultArgLifetimeTest(StaticTestBase):
    """
    A JIT-compiled function borrows its arguments for the whole call, including
    the defaults bound for it.  Replacing or mutating its own defaults while it
    runs must not free one it is still using.
    """

    class Default:
        pass

    default_alive: "weakref.ref[Default]"

    def bind_new_default(
        self, f: object, attr: str, wrap: Callable[[object], object]
    ) -> None:
        default = self.Default()
        self.default_alive = weakref.ref(default)
        setattr(f, attr, wrap(default))

    def test_positional_default(self) -> None:
        def f(a, b=None):
            f.__defaults__ = (None,)
            return self.default_alive() is not None

        self.assertTrue(force_compile(f))
        for name, call in (("too_few", lambda: f(1)), ("keyword", lambda: f(a=1))):
            with self.subTest(name):
                self.bind_new_default(f, "__defaults__", lambda d: (d,))
                self.assertTrue(call())
                # ...and releases it after the call.
                self.assertIsNone(self.default_alive())

    def test_keyword_only_default(self) -> None:
        def replace(a, *, b=None):
            replace.__kwdefaults__ = {"b": None}
            return self.default_alive() is not None

        def mutate(a, *, b=None):
            mutate.__kwdefaults__["b"] = None
            return self.default_alive() is not None

        for f in (replace, mutate):
            with self.subTest(f.__name__):
                self.assertTrue(force_compile(f))
                self.bind_new_default(f, "__kwdefaults__", lambda d: {"b": d})
                self.assertTrue(f(1))
                self.assertIsNone(self.default_alive())

    @skip_test_if_oss("xxclassloader")
    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    @skip_test_if_oss("xxclassloader")
    def test_static_defaults(self) -> None:
        codestr = """
            from __static__ import double, int64

            alive: list = []

            def primitive_arg(a: int64, b: object = None) -> bool:
                primitive_arg.__defaults__ = (None,)
                return alive[0]()

            def double_return(a: object, b: object = None) -> double:
                double_return.__defaults__ = (None,)
                return 1.0 if alive[0]() else 0.0
        """
        with self.in_module(codestr) as mod:
            mod.alive.append(lambda: self.default_alive() is not None)
            for name, f, call in (
                ("primitive_arg", mod.primitive_arg, lambda: mod.primitive_arg(1)),
                ("keyword", mod.primitive_arg, lambda: mod.primitive_arg(a=1)),
                ("double_return", mod.double_return, lambda: mod.double_return(1)),
            ):
                with self.subTest(name):
                    self.assertTrue(force_compile(f))
                    self.bind_new_default(f, "__defaults__", lambda d: (d,))
                    self.assertTrue(call())
                    self.assertIsNone(self.default_alive())


class ArgumentBindingErrorTest(StaticTestBase):
    """An error raised while the JIT binds a call's arguments propagates."""

    class Name(str):
        def __hash__(self) -> int:
            return str.__hash__(self)

        def __eq__(self, other: object) -> bool:
            raise ArithmeticError("compared")

    def test_keyword_comparison_raises(self) -> None:
        def simple(a: object, b: object) -> object:
            return b

        def with_kwargs(a: object, b: object, **kwargs: object) -> object:
            return b

        for f in (simple, with_kwargs):
            with self.subTest(f.__name__):
                self.assertTrue(force_compile(f))
                with self.assertRaisesRegex(ArithmeticError, "compared"):
                    f(1, **{self.Name("b"): 2})

    def test_keyword_only_default_lookup_raises(self) -> None:
        def f(a: object, *, b: object = None) -> object:
            return b

        self.assertTrue(force_compile(f))
        f.__kwdefaults__ = {self.Name("b"): 2}
        with self.assertRaisesRegex(ArithmeticError, "compared"):
            f(1)

    @skip_test_if_oss("xxclassloader")
    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    @skip_test_if_oss("xxclassloader")
    def test_static_keyword_comparison_raises(self) -> None:
        codestr = """
            from __static__ import int64

            def f(a: int64, b: object) -> int64:
                return a
        """
        with self.in_module(codestr) as mod:
            self.assertTrue(force_compile(mod.f))
            with self.assertRaisesRegex(ArithmeticError, "compared"):
                mod.f(1, **{self.Name("b"): 2})


# pyrefly: ignore [bad-argument-type]
@skip_test_if_oss("xxclassloader")
class PrimitiveArgsKeywordOnlyDefaultTest(StaticTestBase):
    """
    A Static Python function with primitive arguments, called positionally from
    Python, gets its keyword-only defaults.
    """

    def assert_positional_call(
        self, codestr: str, arg: object, expected: object
    ) -> None:
        with self.in_module(codestr) as mod:
            self.assertTrue(force_compile(mod.f))
            self.assertEqual(mod.f(arg), expected)

    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    def test_object_default(self) -> None:
        codestr = """
            from __static__ import int64

            def f(a: int64, *, b: object = "default") -> object:
                return b
        """
        self.assert_positional_call(codestr, 1, "default")

    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    def test_int64_default(self) -> None:
        codestr = """
            from __static__ import int64

            def f(a: int64, *, b: int64 = 5) -> int64:
                return a + b
        """
        self.assert_positional_call(codestr, 1, 6)

    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    def test_double_default(self) -> None:
        codestr = """
            from __static__ import double

            def f(a: double, *, b: double = 2.5) -> double:
                return a + b
        """
        self.assert_positional_call(codestr, 1.0, 3.5)


class ClassA:
    z = 100
    x = 41

    def g(self, a: int) -> int:
        return 42 + a

    @classmethod
    def cls_g(cls, a: int) -> int:
        return 100 + a


class ClassB(ClassA):
    def f(self, a: int) -> int:
        return super().g(a=a)

    def f_2arg(self, a: int) -> int:
        return super().g(a=a)

    @classmethod
    def cls_f(cls, a: int) -> int:
        return super().cls_g(a=a)

    @classmethod
    def cls_f_2arg(cls, a: int) -> int:
        return super().cls_g(a=a)

    @property
    # pyrefly: ignore [bad-override]
    def x(self) -> int:
        return super().x + 1

    @property
    def x_2arg(self) -> int:
        return super().x + 1


class SuperAccessTest(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def test_super_method(self) -> None:
        self.assertEqual(ClassB().f(1), 43)
        self.assertEqual(ClassB().f_2arg(1), 43)
        self.assertEqual(ClassB.cls_f(99), 199)
        self.assertEqual(ClassB.cls_f_2arg(99), 199)

    @cinder_support.failUnlessJITCompiled
    def test_super_method_kwarg(self) -> None:
        self.assertEqual(ClassB().f(1), 43)
        self.assertEqual(ClassB().f_2arg(1), 43)
        self.assertEqual(ClassB.cls_f(1), 101)
        self.assertEqual(ClassB.cls_f_2arg(1), 101)

    @cinder_support.failUnlessJITCompiled
    def test_super_attr(self) -> None:
        self.assertEqual(ClassB().x, 42)
        self.assertEqual(ClassB().x_2arg, 42)


class MethodCallDeoptTests(unittest.TestCase):
    """A guard failure while a method call's arguments are evaluated resumes
    the call in the interpreter with the loaded callable on the stack."""

    def _compile_then_deopt(
        self, method: Callable[..., object], receiver: object
    ) -> object:
        # Warm up `arg + 1` on ints so the compiled method guards that `arg` is
        # an int, then pass a float to fail that guard in the middle of the
        # super() call's arguments.
        jit_suppress(method)
        for _ in range(100):
            self.assertEqual(method(receiver, 1), 3)
        jit_unsuppress(method)
        self.assertTrue(force_compile(method))
        cinderx.jit.clear_runtime_stats()
        result = method(receiver, 1.5)
        deopts = cast(
            list[dict[str, dict[str, Any]]],
            cinderx.jit.get_and_clear_runtime_stats().get("deopt") or (),
        )
        self.assertTrue(
            any(
                event["normal"]["func_qualname"] == method.__qualname__
                and event["normal"]["reason"] == "GuardFailure"
                for event in deopts
            )
        )
        return result

    def test_super_staticmethod(self) -> None:
        result = self._compile_then_deopt(SuperCallee.static_method, SuperCallee())
        self.assertEqual(result, 3.5)

    def test_super_classmethod(self) -> None:
        result = self._compile_then_deopt(SuperCallee.class_method, SuperCallee())
        self.assertEqual(result, 3.5)

    def test_super_method_with_getattr(self) -> None:
        # A custom __getattr__ makes super() load a bound method rather than
        # the function and self.
        result = self._compile_then_deopt(
            SuperCalleeWithGetattr.method, SuperCalleeWithGetattr()
        )
        self.assertEqual(result, 3.5)

    @run_in_fork
    def test_none_attribute_call_raises(self) -> None:
        def call(holder: Holder, arg: Any) -> object:
            # pyrefly: ignore [not-callable]
            return holder.fn(1, arg + 1)

        add = Holder(lambda a, b: a + b)
        jit_suppress(call)
        for _ in range(100):
            self.assertEqual(call(add, 1), 3)
        jit_unsuppress(call)
        self.assertTrue(force_compile(call))
        with self.assertRaisesRegex(TypeError, "'NoneType' object is not callable"):
            call(Holder(None), 1.5)


class Holder:
    __slots__ = ("fn",)

    def __init__(self, fn: Callable[[int, int], int] | None) -> None:
        self.fn = fn


class SuperCalleeBase:
    @staticmethod
    def static_method(a: int, b: int) -> int:
        return a + b

    @classmethod
    def class_method(cls, a: int, b: int) -> int:
        return a + b

    def method(self, a: int, b: int) -> int:
        return a + b


class SuperCallee(SuperCalleeBase):
    # pyrefly: ignore [bad-override]
    def static_method(self, arg: Any) -> int:
        return super().static_method(1, arg + 1)

    # pyrefly: ignore [bad-override]
    def class_method(self, arg: Any) -> int:
        return super().class_method(1, arg + 1)


class SuperCalleeWithGetattr(SuperCalleeBase):
    def __getattr__(self, name: str) -> NoReturn:
        raise AttributeError(name)

    # pyrefly: ignore [bad-override]
    def method(self, arg: Any) -> int:
        return super().method(1, arg + 1)


# pyrefly: ignore [bad-argument-type]
@skip_test_if_oss("xxclassloader")
class RegressionTests(StaticTestBase):
    # Detects an issue in the backend where the Store instruction generated 32-
    # bit memory writes for 64-bit constants.
    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    def test_store_of_64bit_immediates(self) -> None:
        codestr = """
            from __static__ import int64, box
            class Cint64:
                def __init__(self):
                    self.a: int64 = 0x5555555555555555

            def testfunc():
                c = Cint64()
                c.a = 2
                return box(c.a) == 2
        """
        with self.in_module(codestr) as mod:
            testfunc = mod.testfunc
            self.assertTrue(testfunc())

            if compiles_after_one_call():
                self.assertTrue(is_jit_compiled_after_call(testfunc))


# pyrefly: ignore [bad-argument-type]
@skip_test_if_oss("xxclassloader")
class CinderJitModuleTests(StaticTestBase):
    @unittest.skipIf(_testcapi is None, "requires _testcapi")
    @run_in_fork
    def test_failed_compile_under_memory_pressure_runs_interpreted(self) -> None:
        assert _testcapi is not None

        def f() -> int:
            return 42

        if not cinderx.jit.lazy_compile(f):
            self.skipTest("function cannot be lazily compiled")
        _testcapi.set_nomemory(0)
        try:
            result = f()
        finally:
            _testcapi.remove_mem_hooks()
        self.assertEqual(result, 42)

    def test_bad_disable(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-count, bad-argument-type]
            cinderx.jit.disable(1, 2, 3)

    def test_jit_suppress(self) -> None:
        @jit_suppress
        def x():
            pass

        self.assertEqual(x.__code__.co_flags & CO_SUPPRESS_JIT, CO_SUPPRESS_JIT)

    def test_jit_suppress_static(self) -> None:
        codestr = """
            import cinderx.jit

            @cinderx.jit.jit_suppress
            def f():
                return True

            def g():
                return True
        """
        with self.in_module(codestr) as mod:
            f = mod.f
            g = mod.g
            self.assertTrue(f())
            self.assertTrue(g())

            self.assertFalse(is_jit_compiled(f))

            if compiles_after_one_call():
                self.assertTrue(is_jit_compiled_after_call(g))

    @passIf(
        not cinderx.jit.is_hir_inliner_enabled(),
        "meaningless without HIR inliner enabled",
    )
    def test_num_inlined_functions(self) -> None:
        codestr = """
            import cinderx.jit

            @cinderx.jit.jit_suppress
            def f():
                return True

            def g():
                return f()
        """
        with self.in_module(codestr) as mod:
            f = mod.f
            g = mod.g
            self.assertTrue(g())

            self.assertFalse(is_jit_compiled(f))

            if compiles_after_one_call():
                self.assertTrue(is_jit_compiled_after_call(g))
                self.assertEqual(cinderx.jit.get_num_inlined_functions(g), 1)


class DeleteAttrTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    # 3.16 (gh-145855) removed DELETE_ATTR; `del obj.foo` is now
    # PUSH_NULL; STORE_ATTR (a NULL value performs the delete).
    @failUnlessHasOpcodes(
        "STORE_ATTR" if sys.version_info >= (3, 16) else "DELETE_ATTR"
    )
    def del_foo(self, obj: Any) -> None:
        del obj.foo

    def test_delete_attr(self) -> None:
        class C:
            pass

        c = C()
        # pyrefly: ignore [missing-attribute]
        c.foo = "bar"
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(c.foo, "bar")
        self.del_foo(c)
        with self.assertRaises(AttributeError):
            c.foo

    def test_delete_attr_raises(self) -> None:
        class C:
            @property
            def foo(self):
                return "hi"

        c = C()
        self.assertEqual(c.foo, "hi")
        with self.assertRaises(AttributeError):
            self.del_foo(c)


class OtherTests(unittest.TestCase):
    def test_mlock_profiler_dependencies(self) -> None:
        cinderx.jit.mlock_profiler_dependencies()

    def test_page_in_profiler_dependencies(self) -> None:
        qualnames = cinderx.jit.page_in_profiler_dependencies()
        self.assertTrue(len(qualnames) > 0)


class SpillSlotReuseTests(unittest.TestCase):
    @staticmethod
    def _make_calls(n: int) -> Callable[[list[object]], None]:
        # The unpacked locals stay live across every call.
        body = "\n".join(f"    f(a, ({i}, 1), b)" for i in range(n))
        namespace: dict[str, object] = {"f": max}
        exec(f"def calls(args):\n    a, b = args\n{body}\n", namespace)
        return cast(Callable[[list[object]], None], namespace["calls"])

    @skip_unless_jit("Requires inspecting JIT-compiled frame sizes")
    def test_spill_size_independent_of_call_count(self) -> None:
        few = self._make_calls(10)
        many = self._make_calls(200)
        self.assertTrue(force_compile(few))
        self.assertTrue(force_compile(many))
        many([(1, 1), (2, 1)])
        self.assertEqual(
            cinderx.jit.get_compiled_spill_stack_size(many),
            cinderx.jit.get_compiled_spill_stack_size(few),
        )


class CallIntrinsicTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("CALL_INTRINSIC_1")
    def unary_positive_unused(self, x: Any) -> int:
        y = +x  # noqa: F841
        return 1

    def test_failing_intrinsic_raises(self) -> None:
        # The intrinsic's NULL result must raise from this frame instead of
        # flowing on as a value (here, into a decref of the dead `y`).
        try:
            self.unary_positive_unused(object())
        except TypeError as e:
            self.assertIn("bad operand type for unary +", str(e))
            names = [frame.name for frame in traceback.extract_tb(e.__traceback__)]
        else:
            self.fail("Expected TypeError")
        self.assertEqual(names[-1], "unary_positive_unused")
        self.assertEqual(self.unary_positive_unused(1), 1)


class GetIterForIterTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("FOR_ITER", "GET_ITER")
    def doit(self, iterable: Iterable[object]) -> int:
        for _ in iterable:
            pass
        return 42

    def test_iterate_through_builtin(self) -> None:
        self.assertEqual(self.doit([1, 2, 3]), 42)

    def test_custom_iterable(self) -> None:
        class MyIterable:
            def __init__(self, limit):
                self.idx = 0
                self.limit = limit

            def __iter__(self):
                return self

            def __next__(self):
                if self.idx == self.limit:
                    raise StopIteration
                retval = self.idx
                self.idx += 1
                return retval

        it = MyIterable(5)
        self.assertEqual(self.doit(it), 42)
        self.assertEqual(it.idx, it.limit)

    def test_iteration_raises_error(self) -> None:
        class MyException(Exception):
            pass

        class MyIterable:
            def __init__(self):
                self.idx = 0

            def __iter__(self):
                return self

            def __next__(self):
                if self.idx == 3:
                    raise MyException(f"raised error on idx {self.idx}")
                self.idx += 1
                return 1

        with self.assertRaisesRegex(MyException, "raised error on idx 3"):
            self.doit(MyIterable())

    def test_iterate_generator(self) -> None:
        x = None

        def gen():
            nonlocal x
            yield 1
            yield 2
            yield 3
            x = 42

        self.doit(gen())
        self.assertEqual(x, 42)


class SetUpdateTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("BUILD_SET", "SET_UPDATE")
    def doit_unchecked(self, iterable: Any) -> set[object]:
        return {*iterable}

    def doit(self, iterable: Any) -> set[object]:
        result = self.doit_unchecked(iterable)
        self.assertIs(type(result), set)
        return result

    def test_iterate_non_iterable_raises_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "'int' object is not iterable"):
            self.doit(42)

    def test_iterate_set_builds_set(self) -> None:
        self.assertEqual(self.doit({1, 2, 3}), {1, 2, 3})

    def test_iterate_dict_builds_set(self) -> None:
        self.assertEqual(
            self.doit({"hello": "world", "goodbye": "world"}), {"hello", "goodbye"}
        )

    def test_iterate_getitem_iterable_builds_set(self) -> None:
        class C:
            def __getitem__(self, index):
                if index < 4:
                    return index
                raise IndexError

        self.assertEqual(self.doit(C()), {0, 1, 2, 3})

    def test_iterate_iter_iterable_builds_set(self) -> None:
        class C:
            def __iter__(self):
                return iter([1, 2, 3])

        self.assertEqual(self.doit(C()), {1, 2, 3})


@passUnless(
    sys.version_info >= (3, 15), "3.15+ leaves tuples of non-GC items untracked"
)
class BuildTupleGCTrackingTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("BUILD_TUPLE")
    def build_pair(self, a: object, b: object) -> tuple[object, object]:
        return (a, b)

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("BUILD_TUPLE")
    def build_from_non_gc_constants(self) -> tuple[object, object]:
        x = 1
        return (x, "a")

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("BUILD_TUPLE")
    def build_with_new_list(self) -> tuple[object, object]:
        x = []
        return (1, x)

    def test_non_gc_items_untracked(self) -> None:
        self.assertFalse(gc.is_tracked(self.build_pair(1, "a")))
        self.assertFalse(gc.is_tracked(self.build_pair(1.5, object())))
        self.assertFalse(gc.is_tracked(self.build_pair(None, True)))

    def test_gc_items_tracked(self) -> None:
        self.assertTrue(gc.is_tracked(self.build_pair(1, [])))
        self.assertTrue(gc.is_tracked(self.build_pair({}, "a")))
        # Tuples are a GC type, even when untracked themselves.
        self.assertTrue(gc.is_tracked(self.build_pair((), 2)))

    def test_statically_known_item_types(self) -> None:
        self.assertFalse(gc.is_tracked(self.build_from_non_gc_constants()))
        self.assertTrue(gc.is_tracked(self.build_with_new_list()))


# TASK(T125845248): After D38227343 is landed and support for COMPARE_OP is in,
# remove UnpackSequenceTests entirely. It will then be covered by the other
# UnpackSequenceTests above.
class UnpackSequenceTestsWithoutCompare(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("UNPACK_SEQUENCE")
    def doit(self, iterable: Iterable[object]) -> object:
        x, y = iterable
        return x

    def test_unpack_sequence_with_tuple(self) -> None:
        self.assertEqual(self.doit((1, 2)), 1)
        with self.assertRaisesRegex(ValueError, "not enough values to unpack"):
            self.doit(())

    def test_unpack_sequence_with_list(self) -> None:
        self.assertEqual(self.doit([1, 2]), 1)
        with self.assertRaisesRegex(ValueError, "not enough values to unpack"):
            self.doit([])

    def test_unpack_sequence_with_iterable(self) -> None:
        class C:
            def __init__(self, value):
                self.value = value

            def __iter__(self):
                return iter(self.value)

        self.assertEqual(self.doit(C((1, 2))), 1)
        with self.assertRaisesRegex(ValueError, "not enough values to unpack"):
            self.doit(C(()))


# TASK(T125845248): After D38227343 is landed and support for COMPARE_OP is in,
# remove UnpackExTests entirely. It will then be covered by UnpackSequenceTests
# above.
class UnpackExTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("UNPACK_EX")
    def doit(self, iterable: Iterable[object]) -> object:
        x, *y = iterable
        return x

    def test_unpack_ex_with_tuple(self) -> None:
        self.assertEqual(self.doit((1, 2)), 1)
        with self.assertRaisesRegex(ValueError, "not enough values to unpack"):
            self.doit(())

    def test_unpack_ex_with_list(self) -> None:
        self.assertEqual(self.doit([1, 2]), 1)
        with self.assertRaisesRegex(ValueError, "not enough values to unpack"):
            self.doit([])

    def test_unpack_ex_with_iterable(self) -> None:
        class C:
            def __init__(self, value):
                self.value = value

            def __iter__(self):
                return iter(self.value)

        self.assertEqual(self.doit(C((1, 2))), 1)
        with self.assertRaisesRegex(ValueError, "not enough values to unpack"):
            self.doit(C(()))


class StoreSubscrTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("STORE_SUBSCR")
    def doit(self, obj: Any, key: object, value: object) -> None:
        obj[key] = value

    def test_store_subscr_with_list_sets_item(self) -> None:
        obj = [1, 2, 3]
        self.doit(obj, 1, "hello")
        self.assertEqual(obj, [1, "hello", 3])

    def test_store_subscr_with_dict_sets_item(self) -> None:
        obj = {"hello": "cinder"}
        self.doit(obj, "hello", "world")
        self.assertEqual(obj, {"hello": "world"})

    def test_store_subscr_calls_setitem(self) -> None:
        class C:
            def __init__(self):
                self.called = None

            def __setitem__(self, key, value):
                self.called = (key, value)

        obj = C()
        self.doit(obj, "hello", "world")
        self.assertEqual(obj.called, ("hello", "world"))

    def test_store_subscr_deopts_on_exception(self) -> None:
        class C:
            def __setitem__(self, key, value):
                raise ExampleException("hello")

        obj = C()
        with self.assertRaisesRegex(ExampleException, "hello"):
            self.doit(obj, 1, 2)


SUBSCR_OP = "BINARY_SUBSCR" if sys.version_info < (3, 14) else "BINARY_OP"


class ListSubscrTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes(SUBSCR_OP)
    def positive_index(self) -> int:
        lst = [10, 20, 30]
        return lst[1]

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes(SUBSCR_OP)
    def negative_index(self) -> int:
        lst = [10, 20, 30]
        return lst[-1]

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes(SUBSCR_OP)
    def out_of_bounds(self) -> int:
        lst = [10, 20, 30]
        return lst[5]

    def test_positive_index(self) -> None:
        self.assertEqual(self.positive_index(), 20)

    def test_negative_index(self) -> None:
        self.assertEqual(self.negative_index(), 30)

    def test_out_of_bounds_raises_index_error(self) -> None:
        with self.assertRaises(IndexError):
            self.out_of_bounds()


FORMAT_OP = "FORMAT_VALUE" if sys.version_info < (3, 14) else "FORMAT_SIMPLE"


class FormatValueTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("BUILD_STRING", FORMAT_OP)
    def doit(self, obj: object) -> str:
        return f"hello{obj}world"

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("BUILD_STRING", FORMAT_OP)
    def doit_repr(self, obj: object) -> str:
        return f"hello{obj!r}world"

    def test_format_value_calls_str(self) -> None:
        class C:
            def __str__(self):
                return "foo"

        self.assertEqual(self.doit(C()), "hellofooworld")

    def test_format_value_calls_str_with_exception(self) -> None:
        class C:
            def __str__(self):
                raise ExampleException("no")

        with self.assertRaisesRegex(ExampleException, "no"):
            self.doit(C())

    def test_format_value_calls_repr(self) -> None:
        class C:
            def __repr__(self):
                return "bar"

        self.assertEqual(self.doit_repr(C()), "hellobarworld")

    def test_format_value_calls_repr_with_exception(self) -> None:
        class C:
            def __repr__(self):
                raise ExampleException("no")

        with self.assertRaisesRegex(ExampleException, "no"):
            self.doit_repr(C())


class ListExtendTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("LIST_EXTEND")
    def extend_list(self, it: Iterable[int]) -> list[int]:
        return [1, *it]

    def test_list_extend_with_list(self) -> None:
        self.assertEqual(self.extend_list([2, 3, 4]), [1, 2, 3, 4])

    def test_list_extend_with_iterable(self) -> None:
        class A:
            def __init__(self, value):
                self.value = value

            def __iter__(self):
                return iter(self.value)

        extended_list = self.extend_list(A([2, 3]))
        self.assertEqual(type(extended_list), list)
        self.assertEqual(extended_list, [1, 2, 3])

    def test_list_extend_with_non_iterable_raises_type_error(self) -> None:
        err_msg = r"Value after \* must be an iterable, not int"
        with self.assertRaisesRegex(TypeError, err_msg):
            self.extend_list(1)


class SetupWithException(Exception):
    pass


class SetupWithTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("WITH_EXCEPT_START")
    def with_returns_value(self, mgr: Any) -> object:
        with mgr as x:
            return x

    def test_with_calls_enter_and_exit(self) -> None:
        class MyCtxMgr:
            def __init__(self):
                self.enter_called = False
                self.exit_args = None

            def __enter__(self):
                self.enter_called = True
                return self

            def __exit__(self, typ, val, tb):
                self.exit_args = (typ, val, tb)
                return False

        mgr = MyCtxMgr()
        self.assertEqual(self.with_returns_value(mgr), mgr)
        self.assertTrue(mgr.enter_called)
        self.assertEqual(mgr.exit_args, (None, None, None))

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("WITH_EXCEPT_START")
    def with_raises(self, mgr: Any) -> int:
        with mgr:
            raise SetupWithException("foo")
        return 100

    def test_with_calls_enter_and_exit_exc(self) -> None:
        class MyCtxMgr:
            def __init__(self, should_suppress_exc):
                self.exit_args = None
                self.should_suppress_exc = should_suppress_exc

            def __enter__(self):
                return self

            def __exit__(self, typ, val, tb):
                self.exit_args = (typ, val, tb)
                return self.should_suppress_exc

        mgr = MyCtxMgr(should_suppress_exc=False)
        with self.assertRaisesRegex(SetupWithException, "foo"):
            self.with_raises(mgr)
        self.assertEqual(mgr.exit_args[0], SetupWithException)
        self.assertTrue(isinstance(mgr.exit_args[1], SetupWithException))
        self.assertNotEqual(mgr.exit_args[2], None)

        mgr = MyCtxMgr(should_suppress_exc=True)
        self.assertEqual(self.with_raises(mgr), 100)


class ListToTupleTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def it_to_tup(self, it: Iterable[object]) -> tuple[object, ...]:
        return (*it,)

    def test_list_to_tuple_returns_tuple(self) -> None:
        new_tup = self.it_to_tup([1, 2, 3, 4])
        self.assertEqual(type(new_tup), tuple)
        self.assertEqual(new_tup, (1, 2, 3, 4))


class CompareTests(unittest.TestCase):
    class Incomparable:
        def __lt__(self, other):
            raise ExampleException("no lt")

    class NonIterable:
        def __iter__(self):
            raise ExampleException("no iter")

    class NonIndexable:
        def __getitem__(self, idx):
            raise ExampleException("no getitem")

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("COMPARE_OP")
    def compare_op(self, left: Any, right: Any) -> bool:
        return left < right

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("CONTAINS_OP")
    def compare_in(self, left: object, right: Any) -> bool:
        return left in right

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("CONTAINS_OP")
    def compare_not_in(self, left: object, right: Any) -> bool:
        return left not in right

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("IS_OP")
    def compare_is(self, left: object, right: object) -> bool:
        return left is right

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("IS_OP")
    def compare_is_not(self, left: object, right: object) -> bool:
        return left is not right

    def test_compare_op(self) -> None:
        self.assertTrue(self.compare_op(3, 4))
        self.assertFalse(self.compare_op(3, 3))
        with self.assertRaisesRegex(ExampleException, "no lt"):
            self.compare_op(self.Incomparable(), 123)

    def test_contains_op(self) -> None:
        self.assertTrue(self.compare_in(3, [1, 2, 3]))
        self.assertFalse(self.compare_in(4, [1, 2, 3]))
        with self.assertRaisesRegex(ExampleException, "no iter"):
            self.compare_in(123, self.NonIterable())
        with self.assertRaisesRegex(ExampleException, "no getitem"):
            self.compare_in(123, self.NonIndexable())
        self.assertTrue(self.compare_not_in(4, [1, 2, 3]))
        self.assertFalse(self.compare_not_in(3, [1, 2, 3]))
        with self.assertRaisesRegex(ExampleException, "no iter"):
            self.compare_not_in(123, self.NonIterable())
        with self.assertRaisesRegex(ExampleException, "no getitem"):
            self.compare_not_in(123, self.NonIndexable())

    def test_is_op(self) -> None:
        obj = object()
        self.assertTrue(self.compare_is(obj, obj))
        self.assertFalse(self.compare_is(obj, 1))
        self.assertTrue(self.compare_is_not(obj, 1))
        self.assertFalse(self.compare_is_not(obj, obj))


class MatchTests(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("MATCH_SEQUENCE")
    def match_sequence(self, s: tuple) -> bool:
        match s:
            case (*b, 8, 9, 4, 5):  # noqa: F841
                return True
            case _:
                return False

    def test_match_sequence(self) -> None:
        self.assertTrue(self.match_sequence((1, 2, 3, 7, 8, 9, 4, 5)))
        self.assertFalse(self.match_sequence((1, 2, 3, 4, 5, 6, 7, 8)))

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("MATCH_KEYS", "MATCH_MAPPING")
    def match_keys(self, m: dict) -> bool:
        match m:
            case {"id": 1}:
                return True
            case _:
                return False

    def test_match_keys(self) -> None:
        self.assertTrue(self.match_keys({"id": 1}))
        self.assertFalse(self.match_keys({"id": 2}))

    class A:
        __match_args__ = "id"

        def __init__(self, id):
            self.id = id

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("MATCH_CLASS")
    def match_class(self, a: A) -> bool:
        match a:
            case self.A(id=2):
                return True
            case _:
                return False

    def test_match_class(self) -> None:
        self.assertTrue(self.match_class(self.A(2)))
        self.assertFalse(self.match_class(self.A(3)))

    class Point:
        __match_args__ = 123

        def __init__(self, x, y):
            self.x = x
            self.y = y

    @cinder_support.failUnlessJITCompiled
    @failUnlessHasOpcodes("MATCH_CLASS")
    def match_class_exc(self):
        x, y = 5, 5
        point = self.Point(x, y)
        # will raise because Point.__match_args__ is not a tuple
        match point:
            case self.Point(x, y):
                pass

    def test_match_class_exc(self) -> None:
        with self.assertRaises(TypeError):
            self.match_class_exc()


class CopyDictWithoutKeysTest(unittest.TestCase):
    @cinder_support.failUnlessJITCompiled
    def match_rest(self, obj: object) -> dict[object, object] | None:
        match obj:
            case {**rest}:
                return rest

    def test_rest_with_empty_dict_returns_empty_dict(self) -> None:
        obj = {}
        result = self.match_rest(obj)
        self.assertIs(type(result), dict)
        self.assertEqual(result, {})
        self.assertIsNot(result, obj)

    def test_rest_with_nonempty_dict_returns_dict_copy(self) -> None:
        obj = {"x": 1}
        result = self.match_rest(obj)
        self.assertIs(type(result), dict)
        self.assertEqual(result, {"x": 1})
        self.assertIsNot(result, obj)

    @cinder_support.failUnlessJITCompiled
    def match_keys_and_rest(self, obj):
        match obj:
            case {"x": 1, **rest}:
                return rest

    def test_keys_and_rest_with_empty_dict_does_not_match(self) -> None:
        result = self.match_keys_and_rest({})
        self.assertIs(result, None)

    def test_keys_and_rest_with_matching_dict_returns_rest(self) -> None:
        obj = {"x": 1, "y": 2}
        result = self.match_keys_and_rest(obj)
        self.assertIs(type(result), dict)
        self.assertEqual(result, {"y": 2})

    def test_with_mappingproxy_returns_dict(self) -> None:
        class C:
            x = 1
            y = 2

        obj = C.__dict__
        self.assertEqual(obj.__class__.__name__, "mappingproxy")
        result = self.match_keys_and_rest(obj)
        self.assertIs(type(result), dict)
        self.assertEqual(result["y"], 2)

    def test_with_abstract_mapping(self) -> None:
        import collections.abc

        class C(collections.abc.Mapping):
            def __iter__(self):
                return iter(("x", "y"))

            def __len__(self):
                return 2

            def __getitem__(self, key):
                if key == "x":
                    return 1
                if key == "y":
                    return 2
                raise RuntimeError("getitem", key)

        obj = C()
        result = self.match_keys_and_rest(obj)
        self.assertIs(type(result), dict)
        self.assertEqual(result, {"y": 2})

    def test_raising_exception_propagates(self) -> None:
        import collections.abc

        class C(collections.abc.Mapping):
            def __iter__(self):
                return iter(("x", "y"))

            def __len__(self):
                return 2

            def __getitem__(self, key):
                raise RuntimeError(f"__getitem__ called with {key}")

        obj = C()
        with self.assertRaisesRegex(RuntimeError, "__getitem__ called with x"):
            self.match_keys_and_rest(obj)


def globals_getter() -> dict[str, Any]:
    return globals()


class GetGlobalsTests(unittest.TestCase):
    def test_get_globals(self) -> None:
        new_globals = dict(globals())
        func = with_globals(new_globals)(globals_getter)
        force_compile(func)
        self.assertIs(func(), new_globals)


class LoadMethodEliminationTests(unittest.TestCase):
    def lme_test_func(self, flag: bool = False) -> str:
        return "{}{}".format(
            1,
            "" if not flag else " flag",
        )

    def test_multiple_call_method_same_load_method(self) -> None:
        self.assertEqual(self.lme_test_func(), "1")
        self.assertEqual(self.lme_test_func(True), "1 flag")
        if compiles_after_one_call():
            self.assertTrue(
                is_jit_compiled_after_call(LoadMethodEliminationTests.lme_test_func)
            )


class HIROpcodeCountTests(unittest.TestCase):
    def test_hir_opcode_count(self) -> None:
        def f1():
            return 5

        def func():
            return f1() + f1()

        force_compile(func)
        self.assertEqual(func(), 10)

        ops = cinderx.jit.get_function_hir_opcode_counts(func)
        self.assertIsNotNone(ops)
        self.assertEqual(ops.get("Return"), 1)
        self.assertEqual(ops.get("BinaryOp"), 1)
        decref = ops.get("Decref")
        assert isinstance(decref, int)
        self.assertGreaterEqual(decref, 2)


class ForceUncompileTests(unittest.TestCase):
    def test_basic(self) -> None:
        def f(x: int) -> int:
            return x + 1

        self.assertFalse(is_jit_compiled(f))

        self.assertTrue(force_compile(f))
        self.assertTrue(is_jit_compiled(f))

        self.assertTrue(force_uncompile(f))
        self.assertFalse(is_jit_compiled(f))

    def test_wrapped(self) -> None:
        class C:
            def f(self) -> int:
                return 1

            @classmethod
            def g(cls) -> int:
                return 2

            @staticmethod
            def h() -> int:
                return 3

        g = C.__dict__["g"].__func__
        for wrapper, func in (
            (C().f, C.f),
            (C.g, g),
            (C.__dict__["g"], g),
            (C.__dict__["h"], C.h),
        ):
            with self.subTest(wrapper=wrapper):
                self.assertTrue(force_compile(wrapper))
                self.assertTrue(is_jit_compiled(func))
                self.assertTrue(is_jit_compiled(wrapper))

                self.assertTrue(force_uncompile(wrapper))
                self.assertFalse(is_jit_compiled(func))
                self.assertFalse(is_jit_compiled(wrapper))

    @skip_if_prefork(
        "Prefork builds immortalize compiled functions and their references"
    )
    @passIf(
        not cinderx.jit.is_hir_inliner_enabled(),
        "requires the HIR inliner",
    )
    def test_retained_compile_keeps_runtime_references(self) -> None:
        _, callee, caller = make_runtime_reference_functions()
        self.assertTrue(force_compile(caller))
        self.assertEqual(cinderx.jit.get_num_inlined_functions(caller), 1)
        compiled = cinderx.jit.get_compiled_function(caller)
        self.assertIsNotNone(compiled)
        callee_refs = sys.getrefcount(callee)

        self.assertTrue(force_uncompile(caller))
        self.assertEqual(sys.getrefcount(callee), callee_refs)

        del compiled
        # Freeing the compiled data is deferred until the next full collection.
        gc.collect()
        self.assertEqual(sys.getrefcount(callee), callee_refs - 1)

    @skip_if_prefork(
        "Prefork builds immortalize compiled functions and their references"
    )
    @passIf(
        not cinderx.jit.is_hir_inliner_enabled(),
        "requires the HIR inliner",
    )
    def test_retired_runtime_references_do_not_leak_cycles(self) -> None:
        namespace, callee, caller = make_runtime_reference_functions()
        self.assertTrue(force_compile(caller))
        self.assertEqual(cinderx.jit.get_num_inlined_functions(caller), 1)
        compiled = cinderx.jit.get_compiled_function(caller)
        self.assertIsNotNone(compiled)
        callee.compiled = compiled
        callee_ref = weakref.ref(callee)

        self.assertTrue(force_uncompile(caller))
        namespace.clear()
        del callee, caller, compiled
        gc.collect()

        self.assertIsNone(callee_ref())


class LazyCompileTests(unittest.TestCase):
    def test_basic(self) -> None:
        def foo(a, b):
            return a + b

        self.assertFalse(is_jit_compiled(foo))
        self.assertTrue(cinderx.jit.lazy_compile(foo))
        foo(1, 2)
        self.assertTrue(is_jit_compiled(foo))


class JITSuppressTests(unittest.TestCase):
    def test_basic(self) -> None:
        def f(x: int) -> int:
            return x + 1

        self.assertFalse(is_jit_compiled(f))

        jit_suppress(f)
        f(1)

        with self.assertRaisesRegex(RuntimeError, "CANNOT_SPECIALIZE"):
            force_compile(f)

        self.assertFalse(is_jit_compiled(f))

        jit_unsuppress(f)
        force_compile(f)
        self.assertTrue(is_jit_compiled(f))

    def assertSuppressed(self, func: Callable[..., object], suppressed: bool) -> None:
        self.assertEqual(bool(func.__code__.co_flags & CO_SUPPRESS_JIT), suppressed)

    def test_bound_method(self) -> None:
        class C:
            def f(self) -> int:
                return 1

        m = C().f
        self.assertIs(jit_suppress(m), m)
        self.assertSuppressed(C.f, True)

        with self.assertRaisesRegex(RuntimeError, "CANNOT_SPECIALIZE"):
            force_compile(C.f)

        jit_unsuppress(m)
        self.assertSuppressed(C.f, False)

    def test_classmethod(self) -> None:
        class C:
            @jit_suppress
            @classmethod
            def f(cls) -> int:
                return 1

        self.assertIsInstance(C.__dict__["f"], classmethod)
        self.assertEqual(C.f(), 1)
        self.assertSuppressed(C.f, True)

        # A classmethod looked up on the class is a method bound to the class.
        jit_unsuppress(C.f)
        self.assertSuppressed(C.f, False)

    def test_staticmethod(self) -> None:
        class C:
            @jit_suppress
            @staticmethod
            def f() -> int:
                return 1

        self.assertIsInstance(C.__dict__["f"], staticmethod)
        self.assertEqual(C.f(), 1)
        self.assertSuppressed(C.f, True)

        jit_unsuppress(C.__dict__["f"])
        self.assertSuppressed(C.f, False)

    def test_wrapped_non_function(self) -> None:
        with self.assertRaisesRegex(TypeError, "received 'builtin_function"):
            jit_suppress(classmethod(len))
        # Holds NULL or None depending on the Python version.
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            jit_suppress(classmethod.__new__(classmethod))


class WrappedCallableTests(unittest.TestCase):
    def make_cases(self) -> list[tuple[Any, Callable[..., int], Callable[[], int]]]:
        """Return (wrapper, wrapped function, zero-arg call) triples."""

        class C:
            def f(self) -> int:
                return 1

            @classmethod
            def g(cls) -> int:
                return 2

            @staticmethod
            def h() -> int:
                return 3

        g = C.__dict__["g"].__func__
        return [
            (C().f, C.f, lambda: C().f()),
            (C.g, g, C.g),
            (C.__dict__["g"], g, C.g),
            (C.__dict__["h"], C.h, C.h),
        ]

    def test_query_compiled(self) -> None:
        queries = (
            cinderx.jit.count_interpreted_bytecodes,
            cinderx.jit.count_interpreted_calls,
            cinderx.jit.get_compiled_size,
            cinderx.jit.get_compiled_spill_stack_size,
            cinderx.jit.get_compiled_stack_size,
        )
        for wrapper, func, _ in self.make_cases():
            with self.subTest(wrapper=wrapper):
                self.assertTrue(force_compile(func))
                try:
                    self.assertGreater(cinderx.jit.get_compiled_size(wrapper), 0)
                    self.assertIs(
                        cinderx.jit.get_compiled_function(wrapper),
                        cinderx.jit.get_compiled_function(func),
                    )
                    for query in queries:
                        self.assertEqual(query(wrapper), query(func), query.__name__)
                finally:
                    force_uncompile(func)
                self.assertIsNone(cinderx.jit.get_compiled_function(wrapper))

    def test_lazy_compile(self) -> None:
        for wrapper, func, call in self.make_cases():
            with self.subTest(wrapper=wrapper):
                self.assertTrue(cinderx.jit.lazy_compile(wrapper))
                self.assertFalse(is_jit_compiled(func))
                call()
                self.assertTrue(is_jit_compiled(func))
                force_uncompile(func)

    def test_rejects_wrapped_non_function(self) -> None:
        class ClassMethodSubclass(classmethod):
            pass

        def f() -> None:
            pass

        apis = (
            cinderx.jit.count_interpreted_bytecodes,
            cinderx.jit.count_interpreted_calls,
            cinderx.jit.get_compiled_function,
            cinderx.jit.get_compiled_size,
            cinderx.jit.get_compiled_spill_stack_size,
            cinderx.jit.get_compiled_stack_size,
            cinderx.jit.lazy_compile,
            force_compile,
            force_uncompile,
            is_jit_compiled,
            jit_suppress,
            jit_unsuppress,
        )
        bad_args: tuple[tuple[Any, str], ...] = (
            (types.MethodType(len, object()), "builtin_function_or_method"),
            # Only one layer of wrapping is removed.
            (classmethod(staticmethod(f)), "staticmethod"),
            # Subclasses are not unwrapped.
            # pyrefly: ignore [bad-argument-type]
            (ClassMethodSubclass(f), "ClassMethodSubclass"),
        )
        for api in apis:
            for arg, type_name in bad_args:
                with self.subTest(api=api.__name__, arg=type(arg).__name__):
                    with self.assertRaisesRegex(
                        TypeError,
                        f"^{api.__name__} expected a Python callable, "
                        f"received '{type_name}' object$",
                    ):
                        api(arg)

        self.assertFalse(f.__code__.co_flags & CO_SUPPRESS_JIT)
        self.assertFalse(is_jit_compiled(f))


class BadArgumentTests(unittest.TestCase):
    def test_compile_after_n_calls(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            compile_after_n_calls(None)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            compile_after_n_calls(is_jit_compiled)
        with self.assertRaises(ValueError):
            compile_after_n_calls(-1)
        with self.assertRaises(ValueError):
            compile_after_n_calls(10_000_000_000)

    def test_compile_after_n_bytecodes(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            compile_after_n_bytecodes(None)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            compile_after_n_bytecodes(is_jit_compiled)
        with self.assertRaises(ValueError):
            compile_after_n_bytecodes(-1)
        with self.assertRaises(ValueError):
            compile_after_n_bytecodes(10_000_000_000)

    def test_is_compiled(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            is_jit_compiled(None)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            is_jit_compiled(5)
        with self.assertRaises(TypeError):
            is_jit_compiled(is_jit_compiled)

    def test_force_compile(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            force_compile(None)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            force_compile(5)
        with self.assertRaises(TypeError):
            force_compile(is_jit_compiled)

    def test_force_uncompile(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            force_uncompile(None)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            force_uncompile(5)
        with self.assertRaises(TypeError):
            force_uncompile(is_jit_compiled)

    def test_lazy_compile(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            cinderx.jit.lazy_compile(None)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            cinderx.jit.lazy_compile(5)
        with self.assertRaises(TypeError):
            cinderx.jit.lazy_compile(is_jit_compiled)

    def test_jit_suppress(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            jit_suppress(None)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            jit_suppress(5)
        with self.assertRaises(TypeError):
            jit_suppress(is_jit_compiled)

    def test_jit_unsuppress(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            jit_unsuppress(None)
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            jit_unsuppress(5)
        with self.assertRaises(TypeError):
            jit_unsuppress(is_jit_compiled)

    @skip_if_prefork(
        "Prefork builds immortalize compiled functions, so the function never deopts"
    )
    def test_compiled_code_ref(self) -> None:
        self.assertEqual(compiled_code_func.__dict__, {})
        cinder_support.failUnlessJITCompiled(compiled_code_func)
        # The compiled code is held as a logical reference, so compiling must not
        # give the function a __dict__ or publish anything user-visible in it.
        self.assertEqual(compiled_code_func.__dict__, {})
        self.assertIsNotNone(cinderx.jit.get_compiled_function(compiled_code_func))
        self.assertTrue(cinderx.jit.is_jit_compiled(compiled_code_func))
        # Dropping the compiled code deopts the function.
        cinderx.jit.force_uncompile(compiled_code_func)
        self.assertFalse(cinderx.jit.is_jit_compiled(compiled_code_func))
        self.assertIsNone(cinderx.jit.get_compiled_function(compiled_code_func))

    @skip_if_prefork(
        "Prefork builds immortalize compiled functions, so the function never deopts"
    )
    def test_nested_compiled_code_ref(self) -> None:
        # CompiledCode should be re-used for nested functions, even if the outer
        # function is never compiled.  Nothing is published in either function's
        # __dict__ to make that happen.
        nested1 = compiled_code_func_with_nested()
        cinder_support.failUnlessJITCompiled(nested1)
        self.assertEqual(compiled_code_func_with_nested.__dict__, {})
        self.assertEqual(nested1.__dict__, {})
        code1 = id(cinderx.jit.get_compiled_function(nested1))
        del nested1
        nested2 = compiled_code_func_with_nested()
        cinder_support.failUnlessJITCompiled(nested2)

        self.assertEqual(code1, id(cinderx.jit.get_compiled_function(nested2)))

    def test_nested_compiled_code_globals_mismatch(self) -> None:
        globals1 = {"NESTED_GLOBAL": 1}
        factory1 = with_globals(globals1)(compiled_code_func_with_nested_global)
        force_compile(factory1)
        nested1 = factory1()
        force_compile(nested1)
        self.assertEqual(nested1(), 1)

        globals2 = {"NESTED_GLOBAL": 2}
        factory2 = with_globals(globals2)(compiled_code_func_with_nested_global)
        force_compile(factory2)
        nested2 = factory2()
        self.assertEqual(nested2(), 2)

    def test_nested_compiled_code_builtins_mismatch(self) -> None:
        globals_dict = {"__builtins__": {"len": lambda _: 1}}
        factory1 = with_globals(globals_dict)(compiled_code_func_with_nested_builtin)
        force_compile(factory1)
        nested1 = factory1()
        force_compile(nested1)
        self.assertEqual(nested1(), 1)

        globals_dict["__builtins__"] = {"len": lambda _: 2}
        factory2 = with_globals(globals_dict)(compiled_code_func_with_nested_builtin)
        force_compile(factory2)
        nested2 = factory2()
        self.assertEqual(nested2(), 2)

    @skip_if_prefork(
        "Prefork builds immortalize compiled functions, so the function never deopts"
    )
    def test_nested_compiled_code_ref_outer_destroyed(self) -> None:
        d = {}
        exec(
            textwrap.dedent(
                """
def compiled_code_func_with_nested():
    def nested():
        return 42

    return nested
"""
            ),
            d,
            d,
        )

        # If outer function is destroyed functions essentially become their own
        # isolated units as no more nested functions can be created
        nested = d["compiled_code_func_with_nested"]()
        del d
        cinder_support.failUnlessJITCompiled(nested)
        self.assertIsNotNone(cinderx.jit.get_compiled_function(nested))

    @skip_if_prefork(
        "Prefork builds immortalize compiled functions, so there is no "
        "CompiledFunction to look up"
    )
    def test_compiled_func_leaves_dict_clean_for_pickle_and_copy(self) -> None:
        # Per-process machine code must not leak into a JIT'd function's __dict__,
        # where it would be serialized along with the function.  The JIT holds the
        # CompiledFunction as a logical reference instead, so the dict stays empty
        # and pickling/copying the function needs no special handling.
        def local_func(x: int) -> int:
            return x + 1

        force_compile(local_func)
        self.assertTrue(cinderx.jit.is_jit_compiled(local_func))
        self.assertEqual(local_func.__dict__, {})

        compiled = cinderx.jit.get_compiled_function(local_func)
        self.assertEqual(type(compiled).__name__, "CompiledFunction")

        # The CompiledFunction is still reachable through the debug accessor, and
        # still reduces to a None placeholder so it can never block a pickle.
        reconstructor, args = compiled.__reduce__()
        self.assertEqual(args, ())
        self.assertIsNone(cast(Any, reconstructor)())
        self.assertIs(
            getattr(
                sys.modules[reconstructor.__module__],
                cast(Any, reconstructor).__qualname__,
            ),
            reconstructor,
        )
        self.assertIsNone(copy.deepcopy(compiled))


# `_compile` is picked for having a lengthy compile time, which is also what
# puts it near the JIT's own size limits: free-threaded aarch64 emits enough
# extra pointer-tagging work to push its LIR past the default
# jit-max-lir-blocks of 5000.  The limit is only settable at startup, so the
# check runs in a fresh interpreter with the limit raised rather than being
# skipped on the configurations that trip it.
_MAX_LIR_BLOCKS_LIMIT = "jit-max-lir-blocks=100000"

_COMPILE_TIME = """
import warnings

import cinderx.jit

with warnings.catch_warnings():
    # sre_compile is deprecated.
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    try:
        from sre_compile import _compile
    except ImportError:
        # sre_compile was removed in 3.15, re._compiler is the same func as it
        # was before.
        from re._compiler import _compile

cinderx.jit.force_compile(_compile)

# These only hold if the function takes more than 1ms to compile.  Use the
# output from PYTHONJITDEBUG=1 to see if that is the case.
assert cinderx.jit.get_compilation_time() > 0, "no compilation time reported"
assert (
    cinderx.jit.get_function_compilation_time(_compile) > 0
), "no per-function compilation time reported"
print("COMPILE_TIME_OK")
"""


class CompileTimeTests(unittest.TestCase):
    """
    Test the Cinder APIs that report time spent compiling.
    """

    def test_compile_time(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-X", _MAX_LIR_BLOCKS_LIMIT, "-c", _COMPILE_TIME],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding=ENCODING,
            env=subprocess_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"child failed\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}",
        )
        self.assertIn("COMPILE_TIME_OK", proc.stdout)


# Profile-driven recompilation gives the property load an exact receiver type,
# so Simplify turns it into a direct call of the property's getter. The getter
# is a callable instance: the interpreter does not specialize those, and the
# HIR inliner does not inline them.
_PROPERTY_REINIT = """
import cinderx.jit


class Getter:
    def __call__(self, obj):
        return 42


class C:
    prop = property(Getter())


def get_prop(o):
    return o.prop


c = C()
for _ in range(3):
    for _ in range(1000):
        get_prop(c)
    cinderx.jit.wait_for_background_compiles()
assert cinderx.jit.is_jit_compiled(get_prop)
opcodes = cinderx.jit.get_function_hir_opcode_counts(get_prop)
assert "LoadAttr" not in opcodes, opcodes
assert get_prop(c) == 42

# property.__init__ replaces the getter in place without modifying the type,
# and frees the Getter instance, which nothing else references.
C.__dict__["prop"].__init__(lambda self: 43)
assert get_prop(c) == 43, get_prop(c)
C.__dict__["prop"].__init__(None)
try:
    get_prop(c)
except AttributeError:
    pass
else:
    raise AssertionError("expected AttributeError")
print("PROPERTY_REINIT_OK")
"""


class PropertyReinitTests(unittest.TestCase):
    @skip_if_prefork("No profile-driven recompilation in prefork builds")
    @skip_if_ft("No profile-driven recompilation in free-threaded builds")
    def test_property_reinit_calls_new_getter(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-X",
                "cinderx-jit-all",
                "-X",
                "cinderx-jit-recompile-threshold=100",
                "-c",
                _PROPERTY_REINIT,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding=ENCODING,
            env=subprocess_env(),
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"child failed\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}",
        )
        self.assertIn("PROPERTY_REINIT_OK", proc.stdout)


def _call_freeze_type(cls: type[object]) -> object:
    return freeze_type(cls)


def _drop_cinderx_module_refs() -> None:
    # Leave the compiled code of _call_freeze_type holding the last reference to
    # _cinderx, so that destroying it at shutdown frees the module and runs
    # jit::finalize().
    mod = sys.modules["_cinderx"]
    builtins = [o for o in gc.get_referrers(mod) if getattr(o, "__self__", None) is mod]
    for obj in [mod, *builtins]:
        for d in gc.get_referrers(obj):
            if isinstance(d, dict):
                for k in [k for k, v in d.items() if v is obj]:
                    del d[k]


class ModuleOwnershipTests(unittest.TestCase):
    @jit_suppress
    @skip_unless_jit("Needs foreground compilation")
    @passIf(sys.version_info < (3, 14), "Requires deferred annotations")
    @run_in_fresh_process
    def test_force_compile_keeps_module_alive_during_preload(self) -> None:
        self._check_module_alive_during_preload(vectorcall=False)

    @jit_suppress
    @skip_unless_jit("Needs foreground compilation")
    @passIf(sys.version_info < (3, 14), "Requires deferred annotations")
    @run_in_fresh_process
    def test_forced_vectorcall_keeps_module_alive_during_preload(self) -> None:
        self._check_module_alive_during_preload(vectorcall=True)

    @jit_suppress
    def _check_module_alive_during_preload(self, *, vectorcall: bool) -> None:
        cinderx.jit.background_compile(False)
        cinderx.jit.enable_emit_type_annotation_guards()
        native_ref = weakref.ref(sys.modules["_cinderx"])
        annotation_calls = []

        @jit_suppress
        def annotation() -> type:
            _drop_cinderx_module_refs()
            gc.collect()
            self.assertNotIn("_cinderx", sys.modules)
            native = native_ref()
            self.assertIsNotNone(native)
            # Keep teardown at interpreter shutdown after checking the caller's
            # reference across re-entrant preloading.
            sys.modules["_cinderx"] = native
            annotation_calls.append(True)
            return int

        # pyrefly: ignore [invalid-annotation]
        def func(x: annotation()) -> int:
            return x + 1

        if vectorcall:
            self.assertTrue(cinderx.jit.lazy_compile(func))
            self.assertEqual(func(41), 42)
        else:
            self.assertTrue(cinderx.jit.force_compile(func))
            self.assertEqual(func(41), 42)
        self.assertEqual(annotation_calls, [True])

    def test_public_modules_share_native_extension(self) -> None:
        native = sys.modules["_cinderx"]
        self.assertIs(getattr(cinderx.freeze_type, "__self__", None), native)
        self.assertIs(getattr(cinderx.jit.force_compile, "__self__", None), native)

    def test_api_receivers_and_public_metadata(self) -> None:
        native = sys.modules["_cinderx"]
        for name, fn in vars(cinderx.jit).items():
            # warn is a standard-library helper imported by the Python layer.
            if name == "warn" or not isinstance(fn, types.BuiltinFunctionType):
                continue
            with self.subTest(name=name):
                self.assertEqual(fn.__module__, "_cinderx")
                self.assertEqual(fn.__name__, name)
                self.assertIs(fn.__self__, native)
                # @lint-ignore PYTHONPICKLEISBAD: Trusted builtin serialized in this test.
                self.assertIs(pickle.loads(pickle.dumps(fn)), fn)
                self.assertIs(copy.deepcopy(fn), fn)
                self.assertIs(getattr(native, name), fn)
        callback = native.after_fork_child
        self.assertIsNone(callback.__self__)
        self.assertEqual(callback.__module__, "_cinderx")
        # @lint-ignore PYTHONPICKLEISBAD: Trusted builtin serialized in this test.
        self.assertIs(pickle.loads(pickle.dumps(callback)), callback)


class ShutdownTests(unittest.TestCase):
    @skip_unless_jit("Needs JIT-compiled code")
    @run_in_fresh_process
    def test_last_module_ref_in_compiled_code(self) -> None:
        self.assertTrue(force_compile(_call_freeze_type))
        _call_freeze_type(type("C", (), {}))
        _drop_cinderx_module_refs()

    @skip_unless_jit("Needs JIT-compiled code")
    @run_in_fresh_process
    def test_last_module_ref_in_compiled_code_cleared_by_gc(self) -> None:
        func = globals().pop("_call_freeze_type")
        self.assertTrue(force_compile(func))
        func(type("C", (), {}))
        _drop_cinderx_module_refs()

        # Tuples have no tp_clear, so the collector can only break this cycle by
        # clearing the function, which releases its compiled code from
        # jitFuncClear() rather than the function watcher.
        func.__defaults__ = (func,)

        # Collecting while Python code is still running would trip the JIT_CHECK
        # in module_free() instead.  The shutdown collection ignores this.
        gc.disable()


class SimplifyCompileTimeTests(unittest.TestCase):
    @staticmethod
    def _make_chain(kind: str, n: int) -> Callable[..., int]:
        # Distinct args per check so nothing collapses the N isinstance sites.
        args = ", ".join(f"a{i}" for i in range(n))
        lines = [f"def f(acc, {args}):"]
        for i in range(n):
            cond = f"isinstance(a{i}, str)" if kind == "isinstance" else f"a{i}"
            lines.append(f"    if {cond}:")
            lines.append(f"        acc += {i}")
        lines.append("    return acc")
        ns: dict[str, object] = {}
        exec(compile("\n".join(lines), f"<{kind}_{n}>", "exec"), ns, ns)
        # pyrefly: ignore [bad-return]
        return ns["f"]

    def test_isinstance_if_chain_compiles_in_linear_time(self) -> None:
        """
        Regression test for a quadratic blowup in the HIR Simplify pass: an
        `if isinstance(x, T):` check made the pass recompute whole-function
        liveness, and it ran once per such check, so a function with N of
        them compiled in ~O(N^2).

        Wall-clock thresholds are too fragile here (sanitized/emulated CI hosts
        run much slower), so we compare the compile time of an isinstance-if
        chain against a size-matched `if x:` chain: same CFG, but the baseline
        never triggers the isinstance simplification.  After the fix the two
        scale together (ratio ~2); before it the isinstance chain was ~15-30x
        slower, growing with N.
        """

        n = 128
        isinstance_fn = self._make_chain("isinstance", n)
        baseline_fn = self._make_chain("baseline", n)

        force_compile(isinstance_fn)
        force_compile(baseline_fn)

        isinstance_ms = cinderx.jit.get_function_compilation_time(isinstance_fn)
        baseline_ms = cinderx.jit.get_function_compilation_time(baseline_fn)

        # The baseline must be large enough for the ratio below to be meaningful.
        self.assertGreater(baseline_ms, 0, "baseline compile time too small to measure")
        # Same-size CFGs, so absent the quadratic bug the isinstance chain is
        # within a small constant factor of the baseline (~2x). Guard well below
        # the pre-fix ratio (~30x at this size).
        self.assertLess(
            isinstance_ms,
            6 * baseline_ms,
            f"isinstance-if chain compiled in {isinstance_ms}ms vs {baseline_ms}ms "
            f"for a size-matched baseline "
            f"({isinstance_ms / max(baseline_ms, 1):.1f}x); the Simplify pass may "
            f"have regressed to recomputing liveness per isinstance check.",
        )


class RenamedNestedCompileTests(unittest.TestCase):
    @staticmethod
    def _make_factory() -> Callable[[], Callable[[int], int]]:
        # A nested function big enough that one compile of it is measurable,
        # renamed away from its code object the way functools.update_wrapper
        # does.  Built with exec so every instance shares one code object.
        lines = [
            "def factory():",
            "    def nested(a):",
            *[f"        a = a + {i}" for i in range(200)],
            "        return a",
            "    nested.__qualname__ = 'renamed_nested'",
            "    nested.__module__ = 'renamed_module'",
            "    return nested",
        ]
        ns: dict[str, object] = {}
        exec(compile("\n".join(lines), "<renamed_nested>", "exec"), ns, ns)
        # pyrefly: ignore [bad-return]
        return ns["factory"]

    def test_renamed_nested_function_is_compiled_once(self) -> None:
        """
        The JIT parks a nested function's compile on its code object so the next
        instance reuses it instead of recompiling.  A nested function that has
        been renamed has to get that too: functools.singledispatchmethod builds
        a fresh instance of one on every attribute access and runs
        update_wrapper over it, so without this every access recompiles and the
        process spends all its time in the JIT.
        """
        factory = self._make_factory()

        before = cinderx.jit.get_compilation_time()
        force_compile(factory())
        one_compile_ms = cinderx.jit.get_compilation_time() - before
        self.assertGreater(
            one_compile_ms, 0, "nested function compile time too small to measure"
        )

        # Each of these drops the previous instance, which is what used to take
        # the compile with it.
        before = cinderx.jit.get_compilation_time()
        for _ in range(100):
            force_compile(factory())
        hundred_more_ms = cinderx.jit.get_compilation_time() - before

        # Reusing the compile costs nothing, so those 100 instances should add
        # up to well under a single compile.  The allowance is for compiles of
        # unrelated functions landing in the window, which free-threaded builds
        # can do on the background worker.  Before the fix this was ~70x.
        self.assertLess(
            hundred_more_ms,
            5 * one_compile_ms,
            f"100 further instances of a renamed nested function cost "
            f"{hundred_more_ms}ms, versus {one_compile_ms}ms for one compile; "
            f"the JIT is recompiling it once per instance.",
        )


class LocalsBuiltinTests(unittest.TestCase):
    def test_locals_not_compiled(self) -> None:
        def foo():
            locals()

        self.assertFalse(is_jit_compiled(foo))
        with self.assertRaises(RuntimeError):
            force_compile(foo)
        self.assertFalse(is_jit_compiled(foo))

    def test_zero_arg_vars_not_compiled(self) -> None:
        def foo(a: int) -> dict[str, object]:
            b = a + 1  # noqa: F841
            return vars().copy()

        with self.assertRaises(RuntimeError):
            force_compile(foo)
        self.assertFalse(is_jit_compiled(foo))
        self.assertEqual(foo(1), {"a": 1, "b": 2})

    def test_zero_arg_dir_not_compiled(self) -> None:
        def foo(a: int) -> list[str]:
            b = a + 1  # noqa: F841
            return dir()

        with self.assertRaises(RuntimeError):
            force_compile(foo)
        self.assertFalse(is_jit_compiled(foo))
        self.assertEqual(foo(1), ["a", "b"])

    def test_vars_and_dir_with_argument_compiled(self) -> None:
        class C:
            def __init__(self) -> None:
                self.x = 1

        def foo(obj: C) -> tuple[dict[str, object], bool]:
            return vars(obj), "x" in dir(obj)

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))
        self.assertEqual(foo(C()), ({"x": 1}, True))

    def test_zero_arg_vars_from_compiled_caller(self) -> None:
        def callee(a: int) -> str:
            return "{a}-{b}".format(b=a * 2, **vars())

        def caller(n: int) -> str:
            return callee(n)

        self.assertTrue(force_compile(caller))
        self.assertTrue(is_jit_compiled(caller))
        self.assertEqual(caller(3), "3-6")

    def test_exec_without_locals_compiled(self) -> None:
        def foo(a: int) -> int:
            exec("a += 1")
            return a

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))
        # Matches the interpreter: the write to `a` is lost.
        self.assertEqual(foo(1), 1)

    def test_exec_reads_locals_compiled(self) -> None:
        def foo(a: int) -> int:
            return eval("a + 1", {"a": a})

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))
        self.assertEqual(foo(2), 3)
        self.assertEqual(foo(1), 2)

    def test_exec_matches_interpreter(self) -> None:
        def make() -> Callable[[int], int]:
            def foo(a: int) -> int:
                exec("a += 1")
                return a

            return foo

        interp = make()
        jit = make()
        self.assertTrue(force_compile(jit))
        self.assertTrue(is_jit_compiled(jit))
        for v in (1, 2, 3):
            self.assertEqual(jit(v), interp(v))

    def test_eval_without_locals_compiled(self) -> None:
        def foo(a: int) -> int:
            return eval("a + 1")

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))
        self.assertEqual(foo(1), 2)

    def test_eval_reads_cellvar_compiled(self) -> None:
        def foo(a: int) -> int:
            def inner() -> int:
                return a

            return eval("a + 1")

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))
        self.assertEqual(foo(1), 2)

    def test_eval_reads_freevar_compiled(self) -> None:
        def foo(a: int) -> Callable[[], int]:
            def inner() -> int:
                b = a  # noqa: F841
                return eval("a + 1")

            return inner

        inner = foo(1)
        self.assertTrue(force_compile(inner))
        self.assertTrue(is_jit_compiled(inner))
        self.assertEqual(inner(), 2)

    def test_exec_caught_exception_releases_locals(self) -> None:
        class Obj:
            pass

        def foo(obj: Obj) -> int:
            try:
                exec("raise ValueError")
            except ValueError:
                return 1
            return 0

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))

        def run() -> weakref.ref[Obj]:
            obj = Obj()
            for _ in range(3):
                self.assertEqual(foo(obj), 1)
            return weakref.ref(obj)

        ref = run()
        gc.collect()
        self.assertIsNone(ref())

    def test_exec_uncaught_exception_releases_locals(self) -> None:
        class Obj:
            pass

        def foo(obj: Obj) -> None:
            exec("raise ValueError")

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))

        def run() -> weakref.ref[Obj]:
            obj = Obj()
            for _ in range(3):
                try:
                    foo(obj)
                except ValueError:
                    pass
            return weakref.ref(obj)

        ref = run()
        gc.collect()
        self.assertIsNone(ref())

    def test_exec_does_not_extend_lifetimes(self) -> None:
        class Obj:
            pass

        def foo() -> bool:
            obj = Obj()
            ref = weakref.ref(obj)
            exec("pass")
            del obj
            return ref() is None

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))
        self.assertTrue(foo())

    def test_exec_and_eval_with_globals_and_locals_compiled(self) -> None:
        def foo(a: int) -> int:
            ns = {"a": a}
            exec("b = a + 1", {}, ns)
            return eval("b * 2", {}, ns)

        self.assertTrue(force_compile(foo))
        self.assertTrue(is_jit_compiled(foo))
        self.assertEqual(foo(1), 4)


class GetCompiledFunctionTests(unittest.TestCase):
    def test_returns_compile_for_compiled_function(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))
        try:
            compiled = cinderx.jit.get_compiled_function(foo)
            self.assertIsNotNone(compiled)
            self.assertEqual(type(compiled).__name__, "CompiledFunction")
            # Handing back the same object every time is what makes this usable
            # for observing compile reuse.
            self.assertIs(compiled, cinderx.jit.get_compiled_function(foo))
            self.assertEqual(foo(3, 4), 7)
        finally:
            # The compile is keyed off the code object, which outlives the test,
            # so evict it to keep repeated runs stable.
            force_uncompile(foo)

    def test_returns_none_when_not_compiled(self) -> None:
        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        self.assertIsNotNone(cinderx.jit.get_compiled_function(foo))

        force_uncompile(foo)
        self.assertFalse(is_jit_compiled(foo))
        self.assertIsNone(cinderx.jit.get_compiled_function(foo))

    def test_rejects_non_function(self) -> None:
        with self.assertRaises(TypeError):
            # pyrefly: ignore [bad-argument-type]
            cinderx.jit.get_compiled_function(42)


# pyrefly: ignore [bad-argument-type]
@skip_if_prefork(
    "Prefork builds immortalize compiled functions, so the function never deopts"
)
class CodeChangeDeoptTests(unittest.TestCase):
    """Changing a compiled function's code deopts it.

    Code changes discard the function registration. Legacy builds release its
    owning reference; code-owned builds retain the compile while the old code
    lives.
    """

    @staticmethod
    def _compile_addition() -> tuple[Callable[[int, int], int], Any]:
        """Compile an adding function, returning it and its compile."""

        def foo(a: int, b: int) -> int:
            return a + b

        force_compile(foo)
        compiled = cinderx.jit.get_compiled_function(foo)
        assert compiled is not None
        return foo, compiled

    def test_code_change_hands_the_compile_back(self) -> None:
        # Suppressed so that changing to it deopts and stops there, rather than
        # immediately registering `foo` on a compile for the new code.
        @jit_suppress
        def multiply(a: int, b: int) -> int:
            return a * b

        foo, compiled = self._compile_addition()
        held = sys.getrefcount(compiled)

        foo.__code__ = multiply.__code__
        self.assertFalse(is_jit_compiled(foo))
        self.assertEqual(foo(3, 4), 12)
        expected = held if cinderx.is_code_object_gc_build() else held - 1
        self.assertEqual(sys.getrefcount(compiled), expected)

        # And there is nothing left over to hand back a second time.
        del foo
        gc.collect()
        self.assertEqual(sys.getrefcount(compiled), expected)

    def test_recompiling_after_a_code_change_takes_a_new_compile(self) -> None:
        def multiply(a: int, b: int) -> int:
            return a * b

        foo, compiled = self._compile_addition()
        held = sys.getrefcount(compiled)

        foo.__code__ = multiply.__code__
        force_compile(foo)
        self.assertTrue(is_jit_compiled(foo))
        self.assertEqual(foo(3, 4), 12)

        recompiled = cinderx.jit.get_compiled_function(foo)
        self.assertIsNotNone(recompiled)
        self.assertIsNot(recompiled, compiled)
        expected = held if cinderx.is_code_object_gc_build() else held - 1
        self.assertEqual(sys.getrefcount(compiled), expected)

        force_uncompile(foo)


# pyrefly: ignore [bad-argument-type]
@skip_test_if_oss("xxclassloader")
class StackArgumentAfterDoubleTest(StaticTestBase):
    @skip_if_ft("T250369696: Static Python not yet supported with free-threading")
    def test_stack_argument_with_double_in_register(self) -> None:
        codestr = """
            from __static__ import double, int64

            def f(
                a0: int64, a1: int64, a2: int64, a3: int64, a4: int64, o: object, d: double
            ) -> object:
                return o

            def caller() -> object:
                return f(0, 1, 2, 3, 4, "o", 0.5)
        """
        with self.in_module(codestr) as mod:
            self.assertTrue(force_compile(mod.f))
            # Through the vectorcall entry, then the static entry.
            self.assertEqual(mod.f(0, 1, 2, 3, 4, "o", 0.5), "o")
            self.assertTrue(force_compile(mod.caller))
            self.assertEqual(mod.caller(), "o")


if __name__ == "__main__":
    unittest.main()
