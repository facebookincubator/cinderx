# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

from __static__ import ContextDecorator

import _thread
import asyncio
import gc
import inspect
import sys
import warnings
from unittest.mock import patch

import cinderx.jit

from .common import StaticTestBase


def _jit_retains_raising_receiver() -> bool:
    # On 3.12 with jit-all (every function compiled), the JIT keeps one extra
    # reference to the receiver of a method that raised (T300137953, ledger:
    # 3.12 JIT receiver retention), so a refcount check after such a call fails
    # there for a reason unrelated to the code under test.
    return (
        sys.version_info[:2] == (3, 12)
        and cinderx.jit.is_enabled()
        and cinderx.jit.get_compile_after_n_calls() == 0
    )


class ContextDecoratorTests(StaticTestBase):
    def test_simple(self) -> None:
        codestr = """
            from __static__ import ContextDecorator
            class MyDecorator(ContextDecorator):
                pass

            class C:
                @MyDecorator()
                def f(self):
                    return 42

            def f(c: C):
                return c.f()
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertInBytecode(
                C.f,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            self.assertEqual(C().f(), 42)

            f = mod.f
            self.assertInBytecode(
                f,
                "INVOKE_METHOD",
                ((((mod.__name__, "C"), "f"), 0)),
            )

    def test_simple_async(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            calls = 0
            class MyDecorator(ContextDecorator):
                def __enter__(self) -> MyDecorator:
                    global calls
                    calls += 1
                    return self

            class C:
                @MyDecorator()
                async def f(self):
                    return 42
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertInBytecode(
                C.f,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            a = C().f()
            self.assertEqual(mod.calls, 0)
            try:
                a.send(None)
            except StopIteration as e:
                self.assertEqual(e.args[0], 42)
                self.assertEqual(mod.calls, 1)

    def test_property(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            class MyDecorator(ContextDecorator):
                pass

            class C:
                @property
                @MyDecorator()
                def f(self):
                    return 42
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertInBytecode(
                C.f.fget,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            self.assertEqual(C().f, 42)

    def test_cached_property(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            from cinderx import cached_property

            class MyDecorator(ContextDecorator):
                pass

            X = 42
            class C:
                @cached_property
                @MyDecorator()
                def f(self):
                    global X
                    X += 1
                    return X
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertInBytecode(
                C.f.func,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            c = C()
            self.assertEqual(c.f, 43)
            self.assertEqual(c.f, 43)

    def test_async_cached_property(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            from cinderx import async_cached_property

            class MyDecorator(ContextDecorator):
                pass

            X = 42
            class C:
                @async_cached_property
                @MyDecorator()
                async def f(self):
                    global X
                    X += 1
                    return X
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertInBytecode(
                C.f.func,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            c = C()
            x = c.f.__await__()
            try:
                x.__next__()
            except StopIteration as e:
                self.assertEqual(e.args[0], 43)
            x = c.f.__await__()
            try:
                x.__next__()
            except StopIteration as e:
                self.assertEqual(e.args[0], 43)

    def test_static_method(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            class MyDecorator(ContextDecorator):
                pass

            class C:
                @staticmethod
                @MyDecorator()
                def f():
                    return 42
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertEqual(C().f(), 42)
            self.assertInBytecode(
                C.__dict__["f"].__func__,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            self.assertEqual(C().f(), 42)
            self.assertEqual(C.f(), 42)

    def test_static_method_with_arg(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            class MyDecorator(ContextDecorator):
                pass

            class C:
                @staticmethod
                @MyDecorator()
                def f(x):
                    return x
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertEqual(C().f(42), 42)
            self.assertEqual(C.f(42), 42)
            self.assertInBytecode(
                C.__dict__["f"].__func__,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )

    def test_static_method_compat_with_arg(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            class MyDecorator(ContextDecorator):
                pass

            class C:
                @staticmethod
                @MyDecorator()
                def f(x: C):
                    return 42
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertEqual(C().f(C()), 42)
            self.assertLoadFastInBytecode(C.__dict__["f"].__func__, "x")
            self.assertInBytecode(
                C.__dict__["f"].__func__,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            self.assertEqual(C().f(C()), 42)
            self.assertEqual(C.f(C()), 42)

    def test_class_method(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            from typing import final
            calls = 0
            class MyDecorator(ContextDecorator):
                def __enter__(self) -> MyDecorator:
                    global calls
                    calls += 1
                    return self

            @final
            class C:
                @classmethod
                @MyDecorator()
                def f(cls):
                    return 42

            def f(c: C):
                return c.f()
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertEqual(C().f(), 42)
            self.assertEqual(mod.calls, 1)
            self.assertInBytecode(
                C.__dict__["f"].__func__,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            f = mod.f
            self.assertEqual(f(C()), 42)
            self.assertEqual(mod.calls, 2)

    def test_top_level(self) -> None:
        codestr = """
            from __static__ import ContextDecorator
            class MyDecorator(ContextDecorator):
                pass

            @MyDecorator()
            def f():
                return 42

            def g():
                return f()
        """
        with self.in_module(codestr) as mod:
            f = mod.f
            self.assertInBytecode(
                f,
                "INVOKE_FUNCTION",
                (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 1)),
            )
            self.assertEqual(f(), 42)

            g = mod.g
            self.assertInBytecode(g, "INVOKE_FUNCTION", ((((mod.__name__,), "f"), 0)))

    def test_recreate_cm(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            class MyDecorator(ContextDecorator):
                def _recreate_cm(self) -> MyDecorator:
                    return self

            class C:
                @MyDecorator()
                def f(self):
                    return 42
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertInBytecode(
                C.f,
                "INVOKE_FUNCTION",
                ((((mod.__name__, "MyDecorator"), "_recreate_cm"), 1)),
            )
            self.assertEqual(C().f(), 42)

    def test_recreate_cm_final(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            from typing import final

            @final
            class MyDecorator(ContextDecorator):
                def _recreate_cm(self) -> MyDecorator:
                    return self

            class C:
                @MyDecorator()
                def f(self):
                    return 42
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertInBytecode(
                C.f,
                "INVOKE_FUNCTION",
                ((((mod.__name__, "MyDecorator"), "_recreate_cm"), 1)),
            )
            self.assertEqual(C().f(), 42)

    def test_stacked(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            from typing import Literal
            calls = []
            class MyDecorator1(ContextDecorator):
                def __enter__(self) -> MyDecorator1:
                    calls.append("MyDecorator1.__enter__")
                    return self
                def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> Literal[False]:
                    calls.append("MyDecorator1.__exit__")
                    return False
                def _recreate_cm(self) -> MyDecorator1:
                    return self

            class MyDecorator2(ContextDecorator):
                def __enter__(self) -> MyDecorator2:
                    calls.append("MyDecorator2.__enter__")
                    return self

                def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> Literal[False]:
                    calls.append("MyDecorator2.__exit__")
                    return False

                def _recreate_cm(self) -> MyDecorator2:
                    return self

            class C:
                @MyDecorator1()
                @MyDecorator2()
                def f(self):
                    return 42
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            self.assertEqual(C().f(), 42)
            self.assertInBytecode(
                C.f,
                "INVOKE_FUNCTION",
                ((((mod.__name__, "MyDecorator1"), "_recreate_cm"), 1)),
            )
            self.assertInBytecode(
                C.f,
                "INVOKE_FUNCTION",
                ((((mod.__name__, "MyDecorator2"), "_recreate_cm"), 1)),
            )
            self.assertEqual(
                mod.calls,
                [
                    "MyDecorator1.__enter__",
                    "MyDecorator2.__enter__",
                    "MyDecorator2.__exit__",
                    "MyDecorator1.__exit__",
                ],
            )

    def test_simple_func(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            calls = 0
            class MyDecorator(ContextDecorator):
                def __enter__(self) -> MyDecorator:
                    global calls
                    calls += 1
                    return self

            def wrapper() -> MyDecorator:
                return MyDecorator()

            class C:
                @wrapper()
                def f(self) -> int:
                    return 42

                def x(self) -> int:
                    return self.f()
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            a = C()
            self.assertEqual(a.f(), 42)
            self.assertEqual(mod.calls, 1)
            self.assertInBytecode(
                C.x,
                "INVOKE_METHOD",
                ((((mod.__name__, "C"), "f"), 0)),
            )

    def test_simple_method(self) -> None:
        codestr = """
            from __future__ import annotations
            from __static__ import ContextDecorator
            calls = 0
            class MyDecorator(ContextDecorator):
                def __enter__(self) -> MyDecorator:
                    global calls
                    calls += 1
                    return self

            class WrapperFactory:
                def wrapper(self) -> MyDecorator:
                    return MyDecorator()

            wf: WrapperFactory = WrapperFactory()

            class C:
                @wf.wrapper()
                def f(self) -> int:
                    return 42

                def x(self) -> int:
                    return self.f()
        """
        with self.in_module(codestr) as mod:
            C = mod.C
            a = C()
            self.assertEqual(a.f(), 42)
            self.assertEqual(mod.calls, 1)
            self.assertInBytecode(
                C.x,
                "INVOKE_METHOD",
                ((((mod.__name__, "C"), "f"), 0)),
            )

    def test_cross_module(self) -> None:
        acode = """
            from __future__ import annotations
            from __static__ import ContextDecorator

            def wrapper() -> MyDecorator:
                return MyDecorator()

            class MyDecorator(ContextDecorator):
                def __enter__(self) -> MyDecorator:
                    global calls
                    calls += 1
                    return self
        """
        bcode = """
            from a import wrapper

            class C:
                @wrapper()
                def f(self) -> int:
                    return 42

                def x(self) -> int:
                    return self.f()

        """
        bcomp = self.compiler(a=acode, b=bcode).compile_module("b")
        f = self.find_code(self.find_code(bcomp, "C"), "f")
        self.assertInBytecode(
            f,
            "INVOKE_METHOD",
            (((("__static__", "ExcContextDecorator"), "_recreate_cm"), 0)),
        )

    def test_nonstatic_base(self) -> None:
        class C(ContextDecorator):
            pass

        @C()
        def f() -> int:
            return 42

        self.assertEqual(f(), 42)

    def test_nonstatic_base_async(self) -> None:
        class C(ContextDecorator):
            pass

        @C()
        async def f() -> int:
            return 42

        x = f()
        with self.assertRaises(StopIteration):
            x.send(None)

    def test_nonstatic_async_eager(self) -> None:
        class C(ContextDecorator):
            pass

        @C()
        async def f() -> int:
            return 42

        async def caller() -> int:
            return await f()

        x = caller()
        with self.assertRaises(StopIteration) as si:
            x.send(None)
        self.assertEqual(si.exception.args[0], 42)

    def test_nonstatic_async_eager_exit_raises(self) -> None:
        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                raise ValueError()

        @C()
        async def f() -> int:
            return 42

        async def caller() -> int:
            return await f()

        x = caller()
        with self.assertRaises(ValueError):
            x.send(None)

    def test_nonstatic_base_async_exit(self) -> None:
        exit_called = False

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                nonlocal exit_called
                exit_called = True

        @C()
        async def f() -> int:
            return 42

        x = f()
        with self.assertRaises(StopIteration):  # noqa: B908
            x.send(None)
            self.assertTrue(exit_called)

    def test_nonstatic_base_async_exit_raises(self) -> None:
        exit_called = False

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                nonlocal exit_called
                exit_called = True

        @C()
        async def f() -> None:
            raise ValueError()

        x = f()
        with self.assertRaises(ValueError):
            x.send(None)
        self.assertTrue(exit_called)

    def test_nonstatic_async_steps(self) -> None:
        exit_called = False

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                nonlocal exit_called
                exit_called = True

        loop = asyncio.new_event_loop()
        fut: asyncio.Future = asyncio.Future(loop=loop)

        @C()
        async def f() -> int:
            await fut
            return 42

        x = f()
        with self.assertRaises(StopIteration) as se:  # noqa: B908
            x.send(None)
            fut.set_result(None)
            x.send(None)

        self.assertEqual(se.exception.args[0], 42)
        self.assertTrue(exit_called)
        loop.close()

    def test_nonstatic_raise_and_suppress_async(self) -> None:
        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                return True

        @C()
        async def f() -> None:
            raise Exception()

        async def g() -> None:
            return await f()

        self.assertEqual(asyncio.run(g()), None)

    def test_nonstatic_async_steps_raises(self) -> None:
        exit_called = False

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                nonlocal exit_called
                exit_called = True

        loop = asyncio.new_event_loop()
        fut: asyncio.Future = asyncio.Future(loop=loop)

        @C()
        async def f() -> None:
            await fut
            raise ValueError()

        x = f()
        with self.assertRaises(ValueError):  # noqa: B908
            x.send(None)

            fut.set_result(None)
            x.send(None)
        self.assertTrue(exit_called)
        loop.close()

    def test_nonstatic_base_async_no_await(self) -> None:
        class C(ContextDecorator):
            pass

        @C()
        async def f() -> int:
            return 42

        # Collecting the coroutine without awaiting it triggers a
        # RuntimeWarning.  Capture and ignore it, the point of this test is to
        # test for ref leaks.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="coroutine .* was never awaited",
                category=RuntimeWarning,
            )
            x = f()
            del x
            gc.collect()

    def test_nonstatic_override(self) -> None:
        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                return None

        @C()
        def f() -> int:
            return 42

        self.assertEqual(f(), 42)

    def test_nonstatic_raise(self) -> None:
        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                return False

        @C()
        def f() -> None:
            raise ValueError()

        with self.assertRaises(ValueError):
            f()

    def test_nonstatic_raise_bad_true(self) -> None:
        class B:
            def __bool__(self):
                raise ValueError()

        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                return B()

        @C()
        def f() -> None:
            raise Exception()

        with self.assertRaises(ValueError):
            f()

    def test_nonstatic_raise_on_exit_error(self) -> None:
        class B:
            def __bool__(self):
                raise ValueError()

        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                raise ValueError()

        @C()
        def f() -> None:
            raise Exception()

        with self.assertRaises(ValueError):
            f()

    def test_nonstatic_raise_on_exit_success(self) -> None:
        class B:
            def __bool__(self):
                raise ValueError()

        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                raise ValueError()

        @C()
        def f() -> int:
            return 42

        with self.assertRaises(ValueError):
            f()

    def test_nonstatic_raise_and_suppress(self) -> None:
        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                return True

        @C()
        def f() -> None:
            raise Exception()

        self.assertEqual(f(), None)

    def test_nonstatic_raise_without_python_caller(self) -> None:
        exc_types: list[object] = []
        done = _thread.allocate_lock()
        done.acquire()

        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                exc_types.append(args[0])
                done.release()
                return True

        @C()
        def f() -> None:
            raise ValueError()

        # The new thread calls f from C, with no Python frame on its stack.
        _thread.start_new_thread(f, ())
        self.assertTrue(done.acquire(timeout=60))
        self.assertEqual(exc_types, [ValueError])

    def test_nonstatic_async_raise_without_python_caller(self) -> None:
        exc_types: list[object] = []
        unraisable_types: list[object] = []
        done = _thread.allocate_lock()
        done.acquire()

        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                exc_types.append(args[0])
                return True

        @C()
        async def f() -> None:
            raise ValueError()

        def hook(unraisable: "sys.UnraisableHookArgs") -> None:
            unraisable_types.append(unraisable.exc_type)
            done.release()

        # The new thread resumes the coroutine from C, with no Python frame on
        # its stack; finishing it raises StopIteration in that thread.
        with patch.object(sys, "unraisablehook", hook):
            _thread.start_new_thread(f().send, (None,))
            self.assertTrue(done.acquire(timeout=60))
        self.assertEqual(exc_types, [ValueError])
        self.assertEqual(unraisable_types, [StopIteration])

    def test_nonstatic_suppress_on_throw(self) -> None:
        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                return True

        loop = asyncio.new_event_loop()
        fut: asyncio.Future = asyncio.Future(loop=loop)

        @C()
        async def f() -> None:
            await fut

        x = f()
        x.send(None)
        with self.assertRaises(StopIteration) as e:
            x.throw(Exception())

        # TASK(T223033891): This works on 3.12.8 but breaks on 3.12.10; the
        # latter has args `(None,)` instead.
        if sys.version_info < (3, 12, 10):
            self.assertEqual(e.exception.args, ())
        loop.close()

    def test_nonstatic_suppress_on_throw_no_send(self) -> None:
        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __Xcall__(self, func):
                async def _no_profile_inner(*args, **kwds):
                    with self._recreate_cm():
                        return await func(*args, **kwds)

                return _no_profile_inner

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                return True

        loop = asyncio.new_event_loop()
        fut: asyncio.Future = asyncio.Future(loop=loop)

        @C()
        async def f() -> None:
            await fut

        x = f()
        with self.assertRaises(ValueError) as e:  # noqa: F841
            x.throw(ValueError())

        loop.close()

    def test_nonstatic_recreate(self) -> None:
        class C(ContextDecorator):
            def _recreate_cm(self):
                return C()

            def __enter__(self_):  # noqa: B902
                self.assertNotEqual(a, self_)
                return self_

            # pyrefly: ignore [bad-override]
            def __exit__(self_, *args):  # noqa: B902
                return True

        a = C()

        @a
        def f() -> None:
            raise Exception()

        self.assertEqual(f(), None)

    def test_nonstatic_change_recreate_cm(self) -> None:
        class C(ContextDecorator):
            def _recreate_cm(self):
                return self

            def __enter__(self):
                return self

            # pyrefly: ignore [bad-override]
            def __exit__(self, *args):
                return True

        @C()
        def f() -> None:
            raise Exception()

        self.assertEqual(f(), None)

        def raises(self: C) -> None:
            raise ValueError()

        C._recreate_cm = raises
        self.assertRaises(ValueError, f)

    def test_nonstatic_wraps(self) -> None:
        class C(ContextDecorator):
            pass

        @C()
        def f() -> None:
            raise Exception()

        self.assertEqual(f.__name__, "f")

    def test_nonstatic_custom_attr(self) -> None:
        class C(ContextDecorator):
            pass

        @C()
        def f() -> None:
            raise Exception()

        f.foo = 42
        self.assertEqual(f.foo, 42)

    def test_nonstatic_dict_copy(self) -> None:
        class C(ContextDecorator):
            pass

        def dec(f):
            f.bar = "abc"
            return f

        @C()
        @dec
        def f() -> None:
            raise Exception()

        f.foo = 42
        self.assertEqual(f.foo, 42)
        self.assertEqual(f.bar, "abc")

    def test_nonstatic_coroutine(self) -> None:
        class C(ContextDecorator):
            pass

        @C()
        async def f() -> None:
            pass

        self.assertTrue(inspect.iscoroutinefunction(f))

    def test_nonstatic_signature(self) -> None:
        class C(ContextDecorator):
            pass

        @C()
        def f(x: object) -> None:
            pass

        def other(x: object) -> None:
            pass

        self.assertEqual(inspect.signature(f), inspect.signature(other))

    def test_nonstatic_async_enter_deferred(self) -> None:
        enter_called = False

        class C(ContextDecorator):
            def __enter__(self):
                nonlocal enter_called
                enter_called = True

        @C()
        async def f() -> None:
            pass

        # __enter__ is not called immediately.
        x = f()
        self.assertFalse(enter_called)

        # Driving `x` directly will call it.
        with self.assertRaises(StopIteration):
            x.send(None)
        self.assertTrue(enter_called)

    def test_nonstatic_async_return_tuple_on_throw(self) -> None:
        class C(ContextDecorator):
            pass

        loop = asyncio.new_event_loop()
        try:
            fut: asyncio.Future = asyncio.Future(loop=loop)

            @C()
            async def f() -> tuple[int, int, int] | None:
                try:
                    await fut
                except ValueError:
                    return (1, 2, 3)

            x = f()
            x.send(None)
            with self.assertRaises(StopIteration) as e:
                x.throw(ValueError())

            self.assertEqual(e.exception.args, ((1, 2, 3),))
        finally:
            loop.close()

    def test_repeated_import_with_contextdecorator(self) -> None:
        codestr = """
            from __static__ import ContextDecorator

            class C:
                @ContextDecorator()
                def meth(self):
                    pass
        """
        compiler = self.get_strict_compiler()

        compiler.load_compiled_module_from_source(
            self.clean_code(codestr), "mod.py", "mod", 1
        )
        compiler.load_compiled_module_from_source(
            self.clean_code(codestr), "mod.py", "mod", 1
        )

    def test_may_suppress_makes_ret_type_optional(self) -> None:
        codestr = """
            from __static__ import ExcContextDecorator
            class MyDecorator(ExcContextDecorator):
                pass

            class C:
                @MyDecorator()
                def f(self) -> int:
                    return 42

            def f(c: C):
                reveal_type(c.f())
        """
        self.revealed_type(codestr, "Optional[int]")

    def test_default_does_not_make_ret_type_optional(self) -> None:
        codestr = """
            from __static__ import ContextDecorator
            class MyDecorator(ContextDecorator):
                pass

            class C:
                @MyDecorator()
                def f(self) -> int:
                    return 42

            def f(c: C):
                reveal_type(c.f())
        """
        self.revealed_type(codestr, "int")

    def test_cannot_wrongly_override_exit_return_type(self) -> None:
        codestr = """
            from __static__ import ContextDecorator

            class MyDecorator(ContextDecorator):
                def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> bool:
                    return False
        """
        self.type_error(
            codestr,
            r"Returned type `bool` is not a subtype of the overridden return `Literal\[False\]`",
            "def __exit__",
        )

    def test_can_override_exit_return_type(self) -> None:
        codestr = """
            from __static__ import ExcContextDecorator
            from types import TracebackType
            from typing import Literal, Type

            class MyDecorator(ExcContextDecorator):
                def __exit__(
                    self,
                    exc_type: Type[BaseException] | None,
                    exc_value: BaseException | None,
                    traceback: TracebackType | None,
                ) -> Literal[False]:
                    return False

            @MyDecorator()
            def g() -> int:
                return 1

            def f():
                reveal_type(g())
        """
        self.revealed_type(codestr, "int")

    def test_call_error_nonstatic(self) -> None:
        codestr = """
            from __static__ import ContextDecorator
            from types import TracebackType
            from typing import Literal, Type

            class MyDecorator(ContextDecorator):
                def __exit__(
                    self,
                    exc_type: Type[BaseException] | None,
                    exc_value: BaseException | None,
                    traceback: TracebackType | None,
                ) -> Literal[False]:
                    assert exc_value is not None, "value is None"
                    assert type(exc_value) is exc_type, "type is wrong"
                    assert traceback is not None, "traceback is None"
                    assert traceback is exc_value.__traceback__, "tracebacks don't match"
                    return False
        """
        with self.in_module(codestr) as mod:

            @mod.MyDecorator()
            def f(inp: object) -> None:
                pass

            with self.assertRaisesRegex(TypeError, r"missing 1 required positional"):
                f()

    def test_nonstatic_exit_staticmethod(self) -> None:
        enter_selves = []
        exit_args = []

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __enter__(self):
                enter_selves.append(self)
                return self

            # pyrefly: ignore [bad-override]
            __exit__ = staticmethod(lambda *args: exit_args.append(args))

        cm = C()

        @cm
        def f() -> int:
            return 42

        self.assertEqual(f(), 42)
        self.assertEqual(len(enter_selves), 1)
        self.assertIsInstance(enter_selves[0], C)
        self.assertEqual(exit_args, [(None, None, None)])

    def test_nonstatic_enter_and_exit_staticmethod(self) -> None:
        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            __enter__ = staticmethod(lambda: None)
            # pyrefly: ignore [bad-override]
            __exit__ = staticmethod(lambda *args: False)

        @C()
        def f() -> int:
            return 1

        self.assertEqual(f(), 1)

    def test_nonstatic_exit_classmethod(self) -> None:
        enter_selves = []
        exit_classes = []

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __enter__(self):
                enter_selves.append(self)
                return self

            @classmethod
            # pyrefly: ignore [bad-override]
            def __exit__(cls, *args):
                exit_classes.append(cls)
                return False

        @C()
        def f() -> int:
            return 42

        self.assertEqual(f(), 42)
        self.assertEqual(len(enter_selves), 1)
        self.assertIsInstance(enter_selves[0], C)
        self.assertEqual(exit_classes, [C])

    def test_nonstatic_exit_staticmethod_async(self) -> None:
        enter_selves = []

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __enter__(self):
                enter_selves.append(self)
                return self

            # pyrefly: ignore [bad-override]
            __exit__ = staticmethod(lambda *args: False)

        @C()
        async def f() -> int:
            return 42

        x = f()
        with self.assertRaises(StopIteration) as si:
            x.send(None)
        self.assertEqual(si.exception.args[0], 42)
        self.assertEqual(len(enter_selves), 1)
        self.assertIsInstance(enter_selves[0], C)

    def test_nonstatic_exit_staticmethod_enter_raises(self) -> None:
        def exit_func(*args: object) -> bool:
            return False

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def __enter__(self):
                assert isinstance(self, C)
                raise ValueError("enter failed")

            # pyrefly: ignore [bad-override]
            __exit__ = staticmethod(exit_func)

        cm = C()

        @cm
        def f() -> int:
            return 42

        refcounts = sys.getrefcount(exit_func), sys.getrefcount(cm)
        with self.assertRaisesRegex(ValueError, "enter failed"):
            f()
        if not _jit_retains_raising_receiver():
            self.assertEqual(
                (sys.getrefcount(exit_func), sys.getrefcount(cm)), refcounts
            )

    def test_nonstatic_exit_descr_get_raises(self) -> None:
        class BadExit:
            def __get__(self, obj: object, owner: object) -> object:
                raise RuntimeError("no exit")

            def __call__(self, *args: object) -> bool:
                return False

        def enter_func(self: object) -> object:
            return self

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            __enter__ = enter_func
            # pyrefly: ignore [bad-override]
            __exit__ = BadExit()

        cm = C()

        @cm
        def f() -> int:
            return 42

        refcounts = sys.getrefcount(enter_func), sys.getrefcount(cm)
        with self.assertRaisesRegex(RuntimeError, "no exit"):
            f()
        if not _jit_retains_raising_receiver():
            self.assertEqual(
                (sys.getrefcount(enter_func), sys.getrefcount(cm)), refcounts
            )

    def test_nonstatic_recreate_cm_not_a_context_manager(self) -> None:
        class Plain:
            pass

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def _recreate_cm(self):
                return Plain()

        @C()
        def f() -> int:
            return 42

        with self.assertRaisesRegex(
            TypeError, "failed to resolve context manager on Plain"
        ):
            f()

    def test_nonstatic_recreate_cm_valid_after_not_a_context_manager(self) -> None:
        class Plain:
            pass

        class CM(ContextDecorator):
            pass

        return_plain = False

        class C(ContextDecorator):
            # pyrefly: ignore [bad-override]
            def _recreate_cm(self):
                return Plain() if return_plain else CM()

        @C()
        def f() -> int:
            return 42

        self.assertEqual(f(), 42)
        return_plain = True
        with self.assertRaisesRegex(TypeError, "failed to resolve context manager"):
            f()
        return_plain = False
        self.assertEqual(f(), 42)

    def test_nonstatic_valid_after_missing_recreate_cm(self) -> None:
        class C(ContextDecorator):
            pass

        class NoRecreateCm:
            pass

        c = C()

        @c
        def f() -> int:
            return 42

        self.assertEqual(f(), 42)
        # pyrefly: ignore [bad-argument-type]
        c.__class__ = NoRecreateCm
        with self.assertRaisesRegex(TypeError, "failed to resolve _recreate_cm"):
            f()
        c.__class__ = C
        self.assertEqual(f(), 42)
