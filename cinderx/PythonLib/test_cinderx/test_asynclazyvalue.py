# Copyright (c) Meta Platforms, Inc. and affiliates.

import asyncio
import contextlib
import ctypes
import functools
import gc
import inspect
import os
import subprocess
import sys
import threading
import unittest
import weakref
from typing import Any, Callable, Coroutine, Generator

try:
    # pyrefly: ignore [missing-module-attribute]
    from _cinderx import AsyncLazyValue, AwaitableValue
except ImportError:
    # pyrefly: ignore [missing-module-attribute]
    from _asyncio import AsyncLazyValue, AwaitableValue

from functools import wraps
from textwrap import dedent
from time import time

from cinderx.test_support import ENCODING, FREE_THREADING_BUILD, subprocess_env


def async_test(
    f: Callable[..., Coroutine[Any, Any, Any]],
) -> Callable[..., None]:
    assert inspect.iscoroutinefunction(f)

    @wraps(f)
    def impl(*args: Any, **kwargs: Any) -> None:
        asyncio.run(f(*args, **kwargs))

    return impl


def make_task(
    task_type: type[asyncio.Task[Any]],
    loop: asyncio.AbstractEventLoop,
    coro: Any,
    **kwargs: Any,
) -> asyncio.Task[Any]:
    return task_type(coro, loop=loop, **kwargs)


def run_on_threads_at_once(
    num_threads: int,
    rounds: int,
    step: Callable[[int, int], None],
    thread_context: Callable[
        [], contextlib.AbstractContextManager[object]
    ] = contextlib.nullcontext,
) -> None:
    """Call `step(thread, round)` on every thread at the same moment, round by
    round. Threads wait at a barrier, then spin on the round number rather than
    block, so that they all arrive at once."""
    start = [-1]
    barrier = threading.Barrier(num_threads + 1)

    def run(i: int) -> None:
        with thread_context():
            for r in range(rounds):
                barrier.wait()
                while start[0] != r:
                    pass
                step(i, r)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(num_threads)]
    for thread in threads:
        thread.start()
    for r in range(rounds):
        barrier.wait()
        start[0] = r
    for thread in threads:
        thread.join()


@contextlib.contextmanager
def thread_event_loop() -> Generator[None, None, None]:
    # A waiter's future needs an event loop in its thread.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        yield
    finally:
        asyncio.set_event_loop(None)
        loop.close()


class AsyncLazyValueCoroTest(unittest.TestCase):
    def setUp(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop

    def tearDown(self) -> None:
        self.loop.close()
        asyncio.set_event_loop(None)

    @async_test
    async def test_close_not_started(self) -> None:
        async def g() -> None:
            pass

        # close non-started asynclazy value is no-op
        (AsyncLazyValue(g).__await__()).close()
        pass

    @async_test
    async def test_close_normal(self) -> None:
        async def g(fut: "asyncio.Future[Any]") -> None:
            await fut

        # close non-started asynclazy value is no-op
        alv = AsyncLazyValue(g, asyncio.Future())
        i = alv.__await__()  # get main coro
        i1 = alv.__await__()  # get future
        i.send(None)
        i.close()
        try:
            # check future has gotten generator exit
            next(i1)
            self.fail("should not be here")
        except GeneratorExit:
            pass

    @async_test
    async def test_close_subgen_error(self) -> None:
        class Exc(Exception):
            pass

        async def g(fut: "asyncio.Future[Any]") -> None:
            try:
                await fut
            except GeneratorExit:
                raise Exc("error")

        alv = AsyncLazyValue(g, asyncio.Future())
        i = alv.__await__()  # get main coro
        i1 = alv.__await__()  # get future
        i.send(None)
        try:
            i.close()
            self.fail("Error expected")
        except Exc:
            pass
        try:
            # check future has gotten Exc exit
            next(i1)
            self.fail("should not be here")
        except Exc as e:
            self.assertIs(type(e.__context__), GeneratorExit)
            pass

    @async_test
    async def test_throw_not_started(self) -> None:
        class Exc(Exception):
            pass

        async def g() -> None:
            pass

        alv = AsyncLazyValue(g)
        c = alv.__await__()
        try:
            c.throw(Exc)
            self.fail("Error expected")
        except Exc:
            pass

    @async_test
    async def test_throw_handled_in_subgen(self) -> None:
        class Exc(Exception):
            pass

        async def g(fut: "asyncio.Future[Any]") -> int | None:
            try:
                await fut
            except Exc:
                return 10
            return None

        alv = AsyncLazyValue(g, asyncio.Future())
        c = alv.__await__()
        c1 = alv.__await__()
        c.send(None)
        with self.assertRaises(StopIteration) as ctx:
            c.throw(Exc)
        self.assertEqual(ctx.exception.value, 10)

        with self.assertRaises(StopIteration) as ctx:
            next(c1)
        self.assertEqual(ctx.exception.value, 10)

    @async_test
    async def test_throw_unhandled_in_subgen(self) -> None:
        class Exc(Exception):
            pass

        async def g(fut: "asyncio.Future[Any]") -> None:
            try:
                await fut
            except Exc:
                raise IndexError

        alv = AsyncLazyValue(g, asyncio.Future())
        c = alv.__await__()
        c1 = alv.__await__()
        c.send(None)
        with self.assertRaises(IndexError) as ctx:
            c.throw(Exc)
        self.assertIs(type(ctx.exception.__context__), Exc)

        with self.assertRaises(IndexError) as ctx:
            next(c1)
        self.assertIs(type(ctx.exception.__context__), Exc)

    def test_coro_target_is_bound_method(self) -> None:
        class X:
            def __init__(self) -> None:
                self.a = 1

            async def m(self, b: int, c: int, d: int) -> tuple[int, int, int, int]:
                return self.a, b, c, d

        with self.assertRaises(StopIteration) as ctx:
            AsyncLazyValue(X().m, 2, 3, 4).__await__().send(None)

        self.assertEqual(ctx.exception.value, (1, 2, 3, 4))

    def assert_iteration_raises_type_error(self, alv: AsyncLazyValue) -> None:
        with self.assertRaisesRegex(TypeError, "needs to be awaited"):
            next(alv)

        with self.assertRaisesRegex(TypeError, "needs to be awaited"):
            for _ in alv:
                self.fail("iteration should not produce a value")

        def delegate() -> Generator[Any, None, Any]:
            return (yield from alv)

        with self.assertRaisesRegex(TypeError, "needs to be awaited"):
            next(delegate())

        py_iter_send = ctypes.PYFUNCTYPE(
            ctypes.c_int,
            ctypes.py_object,
            ctypes.py_object,
            ctypes.POINTER(ctypes.c_void_p),
        )(("PyIter_Send", ctypes.pythonapi))
        result = ctypes.c_void_p(1)
        with self.assertRaisesRegex(TypeError, "needs to be awaited"):
            py_iter_send(alv, None, ctypes.byref(result))
        self.assertIsNone(result.value)

    def test_iterate_not_started(self) -> None:
        async def g() -> int:
            return 1

        alv = AsyncLazyValue(g)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(alv.alv_state, "not_started")
        self.assert_iteration_raises_type_error(alv)

    def test_iterate_running(self) -> None:
        async def g(fut: "asyncio.Future[Any]") -> None:
            await fut

        alv = AsyncLazyValue(g, asyncio.Future())
        compute = alv.__await__()
        self.addCleanup(compute.close)
        compute.send(None)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(alv.alv_state, "running")
        self.assert_iteration_raises_type_error(alv)

    def test_compute_cannot_be_reused_after_it_finished(self) -> None:
        async def g() -> int:
            return 1

        compute = AsyncLazyValue(g).__await__()
        with self.assertRaises(StopIteration) as ctx:
            compute.send(None)
        self.assertEqual(ctx.exception.value, 1)
        with self.assertRaisesRegex(RuntimeError, "cannot reuse"):
            compute.send(None)

    def test_compute_cannot_be_reused_after_close(self) -> None:
        async def g(fut: "asyncio.Future[None]") -> int:
            await fut
            return 2

        fut = asyncio.Future()
        alv = AsyncLazyValue(g, fut)
        closed = alv.__await__()
        closed.send(None)
        closed.close()
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(alv.alv_state, "not_started")

        fut.set_result(None)
        with self.assertRaises(StopIteration) as ctx:
            alv.__await__().send(None)
        self.assertEqual(ctx.exception.value, 2)
        with self.assertRaisesRegex(RuntimeError, "cannot reuse"):
            closed.send(None)


class AsyncLazyValueTest(unittest.TestCase):
    def setUp(self) -> None:
        self.events: list[str] = []
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.cancelled = asyncio.Event()
        self.coro_running = asyncio.Event()
        self.loop = loop

    def tearDown(self) -> None:
        self.loop.close()
        asyncio.set_event_loop(None)

    def log(self, msg: str) -> None:
        self.events.append(msg)

    @async_test
    async def test_ok_path(self) -> None:
        async def async_func(arg1: int, arg2: int) -> int:
            return arg1 + arg2

        alv = AsyncLazyValue(async_func, 1000, 2000)
        self.assertEqual(await alv, 3000)

    def test_ensure_future_with_loop(self) -> None:
        async def async_func(arg1: int, arg2: int) -> int:
            return arg1 + arg2

        self.loop.set_debug(True)
        self.addCleanup(self.loop.set_debug, False)
        alv = AsyncLazyValue(async_func, 1, 2)
        # pyrefly: ignore [missing-attribute]
        task = alv.ensure_future(self.loop)
        self.assertIsInstance(task, asyncio.Task)
        self.assertEqual(self.loop.run_until_complete(task), 3)

    def test_ensure_future_without_asyncio(self) -> None:
        # A fresh process has not imported `_asyncio` yet, so making that
        # import fail leaves ensure_future() without an event loop getter,
        # a future type or a method table. Each must raise, and must not
        # leave a broken method table behind for when the import works.
        source = """
            import sys
            from _cinderx import AsyncLazyValue

            async def compute():
                return 1

            class Pending:
                def __await__(self):
                    yield

            async def blocked():
                await Pending()

            class Task:
                @property
                def _source_traceback(self):
                    print("traceback read")

            class Loop:
                def create_task(self, coro):
                    coro.close()
                    return Task()

            running = AsyncLazyValue(blocked)
            running.__await__().send(None)
            sys.modules["_asyncio"] = None
            for alv, loop in (
                (AsyncLazyValue(compute), None),
                (running, object()),
                (AsyncLazyValue(compute), Loop()),
            ):
                try:
                    alv.ensure_future(loop)
                except ImportError:
                    print("ImportError")

            del sys.modules["_asyncio"]
            AsyncLazyValue(compute).ensure_future(Loop())
        """
        result = subprocess.run(
            [sys.executable, "-c", dedent(source)],
            capture_output=True,
            encoding=ENCODING,
            # The whole environment, because Windows cannot initialize
            # sockets for asyncio without SYSTEMROOT.
            env={**os.environ, **subprocess_env()},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(), ["ImportError"] * 3 + ["traceback read"]
        )

    def test_ensure_future_with_broken_asyncio_future(self) -> None:
        # `_asyncio.Future` that is not a type, then one without the
        # `_source_traceback` getset: each must raise and leave no method
        # table behind, so the task type reads its traceback as an attribute
        # once the getset is there.
        source = """
            import sys
            import types
            import _asyncio
            from _cinderx import AsyncLazyValue

            async def compute():
                return 1

            class Task:
                @property
                def _source_traceback(self):
                    print("traceback read")

            class Loop:
                def create_task(self, coro):
                    coro.close()
                    return Task()

            class Future:
                pass

            fake = types.ModuleType("_asyncio")
            sys.modules["_asyncio"] = fake
            for future in (42, Future):
                fake.Future = future
                try:
                    AsyncLazyValue(compute).ensure_future(Loop())
                except (AttributeError, TypeError) as e:
                    print(type(e).__name__)

            getset = _asyncio.Future.__dict__["_source_traceback"]
            Future._source_traceback = getset
            AsyncLazyValue(compute).ensure_future(Loop())
        """
        result = subprocess.run(
            [sys.executable, "-c", dedent(source)],
            capture_output=True,
            encoding=ENCODING,
            env={**os.environ, **subprocess_env()},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["TypeError", "AttributeError", "traceback read"],
        )

    def test_ensure_future_concurrent_first_use_of_task_type(self) -> None:
        async def async_func() -> int:
            return 1

        # Several threads use each new task type at once, so one can find the
        # method table another has just published but not filled in, while
        # another thread keeps adding and dropping weakrefs to the types.
        num_threads = 4
        task_types = [type(f"T{i}", (asyncio.Task,), {}) for i in range(100)]
        barrier = threading.Barrier(num_threads, timeout=60)
        done = threading.Event()
        results = []

        def use_task_types() -> None:
            loop = asyncio.new_event_loop()
            try:
                for task_type in task_types:
                    loop.set_task_factory(functools.partial(make_task, task_type))
                    barrier.wait()
                    # pyrefly: ignore [missing-attribute]
                    task = AsyncLazyValue(async_func).ensure_future(loop)
                    results.append(loop.run_until_complete(task))
            finally:
                loop.close()

        def churn_weakrefs() -> None:
            while not done.is_set():
                refs = [weakref.ref(task_type) for task_type in task_types]
                refs.clear()

        churner = threading.Thread(target=churn_weakrefs)
        users = [threading.Thread(target=use_task_types) for _ in range(num_threads)]
        churner.start()
        for user in users:
            user.start()
        for user in users:
            user.join()
        done.set()
        churner.join()
        self.assertEqual(results, [1] * (num_threads * len(task_types)))

    def test_method_table_type_cannot_be_instantiated_or_subclassed(self) -> None:
        async def async_func() -> int:
            return 1

        task_type = type("T", (asyncio.Task,), {})
        self.loop.set_task_factory(functools.partial(make_task, task_type))
        # pyrefly: ignore [missing-attribute]
        task = AsyncLazyValue(async_func).ensure_future(self.loop)
        self.loop.run_until_complete(task)
        tables = [w for w in weakref.getweakrefs(task_type) if w.__callback__]
        self.assertEqual(len(tables), 1)
        table_type = type(tables[0])

        # A table made from Python would have no methods to call.
        with self.assertRaises(TypeError):
            table_type(task_type)
        with self.assertRaises(TypeError):
            type("Subclass", (table_type,), {})

    def test_uninitialized_values_raise(self) -> None:
        # `__new__` without `__init__` leaves the stored arguments unset.
        alv = AsyncLazyValue.__new__(AsyncLazyValue)
        with self.assertRaises(TypeError):
            alv.__await__().send(None)

        class Subclass(AsyncLazyValue):
            pass

        with self.assertRaises(TypeError):
            Subclass.__new__(Subclass).__await__().send(None)

        # The awaitable AsyncLazyValue hands out is only made internally.
        with self.assertRaises(TypeError):
            type(AsyncLazyValue(asyncio.sleep).__await__())()

        av = AwaitableValue.__new__(AwaitableValue)
        with self.assertRaises(TypeError):
            av.value
        with self.assertRaises(TypeError):
            next(av)

        # am_send, as PyIter_Send calls it: an error, with no result.
        send = ctypes.PYFUNCTYPE(
            ctypes.c_int,
            ctypes.py_object,
            ctypes.py_object,
            ctypes.POINTER(ctypes.c_void_p),
        )(("PyIter_Send", ctypes.pythonapi))
        result = ctypes.c_void_p(1)
        with self.assertRaises(TypeError):
            send(av, None, ctypes.byref(result))
        self.assertIsNone(result.value)

    def test_compute_started_after_the_value_finished_raises(self) -> None:
        # A compute kept by a task factory that failed, started only after
        # another compute finished the value and released its arguments.
        async def g() -> int:
            return 1

        kept: list[Any] = []

        def failing_task_factory(loop: Any, coro: Any, **kwargs: Any) -> Any:
            kept.append(coro)
            raise RuntimeError("no task")

        alv = AsyncLazyValue(g)
        self.loop.set_task_factory(failing_task_factory)
        with self.assertRaisesRegex(RuntimeError, "no task"):
            # pyrefly: ignore [missing-attribute]
            alv.ensure_future(self.loop)
        self.loop.set_task_factory(None)
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(self.loop.run_until_complete(alv.ensure_future(self.loop)), 1)

        with self.assertRaisesRegex(RuntimeError, "cannot reuse"):
            kept.pop().send(None)
        # The stale compute leaves the finished value alone.
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(alv.alv_state, "done")
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(self.loop.run_until_complete(alv.ensure_future(self.loop)), 1)

    def test_compute_started_while_the_value_finishes_raises(self) -> None:
        # A kept compute started from a waiter's callback scheduling, after the
        # value is done but before it releases its arguments.
        calls = 0

        async def g() -> int:
            nonlocal calls
            calls += 1
            return 1

        kept: list[Any] = []
        errors: list[BaseException] = []

        def failing_task_factory(loop: Any, coro: Any, **kwargs: Any) -> Any:
            kept.append(coro)
            raise RuntimeError("no task")

        class SendingLoop(asyncio.SelectorEventLoop):
            def call_soon(self, callback: Any, *args: Any, **kwargs: Any) -> Any:
                if kept:
                    try:
                        kept.pop().send(None)
                    except Exception as e:
                        errors.append(e)
                return super().call_soon(callback, *args, **kwargs)

        waiter_loop = SendingLoop()
        self.addCleanup(waiter_loop.close)
        alv = AsyncLazyValue(g)
        self.loop.set_task_factory(failing_task_factory)
        with self.assertRaisesRegex(RuntimeError, "no task"):
            # pyrefly: ignore [missing-attribute]
            alv.ensure_future(self.loop)
        self.loop.set_task_factory(None)
        # pyrefly: ignore [missing-attribute]
        task = alv.ensure_future(self.loop)
        # pyrefly: ignore [missing-attribute]
        waiter = alv.ensure_future(waiter_loop)
        waiter.add_done_callback(lambda fut: None)
        self.assertEqual(self.loop.run_until_complete(task), 1)

        self.assertEqual(calls, 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)
        self.assertIn("cannot reuse", str(errors[0]))
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(alv.alv_state, "done")
        self.assertEqual(waiter.result(), 1)

    def test_concurrent_awaits_start_one_computation(self) -> None:
        # Threads awaiting the same fresh value at once must share one
        # computation; without a GIL they could all see it not started.
        num_threads = 8
        # The race needs a free-threaded build; with a GIL a few rounds check
        # the same behaviour without the cost of spinning threads.
        rounds = 2000 if FREE_THREADING_BUILD else 20
        runs = [0] * rounds

        async def compute(r: int) -> int:
            runs[r] += 1
            return r

        values = [AsyncLazyValue(compute, r) for r in range(rounds)]
        awaited: list[list[Any]] = [[None] * num_threads for _ in range(rounds)]

        def await_value(i: int, r: int) -> None:
            awaited[r][i] = values[r].__await__()

        run_on_threads_at_once(num_threads, rounds, await_value, thread_event_loop)

        for r in range(rounds):
            computes = [
                it for it in awaited[r] if type(it).__name__ == "AsyncLazyValueCompute"
            ]
            self.assertEqual(len(computes), 1, f"round {r}")
            others = [it for it in awaited[r] if it is not computes[0]]
            for it in computes + others:
                with self.assertRaises(StopIteration) as ctx:
                    it.send(None)
                self.assertEqual(ctx.exception.value, r)
        self.assertEqual(runs, [1] * rounds)

    def test_failed_start_releases_waiters_added_while_starting(self) -> None:
        # A waiter added while ensure_future() creates the task, which then
        # fails before any task exists, has no computation to finish it.
        async def g() -> int:
            return 1

        alv = AsyncLazyValue(g)
        waiters = []
        other_loop = self.loop

        class FailingLoop:
            def create_task(self, coro: Any) -> "asyncio.Task[Any]":
                # pyrefly: ignore [missing-attribute]
                waiters.append(alv.ensure_future(other_loop))
                raise RuntimeError("no tasks")

        with self.assertRaisesRegex(RuntimeError, "no tasks"):
            # pyrefly: ignore [missing-attribute]
            alv.ensure_future(FailingLoop())
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(alv.alv_state, "not_started")
        (waiter,) = waiters
        self.assertTrue(waiter.done())
        self.assertTrue(waiter.cancelled() or waiter.exception() is not None)

    def test_concurrent_ensure_futures_start_one_computation(self) -> None:
        # Threads calling ensure_future() on the same fresh value at once must
        # share one computation: one gets the task, the others its result.
        num_threads = 8
        # The race needs a free-threaded build; with a GIL a few rounds check
        # the same behaviour without the cost of spinning threads.
        rounds = 300 if FREE_THREADING_BUILD else 20
        runs = [0] * rounds

        async def compute(r: int) -> int:
            runs[r] += 1
            return r

        values = [AsyncLazyValue(compute, r) for r in range(rounds)]
        loops = [asyncio.new_event_loop() for _ in range(num_threads)]
        self.addCleanup(lambda: [loop.close() for loop in loops])
        started: list[list[Any]] = [[None] * num_threads for _ in range(rounds)]

        def ensure_future(i: int, r: int) -> None:
            # pyrefly: ignore [missing-attribute]
            started[r][i] = values[r].ensure_future(loops[i])

        run_on_threads_at_once(num_threads, rounds, ensure_future)

        for r in range(rounds):
            tasks = [
                (i, fut)
                for i, fut in enumerate(started[r])
                if isinstance(fut, asyncio.Task)
            ]
            self.assertEqual(len(tasks), 1, f"round {r}")
            i, task = tasks[0]
            self.assertEqual(loops[i].run_until_complete(task), r)
            self.assertEqual([fut.result() for fut in started[r]], [r] * num_threads)
        self.assertEqual(runs, [1] * rounds)

    def test_ensure_future_reuses_task_type(self) -> None:
        async def async_func(x: int) -> int:
            return x

        for i in range(2):
            # pyrefly: ignore [missing-attribute]
            task = AsyncLazyValue(async_func, i).ensure_future(self.loop)
            self.assertEqual(self.loop.run_until_complete(task), i)

    def test_ensure_future_task_type_can_be_collected(self) -> None:
        async def async_func(x: int) -> int:
            return x

        def run_with_custom_task_type() -> "weakref.ref[type[asyncio.Task]]":
            class CustomTask(asyncio.Task):
                pass

            self.loop.set_task_factory(functools.partial(make_task, CustomTask))
            # pyrefly: ignore [missing-attribute]
            task = AsyncLazyValue(async_func, 1).ensure_future(self.loop)
            self.assertIs(type(task), CustomTask)
            self.assertEqual(self.loop.run_until_complete(task), 1)
            self.loop.set_task_factory(None)
            return weakref.ref(CustomTask)

        custom_task_type = run_with_custom_task_type()
        # A different task type replaces CustomTask as the last one used.
        # pyrefly: ignore [missing-attribute]
        task = AsyncLazyValue(async_func, 2).ensure_future(self.loop)
        self.assertEqual(self.loop.run_until_complete(task), 2)
        gc.collect()
        self.assertIsNone(custom_task_type())

    def test_ensure_future_task_type_address_reuse(self) -> None:
        async def async_func(x: int) -> int:
            return x

        traceback_reads = []

        class FutureLike:
            @property
            def _source_traceback(self) -> None:
                traceback_reads.append(self)

        def make_future_like(
            task_type: type[FutureLike],
            loop: asyncio.AbstractEventLoop,
            coro: Any,
            **kwargs: Any,
        ) -> Any:
            coro.close()
            return task_type()

        # Alternates asyncio.Task subclasses, whose method table reads the
        # traceback straight from the Future, with future-like classes, whose
        # table looks it up as an attribute. Each round's type dies once
        # collected and the next type usually reuses its address, which must
        # not find the dead type's table.
        for i in range(20):
            if i % 2 == 0:
                task_type = type("T", (asyncio.Task,), {})
                factory = functools.partial(make_task, task_type)
            else:
                task_type = type("F", (FutureLike,), {})
                factory = functools.partial(make_future_like, task_type)
            self.loop.set_task_factory(factory)
            # pyrefly: ignore [missing-attribute]
            task = AsyncLazyValue(async_func, i).ensure_future(self.loop)
            self.assertIs(type(task), task_type)
            if i % 2 == 0:
                self.assertEqual(self.loop.run_until_complete(task), i)
            self.loop.set_task_factory(None)
            del task_type, factory, task
            gc.collect()
        self.assertEqual(len(traceback_reads), 10)

    def test_ensure_future_survives_method_table_callback_call(self) -> None:
        async def async_func(x: int) -> int:
            return x

        task_type = type("CallbackTask", (asyncio.Task,), {})
        self.loop.set_task_factory(functools.partial(make_task, task_type))
        # pyrefly: ignore [missing-attribute]
        task = AsyncLazyValue(async_func, 1).ensure_future(self.loop)
        self.assertEqual(self.loop.run_until_complete(task), 1)

        # The method table's weakref callback is reachable from Python, and
        # calling it drops the table's own reference while the type is alive.
        tables = [w for w in weakref.getweakrefs(task_type) if w.__callback__]
        self.assertEqual(len(tables), 1)
        tables[0].__callback__(tables[0])
        del tables

        # pyrefly: ignore [missing-attribute]
        task = AsyncLazyValue(async_func, 2).ensure_future(self.loop)
        self.assertEqual(self.loop.run_until_complete(task), 2)

        self.loop.set_task_factory(None)
        # pyrefly: ignore [missing-attribute]
        task = AsyncLazyValue(async_func, 3).ensure_future(self.loop)
        self.assertEqual(self.loop.run_until_complete(task), 3)
        del task_type, task
        gc.collect()

    def test_ensure_future_with_eagerly_completed_task(self) -> None:
        awaiters = []

        async def g() -> int:
            awaiters.append(alv.__await__())
            return 3

        alv = AsyncLazyValue(g)

        async def run() -> None:
            loop = asyncio.get_running_loop()
            loop.set_task_factory(asyncio.eager_task_factory)
            # pyrefly: ignore [missing-attribute]
            task = alv.ensure_future(loop)
            self.assertTrue(task.done())
            self.assertEqual(task.result(), 3)
            # pyrefly: ignore [missing-attribute]
            self.assertEqual(alv.alv_state, "done")
            with self.assertRaises(StopIteration) as ctx:
                awaiters[0].send(None)
            self.assertEqual(ctx.exception.value, 3)

        self.loop.run_until_complete(run())

    def test_ensure_future_keeps_done_when_task_creation_fails_late(self) -> None:
        class NoTracebackTask(asyncio.Task):
            @property
            def _source_traceback(self) -> None:
                raise RuntimeError("no traceback")

        async def g() -> int:
            return 4

        async def run() -> None:
            loop = asyncio.get_running_loop()
            loop.set_task_factory(
                functools.partial(make_task, NoTracebackTask, eager_start=True)
            )
            alv = AsyncLazyValue(g)
            with self.assertRaisesRegex(RuntimeError, "no traceback"):
                # pyrefly: ignore [missing-attribute]
                alv.ensure_future(loop)
            # pyrefly: ignore [missing-attribute]
            self.assertEqual(alv.alv_state, "done")
            self.assertEqual(await alv, 4)

        self.loop.run_until_complete(run())

    def test_ensure_future_failure_leaves_value_not_started(self) -> None:
        class FailingLoop:
            def create_task(self, coro: Any) -> "asyncio.Task[Any]":
                coro.close()
                raise RuntimeError("no tasks")

        async def g() -> int:
            return 1

        alv = AsyncLazyValue(g)
        with self.assertRaisesRegex(RuntimeError, "no tasks"):
            # pyrefly: ignore [missing-attribute]
            alv.ensure_future(FailingLoop())
        # pyrefly: ignore [missing-attribute]
        self.assertEqual(alv.alv_state, "not_started")

    @async_test
    async def test_two_tasks(self) -> None:
        call_count = 0

        async def async_func(arg1: int, arg2: int) -> int:
            nonlocal call_count
            call_count += 1
            return arg1 + arg2

        alv = AsyncLazyValue(async_func, 1, 2)
        ta = asyncio.ensure_future(alv)
        tb = asyncio.ensure_future(alv)

        res = await asyncio.gather(ta, tb)
        self.assertEqual(res, [3, 3])

        # should only be called once
        self.assertEqual(call_count, 1)

    @async_test
    async def test_single_task_cancelled(self) -> None:
        """
        Should raise CancelledError()
        """

        async def async_func(arg1: int, arg2: int) -> int:
            self.log("ran-coro")
            self.coro_running.set()
            await asyncio.sleep(3)
            raise RuntimeError("async_func never got cancelled")

        async def async_cancel(task: asyncio.Task, alv: AsyncLazyValue) -> None:
            await self.coro_running.wait()
            self.log("cancelling")
            task.cancel()
            self.log("cancelled")

        alv = AsyncLazyValue(async_func, 1, 2)
        ta = asyncio.ensure_future(alv)
        tc = asyncio.ensure_future(async_cancel(ta, alv))

        ta_result, tc_result = await asyncio.gather(ta, tc, return_exceptions=True)
        self.assertSequenceEqual(self.events, ["ran-coro", "cancelling", "cancelled"])
        self.assertTrue(isinstance(ta_result, asyncio.CancelledError))
        self.assertEqual(tc_result, None)

    @async_test
    async def test_two_tasks_parent_cancelled(self) -> None:
        """
        Creates two tasks from the same AsyncLazyValue. Cancels the task which
        calls the coroutine first.
        """

        async def async_func(arg1: int, arg2: int) -> int:
            self.log("ran-coro")
            await asyncio.sleep(3)
            self.log("completed-coro")
            raise RuntimeError("async_func never got cancelled")

        async def async_cancel(task: asyncio.Task, alv: AsyncLazyValue) -> None:
            start = time()
            # pyrefly: ignore [missing-attribute]
            while alv._awaiting_tasks < 1:
                # Sleep until both tasks are awaiting on the future (one of them
                # is awaiting on async_func, so we only wait until the count
                # is 1). Also, we timeout if we wait more than 3 seconds
                now = time()
                if now - start > 3:
                    raise RuntimeError(
                        "cannot cancel since the tasks are not waiting on the future"
                    )
                await asyncio.sleep(0)

            self.log("cancelling")
            task.cancel()
            self.log("cancelled")

        alv = AsyncLazyValue(async_func, 1, 2)
        ta = asyncio.ensure_future(alv)
        tb = asyncio.ensure_future(alv)
        tc = asyncio.ensure_future(async_cancel(ta, alv))

        ta_result, tb_result, tc_result = await asyncio.gather(
            ta, tb, tc, return_exceptions=True
        )

        self.assertSequenceEqual(self.events, ["ran-coro", "cancelling", "cancelled"])
        self.assertTrue(isinstance(ta_result, asyncio.CancelledError))
        self.assertTrue(isinstance(tb_result, asyncio.CancelledError))
        self.assertEqual(tc_result, None)

    @async_test
    async def test_two_tasks_child_cancelled(self) -> None:
        """
        Creates two tasks from the same AsyncLazyValue. Cancels the task which
        calls the coroutine second.
        """

        async def async_func(arg1: int, arg2: int) -> int:
            self.log("ran-coro")
            await self.cancelled.wait()
            return arg1 + arg2

        async def async_cancel(task: asyncio.Task, alv: AsyncLazyValue) -> None:
            start = time()
            # pyrefly: ignore [missing-attribute]
            while alv._awaiting_tasks < 1:
                # Sleep until both tasks are awaiting on the future (one of them
                # is awaiting on async_func, so we only wait until the count
                # is 1). Also, we timeout if we wait more than 3 seconds
                now = time()
                if now - start > 3:
                    raise RuntimeError(
                        "cannot cancel since the tasks are not waiting on the future"
                    )
                await asyncio.sleep(0)
            self.log("cancelling")
            task.cancel()
            self.cancelled.set()
            self.log("cancelled")

        alv = AsyncLazyValue(async_func, 1, 2)
        ta = asyncio.ensure_future(alv)
        tb = asyncio.ensure_future(alv)
        tc = asyncio.ensure_future(async_cancel(tb, alv))

        ta_result, tb_result, tc_result = await asyncio.gather(
            ta, tb, tc, return_exceptions=True
        )

        self.assertSequenceEqual(self.events, ["ran-coro", "cancelling", "cancelled"])
        self.assertEqual(ta_result, 3)
        self.assertTrue(isinstance(tb_result, asyncio.CancelledError))
        self.assertEqual(tc_result, None)

    @async_test
    async def test_throw_1(self) -> None:
        async def l0(alv: Any) -> Any:
            return await l1(alv)

        async def l1(alv: Any) -> Any:
            return await l2(alv)

        async def l2(alv: Any) -> Any:
            return await alv

        async def val(f: "asyncio.Future[Any]") -> int:
            try:
                await f
            except:  # noqa: B001
                pass
            return 42

        f = asyncio.Future()
        alv = AsyncLazyValue(val, f)

        loop = asyncio.get_running_loop()
        loop.call_later(1, lambda: f.set_exception(NotImplementedError))
        x = await l0(alv)
        self.assertEqual(x, 42)


class AsyncLazyValueFirstUseTest(unittest.TestCase):
    def test_concurrent_first_use(self) -> None:
        # A fresh process, so that every thread reaches the lazily initialised
        # module state (the event loop getter, `_asyncio.Future`, its
        # `_source_traceback` getter and method table, `CancelledError`) for
        # the first time at once.
        source = """
            import asyncio
            import sys
            import threading
            from _cinderx import AsyncLazyValue

            async def compute():
                await asyncio.sleep(0)
                return 1

            async def cancelled():
                raise asyncio.CancelledError

            def future_factory(loop, coro, **kwargs):
                coro.close()
                return asyncio.Future(loop=loop)

            async def first_use():
                loop = asyncio.get_running_loop()
                alv = AsyncLazyValue(compute)
                first = alv.ensure_future(None)
                second = alv.ensure_future(loop)
                assert await first == 1 and await second == 1
                loop.set_task_factory(future_factory)
                future = AsyncLazyValue(compute).ensure_future(loop)
                assert type(future) is asyncio.Future
                loop.set_task_factory(None)
                try:
                    await AsyncLazyValue(cancelled)
                except asyncio.CancelledError:
                    pass

            barrier = threading.Barrier(8)
            errors = []

            def worker():
                loop = asyncio.new_event_loop()
                barrier.wait()
                try:
                    loop.run_until_complete(first_use())
                except BaseException as e:
                    errors.append(e)
                finally:
                    loop.close()

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            sys.exit(repr(errors) if errors else 0)
        """
        env = subprocess_env()
        # Windows cannot initialize sockets for asyncio without SYSTEMROOT.
        # Pass only that: the rest (`CINDERX_JIT_ALL` on the jit-all targets)
        # would JIT the whole child and time the test out.
        if "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        result = subprocess.run(
            [sys.executable, "-c", dedent(source)],
            capture_output=True,
            encoding=ENCODING,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("ThreadSanitizer", result.stderr)


if __name__ == "__main__":
    unittest.main()
