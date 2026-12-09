# Copyright (c) Meta Platforms, Inc. and affiliates.

from __future__ import annotations

import builtins
import gc
import types
import unittest
import weakref
from functools import partial
from pathlib import Path
from typing import Any

import cinderx
import cinderx.jit
from cinderx.test_support import passIf, passUnless, run_in_fresh_process


with_discovery_jit_list = partial(
    run_in_fresh_process,
    additional_env={
        "CINDERX_JIT_LIST_FILE": str(
            Path(__file__).with_name("data") / "code_lifetime_jitlist.txt"
        ),
    },
)


def make_function(
    source: str = "def f(x): return x + 1",
) -> tuple[dict[str, Any], types.FunctionType]:
    namespace: dict[str, Any] = {"__name__": __name__}
    exec(source, namespace)
    func = namespace.pop("f")
    return namespace, func


def collect_compilations() -> None:
    # Native data retired during collection is reclaimed by the next full GC.
    for _ in range(3):
        gc.collect()


@passUnless(cinderx.jit.is_enabled(), "Requires the JIT")
@passIf(cinderx.is_prefork_build(), "Compiled functions are immortal in prefork builds")
class CodeLifetimeTest(unittest.TestCase):
    def tearDown(self) -> None:
        collect_compilations()

    @passUnless(cinderx.is_code_object_gc_build(), "Requires code ownership")
    def test_code_keeps_compile_after_last_function_dies(self) -> None:
        namespace, func = make_function()
        self.assertTrue(cinderx.jit.force_compile(func))
        code = func.__code__
        func_ref = weakref.ref(func)
        del func
        collect_compilations()
        self.assertIsNone(func_ref())

        owners = [
            obj
            for obj in gc.get_referents(code)
            if type(obj).__name__ == "CompiledFunction"
        ]
        self.assertEqual(len(owners), 1)
        replacement = types.FunctionType(code, namespace)
        try:
            self.assertTrue(cinderx.jit.force_compile(replacement))
            self.assertIs(cinderx.jit.get_compiled_function(replacement), owners[0])
            self.assertEqual(replacement(41), 42)
        finally:
            cinderx.jit.force_uncompile(replacement)

    def test_code_and_environment_cycle_is_collected(self) -> None:
        namespace, func = make_function()
        namespace["f"] = func
        self.assertTrue(cinderx.jit.force_compile(func))
        code_ref = weakref.ref(func.__code__)
        func_ref = weakref.ref(func)
        del namespace, func
        collect_compilations()
        self.assertIsNone(func_ref())
        self.assertIsNone(code_ref())

    def test_shared_code_has_distinct_global_environments(self) -> None:
        namespace, first = make_function("def f(): return marker")
        namespace["marker"] = 1
        second_namespace = {**namespace, "marker": 2}
        second = types.FunctionType(first.__code__, second_namespace)
        try:
            self.assertTrue(cinderx.jit.force_compile(first))
            self.assertTrue(cinderx.jit.force_compile(second))
            self.assertIsNot(
                cinderx.jit.get_compiled_function(first),
                cinderx.jit.get_compiled_function(second),
            )
            self.assertEqual(first(), 1)
            self.assertEqual(second(), 2)
        finally:
            cinderx.jit.force_uncompile(first)
            cinderx.jit.force_uncompile(second)

    def test_shared_code_has_distinct_builtins(self) -> None:
        namespace, first = make_function("def f(): return len(())")
        second_namespace = {
            **namespace,
            "__builtins__": {**vars(builtins), "len": lambda obj: 42},
        }
        second = types.FunctionType(first.__code__, second_namespace)
        try:
            self.assertTrue(cinderx.jit.force_compile(first))
            self.assertTrue(cinderx.jit.force_compile(second))
            self.assertIsNot(
                cinderx.jit.get_compiled_function(first),
                cinderx.jit.get_compiled_function(second),
            )
            self.assertEqual(first(), 0)
            self.assertEqual(second(), 42)
        finally:
            cinderx.jit.force_uncompile(first)
            cinderx.jit.force_uncompile(second)

    @passUnless(cinderx.is_code_object_gc_build(), "Requires code ownership")
    def test_code_reassignment_retains_old_compile(self) -> None:
        namespace, func = make_function()
        _, other = make_function("def f(x): return x * 2")
        self.assertTrue(cinderx.jit.force_compile(func))
        old_code = func.__code__
        old_compile = cinderx.jit.get_compiled_function(func)
        func.__code__ = other.__code__
        replacement = types.FunctionType(old_code, namespace)
        try:
            self.assertTrue(cinderx.jit.force_compile(replacement))
            self.assertIs(cinderx.jit.get_compiled_function(replacement), old_compile)
            self.assertEqual(replacement(41), 42)
            self.assertEqual(func(21), 42)
        finally:
            cinderx.jit.force_uncompile(replacement)
            cinderx.jit.force_uncompile(func)

    @passUnless(cinderx.is_code_object_gc_build(), "Requires code ownership")
    def test_uncompile_resets_shared_functions(self) -> None:
        namespace, first = make_function()
        second = types.FunctionType(first.__code__, namespace)
        self.assertTrue(cinderx.jit.force_compile(first))
        self.assertTrue(cinderx.jit.force_compile(second))
        self.assertTrue(cinderx.jit.force_uncompile(first))
        self.assertFalse(cinderx.jit.is_jit_compiled(second))
        self.assertEqual(second(41), 42)

    def test_parked_function_cycle_is_collected(self) -> None:
        namespace, func = make_function()
        namespace["f"] = func
        self.assertTrue(cinderx.jit.force_compile(func))
        func_ref = weakref.ref(func)
        code_ref = weakref.ref(func.__code__)
        cinderx.jit.disable(deopt_all=True)
        try:
            del namespace, func
            collect_compilations()
            self.assertIsNone(func_ref())
            self.assertIsNone(code_ref())
        finally:
            cinderx.jit.enable()

    def test_nested_code_cycle_is_collected_after_outer_dies(self) -> None:
        namespace, outer = make_function(
            "def f():\n    def inner(x): return x + 1\n    return inner"
        )
        namespace["f"] = outer
        self.assertTrue(cinderx.jit.force_compile(outer))
        inner = outer()
        self.assertTrue(cinderx.jit.force_compile(inner))
        outer_ref = weakref.ref(outer)
        inner_code_ref = weakref.ref(inner.__code__)
        namespace["inner"] = inner
        del namespace, outer, inner
        collect_compilations()
        self.assertIsNone(outer_ref())
        self.assertIsNone(inner_code_ref())

    @passUnless(cinderx.is_code_object_gc_build(), "Requires code ownership")
    @with_discovery_jit_list
    def test_compile_all_discovers_nested_code_only_when_invoked(self) -> None:
        namespace, outer = make_function(
            "def f():\n"
            "    def middle():\n"
            "        def inner(x): return x + marker\n"
            "        return inner\n"
            "    return middle"
        )
        namespace["marker"] = 1
        middle_code = next(
            obj for obj in outer.__code__.co_consts if isinstance(obj, types.CodeType)
        )
        inner_code = next(
            obj for obj in middle_code.co_consts if isinstance(obj, types.CodeType)
        )
        self.assertTrue(cinderx.jit.force_compile(outer))
        for code in (middle_code, inner_code):
            self.assertFalse(
                any(
                    type(obj).__name__ == "CompiledFunction"
                    for obj in gc.get_referents(code)
                )
            )

        cinderx.jit.precompile_all()
        for code in (middle_code, inner_code):
            self.assertEqual(
                sum(
                    type(obj).__name__ == "CompiledFunction"
                    for obj in gc.get_referents(code)
                ),
                1,
            )
        middle = outer()
        inner = middle()
        self.assertTrue(cinderx.jit.is_jit_compiled(middle))
        self.assertTrue(cinderx.jit.is_jit_compiled(inner))
        self.assertEqual(inner(41), 42)
        cinderx.jit.force_uncompile(inner)
        cinderx.jit.force_uncompile(middle)
        cinderx.jit.force_uncompile(outer)

    @passUnless(cinderx.is_code_object_gc_build(), "Requires code ownership")
    @with_discovery_jit_list
    def test_compile_all_inherits_each_parent_environment(self) -> None:
        namespace, first = make_function(
            "def f():\n    def inner(): return marker + len(())\n    return inner"
        )
        namespace["marker"] = 1
        second_namespace = {
            **namespace,
            "marker": 2,
            "__builtins__": {**vars(builtins), "len": lambda obj: 40},
        }
        second = types.FunctionType(first.__code__, second_namespace)
        self.assertTrue(cinderx.jit.force_compile(first))
        self.assertTrue(cinderx.jit.force_compile(second))
        inner_code = next(
            obj for obj in first.__code__.co_consts if isinstance(obj, types.CodeType)
        )
        cinderx.jit.precompile_all()
        owners = [
            obj
            for obj in gc.get_referents(inner_code)
            if type(obj).__name__ == "CompiledFunction"
        ]
        self.assertEqual(len(owners), 2)
        first_inner = first()
        second_inner = second()
        self.assertTrue(cinderx.jit.is_jit_compiled(first_inner))
        self.assertTrue(cinderx.jit.is_jit_compiled(second_inner))
        self.assertIsNot(
            cinderx.jit.get_compiled_function(first_inner),
            cinderx.jit.get_compiled_function(second_inner),
        )
        self.assertEqual(first_inner(), 1)
        self.assertEqual(second_inner(), 42)
        for func in (first_inner, second_inner, first, second):
            cinderx.jit.force_uncompile(func)

    @passUnless(cinderx.is_code_object_gc_build(), "Requires code ownership")
    @with_discovery_jit_list
    def test_compile_all_distinguishes_builtins_with_shared_globals(self) -> None:
        namespace, first = make_function(
            "def f():\n    def inner(): return len(())\n    return inner"
        )
        namespace["__builtins__"] = {**vars(builtins), "len": lambda obj: 42}
        second = types.FunctionType(first.__code__, namespace)
        self.assertIs(first.__globals__, second.__globals__)
        self.assertIsNot(first.__builtins__, second.__builtins__)
        self.assertTrue(cinderx.jit.force_compile(first))
        self.assertTrue(cinderx.jit.force_compile(second))
        inner_code = next(
            obj for obj in first.__code__.co_consts if isinstance(obj, types.CodeType)
        )
        cinderx.jit.precompile_all()
        self.assertEqual(
            sum(
                type(obj).__name__ == "CompiledFunction"
                for obj in gc.get_referents(inner_code)
            ),
            2,
        )
        new_inner = types.FunctionType(inner_code, namespace)
        self.assertTrue(cinderx.jit.is_jit_compiled(new_inner))
        self.assertEqual(new_inner(), 42)
        # New inner instances obtain builtins from the current globals dict.
        # Restore it to instantiate the original parent's environment.
        namespace["__builtins__"] = first.__builtins__
        original_inner = types.FunctionType(inner_code, namespace)
        self.assertTrue(cinderx.jit.is_jit_compiled(original_inner))
        self.assertEqual(original_inner(), 0)
        for func in (new_inner, original_inner, first, second):
            cinderx.jit.force_uncompile(func)
