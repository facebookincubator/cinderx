# Copyright (c) Meta Platforms, Inc. and affiliates.

# pyre-strict

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from cinderx.test_support import (
    ENCODING,
    skip_if_prefork,
    skip_unless_jit,
    subprocess_env,
)


# Each subprocess must use the allocator that actually unmaps freed code
# (CodeAllocator) rather than the huge-pages allocator (CodeAllocatorCinder)
# whose releaseCode() is a no-op.  Without this, freeing deferred code would
# never reclaim memory and a use-after-free would not crash, defeating the
# point of these tests.
_HUGE_PAGES_OFF: dict[str, str] = {
    **subprocess_env(),
    "CINDERX_JIT_HUGE_PAGES": "0",
}


def _run_subprocess(code: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmp:
        mod = Path(tmp) / "mod.py"
        mod.write_text(textwrap.dedent(code))
        return subprocess.run(
            [sys.executable, str(mod)],
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding=ENCODING,
            env=_HUGE_PAGES_OFF,
        )


@skip_unless_jit("Exercises JIT-compiled code lifetime")
# pyrefly: ignore [bad-argument-type]
@skip_if_prefork(
    "Prefork builds always immortalize compiled functions, so the mortal "
    "deferred-cleanup/deopt lifecycle these tests exercise does not apply"
)
class DeferredCleanupTest(unittest.TestCase):
    """
    Tests for the deferred freeing of JIT-compiled code (the
    CompiledFunctionData held by a CompiledFunction).

    When a function is de-opted while frames executing its compiled code are
    still on the stack, the machine code must NOT be freed immediately --
    returning through those frames would execute freed (and, with huge pages
    disabled, unmapped) memory.  Instead the code is deferred and only reclaimed
    later, during a generation-2 GC, once no live frame references it.  See
    Context::processDeferredCleanup() and Jit/pyjit.cpp's gc_callback().
    """

    def test_deopt_during_recursion_defers_code(self) -> None:
        """
        De-opt a JIT-compiled function from the bottom of a deep recursion, so
        every outer frame is still running its compiled code, then return all
        the way out.  The deferred-cleanup mechanism must keep the code alive
        until the frames unwind, otherwise we crash on the return path.
        """
        proc = _run_subprocess("""
            import cinderx.jit

            DEPTH = 100

            def recursive(n):
                if n > 0:
                    return recursive(n - 1) + n
                # Bottom of the recursion: every outer frame (and this one) is
                # executing JIT-compiled code for `recursive`.  Dropping the
                # last reference to the CompiledFunction runs its destructor,
                # which must DEFER freeing the machine code because it is still
                # on the stack above us.
                cinderx.jit.force_uncompile(recursive)
                assert not cinderx.jit.is_jit_compiled(recursive)
                return 0

            cinderx.jit.force_compile(recursive)
            assert cinderx.jit.is_jit_compiled(recursive)

            # Returning through the still-live JIT frames must not crash even
            # though the code was logically freed at the bottom of the
            # recursion.  The correct sum proves the frames ran to completion.
            result = recursive(DEPTH)
            assert result == DEPTH * (DEPTH + 1) // 2, result

            # The function stays de-opted after unwinding.
            assert not cinderx.jit.is_jit_compiled(recursive)

            print("OK")
        """)
        self.assertEqual(proc.returncode, 0, proc)
        self.assertIn("OK", proc.stdout, proc)

    def test_deferred_code_freed_by_gen2_gc(self) -> None:
        """
        After the de-opting recursion unwinds, the deferred code should be
        reclaimed by a generation-2 GC (which fires the cinderx GC callback ->
        Context::processDeferredCleanup()).  Running the whole cycle repeatedly
        and forcing full collections must reclaim the code without crashing.
        """
        proc = _run_subprocess("""
            import gc

            import cinderx.jit

            DEPTH = 50

            def make_and_deopt():
                # A fresh function each round so its compiled code is distinct
                # and becomes eligible for freeing once we de-opt it.
                ns = {}
                exec(
                    "def recursive(n, deopt):\\n"
                    "    if n > 0:\\n"
                    "        return recursive(n - 1, deopt) + n\\n"
                    "    deopt()\\n"
                    "    return 0\\n",
                    ns,
                )
                recursive = ns["recursive"]

                cinderx.jit.force_compile(recursive)
                assert cinderx.jit.is_jit_compiled(recursive)

                def deopt():
                    # De-opt while DEPTH compiled frames are still live.
                    cinderx.jit.force_uncompile(recursive)

                result = recursive(DEPTH, deopt)
                assert result == DEPTH * (DEPTH + 1) // 2, result
                assert not cinderx.jit.is_jit_compiled(recursive)

            for _ in range(20):
                make_and_deopt()
                # Generation-2 collection triggers deferred cleanup of any code
                # whose frames are no longer on the stack.
                gc.collect()

            print("OK")
        """)
        self.assertEqual(proc.returncode, 0, proc)
        self.assertIn("OK", proc.stdout, proc)

    def test_deopt_generator_keeps_code_alive_while_suspended(self) -> None:
        """
        A suspended generator keeps its JIT-compiled code alive.

        Unlike a plain function, a generator can be suspended at a yield point
        with a JIT frame that is NOT on any thread's stack -- so the deferred
        cleanup stack-walk cannot protect it.  Instead the suspended generator
        holds a strong reference to the CompiledFunctionData, so uncompiling the
        function does NOT free the code.  Resuming the generator afterwards must
        run the still-live code and produce correct results without crashing.
        """
        proc = _run_subprocess("""
            import gc

            import cinderx.jit


            def gen(n):
                acc = 0
                for i in range(n):
                    acc += i
                    yield acc

            cinderx.jit.force_compile(gen)
            assert cinderx.jit.is_jit_compiled(gen)

            # Suspend the generator mid-execution: it now has a live JIT frame
            # holding the loop state across the yield.
            g = gen(5)
            assert next(g) == 0

            # Deopt the function, dropping its reference to the
            # CompiledFunction.  The suspended generator retains its data, so the
            # machine code stays alive even though the function itself deopts --
            # that is the guarantee that makes resuming safe.
            cinderx.jit.disable(deopt_all=True)
            assert not cinderx.jit.is_jit_compiled(gen)

            # A generation-2 GC reclaims deferred code whose frames are gone.
            # The suspended frame is not on any stack, so only the generator's
            # strong reference keeps the code from being freed here.
            gc.collect()

            # Resuming the suspended JIT frame must not crash and must produce
            # the right values, proving the code stayed alive.
            assert list(g) == [1, 3, 6, 10]

            # Once the generator is gone the compiled data is released for
            # real -- still no crash.
            del g
            gc.collect()
            assert not cinderx.jit.is_jit_compiled(gen)

            print("OK")
        """)
        self.assertEqual(proc.returncode, 0, proc)
        self.assertIn("OK", proc.stdout, proc)

    def test_many_suspended_generators_survive_gc(self) -> None:
        """
        Many generators suspended at once all share the same compiled data.
        After uncompiling the function, repeated full collections must not free
        the code out from under any of the live suspended frames, and every
        generator must resume to completion without crashing.
        """
        proc = _run_subprocess("""
            import gc

            import cinderx.jit


            def gen(n):
                acc = 0
                for i in range(n):
                    acc += i
                    yield acc

            cinderx.jit.force_compile(gen)
            assert cinderx.jit.is_jit_compiled(gen)

            gens = [gen(5) for _ in range(10)]
            for g in gens:
                assert next(g) == 0

            # The suspended generators are now the only thing keeping the
            # compiled code alive.
            cinderx.jit.disable(deopt_all=True)
            assert not cinderx.jit.is_jit_compiled(gen)

            for _ in range(3):
                gc.collect()

            # Resume every generator to completion, interleaving collections.
            for g in gens:
                assert list(g) == [1, 3, 6, 10]
                gc.collect()

            del gens, g
            gc.collect()
            assert not cinderx.jit.is_jit_compiled(gen)

            print("OK")
        """)
        self.assertEqual(proc.returncode, 0, proc)
        self.assertIn("OK", proc.stdout, proc)


# pyrefly: ignore [bad-argument-type]
@skip_unless_jit("Exercises JIT-compiled code lifetime")
class RetiredRuntimeReferencesTest(unittest.TestCase):
    """
    Compiled code borrows objects that only its compile's runtime owns.
    Uncompiling a function while its code can still run - in a live frame or a
    suspended generator - must keep them alive.  Prefork builds make every
    compile immortal, so these are the immortal-compile counterparts of
    DeferredCleanupTest.
    """

    def test_uncompile_keeps_inlined_function_alive(self) -> None:
        proc = _run_subprocess(
            """
            import gc
            import sys
            import weakref

            import cinderx.jit

            SOURCE = (
                "def g(cb):\\n"
                "    cb()\\n"
                "    {tail}\\n"
                "def f(cb):\\n"
                "    return g(cb)\\n"
            )

            def check(tail):
                ns = {"sys": sys}
                exec(SOURCE.format(tail=tail), ns)
                f = ns["f"]
                g_ref = weakref.ref(ns["g"])
                assert cinderx.jit.force_compile(f)
                assert cinderx.jit.get_num_inlined_functions(f) == 1
                alive_in_frame = []

                def cb():
                    # Leave g's live inlined frame as the only user of g.
                    del ns["g"]
                    cinderx.jit.force_uncompile(f)
                    gc.collect()
                    alive_in_frame.append(g_ref() is not None)

                # Reifying the inlined frame, by sys._getframe() or by the
                # deopt that raising forces, reads the function.
                try:
                    frame = f(cb)
                except ValueError:
                    pass
                else:
                    assert frame.f_code.co_name == "g", frame
                    del frame
                assert alive_in_frame == [True], tail

            cinderx.jit.enable_hir_inliner()
            check("return sys._getframe()")
            check("raise ValueError('boom')")
            print("OK")
            """
        )
        self.assertEqual(proc.returncode, 0, proc)
        self.assertIn("OK", proc.stdout, proc)

    def test_uncompile_keeps_suspended_generator_references_alive(self) -> None:
        proc = _run_subprocess(
            """
            import gc

            import cinderx.jit

            class C:
                def m(self):
                    return "old"

            x = C()

            def gen():
                yield 0
                yield x.m()

            assert cinderx.jit.force_compile(gen)
            it = gen()
            assert next(it) == 0
            cinderx.jit.force_uncompile(gen)
            # The suspended generator is on no thread's stack, so the
            # collection cannot see that its code still calls C.m directly.
            gc.collect()

            def m(self):
                return "new"

            C.m = m
            assert next(it) == "new"
            print("OK")
            """
        )
        self.assertEqual(proc.returncode, 0, proc)
        self.assertIn("OK", proc.stdout, proc)


@skip_unless_jit("Exercises JIT-compiled code lifetime")
# pyrefly: ignore [bad-argument-type]
@skip_if_prefork(
    "Prefork builds immortalize compiled functions, so a nested compile can "
    "never be dropped in the first place"
)
class NestedCompileLifetimeTest(unittest.TestCase):
    """
    A nested function's compiled code must outlive any single instance of that
    nested function.

    The outer function is what bridges the gap: instances of the nested function
    come and go, but the outer stays, so it owns the compile.  This has to hold
    even when the outer is never itself JIT-compiled, which is the case with no
    NestedCompileData -- those are only created while PRELOADING the outer.
    """

    def _count_compiles(self, code: str, qualname: str) -> int:
        env = {**subprocess_env(), "CINDERX_JIT_DEBUG": "1"}
        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp) / "mod.py"
            mod.write_text(textwrap.dedent(code))
            proc = subprocess.run(
                [sys.executable, str(mod)],
                cwd=tmp,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding=ENCODING,
                env=env,
            )
        self.assertEqual(proc.returncode, 0, proc)
        self.assertIn("OK", proc.stdout, proc)
        needle = f"Compiling {qualname}"
        return sum(
            1
            for line in proc.stderr.splitlines()
            if line.startswith("JIT:") and line.endswith(needle)
        )

    def test_nested_compile_survives_instance_deletion(self) -> None:
        """
        Deleting the instance that triggered the compile must not throw the
        compile away while other instances of the same nested function are
        still around to use it.
        """
        compiles = self._count_compiles(
            """
            from cinderx.jit import (
                auto,
                is_jit_compiled,
                wait_for_background_compiles,
            )

            def outer():
                return lambda: 42

            # Both instances exist before anything is compiled, so neither is
            # attached to a compile when it is created.
            first = outer()
            second = outer()

            auto()
            for _ in range(2000):
                first()
            wait_for_background_compiles()
            assert is_jit_compiled(first)
            # The scenario only means anything if the outer itself was never
            # compiled, since that is what leaves it without NestedCompileData.
            assert not is_jit_compiled(outer)

            # `first` owns the only reference to the compile.  Dropping it must
            # not discard the compile -- `second` still needs it, and building
            # identical code again is pure waste.
            del first
            for _ in range(2000):
                second()
            wait_for_background_compiles()
            assert is_jit_compiled(second)

            print("OK")
            """,
            "__main__:outer.<locals>.<lambda>",
        )
        self.assertEqual(compiles, 1)


if __name__ == "__main__":
    unittest.main()
