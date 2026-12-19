# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Tests for the JIT's command line options.

Every JIT option can be given either as an ``-X`` flag or as an environment
variable, and the JIT only reads them once, during startup.  So each case here
runs a child interpreter twice: once with the option as an ``-X`` flag and once
with it in the environment.

Most of the JIT config isn't readable from Python, so options are checked by
their observable effect: log output, allocator stats, or whether a function
ends up compiled.  The handful of options with no such effect are checked
against the acknowledgement line the flag processor logs under ``-X
jit-debug``, which shows the option was recognized and its callback ran.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from cinderx.test_support import ENCODING, passIf, subprocess_env


# Printed by a child that ran to completion.
_OK = "CHILD_OK"

# The JIT starts up with the cinderx extension, so every child has to import it
# for its command line options to be read at all.
_HELLO: str = textwrap.dedent(
    f"""\
    import cinderx

    print({_OK!r})
    """
)

# Compiles a single function, giving the JIT's logging options something to
# report on.
_COMPILE_SAMPLE: str = textwrap.dedent(
    f"""\
    import cinderx.jit as jit


    def sample(x):
        return x + 1


    jit.force_compile(sample)
    assert jit.is_jit_compiled(sample)
    print({_OK!r})
    """
)

# Like _COMPILE_SAMPLE, but leaves compilation up to the JIT list rather than
# forcing it.  Written to a real file so that JIT list entries can refer to it
# by path and line number.
_JIT_LIST_MODULE: str = textwrap.dedent(
    f"""\
    import cinderx.jit as jit


    def sample(x):
        return x + 1


    sample(1)
    print("COMPILED" if jit.is_jit_compiled(sample) else "NOT_COMPILED")
    print({_OK!r})
    """
)

_SAMPLE_LINENO: int = _JIT_LIST_MODULE.splitlines().index("def sample(x):") + 1


class CmdLineTest(unittest.TestCase):
    def _run(
        self,
        args: Sequence[str],
        env_extra: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = subprocess_env()
        if env_extra is not None:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding=ENCODING,
            env=env,
        )

    def _check_both_forms(
        self,
        flag: str,
        env_var: str,
        args: Sequence[str],
        check: Callable[[subprocess.CompletedProcess[str]], None],
    ) -> None:
        """
        Run a child with the option set as an ``-X`` flag and again with it set
        as an environment variable, running ``check`` over both results.

        ``flag`` and ``env_var`` may carry a value, e.g. ``cinderx-jit-debug=0``
        and ``CINDERX_JIT_DEBUG=0``.  A valueless option is treated as if it
        were set to 1, matching how the JIT reads ``-X`` flags.
        """

        with self.subTest(form=f"-X {flag}"):
            check(self._run(["-X", flag, *args]))

        name, _, value = env_var.partition("=")
        with self.subTest(form=f"${name}"):
            check(self._run(args, {name: value or "1"}))

    def _check_acknowledged(
        self,
        flag: str,
        env_var: str,
        canonical_flag: str,
        canonical_env_var: str,
    ) -> None:
        """
        Check an option the JIT doesn't expose to Python in any other way.

        The flag processor logs every option it recognizes, under its canonical
        name rather than the legacy alias the option was given as.
        """

        proc = self._run(["-X", "cinderx-jit-debug", "-X", flag, "-c", _HELLO])
        self._assert_ok(proc)
        self.assertIn(f"{canonical_flag} has been specified", proc.stderr)

        name, _, value = env_var.partition("=")
        proc = self._run(
            ["-X", "cinderx-jit-debug", "-c", _HELLO], {name: value or "1"}
        )
        self._assert_ok(proc)
        self.assertIn(f"{canonical_env_var} has been specified", proc.stderr)

    def _assert_ok(self, proc: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual(
            proc.returncode,
            0,
            f"child failed\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}",
        )
        self.assertIn(_OK, proc.stdout)

    def test_jit_flags_propagate_to_subprocess(self) -> None:
        child = textwrap.dedent(f"""\
            import cinderx.jit as jit
            assert jit.is_enabled()
            assert not jit.get_background_compile()
            def sample():
                return 42
            sample()
            assert jit.is_jit_compiled(sample)
            print({_OK!r})
            """)
        source = textwrap.dedent(f"""\
            import subprocess
            import sys
            from cinderx.test_support import get_cinderjit_xargs

            result = subprocess.run(
                [sys.executable, *get_cinderjit_xargs(), '-c', {child!r}],
                capture_output=True, text=True,
            )
            assert result.returncode == 0, result.stderr
            print(result.stdout)
            """)
        self._assert_ok(
            self._run(
                [
                    "-X",
                    "cinderx-jit-all",
                    "-X",
                    "cinderx-jit-background-compile=0",
                    "-c",
                    source,
                ]
            )
        )

    # Logging options.

    def test_debug(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertRegex(proc.stderr, r"JIT: cinderx[/\\]")

        self._check_both_forms(
            "cinderx-jit-debug", "CINDERX_JIT_DEBUG", ["-c", _HELLO], check
        )

    def test_debug_refcount(self) -> None:
        self._check_acknowledged(
            "jit-debug-refcount",
            "PYTHONJITDEBUGREFCOUNT",
            "cinderx-jit-debug-refcount",
            "CINDERX_JIT_DEBUG_REFCOUNT",
        )

    def test_debug_inliner(self) -> None:
        self._check_acknowledged(
            "jit-debug-inliner",
            "PYTHONJITDEBUGINLINER",
            "cinderx-jit-debug-inliner",
            "CINDERX_JIT_DEBUG_INLINER",
        )

    def test_dump_hir(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("Initial HIR for __main__:sample", proc.stderr)

        self._check_both_forms(
            "cinderx-jit-dump-hir",
            "CINDERX_JIT_DUMP_HIR",
            ["-c", _COMPILE_SAMPLE],
            check,
        )

    def test_dump_hir_passes(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("HIR for __main__:sample before pass", proc.stderr)
            self.assertIn("HIR for __main__:sample after pass", proc.stderr)

        self._check_both_forms(
            "cinderx-jit-dump-hir-passes",
            "CINDERX_JIT_DUMP_HIR_PASSES",
            ["-c", _COMPILE_SAMPLE],
            check,
        )

    def test_dump_final_hir(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("Optimized HIR for __main__:sample", proc.stderr)

        self._check_both_forms(
            "cinderx-jit-dump-final-hir",
            "CINDERX_JIT_DUMP_FINAL_HIR",
            ["-c", _COMPILE_SAMPLE],
            check,
        )

    def test_dump_lir(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("LIR for __main__:sample", proc.stderr)

        self._check_both_forms(
            "cinderx-jit-dump-lir",
            "CINDERX_JIT_DUMP_LIR",
            ["-c", _COMPILE_SAMPLE],
            check,
        )

    def test_dump_lir_origin(self) -> None:
        # Enabling LIR origins implies dumping LIR at all.  Origins show up as
        # comment lines naming the HIR instruction a block of LIR came from.
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("LIR for __main__:sample", proc.stderr)
            self.assertIn("\n# ", proc.stderr)

        self._check_both_forms(
            "cinderx-jit-dump-lir-origin",
            "CINDERX_JIT_DUMP_LIR_ORIGIN",
            ["-c", _COMPILE_SAMPLE],
            check,
        )

        proc = self._run(["-X", "cinderx-jit-dump-lir-origin=0", "-c", _COMPILE_SAMPLE])
        self._assert_ok(proc)
        self.assertIn("LIR for __main__:sample", proc.stderr)
        self.assertNotIn("\n# ", proc.stderr)

    def test_dump_asm(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            # Builds without a disassembler leave asm dumping off and say so.
            self.assertTrue(
                "Disassembly for __main__:sample" in proc.stderr
                or "disassembler not supported by this build" in proc.stderr,
                proc.stderr,
            )

        self._check_both_forms(
            "cinderx-jit-dump-asm",
            "CINDERX_JIT_DUMP_ASM",
            ["-c", _COMPILE_SAMPLE],
            check,
        )

    def test_gdb_support(self) -> None:
        # GDB support also turns on JIT debug logging.
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertRegex(proc.stderr, r"JIT: cinderx[/\\]")

        self._check_both_forms(
            "cinderx-jit-gdb-support", "CINDERX_JIT_GDB_SUPPORT", ["-c", _HELLO], check
        )

    def test_gdb_write_elf(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertRegex(proc.stderr, r"JIT: cinderx[/\\]")

        self._check_both_forms(
            "cinderx-jit-gdb-write-elf",
            "CINDERX_JIT_GDB_WRITE_ELF",
            ["-c", _HELLO],
            check,
        )

    def test_unwind_libgcc_frame_registration(self) -> None:
        # The flag has no Python-observable effect of its own, so check
        # only that both forms are recognized by the flag processor.
        self._check_acknowledged(
            "cinderx-jit-unwind-libgcc-frame-registration",
            "CINDERX_JIT_UNWIND_LIBGCC_FRAME_REGISTRATION",
            "cinderx-jit-unwind-libgcc-frame-registration",
            "CINDERX_JIT_UNWIND_LIBGCC_FRAME_REGISTRATION",
        )

    def test_dump_stats(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("JIT runtime stats:", proc.stderr)

        self._check_both_forms(
            "cinderx-jit-dump-stats",
            "CINDERX_JIT_DUMP_STATS",
            ["-c", _COMPILE_SAMPLE],
            check,
        )

    def test_log_file(self) -> None:
        source = textwrap.dedent(
            f"""\
            import cinderx.jit as jit

            print({_OK!r})
            """
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            log_file = Path(tmp_dir) / "jit.log"

            def check(proc: subprocess.CompletedProcess[str]) -> None:
                self._assert_ok(proc)
                self.assertEqual(proc.stderr, "")
                self.assertRegex(log_file.read_text(), r"JIT: cinderx[/\\]")
                log_file.unlink()

            self._check_both_forms(
                f"cinderx-jit-log-file={log_file}",
                f"CINDERX_JIT_LOG_FILE={log_file}",
                ["-X", "cinderx-jit-debug", "-c", source],
                check,
            )

    # Code allocation options.

    def test_huge_pages(self) -> None:
        source = textwrap.dedent(
            f"""\
            import cinderx.jit as jit

            def foo(a):
                return a + 1

            # Huge page allocations are only visible once the JIT has already
            # emitted code.
            jit.force_compile(foo)

            print("HUGE" if "huge_allocs" in jit.get_allocator_stats() else "SMALL")
            print({_OK!r})
            """
        )
        args = ["-c", source]

        def check_on(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("HUGE", proc.stdout)

        def check_off(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("SMALL", proc.stdout)

        self._check_both_forms(
            "cinderx-jit-huge-pages=1", "CINDERX_JIT_HUGE_PAGES=1", args, check_on
        )
        self._check_both_forms(
            "cinderx-jit-huge-pages=0", "CINDERX_JIT_HUGE_PAGES=0", args, check_off
        )

    # Compilation options.

    def test_global_caches(self) -> None:
        source = textwrap.dedent(
            f"""\
            import cinderx.jit as jit

            value = 1

            def read():
                return value

            jit.force_compile(read)
            assert jit.is_jit_compiled(read)
            assert read() == 1
            value = 2
            assert read() == 2

            counts = jit.get_function_hir_opcode_counts(read)
            print("CACHED" if counts.get("LoadGlobalCached") else "UNCACHED")
            print({_OK!r})
            """
        )
        args = ["-c", source]

        def check_on(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("CACHED", proc.stdout.split())

        def check_off(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("UNCACHED", proc.stdout.split())

        self._check_both_forms(
            "cinderx-jit-global-caches=1",
            "CINDERX_JIT_GLOBAL_CACHES=1",
            args,
            check_on,
        )
        self._check_both_forms(
            "cinderx-jit-global-caches=0",
            "CINDERX_JIT_GLOBAL_CACHES=0",
            args,
            check_off,
        )

    def test_tls_thread_state(self) -> None:
        # The thread state has to be right on every thread, not just the one
        # that compiled the function.
        source = textwrap.dedent(
            f"""\
            import threading

            import cinderx.jit as jit

            def call(f, x):
                return f(x)

            jit.force_compile(call)
            assert jit.is_jit_compiled(call)

            results = []
            threads = [
                threading.Thread(target=lambda: results.append(call(abs, -3)))
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert results == [3] * 4, results
            print({_OK!r})
            """
        )
        self._check_both_forms(
            "cinderx-jit-tls-thread-state=0",
            "CINDERX_JIT_TLS_THREAD_STATE=0",
            ["-c", source],
            self._assert_ok,
        )
        self._check_acknowledged(
            "cinderx-jit-tls-thread-state=0",
            "CINDERX_JIT_TLS_THREAD_STATE=0",
            "cinderx-jit-tls-thread-state",
            "CINDERX_JIT_TLS_THREAD_STATE",
        )

    def test_jit_all(self) -> None:
        source = textwrap.dedent(
            f"""\
            import cinderx.jit as jit

            assert jit.is_enabled()
            assert jit.get_compile_after_n_calls() == 0
            print({_OK!r})
            """
        )
        self._check_both_forms(
            "cinderx-jit-all", "CINDERX_JIT_ALL", ["-c", source], self._assert_ok
        )

    def test_jit_disable(self) -> None:
        source = textwrap.dedent(
            f"""\
            import cinderx.jit as jit

            assert not jit.is_enabled()
            print({_OK!r})
            """
        )
        self._check_both_forms(
            "cinderx-jit-disable",
            "CINDERX_JIT_DISABLE",
            ["-c", source],
            self._assert_ok,
        )

    def test_multithreaded_compile_test(self) -> None:
        # cinderx.jit doesn't re-export this predicate, so go to the native
        # module directly.  It only exists once the JIT has started up.
        source = textwrap.dedent(
            f"""\
            import cinderx

            import _cinderx

            assert _cinderx.is_multithreaded_compile_test_enabled()
            print({_OK!r})
            """
        )
        self._check_both_forms(
            "cinderx-jit-multithreaded-compile-test",
            "CINDERX_JIT_MULTITHREADED_COMPILE_TEST",
            ["-c", source],
            self._assert_ok,
        )

    def test_batch_compile_workers(self) -> None:
        self._check_acknowledged(
            "jit-batch-compile-workers=21",
            "PYTHONJITBATCHCOMPILEWORKERS=21",
            "cinderx-jit-batch-compile-workers",
            "CINDERX_JIT_BATCH_COMPILE_WORKERS",
        )

    def test_background_compile_workers(self) -> None:
        self._check_acknowledged(
            "jit-background-compile-workers=3",
            "PYTHONJITBACKGROUNDCOMPILEWORKERS=3",
            "cinderx-jit-background-compile-workers",
            "CINDERX_JIT_BACKGROUND_COMPILE_WORKERS",
        )

    def test_background_compile_workers_default(self) -> None:
        source = textwrap.dedent(
            """\
            import cinderx.jit as jit

            assert jit.get_background_compile_workers() == 2
            print("CHILD_OK")
            """
        )

        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)

        self._check_both_forms(
            "cinderx-jit-background-compile-workers=2",
            "CINDERX_JIT_BACKGROUND_COMPILE_WORKERS=2",
            ["-c", source],
            check,
        )
        # Without the option, the default is also 2.
        check(self._run(["-c", source]))

    # Generator allocation options.

    def test_gen_free_list_entry_count(self) -> None:
        self._check_acknowledged(
            "cinderx-jit-gen-free-list-entry-count=16",
            "CINDERX_JIT_GEN_FREE_LIST_ENTRY_COUNT=16",
            "cinderx-jit-gen-free-list-entry-count",
            "CINDERX_JIT_GEN_FREE_LIST_ENTRY_COUNT",
        )

    def test_gen_free_list_entry_size(self) -> None:
        self._check_acknowledged(
            "cinderx-jit-gen-free-list-entry-size=1024",
            "CINDERX_JIT_GEN_FREE_LIST_ENTRY_SIZE=1024",
            "cinderx-jit-gen-free-list-entry-size",
            "CINDERX_JIT_GEN_FREE_LIST_ENTRY_SIZE",
        )

    def test_gen_free_list_entry_count_limit(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(
                "Number of free-list entries for generators (10001) "
                "is too high (max: 10000)",
                proc.stderr,
            )
            self.assertNotIn(_OK, proc.stdout)

        self._check_both_forms(
            "cinderx-jit-gen-free-list-entry-count=10001",
            "CINDERX_JIT_GEN_FREE_LIST_ENTRY_COUNT=10001",
            ["-c", _HELLO],
            check,
        )

    def test_gen_free_list_entry_size_limit(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(
                "Size of a free-list entry for generators (65537) "
                "is too high (max: 65536)",
                proc.stderr,
            )
            self.assertNotIn(_OK, proc.stdout)

        self._check_both_forms(
            "cinderx-jit-gen-free-list-entry-size=65537",
            "CINDERX_JIT_GEN_FREE_LIST_ENTRY_SIZE=65537",
            ["-c", _HELLO],
            check,
        )

    def test_all_static_functions(self) -> None:
        self._check_acknowledged(
            "jit-all-static-functions",
            "PYTHONJITALLSTATICFUNCTIONS",
            "cinderx-jit-all-static-functions",
            "CINDERX_JIT_ALL_STATIC_FUNCTIONS",
        )

    # JIT list options.

    def _write_jit_list_module(self, tmp_dir: str) -> Path:
        module = Path(tmp_dir) / "mod.py"
        module.write_text(_JIT_LIST_MODULE)
        return module

    def test_jit_list_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            module = self._write_jit_list_module(tmp_dir)
            jit_list = Path(tmp_dir) / "jitlist.txt"
            jit_list.write_text("__main__:sample\n")

            def check(proc: subprocess.CompletedProcess[str]) -> None:
                self._assert_ok(proc)
                self.assertIn("COMPILED", proc.stdout)

            self._check_both_forms(
                f"cinderx-jit-list-file={jit_list}",
                f"CINDERX_JIT_LIST_FILE={jit_list}",
                [str(module)],
                check,
            )

    def test_jit_list_wildcards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            module = self._write_jit_list_module(tmp_dir)
            jit_list = Path(tmp_dir) / "jitlist.txt"
            jit_list.write_text("__main__:*\n")
            args = ["-X", f"cinderx-jit-list-file={jit_list}", str(module)]

            def check(proc: subprocess.CompletedProcess[str]) -> None:
                self._assert_ok(proc)
                self.assertIn("COMPILED", proc.stdout)

            self._check_both_forms(
                "cinderx-jit-enable-jit-list-wildcards",
                "CINDERX_JIT_ENABLE_JIT_LIST_WILDCARDS",
                args,
                check,
            )

            # Without the option the wildcard is taken literally and matches
            # nothing.
            proc = self._run(args)
            self._assert_ok(proc)
            self.assertIn("NOT_COMPILED", proc.stdout)

    def test_jit_list_match_line_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            module = self._write_jit_list_module(tmp_dir)

            matching = Path(tmp_dir) / "matching.txt"
            matching.write_text(f"sample@{module}:{_SAMPLE_LINENO}\n")
            stale = Path(tmp_dir) / "stale.txt"
            stale.write_text(f"sample@{module}:{_SAMPLE_LINENO + 100}\n")

            def check(proc: subprocess.CompletedProcess[str]) -> None:
                self._assert_ok(proc)
                self.assertIn("COMPILED", proc.stdout)

            self._check_both_forms(
                "cinderx-jit-list-match-line-numbers",
                "CINDERX_JIT_LIST_MATCH_LINE_NUMBERS",
                ["-X", f"cinderx-jit-list-file={matching}", str(module)],
                check,
            )

            # A stale line number only matters when the option is on.
            proc = self._run(
                [
                    "-X",
                    "cinderx-jit-list-match-line-numbers",
                    "-X",
                    f"cinderx-jit-list-file={stale}",
                    str(module),
                ]
            )
            self._assert_ok(proc)
            self.assertIn("NOT_COMPILED", proc.stdout)

            proc = self._run(["-X", f"cinderx-jit-list-file={stale}", str(module)])
            self._assert_ok(proc)
            self.assertIn("COMPILED", proc.stdout)

    # Profiling options.

    @passIf(sys.platform == "win32", "Perf support is Linux-only")
    def test_perfmap(self) -> None:
        # The JIT always records its symbols in CPython's perf map; this option
        # additionally keeps the map open so it can be copied across a fork.
        # test_jit_perf_map.py covers the forking behavior itself.
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("Opened JIT perf-map file: /tmp/perf-", proc.stderr)

        self._check_both_forms(
            "cinderx-jit-perf-map",
            "CINDERX_JIT_PERF_MAP",
            ["-X", "cinderx-jit-debug", "-c", _COMPILE_SAMPLE],
            check,
        )

    @passIf(sys.platform == "win32", "Perf support is Linux-only")
    def test_perf_dumpdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:

            def check(proc: subprocess.CompletedProcess[str]) -> None:
                self._assert_ok(proc)
                dumps = list(Path(tmp_dir).glob("jit-*.dump"))
                self.assertNotEqual(dumps, [], f"no jitdump written to {tmp_dir}")
                for dump in dumps:
                    dump.unlink()

            self._check_both_forms(
                f"jit-dump-dir={tmp_dir}{os.sep}",
                f"JITDUMPDIR={tmp_dir}{os.sep}",
                ["-c", _COMPILE_SAMPLE],
                check,
            )

            self._check_both_forms(
                f"cinderx-jit-dump-dir={tmp_dir}{os.sep}",
                f"CINDERX_JIT_DUMP_DIR={tmp_dir}{os.sep}",
                ["-c", _COMPILE_SAMPLE],
                check,
            )

    @passIf(sys.platform == "win32", "Requres _testinternalcapi")
    def test_pep523_only(self) -> None:
        # In PEP 523-only mode the function's vectorcall is still replaced
        # with the compiled entry point, but that entry point sends calls
        # through another frame evaluator once one is installed, so the
        # evaluator sees the frame. Background compilation is off so the
        # compile is synchronous.
        source = textwrap.dedent(
            f"""\
            import _testinternalcapi
            import cinderx.jit as jit


            def sample(x):
                return x + 1


            jit.enable()
            jit.compile_after_n_calls(0)
            for _ in range(10):
                assert sample(1) == 2
            assert jit.is_jit_compiled(sample)

            seen = []
            _testinternalcapi.set_eval_frame_record(seen)
            try:
                assert sample(1) == 2
            finally:
                _testinternalcapi.set_eval_frame_default()
            print("HOOKED" if "sample" in seen else "BYPASSED")
            print({_OK!r})
            """
        )
        env_extra = {
            "CINDERX_JIT_BACKGROUND_COMPILE": "0",
            "CINDERX_JIT_DUMP_HIR": "1",
        }

        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self._assert_ok(proc)
            self.assertIn("HOOKED", proc.stdout)
            self.assertIn("Initial HIR for __main__:sample", proc.stderr)

        with self.subTest(form="-X cinderx-pep523-only"):
            check(self._run(["-X", "cinderx-pep523-only", "-c", source], env_extra))

        with self.subTest(form="$CINDERX_PEP523_ONLY"):
            check(
                self._run(
                    ["-c", source],
                    {"CINDERX_PEP523_ONLY": "1", **env_extra},
                )
            )

    def test_invalid_code_size_does_not_abort(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self.assertGreater(proc.returncode, 0, proc.stderr)
            self.assertIn("Invalid unsigned integer", proc.stderr)
            self.assertNotIn(_OK, proc.stdout)

        self._check_both_forms(
            "cinderx-jit-max-code-size=1T",
            "CINDERX_JIT_MAX_CODE_SIZE=1T",
            ["-c", _HELLO],
            check,
        )

    def test_invalid_attr_cache_size_does_not_abort(self) -> None:
        def check(proc: subprocess.CompletedProcess[str]) -> None:
            self.assertGreater(proc.returncode, 0, proc.stderr)
            self.assertIn("must be between 1 and 16", proc.stderr)
            self.assertNotIn(_OK, proc.stdout)

        for size in (0, 17, (1 << 32) + 1):
            self._check_both_forms(
                f"cinderx-jit-attr-cache-size={size}",
                f"CINDERX_JIT_ATTR_CACHE_SIZE={size}",
                ["-c", _HELLO],
                check,
            )

    @unittest.skipUnless(os.name == "posix", "requires surrogateescaped argv")
    def test_undecodable_unrelated_x_option_is_ignored(self) -> None:
        self._assert_ok(self._run(["-X", "other-\udcff", "-c", _COMPILE_SAMPLE]))

    @unittest.skipUnless(os.name == "posix", "requires surrogateescaped argv")
    def test_undecodable_jit_x_option_value_does_not_abort(self) -> None:
        proc = self._run(["-X", "cinderx-jit-max-code-size=\udcff", "-c", _HELLO])
        self.assertGreater(proc.returncode, 0, proc.stderr)
        self.assertIn("UnicodeEncodeError", proc.stderr)
        self.assertNotIn(_OK, proc.stdout)

    def test_print_hir_without_retained_hir_does_not_abort(self) -> None:
        source = _COMPILE_SAMPLE + textwrap.dedent("""\
            import _cinderx

            try:
                _cinderx.print_hir(sample)
            except RuntimeError as exc:
                assert "HIR was not retained" in str(exc), str(exc)
            else:
                raise AssertionError("expected a missing HIR error")
            assert sample(41) == 42
            """)
        self._assert_ok(self._run(["-X", "cinderx-jit-debug=0", "-c", source]))

    # Help.

    def test_help(self) -> None:
        # jit-help prints the option list and stops the interpreter from
        # starting up, so the child's body never runs.  It has no environment
        # variable equivalent.
        proc = self._run(["-X", "cinderx-jit-help", "-c", _HELLO])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("-X opt : set Cinder JIT-specific option.", proc.stdout)
        self.assertNotIn(_OK, proc.stdout)


if __name__ == "__main__":
    unittest.main()
