# Copyright (c) Meta Platforms, Inc. and affiliates.

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from cinderx.test_support import ENCODING, subprocess_env


class BackgroundCompileLinuxTest(unittest.TestCase):
    def test_background_compile_multiple_workers(self) -> None:
        """Raising the worker count grows the pool on the next scheduled
        compile, and the grown pool compiles every queued function.

        Calls only trigger lazy compiles under jit-all, so this runs
        out-of-process.  The workers are native threads, so their names are
        read from ``/proc`` rather than from ``threading.enumerate()``.
        """
        if not Path("/proc/self/task").is_dir():
            self.skipTest("requires /proc task names")

        code = textwrap.dedent("""
            import time
            from pathlib import Path

            import cinderx.jit

            def worker_names():
                names = set()
                for task_dir in Path("/proc/self/task").iterdir():
                    try:
                        name = (task_dir / "comm").read_text().strip()
                    except OSError:
                        continue
                    if name.startswith("bg_compile_"):
                        names.add(name)
                return names

            cinderx.jit.background_compile(True)
            cinderx.jit.background_compile_workers(4)

            body = "\\n".join(f"    x = x + {i} * 3 - {i}" for i in range(200))
            expected = sum(3 * i - i for i in range(200))
            funcs = []
            for index in range(8):
                namespace = {}
                exec(f"def func_{index}(x):\\n{body}\\n    return x\\n", namespace)
                funcs.append(namespace[f"func_{index}"])

            for func in funcs:
                assert func(1) == 1 + expected

            seen = set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                seen = worker_names()
                if len(seen) >= 4:
                    break
                time.sleep(0.005)
            assert len(seen) >= 4, f"expected >=4 background compile threads, saw {seen}"

            cinderx.jit.wait_for_background_compiles()
            for func in funcs:
                assert cinderx.jit.is_jit_compiled(func), func
                assert func(2) == 2 + expected
            """)

        with tempfile.TemporaryDirectory() as tmp_dir:
            test_file = Path(tmp_dir) / "mod.py"
            test_file.write_text(code, encoding=ENCODING)
            subprocess.run(
                [sys.executable, "-X", "cinderx-jit-all", str(test_file)],
                check=True,
                env=subprocess_env(),
            )
