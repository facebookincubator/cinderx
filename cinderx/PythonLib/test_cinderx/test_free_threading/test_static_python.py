# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Free-threaded tests for Static Python runtime state shared between
threads."""

import subprocess
import sys
import unittest

from cinderx.test_support import FREE_THREADING_BUILD, passUnless, subprocess_env

_LOADER = """\
import ast, builtins, sys, threading, time
from cinderx.compiler.static import StaticCodeGenerator
from cinderx.compiler.static.compiler import Compiler
from cinderx.compiler.strict.common import FIXED_MODULES
from cinderx.compiler.strict.loader import init_static_python
from cinderx.compiler.strict.runtime import set_freeze_enabled

init_static_python()
set_freeze_enabled(False)


def load(src):
    code = Compiler(StaticCodeGenerator).compile(
        "spmod", "spmod.py", ast.parse(src), src, 0
    )
    mod = type(sys)("spmod")
    d = mod.__dict__
    d["<builtins>"] = builtins.__dict__
    d["<fixed-modules>"] = FIXED_MODULES
    sys.modules["spmod"] = mod
    exec(code, d)
    return mod
"""

# Threads resolve the same types for the first time at once, then the module
# they come from is removed, which drops them from the type cache.
_FIRST_TYPE_RESOLUTIONS = """\
CLASSES = 50
THREADS = 8
for _ in range(5):
    m = load("from __static__ import cast\\n" + "".join(f'''
class B{i}:
    pass
def cast{i}(x: object) -> B{i}:
    return cast(B{i}, x)
''' for i in range(CLASSES)))
    barrier = threading.Barrier(THREADS)

    def worker():
        for i in range(CLASSES):
            b = getattr(m, f"B{i}")()
            cast_b = getattr(m, f"cast{i}")
            barrier.wait()
            assert cast_b(b) is b

    threads = [threading.Thread(target=worker) for _ in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    del sys.modules["spmod"]
print("done")
"""


@passUnless(FREE_THREADING_BUILD, "Needs threads that run concurrently")
class StaticPythonThreadsTest(unittest.TestCase):
    def run_child(self, code: str) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", _LOADER + code],
            capture_output=True,
            encoding="utf-8",
            # Freed memory is filled, so that a use after free crashes.
            env={**subprocess_env(), "PYTHONMALLOC": "debug"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "done\n")

    def test_concurrent_first_type_resolutions(self) -> None:
        self.run_child(_FIRST_TYPE_RESOLUTIONS)
