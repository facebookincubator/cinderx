# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Free-threaded test for static calls of methods overridden on an instance."""

import ctypes
import subprocess
import sys
import unittest

from cinderx.test_support import FREE_THREADING_BUILD, passUnless, subprocess_env

_TSAN_BUILD: bool = sys.platform != "win32" and hasattr(
    ctypes.CDLL(None), "__tsan_init"
)

# Threads rebind a method on an instance of a non-static subclass of a static
# class, or replace the instance's whole __dict__, while other threads call it
# from static code.
_CALL_WHILE_REBINDING = """\
import ast, builtins, sys, threading, time
from cinderx.compiler.static import StaticCodeGenerator
from cinderx.compiler.static.compiler import Compiler
from cinderx.compiler.strict.common import FIXED_MODULES
from cinderx.compiler.strict.loader import init_static_python

init_static_python()
src = '''
class C:
    def m(self, x: int) -> int:
        return 0

def f(c: C) -> int:
    return c.m(1)
'''
code = Compiler(StaticCodeGenerator).compile("m", "m.py", ast.parse(src), src, 0)
mod = type(sys)("m")
mod.__dict__["<builtins>"] = builtins.__dict__
mod.__dict__["<fixed-modules>"] = FIXED_MODULES
sys.modules["m"] = mod
exec(code, mod.__dict__)


class D(mod.C):
    pass


d = D()
d.m = lambda x: 2
stop = threading.Event()


def rebind():
    while not stop.is_set():
        d.m = lambda x: 2


def replace_dict():
    while not stop.is_set():
        d.__dict__ = {"m": lambda x: 2}


def call():
    while not stop.is_set():
        assert mod.f(d) == 2


threads = [threading.Thread(target=rebind) for _ in range(2)]
threads += [threading.Thread(target=replace_dict)]
threads += [threading.Thread(target=call) for _ in range(4)]
for t in threads:
    t.start()
time.sleep(2)
stop.set()
for t in threads:
    t.join()
print("done")
"""


@passUnless(FREE_THREADING_BUILD, "Needs threads that run concurrently")
class StaticInstanceOverrideTest(unittest.TestCase):
    def test_call_while_rebinding_on_instance(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", _CALL_WHILE_REBINDING],
            capture_output=True,
            encoding="utf-8",
            env={**subprocess_env(), "PYTHONMALLOC": "debug"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "done\n")
        self.assertNotIn("Exception in thread", proc.stderr)
        # The dict replacement race only shows as a ThreadSanitizer report,
        # which does not change the exit code.
        if _TSAN_BUILD:
            self.assertNotIn("ThreadSanitizer", proc.stderr)
