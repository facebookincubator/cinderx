# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Benchmark the per-call cost of JIT-compiled function entry and exit.

Each workload calls a small JIT-compiled function in a tight loop from a
JIT-compiled driver. The callee is passed to the driver as an argument so the
inliner cannot remove the call, which keeps the callee's prologue and epilogue
(including Python frame setup and teardown) on the measured path.

Workloads:

* ``leaf-identity``: returns an argument; isolates entry and exit cost.
* ``leaf-int``: exact-int arithmetic, no calls.
* ``leaf-float``: exact-float arithmetic, no calls.
* ``leaf-loop``: a short loop, so the callee also runs eval-breaker checks.
* ``inline-chain``: the callee inlines two smaller functions.
* ``leaf-raise``: the callee raises and handles ZeroDivisionError once every 64
  calls, so a fraction of calls deopt.

The remaining workloads make one call that isn't inlined, so the callee can run
arbitrary code while the function being measured is active. Python callees
contain an import statement that never runs, which keeps the inliner from
inlining them:

* ``call-python``: calls a Python function.
* ``call-builtin``: calls a builtin function.
* ``call-method``: calls a method on an instance.
* ``call-property``: reads a property.
* ``call-module-attr``: calls a builtin function through a module attribute.

Results are median nanoseconds per callee call.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Callable, cast

import cinderx.jit


DEFAULT_LOOPS: int = 1_000_000
DEFAULT_WARMUP_LOOPS: int = 5_000

CALLS_PER_LOOP: int = 8

# The driver unrolls its call so the loop's own overhead is amortized. The
# first argument is a small constant, so integer workloads stay within the
# small-int cache and don't allocate.
DRIVER_SOURCE: str = (
    "def driver(f, n, b):\n"
    "    acc = b\n"
    "    i = 0\n"
    "    while i < n:\n"
    + "".join("        acc = f(3, acc)\n" for _ in range(CALLS_PER_LOOP))
    + "        i += 1\n"
    "    return acc\n"
)


@dataclass(frozen=True)
class Workload:
    name: str
    description: str
    source: str
    # Functions to compile in addition to `leaf` and `driver`, as dotted paths
    # from the workload's namespace.
    helpers: tuple[str, ...] = ()


WORKLOADS: dict[str, Workload] = {
    w.name: w
    for w in (
        Workload(
            "leaf-identity",
            "returns an argument",
            """
def leaf(a, b):
    return b
""",
        ),
        Workload(
            "leaf-int",
            "exact-int arithmetic, no calls",
            """
def leaf(a, b):
    return (a * 3 + b) & 0x7F
""",
        ),
        Workload(
            "leaf-float",
            "exact-float arithmetic, no calls",
            """
def leaf(a, b):
    return (b * 0.5 + 1.5) * 0.75
""",
        ),
        Workload(
            "leaf-loop",
            "short loop with eval-breaker checks",
            """
def leaf(a, b):
    i = 0
    acc = b
    while i < 4:
        acc = (acc + a + i) & 0x7F
        i += 1
    return acc
""",
        ),
        Workload(
            "inline-chain",
            "callee inlines two smaller functions",
            """
def inner(a):
    return a + 1

def mid(a):
    return inner(a) * 2

def leaf(a, b):
    return (mid(a) + b) & 0x7F
""",
            helpers=("inner", "mid"),
        ),
        Workload(
            "leaf-raise",
            "raises and handles ZeroDivisionError every 64 calls",
            """
def leaf(a, b):
    try:
        return (b + 1) & 0x7F if b & 63 else (b + 1) // (b & 63)
    except ZeroDivisionError:
        return b + 1
""",
        ),
        Workload(
            "call-python",
            "calls a Python function",
            """
def helper(x):
    if x is None:
        import sys
    return x + 1

def leaf(a, b):
    return helper(b) & 0x7F
""",
            helpers=("helper",),
        ),
        Workload(
            "call-builtin",
            "calls a builtin function",
            """
def leaf(a, b):
    return max(a, b) & 0x7F
""",
        ),
        Workload(
            "call-method",
            "calls a method on an instance",
            """
class C:
    def method(self, x):
        if x is None:
            import sys
        return x + 1

obj = C()

def leaf(a, b):
    return obj.method(b) & 0x7F
""",
            helpers=("C.method",),
        ),
        Workload(
            "call-property",
            "reads a property",
            """
class C:
    @property
    def value(self):
        if self is None:
            import sys
        return 1

obj = C()

def leaf(a, b):
    return (obj.value + b) & 0x7F
""",
            helpers=("C.value",),
        ),
        Workload(
            "call-module-attr",
            "calls a builtin function through a module attribute",
            """
import operator

def leaf(a, b):
    return operator.add(a, b) & 0x7F
""",
        ),
    )
}


def _resolve(namespace: dict[str, object], path: str) -> Callable[..., object]:
    head, *rest = path.split(".")
    obj = namespace[head]
    for name in rest:
        obj = getattr(obj, name)
    if isinstance(obj, property):
        obj = obj.fget
    return cast(Callable[..., object], obj)


@dataclass(frozen=True)
class Benchmark:
    workload: Workload
    driver: Callable[[Callable[[int, object], object], int, object], object]
    leaf: Callable[[int, object], object]
    initial: object


def _initial_value(workload: Workload) -> object:
    return 1.0 if workload.name == "leaf-float" else 1


def build_benchmark(workload: Workload, warmup_loops: int) -> Benchmark:
    namespace: dict[str, object] = {"__name__": f"frame_overhead_{workload.name}"}
    source = DRIVER_SOURCE + workload.source
    exec(compile(source, f"<frame_overhead:{workload.name}>", "exec"), namespace)
    driver = cast(
        Callable[[Callable[[int, object], object], int, object], object],
        namespace["driver"],
    )
    leaf = cast(Callable[[int, object], object], namespace["leaf"])
    initial = _initial_value(workload)

    # Run interpreted first so the interpreter's specializations give the JIT
    # type information to compile against.
    driver(leaf, warmup_loops, initial)

    if cinderx.jit.is_enabled():
        names = ("driver", "leaf", *workload.helpers)
        for name in names:
            fn = _resolve(namespace, name)
            if not cinderx.jit.force_compile(fn):
                raise RuntimeError(f"JIT refused to compile {name}")
    return Benchmark(workload, driver, leaf, initial)


def _deopt_count() -> int:
    stats = cinderx.jit.get_and_clear_runtime_stats()
    deopts = stats.get("deopt", [])
    if not isinstance(deopts, list):
        return 0
    count = 0
    for deopt in deopts:
        if not isinstance(deopt, dict):
            continue
        integers = deopt.get("int", {})
        if isinstance(integers, dict):
            value = integers.get("count", 0)
            if isinstance(value, int):
                count += value
    return count


def run(
    benchmark: Benchmark, loops: int, warmup_loops: int, repeat: int
) -> tuple[list[float], object, int]:
    benchmark.driver(benchmark.leaf, warmup_loops, benchmark.initial)
    cinderx.jit.clear_runtime_stats()
    gc.collect()

    samples: list[float] = []
    checksum: object = None
    for _ in range(repeat):
        start = time.perf_counter()
        checksum = benchmark.driver(benchmark.leaf, loops, benchmark.initial)
        elapsed = time.perf_counter() - start
        samples.append(elapsed / (loops * CALLS_PER_LOOP) * 1e9)
    return samples, checksum, _deopt_count()


def _frame_mode(fn: object) -> str:
    get_mode = getattr(cinderx.jit, "_get_frame_mode", None)
    if get_mode is None:
        return "n/a"
    return str(get_mode(fn))


def print_result(
    benchmark: Benchmark,
    loops: int,
    samples: list[float],
    checksum: object,
    deopts: int,
) -> None:
    leaf = benchmark.leaf
    compiled = cinderx.jit.is_jit_compiled(leaf)
    median = statistics.median(samples)
    print(f"\nworkload={benchmark.workload.name}", file=sys.stderr)
    print(f"  {benchmark.workload.description}", file=sys.stderr)
    print(f"  loops={loops} runs={len(samples)}", file=sys.stderr)
    print(f"  run times: {[f'{s:.2f}ns' for s in samples]}", file=sys.stderr)
    details = f"compiled={compiled} deopts={deopts} checksum={checksum}"
    if compiled:
        details += (
            f" stack_size={cinderx.jit.get_compiled_stack_size(leaf)}"
            f" spill_size={cinderx.jit.get_compiled_spill_stack_size(leaf)}"
            f" code_size={cinderx.jit.get_compiled_size(leaf)}"
            f" inlined={cinderx.jit.get_num_inlined_functions(leaf)}"
            f" driver_inlined="
            f"{cinderx.jit.get_num_inlined_functions(benchmark.driver)}"
            f" frame_mode={_frame_mode(leaf)}"
        )
    print(f"  median: {median:.2f} ns/call {details}", file=sys.stderr)
    print(f"result: {benchmark.workload.name} {median:.4f}", file=sys.stderr)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "iterations",
        nargs="?",
        type=_positive_int,
        default=5,
        help="number of timed samples per workload (default: 5)",
    )
    parser.add_argument(
        "--workload",
        choices=tuple(WORKLOADS),
        action="append",
        help="run only this workload (may be repeated)",
    )
    parser.add_argument("--loops", type=_positive_int, default=DEFAULT_LOOPS)
    parser.add_argument(
        "--warmup-loops", type=_positive_int, default=DEFAULT_WARMUP_LOOPS
    )
    parser.add_argument("--list", action="store_true", help="list workload names")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        for name, workload in WORKLOADS.items():
            print(f"{name:<16} {workload.description}")
        return

    print(
        f"Python {sys.version.split()[0]} CinderX JIT enabled={cinderx.jit.is_enabled()}",
        file=sys.stderr,
    )
    names = args.workload or list(WORKLOADS)
    for name in names:
        benchmark = build_benchmark(WORKLOADS[name], args.warmup_loops)
        samples, checksum, deopts = run(
            benchmark, args.loops, args.warmup_loops, args.iterations
        )
        print_result(benchmark, args.loops, samples, checksum, deopts)


if __name__ == "__main__":
    main()
