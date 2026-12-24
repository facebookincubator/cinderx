# Copyright (c) Meta Platforms, Inc. and affiliates.

import signal
import sys
import traceback
import types
import typing
import unittest

import cinderx
import cinderx.jit
from cinderx.jit import jit_suppress
from cinderx.test_support import (
    failUnlessJITCompiled,
    FREE_THREADING_BUILD,
    passIf,
    passUnless,
    run_in_fresh_process,
    skip_test_if_oss,
)

try:
    import _testinternalcapi
except ImportError:
    _testinternalcapi = None

INLINER: bool = cinderx.jit.is_hir_inliner_enabled()

# Cold-call pruning ranks callsites by interpreted call counts, so the tests for
# it need to warm functions up in the interpreter before compiling.  If the
# runtime is configured to auto-compile functions by call count, those calls
# stop being counted and the setup can't be established, so skip in that case.
AUTO_COMPILES: bool = cinderx.jit.get_compile_after_n_calls() is not None


def firstlineno(func):
    return func.__code__.co_firstlineno


def first_closure_cell(func: object) -> types.CellType:
    assert isinstance(func, types.FunctionType)
    closure = func.__closure__
    assert closure is not None
    return closure[0]


@failUnlessJITCompiled
def func_to_be_inlined(x, y):
    return x + y


@failUnlessJITCompiled
def func_with_defaults(x=1, y=2):
    return x + y


@failUnlessJITCompiled
def func_with_varargs(x, *args):
    return x


@failUnlessJITCompiled
def func_with_varargs_sum(x, *args):
    return x + sum(args)


@failUnlessJITCompiled
def func():
    a = func_to_be_inlined(2, 3)
    b = func_with_defaults()
    c = func_with_varargs(1, 2, 3)
    return a + b + c


@failUnlessJITCompiled
def func_calling_varargs():
    # Extra args are packed into the *args tuple; no extras means ().
    return func_with_varargs_sum(1, 2, 3) + func_with_varargs_sum(10)


@failUnlessJITCompiled
def leaf_with_defaults(x, y=10):
    return x + y


@failUnlessJITCompiled
def middle_calling_defaults(a):
    return leaf_with_defaults(a) + leaf_with_defaults(a, 1)


@failUnlessJITCompiled
def top_calling_middle():
    return middle_calling_defaults(5)


@failUnlessJITCompiled
def leaf_mutable_defaults(x, y=10):
    return x + y


@failUnlessJITCompiled
def mutate_leaf_defaults():
    leaf_mutable_defaults.__defaults__ = (20,)


@failUnlessJITCompiled
def middle_mutable_defaults(a):
    return leaf_mutable_defaults(a)


@failUnlessJITCompiled
def top_mutating_defaults():
    mutate_leaf_defaults()
    return middle_mutable_defaults(5)


@failUnlessJITCompiled
def mutate_complex_defaults():
    leaf_complex_defaults.__defaults__ = (5j,)


@failUnlessJITCompiled
def leaf_complex_defaults(x, y=1j):
    return x + y


@failUnlessJITCompiled
def middle_complex_defaults(a):
    return leaf_complex_defaults(a)


@failUnlessJITCompiled
def top_mutating_complex_defaults():
    mutate_complex_defaults()
    return middle_complex_defaults(2j)


# Module-level default so the callee below has an exact-bytearray default
# without a call in its signature (flake8-bugbear B008).
_XY_DEFAULT = bytearray(b"xy")


@failUnlessJITCompiled
def mutate_bytearray_defaults():
    leaf_bytearray_defaults.__defaults__ = (bytearray(b"zz"),)


@failUnlessJITCompiled
def leaf_bytearray_defaults(x, y=_XY_DEFAULT):
    return x + y


@failUnlessJITCompiled
def middle_bytearray_defaults(a):
    return leaf_bytearray_defaults(a)


@failUnlessJITCompiled
def top_mutating_bytearray_defaults():
    mutate_bytearray_defaults()
    return middle_bytearray_defaults(bytearray(b"ab"))


@failUnlessJITCompiled
def base_adder(a, b=5):
    return a + b


# Same code object as base_adder, different defaults. The callee preloader
# is keyed by code object, so both inlines below share whichever tuple was
# preloaded first; the other's func_defaults guard deopts at runtime.
second_adder = types.FunctionType(
    base_adder.__code__, base_adder.__globals__, "second_adder", (7,)
)


@failUnlessJITCompiled
def top_calling_shared_code():
    return base_adder(1) + second_adder(1)


@failUnlessJITCompiled
def leaf_with_kwargs(x, y, *, z):
    return x + y + z


@failUnlessJITCompiled
def top_calling_kwargs():
    return leaf_with_kwargs(1, y=2, z=3) + leaf_with_kwargs(z=30, x=10, y=20)


@failUnlessJITCompiled
def leaf_with_varkw(x, y, **kw):
    return (x, y, kw)


@failUnlessJITCompiled
def top_calling_varkw():
    # Excess keywords land in **kw; a fully-bound call leaves it empty.
    return (
        leaf_with_varkw(1, 2, z=3, w=4),
        leaf_with_varkw(1, y=2),
    )


@failUnlessJITCompiled
def leaf_posonly_varkw(x, /, **kw):
    return (x, kw)


@failUnlessJITCompiled
def top_calling_posonly_kw():
    # x is positional-only; passing it by keyword raises TypeError, so this
    # call cannot be inlined.
    return leaf_posonly_varkw(x=1)


@failUnlessJITCompiled
def top_calling_partial_kwargs():
    # z is missing and has no default, so this call cannot be inlined.
    return leaf_with_kwargs(1, y=2)


@failUnlessJITCompiled
def outer_with_cell(n):
    # x is a cellvar of the callee (captured by inner). The MAKE_CELL rides
    # along on the inlined body; inner() itself stays a regular call.
    x = n * 2

    def inner():
        return x + 1

    return inner()


@failUnlessJITCompiled
def top_calling_cellvar():
    return outer_with_cell(5)


# Published by the makers below. Initialized so the names exist at import
# time; each test recreates its closure and (re)compiles its top, at which
# point the callee's code preloads from the global and the calls inline.
saved_adder = None
saved_counter = None


@failUnlessJITCompiled
def make_adder():
    x = 100

    def adder(y):
        return x + y

    global saved_adder
    saved_adder = adder


def top_calling_adder():
    return saved_adder(10) + saved_adder(20)


@failUnlessJITCompiled
def make_counter():
    count = 0

    def bump():
        nonlocal count
        count += 1
        return count

    global saved_counter
    saved_counter = bump


def top_calling_counter():
    return saved_counter() + saved_counter()


saved_frame_peeker = None


@failUnlessJITCompiled
def make_frame_peeker():
    x = 100

    def peek():
        return sys._getframe() if x else None

    global saved_frame_peeker
    saved_frame_peeker = peek


def top_calling_frame_peeker():
    return saved_frame_peeker()


@failUnlessJITCompiled
def get_stack():
    z = 1 + 1  # noqa: F841
    stack = traceback.extract_stack()
    return stack


@failUnlessJITCompiled
def get_stack_twice():
    stacks = []
    stacks.append(get_stack())
    stacks.append(get_stack())
    return stacks


@failUnlessJITCompiled
def get_stack2():
    z = 2 + 2  # noqa: F841
    stack = traceback.extract_stack()
    return stack


@failUnlessJITCompiled
def get_caller_line():
    return sys._getframe(1).f_lineno


@failUnlessJITCompiled
def get_caller_line_twice():
    first = get_caller_line()
    second = get_caller_line()
    return first, second


@failUnlessJITCompiled
def get_stack_siblings():
    return [get_stack(), get_stack2()]


@failUnlessJITCompiled
def get_stack_multi():
    stacks = []
    stacks.append(traceback.extract_stack())
    z = 1 + 1  # noqa: F841
    stacks.append(traceback.extract_stack())
    return stacks


@failUnlessJITCompiled
def call_get_stack_multi():
    x = 1 + 1  # noqa: F841
    return get_stack_multi()


@failUnlessJITCompiled
def func_with_defaults_that_will_change(x=1, y=2):
    return x + y


@failUnlessJITCompiled
def change_defaults():
    func_with_defaults_that_will_change.__defaults__ = (4, 5)


@failUnlessJITCompiled
def func_that_change_defaults():
    change_defaults()
    return func_with_defaults_that_will_change()


def add(a: int, b: int) -> int:
    return a + b


def multiply(a: int, b: int) -> int:
    # Manual loop to avoid overhead of range object.
    prod = 0
    i = 0
    while i < b:
        prod = add(prod, a)
        i += 1
    return prod


def fused_multiply_add(a: int, b: int, c: int) -> int:
    return add(multiply(a, b), c)


def chain_leaf(x: int) -> int:
    return x + 1


def chain_mid(x: int) -> int:
    return chain_leaf(x) + 1


def chain_top(x: int) -> int:
    return chain_mid(x) + 1


def call_chain(x: int) -> int:
    return chain_top(x)


def fact(n: int) -> int:
    if n <= 1:
        return 1
    return n * fact(n - 1)


def is_even(n: int) -> bool:
    if n == 0:
        return True
    return is_odd(n - 1)


def is_odd(n: int) -> bool:
    if n == 0:
        return False
    return is_even(n - 1)


# Functions for the cold-call pruning tests.  `hot_callee` is called on every
# invocation of the caller while `cold_callee` is called rarely, so the call to
# cold_callee is a cold callsite that should be pruned.
def hot_callee(x: int) -> int:
    return x + 1


def cold_callee(x: int) -> int:
    return x + 2


def caller_with_cold_call(x: int, take_cold: bool) -> int:
    result = hot_callee(x)
    if take_cold:
        result += cold_callee(x)
    return result


# Functions for pruning a cold call discovered transitively.  `warm_branch` is
# hot and gets inlined into its caller; the call to `cold_leaf` lives inside
# `warm_branch`, so it is only discovered (and must be pruned) at a deeper inline
# depth.
def cold_leaf(x: int) -> int:
    return x + 1


def warm_branch(x: int, take_cold: bool) -> int:
    total = x
    if take_cold:
        total += cold_leaf(x)
    return total


def caller_of_warm_branch(x: int, take_cold: bool) -> int:
    return warm_branch(x, take_cold) + 1


# Regression model for a JIT inliner crash.  `flag_set_loop` is a `while True:` loop
# whose only exit is the KeyError raised by the lookup.  There is no reachable `return`
# inside the loop so when it is inlined its merged exit block has no predecessors and is
# unreachable.  The inliner used to run CopyPropagation and CleanCFG over that stale
# block (left behind because it can't be removed during the inlining loop), which
# dereferenced freed instructions and crashed.
_FLAG_VALUES = {"a": 1, "b": 2, "i": 4, "L": 8}
_LOCALE = 8
_GLOBAL = 16


class FlagSource:
    def __init__(self, chars: str) -> None:
        self._chars = chars
        self.pos = 0

    def get(self) -> str:
        ch = self._chars[self.pos]
        self.pos += 1
        return ch

    def match(self, ch: str) -> bool:
        if self.pos < len(self._chars) and self._chars[self.pos] == ch:
            self.pos += 1
            return True
        return False


class FlagInfo:
    inline_locale: bool = False


def flag_set_loop(source: FlagSource) -> int:
    flags = 0
    saved_pos = 0
    try:
        while True:
            saved_pos = source.pos
            ch = source.get()
            flags |= _FLAG_VALUES[ch]
    except KeyError:
        source.pos = saved_pos
    return flags


def parse_flags(source: FlagSource, info: FlagInfo) -> tuple[int, int]:
    flags_on = flag_set_loop(source)
    if source.match("-"):
        flags_off = flag_set_loop(source)
        if not flags_off:
            raise ValueError("no flags after '-'")
    else:
        flags_off = 0
    if flags_on & _LOCALE:
        info.inline_locale = True
    return flags_on, flags_off


def parse_flags_subpattern(source: FlagSource, info: FlagInfo) -> tuple[int, int]:
    flags_on, flags_off = parse_flags(source, info)
    if flags_off & _GLOBAL:
        raise ValueError("cannot turn off global flag")
    if flags_on & flags_off:
        raise ValueError("flag turned on and off")
    flags_on &= ~_GLOBAL
    return flags_on, flags_off


class _ExactMethodTarget:
    __slots__ = ()

    def method(self, x: int) -> int:
        return x + 1


_EXACT_METHOD_INSTANCE = _ExactMethodTarget()


def call_method_on_exact_global_instance(x: int) -> int:
    return _EXACT_METHOD_INSTANCE.method(x)


class _CustomGetattributeTarget:
    __slots__ = ()

    def method(self, x: int) -> int:
        return x + 1

    def __getattribute__(self, name: str):
        if name == "method":
            return lambda x: x + 2
        return object.__getattribute__(self, name)


_CUSTOM_GETATTRIBUTE_INSTANCE = _CustomGetattributeTarget()


def call_method_with_custom_getattribute(x: int) -> int:
    return _CUSTOM_GETATTRIBUTE_INSTANCE.method(x)


class _StaticMethodTarget:
    __slots__ = ()

    @staticmethod
    def method(x: int) -> int:
        return x + 3


_STATIC_METHOD_INSTANCE = _StaticMethodTarget()


def call_staticmethod_on_exact_global_instance(x: int) -> int:
    return _STATIC_METHOD_INSTANCE.method(x)


class _ClassMethodTarget:
    __slots__ = ()

    @classmethod
    def method(cls, x: int) -> int:
        return x + 4


_CLASS_METHOD_INSTANCE = _ClassMethodTarget()


def call_classmethod_on_exact_global_instance(x: int) -> int:
    return _CLASS_METHOD_INSTANCE.method(x)


class _CallableDescriptor:
    def __get__(self, instance, owner):
        return lambda x: x + 5


class _DescriptorTarget:
    __slots__ = ()

    method = _CallableDescriptor()


_DESCRIPTOR_INSTANCE = _DescriptorTarget()


def call_descriptor_on_exact_global_instance(x: int) -> int:
    return _DESCRIPTOR_INSTANCE.method(x)


class _ClassDeleteTarget:
    __slots__ = ()

    def method(self, x: int) -> int:
        return x + 6


_CLASS_DELETE_INSTANCE = _ClassDeleteTarget()


def call_method_before_class_delete(x: int) -> int:
    return _CLASS_DELETE_INSTANCE.method(x)


class _BaseMethodTarget:
    __slots__ = ()

    def method(self, x: int) -> int:
        return x + 7


class _SubclassMethodTarget(_BaseMethodTarget):
    __slots__ = ()


_SUBCLASS_METHOD_INSTANCE = _SubclassMethodTarget()


def call_inherited_method_on_subclass(x: int) -> int:
    return _SUBCLASS_METHOD_INSTANCE.method(x)


class _KwargsMethodTarget:
    __slots__ = ()

    def method(self, x: int, *, increment: int) -> int:
        return x + increment


_KWARGS_METHOD_INSTANCE = _KwargsMethodTarget()


def call_method_with_kwargs(x: int) -> int:
    return _KWARGS_METHOD_INSTANCE.method(x, increment=8)


class _CombinedDictMethodTarget:
    def method(self, x: int) -> int:
        return x + 1


_PREEXISTING_COMBINED_DICT_INSTANCE = _CombinedDictMethodTarget()
typing.cast(dict[object, object], _PREEXISTING_COMBINED_DICT_INSTANCE.__dict__)[0] = (
    None
)
_PREEXISTING_COMBINED_DICT_INSTANCE.__dict__["method"] = lambda x: x + 2


def call_preexisting_combined_dict_shadow(x: int) -> int:
    return _PREEXISTING_COMBINED_DICT_INSTANCE.method(x)


_POSTCOMPILE_COMBINED_DICT_INSTANCE = _CombinedDictMethodTarget()


def call_postcompile_combined_dict_shadow(x: int) -> int:
    return _POSTCOMPILE_COMBINED_DICT_INSTANCE.method(x)


class _ForeignSplitDictDonor:
    method: typing.Callable[[int], int]


_FOREIGN_SPLIT_DICT_DONOR = _ForeignSplitDictDonor()
_FOREIGN_SPLIT_DICT_DONOR.method = lambda x: x + 2
_FOREIGN_SPLIT_DICT_INSTANCE = _CombinedDictMethodTarget()
_FOREIGN_SPLIT_DICT_INSTANCE.__dict__ = _FOREIGN_SPLIT_DICT_DONOR.__dict__


def call_foreign_split_dict_shadow(x: int) -> int:
    return _FOREIGN_SPLIT_DICT_INSTANCE.method(x)


class _LyingContainsDict(dict[str, typing.Any]):
    contains_calls = 0

    def __contains__(self, key: object) -> bool:
        type(self).contains_calls += 1
        return False


_LYING_DICT_INSTANCE = _CombinedDictMethodTarget()
_LYING_DICT_INSTANCE.__dict__ = _LyingContainsDict(method=lambda x: x + 2)


def call_lying_dict_shadow(x: int) -> int:
    return _LYING_DICT_INSTANCE.method(x)


class _InlineValuesMethodTarget:
    def method(self, x: int) -> int:
        return x + 1


_PREEXISTING_INLINE_SHADOW_INSTANCE = _InlineValuesMethodTarget()
_PREEXISTING_INLINE_SHADOW_INSTANCE.method = lambda x: x + 2
_POSTCOMPILE_INLINE_SHADOW_INSTANCE = _InlineValuesMethodTarget()


def call_preexisting_inline_shadow(x: int) -> int:
    return _PREEXISTING_INLINE_SHADOW_INSTANCE.method(x)


def call_postcompile_inline_shadow(x: int) -> int:
    return _POSTCOMPILE_INLINE_SHADOW_INSTANCE.method(x)


class _FullSharedKeysMethodTarget:
    def __init__(self) -> None:
        self.attr_00 = 0
        self.attr_01 = 1
        self.attr_02 = 2
        self.attr_03 = 3
        self.attr_04 = 4
        self.attr_05 = 5
        self.attr_06 = 6
        self.attr_07 = 7
        self.attr_08 = 8
        self.attr_09 = 9
        self.attr_10 = 10
        self.attr_11 = 11
        self.attr_12 = 12
        self.attr_13 = 13
        self.attr_14 = 14
        self.attr_15 = 15
        self.attr_16 = 16
        self.attr_17 = 17
        self.attr_18 = 18
        self.attr_19 = 19
        self.attr_20 = 20
        self.attr_21 = 21
        self.attr_22 = 22
        self.attr_23 = 23
        self.attr_24 = 24
        self.attr_25 = 25
        self.attr_26 = 26
        self.attr_27 = 27
        self.attr_28 = 28
        self.attr_29 = 29

    def method(self, x: int) -> int:
        return x + 1


_FULL_SHARED_KEYS_INSTANCE = _FullSharedKeysMethodTarget()


def call_method_with_full_shared_keys(x: int) -> int:
    return _FULL_SHARED_KEYS_INSTANCE.method(x)


class _VarSizedMethodTarget(tuple):
    def method(self, x: int) -> int:
        return x + 1


_VAR_SIZED_METHOD_INSTANCE = _VarSizedMethodTarget((object(),))
_VAR_SIZED_METHOD_INSTANCE.method = lambda x: x + 2


def call_method_on_var_sized_instance(x: int) -> int:
    return _VAR_SIZED_METHOD_INSTANCE.method(x)


class _UnseededInlineMethodTarget:
    def method(self, x: int) -> int:
        return x + 1


_UNSEEDED_INLINE_METHOD_INSTANCE = _UnseededInlineMethodTarget()


def call_unseeded_inline_method(x: int) -> int:
    return _UNSEEDED_INLINE_METHOD_INSTANCE.method(x)


@failUnlessJITCompiled
def swappable_callee():
    return 1


@failUnlessJITCompiled
def swappable_callee_replacement():
    return 2


@failUnlessJITCompiled
def swappable_caller():
    return swappable_callee()


@failUnlessJITCompiled
def swappable_varargs_callee(x, *args):
    return x + len(args)


@failUnlessJITCompiled
def swappable_varargs_callee_replacement(x, *args):
    return x + 100


@failUnlessJITCompiled
def swappable_varargs_caller():
    return swappable_varargs_callee(1, 2, 3)


_LAZY_GLOBAL = [1]


@failUnlessJITCompiled
def lazy_global_callee():
    return _LAZY_GLOBAL


@failUnlessJITCompiled
def lazy_global_caller():
    return lazy_global_callee()


def nested_lazy_leaf():
    return 1


def nested_lazy_leaf_replacement():
    return 2


@failUnlessJITCompiled
def nested_lazy_inner():
    return nested_lazy_leaf()


@failUnlessJITCompiled
def nested_lazy_middle():
    return nested_lazy_inner()


@failUnlessJITCompiled
def nested_lazy_caller():
    return nested_lazy_middle()


def nested_cell_leaf():
    return 1


def nested_cell_leaf_replacement():
    return 2


@failUnlessJITCompiled
def nested_cell_inner(x):
    if False:

        def capture():
            return x

    return nested_cell_leaf()


@failUnlessJITCompiled
def nested_cell_middle(x):
    return nested_cell_inner(x)


@failUnlessJITCompiled
def nested_cell_caller():
    return nested_cell_middle(1)


def make_free_var_reader():
    y = 41

    @failUnlessJITCompiled
    def free_var_reader():
        return (y, _FREE_VAR_READER_GLOBAL)

    return free_var_reader


_FREE_VAR_READER_GLOBAL = 2
free_var_reader = make_free_var_reader()
_LAZY_AROUND_FREE_VAR_GLOBAL = [1]


# Inlines free_var_reader, which keeps its frame for its free variable, into a
# region that only deopts.
@failUnlessJITCompiled
def calls_free_var_reader():
    return (free_var_reader(), _LAZY_AROUND_FREE_VAR_GLOBAL)


@failUnlessJITCompiled
def calls_free_var_reader_caller():
    return calls_free_var_reader()


_NEVER_RETURNS_ERROR = ValueError("never returns")


# Raises without running other code, so its inlined region has no end.
@failUnlessJITCompiled
def never_returns():
    raise _NEVER_RETURNS_ERROR


# Inlines never_returns into a region that only deopts.
@failUnlessJITCompiled
def calls_never_returns(arg):
    if arg is not None:
        never_returns()
    return arg


@failUnlessJITCompiled
def calls_never_returns_caller(arg):
    return calls_never_returns(arg)


class _PendingWorkError(Exception):
    pass


# Specialized on ints, its inlined region only deopts. The loop adds a
# periodic check to the one on entry. Both start suppressed, so that the
# interpreter specializes them before they are compiled.
@jit_suppress
def count_to(n):
    i = 0
    while i < n:
        i += 1
    return i


@jit_suppress
def count_to_caller(n):
    return count_to(n)


# A callee whose globals differ from its caller's, so a frame materialized for
# it can be told apart from one built from the caller's function.
_LAZY_OTHER_GLOBALS: dict[str, typing.Any] = {"__name__": "lazy_other_globals"}
exec(
    "def lazy_other_globals_callee():\n    return _LAZY_OTHER_VALUE\n",
    _LAZY_OTHER_GLOBALS,
)
lazy_other_globals_callee = _LAZY_OTHER_GLOBALS["lazy_other_globals_callee"]


# The compiled function that lazy_other_globals_callee is lazily inlined into.
@failUnlessJITCompiled
def lazy_other_globals_caller():
    return lazy_other_globals_callee()


# Functions with many locals, so the stack space reserved for their
# interpreter frames is easy to see in the compiled stack size. The locals are
# never assigned at runtime; they only enlarge the frame.
_MANY_LOCALS = 64
_BIG_FRAMES: dict[str, typing.Any] = {"__name__": "big_frames"}
_BIG_VALUE = [1]
_BIG_FRAMES["_BIG_VALUE"] = _BIG_VALUE


def _big_frame_source(name: str, params: str, body: str, prefix: str) -> str:
    names = " = ".join(f"{prefix}{i}" for i in range(_MANY_LOCALS))
    return (
        f"def {name}({params}):\n"
        f"    if False:\n"
        f"        {names} = None\n"
        f"    return {body}\n"
    )


exec(
    _big_frame_source("big_lazy_callee", "", "_BIG_VALUE", "c")
    + _big_frame_source("big_linked_callee", "", "sorted(_BIG_VALUE)", "c"),
    _BIG_FRAMES,
)
big_lazy_callee = _BIG_FRAMES["big_lazy_callee"]
big_linked_callee = _BIG_FRAMES["big_linked_callee"]
_BIG_CALLERS: dict[str, typing.Any] = {
    "__name__": "big_callers",
    "big_lazy_callee": big_lazy_callee,
    "big_linked_callee": big_linked_callee,
}
exec(
    _big_frame_source("big_lazy_caller", "", "big_lazy_callee()", "r")
    + _big_frame_source("big_linked_caller", "", "big_linked_callee()", "r")
    + _big_frame_source("big_plain_caller", "f", "f()", "r"),
    _BIG_CALLERS,
)
big_lazy_caller = _BIG_CALLERS["big_lazy_caller"]
big_linked_caller = _BIG_CALLERS["big_linked_caller"]
big_plain_caller = _BIG_CALLERS["big_plain_caller"]


@passUnless(INLINER, "Testing the inliner")
class InlinedFunctionTests(unittest.TestCase):
    def assert_method_rewritten(self, func, *, vector_calls: int = 0) -> None:
        if cinderx.is_prefork_build():
            # In prefork-model builds ensurePreloader() cannot create
            # preloaders on demand, so the LoadMethod is eliminated to a
            # direct VectorCall but the callee is never inlined.
            vector_calls = 1
        counts = cinderx.jit.get_function_hir_opcode_counts(func)
        self.assertIsNotNone(counts)
        self.assertEqual(counts.get("LoadMethod", 0), 0)
        self.assertEqual(counts.get("CallMethod", 0), 0)
        self.assertEqual(counts.get("VectorCall", 0), vector_calls)
        self.assertEqual(counts.get("GuardType", 0), 1)
        self.assertEqual(counts.get("CompareBool", 0), 0)

    def assert_method_stays_generic(self, func) -> None:
        counts = cinderx.jit.get_function_hir_opcode_counts(func)
        self.assertIsNotNone(counts)
        self.assertEqual(counts.get("LoadMethod", 0), 1)
        self.assertEqual(counts.get("CallMethod", 0), 1)

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    def test_rewrite_method_on_exact_global_instance(self) -> None:
        cinderx.jit.force_compile(call_method_on_exact_global_instance)

        self.assertTrue(
            cinderx.jit.is_jit_compiled(call_method_on_exact_global_instance)
        )
        self.assert_method_rewritten(call_method_on_exact_global_instance)
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(call_method_on_exact_global_instance),
            0 if cinderx.is_prefork_build() else 1,
        )
        self.assertEqual(call_method_on_exact_global_instance(41), 42)

        original = _ExactMethodTarget.method

        def replacement(self: _ExactMethodTarget, x: int) -> int:
            return x + 2

        try:
            _ExactMethodTarget.method = replacement
            self.assertEqual(call_method_on_exact_global_instance(41), 43)
        finally:
            _ExactMethodTarget.method = original

    @jit_suppress
    def test_custom_getattribute_stays_generic(self) -> None:
        cinderx.jit.force_compile(call_method_with_custom_getattribute)

        self.assert_method_stays_generic(call_method_with_custom_getattribute)
        self.assertEqual(call_method_with_custom_getattribute(40), 42)

    @jit_suppress
    def test_non_function_descriptors_stay_generic(self) -> None:
        cases = (
            (call_staticmethod_on_exact_global_instance, 43),
            (call_classmethod_on_exact_global_instance, 44),
            (call_descriptor_on_exact_global_instance, 45),
        )
        for func, expected in cases:
            with self.subTest(func=func.__name__):
                cinderx.jit.force_compile(func)
                self.assert_method_stays_generic(func)
                self.assertEqual(func(40), expected)

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    def test_delete_method_from_exact_class_deopts(self) -> None:
        cinderx.jit.force_compile(call_method_before_class_delete)

        self.assert_method_rewritten(call_method_before_class_delete)
        self.assertEqual(call_method_before_class_delete(40), 46)
        original = _ClassDeleteTarget.method
        try:
            del _ClassDeleteTarget.method
            with self.assertRaises(AttributeError):
                call_method_before_class_delete(40)
        finally:
            _ClassDeleteTarget.method = original

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    def test_delete_inherited_method_from_base_deopts(self) -> None:
        cinderx.jit.force_compile(call_inherited_method_on_subclass)

        self.assert_method_rewritten(call_inherited_method_on_subclass)
        self.assertEqual(call_inherited_method_on_subclass(40), 47)
        original = _BaseMethodTarget.method
        try:
            del _BaseMethodTarget.method
            with self.assertRaises(AttributeError):
                call_inherited_method_on_subclass(40)
        finally:
            _BaseMethodTarget.method = original

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    def test_rewrite_method_call_with_kwargs(self) -> None:
        cinderx.jit.force_compile(call_method_with_kwargs)

        self.assert_method_rewritten(call_method_with_kwargs, vector_calls=0)
        self.assertEqual(call_method_with_kwargs(34), 42)

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    @skip_test_if_oss("Shared-key changes do not notify type watchers in OSS builds")
    def test_preexisting_combined_dict_shadow_deopts(self) -> None:
        cinderx.jit.force_compile(call_preexisting_combined_dict_shadow)

        self.assert_method_rewritten(call_preexisting_combined_dict_shadow)
        self.assertEqual(call_preexisting_combined_dict_shadow(40), 42)

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    @skip_test_if_oss("Shared-key changes do not notify type watchers in OSS builds")
    def test_postcompile_combined_dict_shadow_deopts(self) -> None:
        cinderx.jit.force_compile(call_postcompile_combined_dict_shadow)

        self.assert_method_rewritten(call_postcompile_combined_dict_shadow)
        self.assertEqual(call_postcompile_combined_dict_shadow(40), 41)

        typing.cast(dict[object, object], _POSTCOMPILE_COMBINED_DICT_INSTANCE.__dict__)[
            0
        ] = None
        _POSTCOMPILE_COMBINED_DICT_INSTANCE.__dict__["method"] = lambda x: x + 2
        self.assertEqual(call_postcompile_combined_dict_shadow(40), 42)

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    @skip_test_if_oss("Shared-key changes do not notify type watchers in OSS builds")
    def test_foreign_split_dict_shadow_deopts(self) -> None:
        cinderx.jit.force_compile(call_foreign_split_dict_shadow)

        self.assert_method_rewritten(call_foreign_split_dict_shadow)
        self.assertEqual(call_foreign_split_dict_shadow(40), 42)

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    @skip_test_if_oss("Shared-key changes do not notify type watchers in OSS builds")
    def test_lying_dict_subclass_shadow_deopts(self) -> None:
        cinderx.jit.force_compile(call_lying_dict_shadow)

        self.assert_method_rewritten(call_lying_dict_shadow)
        self.assertEqual(call_lying_dict_shadow(40), 42)
        self.assertEqual(_LyingContainsDict.contains_calls, 0)

    @passUnless(
        sys.version_info >= (3, 14),
        "Static instance attributes do not prefill shared keys before 3.14",
    )
    @jit_suppress
    def test_full_shared_keys_stays_generic(self) -> None:
        cinderx.jit.force_compile(call_method_with_full_shared_keys)

        self.assert_method_stays_generic(call_method_with_full_shared_keys)
        self.assertEqual(call_method_with_full_shared_keys(40), 41)

    @passUnless(
        sys.version_info >= (3, 14),
        "Inline values are only available from Python 3.14",
    )
    @jit_suppress
    def test_var_sized_managed_dict_stays_generic(self) -> None:
        cinderx.jit.force_compile(call_method_on_var_sized_instance)

        self.assertEqual(call_method_on_var_sized_instance(40), 42)
        self.assert_method_stays_generic(call_method_on_var_sized_instance)

    @passIf(
        FREE_THREADING_BUILD,
        "Mutable-type LoadMethod elimination is disabled in free-threaded builds",
    )
    @jit_suppress
    @skip_test_if_oss("Shared-key changes do not notify type watchers in OSS builds")
    def test_unseeded_inline_key_added_after_compile_deopts(self) -> None:
        cinderx.jit.force_compile(call_unseeded_inline_method)

        self.assert_method_rewritten(call_unseeded_inline_method)
        self.assertEqual(call_unseeded_inline_method(40), 41)

        _UNSEEDED_INLINE_METHOD_INSTANCE.method = lambda x: x + 2
        self.assertEqual(call_unseeded_inline_method(40), 42)

    @jit_suppress
    def test_deopt_when_func_defaults_change(self) -> None:
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(func_that_change_defaults), 2
        )
        self.assertEqual(func_that_change_defaults(), 9)

    @jit_suppress
    def test_recursive_inline_no_calls(self) -> None:
        """Verify that functions can be inlined recursively."""

        # None of the functions have been called, expect all callees to be treated equally.
        cinderx.jit.force_compile(fused_multiply_add)

        # Two top-level calls plus the call to add() from multiply(), means there should
        # be three inlined functions.
        self.assertTrue(cinderx.jit.is_jit_compiled(fused_multiply_add))
        self.assertEqual(cinderx.jit.get_num_inlined_functions(fused_multiply_add), 3)

        self.assertEqual(fused_multiply_add(10, 3, 2), 32)

    @jit_suppress
    def test_deep_transitive_chain(self) -> None:
        """A multi-level call chain is inlined all the way down, and the
        transitively inlined code still computes the right result."""
        cinderx.jit.force_compile(call_chain)

        # call_chain -> chain_top -> chain_mid -> chain_leaf, so chain_top,
        # chain_mid, and chain_leaf should all be inlined.
        self.assertTrue(cinderx.jit.is_jit_compiled(call_chain))
        self.assertEqual(cinderx.jit.get_num_inlined_functions(call_chain), 3)
        self.assertEqual(call_chain(10), 13)

    @jit_suppress
    def test_direct_recursion_is_not_unrolled(self) -> None:
        """A directly recursive function is inlined at most once; the recursive
        call inside the inlined copy is detected and left as a call rather than
        unrolled."""
        cinderx.jit.force_compile(fact)

        self.assertTrue(cinderx.jit.is_jit_compiled(fact))
        # Inlined exactly once -- not zero, not unbounded.
        self.assertEqual(cinderx.jit.get_num_inlined_functions(fact), 1)

        # The recursive call back into fact is recorded as a recursion failure.
        stats = cinderx.jit.get_inlined_functions_stats(fact)
        failure_stats = stats.get("failure_stats") or {}
        assert isinstance(failure_stats, dict)
        recursive = failure_stats.get("IsRecursive") or set()
        assert isinstance(recursive, set)
        self.assertTrue(
            any("test_cinderx.test_jit_inliner:fact" in name for name in recursive),
            repr(recursive),
        )

        # The compiled function still produces correct results.
        self.assertEqual(fact(5), 120)

    @jit_suppress
    def test_mutual_recursion_is_not_unrolled(self) -> None:
        """Mutually recursive functions are detected and not unrolled forever."""
        cinderx.jit.force_compile(is_even)

        self.assertTrue(cinderx.jit.is_jit_compiled(is_even))
        # is_odd then is_even are inlined (one cycle) before the recursion back
        # to is_odd is detected and stopped.
        self.assertEqual(cinderx.jit.get_num_inlined_functions(is_even), 2)

        stats = cinderx.jit.get_inlined_functions_stats(is_even)
        failure_stats = stats.get("failure_stats") or {}
        assert isinstance(failure_stats, dict)
        recursive = failure_stats.get("IsRecursive") or set()
        assert isinstance(recursive, set)
        self.assertTrue(
            any("test_cinderx.test_jit_inliner:is_odd" in name for name in recursive),
            repr(recursive),
        )

        # Correctness of the mutually-recursive computation.
        self.assertTrue(is_even(10))
        self.assertFalse(is_even(7))

    @jit_suppress
    @passIf(AUTO_COMPILES, "Needs interpreted call counts to rank/prune calls")
    def test_cold_call_is_pruned(self) -> None:
        """A callsite that is cold relative to its caller is pruned and not
        inlined, even though the same function inlined elsewhere would fit."""
        # Warm up interpreted call counts: hot_callee runs on every iteration,
        # cold_callee only rarely, while the caller runs many times.
        for i in range(2000):
            caller_with_cold_call(i, i % 1000 == 0)

        # The warmup must have run in the interpreter for call counts to exist.
        self.assertFalse(cinderx.jit.is_jit_compiled(caller_with_cold_call))

        cinderx.jit.force_compile(caller_with_cold_call)
        self.assertTrue(cinderx.jit.is_jit_compiled(caller_with_cold_call))

        # hot_callee is as hot as the caller and is inlined.  cold_callee is
        # called far less often than the caller (a ratio well over the cold-call
        # threshold), so it is pruned -- only one function is inlined, not two.
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(caller_with_cold_call), 1
        )
        # Still computes the right result.
        self.assertEqual(caller_with_cold_call(10, True), (10 + 1) + (10 + 2))

    @jit_suppress
    @passIf(AUTO_COMPILES, "Needs interpreted call counts to rank/prune calls")
    def test_cold_call_is_pruned_at_deeper_inline_depth(self) -> None:
        """A cold callsite is pruned even when it is only discovered
        transitively, at a deeper inline depth inside an inlined callee."""
        # Warm up: caller and warm_branch run on every iteration, cold_leaf
        # (called from inside warm_branch) only rarely.
        for i in range(2000):
            caller_of_warm_branch(i, i % 1000 == 0)

        self.assertFalse(cinderx.jit.is_jit_compiled(caller_of_warm_branch))

        cinderx.jit.force_compile(caller_of_warm_branch)
        self.assertTrue(cinderx.jit.is_jit_compiled(caller_of_warm_branch))

        # warm_branch is inlined into the caller.  The call to cold_leaf lives
        # inside warm_branch (inline depth 1), and is pruned because cold_leaf is
        # cold relative to warm_branch -- so only warm_branch is inlined.
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(caller_of_warm_branch), 1
        )
        self.assertEqual(caller_of_warm_branch(10, True), (10 + (10 + 1)) + 1)

    @jit_suppress
    def test_outer_frame_line_from_inlined_calls(self) -> None:
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(get_caller_line_twice), 2
        )
        start = firstlineno(get_caller_line_twice)
        self.assertEqual(get_caller_line_twice(), (start + 2, start + 3))

    @jit_suppress
    def test_line_numbers_with_sibling_inlined_functions(self) -> None:
        """Verify that line numbers are correct when function calls are inlined in the same
        expression"""
        # Calls to get_stack and get_stack2 should be inlined
        self.assertEqual(cinderx.jit.get_num_inlined_functions(get_stack_siblings), 2)
        stacks = get_stack_siblings()
        # Call to get_stack
        self.assertEqual(stacks[0][-1].lineno, firstlineno(get_stack) + 3)
        self.assertEqual(stacks[0][-2].lineno, firstlineno(get_stack_siblings) + 2)
        # Call to get_stack2
        self.assertEqual(stacks[1][-1].lineno, firstlineno(get_stack2) + 3)
        self.assertEqual(stacks[1][-2].lineno, firstlineno(get_stack_siblings) + 2)

    @jit_suppress
    def test_line_numbers_at_multiple_points_in_inlined_functions(self) -> None:
        """Verify that line numbers are are correct at different points in an inlined
        function"""
        # Call to get_stack_multi should be inlined
        self.assertEqual(cinderx.jit.get_num_inlined_functions(call_get_stack_multi), 1)
        stacks = call_get_stack_multi()
        self.assertEqual(stacks[0][-1].lineno, firstlineno(get_stack_multi) + 3)
        self.assertEqual(stacks[0][-2].lineno, firstlineno(call_get_stack_multi) + 3)
        self.assertEqual(stacks[1][-1].lineno, firstlineno(get_stack_multi) + 5)
        self.assertEqual(stacks[1][-2].lineno, firstlineno(call_get_stack_multi) + 3)

    @jit_suppress
    def test_inline_function_stats(self) -> None:
        # All three callees of func() inline now, including the *args one.
        self.assertEqual(cinderx.jit.get_num_inlined_functions(func), 3)
        stats = cinderx.jit.get_inlined_functions_stats(func)
        self.assertEqual(stats.get("num_inlined_functions"), 3)
        failure_stats = stats.get("failure_stats") or {}
        assert isinstance(failure_stats, dict)

    @jit_suppress
    def test_varargs_callee_is_inlined(self) -> None:
        # Both calls inline: one with extra args packed into *args, one with
        # an empty *args tuple.
        self.assertEqual(func_calling_varargs(), 16)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(func_calling_varargs), 2)

    @jit_suppress
    def test_transitive_defaults_call_is_inlined(self) -> None:
        # The leaf calls live inside middle_calling_defaults, so the inliner
        # sees them without Simplify having resolved the defaults first; it
        # must fill y=10 itself for the one-arg call.
        self.assertEqual(top_calling_middle(), 21)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(top_calling_middle), 3)

    @jit_suppress
    def test_transitive_defaults_deopt_on_change(self) -> None:
        # The inlined default (y=10) is guarded: mutating __defaults__ before
        # the call deopts and picks up y=20.
        self.assertEqual(top_mutating_defaults(), 25)
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(top_mutating_defaults), 3
        )

    @jit_suppress
    def test_complex_defaults_deopt_on_change(self) -> None:
        # Same as above but with an exact-complex default: the inlined
        # default (y=1j) is guarded, mutating __defaults__ deopts and picks
        # up y=5j.
        self.assertEqual(top_mutating_complex_defaults(), 7j)
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(top_mutating_complex_defaults),
            3,
        )

    @jit_suppress
    def test_bytearray_defaults_deopt_on_change(self) -> None:
        # Same as above but with an exact-bytearray default.
        self.assertEqual(top_mutating_bytearray_defaults(), bytearray(b"abzz"))
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(top_mutating_bytearray_defaults),
            3,
        )

    @jit_suppress
    def test_shared_code_defaults(self) -> None:
        # base_adder and second_adder share a code object with different
        # defaults. The preloader holds the first-seen tuple, so one
        # inline's func_defaults guard deopts at runtime; values stay
        # correct either way.
        self.assertEqual(top_calling_shared_code(), 6 + 8)
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(top_calling_shared_code), 2
        )

    @jit_suppress
    def test_kwargs_callee_is_inlined(self) -> None:
        # Keyword arguments are mapped onto parameters (including the
        # kwonly z) when every argument is provided.
        self.assertEqual(top_calling_kwargs(), 66)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(top_calling_kwargs), 2)

    @jit_suppress
    def test_partial_kwargs_callee_is_not_inlined(self) -> None:
        # z is missing and has no default. Don't call it (it would raise
        # TypeError); the import-time compile must simply not inline it.
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(top_calling_partial_kwargs),
            0,
        )

    @jit_suppress
    def test_varkw_callee_is_inlined(self) -> None:
        # Both calls inline: excess keywords are collected into **kw, and a
        # fully-bound call gets an empty dict.
        self.assertEqual(
            top_calling_varkw(),
            ((1, 2, {"z": 3, "w": 4}), (1, 2, {})),
        )
        self.assertEqual(cinderx.jit.get_num_inlined_functions(top_calling_varkw), 2)

    @jit_suppress
    def test_posonly_kw_callee_is_not_inlined(self) -> None:
        # x is positional-only so x=1 would raise TypeError (it must not fall
        # through into **kw). Don't call it; the import-time compile must
        # simply not inline it.
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(top_calling_posonly_kw),
            0,
        )

    @jit_suppress
    def test_cellvar_callee_is_inlined(self) -> None:
        # The callee's own cell rides along in the inlined body.
        self.assertEqual(top_calling_cellvar(), 11)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(top_calling_cellvar), 1)

    @jit_suppress
    def test_freevar_callee_is_inlined(self) -> None:
        # The closure is published to a global, then the top is recompiled
        # so the callee's code is preloaded and both calls inline. The
        # inlined bodies read x from the shared closure cells.
        make_adder()
        cinderx.jit.force_compile(top_calling_adder)
        self.assertTrue(cinderx.jit.is_jit_compiled(top_calling_adder))
        self.assertEqual(top_calling_adder(), 230)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(top_calling_adder), 2)

    @jit_suppress
    def test_freevar_store_is_shared(self) -> None:
        # STORE_DEREF in the inlined bodies operates on the shared cells:
        # the two calls observe 1 then 2, not 1 then 1.
        make_counter()
        cinderx.jit.force_compile(top_calling_counter)
        self.assertTrue(cinderx.jit.is_jit_compiled(top_calling_counter))
        self.assertEqual(top_calling_counter(), 3)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(top_calling_counter), 2)

    @jit_suppress
    def test_freevar_callee_releases_frame_cells(self) -> None:
        # Each inlined frame holds its own reference to the closure cells;
        # unlinking the frame must release it.
        make_adder()
        cinderx.jit.force_uncompile(top_calling_adder)
        cinderx.jit.force_compile(top_calling_adder)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(top_calling_adder), 2)
        cell = first_closure_cell(saved_adder)
        top_calling_adder()
        before = sys.getrefcount(cell)
        for _ in range(100):
            top_calling_adder()
        self.assertEqual(sys.getrefcount(cell), before)

    @jit_suppress
    def test_freevar_callee_escaped_frame_keeps_cells(self) -> None:
        # A materialized inlined frame that outlives the call keeps the free
        # variable alive, and the cell is released along with the frame.
        make_frame_peeker()
        cinderx.jit.force_uncompile(top_calling_frame_peeker)
        cinderx.jit.force_compile(top_calling_frame_peeker)
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(top_calling_frame_peeker), 1
        )
        cell = first_closure_cell(saved_frame_peeker)
        top_calling_frame_peeker()
        before = sys.getrefcount(cell)
        for _ in range(100):
            frame = top_calling_frame_peeker()
            self.assertEqual(frame.f_locals["x"], 100)
            del frame
        self.assertEqual(sys.getrefcount(cell), before)

    @jit_suppress
    def test_inlining_callee_without_reachable_return(self) -> None:
        """Inlining a function whose only loop exit is an exception (so it has
        no reachable return) leaves an unreachable exit block in the caller.
        The inliner must drop that block before running CopyPropagation/CleanCFG;
        otherwise those passes walk freed instructions and crash."""
        cinderx.jit.force_compile(parse_flags_subpattern)
        self.assertTrue(cinderx.jit.is_jit_compiled(parse_flags_subpattern))

        # parse_flags is inlined, and flag_set_loop is inlined transitively
        # through it (once for flags_on, and the source has no "-" so flags_off
        # stays a constant), exercising the unreachable-exit-block path.
        self.assertGreater(
            cinderx.jit.get_num_inlined_functions(parse_flags_subpattern), 1
        )

        # "abiX" turns on flags a|b|i = 7; the trailing "X" is not a flag, so
        # the lookup raises KeyError and ends the loop.  There is no "-", so
        # flags_off is 0.
        self.assertEqual(parse_flags_subpattern(FlagSource("abiX"), FlagInfo()), (7, 0))

    @jit_suppress
    def test_code_swap_deopts_inlined_caller(self) -> None:
        # The caller inlines the callee with a patchpoint (not a per-call
        # guard) on the callee's code object. Swapping __code__ patches the
        # caller's patchpoint so it deopts and picks up the new code;
        # restoring deopts again.
        self.assertEqual(swappable_caller(), 1)
        self.assertGreater(cinderx.jit.get_num_inlined_functions(swappable_caller), 0)
        original_code = swappable_callee.__code__
        try:
            swappable_callee.__code__ = swappable_callee_replacement.__code__
            self.assertEqual(swappable_caller(), 2)
        finally:
            swappable_callee.__code__ = original_code
        self.assertEqual(swappable_caller(), 1)

    @jit_suppress
    def test_code_swap_deopts_after_varargs_packing(self) -> None:
        # Deopting after packing *args must resume with the bytecode stack.
        self.assertEqual(swappable_varargs_caller(), 3)
        self.assertGreater(
            cinderx.jit.get_num_inlined_functions(swappable_varargs_caller), 0
        )
        original_code = swappable_varargs_callee.__code__
        try:
            swappable_varargs_callee.__code__ = (
                swappable_varargs_callee_replacement.__code__
            )
            self.assertEqual(swappable_varargs_caller(), 101)
        finally:
            swappable_varargs_callee.__code__ = original_code
        self.assertEqual(swappable_varargs_caller(), 3)

    @jit_suppress
    def test_deopt_through_lazy_frame(self) -> None:
        # The callee inlines with lazy frames (its only deopts are guards,
        # with no arbitrary execution). Mutating the global fails the inlined
        # guard, deopting through the lazy frame, which must materialize the
        # right values.
        self.assertEqual(lazy_global_caller(), [1])
        self.assertGreater(cinderx.jit.get_num_inlined_functions(lazy_global_caller), 0)
        global _LAZY_GLOBAL
        old = _LAZY_GLOBAL
        try:
            _LAZY_GLOBAL = [2]
            self.assertEqual(lazy_global_caller(), [2])
        finally:
            _LAZY_GLOBAL = old
        self.assertEqual(lazy_global_caller(), [1])

    @jit_suppress
    def test_deopt_through_nested_lazy_frames(self) -> None:
        # The middle and inner frames are both lazy. Rebinding the leaf fails
        # the inner frame's guard, and the deopt must materialize both frames.
        self.assertEqual(nested_lazy_caller(), 1)
        self.assertGreater(cinderx.jit.get_num_inlined_functions(nested_lazy_caller), 1)
        global nested_lazy_leaf
        original = nested_lazy_leaf
        try:
            nested_lazy_leaf = nested_lazy_leaf_replacement
            self.assertEqual(nested_lazy_caller(), 2)
        finally:
            nested_lazy_leaf = original
        self.assertEqual(nested_lazy_caller(), 1)

    @jit_suppress
    def test_frame_with_cells_inside_lazy_region(self) -> None:
        # The inner frame owns a cell, so it is kept, and the middle frame it
        # links to must be kept too. Rebinding the leaf deopts through both.
        self.assertEqual(nested_cell_caller(), 1)
        self.assertGreater(cinderx.jit.get_num_inlined_functions(nested_cell_caller), 1)
        global nested_cell_leaf
        original = nested_cell_leaf
        try:
            nested_cell_leaf = nested_cell_leaf_replacement
            self.assertEqual(nested_cell_caller(), 2)
        finally:
            nested_cell_leaf = original
        self.assertEqual(nested_cell_caller(), 1)

    @jit_suppress
    def test_frame_kept_around_inlined_function_with_free_variable(self) -> None:
        # The innermost inlined function keeps its frame, which links to the
        # frame of the function it's inlined into, so that frame is set up
        # too even though its region only deopts.
        self.assertEqual(calls_free_var_reader_caller(), ((41, 2), [1]))
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(calls_free_var_reader_caller), 2
        )
        global _FREE_VAR_READER_GLOBAL
        old = _FREE_VAR_READER_GLOBAL
        try:
            del globals()["_FREE_VAR_READER_GLOBAL"]
            try:
                calls_free_var_reader_caller()
            except NameError as exc:
                tb = exc.__traceback__
            else:
                self.fail("expected NameError")
        finally:
            _FREE_VAR_READER_GLOBAL = old
        frames = []
        while tb is not None:
            frames.append(tb.tb_frame)
            tb = tb.tb_next
        self.assertEqual(
            [frame.f_code.co_name for frame in frames[-3:]],
            [
                "calls_free_var_reader_caller",
                "calls_free_var_reader",
                "free_var_reader",
            ],
        )
        self.assertIs(frames[-1].f_back, frames[-2])
        self.assertIs(frames[-2].f_back, frames[-3])

    @jit_suppress
    def test_frame_kept_around_inlined_function_that_never_returns(self) -> None:
        # The innermost inlined function can't return, so its region has no
        # end and its frame is set up, linked to the frame of the function
        # it's inlined into. That frame is set up too even though its region
        # only deopts.
        self.assertIsNone(calls_never_returns_caller(None))
        self.assertEqual(
            cinderx.jit.get_num_inlined_functions(calls_never_returns_caller), 2
        )
        _NEVER_RETURNS_ERROR.__traceback__ = None
        try:
            calls_never_returns_caller(1)
        except ValueError as exc:
            self.assertIs(exc, _NEVER_RETURNS_ERROR)
            tb = exc.__traceback__
        else:
            self.fail("expected ValueError")
        frames = []
        while tb is not None:
            frames.append(tb.tb_frame)
            tb = tb.tb_next
        self.assertEqual(
            [frame.f_code.co_name for frame in frames[-3:]],
            ["calls_never_returns_caller", "calls_never_returns", "never_returns"],
        )
        self.assertIs(frames[-1].f_back, frames[-2])
        self.assertIs(frames[-2].f_back, frames[-3])

    @jit_suppress
    @unittest.skipUnless(hasattr(signal, "setitimer"), "needs signal.setitimer")
    def test_pending_work_raises_in_inlined_loop(self) -> None:
        # A signal handler that raises runs at the periodic check of the
        # inlined loop, whose frame is built from deopt metadata.
        for _ in range(10):
            self.assertEqual(count_to_caller(1000), 1000)
        cinderx.jit.jit_unsuppress(count_to)
        cinderx.jit.jit_unsuppress(count_to_caller)
        self.assertTrue(cinderx.jit.force_compile(count_to_caller))
        self.assertEqual(cinderx.jit.get_num_inlined_functions(count_to_caller), 1)

        def handler(signum, frame):
            raise _PendingWorkError

        old_handler = signal.signal(signal.SIGALRM, handler)
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.01)
            # The largest bound that stays a compact int.
            count_to_caller((1 << 30) - 1)
        except _PendingWorkError as exc:
            tb = exc.__traceback__
        else:
            self.fail("expected _PendingWorkError")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        frames = []
        while tb is not None:
            frames.append(tb.tb_frame)
            tb = tb.tb_next
        self.assertEqual(
            [frame.f_code.co_name for frame in frames[-3:]],
            ["count_to_caller", "count_to", "handler"],
        )
        self.assertIs(frames[-2].f_back, frames[-3])

    @jit_suppress
    def test_lazy_frame_materializes_callee_function(self) -> None:
        # Removing the callee's global fails its inlined guard inside a lazy
        # frame. The interpreter then raises NameError from the materialized
        # callee frame, which must have been built from the callee's function
        # (and so its globals), not the caller's.
        _LAZY_OTHER_GLOBALS["_LAZY_OTHER_VALUE"] = 1
        self.assertEqual(lazy_other_globals_caller(), 1)
        self.assertGreater(
            cinderx.jit.get_num_inlined_functions(lazy_other_globals_caller), 0
        )
        del _LAZY_OTHER_GLOBALS["_LAZY_OTHER_VALUE"]
        tb: types.TracebackType | None = None
        try:
            lazy_other_globals_caller()
        except NameError as exc:
            tb = exc.__traceback__
        finally:
            _LAZY_OTHER_GLOBALS["_LAZY_OTHER_VALUE"] = 1
        assert tb is not None, "expected NameError"
        while tb.tb_next is not None:
            tb = tb.tb_next
        frame = tb.tb_frame
        self.assertIs(frame.f_code, lazy_other_globals_callee.__code__)
        self.assertIs(frame.f_globals, _LAZY_OTHER_GLOBALS)
        caller = frame.f_back
        assert caller is not None
        self.assertIs(caller.f_globals, globals())

    @jit_suppress
    def test_inlined_frame_stack_reservation(self) -> None:
        # A caller's stack frame holds the interpreter frames of the functions
        # it inlines, below its own. Lazy frames are never written, so they
        # take no space, and the caller's own frame is only reserved once.
        for fn in (big_lazy_caller, big_linked_caller, big_plain_caller):
            cinderx.jit.force_compile(fn)
        self.assertEqual(big_lazy_caller(), [1])
        self.assertEqual(big_linked_caller(), [1])
        self.assertEqual(big_plain_caller(big_lazy_callee), [1])
        self.assertGreater(cinderx.jit.get_num_inlined_functions(big_lazy_caller), 0)
        self.assertGreater(cinderx.jit.get_num_inlined_functions(big_linked_caller), 0)
        self.assertEqual(cinderx.jit.get_num_inlined_functions(big_plain_caller), 0)

        plain = cinderx.jit.get_compiled_stack_size(big_plain_caller)
        lazy = cinderx.jit.get_compiled_stack_size(big_lazy_caller)
        linked = cinderx.jit.get_compiled_stack_size(big_linked_caller)
        # Every frame here holds at least this many bytes of locals.
        frame_locals = _MANY_LOCALS * 8
        # Spills may differ by a few slots between the callers.
        slack = 128
        self.assertLess(lazy, plain + slack)
        self.assertGreaterEqual(linked, plain + frame_locals - slack)
        self.assertLess(linked, plain + 2 * frame_locals - slack)

    @jit_suppress
    def test_line_numbers_with_multiple_inlined_calls(self) -> None:
        """Verify that line numbers are correct for inlined calls that appear
        in different statements
        """
        # Call to get_stack should be inlined twice
        self.assertEqual(cinderx.jit.get_num_inlined_functions(get_stack_twice), 2)
        stacks = get_stack_twice()
        # First call to double
        self.assertEqual(stacks[0][-1].lineno, firstlineno(get_stack) + 3)
        self.assertEqual(stacks[0][-2].lineno, firstlineno(get_stack_twice) + 3)
        # Second call to double
        self.assertEqual(stacks[1][-1].lineno, firstlineno(get_stack) + 3)
        self.assertEqual(stacks[1][-2].lineno, firstlineno(get_stack_twice) + 4)


def pep523_leaf(x: int) -> int:
    return x + 1


def pep523_caller(x: int) -> int:
    return pep523_leaf(x) + 1


def pep523_get_caller_frame() -> types.FrameType:
    return sys._getframe(1)


def pep523_frame_of_caller_with_cell() -> types.FrameType:
    x = 1
    frame = pep523_get_caller_frame()

    def use_cell() -> int:
        return x

    return frame


def run_with_pep523_only(
    func: typing.Callable[..., None],
) -> typing.Callable[..., None]:
    return run_in_fresh_process(
        func,
        additional_env={"CINDERX_PEP523_ONLY": "1"},
    )


@passUnless(INLINER, "Testing the inliner")
class Pep523OnlyInlinerTests(unittest.TestCase):
    @run_with_pep523_only
    def test_guarded_inline_runs_inlined_body_without_hook(self) -> None:
        # No frame evaluator hook is installed, so the guard takes the
        # inlined path and the merged result is the inlined body's.
        cinderx.jit.enable()
        cinderx.jit.force_compile(pep523_caller)
        self.assertGreaterEqual(cinderx.jit.get_num_inlined_functions(pep523_caller), 1)
        for x in range(100):
            self.assertEqual(pep523_caller(x), x + 2)

    @run_with_pep523_only
    def test_guarded_inline_keeps_caller_frame_visible(self) -> None:
        # The cell variable gives the caller a MAKE_CELL prologue; its frame is
        # skipped by sys._getframe() while its instruction pointer is inside it.
        cinderx.jit.enable()
        cinderx.jit.force_compile(pep523_frame_of_caller_with_cell)
        self.assertGreaterEqual(
            cinderx.jit.get_num_inlined_functions(pep523_frame_of_caller_with_cell),
            1,
        )
        frame = pep523_frame_of_caller_with_cell()
        self.assertIs(frame.f_code, pep523_frame_of_caller_with_cell.__code__)

    @passUnless(
        hasattr(_testinternalcapi, "set_eval_frame_record"),
        "Requires _testinternalcapi.set_eval_frame_record",
    )
    @run_with_pep523_only
    def test_guarded_inline_runs_original_call_with_hook(self) -> None:
        assert _testinternalcapi is not None
        # With a frame evaluator hook installed, the guard takes the slow
        # path and executes the original call, so the hook observes the
        # callee frame.
        cinderx.jit.enable()
        cinderx.jit.force_compile(pep523_caller)
        self.assertGreaterEqual(cinderx.jit.get_num_inlined_functions(pep523_caller), 1)
        seen: list[str] = []
        _testinternalcapi.set_eval_frame_record(seen)
        try:
            self.assertEqual(pep523_caller(1), 3)
        finally:
            _testinternalcapi.set_eval_frame_default()
        self.assertIn("pep523_leaf", seen)


if __name__ == "__main__":
    unittest.main()
