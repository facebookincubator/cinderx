# Copyright (c) Meta Platforms, Inc. and affiliates.
#
from contextlib import contextmanager
from typing import Any, AsyncGenerator, Callable, Coroutine, Generator, TypeVar
from warnings import catch_warnings, simplefilter, warn

from cinderx import get_import_error


# The JIT compiles arbitrary Python functions.  Ideally this type would exclude native
# functions, but that doesn't seem possible yet.
#
FuncAny = Callable[..., Any]


try:  # noqa: C901
    if (import_error := get_import_error()) is not None:
        raise import_error
    from _cinderx import (
        _deopt_gen,
        _get_frame_mode,
        _has_lightweight_frames,
        _would_tag_if_deferred,
        append_jit_list as append_jit_list,
        auto as auto,
        background_compile as background_compile,
        background_compile_workers as background_compile_workers,
        clear_runtime_stats as clear_runtime_stats,
        compile_after_n_bytecodes as compile_after_n_bytecodes,
        compile_after_n_calls as compile_after_n_calls,
        count_interpreted_bytecodes as count_interpreted_bytecodes,
        count_interpreted_calls as count_interpreted_calls,
        disable as disable,
        disable_emit_type_annotation_guards as disable_emit_type_annotation_guards,
        disable_hir_inliner as disable_hir_inliner,
        disable_specialized_opcodes as disable_specialized_opcodes,
        disassemble as disassemble,
        enable as enable,
        enable_emit_type_annotation_guards as enable_emit_type_annotation_guards,
        enable_hir_inliner as enable_hir_inliner,
        enable_specialized_opcodes as enable_specialized_opcodes,
        force_compile as force_compile,
        force_uncompile as force_uncompile,
        get_allocator_stats as get_allocator_stats,
        get_and_clear_inline_cache_stats as get_and_clear_inline_cache_stats,
        get_and_clear_runtime_stats as get_and_clear_runtime_stats,
        get_background_compile as get_background_compile,
        get_background_compile_workers as get_background_compile_workers,
        get_compilation_time as get_compilation_time,
        get_compile_after_n_bytecodes as get_compile_after_n_bytecodes,
        get_compile_after_n_calls as get_compile_after_n_calls,
        get_compiled_function as get_compiled_function,
        get_compiled_functions as get_compiled_functions,
        get_compiled_size as get_compiled_size,
        get_compiled_spill_stack_size as get_compiled_spill_stack_size,
        get_compiled_stack_size as get_compiled_stack_size,
        get_function_compilation_time as get_function_compilation_time,
        get_function_hir_opcode_counts as get_function_hir_opcode_counts,
        get_inlined_functions_stats as get_inlined_functions_stats,
        get_jit_list as get_jit_list,
        get_num_inlined_functions as get_num_inlined_functions,
        is_enabled as is_enabled,
        is_hir_inliner_enabled as is_hir_inliner_enabled,
        is_inline_cache_stats_collection_enabled as is_inline_cache_stats_collection_enabled,
        is_jit_compiled as is_jit_compiled,
        jit_suppress as jit_suppress,
        jit_unsuppress as jit_unsuppress,
        lazy_compile as lazy_compile,
        mlock_profiler_dependencies as mlock_profiler_dependencies,
        multithreaded_compile_test as multithreaded_compile_test,
        page_in_profiler_dependencies as page_in_profiler_dependencies,
        precompile_all as precompile_all,
        read_jit_list as read_jit_list,
        set_max_code_size as set_max_code_size,
        wait_for_background_compiles as wait_for_background_compiles,
    )

except ImportError:
    _is_available = False

    TDeoptGenYield = TypeVar("TDeoptGenYield")
    TDeoptGenSend = TypeVar("TDeoptGenSend")
    TDeoptGenReturn = TypeVar("TDeoptGenReturn")

    def _deopt_gen(
        gen: Generator[TDeoptGenYield, TDeoptGenSend, TDeoptGenReturn]
        | AsyncGenerator[TDeoptGenYield, TDeoptGenSend]
        | Coroutine[TDeoptGenYield, TDeoptGenSend, TDeoptGenReturn],
    ) -> bool:
        return False

    def _get_frame_mode(func: FuncAny) -> str | None:
        return None

    def _has_lightweight_frames() -> bool:
        return False

    def _would_tag_if_deferred(obj: object) -> bool:
        return False

    def append_jit_list(entry: str) -> None:
        return None

    def auto() -> None:
        return None

    def clear_runtime_stats() -> None:
        return None

    def background_compile(enabled: bool) -> None:
        return None

    def background_compile_workers(workers: int) -> None:
        return None

    def compile_after_n_calls(calls: int) -> None:
        return None

    def compile_after_n_bytecodes(bytecodes: int) -> None:
        return None

    def count_interpreted_calls(func: FuncAny) -> int:
        return 0

    def count_interpreted_bytecodes(func: FuncAny) -> int:
        return 0

    def disable(deopt_all: bool = False) -> None:
        return None

    def disable_emit_type_annotation_guards() -> None:
        return None

    def disable_hir_inliner() -> None:
        return None

    def disable_specialized_opcodes() -> None:
        return None

    def disassemble(func: FuncAny) -> None:
        return None

    def enable() -> None:
        # Warn here because users might think this function is how to enable the JIT
        # when it is not installed.
        warn(
            "Cinder JIT is not installed, calling cinderx.jit.enable() is doing nothing"
        )

    def enable_emit_type_annotation_guards() -> None:
        return None

    def enable_hir_inliner() -> None:
        return None

    def enable_specialized_opcodes() -> None:
        return None

    def force_compile(func: FuncAny) -> bool:
        return False

    def force_uncompile(func: FuncAny) -> bool:
        return False

    def get_allocator_stats() -> dict[str, int]:
        return {}

    def get_and_clear_inline_cache_stats() -> dict[str, object]:
        return {}

    def get_and_clear_runtime_stats() -> dict[str, object]:
        return {}

    def get_compilation_time() -> int:
        return 0

    def get_compile_after_n_calls() -> int | None:
        return None

    def get_compile_after_n_bytecodes() -> int | None:
        return None

    def get_background_compile() -> bool:
        return False

    def get_background_compile_workers() -> int:
        return 2

    def get_compiled_function(func: FuncAny) -> object | None:
        return None

    def get_compiled_functions() -> list[FuncAny]:
        return []

    def get_compiled_size(func: FuncAny) -> int:
        return 0

    def get_compiled_spill_stack_size(func: FuncAny) -> int:
        return 0

    def get_compiled_stack_size(func: FuncAny) -> int:
        return 0

    def get_function_compilation_time(func: FuncAny) -> int:
        return 0

    def get_function_hir_opcode_counts(func: FuncAny) -> dict[str, int] | None:
        return {}

    def get_inlined_functions_stats(func: FuncAny) -> dict[str, object]:
        return {}

    def get_jit_list() -> tuple[dict[str, set[str]], dict[str, dict[str, set[int]]]]:
        return ({}, {})

    def get_num_inlined_functions(func: FuncAny) -> int:
        return 0

    def is_enabled() -> bool:
        return False

    def is_hir_inliner_enabled() -> bool:
        return False

    def is_inline_cache_stats_collection_enabled() -> bool:
        return False

    def is_jit_compiled(func: FuncAny) -> bool:
        return False

    def jit_suppress(func: FuncAny) -> FuncAny:
        return func

    def jit_unsuppress(func: FuncAny) -> FuncAny:
        return func

    def lazy_compile(func: FuncAny) -> bool:
        return False

    def mlock_profiler_dependencies() -> None:
        return None

    def multithreaded_compile_test() -> None:
        return None

    def page_in_profiler_dependencies() -> list[str]:
        return []

    def precompile_all(workers: int = 0) -> bool:
        return False

    def read_jit_list(path: str) -> None:
        return None

    def set_max_code_size(max_code_size: int) -> None:
        return None

    def wait_for_background_compiles() -> None:
        return None

else:
    _is_available = True


def is_available() -> bool:
    """Return whether native JIT APIs are available, including while paused."""
    return _is_available


@contextmanager
def pause(deopt_all: bool = False) -> Generator[None, None, None]:
    """
    Context manager for temporarily pausing the JIT.

    This will disable the JIT from running on new functions, and if you set
    `deopt_all`, will also de-optimize all currently compiled functions to the
    interpreter.  When the JIT is unpaused, the compiled functions will be put
    back.
    """

    prev_enabled = is_enabled()
    if prev_enabled:
        disable(deopt_all=deopt_all)

    try:
        yield
    finally:
        if prev_enabled:
            # Disable the warning from enable() when the JIT is not
            # installed/initialized.
            with catch_warnings():
                simplefilter("ignore")
                enable()
