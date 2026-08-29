"""Lazy loader and allocation-free wrapper for native decode attention."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import torch

from muscriptor.modules.paged_kv import (
    BLOCK_TOKENS,
    UNMAPPED,
    contiguous_block_table,
)

_extension = None
_outputs: dict[tuple[torch.device, int, int], torch.Tensor] = {}
# Bumped with every change to the kernel signature: the loader caches a
# compiled binary by name, and a stale one is an argument-count crash at
# best and silent wrong addressing at worst.
_EXTENSION_NAME = "muscriptor_cuda_contiguous_attention_v5"


def _load_cached_extension():
    from torch.utils.cpp_extension import _get_build_directory

    binary = Path(_get_build_directory(_EXTENSION_NAME, verbose=False)) / (
        _EXTENSION_NAME + (".pyd" if os.name == "nt" else ".so")
    )
    if not binary.exists():
        return None
    spec = importlib.util.spec_from_file_location(_EXTENSION_NAME, binary)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_extension():
    global _extension
    if _extension is None:
        _extension = _load_cached_extension()
    if _extension is None:
        from torch.utils.cpp_extension import load

        _extension = load(
            name=_EXTENSION_NAME,
            sources=[str(Path(__file__).with_name("cuda_contiguous_attention_kernel.cu"))],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-lineinfo",
                "-allow-unsupported-compiler",
            ],
            extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
            verbose=False,
            with_cuda=True,
        )
    return _extension


def contiguous_varlen_attention(query, key_cache, value_cache, starts, ends,
                                append_key, append_value, physical_rows=None,
                                block_table=None, block_tokens=BLOCK_TOKENS):
    """Run fused append + Tq=1 attention over block-addressed per-row caches."""
    if query.shape[0] == 1:
        query = query.contiguous()
        append_key = append_key.contiguous()
        append_value = append_value.contiguous()
    key = (query.device, query.dtype, query.shape[0], query.shape[2])
    output = _outputs.get(key)
    if output is None:
        output = torch.empty_like(query)
        _outputs[key] = output
    if physical_rows is None:
        physical_rows = torch.arange(
            query.shape[0], device=query.device, dtype=torch.long
        )
    if block_table is None:
        block_table = contiguous_block_table(
            key_cache.shape[0],
            key_cache.shape[1],
            block_tokens=block_tokens,
            device=key_cache.device,
        )
    if _VALIDATE_BLOCK_TABLE and not torch.cuda.is_current_stream_capturing():
        # Capture forbids the device->host sync this check needs. It therefore
        # sees capture-time and non-graph calls only -- **not graph replay**,
        # which does not re-enter this wrapper at all. A silent pass here is
        # weaker evidence than a failure.
        _assert_rows_are_mapped(
            block_table, physical_rows, starts, ends, int(block_tokens)
        )
    _load_extension().attention(query, key_cache, value_cache, starts, ends,
                                append_key, append_value, physical_rows,
                                block_table, int(block_tokens), output)
    return output.transpose(1, 2)


# Diagnostic only, 2026-08-24. The kernel has **no** `UNMAPPED` check: a `-1`
# in the table becomes a negative offset and reads memory before the cache
# base, so any table defect is silent corruption on this path while the dense
# path raises `IndexError` on the same state. This makes the CUDA path report
# it instead. Off by default -- it is a host-side sync per decode step.
_VALIDATE_BLOCK_TABLE = os.environ.get("MUSCRIPTOR_VALIDATE_BLOCK_TABLE") == "1"


def _assert_rows_are_mapped(block_table, physical_rows, starts, ends,
                            block_tokens):
    """Every block each row will actually read must be mapped.

    Per row over `[start, end)`, which is what the kernel reads -- deliberately
    not the batch maximum the dense `complete_kv` gathers to, so that this
    answers whether the *kernel's own* accesses are valid rather than repeating
    what the dense path already refuses.
    """
    rows = physical_rows.tolist()
    start_list = starts.tolist()
    end_list = ends.tolist()
    for index, row in enumerate(rows):
        start, end = int(start_list[index]), int(end_list[index])
        if end <= start:
            continue
        first = start // block_tokens
        last = (end - 1) // block_tokens
        if last >= block_table.shape[1]:
            raise IndexError(
                f"row {row} reads block {last} of a {block_table.shape[1]}-block "
                f"table (positions {start}..{end - 1})"
            )
        span = block_table[row, first : last + 1]
        if bool((span == UNMAPPED).any()):
            missing = (span == UNMAPPED).nonzero().flatten().tolist()
            raise IndexError(
                f"row {row} reads positions {start}..{end - 1} through "
                f"unmapped blocks {[first + offset for offset in missing]}"
            )
