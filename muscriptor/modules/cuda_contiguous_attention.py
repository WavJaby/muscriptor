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
_EXTENSION_NAME = "muscriptor_cuda_contiguous_attention_v6"

# One fault flag per device, written by the kernel when a block-table entry
# is UNMAPPED or past the cache (the access is clamped to slot 0 instead of
# faulting -- a device-side fault poisons the CUDA context). Module-level so
# the address is stable for the life of the process: a captured graph bakes
# the pointer in, and every replay writes the same flag the eager path does.
# That is what the Python-side check structurally cannot see -- replay never
# re-enters this wrapper.
_faults: dict[int, torch.Tensor] = {}


def _fault_key(device: torch.device) -> int:
    # `torch.device("cuda")` and `torch.device("cuda", 0)` are one card and
    # must share one flag; a tensor's `.device` always carries the index, a
    # caller's often does not.
    return device.index if device.index is not None else torch.cuda.current_device()


def ensure_fault_flag(device: torch.device) -> torch.Tensor:
    """Allocate the device's fault flag, eagerly.

    Called from `init_state` so allocation never happens inside a graph
    capture -- a tensor allocated during capture lives in that graph's private
    pool and dies with it, and this flag must outlive every graph.
    """
    key = _fault_key(device)
    flag = _faults.get(key)
    if flag is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "block-table fault flag must be allocated before graph capture"
            )
        flag = torch.zeros(1, dtype=torch.int32, device=device)
        _faults[key] = flag
    return flag


def consume_block_table_fault(device: torch.device) -> int:
    """Read and clear the kernel's fault flag. Synchronises; call it only
    after a host read has already drained the stream (the token `tolist`)."""
    if device.type != "cuda":
        return 0
    flag = _faults.get(_fault_key(device))
    if flag is None:
        return 0
    count = int(flag.item())
    if count:
        flag.zero_()
    return count


def check_block_table_fault(device: torch.device) -> None:
    """Raise if any native-attention access since the last check was clamped.

    The kernel-side half of `_assert_rows_are_mapped`: it sees graph replays,
    which the Python check cannot, and costs one 4-byte read where the Python
    check costs a per-step host sync. It names no row -- rerun with
    `MUSCRIPTOR_VALIDATE_BLOCK_TABLE=1` outside graph mode to get one.
    """
    if consume_block_table_fault(device):
        raise IndexError(
            "native attention read or wrote through an unmapped or "
            "out-of-range block-table entry; the access was clamped and this "
            "quantum's output is invalid"
        )


def output_cache_bytes() -> int:
    """What `_outputs` holds: one output tensor per (device, rows, heads) ever attended at, module-global, never freed. KB-scale, and named so it is not an unattributed remainder."""
    return sum(t.numel() * t.element_size() for t in _outputs.values())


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
                                block_table, int(block_tokens),
                                ensure_fault_flag(query.device), output)
    return output.transpose(1, 2)


# Diagnostic, 2026-08-24. Since the v6 kernel the defect it hunts is detected
# on device -- `kv_offset` clamps a bad entry and sets the fault flag, so a
# table defect is a named failure rather than silent corruption, including
# under graph replay. This check remains the *diagnosis* tool: the flag says
# only that a fault happened, this names the row, positions and blocks. Off by
# default -- it is a host-side sync per decode step.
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
