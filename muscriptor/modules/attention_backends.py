"""Pluggable KV-cache and decode attention backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch.nn import functional as F

from muscriptor.modules.paged_kv import (
    BLOCK_TOKENS,
    KVArena,
    KVPagesExhausted,
    blocks_for_tokens,
    mapped_whole_active,
    padded_length_for,
    pool_for,
    record_shortfall,
)
from muscriptor.modules.streaming import State


@dataclass(frozen=True)
class SequenceRanges:
    """Per-row KV bounds; device tensors are canonical for CUDA backends."""

    starts: torch.Tensor
    ends: torch.Tensor
    host: tuple[tuple[int, int], ...] | None = None
    # The arena these ranges address, not a loose `(table, block_tokens)`
    # pair: those are two things that must agree, which is the shape of the
    # defect `KVArena` exists to remove. `None` on the dense path, which
    # materialises the KV and needs no table.
    arena: KVArena | None = None
    append_k: torch.Tensor | None = None
    append_v: torch.Tensor | None = None
    maximum_end: int | None = None
    physical_rows: torch.Tensor | None = None


@dataclass(frozen=True)
class RaggedLayout:
    """Packed row boundaries for a variable-length causal sequence."""

    offsets: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.offsets) < 2 or self.offsets[0] != 0:
            raise ValueError("ragged offsets must start at zero")
        if any(
            end <= start
            for start, end in zip(self.offsets, self.offsets[1:], strict=False)
        ):
            raise ValueError("ragged rows must be non-empty and increasing")

    @property
    def row_count(self) -> int:
        return len(self.offsets) - 1

    @property
    def token_count(self) -> int:
        return self.offsets[-1]

    @property
    def row_lengths(self) -> tuple[int, ...]:
        return tuple(
            end - start
            for start, end in zip(self.offsets, self.offsets[1:], strict=False)
        )

    def local_positions(self, *, device: torch.device) -> torch.Tensor:
        """Return each packed token's zero-based position within its row."""
        lengths = torch.tensor(self.row_lengths, dtype=torch.long, device=device)
        row_starts = torch.repeat_interleave(
            torch.tensor(self.offsets[:-1], dtype=torch.long, device=device),
            lengths,
        )
        return torch.arange(self.token_count, dtype=torch.long, device=device) - row_starts

    def block_diagonal_causal_mask(self, *, device: torch.device) -> torch.Tensor:
        """Build an explicit packed block-diagonal causal mask.

        The result uses ``[query_token, key_token]`` layout and ``True`` for
        permitted attention edges.  It is a standard-operator oracle for
        validating packed first-token semantics; production kernels should
        consume ``offsets`` directly instead of materializing this O(T^2)
        tensor.
        """
        lengths = torch.tensor(self.row_lengths, dtype=torch.long, device=device)
        row_ids = torch.repeat_interleave(
            torch.arange(self.row_count, dtype=torch.long, device=device),
            lengths,
        )
        local_positions = self.local_positions(device=device)
        return (row_ids[:, None] == row_ids[None, :]) & (
            local_positions[:, None] >= local_positions[None, :]
        )


ValidRanges = SequenceRanges | None
AttentionBackendName = Literal[
    "torch-dense",
    "cuda-contiguous",
]


@dataclass(frozen=True)
class AttentionBackendSelection:
    requested: AttentionBackendName
    selected: str
    supports_hot_replacement: bool
    reason: str


class AttentionBackend(Protocol):
    """Attention-specific state and compute used by a streaming layer."""

    name: str
    supports_hot_replacement: bool
    supports_packed_ragged: bool

    def init_state(
        self,
        *,
        batch_size: int,
        sequence_length: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> State: ...

    def increment_step(self, state: State, increment: int) -> None: ...

    def increment_rows(
        self,
        state: State,
        rows: torch.Tensor,
        increment: int,
        host_rows: tuple[int, ...] | None = None,
    ) -> None: ...

    def reset_rows(
        self,
        state: State,
        rows: torch.Tensor,
        offset: int,
        host_rows: tuple[int, ...] | None = None,
    ) -> None: ...

    def copy_rows_from(
        self,
        state: State,
        source_state: State,
        destination_rows: torch.Tensor,
        source_rows: torch.Tensor,
        destination_host_rows: tuple[int, ...] | None = None,
        source_host_rows: tuple[int, ...] | None = None,
    ) -> None: ...

    def complete_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        state: State | None,
    ) -> tuple[torch.Tensor, torch.Tensor, ValidRanges]: ...

    def complete_kv_ragged(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        state: State,
        layout: RaggedLayout,
        *,
        physical_rows: torch.Tensor | None = None,
    ) -> SequenceRanges: ...

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid_ranges: ValidRanges,
    ) -> torch.Tensor: ...

    def attend_ragged(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layout: RaggedLayout,
    ) -> torch.Tensor: ...


class TorchDenseBackend:
    """Current contiguous PyTorch SDPA path and diagnostic ragged fallback."""

    name = "torch-dense"
    supports_hot_replacement = False
    supports_packed_ragged = True

    def init_state(
        self,
        *,
        batch_size: int,
        sequence_length: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> State:
        # Whole blocks plus one graph quantum of write headroom; see
        # `padded_length_for`, which the KV pool is sized from as well.
        padded_length = padded_length_for(sequence_length)
        blocks_per_row = blocks_for_tokens(padded_length)
        blocks = blocks_per_row * batch_size
        pool = pool_for(device, dtype, num_heads, head_dim)
        lease: list[int] | None = None
        if pool is None:
            # No supply declared -- a CPU state, a standalone generate, a test.
            # This state behaves exactly as it did before any pool existed: its
            # own storage, mapped whole.
            storage = torch.full(
                (2, blocks, BLOCK_TOKENS, num_heads, head_dim),
                float("nan"),
                device=device,
                dtype=dtype,
            )
        elif mapped_whole_active():
            # Every block mapped at open, from wherever the supply has them,
            # because this caller writes its whole extent in one forward and
            # no growth decision could run in between. Refused only when the
            # supply is genuinely empty -- the layout is not a requirement,
            # which is what `mapped_whole` replacing `contiguous_allocation`
            # says and what stops fragmentation refusing a prefill.
            storage = pool.reserve_storage()
            lease = pool.acquire(blocks)
            if lease is None:
                # The borrower registered above has to come back, or the
                # supply can never free its storage again.
                pool.release_borrower()
                record_shortfall(pool.key, blocks, pool.free_blocks)
                raise KVPagesExhausted(
                    f"{blocks} pages wanted, {pool.free_blocks} free"
                )
        else:
            # The pool itself, and **nothing reserved from it**. A paged
            # arena asks for a page when a row reaches a block boundary, so
            # what it never reaches is a page another lane can have. That is
            # the reclaim; it is also why running out is a real runtime
            # condition, answered by preemption rather than by waiting.
            storage = pool.reserve_storage()
        return {
            # Storage, addressing, geometry and lifetime as one object with its
            # invariants checked once -- see `KVArena`. A paged lease is a set
            # of blocks from wherever the supply had them, so a row's pages are
            # genuinely scattered and every read goes through the table; a
            # contiguous lease arrives with its table already written.
            "kv": KVArena(
                storage,
                rows=batch_size,
                capacity=int(sequence_length),
                padded_capacity=padded_length,
                # The lease **is** the table: a consecutive run mapped whole,
                # row-major. Handing over the numbers rather than a tensor is
                # what keeps the arena from reading them back off the device --
                # 56 of the 60 synchronisations an admission used to cost.
                table_blocks=lease,
                blocks=lease,
                pool=pool,
                paged=pool is not None,
            ),
            "offset": 0,
            "row_offsets": None,
            "valid_starts": None,
            "row_offsets_host": None,
            "valid_starts_host": None,
        }

    @staticmethod
    def _materialize_row_offsets(state: State) -> torch.Tensor:
        row_offsets = state["row_offsets"]
        if row_offsets is not None:
            return row_offsets
        arena = state["kv"]
        row_offsets = torch.full(
            (arena.rows,),
            int(state["offset"]),
            dtype=torch.long,
            device=arena.device,
        )
        state["row_offsets"] = row_offsets
        state["valid_starts"] = torch.zeros_like(row_offsets)
        state["row_offsets_host"] = [int(state["offset"])] * len(row_offsets)
        state["valid_starts_host"] = [0] * len(row_offsets)
        return row_offsets

    def increment_step(self, state: State, increment: int) -> None:
        if state["row_offsets"] is None:
            state["offset"] += increment
            return
        if not state.get("shared_offset_tensor", False):
            state["row_offsets"] += increment
        if state.get("shared_metadata_owner", True):
            for row in range(len(state["row_offsets_host"])):
                state["row_offsets_host"][row] += increment

    def increment_rows(
        self,
        state: State,
        rows: torch.Tensor,
        increment: int,
        host_rows: tuple[int, ...] | None = None,
    ) -> None:
        row_offsets = self._materialize_row_offsets(state)
        if not state.get("shared_offset_tensor", False):
            row_offsets[rows] += increment
        if state.get("shared_metadata_owner", True):
            for row in host_rows if host_rows is not None else rows.tolist():
                state["row_offsets_host"][row] += increment

    def reset_rows(
        self,
        state: State,
        rows: torch.Tensor,
        offset: int,
        host_rows: tuple[int, ...] | None = None,
    ) -> None:
        row_offsets = self._materialize_row_offsets(state)
        host = tuple(host_rows) if host_rows is not None else tuple(rows.tolist())
        # A lazily-mapped state gives these rows' pages up rather than zeroing
        # them here; whoever takes one next is handed it zeroed. The pages
        # become available to whichever row grows next, which is the only
        # reclaim available while admission still reserves a whole length.
        tables = state.get("block_tables")
        if tables is not None:
            # OWNER ONLY. `SharedBlockTables` holds the mapping for every layer at once while `reset_state_rows` drives this method once per layer.
            # Unguarded, layer 1 released and re-took the pages layer 0 had just written, layer 2 did it to layer 1, and so on -- a prefill ended with 1 of 506 positions present and the model decoded against an empty cache.
            # Output notes fell ~20x with every gate green (the output-collapse incident).
            # Same guard already used three lines down for `valid_starts`: the same "shared state, per-layer call" hazard, which this site was not covered by.
            if state.get("shared_metadata_owner", True):
                tables.release_rows(host)
        else:
            # Per-layer arena, so every layer resets its own.
            state["kv"].reset_rows(rows)
        if not state.get("shared_offset_tensor", False):
            row_offsets[rows] = offset
        if state.get("shared_metadata_owner", True):
            state["valid_starts"][rows] = offset
            for row in host:
                state["row_offsets_host"][row] = offset
                state["valid_starts_host"][row] = offset

    def copy_rows_from(
        self,
        state: State,
        source_state: State,
        destination_rows: torch.Tensor,
        source_rows: torch.Tensor,
        destination_host_rows: tuple[int, ...] | None = None,
        source_host_rows: tuple[int, ...] | None = None,
    ) -> None:
        # Every device-to-host read this call needs, taken ONCE and from the host wherever the host already has the value.
        # A hot admit runs this once per LAYER with the same two row tensors, so a read the host can't answer is paid `layers` times for one answer.
        # Row indices: `slot_state_rows` builds these tensors from a Python tuple, so the caller has the integers before the tensor exists. Same idiom `increment_rows` uses.
        # Offsets and starts: the state carries `row_offsets_host` / `valid_starts_host`, kept in lockstep with the device tensors and ALIASED ACROSS EVERY LAYER by `bind_continuous_decode_metadata`
        # -- one mirror, not one per layer. `complete_kv` already reads it instead of synchronising, so a stale mirror would mean decode is already wrong.
        # `.tolist()` fallback keeps a state with no mirror (a fresh prefill that never materialised its offsets) correct without a special case at the call site.
        destination_host = (
            tuple(destination_host_rows)
            if destination_host_rows is not None
            else tuple(destination_rows.tolist())
        )
        source_host = (
            tuple(source_host_rows)
            if source_host_rows is not None
            else tuple(source_rows.tolist())
        )
        self.reset_rows(state, destination_rows, 0, destination_host)
        source_arena = source_state["kv"]
        source_offsets = source_state["row_offsets"]
        source_offsets_host = source_state.get("row_offsets_host")
        source_starts = source_state["valid_starts"]
        source_starts_host = source_state.get("valid_starts_host")
        if source_offsets is None:
            # One shared offset and no per-row table: a prefill that has never
            # diverged. Every row ends at the same place and no read is needed.
            shared_end = int(source_state["offset"])
            source_offsets = torch.full(
                (source_arena.rows,),
                shared_end,
                dtype=torch.long,
                device=source_arena.device,
            )
            ends_host = tuple(shared_end for _ in source_host)
        elif source_offsets_host is not None:
            ends_host = tuple(source_offsets_host[row] for row in source_host)
        else:
            ends_host = tuple(
                source_offsets.index_select(
                    0, source_rows.to(source_offsets.device)
                ).tolist()
            )
        if source_starts is None:
            source_starts = torch.zeros_like(source_offsets)
            starts_host = tuple(0 for _ in source_host)
        elif source_starts_host is not None:
            starts_host = tuple(source_starts_host[row] for row in source_host)
        else:
            starts_host = tuple(
                source_starts.index_select(
                    0, source_rows.to(source_starts.device)
                ).tolist()
            )
        arena = state["kv"]
        # Adopt the prefill's pages, or copy its bytes. Prefill leases from the same supply the session draws on, so both sides of an install are ranges of one tensor
        # and the prefix changes owner by rewriting the block table instead of moving anything.
        # Where no pool was declared each layer owns its storage, so there is no shared block space and the copy is the only thing that works -- `adoptable_from` is that fork, asked once.
        adopting = arena.adoptable_from(source_arena)
        tables = state.get("block_tables")
        if tables is not None and not adopting:
            # The destination has to be able to address the prefix before it is
            # written: a lazily-mapped arena holds no page for a row that has
            # not decoded yet, and an install arrives with the whole prefill
            # behind it. An adopting row needs none of this -- its pages arrive
            # already holding the prefill, so drawing fresh ones from the supply
            # would both double the demand and overwrite what it came for.
            tables.ensure(tuple(destination_host), tuple(ends_host))
        for destination, source, end, start in zip(
            destination_host, source_host, ends_host, starts_host, strict=True
        ):
            if adopting:
                mapped = arena.adopt_row(source_arena, destination, source, end)
                # `_mapped` is one list shared by every layer of the state --
                # they map the same logical extent for a row or none of it --
                # so the owner sets it and the rest inherit, exactly as
                # `release_rows` above is owner-only for the same reason.
                if tables is not None and state.get("shared_metadata_owner", True):
                    tables.set_mapped(destination, mapped)
            else:
                arena.copy_row(source_arena, destination, source, end)
            if not state.get("shared_offset_tensor", False):
                state["row_offsets"][destination] = end
            if state.get("shared_metadata_owner", True):
                state["valid_starts"][destination] = source_starts[source]
                state["row_offsets_host"][destination] = end
                state["valid_starts_host"][destination] = start

    @staticmethod
    def _prefill_through_table(
        k: torch.Tensor,
        v: torch.Tensor,
        arena: KVArena,
        end: int,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Write a pool-borrowed prefill's KV by block table, not by `slab`.

        Why the table and not the view: `slab` is `storage[:, base : base + span]`, so the address it writes through moves with the lease's base block. Two consequences, both of them why prefill is here:
          * a CUDA Graph bakes that address, so no capture of a prefill forward can be replayed against a different lease -- identical lease addresses recur for only 4.9% of prefills;
          * a view needs the blocks CONSECUTIVE, the only reason the pool is ever asked for a run, and the only way a request is refused while thousands of pages are free.
        Through the table both go away: pages become the table's CONTENTS, which a replay reads at replay time and a supply may satisfy from wherever it has them.

        Nothing is read back. The slab branch returns `cache[0, :, : end + steps]`, which for a prefill is exactly the `k` it wrote one line earlier --
        a prefill state is freshly allocated and its cursor advances only AFTER the forward, so `end` is 0 here.
        Gathering the prefix back through the table costs a prompt-sized copy per layer to recover a tensor already in hand; an earlier attempt did that and paid heavily.

        The cast is the one thing the read-back was not free of: the cache may hold a narrower dtype than the projection, and the slab branch attends on the STORED values.
        """
        if end:
            raise RuntimeError(
                "a pool-borrowed prefill writes from position 0 exactly once; "
                f"this state is already at {end}"
            )
        # The three facts `physical_positions` would otherwise ask the device
        # for, established here from numbers the host already holds. Positions
        # are `0 .. steps - 1` by construction two lines below, so only the
        # upper bound and the mapping need stating -- and both are O(rows) host
        # arithmetic against no tensor at all.
        steps = k.shape[1]
        if steps > arena.padded_capacity:
            raise IndexError(
                f"a {steps}-position prefill exceeds the {arena.padded_capacity} "
                "positions this arena addresses"
            )
        if not arena.rows_are_mapped_whole():
            raise IndexError(
                "a prefill arena addresses every block it was lent; this one "
                "has unmapped rows"
            )
        rows = torch.arange(arena.rows, device=arena.device, dtype=torch.long)
        starts = torch.zeros(arena.rows, device=arena.device, dtype=torch.long)
        for half, values in ((0, k), (1, v)):
            arena.scatter(half, rows, starts, values, caller_checked_bounds=True)
        cache_dtype = arena.storage.dtype
        return (
            k if k.dtype == cache_dtype else k.to(cache_dtype),
            v if v.dtype == cache_dtype else v.to(cache_dtype),
            None,
        )

    def complete_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        state: State | None,
    ) -> tuple[torch.Tensor, torch.Tensor, ValidRanges]:
        if state is None:
            return k, v, None
        arena = state["kv"]
        steps = k.shape[1]
        if state["row_offsets"] is None:
            end = state["offset"]
            if arena.borrowed:
                return self._prefill_through_table(k, v, arena, end)
            # Private allocation: it owns one consecutive block of storage for
            # its whole life, so `slab` is a legitimate view of it and there is
            # no table indirection to pay for. This is the standalone
            # MuScriptor path -- no pool was declared -- and the multi-step
            # `generate` loop reaches it with `end > 0`, which is why the
            # branch above asserts what only a pool-borrowed prefill can.
            cache = arena.slab()
            cache[0, :, end : end + steps] = k
            cache[1, :, end : end + steps] = v
            return cache[0, :, : end + steps], cache[1, :, : end + steps], None
        physical_rows = state.get("active_rows")
        physical_rows_host = state.get("active_rows_host")
        if physical_rows is None:
            physical_rows = torch.arange(
                k.shape[0], device=k.device, dtype=torch.long
            )
            physical_rows_host = tuple(range(k.shape[0]))
        starts_host = [state["valid_starts_host"][row] for row in physical_rows_host]
        offsets_host = [state["row_offsets_host"][row] for row in physical_rows_host]
        ends_host = [offset + steps for offset in offsets_host]
        maximum_end = max(ends_host)
        # Through the block table, not by slicing a row's slab. With the
        # identity table this writes and reads exactly the bytes the slice did
        # -- which is the point: the access path moves first and provably
        # changes nothing, so when the table stops being the identity the only
        # thing that changed is the table.
        starts = torch.tensor(
            offsets_host, dtype=torch.long, device=arena.device
        )
        for half, values in ((0, k), (1, v)):
            arena.scatter(half, physical_rows, starts, values)
        ranges = SequenceRanges(
            starts=state["valid_starts"].index_select(0, physical_rows),
            ends=state["row_offsets"].index_select(0, physical_rows) + steps,
            host=tuple(zip(starts_host, ends_host, strict=True)),
        )
        # `valid_ends` because `maximum_end` is the batch maximum: a row
        # shorter than it holds no pages beyond its own end since A3, and the
        # lookup raised there (output-collapse D1).
        # `ranges` already masks that tail in attention, so reading it as zeros
        # changes no result -- it only stops the read from being illegal.
        row_ends = ranges.ends
        return (
            arena.gather(0, physical_rows, maximum_end, valid_ends=row_ends),
            arena.gather(1, physical_rows, maximum_end, valid_ends=row_ends),
            ranges,
        )

    def complete_kv_ragged(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        state: State,
        layout: RaggedLayout,
        *,
        physical_rows: torch.Tensor | None = None,
    ) -> SequenceRanges:
        """Append packed K/V rows and return their per-row cache ranges.

        ``k``/``v`` use ``[total_tokens, heads, head_dim]``. The method is
        intentionally backend-neutral and does not perform attention. Tensor
        writes use one indexed scatter; production CUDA backends can replace
        this reference contract with a fused append once validated.
        """
        if k.ndim != 3 or v.shape != k.shape:
            raise ValueError("packed K/V tensors must share rank-three shape")
        if k.shape[0] != layout.token_count:
            raise ValueError("packed K/V tensors do not match ragged layout")
        cache = state["kv"].slab()
        if cache.ndim != 5 or cache.shape[0] != 2:
            raise ValueError("ragged append requires a two-plane KV cache")
        if k.device != cache.device or v.device != cache.device:
            raise ValueError("packed K/V and KV cache must share a device")
        if k.shape[1:] != cache.shape[3:]:
            raise ValueError("packed K/V heads do not match KV cache")
        if state.get("shared_offset_tensor", False):
            raise NotImplementedError(
                "packed ragged append requires per-layer offset ownership"
            )
        row_count = layout.row_count
        if physical_rows is None:
            physical_rows = torch.arange(
                row_count,
                dtype=torch.long,
                device=cache.device,
            )
        if physical_rows.ndim != 1 or physical_rows.numel() != row_count:
            raise ValueError("physical row count does not match ragged layout")
        if physical_rows.device != cache.device:
            physical_rows = physical_rows.to(cache.device)
        rows_host = physical_rows.detach().cpu().tolist()
        if len(set(rows_host)) != row_count:
            raise ValueError("physical rows must be unique")
        if any(row < 0 or row >= cache.shape[1] for row in rows_host):
            raise ValueError("physical row is outside KV cache")
        row_offsets = self._materialize_row_offsets(state)
        lengths = torch.tensor(
            layout.row_lengths, dtype=torch.long, device=cache.device
        )
        old_ends = row_offsets.index_select(0, physical_rows)
        new_ends = old_ends + lengths
        if int(new_ends.max().item()) > cache.shape[2]:
            raise ValueError("ragged append exceeds KV cache capacity")
        compact_rows = torch.repeat_interleave(
            torch.arange(row_count, dtype=torch.long, device=cache.device),
            lengths,
        )
        token_rows = physical_rows.index_select(0, compact_rows)
        token_positions = torch.repeat_interleave(old_ends, lengths) + layout.local_positions(
            device=cache.device
        )
        cache_k = k if k.dtype == cache.dtype else k.to(cache.dtype)
        cache_v = v if v.dtype == cache.dtype else v.to(cache.dtype)
        cache[0].index_put_((token_rows, token_positions), cache_k)
        cache[1].index_put_((token_rows, token_positions), cache_v)
        row_offsets.index_copy_(0, physical_rows, new_ends)
        starts = [
            int(state["valid_starts_host"][row])
            for row in rows_host
        ]
        ends = [int(end) for end in new_ends.detach().cpu().tolist()]
        for row, end in zip(rows_host, ends, strict=True):
            state["row_offsets_host"][row] = end
        return SequenceRanges(
            starts=torch.tensor(starts, dtype=torch.long, device=cache.device),
            ends=torch.tensor(ends, dtype=torch.long, device=cache.device),
            host=tuple(zip(starts, ends, strict=True)),
            maximum_end=max(ends),
            physical_rows=physical_rows,
        )

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid_ranges: ValidRanges,
    ) -> torch.Tensor:
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)
        query_steps, key_steps = q_t.shape[2], k_t.shape[2]
        if valid_ranges is not None:
            if query_steps != 1:
                raise NotImplementedError("ragged attention requires T_q=1")
            if valid_ranges.host is None:
                raise RuntimeError("torch-dense ragged attention requires host ranges")
            rows = [
                F.scaled_dot_product_attention(
                    q_t[row : row + 1],
                    k_t[row : row + 1, :, start:end],
                    v_t[row : row + 1, :, start:end],
                    dropout_p=0.0,
                )
                for row, (start, end) in enumerate(valid_ranges.host)
            ]
            return torch.cat(rows, dim=0)
        if query_steps == 1:
            return F.scaled_dot_product_attention(q_t, k_t, v_t, dropout_p=0.0)
        if query_steps == key_steps:
            return F.scaled_dot_product_attention(
                q_t, k_t, v_t, is_causal=True, dropout_p=0.0
            )
        raise NotImplementedError(
            f"Streaming attention with T_q={query_steps} and T_k={key_steps} "
            "is not supported; use T_q=1 or T_q=T_k."
        )

    @staticmethod
    def attend_ragged(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layout: RaggedLayout,
    ) -> torch.Tensor:
        """Reference packed causal attention over independent rows.

        Inputs use ``[total_tokens, heads, head_dim]``. This deliberately
        remains a correctness oracle: production CUDA dispatch will consume
        row offsets directly instead of materializing the dense mask below.
        """
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("packed attention tensors must be rank three")
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError("packed q/k/v shapes must match")
        if q.shape[0] != layout.token_count:
            raise ValueError("packed tensors do not match ragged layout")
        mask = layout.block_diagonal_causal_mask(device=q.device)
        attended = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
            dropout_p=0.0,
        )
        return attended.squeeze(0).transpose(0, 1)


class CudaContiguousBackend(TorchDenseBackend):
    """Native FP16 fused-append attention over contiguous per-row caches."""

    name = "cuda-contiguous"
    supports_hot_replacement = True
    supports_packed_ragged = True

    def __init__(self, cache_dtype: torch.dtype | None = None) -> None:
        self.cache_dtype = cache_dtype

    def init_state(self, **kwargs) -> State:
        kwargs["dtype"] = self.cache_dtype or kwargs["dtype"]
        device = kwargs["device"]
        if getattr(device, "type", None) == "cuda":
            # Eager, before any graph capture can happen: the kernel's fault
            # flag must not be allocated inside a capture (it would live in
            # that graph's private pool), and every decode session opens its
            # state before its first decode step.
            from muscriptor.modules.cuda_contiguous_attention import (
                ensure_fault_flag,
            )

            ensure_fault_flag(device)
        return super().init_state(**kwargs)

    def complete_kv(self, k, v, state):
        if state is None or state["row_offsets"] is None or k.shape[1] != 1:
            return super().complete_kv(k, v, state)
        arena = state["kv"]
        physical_rows = state.get("active_rows")
        physical_rows_host = state.get("active_rows_host")
        if physical_rows is None:
            physical_rows = torch.arange(k.shape[0], device=k.device)
            physical_rows_host = tuple(range(k.shape[0]))
        ranges = SequenceRanges(
            starts=state["valid_starts"].index_select(0, physical_rows),
            ends=state["row_offsets"].index_select(0, physical_rows) + 1,
            append_k=k,
            append_v=v,
            maximum_end=max(
                state["row_offsets_host"][row] for row in physical_rows_host
            ) + 1,
            physical_rows=physical_rows,
            arena=arena,
        )
        return arena.k, arena.v, ranges

    def attend(self, q, k, v, valid_ranges):
        if valid_ranges is None:
            output_dtype = q.dtype
            output = super().attend(q.to(k.dtype), k, v, None)
            return output.to(output_dtype)
        if q.device.type != "cuda" or q.shape[-1] != 64:
            raise RuntimeError("cuda-contiguous requires CUDA and head dimension 64")
        from muscriptor.modules.cuda_contiguous_attention import (
            contiguous_varlen_attention,
        )

        output = contiguous_varlen_attention(
            q, k, v, valid_ranges.starts, valid_ranges.ends,
            valid_ranges.append_k,
            valid_ranges.append_v, valid_ranges.physical_rows,
            block_table=valid_ranges.arena.table,
            block_tokens=valid_ranges.arena.block_tokens,
        )
        return output


def select_attention_backend(
    requested: AttentionBackendName = "torch-dense",
    *,
    capability: tuple[int, int] | None = None,
) -> tuple[AttentionBackend, AttentionBackendSelection]:
    """Construct only the explicitly selected concrete backend."""
    if requested not in {"torch-dense", "cuda-contiguous"}:
        raise ValueError(f"unknown attention backend: {requested}")
    if requested == "cuda-contiguous":
        if capability is None:
            raise RuntimeError("attention backend 'cuda-contiguous' requires CUDA")
        backend = CudaContiguousBackend()
        return backend, AttentionBackendSelection(
            requested=requested,
            selected=backend.name,
            supports_hot_replacement=True,
            reason=f"explicit native CUDA backend for sm_{capability[0]}{capability[1]}",
        )
    backend = TorchDenseBackend()
    return backend, AttentionBackendSelection(
        requested=requested,
        selected=backend.name,
        supports_hot_replacement=backend.supports_hot_replacement,
        reason="explicit dense backend",
    )
