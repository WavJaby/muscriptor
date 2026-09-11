"""Block-addressed KV storage: logical position to physical location.

A contiguous cache gives row `r` a private slab of `capacity` tokens -- address `(r * capacity + t)`, and the row costs its whole slab whatever it uses.
Paged storage breaks the slab into fixed-size blocks and puts a table between: position `t` of row `r` lives in block `table[r, t // block_tokens]`, at offset `t % block_tokens`.

Two things here, split deliberately:
  * the ADDRESSING functions know nothing about who owns a block, which is what lets them be tested against a deliberately shuffled table instead of whatever order an allocator produces;
  * `KVBlockPool` owns device memory and lends ranges of it, and knows nothing about what a block holds.
Neither decides POLICY -- how much a lane may take, or whether one more row is safe to admit. That stays with the scheduler, where the deadlock proof is.

`BLOCK_TOKENS` is 16 rather than a byte quantity because address arithmetic needs a fixed TOKEN count while a pool needs a fixed BYTE count.
At heads=8 dim=64 fp16 K+V one token of one layer is exactly 2048 bytes, so a 16-token block is 32 KiB and the two units reconcile: layer count changes how many blocks a row takes, never how big a block is.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from muscriptor.modules.device_virtual_memory import (
    DeviceVirtualMemory,
    supported as virtual_memory_supported,
)


class KVPagesExhausted(RuntimeError):
    """A row needed a page and the supply it draws from had none.

    Its own type because the caller's answer is not "retry": it is either to
    preempt a row and recompute its KV, or to admit less work. Recorded rather
    than guessed at -- see `pool_shortfalls` for the same reasoning one level
    up.
    """


BLOCK_TOKENS = 16
# No block maps here. Distinct from block 0, which is a perfectly good block.
UNMAPPED = -1


# The largest decode quantum a captured CUDA Graph replays. A capture writes
# every step of its quantum for the whole batch, including steps whose tokens
# are discarded because a row finished early, so the arena needs room past the
# last position a row may legally address. Without it the batch's furthest row
# refuses graph decode for its final steps -- and one row refusing drops the
# whole batch to the per-token path.
MAX_GRAPH_QUANTUM = 8


def padded_length_for(
    sequence_length: int, *, block_tokens: int = BLOCK_TOKENS
) -> int:
    """Positions an arena allocates for a row that may address `sequence_length`.

    Whole blocks, so a logical position always has a block to live in, plus
    `MAX_GRAPH_QUANTUM` of write headroom -- see above. One definition, because
    the KV pool is sized from this and the arena is allocated from it: two
    copies that disagree by one block mean the pool cannot serve the arena it
    was sized for.
    """
    return blocks_for_tokens(
        int(sequence_length) + MAX_GRAPH_QUANTUM, block_tokens=block_tokens
    ) * block_tokens


def page_bytes_for(
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    *,
    block_tokens: int = BLOCK_TOKENS,
) -> int:
    """Bytes one page holds: K and V, `block_tokens` positions, one layer.

    Module-level so a caller sizing a supply *before* it has a pool asks the
    same question the pool answers, rather than repeating the arithmetic. The
    two disagreeing is how a page-to-block conversion was once wrong by the
    ratio between 48 KiB and 32 KiB, silently.
    """
    return (
        2
        * int(block_tokens)
        * int(num_heads)
        * int(head_dim)
        * torch.empty((), dtype=dtype).element_size()
    )


def blocks_for_tokens(token_count: int, *, block_tokens: int = BLOCK_TOKENS) -> int:
    """Blocks that hold `token_count` positions, rounding up."""
    if token_count <= 0:
        return 0
    return -(-int(token_count) // int(block_tokens))


def contiguous_block_table(
    rows: int,
    capacity: int,
    *,
    block_tokens: int = BLOCK_TOKENS,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """The table a contiguous cache implies: row `r` owns consecutive blocks.

    Not the layout paging exists for -- it reproduces exactly what a slab does.
    It is the identity case, useful for showing that a paged read of a
    contiguous allocation is the same tensor, so any later difference is the
    table and not the addressing.
    """
    per_row = blocks_for_tokens(capacity, block_tokens=block_tokens)
    return (
        torch.arange(rows * per_row, dtype=torch.long, device=device)
        .view(rows, per_row)
    )


class KVArena:
    """One layer's KV: its storage, how that storage is addressed, and who owns it.

    Was thirteen keys in a plain dict mutated from five modules, every invariant between them re-asserted -- or forgotten -- at each site.
    Three defects found while declaring the first pool were all that shape: a table numbered in absolute pool blocks against an arena-local cache; a borrowed range whose only owner was a dropped reference;
    and `capacity` (what the row may address) sitting beside `cache.shape[2]` (what was allocated) as interchangeable synonyms.

    The contract, stated once and enforced on every table write: `table[r, i]` is a block index into `storage`, which is block space `[2, blocks, block_tokens, heads, head_dim]`
    -- and for a borrowed arena IS THE POOL ITSELF, not a view of the range it was lent.
    So there is exactly one block numbering and "absolute" vs "arena-local" stop being two things that can disagree. They disagreed once already, in opposite directions, with a self-consistent test on each side.

    Geometry comes from the TABLE, not the storage shape: rows and addressable blocks are what this arena was lent; the storage is however large the supply happens to be.

    Deliberately NOT owned here: the per-row cursors (`offset`, `row_offsets`, `valid_starts` + host mirrors).
    Those stay dict keys because `bind_continuous_decode_metadata` shares ONE tensor across every layer and the CUDA Graph runtime reaches for them generically across the whole model state.
    Folding them in would give each layer its own and cost a per-layer indexed increment on every token. Storage and addressing are per-layer; cursors are not.

    Every row operation lives here rather than at the call site because each one is addressing.
    Four places used to slice `cache[:, row, :end]` directly -- correct only while a row's blocks ran consecutively, and saying so nowhere.
    `slab` is now the one place that reading exists, and it refuses an arena it would read at the wrong addresses.
    """

    __slots__ = (
        "storage", "_table", "_contiguous", "_base_block", "_rows",
        "_blocks_per_row", "block_tokens", "capacity", "_pool", "_held",
        "_mapped", "_spare", "_host_table",
    )

    def __init__(
        self,
        storage: torch.Tensor,
        *,
        rows: int,
        capacity: int,
        padded_capacity: int | None = None,
        block_tokens: int = BLOCK_TOKENS,
        table: torch.Tensor | None = None,
        table_blocks: Sequence[int] | None = None,
        blocks: list[int] | None = None,
        pool: KVBlockPool | None = None,
        paged: bool = False,
    ) -> None:
        if storage.ndim != 5 or storage.shape[0] != 2:
            raise ValueError(
                "arena storage is block space: [2, blocks, block_tokens, "
                f"heads, head_dim], not {tuple(storage.shape)}"
            )
        if int(storage.shape[2]) != int(block_tokens):
            raise ValueError(
                f"storage holds {int(storage.shape[2])}-token blocks against a "
                f"{block_tokens}-token table"
            )
        padded = (
            padded_length_for(capacity, block_tokens=block_tokens)
            if padded_capacity is None
            else int(padded_capacity)
        )
        per_row = blocks_for_tokens(padded, block_tokens=block_tokens)
        if per_row * block_tokens != padded:
            raise ValueError(
                f"a blocked arena holds whole blocks: {padded} positions is "
                f"not a multiple of {block_tokens}"
            )
        if capacity > padded:
            raise ValueError(
                f"capacity {capacity} exceeds the {padded} positions allocated"
            )
        self.storage = storage
        self.block_tokens = int(block_tokens)
        self._rows = int(rows)
        self._blocks_per_row = int(per_row)
        self._table = None
        self._contiguous = False
        self._base_block = None
        # Which blocks each row addresses, on the host, **when the host knows**.
        # `None` means it does not: the `table` setter is handed a tensor
        # somebody else built and cannot say what is in it without a device
        # read, which is the read this exists to avoid. Populated only by
        # `_adopt_host_table`, where the caller arrived holding the numbers.
        self._host_table: list[list[int]] | None = None
        self._pool = pool if paged else None
        self._held: set[int] | None = set() if paged else None
        # **Mapped whole, or grown into -- and that is independent of who owns
        # the storage and of where the blocks are.** The rule used to be
        # "private arenas are mapped whole, borrowed arenas grow", because
        # prefill wrote through `slab`, which needs consecutive blocks, and only
        # a private allocation had them. Two separations later -- a pool that
        # lends to prefill at all, and a prefill that addresses through its
        # table -- the questions are apart: `table`/`table_blocks is not None`
        # says the caller already knows where every block goes, whether it owns
        # them or borrowed them and whether or not they are adjacent, and
        # `_held` says only who has to get them back.
        if table is not None and table_blocks is not None:
            raise ValueError("a table arrives as a tensor or as host blocks, not both")
        self._spare: list[int] = list(blocks or ())
        if self._held is not None:
            # Before the table is written, because validation checks that a
            # borrowed arena addresses only blocks it holds.
            self._held.update(self._spare)
        if table_blocks is not None:
            # **The caller already knows these numbers, so nothing is read back
            # from the device.** Almost every device-to-host synchronisation an
            # admission used to cost came from four sites here -- once per layer
            # each -- asking what was in a table the caller had just built. On
            # the admission path, which is launch-bound where decode is not.
            #
            # The validation is not weakened by moving it: it now runs
            # **before** the tensor exists, so an illegal table cannot be
            # built rather than being detected once it has been.
            self._adopt_host_table(table_blocks, storage.device)
            self._mapped = [per_row] * int(rows)
            if self._held is not None:
                # Blocks the table already addresses are mapped, not spare.
                # `unmapped_pages` is this arena's reserve, and a mapped block
                # offered back as a reserve would be lent to a second row.
                addressed = {int(block) for block in table_blocks}
                addressed.discard(UNMAPPED)
                self._spare = [
                    block for block in self._spare if block not in addressed
                ]
        elif table is not None:
            self.table = table
            self._mapped = [per_row] * int(rows)
            if self._held is not None:
                addressed = {
                    block
                    for block in table.reshape(-1).tolist()
                    if block != UNMAPPED
                }
                self._spare = [
                    block for block in self._spare if block not in addressed
                ]
        elif self._held is not None:
            self._mapped = [0] * int(rows)
            self.table = torch.full(
                (int(rows), per_row),
                UNMAPPED,
                dtype=torch.long,
                device=storage.device,
            )
        else:
            self.table = contiguous_block_table(
                rows, padded, block_tokens=block_tokens, device=storage.device
            )
            self._mapped = [per_row] * int(rows)
        # What a row may legally address, which is NOT `padded_capacity`: the allocation rounds up to whole blocks and the transformer's `position_capacity` does not,
        # so a bound read off the padded number lets a row overrun it -- a device-side assert, not a Python error.
        self.capacity = int(capacity)

    # -- addressing -------------------------------------------------------
    @property
    def table(self) -> torch.Tensor:
        return self._table

    @table.setter
    def table(self, table: torch.Tensor) -> None:
        """Validated on **every** write, not only at construction.

        A contract checked once in a constructor is a convention -- anything holding the object can replace the table afterwards. Checking here makes it an invariant.
        Cost is one `.max()` per table WRITE: construction and reorder, never the token loop.

        A block table is never an INFERENCE TENSOR, and this is the one place that can hold that.
        A tensor created under `torch.inference_mode()` is one for life and every in-place write to it from ordinary mode raises, while the table's writers (`ensure`, `release_rows`, `adopt_row`)
        are bookkeeping that runs outside inference mode by definition. Prefill runs INSIDE it, so an arena allocated there would hand the session a table nothing could ever remap.
        Enforced here rather than at each allocation site because there are three and they would drift; the clone costs one small copy per table, twice in an arena's life, and only when needed.
        """
        if torch.is_inference(table):
            with torch.inference_mode(False):
                table = table.clone()
        self._contiguous = self._validate_table(table)
        # The first block, taken here because the validation above is already
        # on the host side of a sync and a table is written twice in an arena's
        # life. `slab` needed it per call -- once a layer during prefill's first
        # token -- to learn a number that cannot change until this setter runs
        # again.
        self._base_block = (
            int(table.reshape(-1)[0])
            if self._contiguous and table.numel()
            else None
        )
        # Not derived from `table` here, deliberately. This setter polices a
        # tensor built elsewhere -- `SharedBlockTables` and `reorder` -- and
        # those go on to write it **in place**, so any mirror taken now would
        # be stale by the next growth. The host knowing or not knowing is the
        # fact `adoptable_from` needs, and `None` states it.
        self._host_table = None
        self._table = table

    def _adopt_host_table(
        self, table_blocks: Sequence[int], device: torch.device
    ) -> None:
        """Build the table from block numbers the caller already holds.

        Same contract `_validate_table` enforces, checked on the HOST and therefore before the tensor exists rather than after.
        The device tensor is produced once -- `arange` when the run is consecutive, so even that is generated on the device instead of copied to it.

        Kept separate from the `table` setter, not folded into it: the setter polices a tensor somebody else built (what `SharedBlockTables` and `reorder` hand it), and neither can say what the numbers are without reading them.
        Two callers, two states of knowledge; collapsing them puts a device read back on the path this exists to clear.
        """
        rows, per_row = self._rows, self._blocks_per_row
        numbers = [int(block) for block in table_blocks]
        if len(numbers) != rows * per_row:
            raise ValueError(
                f"{len(numbers)} blocks do not address a {rows}x{per_row}-block "
                "arena"
            )
        mapped = [block for block in numbers if block != UNMAPPED]
        if mapped and max(mapped) >= self.total_blocks:
            raise ValueError(
                f"table addresses block {max(mapped)} of storage that holds "
                f"{self.total_blocks}"
            )
        if mapped and self._held is not None:
            trespass = [block for block in mapped if block not in self._held]
            if trespass:
                raise ValueError(
                    f"table addresses block {trespass[0]}, which this arena "
                    "does not hold"
                )
        first = numbers[0] if numbers else None
        self._contiguous = bool(numbers) and numbers == list(
            range(first, first + len(numbers))
        )
        self._base_block = first if self._contiguous else None
        # The whole point of this path: the caller arrived holding these
        # numbers, so record them rather than making a later reader go back to
        # the device for them. `adopt_row` is that reader.
        self._host_table = [
            numbers[row * per_row : (row + 1) * per_row] for row in range(rows)
        ]
        # **A block table is never an inference tensor** -- the same invariant
        # the `table` setter holds, and it has to be held here too because this
        # path builds the tensor instead of policing one. Prefill runs inside
        # `torch.inference_mode()`, and a table born there rejects every
        # in-place write from ordinary mode, which is every writer a table has:
        # `ensure`, `release_rows`, `adopt_row`.
        with torch.inference_mode(False):
            if self._contiguous:
                self._table = torch.arange(
                    first, first + len(numbers), dtype=torch.long, device=device
                ).view(rows, per_row)
            else:
                self._table = torch.tensor(
                    numbers, dtype=torch.long, device=device
                ).view(rows, per_row)

    def _validate_table(self, table: torch.Tensor) -> bool:
        """Check the contract and report whether the blocks run consecutively.

        Both on one pass because both need the table on the host side of a
        device sync, and a table is written twice in an arena's life --
        construction and `reorder` -- never in the token loop.
        """
        rows, per_row = self._rows, self._blocks_per_row
        if tuple(table.shape) != (rows, per_row):
            raise ValueError(
                f"table {tuple(table.shape)} does not address a "
                f"{rows}x{per_row}-block arena"
            )
        mapped = table[table != UNMAPPED]
        if mapped.numel() and int(mapped.max()) >= self.total_blocks:
            raise ValueError(
                f"table addresses block {int(mapped.max())} of storage that "
                f"holds {self.total_blocks}"
            )
        # One block numbering retires "absolute against local", but it also
        # makes every other session's pages addressable, so what the storage
        # holds is no longer the bound that matters. This is: an arena may
        # only address what it was lent. Exact while a range is contiguous;
        # A3-3 hands out pages individually and replaces the span with the set.
        if mapped.numel() and self._held is not None:
            trespass = [
                block for block in mapped.tolist() if block not in self._held
            ]
            if trespass:
                raise ValueError(
                    f"table addresses block {trespass[0]}, which this arena "
                    "does not hold"
                )
        flat = table.reshape(-1)
        run = torch.arange(
            flat.numel(), dtype=flat.dtype, device=flat.device
        ) + flat[0]
        return bool(torch.equal(flat, run))

    # -- geometry ---------------------------------------------------------
    @property
    def blocks_per_row(self) -> int:
        return self._blocks_per_row

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def padded_capacity(self) -> int:
        return self._blocks_per_row * self.block_tokens

    @property
    def total_blocks(self) -> int:
        """Blocks in the storage, which for a borrowed arena is the whole pool.

        Distinct from `rows * blocks_per_row`, which is what this arena was
        lent. The gap is every page some other session is holding.
        """
        return int(self.storage.shape[1])

    @property
    def device(self) -> torch.device:
        return self.storage.device

    @property
    def k(self) -> torch.Tensor:
        return self.storage[0]

    @property
    def v(self) -> torch.Tensor:
        return self.storage[1]

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Every tensor this arena allocates, for callers totalling storage.

        Named rather than discovered: a walker that looks for tensors in a
        dict's values cannot see through an object, and a cost measurement that
        silently misses the KV prices a row at nothing.

        **A borrowed arena does not allocate its storage -- it is the pool.** A
        caller totalling `untyped_storage().nbytes()` over these will therefore
        get the whole supply, not this arena's share. That is correct for
        "which allocations does this state pin" and wrong for "what does a row
        cost"; the second must allocate under `private_allocation()`, which is
        what `arena_cost` does.
        """
        return (self.storage, self._table)

    # -- storage views ----------------------------------------------------
    @property
    def contiguous_table(self) -> bool:
        """Whether this arena's blocks run consecutively from `table[0, 0]`.

        Recomputed on each table write, never read from the device here: the
        prefill path asks it per layer per forward, and a `.max()`-style sync
        at that rate is not free.
        """
        return self._contiguous

    def slab(self) -> torch.Tensor:
        """Row-major view `[2, rows, padded_capacity, heads, head_dim]`.

        Position `t` of row `r` sits at `r * padded_capacity + t` here, which
        holds only while the blocks are consecutive -- so it is checked, not
        assumed. Prefill wants this view rather than `gather`: it writes every
        row at one shared offset and hands attention the cache itself, and the
        same access through the table would materialise a copy the size of the
        prompt, which is the duplicate-KV transient S3 spent a cut removing.

        The sites that used to slice the storage directly had this precondition
        and stated it nowhere. A paged arena read that way is read at the wrong
        addresses with no error at all.
        """
        if not self._contiguous:
            raise ValueError(
                "a row-major view needs consecutive blocks; this arena is paged"
            )
        base = self._base_block
        span = self.rows * self.blocks_per_row
        return self.storage[:, base : base + span].reshape(
            2, self.rows, self.padded_capacity, *self.storage.shape[-2:]
        )

    # -- row operations ---------------------------------------------------
    def gather(
        self,
        half: int,
        rows: torch.Tensor,
        length: int,
        *,
        valid_ends: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return gather_rows(
            self.storage[half], self.table, rows, length,
            block_tokens=self.block_tokens,
            valid_ends=valid_ends,
        )

    def scatter(
        self,
        half: int,
        rows: torch.Tensor,
        starts: torch.Tensor,
        values: torch.Tensor,
        *,
        caller_checked_bounds: bool = False,
    ) -> None:
        scatter_tokens(
            self.storage[half], self.table, rows, starts, values,
            block_tokens=self.block_tokens,
            caller_checked_bounds=caller_checked_bounds,
        )

    def rows_are_mapped_whole(self) -> bool:
        """Whether every row addresses every block this arena was lent.

        The host-side form of what `physical_positions` otherwise asks the
        device: with this true, no position below `padded_capacity` can reach
        an `UNMAPPED` block, because there are none. `_mapped` is maintained by
        whoever writes the table, so this reads a fact rather than deriving one.
        """
        return all(mapped == self._blocks_per_row for mapped in self._mapped)

    def reset_rows(self, rows: torch.Tensor) -> None:
        """Zero every position of these rows, wherever their pages sit.

        Through the table: a row's positions are its *blocks*, which stop being
        one consecutive span the moment a row grows page by page.
        """
        held = self._table.index_select(0, rows.to(self._table.device)).reshape(-1)
        held = held[held != UNMAPPED]
        if held.numel():
            self.storage.index_fill_(1, held, 0)

    def copy_row(self, source: KVArena, destination: int, origin: int, length: int) -> None:
        """Copy positions `0..length` of one row out of another arena.

        Gather then scatter rather than one slab-to-slab copy: the two arenas
        need not agree on where either row's pages are, and after A3 they
        routinely will not. Both sides are one row, so the intermediate is the
        row's length -- not the arena's width.
        """
        if length <= 0:
            return
        origins = torch.tensor([origin], dtype=torch.long, device=source.device)
        destinations = torch.tensor(
            [destination], dtype=torch.long, device=self.device
        )
        starts = torch.zeros(1, dtype=torch.long, device=self.device)
        for half in (0, 1):
            self.scatter(
                half, destinations, starts, source.gather(half, origins, length)
            )

    def adoptable_from(self, source: KVArena) -> bool:
        """Whether a row can be taken from `source` by moving pages, not bytes.

        Three conditions, none of them a preference:
          * both arenas borrow FROM THE SAME SUPPLY -- a page can only change owner inside one pool's block numbering;
          * the source knows WHICH BLOCKS EACH ROW HOLDS, on the host. Reading them off the table is a device-to-host copy per layer per row, the cost this path exists to remove;
          * the source is not this arena.

        The second used to be `_base_block` ("the source knows where its lease starts"), which asks the same thing only of a lease that runs consecutively.
        `_host_table` asks it of any lease, so a prefill drawn from scattered pages donates exactly as one drawn from a run.
        It also retires a subtlety: `_base_block` had to be distinguished from `contiguous_table` because `adopt_row` marks a donated row `UNMAPPED` and THAT ends contiguity while leaving the lease origin intact.
        The mirror is updated by the same write, so there is no second fact to keep in step.

        False is the ordinary answer wherever no pool was declared: those arenas own their storage per layer, so there is no shared block space to move a page within and `copy_row` is the only thing that works.
        Same fork `init_state` already makes, and `SharedBlockTables.__init__` already refuses to mix the two in one state.
        """
        return (
            self is not source
            and self._pool is not None
            and self._pool is source._pool
            and self._held is not None
            and source._held is not None
            and source._host_table is not None
        )

    def adopt_row(
        self, source: KVArena, destination: int, origin: int, length: int
    ) -> int:
        """Take the pages holding `origin`'s prefix, instead of copying them.

        Returns the number of blocks the destination row now maps.

        Positions survive because both sides are block-aligned from zero: position `t` lives at offset `t % block_tokens` of block `t // block_tokens` in EITHER arena,
        so handing block `i` over preserves every position it holds exactly -- no arithmetic to get wrong, no tolerance to check. Bit-exact, not merely equivalent.

        Replaces two `gather`s and two `scatter`s over the row's whole length, per layer per row -- a large share of GPU phase time moving bytes at a rate two orders under the card.
        The cost was never the bytes.

        The source keeps table entries for rows nobody has taken yet (a batched prefill installs one row at a time and the state outlives the first install),
        so the row given away is marked `UNMAPPED` here rather than left addressing pages this arena no longer holds.
        That write also ends the source's contiguity, deliberately -- `slab` must refuse an arena with holes, and refusing is the whole reason `_contiguous` is tracked.
        The host mirror is marked in the same statement, so what a row holds and the table never disagree and a later sibling donation still needs no device read.
        """
        if length <= 0:
            return 0
        if not self.adoptable_from(source):
            raise ValueError("these arenas cannot exchange pages")
        need = blocks_for_tokens(length, block_tokens=self.block_tokens)
        if need > self._blocks_per_row:
            raise ValueError(
                f"row {destination} needs {need} blocks against the "
                f"{self._blocks_per_row} this arena addresses"
            )
        if need > source.blocks_per_row:
            raise ValueError(
                f"row {origin} holds {source.blocks_per_row} blocks, not {need}"
            )
        # Host-side, from the source's own record of what each row holds -- no
        # device read, and no assumption that the row's blocks run
        # consecutively. This is why `adoptable_from` insists the source has
        # that record.
        moved = source._host_table[origin][:need]
        if UNMAPPED in moved:
            raise ValueError(f"row {origin} does not map every page it needs")
        if not source._held.issuperset(moved):
            raise ValueError(f"row {origin} does not hold every page it maps")
        # One device write per layer, of `need` indices -- against a row-length
        # gather and scatter of K and V.
        self._table[destination, :need] = source._table[origin, :need]
        source._table[origin, :need] = UNMAPPED
        source._host_table[origin][:need] = [UNMAPPED] * need
        source._contiguous = False
        source._held.difference_update(moved)
        self._held.update(moved)
        return need

    def reorder(self, permutation: torch.Tensor) -> None:
        """Reorder logical rows -- beam search -- by moving their contents.

        Through the table, so it's correct whatever the layout, and leaving the table itself alone.
        Permuting the table looks cheaper and is wrong: the table is where a row's pages ARE, not what order the rows are in, and the two readers of an arena disagree about which they follow.
        The row-major view doesn't consult the table at all, so a permuted table reorders nothing for it -- measured: a beam run permutes three times and reads the table zero times.
        It also leaves the table non-consecutive, which retires `slab` for the rest of the arena's life.

        IN PLACE, never rebound. A captured CUDA Graph holds pointers to these exact tensors and reads their contents at every replay,
        so advanced indexing (which allocates) detaches the arena from both the graphs and the pool range still lent to it.
        """
        rows = permutation.to(self.device)
        destinations = torch.arange(self.rows, dtype=torch.long, device=self.device)
        starts = torch.zeros(self.rows, dtype=torch.long, device=self.device)
        length = self.padded_capacity
        for half in (0, 1):
            self.scatter(half, destinations, starts, self.gather(half, rows, length))

    # -- growth -----------------------------------------------------------
    def mapped_blocks(self, row: int) -> int:
        """Blocks this row can already address. Host-side, no device read.

        A mirror rather than a `!= UNMAPPED` count on the table, because the
        question is asked once per active row per quantum and the answer must
        not cost a synchronisation. The list is *shared* with every other layer
        by `SharedBlockTables` -- see there for why that is one fact, not N.
        """
        return self._mapped[row]

    @property
    def unmapped_pages(self) -> list[int]:
        """This arena's reserve: already lent to it, mapped to no row."""
        return self._spare

    def record_shortage(self, requested: int) -> None:
        """Count one refusal against the supply that could not fund it.

        Recorded where the refusal is *decided*, which is the batched
        pre-pricing in `SharedBlockTables.ensure`, not where a page would have
        been taken -- the pre-pricing short-circuits, so the take never runs
        and a counter there would read zero however often the supply fell
        short.
        """
        if self._pool is not None:
            record_shortfall(self._pool.key, requested, self._pool.free_blocks)

    @property
    def pool(self) -> KVBlockPool | None:
        """The supply this arena draws from, or None if it owns its storage."""
        return self._pool

    def take_pages(self, count: int) -> list[int]:
        """Draw `count` pages, from this arena's reserve or from the supply.

        A paged arena reserves nothing: it asks the device pool at the moment a
        row reaches a block boundary, and what it does not ask for is a page
        another lane can have. That is the whole reclaim, and it is also why
        `KVPagesExhausted` is now a real runtime condition rather than a
        book-keeping error -- see `_preempt_for_pages`, which answers it by
        releasing rather than waiting.
        """
        if count <= len(self._spare):
            taken, self._spare = self._spare[:count], self._spare[count:]
            return taken
        if self._pool is None:
            raise KVPagesExhausted(
                f"{count} pages wanted, {len(self._spare)} held unmapped"
            )
        short = count - len(self._spare)
        drawn = self._pool.acquire(short)
        if drawn is None:
            record_shortfall(self._pool.key, short, self._pool.free_blocks)
            raise KVPagesExhausted(
                f"{count} pages wanted, {len(self._spare)} held and "
                f"{self._pool.free_blocks} free in the supply"
            )
        self._held.update(drawn)
        taken, self._spare = self._spare + drawn, []
        return taken

    def return_pages(self, pages: Sequence[int]) -> None:
        """Give mapped pages back to whoever can use them next.

        Straight to the supply for a paged arena, not into a private reserve:
        a page this session is not using is a page another lane can have, and
        holding it back would make the reclaim stop at the session boundary --
        which is exactly what the lease it replaced did.
        """
        pages = [int(page) for page in pages]
        if not pages:
            return
        if self._pool is None:
            self._spare.extend(pages)
            return
        self._held.difference_update(pages)
        self._pool.release_pages(pages)

    def relet(self, blocks: Sequence[int]) -> None:
        """Point every row at a fresh set of pages, in place.

        Exists for one thing: a prefill state that outlives its pages.
        A prefill leases, writes, has its pages taken by `adopt_row`, and is finished with -- so a new state is built per admission, each allocating a new table tensor at a new address.
        A CUDA Graph bakes that address, which is why no capture of a prefill forward could ever be replayed for a second admission.

        Reletting separates the two lifetimes: the arena, its table tensor and the graph captured against them survive; the pages do not.
        Verified by WHERE THE BYTES LANDED, not assumed -- a graph captured on one lease and replayed after its arena was relet onto a DISJOINT lease wrote every page of the new lease
        and left every page of the old one holding the sentinel it was stamped with.
        The sampled token can't show this: a replay writes and reads through the same addresses, so one ignoring the table would still answer correctly.

        IN PLACE, never rebound, for the same reason -- rebinding `_table` hands the graph a tensor nobody reads.

        The arena must hold nothing: reletting one that still holds pages strands them, since nothing else can return a page a table no longer names.
        """
        if self._held is None:
            raise ValueError("a private arena has no supply to relet from")
        if self._held or self._spare:
            raise ValueError(
                f"this arena still holds {len(self._held)} pages; release them "
                "before reletting, or they can never be returned"
            )
        rows, per_row = self._rows, self._blocks_per_row
        numbers = [int(block) for block in blocks]
        if len(numbers) != rows * per_row:
            raise ValueError(
                f"{len(numbers)} blocks do not address a {rows}x{per_row}-block "
                "arena"
            )
        if len(set(numbers)) != len(numbers):
            raise ValueError("a page cannot be mapped to two rows at once")
        if max(numbers) >= self.total_blocks:
            raise ValueError(
                f"table addresses block {max(numbers)} of storage that holds "
                f"{self.total_blocks}"
            )
        self._table.copy_(
            torch.tensor(numbers, dtype=torch.long, device=self.device).view(
                rows, per_row
            )
        )
        self._host_table = [
            numbers[row * per_row : (row + 1) * per_row] for row in range(rows)
        ]
        self._held = set(numbers)
        self._mapped[:] = [per_row] * rows
        first = numbers[0]
        self._contiguous = numbers == list(range(first, first + len(numbers)))
        self._base_block = first if self._contiguous else None

    def hand_back(self) -> None:
        """Return every page and stay a borrower, ready to be relet. Idempotent.

        **The difference from `release` is what happens to the arena, not to
        the pages.** `release` retires it -- pool and held-set both dropped --
        which is right for a state nothing will use again. A state a captured
        graph was built against is used again, many times, and only its pages
        turn over; `relet` is the other half of that cycle and refuses an arena
        still holding anything, which is what this leaves it not holding.
        """
        if self._held is None:
            return
        self.release_unmapped()
        if self._held:
            self.return_pages(sorted(self._held))
        self._mapped[:] = [0] * self._rows

    def release_unmapped(self) -> list[int]:
        """Hand back pages held but mapped to no row. Idempotent."""
        returned, self._spare = self._spare, []
        if returned and self._pool is not None:
            self._held.difference_update(returned)
            self._pool.release_pages(returned)
        return returned

    # -- lifetime ---------------------------------------------------------
    @property
    def borrowed(self) -> bool:
        return self._held is not None

    @property
    def held_blocks(self) -> frozenset[int] | None:
        """Exactly the pool blocks this arena may address, or None if private.

        Read-only and public because releasing *part* of a pool (A2e) and
        narrowing a live session (P4) both have to ask an arena which pages it
        is sitting on. Nothing may write it: a lent page can never be
        relocated, because CUDA Graphs pin addresses.
        """
        return None if self._held is None else frozenset(self._held)

    def release(self) -> None:
        """Return the pages to the pool that lent them. Idempotent.

        Dropping the reference frees nothing: the pages are a range inside a
        pool that outlives this arena, and a page never returned is a
        permanently smaller device.
        """
        if not self.borrowed:
            return
        held, self._held = self._held, None
        self._spare = []
        pool, self._pool = self._pool, None
        if pool is None:
            return
        if held:
            pool.release_pages(sorted(held))
        pool.release_borrower()


class SharedBlockTables:
    """One table for every layer of a model state, and one growth decision.

    Every layer maps the same logical extent for a row -- a position exists in all of them or none -- so growth is ONE decision applied N times, not N decisions.
    N separate tables also means N host-to-device copies per quantum, and that is not a rounding error: on a deep model the per-layer copies add up to a third of a decode quantum.
    Stacked, growth is one copy whatever the depth, and the per-quantum check stops walking the module tree at all.

    The layer tables are VIEWS of one tensor, not copies: a captured CUDA Graph holds a pointer to the exact tensor its layer was handed and every replay reads its current contents.
    """

    __slots__ = ("_arenas", "_table", "_mapped", "_rows", "_blocks_per_row",
                 "_block_tokens")

    def __init__(self, arenas: Sequence[KVArena]) -> None:
        arenas = tuple(arenas)
        if not arenas:
            raise ValueError("a shared table needs at least one arena")
        first = arenas[0]
        for arena in arenas[1:]:
            if (
                arena.rows != first.rows
                or arena.blocks_per_row != first.blocks_per_row
                or arena.block_tokens != first.block_tokens
                or arena.device != first.device
            ):
                raise ValueError(
                    "layers of one model state share a table geometry"
                )
            if arena.borrowed != first.borrowed:
                # One growth decision cannot serve two allocation rules: a
                # borrowed arena starts empty and takes pages as rows reach
                # them, a private one is already complete. Sharing `_mapped`
                # between them makes the private half either never grow or be
                # asked for pages it does not hold. `init_states` prevents the
                # mix; this refuses to represent it.
                raise ValueError(
                    "a model state is borrowed in every layer or in none"
                )
        self._arenas = arenas
        self._rows = first.rows
        self._blocks_per_row = first.blocks_per_row
        self._block_tokens = first.block_tokens
        self._table = torch.stack([arena.table for arena in arenas]).contiguous()
        # One list, shared the way `bind_continuous_decode_metadata` shares the
        # offset tensor: the layers cannot disagree about it, so they must not
        # each hold a copy that could.
        self._mapped = first._mapped
        for index, arena in enumerate(arenas):
            arena.table = self._table[index]
            arena._mapped = self._mapped

    @property
    def table(self) -> torch.Tensor:
        """`[layers, rows, blocks_per_row]`, for callers totalling storage."""
        return self._table

    def mapped_blocks(self, row: int) -> int:
        return self._mapped[row]

    @property
    def pooled(self) -> bool:
        """Whether this state's pages come from a shared supply.

        Off a pool an arena allocates a page the moment a row needs one, so `spare_pages` there counts only pages grown and freed earlier -- zero for a freshly built state -- and says nothing about what a row could still get.
        A caller pricing headroom before a restore has to ask this first.
        """
        return any(arena.pool is not None for arena in self._arenas)

    @property
    def spare_pages(self) -> int:
        """Blocks **per row** this state could still fund, across every layer.

        A row needs a page in every layer or in none, and the layers of one
        state draw from the *same* supply -- so N free pages fund `N // layers`
        of growth, not N. Pricing per layer against a shared pool over-counts
        by the depth of the model, which is 24 to 48 times.
        """
        pools = {
            id(arena.pool): arena.pool
            for arena in self._arenas
            if arena.pool is not None
        }
        if not pools:
            return min(len(arena.unmapped_pages) for arena in self._arenas)
        if len(pools) > 1:
            raise RuntimeError(
                "layers of one state share one geometry and one supply"
            )
        return next(iter(pools.values())).free_blocks // len(self._arenas)

    def ensure(self, rows: Sequence[int], lengths: Sequence[int]) -> None:
        """Map enough blocks for each row to address its length, in every layer.

        **In place.** Same reason as `KVArena.reorder`: captured Graphs hold
        pointers to these tensors.
        """
        # Priced before anything is taken. A partial `ensure` is worse than a
        # refused one: the pages it drew are mapped nowhere and counted
        # nowhere, `_mapped` says rows can address blocks the table does not
        # hold, and the caller's retry -- preempting a row to free pages -- is
        # answering a shortage its own bookkeeping just made larger.
        wanted: list[tuple[int, int, int]] = []
        required = 0
        for row, length in zip(rows, lengths, strict=True):
            need = blocks_for_tokens(length, block_tokens=self._block_tokens)
            if need > self._blocks_per_row:
                raise ValueError(
                    f"row {row} needs {need} blocks against the "
                    f"{self._blocks_per_row} this state addresses"
                )
            have = self._mapped[row]
            if need > have:
                wanted.append((row, have, need))
                required += need - have
        if not wanted:
            return
        short = self.spare_pages
        if short < required:
            self._arenas[0].record_shortage(required)
            raise KVPagesExhausted(
                f"{required} pages wanted per layer, {short} available"
            )
        targets: list[int] = []
        pages: list[int] = []
        taken: list[list[int]] = [[] for _ in self._arenas]
        stride = self._rows * self._blocks_per_row
        for row, have, need in wanted:
            base = row * self._blocks_per_row
            for layer, arena in enumerate(self._arenas):
                fresh = arena.take_pages(need - have)
                pages.extend(fresh)
                taken[layer].extend(fresh)
                targets.extend(
                    layer * stride + base + index for index in range(have, need)
                )
            self._mapped[row] = need
        self._clear(taken)
        flat = self._table.view(-1)
        flat[
            torch.tensor(targets, dtype=torch.long, device=flat.device)
        ] = torch.tensor(pages, dtype=torch.long, device=flat.device)

    def _clear(self, taken: list[list[int]]) -> None:
        """Zero pages at the moment they change owner.

        A row's addressable positions have always read as zero until it wrote them -- that was `reset_rows`, erasing a whole slab on install.
        Paging kept the guarantee's NEED and removed its only implementation: a page returned by one row and handed to another carries whatever that row left, and the new owner reads positions ahead of its own writes.
        Measured as NaN reaching the logits, not reasoned about.

        On ACQUIRE rather than release, so only pages actually taken are paid for -- and one `index_fill_` per STORAGE, not per layer: every borrowed arena of one state is a view of the same pool.
        """
        by_storage: dict[int, tuple[torch.Tensor, list[int]]] = {}
        for arena, fresh in zip(self._arenas, taken, strict=True):
            if not fresh:
                continue
            entry = by_storage.setdefault(
                id(arena.storage), (arena.storage, [])
            )
            entry[1].extend(fresh)
        for storage, blocks in by_storage.values():
            storage.index_fill_(
                1,
                torch.tensor(blocks, dtype=torch.long, device=storage.device),
                0,
            )

    def release_rows(self, rows: Sequence[int]) -> None:
        """Give up everything these rows addressed, in every layer.

        A row whose contents are gone -- it finished, or it is about to be
        overwritten by an install -- is holding pages nothing can read. Handing
        them back is what lets a *different* row in the same state grow into
        them, and it is the only reclaim available while admission still
        reserves a row's whole length.

        Unmapping does not erase anything -- see `_clear`, which does, at the
        moment a page changes owner rather than the moment it is given up.
        """
        rows = tuple(rows)
        if not rows:
            return
        index = torch.tensor(rows, dtype=torch.long, device=self._table.device)
        held = self._table.index_select(1, index)
        # One transfer for every layer, not one per layer. `.tolist()` on a
        # device tensor synchronises, and a sync inside a per-layer loop stops
        # the host running ahead to enqueue the next decode -- this was the
        # largest single device-to-host site in a decode quantum. The
        # flattening is the same: `held` is
        # (layers, rows, blocks), so row-major flattening per layer is exactly
        # `held.reshape(layers, -1)[layer]`.
        held_by_layer = held.reshape(len(self._arenas), -1).tolist()
        for arena, pages in zip(self._arenas, held_by_layer, strict=True):
            arena.return_pages([page for page in pages if page != UNMAPPED])
        self._table.index_fill_(1, index, UNMAPPED)
        for row in rows:
            self._mapped[row] = 0

    def set_mapped(self, row: int, blocks: int) -> None:
        """Record that a row now maps `blocks`, having been given its pages.

        `ensure` is the other writer of `_mapped`, and it draws the pages it
        records. An adopted row's pages arrive from a prefill arena instead, so
        the count has to be recorded without a draw -- reaching into `_mapped`
        from the call site would be a second writer of the one fact this class
        exists to keep single.

        Only grows it. A row is reset before an install, so this is normally a
        write onto zero; refusing to shrink means a mis-ordered call cannot
        quietly tell a row it addresses less than its table does.
        """
        if not 0 <= row < self._rows:
            raise ValueError(f"row {row} is outside this state's {self._rows}")
        if blocks > self._blocks_per_row:
            raise ValueError(
                f"row {row} cannot map {blocks} of {self._blocks_per_row} blocks"
            )
        self._mapped[row] = max(self._mapped[row], int(blocks))

    def release_unmapped(self) -> int:
        """Return every layer's untouched pages. Blocks returned, summed."""
        return sum(len(arena.release_unmapped()) for arena in self._arenas)


def physical_positions(
    table: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    *,
    block_tokens: int = BLOCK_TOKENS,
    caller_checked_bounds: bool = False,
) -> torch.Tensor:
    """Flat slot index for each `(row, logical position)` pair.

    `rows` is `[N]` and `positions` is `[N, L]`; the result is `[N, L]` indices
    into a cache flattened to `[num_blocks * block_tokens, ...]`. Flattening is
    what makes one `index_select` serve any block order -- the alternative,
    walking blocks, turns a gather into a loop over the sequence.
    """
    if rows.ndim != 1:
        raise ValueError("rows must be one-dimensional")
    if positions.ndim != 2 or positions.shape[0] != rows.shape[0]:
        raise ValueError("positions must be [rows, length]")
    block_index = positions // block_tokens
    within = positions % block_tokens
    blocks = table.shape[1]
    # One synchronisation for all three checks, not three. Each `int(...)` or
    # `bool(...)` on a device tensor drains the queue and stops the host
    # enqueuing the next decode; this function was the largest device-to-host
    # site in a decode quantum, dozens of syncs per quantum across
    # `gather_rows` and `scatter_tokens`, purely for validation.
    #
    # The gather has to be safe *before* the verdict is known, because an
    # out-of-range index on CUDA is a device-side assert that poisons the
    # context rather than an exception. Clamping gives an in-bounds gather
    # whose result is discarded on the failing path.
    safe_index = block_index.clamp(0, max(blocks - 1, 0))
    physical_block = table[rows.unsqueeze(1), safe_index]
    if caller_checked_bounds:
        # The caller established the same three facts on the host, from numbers
        # it already held, so re-deriving them from the device would be one
        # synchronisation to learn something already known. It is not an opt-out
        # from the contract -- it is the contract checked where the numbers are.
        #
        # **And it is what makes the caller capturable at all.** A CUDA Graph
        # capture cannot contain a synchronisation, so the verdict below is not
        # merely expensive inside one, it is fatal: `operation not permitted
        # when stream is capturing`. `cuda_contiguous_attention` already skips
        # its own table check for this reason, in these words.
        return physical_block * block_tokens + within
    faulted = (
        (positions.min() < 0)
        | (block_index.max() >= blocks)
        | (physical_block == UNMAPPED).any()
    )
    if bool(faulted):
        # Cold path: re-check with the original precedence so the caller still
        # gets the specific exception. Extra synchronisations here are free --
        # this call is about to raise.
        if int(positions.min()) < 0:
            raise ValueError("logical positions cannot be negative")
        if int(block_index.max()) >= blocks:
            raise IndexError("logical position is beyond this table's blocks")
        raise IndexError("logical position falls in an unmapped block")
    return physical_block * block_tokens + within


def gather_rows(
    cache: torch.Tensor,
    table: torch.Tensor,
    rows: torch.Tensor,
    length: int,
    *,
    block_tokens: int = BLOCK_TOKENS,
    valid_ends: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialise positions `0..length-1` of each row as one dense tensor.

    `cache` is `[num_blocks, block_tokens, heads, head_dim]`; the result is
    `[len(rows), length, heads, head_dim]` -- exactly the shape a contiguous
    cache would have handed to attention, which is the point. Attention needs
    no paged variant of itself while the materialised copy is this cheap: it is
    the *sequence* long, not the arena wide.
    """
    positions = (
        torch.arange(length, dtype=torch.long, device=cache.device)
        .unsqueeze(0)
        .expand(rows.shape[0], length)
    )
    if valid_ends is None:
        flat = physical_positions(
            table, rows, positions, block_tokens=block_tokens
        )
        return cache.flatten(0, 1).index_select(0, flat.reshape(-1)).view(
            rows.shape[0], length, *cache.shape[2:]
        )
    # Rows in one batch reach different lengths, and `length` is the batch
    # maximum because the result has to be rectangular. Before A3 the tail
    # beyond a row's own end read that row's own slab; a row now holds pages
    # only for its own length, so the tail has no block at all and the lookup
    # raised -- output-collapse D1, and it takes the
    # whole dense backend down on a real run.
    #
    # Read the tail as zeros, and keep the refusal exactly where it still means
    # something: **inside** a row's valid extent an unmapped block is an
    # allocator defect and still raises. Masking the lookup wholesale would
    # delete the check that catches that.
    ends = valid_ends.to(device=positions.device, dtype=torch.long).view(-1, 1)
    inside = positions < ends
    probe = torch.where(inside, positions, torch.zeros_like(positions))
    flat = physical_positions(table, rows, probe, block_tokens=block_tokens)
    gathered = cache.flatten(0, 1).index_select(0, flat.reshape(-1)).view(
        rows.shape[0], length, *cache.shape[2:]
    )
    keep = inside.view(rows.shape[0], length, *((1,) * (gathered.ndim - 2)))
    return gathered * keep


def scatter_tokens(
    cache: torch.Tensor,
    table: torch.Tensor,
    rows: torch.Tensor,
    starts: torch.Tensor,
    values: torch.Tensor,
    *,
    block_tokens: int = BLOCK_TOKENS,
    caller_checked_bounds: bool = False,
) -> None:
    """Write `values` at each row's own starting position.

    `starts` is `[N]` because rows reach a write at different lengths -- that
    asymmetry is the whole reason a slab wastes space, and it survives paging.
    `values` is `[N, steps, heads, head_dim]`.

    `caller_checked_bounds` is `physical_positions`' -- see it there.
    """
    steps = values.shape[1]
    offsets = torch.arange(steps, dtype=torch.long, device=cache.device)
    positions = starts.unsqueeze(1) + offsets.unsqueeze(0)
    flat = physical_positions(
        table, rows, positions, block_tokens=block_tokens,
        caller_checked_bounds=caller_checked_bounds,
    )
    cache.flatten(0, 1).index_copy_(
        0,
        flat.reshape(-1),
        values.reshape(-1, *cache.shape[2:]).to(cache.dtype),
    )


# Disabled 2026-08-24 on a measurement. A virtual reservation is a fixed mapping the driver may neither move nor overcommit, and it starves any other process sharing the card:
# with reservations on, the BS-RoFormer subprocess beside this one took 30x longer and the run failed. Decode stalls are downstream of that, not the cause -- no run ever unmapped a byte.
# Flip it back on when: a cold-cache two-song run keeps its separation span in the normal band with reservations enabled.
# Until then the mechanism stays built, tested (`device_virtual_memory.py`) and unused -- it buys nothing today, because A2e-4 fires before any pool exists so nothing has ever been released in production (A2e-2).
_VIRTUAL_RESERVATIONS_ENABLED = False


def _virtual_memory_ordinal(device: torch.device | str) -> int | None:
    """The CUDA ordinal to reserve virtual memory on, or None for the plain path.

    None is a legitimate answer, not a degraded one: CPU has no such API, and
    neither does a driver that predates it. Every caller therefore keeps the
    ordinary `torch.empty` path, and which one a pool took is observable
    (`storage_is_virtual`) rather than inferred.
    """
    if not _VIRTUAL_RESERVATIONS_ENABLED:
        return None
    resolved = torch.device(device)
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return None
    ordinal = resolved.index
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    return int(ordinal) if virtual_memory_supported(int(ordinal)) else None


class _VirtualStorage:
    """A `DeviceVirtualMemory` reservation wearing a CUDA array interface.

    The tensor built from this **keeps this object alive** -- measured, not
    assumed, and pinned by `test_a_tensor_keeps_its_virtual_reservation_alive`
    because the failure mode if a torch release ever changes it is a
    use-after-free on device memory rather than an exception.

    That retention is what makes the whole substitution invisible upstream: a
    virtual reservation then has exactly `torch.empty` lifetime. The pool drops
    its own reference in `_release_storage` while an arena's view still points
    at the range, the range stays mapped, and the granules go back to the
    device when the last view is dropped -- which is the behaviour the plain
    path already had and the reason `_release_storage`'s contract is unchanged.

    Exposed as BYTES: `__cuda_array_interface__` has no typestr for every dtype a KV cache may use (`bfloat16` among them), and reinterpreting a contiguous byte range costs nothing
    -- the reservation is granule-aligned, so it is aligned for any element type.
    """

    # `__weakref__` so the retention test can observe this object's lifetime without holding it -- the only way to assert the retention rather than assume it.
    __slots__ = ("memory", "ordinal", "__cuda_array_interface__", "__weakref__")

    def __init__(self, byte_count: int, *, ordinal: int) -> None:
        self.ordinal = int(ordinal)
        self.memory = DeviceVirtualMemory(byte_count, ordinal=ordinal)
        self.__cuda_array_interface__ = {
            "data": (self.memory.pointer, False),
            "shape": (byte_count,),
            "typestr": "|u1",
            "strides": None,
            "version": 3,
        }

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown
        try:
            self.memory.close()
        except Exception:  # noqa: BLE001 - teardown must not raise
            pass


def _tensor_over_reservation(
    reservation: _VirtualStorage,
    shape: Sequence[int],
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """A tensor of `shape` over `reservation`, whose bytes can later be returned.

    Uninitialised, like `torch.empty`: a KV supply is written before it is
    read, and zeroing hundreds of megabytes at declaration would cost the
    latency this whole mechanism exists to avoid paying.

    The reservation is passed in rather than created here because the pool has
    to keep it: releasing part of the supply is a call on the reservation, and
    a tensor does not expose the object behind its data pointer.
    """
    elements = 1
    for extent in shape:
        elements *= int(extent)
    byte_count = elements * torch.empty((), dtype=dtype).element_size()
    if byte_count > reservation.memory.reserved_bytes:
        raise ValueError("reservation is smaller than the tensor it must hold")
    flat = torch.as_tensor(
        reservation, device=torch.device("cuda", reservation.ordinal)
    )
    # `view(dtype)` then `view(shape)`, both views, so the retention chain from
    # the returned tensor back to the reservation is unbroken.
    return flat[:byte_count].view(dtype).view(tuple(int(e) for e in shape))


class KVBlockPool:
    """Device memory for KV, owned once and lent out in pages.

    One block is a page of BOTH K and V for `block_tokens` positions of ONE layer -- hence the `[2, blocks, block_tokens, heads, head_dim]` shape, and 32 KiB at this project's geometry
    (the same quantity `block_pool.BLOCK_BYTES` counts). A row of a 60-layer model holds 60 pages per 16 positions; layer count changes how many blocks a row needs, never how large one is.

    Replaces a tensor per session: a session sized its slab for `width x capacity` and held all of it whether its rows were long or short, so memory one session couldn't use was memory another couldn't have.

    Pages are handed out WHEREVER THEY ARE FREE. A lease is a set of block indices, not a run, so a request is refused only on genuine exhaustion rather than fragmentation
    -- and a row's pages stop having to sit next to each other, which is what makes releasing or growing one row independent of its neighbours.
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        num_heads: int,
        head_dim: int,
        device: torch.device | str,
        dtype: torch.dtype,
        block_tokens: int = BLOCK_TOKENS,
    ) -> None:
        if num_blocks < 1:
            raise ValueError("a pool needs at least one block")
        self.block_tokens = int(block_tokens)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.device = device
        self.dtype = dtype
        # Allocated on the first borrow and given back when the last range
        # returns -- see `_release_storage`. Holding it for the life of the
        # process would make this pool greedier *in time* than the arenas it
        # replaces, which are freed when a session closes: the memory that
        # returns to the device between songs would stop returning.
        self.storage: torch.Tensor | None = None
        # Pages one row needs across every layer -- the quantity the restated
        # A3 guarantee is stated on. A supply that cannot fund this is not
        # deadlocked, it is starved: preempting every row in flight still
        # leaves nobody able to run. Reported, never enforced here; the banker
        # owns the admission comparison and this is what it compares against.
        self.row_floor_blocks: int = 0
        self._total = int(num_blocks)
        # What was *asked* for, which is not what was granted once anything is
        # lent. See `declared_demand_blocks`.
        self._declared_demand = int(num_blocks)
        # Free space as `(start, length)` runs, kept sorted and coalesced.
        # Runs rather than a per-block set even though leases no longer need
        # contiguity: the free list is walked whole on every acquire either
        # way, and runs keep that walk proportional to fragmentation instead of
        # to the size of the device.
        self._free: list[list[int]] = [[0, self._total]]
        # Every block currently lent, to anyone. Not grouped by borrower: a
        # borrower takes pages as its rows reach them and gives them back as
        # rows end, so "the set it holds" changes constantly and only the
        # borrower knows it. The pool's job is to answer "is this free".
        self._lent: set[int] = set()
        # Live arenas pointing at `storage`. A paged arena holds the tensor
        # from the moment it is built, before it has taken a single page, so
        # "nothing is lent" stopped being the same question as "nobody is
        # looking at it". Freeing the storage under a live arena would leave it
        # addressing a tensor the pool has replaced -- silently, because both
        # are valid block indices.
        self._borrowers: int = 0
        # The device ordinal to reserve virtual memory on, or None to allocate
        # the ordinary way. Decided **once**, here, because it is a property of
        # the device and asking again per allocation would let one pool answer
        # two ways across its own lifetime. `None` covers CPU and any driver
        # without the API. Not hypothetical: `test_a_cpu_pool_keeps_the_plain_
        # allocation_path` is what holds it down now that the suite no longer
        # runs in a CPU-only environment that took this branch by default.
        self._virtual_ordinal = _virtual_memory_ordinal(self.device)
        # The live reservation, when the storage came from one. Held because a
        # partial release is a call on it and a tensor does not expose the
        # object behind its data pointer. Cleared with the storage, so the
        # bytes return on exactly the schedule they did before.
        self._reservation: _VirtualStorage | None = None
        # Blocks `[0, _mapped_ceiling)` are guaranteed backed. Equal to
        # `_total` on a fresh supply and lowered only by `release_tail`.
        self._mapped_ceiling: int = 0
        self._lock = threading.Lock()

    @property
    def key(self) -> tuple[str, str, int, int]:
        """This pool's own registry key, for callers recording against it."""
        return pool_key(self.device, self.dtype, self.num_heads, self.head_dim)

    @property
    def total_blocks(self) -> int:
        return self._total

    @property
    def declared_demand_blocks(self) -> int:
        """The largest supply any declaration ever asked this pool for.

        Distinct from `total_blocks`, and the GAP between them is the point.
        `resize` refuses while anything is lent (CUDA Graphs pin page addresses, so a lent page can never move) and every session on a lane declares against the SAME pool
        -- so the first session to borrow fixes the size and every later declaration is a no-op whose return value nobody read.

        With `--song-jobs N` that is N sessions sharing a supply sized for one. The lane then runs out of pages with slots to spare, which is the state that deadlocked on 2026-08-26.
        Recording the demand does not fix the sizing -- that is a policy decision about whether a supply is sized by the device or by demand --
        but it separates "we chose this supply" from "we never noticed the demand was three times it".
        """
        return self._declared_demand

    def record_declared_demand(self, num_blocks: int) -> None:
        """Note a declaration's demand, whether or not the supply could take it."""
        self._declared_demand = max(self._declared_demand, int(num_blocks))

    @property
    def free_blocks(self) -> int:
        with self._lock:
            return sum(length for _start, length in self._free)

    def _storage_shape(self) -> tuple[int, int, int, int, int]:
        return (2, self._total, self.block_tokens, self.num_heads, self.head_dim)

    def _ensure_storage(self) -> torch.Tensor:
        """Allocate the supply once, **outside inference mode, deliberately**.

        A tensor created under `torch.inference_mode()` is an INFERENCE TENSOR for life, and an in-place write to one from ordinary mode raises.
        The supply is allocated lazily by whichever borrower arrives first, so without this its mutability is decided by who that happens to be:
        prefill runs under `@torch.inference_mode()`, a session's own state does not, and once prefill draws from the pool it is usually first.
        `SharedBlockTables._clear` then raises `Inplace update to inference tensor outside InferenceMode` while zeroing a page that changed owner -- the whole suite, from one allocation site.

        A pool's storage is not a computation and has no business carrying an
        inference-mode flag. The tensors written *into* it are still built
        under whatever mode their caller uses; only the container is forced.
        """
        if self.storage is None:
            shape = self._storage_shape()
            with torch.inference_mode(False):
                if self._virtual_ordinal is None:
                    self.storage = torch.empty(
                        shape, device=self.device, dtype=self.dtype
                    )
                else:
                    reservation = _VirtualStorage(
                        self._reservation_bytes(), ordinal=self._virtual_ordinal
                    )
                    self.storage = _tensor_over_reservation(
                        reservation, shape, dtype=self.dtype
                    )
                    self._reservation = reservation
            # A fresh supply is backed end to end, whichever path made it.
            self._mapped_ceiling = self._total
        return self.storage

    # -- partial release (A2e) --------------------------------------------
    #
    # The geometry, because every offset below depends on it. Storage is `[2, blocks, ...]`: ALL the K pages, then ALL the V pages.
    # So one block's memory sits in two places half a reservation apart, and returning the top of the block index space is TWO ranges:
    # an interior one at the top of K with live memory on both sides, and a trailing one at the top of V.
    # A granule is far larger than a page, so tens of pages share one and a granule only goes back when every page in it is free.
    # Release boundaries therefore round INWARD and mapping boundaries round OUTWARD; the loss is at most a granule per end, negligible against what a release returns.

    def _half_block_bytes(self) -> int:
        """Bytes one block occupies in one half. `page_bytes` counts both."""
        return self.page_bytes // 2

    def _reservation_bytes(self) -> int:
        return self._total * self.page_bytes

    def _tail_free_locked(self) -> int:
        if not self._free:
            return 0
        start, length = self._free[-1]
        return length if start + length == self._total else 0

    def _ensure_backed_locked(self, blocks: int) -> None:
        """Guarantee blocks `[0, blocks)` have physical memory behind them.

        Called from `acquire`, so it costs a driver call only when a lease
        reaches above what a previous release gave away -- which with
        lowest-first lending is rare and never happens at all until something
        has released.
        """
        reservation = self._reservation
        if reservation is None or blocks <= self._mapped_ceiling:
            return
        memory = reservation.memory
        per = self._half_block_bytes()
        half = self._total * per
        low = self._mapped_ceiling * per
        high = blocks * per
        for base in (0, half):
            memory.map_range(
                memory.aligned_end(base + low),
                memory.aligned_start(base + high) - memory.aligned_end(base + low),
            )
        self._mapped_ceiling = blocks

    def release_tail(self) -> int:
        """Return every granule above the highest lent page. Bytes returned.

        Zero when the top block is lent, however much is free lower down: a
        lent page can never be relocated, because CUDA Graphs pin addresses.
        Zero also on the plain allocation path, where there is nothing to
        unmap -- `storage_is_virtual` is how a caller tells those apart, and
        conflating them would make this a silent no-op.
        """
        with self._lock:
            reservation = self._reservation
            if reservation is None:
                return 0
            first = self._total - self._tail_free_locked()
            memory = reservation.memory
            per = self._half_block_bytes()
            half = self._total * per
            returned = 0
            for base, limit in ((0, half), (half, memory.reserved_bytes)):
                start = memory.aligned_start(base + first * per)
                end = memory.aligned_end(limit)
                if end > start:
                    returned += memory.release_range(start, end - start)
            self._mapped_ceiling = min(self._mapped_ceiling, first)
            return returned

    @property
    def mapped_bytes(self) -> int:
        """Physical memory currently behind the supply, or 0 with none allocated.

        The reading that says whether a release actually happened. Everything
        else about the pool -- shape, addresses, free list -- is identical
        either side of one.
        """
        reservation = self._reservation
        if reservation is not None:
            return reservation.memory.mapped_bytes
        return self._reservation_bytes() if self.storage is not None else 0

    def reserve_storage(self) -> torch.Tensor:
        """Allocate the supply if needed and register one live arena on it."""
        with self._lock:
            self._borrowers += 1
            return self._ensure_storage()

    def release_borrower(self) -> None:
        """Drop one live arena's claim, freeing the storage when it was last."""
        with self._lock:
            self._borrowers = max(0, self._borrowers - 1)
            idle = not self._lent and not self._borrowers
        if idle:
            self._release_storage()

    def _release_storage(self) -> None:
        """Give the device its memory back once nothing is borrowed.

        Dropping this reference is only half of it: an arena holds a *view* of
        the storage, so the bytes free when the last view is dropped too. That
        happens a moment later, when the session clears its state -- release
        runs first by design, because the pool must not be able to hand the
        same range out again while a live arena still points at it.

        The reservation goes with it on the virtual path, for the same reason
        and on the same schedule: the arena's view holds it alive until the
        session clears its state, and the granules return then.
        """
        self.storage = None
        self._reservation = None
        self._mapped_ceiling = 0

    @property
    def lent_blocks(self) -> int:
        with self._lock:
            return len(self._lent)

    @property
    def borrowers(self) -> int:
        """Live arenas registered on the supply. Storage frees on the last one with nothing lent, so a supply with pages returned and borrowers left is resident for THEM."""
        with self._lock:
            return self._borrowers

    @property
    def storage_bytes(self) -> int:
        """What the supply tensor holds right now: 0 before the first borrower and after the last."""
        storage = self.storage
        return 0 if storage is None else storage.numel() * storage.element_size()

    @property
    def tail_free_blocks(self) -> int:
        """Free blocks above the highest lent page -- the partial-release ceiling.

        A partial release hands memory back by dropping the TOP of the supply and can only reach above the highest page anyone addresses -- a lent page can never be relocated, because CUDA Graphs pin its address.
        So this bounds what ANY partial-release mechanism can deliver, before one is chosen.

        `acquire` lends lowest-first precisely so this drains (A3-3a). Whether it actually drains is a property of the workload, not the free list, which is why it is reported rather than assumed.
        Zero when the top block is lent, however much is free lower down -- that is the point.
        """
        with self._lock:
            return self._tail_free_locked()

    @property
    def storage_allocated(self) -> bool:
        return self.storage is not None

    @property
    def storage_is_virtual(self) -> bool:
        """Whether this pool's bytes can be partly returned while rows run.

        A property of the device, resolved once at construction. Reported
        because the two paths are indistinguishable from every reading above
        this file -- same tensor, same shape, same addresses -- and a pool that
        quietly took the plain path would make A2e's release a silent no-op.
        """
        return self._virtual_ordinal is not None

    def resize(self, num_blocks: int) -> bool:
        """Re-size the supply. Only legal while nothing is lent.

        A lent page can never be relocated -- CUDA Graphs pin addresses -- so
        this is the one moment a pool may change size, and it is the same
        moment its storage is already back with the device. Re-declaring then
        re-sizes against the *current* device reading, which is what lets the
        supply shrink when a separation subprocess has taken the card and grow
        again when it has not.
        """
        if num_blocks < 1:
            raise ValueError("a pool needs at least one block")
        with self._lock:
            if self._lent or self._borrowers:
                return False
            self._total = int(num_blocks)
            self._free = [[0, self._total]]
        self._release_storage()
        return True

    @property
    def page_bytes(self) -> int:
        """Bytes one page holds: K and V, `block_tokens` positions, one layer.

        **Not a constant, and not `block_pool.BLOCK_BYTES`.** That is 32 KiB,
        which is this quantity at `num_heads=8` -- the geometry this module's
        header arithmetic was written against. No shipped model has 8 heads:
        small/medium/large are 12/16/24 at `head_dim=64`, so a page is 48, 64 or
        96 KiB. Anything converting pages to accounting blocks has to go through
        bytes; counting them one-for-one under-reports the supply by that
        factor.
        """
        return page_bytes_for(
            self.num_heads,
            self.head_dim,
            self.dtype,
            block_tokens=self.block_tokens,
        )

    def acquire(self, count: int) -> list[int] | None:
        """Lend `count` blocks from wherever they are free, lowest first.

        Lowest first is not cosmetic. A2e drains the *top* of the pool to hand
        memory back to the device, and that drain is only bounded if new pages
        keep settling at the bottom -- otherwise one long-lived row parked high
        pins the whole tail.

        None means the supply is exhausted. It cannot mean fragmented any more,
        which is why the free list is no longer asked for its longest run.
        """
        if count < 1:
            raise ValueError("a lease must be at least one block")
        with self._lock:
            if sum(length for _start, length in self._free) < count:
                return None
            taken: list[int] = []
            remaining = count
            for run in list(self._free):
                if remaining == 0:
                    break
                start, length = run
                use = min(length, remaining)
                taken.extend(range(start, start + use))
                run[0], run[1] = start + use, length - use
                remaining -= use
                if run[1] == 0:
                    self._free.remove(run)
            self._lent.update(taken)
            self._ensure_storage()
            # only after `_ensure_storage`, and only when this lease reaches above what a previous release gave away.
            # Until something has released, the ceiling is the whole supply and this costs nothing.
            self._ensure_backed_locked(max(taken) + 1)
            return taken

    def acquire_contiguous(self, count: int) -> list[int] | None:
        """Lend `count` blocks that run **consecutively**, lowest such run first.

        A second lending rule rather than an option on the first, because the two refuse for DIFFERENT reasons and a caller has to tell them apart:
        `acquire` returns None only when the supply is genuinely exhausted; this returns None when no single RUN is long enough, which can be true with most of the pool free.
        Reporting fragmentation as exhaustion is what the paged lease was built to stop, so it may not come back in through a flag on the same method.

        Here because one caller can't read through a table: prefill writes every row at one shared offset through `KVArena.slab`, a row-major view that exists only while a row's blocks are consecutive.
        The alternative is `gather`, which materialises a copy the size of the prompt.

        Lowest run first, same reason `acquire` lends lowest first: A2e drains the top, and that drain is bounded only while new pages settle at the bottom.
        Best-fit was considered and rejected -- it packs runs more tightly but parks a long-lived lease wherever it fits, including high, which pins the tail against a release mechanism that can only take memory from above the highest lent page.
        """
        if count < 1:
            raise ValueError("a lease must be at least one block")
        with self._lock:
            run = next(
                (run for run in self._free if run[1] >= count), None
            )
            if run is None:
                return None
            start = run[0]
            run[0], run[1] = start + count, run[1] - count
            if run[1] == 0:
                self._free.remove(run)
            taken = list(range(start, start + count))
            self._lent.update(taken)
            self._ensure_storage()
            self._ensure_backed_locked(start + count)
            return taken

    @property
    def longest_free_run(self) -> int:
        """Blocks in the longest consecutive free run -- what a lease can reach.

        Distinct from `free_blocks`, and the gap between them **is** the
        fragmentation. Reported rather than inferred because a contiguous lease
        can be refused while the supply is mostly free, and "how often" is the
        only evidence that decides whether a defragmenting or best-fit policy
        is worth having.
        """
        with self._lock:
            return max((length for _start, length in self._free), default=0)

    def release_pages(self, blocks: Sequence[int]) -> None:
        """Return pages, coalescing them back into the free list."""
        blocks = [int(block) for block in blocks]
        if not blocks:
            return
        with self._lock:
            unknown = [block for block in blocks if block not in self._lent]
            if unknown:
                raise KeyError(
                    f"block {unknown[0]} was not lent by this pool"
                )
            self._lent.difference_update(blocks)
            self._free.extend([block, 1] for block in blocks)
            self._free.sort()
            merged: list[list[int]] = []
            for run in self._free:
                if merged and merged[-1][0] + merged[-1][1] == run[0]:
                    merged[-1][1] += run[1]
                else:
                    merged.append(run)
            self._free = merged
            idle = not self._lent and not self._borrowers
        if idle:
            self._release_storage()


# Pools are process-wide because a device is. Keyed by the geometry a page has
# to match: two models with the same head shape draw from one supply, which is
# the whole point -- a page one session is not using is a page another can have.
_POOLS: dict[tuple[str, str, int, int], KVBlockPool] = {}
# Which pool one scheduler lane draws from. A lane name is what the scheduler
# has; a geometry is what a pool is keyed by, and the mapping between them is
# the model's business -- the same split as `ArenaCostProbe`.
_LANES: dict[tuple[str, str], tuple[str, str, int, int]] = {}
_POOLS_LOCK = threading.Lock()


def canonical_device(device: torch.device | str) -> str:
    """One spelling per physical device, because the registries are keyed by it.

    `"cuda"` and `"cuda:0"` are the same card and different dictionary keys. A
    declaration under one spelling and a lookup under the other miss silently:
    the lookup answers "nobody declared a pool", the caller allocates privately,
    and the supply that was sized for it sits untouched. Nothing raises, and
    the only visible symptom is memory that was declared and never used.
    """
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return str(resolved)


def pool_key(
    device: torch.device | str,
    dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
) -> tuple[str, str, int, int]:
    return (canonical_device(device), str(dtype), int(num_heads), int(head_dim))


def declare_pool(
    *,
    num_blocks: int,
    num_heads: int,
    head_dim: int,
    device: torch.device | str,
    dtype: torch.dtype,
    lane: str | None = None,
    row_floor: int | None = None,
) -> KVBlockPool:
    """Create the supply for one device geometry, once.

    Declaring is separate from allocating a state on purpose: whoever owns the
    device budget decides how large the supply is, and everything downstream
    only ever asks it for pages. Re-declaring an existing key returns what is
    already there rather than stranding every range currently lent from it.
    """
    key = pool_key(device, dtype, num_heads, head_dim)
    with _POOLS_LOCK:
        if lane is not None:
            _LANES[(canonical_device(device), lane)] = key
        existing = _POOLS.get(key)
        if existing is not None:
            if row_floor is not None:
                existing.row_floor_blocks = int(row_floor)
            # Recorded before the attempt, because the attempt is allowed to do
            # nothing: `resize` refuses while pages are lent and the refusal
            # used to be discarded here. A lane whose later sessions all
            # declared more than the first one granted looked identical to a
            # lane nobody asked for more.
            existing.record_declared_demand(num_blocks)
            # Re-size against the current reading when nothing is borrowed;
            # otherwise keep what is lent, because a lent page cannot move.
            existing.resize(num_blocks)
            return existing
        pool = KVBlockPool(
            num_blocks=num_blocks,
            num_heads=num_heads,
            head_dim=head_dim,
            device=device,
            dtype=dtype,
        )
        if row_floor is not None:
            pool.row_floor_blocks = int(row_floor)
        _POOLS[key] = pool
        return pool


_MAPPED_WHOLE = threading.local()


@contextmanager
def mapped_whole() -> Iterator[None]:
    """Map every block at open, for this block, on this thread.

    The distinction is WHEN a row's pages are mapped, not where they are.
    A decode arena grows -- it takes a page when a row reaches a block boundary, so what it never reaches is a page another lane can have.
    A prefill arena writes its whole extent in one forward, before any growth decision could run, so it must address every block it was lent from the moment it opens.

    It used to say "consecutive", which was a MECHANISM standing in for this requirement. Prefill wrote through `KVArena.slab`, a row-major view needing consecutive blocks,
    so the caller asked for a consecutive run and the supply could refuse while thousands of pages were free:
    four songs of a six-song run stopped their device on `132 consecutive pages wanted, longest free run is 127 of 13914 free`.
    Prefill now writes through its block table, so layout is free and only timing is a requirement.

    Thread-local because model workers prefill on their own threads while other threads open sessions against the same pool -- what one asks for must not change what another gets.
    """
    previous = getattr(_MAPPED_WHOLE, "active", False)
    _MAPPED_WHOLE.active = True
    try:
        yield
    finally:
        _MAPPED_WHOLE.active = previous


def mapped_whole_active() -> bool:
    """Whether this thread is inside `mapped_whole`."""
    return bool(getattr(_MAPPED_WHOLE, "active", False))


def pool_for(
    device: torch.device | str,
    dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
) -> KVBlockPool | None:
    """The declared supply for this geometry, or None if nobody declared one.

    None means nobody declared a supply -- a CPU state, a standalone generate,
    a test. It no longer means "the caller opted out": nothing has opted out
    since `private_allocation` was retired, so a declared pool now serves every
    arena on its device.
    """
    with _POOLS_LOCK:
        return _POOLS.get(pool_key(device, dtype, num_heads, head_dim))


@dataclass
class PoolShortfall:
    """One arena the declared supply could not serve, and by how much.

    Recorded, not raised. Refusing outright makes a wrong pool size a hard mid-run failure in BOTH directions -- too small refuses an arena, too large starves the separation subprocess sharing the card
    -- so a size that hasn't been derived yet can't be carried safely at all.

    Falling back to a private allocation is not the "silently outside the accounting" case the refusal existed to prevent: the banker reads `mem_get_info`, which already counts a private arena.
    What is lost is that this session's KV isn't poolable -- it behaves as before any pool existed and can't benefit from A3/A2e/P4.

    These counts are the measurement that derives the right size: how often the supply fell short, and by how many blocks.

    ! what they count changed with the lease. They used to be sessions the supply couldn't open at all. Nothing is refused at open now (a paged arena reserves nothing),
    so they count ROWS THAT COULD NOT BE GIVEN A PAGE WHILE RUNNING, which the session answers by preempting one of its own. Same question, one level finer.
    """

    events: int = 0
    blocks_short: int = 0
    blocks_requested: int = 0


_SHORTFALLS: dict[tuple[str, str, int, int], PoolShortfall] = {}


def record_shortfall(key: tuple[str, str, int, int], requested: int, free: int) -> None:
    entry = _SHORTFALLS.setdefault(key, PoolShortfall())
    entry.events += 1
    entry.blocks_requested += int(requested)
    entry.blocks_short += max(0, int(requested) - int(free))


def pool_shortfalls() -> dict[tuple[str, str, int, int], PoolShortfall]:
    """Per-geometry record of arenas the supply could not serve."""
    return dict(_SHORTFALLS)


def pool_tail_occupancy() -> dict[tuple[str, str, int, int], tuple[int, int, int]]:
    """Per-geometry `(total blocks, releasable tail blocks, page bytes)`.

    An instantaneous reading, not a running total: the caller samples it. It
    answers the one question A2e rests on -- does the top of the supply drain
    while rows are live -- and the answer bounds every partial-release
    mechanism, so it is worth having before choosing one.

    `page_bytes` is in the tuple because two lanes on one device are two pools
    with **different** page sizes (`num_heads` 12 against 16), so a caller
    summing blocks across them cannot convert the total afterwards. The
    threshold A2e is judged against is in bytes.
    """
    with _POOLS_LOCK:
        pools = dict(_POOLS)
    return {
        key: (pool.total_blocks, pool.tail_free_blocks, pool.page_bytes)
        for key, pool in pools.items()
    }


def pool_holders() -> dict[tuple[str, str, int, int], tuple[int, int, int]]:
    """Per-geometry `(storage bytes, lent blocks, borrowers)` -- who is keeping each supply resident.

    Storage frees on the last borrower with nothing lent, so `lent == 0 and borrowers > 0` is a supply held for arenas that have returned every page: a cached prefill capture between uses is
    the legitimate case, and 4.5 GiB of it pinned through an exclusive phase was the one nobody could see (2026-09-10). Sampled per turn by the scheduler; the count of such samples is the
    instrument, not this reading.
    """
    with _POOLS_LOCK:
        pools = dict(_POOLS)
    return {
        key: (pool.storage_bytes, pool.lent_blocks, pool.borrowers)
        for key, pool in pools.items()
    }


def release_pool_tails(device: torch.device | str | None = None) -> int:
    """Give every declared supply's idle tail back to the device. Bytes returned.

    The whole point of A2e, called from the one moment it matters: another
    process on this card is about to want memory. Nothing is refused and
    nothing is lost -- a pool grows back into the space on its next lease.

    `device=None` releases every pool. That is deliberate on a multi-GPU host
    too: the caller here is a separation subprocess whose device this module
    does not know, and a pool on another card giving up its *idle* tail costs
    only the remap it pays when its own workload grows again.
    """
    wanted = None if device is None else canonical_device(device)
    with _POOLS_LOCK:
        pools = [
            pool
            for key, pool in _POOLS.items()
            if wanted is None or key[0] == wanted
        ]
    return sum(pool.release_tail() for pool in pools)


def reset_pools() -> None:
    """Drop every declared supply. Tests, and process teardown."""
    with _POOLS_LOCK:
        _POOLS.clear()
        _LANES.clear()
    _SHORTFALLS.clear()


_LANE_FLOORS: dict[tuple[str, str], int] = {}


def register_lane_floor(
    device: torch.device | str,
    lane: str,
    *,
    floor_bytes: int,
) -> None:
    """Record what a lane will need before it has a supply. Allocates nothing.

    **A number, deliberately not a pool.** Declaring a floor-sized pool early
    was tried and is wrong: a pool can be leased from as soon as it exists, and
    `resize` is legal only while nothing is lent -- so the first small session
    pinned the supply at one row and the primary lane never opened. Three songs
    came out `[1, 2]` against `[1, 2, 20]`.
    """
    _LANE_FLOORS[(canonical_device(device), lane)] = max(0, int(floor_bytes))


def declared_lane_count(device: torch.device | str) -> int:
    """How many lanes have put a floor on record for this device.

    Known before any of them sizes itself, because a floor is registered at
    preload and a pool is not. That ordering is the whole reason this is
    readable at all: it answers "is anybody else going to want this card"
    at the one moment the answer can still change the answer given.
    """
    wanted = canonical_device(device)
    return sum(1 for floor_device, _lane in _LANE_FLOORS if floor_device == wanted)


def mapped_pool_bytes(
    device: torch.device | str,
    *,
    exclude: str | None = None,
) -> int:
    """Physical bytes the other lanes' KV supplies hold on this device.

    Added BACK to a device reading before it is divided -- the opposite of the subtraction it replaces.
    `unbacked_lane_floor_bytes` held the other lanes' floors out of the first declarer's reach, which protected one row each and nothing more,
    so the first lane still took the rest of the card: an IDLE lane opening several times wider than the one with a full queue behind it.

    A share of the WHOLE device is order-independent in a way a subtraction from the REMAINING device is not -- whichever lane divides second reads a smaller card precisely because the first took its share,
    and adding that back is what makes both arrive at the same pot. See `resonforge.scheduler.device.ledger`.

    MAPPED rather than declared: a declaration allocates nothing, so an unbacked pool is already inside the free reading and adding it again counts the same bytes twice.

    Two lanes of identical geometry share one pool, so this sums over pool KEYS, not lanes -- per lane would return one supply twice.
    """
    wanted = canonical_device(device)
    with _POOLS_LOCK:
        lanes = dict(_LANES)
        pools = dict(_POOLS)
    excluded = None if exclude is None else lanes.get((wanted, exclude))
    keys = {
        key
        for (lane_device, _lane), key in lanes.items()
        if lane_device == wanted and key != excluded
    }
    return sum(pools[key].mapped_bytes for key in keys if key in pools)


def declared_pool_row_capacity(device: torch.device | str, lane: str) -> int:
    """Rows this lane's KV supply can still fund, or -1 if it has no pool.

    The whole KV half of admission, in the unit admission works in. A row needs
    `row_floor_blocks` pages -- one per layer per block of its length -- so the
    supply funds `free // row_floor` rows and no arithmetic elsewhere has to
    know a page's size.

    -1 rather than 0 for "no pool declared": zero would read as "this lane can
    admit nothing", and a lane with no supply is one whose arenas are private,
    which the device-byte budget already bounds.
    """
    with _POOLS_LOCK:
        key = _LANES.get((canonical_device(device), lane))
        pool = None if key is None else _POOLS.get(key)
        if pool is None or pool.row_floor_blocks < 1:
            return -1
        return pool.free_blocks // pool.row_floor_blocks


def lane_row_bytes(device: torch.device | str, lane: str) -> int:
    """Bytes one row of this lane's KV needs, or 0 if the lane never declared.

    The number `register_lane_floor` recorded: `pages per row x page bytes`,
    for this lane's own geometry. It is a property of the *model*, not of any
    pool, which is what makes it the right divisor for "how many rows could
    this device fund" -- a question a pool sized from a width cannot answer
    about itself.
    """
    return _LANE_FLOORS.get((canonical_device(device), lane), 0)


def declared_pool_row_shortfall(device: torch.device | str, lane: str) -> int:
    """Rows this lane was asked to fund beyond what its supply can, or 0.

    `declare_pool` records every declaration's demand but can only act on the
    first one that beats the borrowers to it -- so this is the difference
    between what the sessions on a lane collectively asked for and what they
    got. Zero for a lane whose supply covers every declaration.

    In rows rather than blocks, because rows are the unit admission refuses in
    (`declared_pool_row_capacity`), and a shortfall measured in blocks cannot
    be compared against the thing it causes.
    """
    with _POOLS_LOCK:
        key = _LANES.get((canonical_device(device), lane))
        pool = None if key is None else _POOLS.get(key)
        if pool is None or pool.row_floor_blocks < 1:
            return 0
        short = pool.declared_demand_blocks - pool.total_blocks
        return max(0, short // pool.row_floor_blocks)


def declared_pool_bytes(device: torch.device | str, lane: str) -> int:
    """Every byte this lane's supply occupies, lent or not.

    Distinct from `declared_pool_free_bytes`, which is what the supply can
    still hand out. This is what a **re-declaration** would give back to the
    device first, so it belongs on the caller's side of "what could I fund if
    I re-sized this pool".
    """
    with _POOLS_LOCK:
        key = _LANES.get((canonical_device(device), lane))
        pool = None if key is None else _POOLS.get(key)
        return 0 if pool is None else pool.total_blocks * pool.page_bytes


def declared_pool_free_bytes(device: torch.device | str, lane: str) -> int:
    """Unlent KV supply this lane can actually draw on, in bytes.

    ONE lane's own pool, never a device-wide sum. Summing looked right -- it is one physical card's memory -- but a page only serves an arena of its own geometry, and the shipped models differ (12/16/24 heads).
    A lane offered another geometry's free pages is offered memory it cannot use: the banker admits an arena the pool then can't serve and it falls back to a private allocation. The over-count is in the unsafe direction.

    Bytes not pages, same reason one level down: a page is 48 KiB for one of these pools and 64 KiB for another.
    An unknown lane answers 0 -- no pool declared, no supply.
    """
    with _POOLS_LOCK:
        key = _LANES.get((canonical_device(device), lane))
        pool = None if key is None else _POOLS.get(key)
        return 0 if pool is None else pool.free_blocks * pool.page_bytes
