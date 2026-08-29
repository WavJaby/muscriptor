from __future__ import annotations

import pytest
import torch
from muscriptor.modules.device_virtual_memory import (
    granularity as virtual_granularity,
    supported as virtual_memory_supported,
)
from muscriptor.modules.paged_kv import (
    BLOCK_TOKENS,
    _VIRTUAL_RESERVATIONS_ENABLED,
    UNMAPPED,
    KVArena,
    KVBlockPool,
    KVPagesExhausted,
    SharedBlockTables,
    blocks_for_tokens,
    contiguous_block_table,
    declare_pool,
    declared_pool_free_bytes,
    declared_pool_row_shortfall,
    padded_length_for,
    physical_positions,
    page_bytes_for,
    pool_for,
    pool_key,
    pool_shortfalls,
    gather_rows,
    reset_pools,
    scatter_tokens,
)

HEADS = 2
HEAD_DIM = 4


def _cache(num_blocks: int) -> torch.Tensor:
    return torch.zeros(
        (num_blocks, BLOCK_TOKENS, HEADS, HEAD_DIM), dtype=torch.float32
    )


def _shuffled_table(rows: int, capacity: int, *, seed: int = 7) -> torch.Tensor:
    """A table whose blocks are deliberately out of order and interleaved.

    A contiguous table cannot tell a correct address computation from one that
    ignores the table entirely, because both give the same answer.
    """
    per_row = blocks_for_tokens(capacity)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(rows * per_row, generator=generator)
    return order.view(rows, per_row)


def test_a_contiguous_table_reproduces_the_slab_it_replaces() -> None:
    """The identity case, so a later difference is the table and not the maths."""
    rows, capacity = 3, 4 * BLOCK_TOKENS
    table = contiguous_block_table(rows, capacity)
    cache = _cache(rows * blocks_for_tokens(capacity))
    slab = torch.randn(rows, capacity, HEADS, HEAD_DIM)

    scatter_tokens(
        cache, table, torch.arange(rows), torch.zeros(rows, dtype=torch.long), slab
    )

    assert torch.equal(
        cache.view(rows, capacity, HEADS, HEAD_DIM),
        slab,
    )
    assert torch.equal(gather_rows(cache, table, torch.arange(rows), capacity), slab)


def test_a_shuffled_table_round_trips_every_row_independently() -> None:
    """Blocks interleaved across rows must not leak one row into another."""
    rows, capacity = 4, 3 * BLOCK_TOKENS
    table = _shuffled_table(rows, capacity)
    cache = _cache(rows * blocks_for_tokens(capacity))
    written = torch.randn(rows, capacity, HEADS, HEAD_DIM)

    scatter_tokens(
        cache, table, torch.arange(rows), torch.zeros(rows, dtype=torch.long), written
    )
    read = gather_rows(cache, table, torch.arange(rows), capacity)

    assert torch.equal(read, written)
    # The physical order really is scrambled, or the assertion above is vacuous.
    assert not torch.equal(cache.view(rows, capacity, HEADS, HEAD_DIM), written)


def test_rows_write_at_their_own_lengths() -> None:
    """Rows reach a write at different positions; that survives paging."""
    rows, capacity = 3, 2 * BLOCK_TOKENS
    table = _shuffled_table(rows, capacity, seed=11)
    cache = _cache(rows * blocks_for_tokens(capacity))
    starts = torch.tensor([0, 5, BLOCK_TOKENS + 1])
    values = torch.randn(rows, 3, HEADS, HEAD_DIM)

    scatter_tokens(cache, table, torch.arange(rows), starts, values)

    for row in range(rows):
        start = int(starts[row])
        got = gather_rows(
            cache, table, torch.tensor([row]), start + 3
        )[0, start : start + 3]
        assert torch.equal(got, values[row])


def test_a_write_that_straddles_a_block_boundary_stays_one_sequence() -> None:
    """The case a slab never had: consecutive positions, unrelated addresses."""
    table = _shuffled_table(1, 3 * BLOCK_TOKENS, seed=3)
    cache = _cache(blocks_for_tokens(3 * BLOCK_TOKENS))
    values = torch.randn(1, 4, HEADS, HEAD_DIM)

    scatter_tokens(
        cache,
        table,
        torch.tensor([0]),
        torch.tensor([BLOCK_TOKENS - 2]),
        values,
    )

    read = gather_rows(cache, table, torch.tensor([0]), BLOCK_TOKENS + 2)
    assert torch.equal(read[0, BLOCK_TOKENS - 2 : BLOCK_TOKENS + 2], values[0])


def test_an_unmapped_block_is_refused_rather_than_silently_addressed() -> None:
    """`-1` is not block `-1`. Reading one means the allocator has a bug."""
    table = contiguous_block_table(1, 2 * BLOCK_TOKENS)
    table[0, 1] = UNMAPPED
    cache = _cache(2)

    with pytest.raises(IndexError):
        gather_rows(cache, table, torch.tensor([0]), 2 * BLOCK_TOKENS)


def test_a_position_beyond_the_table_is_refused() -> None:
    table = contiguous_block_table(1, BLOCK_TOKENS)
    cache = _cache(1)

    with pytest.raises(IndexError):
        gather_rows(cache, table, torch.tensor([0]), BLOCK_TOKENS + 1)


def _pool(num_blocks: int) -> KVBlockPool:
    return KVBlockPool(
        num_blocks=num_blocks,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        device="cpu",
        dtype=torch.float32,
    )


def test_returned_pages_coalesce_back_into_their_neighbours() -> None:
    """Adjacent returns must become one run, or the free list grows per page.

    Leases no longer need contiguity, so this is no longer about being able to
    serve a request -- it is about the free list staying proportional to
    fragmentation rather than to the size of the device.
    """
    pool = _pool(10)
    first = pool.acquire(4)
    second = pool.acquire(4)

    assert (first[0], second[0]) == (0, 4)
    assert pool.free_blocks == 2

    pool.release_pages(first)
    pool.release_pages(second)

    assert pool.free_blocks == 10
    assert pool.acquire(10) is not None


def test_a_fragmented_pool_serves_what_it_has() -> None:
    """The refusal A3 retires: free blocks that no single run could offer.

    Before leases were sets this was refused with six blocks free, which is
    indistinguishable at the call site from a device that is genuinely full.
    """
    pool = _pool(10)
    low = pool.acquire(3)
    pool.acquire(4)
    high = pool.acquire(3)
    # The two returned leases are *not* adjacent, so they cannot coalesce --
    # returning neighbours instead would heal the hole and test nothing.
    pool.release_pages(low)
    pool.release_pages(high)

    assert pool.free_blocks == 6
    lease = pool.acquire(6)
    assert lease is not None
    assert sorted(lease) == [0, 1, 2, 7, 8, 9]
    assert pool.acquire(1) is None


def test_a_contiguous_lease_is_one_run_taken_from_the_lowest_that_fits() -> None:
    """Prefill reads through `slab`, so its blocks have to run consecutively.

    Lowest such run rather than best fit, for the reason `acquire` lends lowest
    first: A2e can only reclaim above the highest lent page, so a lease parked
    high pins the tail whatever it saves in packing.
    """
    pool = _pool(12)
    low = pool.acquire(2)
    pool.acquire(3)
    pool.release_pages(low)
    # Free is now [0, 1] and [5..11]: a two-run list whose first run is too
    # short for the request, so "lowest that fits" and "lowest" differ.
    assert pool.free_blocks == 9

    lease = pool.acquire_contiguous(4)

    assert lease == [5, 6, 7, 8]
    assert pool.free_blocks == 5


def test_a_contiguous_lease_is_refused_by_fragmentation_not_by_exhaustion() -> None:
    """Refusing needs its own reason, or preemption answers the wrong question.

    `acquire` returns None only when the supply is empty. This returns None
    with most of the pool free, and `longest_free_run` is what separates the
    two: the gap between it and `free_blocks` *is* the fragmentation.
    """
    pool = _pool(12)
    low = pool.acquire(3)
    pool.acquire(2)
    middle = pool.acquire(3)
    # The tail is lent as well, so the two returns cannot coalesce with it --
    # returning neighbours instead would heal the hole and test nothing.
    pool.acquire(4)
    pool.release_pages(low)
    pool.release_pages(middle)

    assert pool.free_blocks == 6
    assert pool.longest_free_run == 3
    assert pool.acquire_contiguous(4) is None
    # Nothing was taken on the way to refusing.
    assert pool.free_blocks == 6
    # And the paged lease the same supply still serves is what makes the
    # refusal a statement about layout rather than about capacity.
    assert pool.acquire(6) is not None


def test_pages_settle_at_the_bottom_of_the_pool() -> None:
    """A2e drains the top, and that drain is bounded only if pages sink.

    Not cosmetic ordering: a lease served from the highest free run pins the
    tail the release path is trying to hand back to the device.
    """
    pool = _pool(10)
    held = pool.acquire(6)
    pool.release_pages(held)

    assert pool.acquire(3) == [0, 1, 2]


def test_returning_pages_the_pool_never_lent_is_refused() -> None:
    """Silently accepting it would double-count the blocks on the next lend."""
    pool = _pool(4)
    lease = pool.acquire(2)
    pool.release_pages(lease)

    with pytest.raises(KeyError):
        pool.release_pages(lease)


@pytest.mark.parametrize("prior_blocks", (0, 3))
def test_scattered_pages_read_back_what_was_written(
    prior_blocks: int,
) -> None:
    """A row's pages are wherever the supply had them, and reads still round-trip.

    Parametrized over a lease that does **not** start at block 0, because at
    zero an arena-local numbering and an absolute one are the same tensor --
    which is how the two were able to disagree undetected.
    """
    rows, per_row = 2, 3
    pool = _pool(rows * per_row + prior_blocks)
    if prior_blocks:
        held = pool.acquire(prior_blocks)
        # Free the low blocks again so the real lease is forced to interleave
        # with them rather than sitting in one clean run above.
        pool.release_pages(held)
        pool.acquire(1)
    lease = pool.acquire(rows * per_row)
    assert lease is not None
    table = torch.tensor(lease, dtype=torch.long).view(rows, per_row)
    written = torch.randn(rows, per_row * BLOCK_TOKENS, HEADS, HEAD_DIM)

    scatter_tokens(
        pool.storage[0],
        table,
        torch.arange(rows),
        torch.zeros(rows, dtype=torch.long),
        written,
    )

    read = gather_rows(
        pool.storage[0], table, torch.arange(rows), per_row * BLOCK_TOKENS
    )
    assert torch.equal(read, written)


def test_a_declared_pool_supplies_arenas_and_takes_them_back() -> None:
    """The whole of A3: an arena reserves nothing and gives back everything.

    A paged arena holds the pool's storage from the moment it is built and
    **no pages at all**. It asks for one when a row reaches a block boundary,
    which is what makes a page it never reaches available to another lane, and
    it must return every page it did take -- nothing else frees them, and a
    leak looks exactly like a device that is smaller than it is.
    """
    from muscriptor.modules.attention_backends import TorchDenseBackend
    from muscriptor.modules.streaming import release_state_blocks

    reset_pools()
    try:
        pool = declare_pool(
            num_blocks=64,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            device="cpu",
            dtype=torch.float32,
        )
        backend = TorchDenseBackend()
        state = backend.init_state(
            batch_size=2,
            sequence_length=3 * BLOCK_TOKENS,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        arena = state["kv"]

        # Storage reserved, supply untouched.
        assert arena.storage is pool.storage
        assert arena.borrowed
        assert pool.free_blocks == 64
        assert arena.mapped_blocks(0) == 0

        tables = SharedBlockTables((arena,))
        tables.ensure((0,), (BLOCK_TOKENS,))
        assert pool.free_blocks == 63
        assert arena.held_blocks == frozenset({0})
        arena.scatter(
            0,
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.full((1, 1, HEADS, HEAD_DIM), 4.5),
        )
        assert float(pool.storage[0, int(arena.table[0, 0]), 0, 0, 0]) == 4.5

        release_state_blocks({"layer": state})

        assert pool.free_blocks == 64
        assert not pool.storage_allocated
        # Idempotent: a second close must not hand the same page out twice.
        release_state_blocks({"layer": state})
        assert pool.free_blocks == 64
    finally:
        reset_pools()


def test_a_row_that_outgrows_the_supply_is_refused_while_running() -> None:
    """What replaced the open-time refusal, and where it moved to.

    A session used to be refused its whole arena at open and fall back to a
    private allocation. There is nothing to refuse at open now, so the shortage
    surfaces where it actually happens -- a row reaching a boundary the supply
    cannot fund -- and it is recorded there, because how often *that* happens
    is what says whether the supply is the right size.
    """
    from muscriptor.modules.attention_backends import TorchDenseBackend

    reset_pools()
    try:
        pool = declare_pool(
            num_blocks=1,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            device="cpu",
            dtype=torch.float32,
        )
        backend = TorchDenseBackend()
        state = backend.init_state(
            batch_size=2,
            sequence_length=3 * BLOCK_TOKENS,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        arena = state["kv"]
        # Opened against a supply of one page, without complaint.
        assert arena.borrowed
        assert not pool_shortfalls()

        tables = SharedBlockTables((arena,))
        tables.ensure((0,), (BLOCK_TOKENS,))
        with pytest.raises(KVPagesExhausted):
            tables.ensure((1,), (BLOCK_TOKENS,))

        recorded = pool_shortfalls()[pool.key]
        assert recorded.events == 1
        assert recorded.blocks_requested == 1
        assert recorded.blocks_short == 1
        # And the refused row mapped nothing: `ensure` is priced before it
        # takes, so a refusal leaves no half-grown row behind.
        assert tables.mapped_blocks(1) == 0
    finally:
        reset_pools()


def test_supply_is_per_lane_and_counted_in_bytes() -> None:
    """Two things one sum got wrong, pinned separately.

    A page is `2 * block_tokens * heads * head_dim * itemsize`, so it is 48 KiB
    for a 12-head model and 64 KiB for a 16-head one -- neither is the 32 KiB
    accounting block, so supply crosses the scheduler boundary in bytes.

    And it is reported **per lane**, never summed across the device: those two
    pools can be declared on the same card, and a page only ever serves an
    arena of its own geometry. A lane offered the other one's free pages is
    offered memory it cannot use.
    """
    reset_pools()
    try:
        declare_pool(
            num_blocks=8, num_heads=12, head_dim=64,
            device="cpu", dtype=torch.float16, lane="small",
        )
        declare_pool(
            num_blocks=4, num_heads=16, head_dim=64,
            device="cpu", dtype=torch.float16, lane="medium",
        )
        small = pool_for("cpu", torch.float16, 12, 64)
        medium = pool_for("cpu", torch.float16, 16, 64)

        assert small.page_bytes == 2 * BLOCK_TOKENS * 12 * 64 * 2 == 48 * 1024
        assert medium.page_bytes == 2 * BLOCK_TOKENS * 16 * 64 * 2 == 64 * 1024

        assert declared_pool_free_bytes("cpu", "small") == 8 * 48 * 1024
        assert declared_pool_free_bytes("cpu", "medium") == 4 * 64 * 1024
        # Not the sum of the two, which is what the device-wide version
        # answered and what over-admitted arenas the pool could not serve.
        assert declared_pool_free_bytes("cpu", "small") != (
            8 * 48 * 1024 + 4 * 64 * 1024
        )
        # A lane that declared nothing has no supply, not a share of someone's.
        assert declared_pool_free_bytes("cpu", "large") == 0

        small.acquire(3)
        assert declared_pool_free_bytes("cpu", "small") == 5 * 48 * 1024
        assert declared_pool_free_bytes("cpu", "medium") == 4 * 64 * 1024
    finally:
        reset_pools()


def test_a_pool_gives_its_storage_back_when_nobody_is_looking_at_it() -> None:
    """Freeing on "nothing is lent" is not enough once arenas hold no pages.

    A paged arena points at the storage from the moment it is built, before it
    has taken a single page. Freeing under it would leave it addressing a
    tensor the pool has since replaced -- silently, because every index is
    still a valid block index.
    """
    reset_pools()
    try:
        pool = declare_pool(
            num_blocks=8, num_heads=HEADS, head_dim=HEAD_DIM,
            device="cpu", dtype=torch.float32,
        )
        # Declared is not allocated: nobody has borrowed yet.
        assert not pool.storage_allocated

        pool.reserve_storage()
        assert pool.storage_allocated
        pages = pool.acquire(3)

        pool.release_pages(pages)
        # Still reserved by a live arena, so the storage stays put even though
        # nothing at all is lent.
        assert pool.lent_blocks == 0
        assert pool.storage_allocated

        pool.release_borrower()
        assert not pool.storage_allocated
        assert pool.free_blocks == pool.total_blocks
    finally:
        reset_pools()


def test_a_cpu_pool_keeps_the_plain_allocation_path() -> None:
    """`None` is a legitimate answer, and this asserts the path it selects.

    It used to be the path the whole suite ran on, because MuScriptor had a
    separate CPU-only environment. That environment is gone (2026-08-27), so
    this is now the **only** thing exercising the plain allocation branch --
    which makes it more load-bearing, not less. A CUDA host reaches it through
    `device="cpu"` here and nowhere else.
    """
    reset_pools()
    try:
        pool = declare_pool(
            num_blocks=8, num_heads=HEADS, head_dim=HEAD_DIM,
            device="cpu", dtype=torch.float32,
        )
        assert pool.storage_is_virtual is False
        storage = pool.reserve_storage()
        assert storage.shape == (2, 8, BLOCK_TOKENS, HEADS, HEAD_DIM)
        pool.release_borrower()
    finally:
        reset_pools()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_cuda_pool_is_indistinguishable_from_the_plain_one() -> None:
    """Same shape, dtype, device and contents -- only the backing differs.

    A2e-2 moves exactly one thing: where the bytes come from. If anything above
    this file could tell the difference, the step would not be one variable.
    """
    reset_pools()
    try:
        pool = declare_pool(
            num_blocks=8, num_heads=HEADS, head_dim=HEAD_DIM,
            device="cuda", dtype=torch.float16,
        )
        storage = pool.reserve_storage()
        assert storage.shape == (2, 8, BLOCK_TOKENS, HEADS, HEAD_DIM)
        assert storage.dtype is torch.float16
        assert storage.device.type == "cuda"
        assert storage.is_contiguous()

        storage.fill_(1.5)
        storage[1, 3] = -2.0
        torch.cuda.synchronize()
        assert bool((storage[0] == 1.5).all().item())
        assert bool((storage[1, 3] == -2.0).all().item())

        # Only the pool declares which path it took; nothing above it can.
        assert pool.storage_is_virtual is (
            _VIRTUAL_RESERVATIONS_ENABLED
            and virtual_memory_supported(torch.cuda.current_device())
        )
        pool.release_borrower()
    finally:
        reset_pools()


def _align_up(value: int, unit: int) -> int:
    return -(-value // unit) * unit


def _align_down(value: int, unit: int) -> int:
    return value // unit * unit


def _virtual_pool(granules_per_half: int) -> tuple[KVBlockPool, int, int]:
    """A CUDA pool whose halves are exactly `granules_per_half` granules each.

    Sized from the driver's granularity and the page geometry rather than from
    a chosen block count: a pool smaller than a granule can release nothing,
    and a test that quietly sat below that threshold would assert zero and
    pass.
    """
    unit = virtual_granularity(0)
    per_half = page_bytes_for(HEADS, HEAD_DIM, torch.float16) // 2
    blocks = granules_per_half * unit // per_half
    pool = declare_pool(
        num_blocks=blocks, num_heads=HEADS, head_dim=HEAD_DIM,
        device="cuda", dtype=torch.float16,
    )
    return pool, unit, per_half


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_pool_returns_its_idle_tail_and_can_take_it_back() -> None:
    """A2e, end to end: give the device the unused tail, then grow back into it.

    Release without regrowth would make the first release a permanent shrink,
    so the two directions are one mechanism and are asserted together.

    The expected byte counts are derived from the driver's granularity and the
    page geometry, not from the pool: the two rounding directions are the thing
    under test, and reading them back off the code being tested would assert
    nothing.
    """
    reset_pools()
    try:
        pool, unit, per_half = _virtual_pool(4)
        if not pool.storage_is_virtual:
            pytest.skip("this device has no virtual memory management")
        storage = pool.reserve_storage()
        blocks = pool.total_blocks
        half = blocks * per_half
        reserved = _align_up(2 * half, unit)
        assert pool.mapped_bytes == reserved

        # One page lent, at the bottom, holding data that must survive.
        assert pool.acquire(1) == [0]
        storage[:, 0].fill_(3.0)
        torch.cuda.synchronize()

        # Two ranges: the top of the K half is interior and its end rounds
        # *down*; the top of the V half reaches the end of the reservation.
        expected = (_align_down(half, unit) - _align_up(per_half, unit)) + (
            reserved - _align_up(half + per_half, unit)
        )
        assert expected > 0, "the pool is too small for this test to mean anything"

        free_before, _ = torch.cuda.mem_get_info(0)
        returned = pool.release_tail()
        torch.cuda.synchronize()
        free_after, _ = torch.cuda.mem_get_info(0)

        assert returned == expected
        assert pool.mapped_bytes == reserved - expected
        # The bytes reached the device, not merely the process. Compared
        # against what was released because this card is shared.
        assert free_after - free_before >= expected * 0.9

        # The lent page is untouched, at the same address.
        assert storage.data_ptr() == pool.storage.data_ptr()
        assert bool((storage[:, 0] == 3.0).all().item())

        # A lease that stays low must not drag the whole supply back. This is
        # the assertion that fails if the ceiling is reset on every allocation
        # rather than only when a supply is created -- one indent level away in
        # `_ensure_storage`, and invisible from the full re-acquire below.
        assert pool.acquire(1) == [1]
        assert pool.mapped_bytes < reserved

        # Growing back: the free list never changed, so every remaining block
        # is still lendable and taking them maps their memory again.
        rest = pool.acquire(blocks - 2)
        assert rest is not None
        assert pool.mapped_bytes == reserved
        storage[:, blocks - 1].fill_(7.0)
        torch.cuda.synchronize()
        assert bool((storage[:, blocks - 1] == 7.0).all().item())
        assert bool((storage[:, 0] == 3.0).all().item())
    finally:
        reset_pools()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_pool_with_its_top_page_lent_releases_nothing() -> None:
    """However much is free lower down. A lent page can never be relocated."""
    reset_pools()
    try:
        pool, _unit, _per_half = _virtual_pool(4)
        if not pool.storage_is_virtual:
            pytest.skip("this device has no virtual memory management")
        pool.reserve_storage()
        pages = pool.acquire(pool.total_blocks)
        assert pages is not None
        mapped = pool.mapped_bytes

        pool.release_pages(pages[:-1])
        assert pool.free_blocks == pool.total_blocks - 1

        assert pool.release_tail() == 0
        assert pool.mapped_bytes == mapped
    finally:
        reset_pools()


def test_a_plain_pool_releases_nothing_and_says_so() -> None:
    """Zero here means "no mechanism", not "nothing to give back".

    `storage_is_virtual` is what separates the two. Conflating them would make
    A2e a silent no-op wherever the device cannot do it.
    """
    reset_pools()
    try:
        pool = declare_pool(
            num_blocks=8, num_heads=HEADS, head_dim=HEAD_DIM,
            device="cpu", dtype=torch.float32,
        )
        pool.reserve_storage()
        assert pool.storage_is_virtual is False
        assert pool.release_tail() == 0
        assert pool.mapped_bytes == 8 * pool.page_bytes
    finally:
        reset_pools()


def test_the_releasable_tail_is_bounded_by_the_highest_lent_page() -> None:
    """A2e's ceiling, and the one way it can read zero on a nearly empty pool.

    Lowest-first `acquire` is what makes the tail drain; a single page pinned
    high is what makes the drain worthless. Both are asserted here because the
    difference is invisible in `free_blocks`, which counts the same seven
    blocks in the two cases below.
    """
    reset_pools()
    try:
        pool = declare_pool(
            num_blocks=8, num_heads=HEADS, head_dim=HEAD_DIM,
            device="cpu", dtype=torch.float32,
        )
        assert pool.tail_free_blocks == 8

        low = pool.acquire(1)
        assert low == [0]
        # Lowest-first: one lent page costs the tail exactly one block.
        assert pool.tail_free_blocks == 7
        assert pool.free_blocks == 7

        # Pin the top block by hand -- the case lowest-first is designed to
        # avoid, and the case that makes a partial release deliver nothing.
        rest = pool.acquire(7)
        assert rest is not None
        pool.release_pages([block for block in rest if block != 7])
        # Blocks 0 and 7 lent, six free in between -- and nothing releasable.
        assert pool.free_blocks == 6
        assert pool.tail_free_blocks == 0

        pool.release_pages([7])
        assert pool.tail_free_blocks == 7
        pool.release_pages(low or [])
        assert pool.tail_free_blocks == 8
    finally:
        reset_pools()


def test_a_pool_resizes_only_while_nobody_holds_it() -> None:
    """A lent page can never be relocated -- CUDA Graphs pin addresses."""
    reset_pools()
    try:
        pool = declare_pool(
            num_blocks=8, num_heads=HEADS, head_dim=HEAD_DIM,
            device="cpu", dtype=torch.float32,
        )
        pool.reserve_storage()
        pages = pool.acquire(3)

        assert pool.resize(64) is False
        assert pool.total_blocks == 8

        pool.release_pages(pages)
        # Still refused: a live arena is pointing at this storage.
        assert pool.resize(64) is False

        pool.release_borrower()
        assert pool.resize(64) is True
        assert pool.total_blocks == 64
        assert pool.free_blocks == 64
    finally:
        reset_pools()


def _arena(
    rows: int,
    capacity: int,
    *,
    table: torch.Tensor | None = None,
    spare_blocks: int = 0,
) -> KVArena:
    """An arena over block-space storage, optionally larger than it was lent.

    `spare_blocks` is how a test says "this storage is a pool": the arena's
    geometry comes from its table, so blocks it was not lent must not appear in
    its row count, its width, or anything derived from them.
    """
    padded = padded_length_for(capacity)
    blocks = rows * blocks_for_tokens(padded) + spare_blocks
    storage = torch.zeros(
        (2, blocks, BLOCK_TOKENS, HEADS, HEAD_DIM), dtype=torch.float32
    )
    return KVArena(
        storage, rows=rows, capacity=capacity, padded_capacity=padded, table=table
    )


def test_reordering_rows_is_visible_to_both_readers() -> None:
    """A reorder the table-free reader cannot see is not a reorder.

    Permuting the table instead of the contents passed every test in the suite
    while reordering nothing at all: beam search permutes, the dense prefill
    path slices the storage row-major and never consults the table, and the two
    disagreed silently. Both readings are asserted here, on the contiguous
    arena beam search actually runs on.
    """
    arena = _arena(4, 32)
    rows = torch.arange(4)
    slab = arena.slab()
    for row in range(4):
        slab[:, row] = float(row + 1)
    permutation = torch.tensor([2, 0, 3, 1])

    arena.reorder(permutation)

    expected = (permutation + 1).to(torch.float32)
    # Row-major, the way the dense path reads it.
    torch.testing.assert_close(arena.slab()[0, :, 0, 0, 0], expected)
    # Through the table, the way every paged path reads it.
    torch.testing.assert_close(arena.gather(0, rows, 1)[:, 0, 0, 0], expected)


def test_a_paged_arena_reorders_through_its_table() -> None:
    """Same operation where the row-major reading does not exist at all."""
    table = _shuffled_table(4, padded_length_for(32))
    arena = _arena(4, 32, table=table)
    rows = torch.arange(4)
    arena.scatter(
        0,
        rows,
        torch.zeros(4, dtype=torch.long),
        torch.arange(1, 5, dtype=torch.float32)
        .view(4, 1, 1, 1)
        .expand(4, 1, HEADS, HEAD_DIM)
        .contiguous(),
    )
    permutation = torch.tensor([3, 1, 0, 2])

    arena.reorder(permutation)

    torch.testing.assert_close(
        arena.gather(0, rows, 1)[:, 0, 0, 0],
        (permutation + 1).to(torch.float32),
    )


def test_a_reordered_arena_keeps_serving_the_row_major_view() -> None:
    """Contiguity survives a reorder, because the contents moved, not the table.

    The row-major view is how prefill avoids materialising a copy the size of
    the prompt. A reorder that retired it would cost that copy for the rest of
    the arena's life.
    """
    arena = _arena(3, 32)
    assert arena.contiguous_table
    arena.reorder(torch.tensor([1, 2, 0]))
    assert arena.contiguous_table
    assert tuple(arena.slab().shape) == (
        2, 3, arena.padded_capacity, HEADS, HEAD_DIM
    )


def test_the_row_major_view_refuses_a_paged_arena() -> None:
    """Reading a paged arena row-major is wrong addresses, not an error."""
    arena = _arena(4, 32, table=_shuffled_table(4, padded_length_for(32)))
    assert not arena.contiguous_table
    with pytest.raises(ValueError, match="paged"):
        arena.slab()


def test_row_operations_follow_the_table() -> None:
    """`reset_rows` and `copy_row` address blocks, not slab offsets."""
    table = _shuffled_table(4, padded_length_for(32))
    source = _arena(4, 32, table=table.clone())
    values = torch.arange(4 * 8, dtype=torch.float32).view(4, 8, 1, 1).expand(
        4, 8, HEADS, HEAD_DIM
    )
    source.scatter(
        0, torch.arange(4), torch.zeros(4, dtype=torch.long), values.contiguous()
    )
    destination = _arena(4, 32, table=_shuffled_table(4, padded_length_for(32), seed=19))
    for row in range(4):
        destination.copy_row(source, row, row, 8)
    torch.testing.assert_close(
        destination.gather(0, torch.arange(4), 8),
        source.gather(0, torch.arange(4), 8),
    )

    destination.reset_rows(torch.tensor([1, 3]))
    remaining = destination.gather(0, torch.arange(4), 8)
    assert bool(remaining[[1, 3]].eq(0).all())
    assert bool(remaining[[0, 2]].ne(0).any())


def test_geometry_comes_from_the_table_not_the_storage() -> None:
    """An arena is as wide as it was lent, not as wide as the supply is.

    Before A3-2 both readings existed and agreed, because the storage *was* the
    lent range. It is the pool now, so every quantity derived from the storage
    shape would silently report the whole device.
    """
    arena = _arena(3, 32, spare_blocks=100)
    per_row = blocks_for_tokens(padded_length_for(32))

    assert arena.rows == 3
    assert arena.blocks_per_row == per_row
    assert arena.padded_capacity == per_row * BLOCK_TOKENS
    assert arena.total_blocks == 3 * per_row + 100
    assert tuple(arena.slab().shape) == (
        2, 3, arena.padded_capacity, HEADS, HEAD_DIM
    )


def test_an_arena_cannot_address_a_page_it_was_not_lent() -> None:
    """One block numbering makes another session's pages addressable.

    Retiring "absolute against local" removed the defect that cost a build and
    a revert, and cost this: the storage's size stops being a meaningful bound.
    What the arena has actually been lent is.
    """
    pool = _pool(64)
    arena = KVArena(
        pool.reserve_storage(),
        rows=2,
        capacity=32,
        padded_capacity=padded_length_for(32),
        pool=pool,
        paged=True,
    )
    tables = SharedBlockTables((arena,))
    tables.ensure((0,), (BLOCK_TOKENS,))
    held = arena.held_blocks
    assert held

    trespass = arena.table.clone()
    trespass[0, 0] = max(held) + 1  # the next session's first page

    with pytest.raises(ValueError, match="does not hold"):
        arena.table = trespass


def test_one_device_has_one_pool_however_it_is_spelled() -> None:
    """`"cuda"` and `"cuda:0"` are one card and were two dictionary keys.

    A declaration under one spelling and a lookup under the other miss in
    silence: the lookup answers "nobody declared a pool", the caller allocates
    privately, and the supply sized for it is never touched. Nothing raises.

    Not a defect that reached production -- every device string there is built
    as `f"cuda:{gpu}"` -- but the registries are keyed by the spelling, so
    nothing was stopping one.
    """
    assert pool_key("cpu", torch.float32, HEADS, HEAD_DIM) == pool_key(
        torch.device("cpu"), torch.float32, HEADS, HEAD_DIM
    )
    if not torch.cuda.is_available():
        pytest.skip("the two spellings only diverge on CUDA")
    reset_pools()
    try:
        declared = declare_pool(
            num_blocks=4, num_heads=HEADS, head_dim=HEAD_DIM,
            device="cuda", dtype=torch.float32, lane="small",
        )
        indexed = torch.device("cuda", torch.cuda.current_device())
        assert pool_for(indexed, torch.float32, HEADS, HEAD_DIM) is declared
        assert declared_pool_free_bytes(indexed, "small") == (
            declared.free_blocks * declared.page_bytes
        )
    finally:
        reset_pools()


def test_a_page_reads_as_zero_when_it_is_mapped() -> None:
    """A row's addressable positions read as zero until it writes them.

    That guarantee predates paging -- `reset_rows` erased a whole slab on
    install -- and paging kept the need while removing the implementation. Both
    ways a page arrives are unsafe: pool storage is `torch.empty`, and a page
    another row gave back carries what that row left. It surfaced as NaN in the
    logits, three tests away from the change that caused it.

    Poisoned rather than merely recycled, so the assertion covers both.
    """
    arena = _arena(2, 32, spare_blocks=0)
    lease = list(range(arena.rows * arena.blocks_per_row))
    arena._held = torch.tensor(lease, dtype=torch.long)
    arena._spare = list(lease)
    arena._mapped = [0, 0]
    arena.table = torch.full(
        (arena.rows, arena.blocks_per_row), UNMAPPED, dtype=torch.long
    )
    arena.storage.fill_(float("nan"))
    tables = SharedBlockTables((arena,))

    tables.ensure((0,), (BLOCK_TOKENS,))
    rows = torch.zeros(1, dtype=torch.long)
    assert float(arena.gather(0, rows, BLOCK_TOKENS).abs().max()) == 0.0

    arena.scatter(
        0, rows, torch.zeros(1, dtype=torch.long),
        torch.full((1, BLOCK_TOKENS, HEADS, HEAD_DIM), 7.0),
    )
    tables.release_rows((0,))
    tables.ensure((0,), (BLOCK_TOKENS,))

    assert float(arena.gather(0, rows, BLOCK_TOKENS).abs().max()) == 0.0


def test_a_finished_row_gives_its_pages_to_the_next_one() -> None:
    """The reclaim available before admission changes at all.

    Two rows that never overlap in time can share one row's worth of pages, so
    a state holds what its *live* rows use rather than what every row it will
    ever run might.
    """
    arena = _arena(2, 32, spare_blocks=0)
    per_row = arena.blocks_per_row
    lease = list(range(per_row))  # one row's worth for two rows
    arena._held = torch.tensor(lease, dtype=torch.long)
    arena._spare = list(lease)
    arena._mapped = [0, 0]
    arena.table = torch.full((2, per_row), UNMAPPED, dtype=torch.long)
    tables = SharedBlockTables((arena,))

    tables.ensure((0,), (per_row * BLOCK_TOKENS,))
    assert tables.mapped_blocks(0) == per_row
    with pytest.raises(KVPagesExhausted):
        tables.ensure((1,), (BLOCK_TOKENS,))

    tables.release_rows((0,))
    tables.ensure((1,), (per_row * BLOCK_TOKENS,))

    assert tables.mapped_blocks(0) == 0
    assert tables.mapped_blocks(1) == per_row


def test_every_layer_gets_back_exactly_the_pages_it_held() -> None:
    """Release across layers, not one layer repeated.

    `release_rows` used to pull each layer's slice to the host separately, so
    a per-layer loop paid a device-to-host synchronisation per layer. Batching
    the transfer is only safe if the flattening still lines each layer's pages
    up with that layer's arena -- and until this test, every case in this file
    built `SharedBlockTables` from a single arena, so nothing ever crossed a
    layer boundary. A transposed reshape would have passed all of them.

    Each layer is leased a disjoint page range of its own storage, so a page
    can only have come from the layer that held it: an off-by-one-layer
    mix-up hands layer 1's numbers to layer 0 and shows up in `_spare`.
    """
    probe = _arena(2, 32, spare_blocks=0)
    per_row = probe.blocks_per_row
    lease_size = probe.rows * per_row
    arenas = tuple(
        _arena(2, 32, spare_blocks=lease_size) for _ in range(2)
    )
    leases = []
    for layer, arena in enumerate(arenas):
        lease = [layer * lease_size + block for block in range(lease_size)]
        leases.append(lease)
        arena._held = torch.tensor(lease, dtype=torch.long)
        arena._spare = list(lease)
        arena._mapped = [0, 0]
        arena.table = torch.full(
            (arena.rows, per_row), UNMAPPED, dtype=torch.long
        )
    tables = SharedBlockTables(arenas)

    tables.ensure((0, 1), (per_row * BLOCK_TOKENS, per_row * BLOCK_TOKENS))
    for arena in arenas:
        assert arena._spare == []

    tables.release_rows((0, 1))

    for layer, arena in enumerate(arenas):
        assert sorted(arena._spare) == leases[layer], (
            f"layer {layer} was handed pages it never held: "
            f"{sorted(arena._spare)}"
        )


def _identity_table(rows: int, blocks: int) -> torch.Tensor:
    return torch.arange(rows * blocks, dtype=torch.long).reshape(rows, blocks)


def test_physical_positions_refuses_a_negative_logical_position() -> None:
    """The three guards in `physical_positions` had no test at all.

    Each one costs a device-to-host synchronisation on every `gather` and
    `scatter` -- 72 a decode quantum, the largest single site measured
    2026-08-26 -- so they are only worth paying for if they actually fire. A
    guard nobody exercises is a demolition candidate, not a safety feature.
    These three pin the exception type *and* the message, which is what lets
    the checks be fused into one synchronisation with the message re-derived
    on the failing path.
    """
    table = _identity_table(2, 4)
    rows = torch.tensor([0, 1], dtype=torch.long)
    positions = torch.tensor([[0, 1], [-1, 2]], dtype=torch.long)

    with pytest.raises(ValueError, match="logical positions cannot be negative"):
        physical_positions(table, rows, positions)


def test_physical_positions_refuses_a_position_past_the_table() -> None:
    table = _identity_table(2, 2)
    rows = torch.tensor([0, 1], dtype=torch.long)
    beyond = 2 * BLOCK_TOKENS  # block 2 of a two-block table
    positions = torch.tensor([[0, beyond], [0, 1]], dtype=torch.long)

    with pytest.raises(IndexError, match="beyond this table's blocks"):
        physical_positions(table, rows, positions)


def test_physical_positions_refuses_an_unmapped_block() -> None:
    table = _identity_table(2, 4)
    table[1, 1] = UNMAPPED
    rows = torch.tensor([0, 1], dtype=torch.long)
    positions = torch.tensor([[0, 1], [0, BLOCK_TOKENS]], dtype=torch.long)

    with pytest.raises(IndexError, match="falls in an unmapped block"):
        physical_positions(table, rows, positions)


def test_physical_positions_maps_each_row_through_its_own_blocks() -> None:
    """The success path, so the fused check cannot be 'always raise'."""
    table = torch.tensor([[3, 1], [0, 2]], dtype=torch.long)
    rows = torch.tensor([0, 1], dtype=torch.long)
    positions = torch.tensor(
        [[0, BLOCK_TOKENS + 5], [7, BLOCK_TOKENS]], dtype=torch.long
    )

    flat = physical_positions(table, rows, positions)

    assert flat.tolist() == [
        [3 * BLOCK_TOKENS, 1 * BLOCK_TOKENS + 5],
        [0 * BLOCK_TOKENS + 7, 2 * BLOCK_TOKENS],
    ]


def _count_host_reads(work) -> int:
    """How many times `work` reads a device tensor's contents back."""
    calls = 0
    originals = {
        name: getattr(torch.Tensor, name)
        for name in ("tolist", "item", "__int__", "__float__", "__bool__")
    }

    def wrap(original):
        def counted(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            return original(self, *args, **kwargs)

        return counted

    for name, original in originals.items():
        setattr(torch.Tensor, name, wrap(original))
    try:
        work()
    finally:
        for name, original in originals.items():
            setattr(torch.Tensor, name, original)
    return calls


def test_the_row_major_view_asks_the_device_for_nothing() -> None:
    """`slab` is taken once a layer during prefill's first token.

    Its only device read was the first block of the table, which cannot change
    between two writes of that table -- so it is taken in the setter, where the
    validation is already on the host side of a sync.
    """
    arena = _arena(4, 32)

    assert _count_host_reads(arena.slab) == 0


def test_the_cached_base_block_follows_a_rewritten_table() -> None:
    """The cache is only safe if it cannot outlive the table it came from.

    A base taken once at construction would survive a table write and hand the
    dense reader a view of somebody else's blocks -- no error, wrong bytes,
    which is the failure mode `slab`'s own docstring exists to prevent.
    """
    blocks_per_row = blocks_for_tokens(padded_length_for(32))
    arena = _arena(2, 32, spare_blocks=2 * blocks_per_row)
    arena.slab()[0, :] = 1.0

    moved = torch.arange(
        2 * blocks_per_row, dtype=torch.long
    ) + 2 * blocks_per_row
    arena.table = moved.reshape(2, blocks_per_row)

    assert _count_host_reads(arena.slab) == 0
    # The window moved with the table: the blocks written before the rewrite
    # are no longer the ones this view addresses.
    assert torch.equal(arena.slab()[0], torch.zeros_like(arena.slab()[0]))


def test_a_second_session_declaring_more_is_recorded_even_when_refused() -> None:
    """The silence that turned a sizing choice into an invisible one.

    `resize` refuses while pages are lent -- CUDA Graphs pin addresses, so a
    lent page can never move -- and every session on a lane declares against
    the same pool. The first session to borrow therefore fixes the supply and
    every later declaration returns without doing anything. That return value
    was discarded, so a lane serving three sessions from a supply sized for one
    was indistinguishable from a lane nobody asked more of.

    This is not the sizing fix. Whether a supply is sized by the device or by
    demand is a policy decision; being able to see that the demand was three
    times the supply is a precondition for making it.
    """
    reset_pools()
    try:
        first = declare_pool(
            num_blocks=8, num_heads=12, head_dim=64,
            device="cpu", dtype=torch.float16, lane="small", row_floor=4,
        )
        # Nothing lent yet, so this one takes effect and is not a shortfall.
        declare_pool(
            num_blocks=12, num_heads=12, head_dim=64,
            device="cpu", dtype=torch.float16, lane="small", row_floor=4,
        )
        assert first.total_blocks == 12
        assert declared_pool_row_shortfall("cpu", "small") == 0

        lease = first.acquire(1)
        assert lease is not None
        # Now a page is lent, so the supply is frozen and the demand is not.
        declare_pool(
            num_blocks=40, num_heads=12, head_dim=64,
            device="cpu", dtype=torch.float16, lane="small", row_floor=4,
        )

        assert first.total_blocks == 12, "a lent page must never be relocated"
        assert first.declared_demand_blocks == 40
        # (40 - 12) blocks short, at 4 blocks a row.
        assert declared_pool_row_shortfall("cpu", "small") == 7
    finally:
        reset_pools()


def test_a_scattered_lease_donates_its_pages_instead_of_copying_them() -> None:
    """A prefill drawn from scattered pages installs by transfer, like any other.

    `adopt_row` used to locate a row's blocks as `base + row * blocks_per_row`,
    which is only where they are when the lease runs consecutively -- so the
    whole page-transfer install was reachable only for a *contiguous* lease,
    and demanding one is what let a supply refuse a prefill with thousands of
    pages free. The host record of what each row holds asks the same question
    of any layout.

    Before that record existed this raised: `adoptable_from` was false, and the
    caller fell back to copying a row's bytes per layer.
    """
    capacity = BLOCK_TOKENS
    padded = padded_length_for(capacity)
    per_row = blocks_for_tokens(padded)
    assert per_row == 2, "this test needs two blocks a row to interleave them"
    pool = _pool(8)
    # Interleaved on purpose: no row's pages are adjacent, and no row's first
    # page is where a base-plus-stride reader would look for it.
    scattered = [4, 1, 5, 0]
    source = KVArena(
        pool.reserve_storage(),
        rows=2,
        capacity=capacity,
        padded_capacity=padded,
        table_blocks=scattered,
        blocks=scattered,
        pool=pool,
        paged=True,
    )
    assert not source.contiguous_table
    destination = KVArena(
        pool.reserve_storage(),
        rows=2,
        capacity=capacity,
        padded_capacity=padded,
        pool=pool,
        paged=True,
    )

    assert destination.adoptable_from(source)
    # `padded`, not `capacity`: a row may address the whole allocation, and
    # moving both of its blocks is what exercises two non-adjacent pages.
    moved = destination.adopt_row(source, destination=1, origin=0, length=padded)

    assert moved == per_row
    assert destination.table[1].tolist() == [4, 1]
    assert source.table[0].tolist() == [UNMAPPED, UNMAPPED]
    assert {4, 1}.issubset(destination.held_blocks)
    assert not {4, 1} & source.held_blocks
    # The sibling row is untouched and still donatable -- a batched prefill is
    # installed one row at a time.
    assert destination.adoptable_from(source)
    assert destination.adopt_row(source, destination=0, origin=1, length=padded) == per_row
    assert destination.table[0].tolist() == [5, 0]


def test_a_row_whose_pages_were_already_donated_cannot_be_donated_twice() -> None:
    """The mirror is marked with the table, so the second attempt sees it.

    Without that write the record would still name pages the source has given
    away, and a second install would hand the same physical page to two rows.
    """
    capacity = BLOCK_TOKENS
    padded = padded_length_for(capacity)
    pool = _pool(6)
    lease = [3, 1][: blocks_for_tokens(padded)]
    source = KVArena(
        pool.reserve_storage(), rows=1, capacity=capacity, padded_capacity=padded,
        table_blocks=lease, blocks=lease, pool=pool, paged=True,
    )
    first = KVArena(
        pool.reserve_storage(), rows=1, capacity=capacity, padded_capacity=padded,
        pool=pool, paged=True,
    )
    second = KVArena(
        pool.reserve_storage(), rows=1, capacity=capacity, padded_capacity=padded,
        pool=pool, paged=True,
    )
    first.adopt_row(source, destination=0, origin=0, length=capacity)

    with pytest.raises(ValueError, match="does not map"):
        second.adopt_row(source, destination=0, origin=0, length=capacity)


def test_reletting_points_the_same_table_tensor_at_new_pages() -> None:
    """The table tensor survives; the pages do not.

    A CUDA Graph captured against a prefill holds a pointer to this exact
    tensor and reads its contents at replay, so the identity of the tensor is
    the whole requirement and rebinding it would detach every capture.
    """
    capacity = BLOCK_TOKENS
    padded = padded_length_for(capacity)
    per_row = blocks_for_tokens(padded)
    pool = _pool(4 * per_row)
    first = pool.acquire(2 * per_row)
    arena = KVArena(
        pool.reserve_storage(), rows=2, capacity=capacity, padded_capacity=padded,
        table_blocks=first, blocks=first, pool=pool, paged=True,
    )
    table = arena.table
    # Taken before the first lease goes back, or the supply hands the same
    # numbers straight out again and the test proves nothing.
    second = pool.acquire(2 * per_row)
    arena.return_pages(sorted(arena.held_blocks))
    assert not set(second) & set(first)

    arena.relet(second)

    assert arena.table is table, "rebinding detaches every graph holding it"
    assert sorted(arena.table.reshape(-1).tolist()) == sorted(second)
    assert arena.held_blocks == frozenset(second)
    assert arena.rows_are_mapped_whole()


def test_reletting_an_arena_that_still_holds_pages_is_refused() -> None:
    """Those pages would be unreachable: nothing returns a page no table names."""
    capacity = BLOCK_TOKENS
    padded = padded_length_for(capacity)
    per_row = blocks_for_tokens(padded)
    pool = _pool(4 * per_row)
    held = pool.acquire(per_row)
    arena = KVArena(
        pool.reserve_storage(), rows=1, capacity=capacity, padded_capacity=padded,
        table_blocks=held, blocks=held, pool=pool, paged=True,
    )
    replacement = pool.acquire(per_row)

    with pytest.raises(ValueError, match="still holds"):
        arena.relet(replacement)


def test_reletting_refuses_a_page_mapped_to_two_rows() -> None:
    """A duplicate is two rows writing one page, which no later check catches."""
    capacity = BLOCK_TOKENS
    padded = padded_length_for(capacity)
    per_row = blocks_for_tokens(padded)
    pool = _pool(4 * per_row)
    lease = pool.acquire(2 * per_row)
    arena = KVArena(
        pool.reserve_storage(), rows=2, capacity=capacity, padded_capacity=padded,
        table_blocks=lease, blocks=lease, pool=pool, paged=True,
    )
    arena.return_pages(sorted(arena.held_blocks))

    with pytest.raises(ValueError, match="two rows"):
        arena.relet([lease[0]] * (2 * per_row))


def test_handing_back_leaves_an_arena_ready_to_be_relet() -> None:
    """The other half of `relet`: pages go, the arena and its table stay.

    `release` cannot serve this -- it drops the pool as well, which is right
    for a state nothing will use again and fatal for one a captured graph was
    built against.
    """
    capacity = BLOCK_TOKENS
    padded = padded_length_for(capacity)
    per_row = blocks_for_tokens(padded)
    pool = _pool(4 * per_row)
    lease = pool.acquire(2 * per_row)
    arena = KVArena(
        pool.reserve_storage(), rows=2, capacity=capacity, padded_capacity=padded,
        table_blocks=lease, blocks=lease, pool=pool, paged=True,
    )
    free_before = pool.free_blocks

    arena.hand_back()

    assert pool.free_blocks == free_before + 2 * per_row
    assert arena.borrowed, "release drops the pool; hand_back must not"
    assert arena.held_blocks == frozenset()
    # Idempotent, and still relettable afterwards.
    arena.hand_back()
    again = pool.acquire(2 * per_row)
    arena.relet(again)
    assert arena.rows_are_mapped_whole()
