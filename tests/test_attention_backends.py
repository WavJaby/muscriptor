import pytest
import torch
from muscriptor.models.lm import LMModel
from muscriptor.modules.attention_backends import (
    CudaContiguousBackend,
    RaggedLayout,
    TorchDenseBackend,
    select_attention_backend,
)
from muscriptor.modules.conditioners import ConditioningProvider
from muscriptor.modules.paged_kv import BLOCK_TOKENS
from muscriptor.modules.streaming import init_states


def test_torch_dense_packed_ragged_attention_matches_independent_rows():
    torch.manual_seed(113)
    layout = RaggedLayout((0, 2, 5, 9))
    q = torch.randn(9, 2, 8)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    actual = TorchDenseBackend.attend_ragged(q, k, v, layout)
    expected = []
    for start, end in zip(layout.offsets, layout.offsets[1:], strict=False):
        row = TorchDenseBackend().attend(
            q[start:end].unsqueeze(0),
            k[start:end].unsqueeze(0),
            v[start:end].unsqueeze(0),
            None,
        )
        expected.append(row.squeeze(0).transpose(0, 1))
    torch.testing.assert_close(actual, torch.cat(expected, dim=0))


def test_ragged_layout_mask_is_block_diagonal_and_causal():
    layout = RaggedLayout((0, 2, 5))

    mask = layout.block_diagonal_causal_mask(device=torch.device("cpu"))

    assert mask.tolist() == [
        [True, False, False, False, False],
        [True, True, False, False, False],
        [False, False, True, False, False],
        [False, False, True, True, False],
        [False, False, True, True, True],
    ]


def test_torch_dense_ragged_append_tracks_offsets_and_physical_rows():
    backend = TorchDenseBackend()
    state = backend.init_state(
        batch_size=3,
        sequence_length=8,
        num_heads=2,
        head_dim=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    first_layout = RaggedLayout((0, 2, 5))
    first_k = torch.arange(5 * 2 * 4, dtype=torch.float32).reshape(5, 2, 4)
    first_v = first_k + 100
    first_ranges = backend.complete_kv_ragged(
        first_k,
        first_v,
        state,
        first_layout,
        physical_rows=torch.tensor((2, 0)),
    )
    assert first_ranges.host == ((0, 2), (0, 3))
    second_layout = RaggedLayout((0, 1, 3))
    second_k = torch.full((3, 2, 4), 7.0)
    second_v = torch.full((3, 2, 4), 9.0)
    second_ranges = backend.complete_kv_ragged(
        second_k,
        second_v,
        state,
        second_layout,
        physical_rows=torch.tensor((2, 0)),
    )
    assert second_ranges.host == ((0, 3), (0, 5))
    torch.testing.assert_close(state["kv"].slab()[0, 2, 2], second_k[0])
    torch.testing.assert_close(state["kv"].slab()[0, 0, 3:5], second_k[1:])


def test_ragged_append_casts_projection_dtype_to_cache_dtype():
    backend = CudaContiguousBackend(cache_dtype=torch.float16)
    state = backend.init_state(
        batch_size=2,
        sequence_length=8,
        num_heads=2,
        head_dim=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    layout = RaggedLayout((0, 2, 5))
    k = torch.arange(5 * 2 * 4, dtype=torch.float32).reshape(5, 2, 4)
    v = k + 100

    backend.complete_kv_ragged(k, v, state, layout)

    assert state["kv"].storage.dtype == torch.float16
    expected = k.to(torch.float16)
    torch.testing.assert_close(state["kv"].slab()[0, 0, :2], expected[:2])
    torch.testing.assert_close(state["kv"].slab()[0, 1, :3], expected[2:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_torch_dense_ragged_append_scatter_runs_on_cuda():
    device = torch.device("cuda")
    backend = TorchDenseBackend()
    state = backend.init_state(
        batch_size=3,
        sequence_length=8,
        num_heads=2,
        head_dim=4,
        device=device,
        dtype=torch.float32,
    )
    layout = RaggedLayout((0, 2, 5))
    k = torch.arange(5 * 2 * 4, device=device, dtype=torch.float32).reshape(5, 2, 4)
    v = k + 100

    ranges = backend.complete_kv_ragged(
        k,
        v,
        state,
        layout,
        physical_rows=torch.tensor((2, 0), device=device),
    )

    assert ranges.host == ((0, 2), (0, 3))
    assert state["row_offsets"].tolist() == [3, 0, 2]
    torch.testing.assert_close(state["kv"].slab()[0, 2, :2], k[:2])
    torch.testing.assert_close(state["kv"].slab()[0, 0, :3], k[2:])


def test_auto_is_rejected_by_the_concrete_backend_selector():
    with pytest.raises(ValueError, match="unknown attention backend"):
        select_attention_backend("auto", capability=(7, 5))


def test_explicit_dense_is_available_on_unknown_hardware():
    backend, selection = select_attention_backend("torch-dense")

    assert backend.name == "torch-dense"
    assert selection.reason == "explicit dense backend"


def test_explicit_cuda_contiguous_is_hot_replacement_capable():
    backend, selection = select_attention_backend(
        "cuda-contiguous", capability=(6, 1)
    )

    assert isinstance(backend, CudaContiguousBackend)
    assert selection.selected == "cuda-contiguous"
    assert selection.supports_hot_replacement


def test_a_shuffled_block_table_gives_the_same_kv_as_a_contiguous_one() -> None:
    """The equivalence the whole staging rests on.

    `complete_kv` now writes and reads through the block table. With the
    identity table that has to be byte-identical to the slice it replaced, or
    the access path changed something on its way out. With a shuffled table it
    has to produce the *same* answer from different addresses, or the table is
    not being consulted. Both, or the next step -- a table that is no longer the
    identity -- has nothing to stand on.
    """
    backend = TorchDenseBackend()
    kwargs = dict(
        batch_size=3,
        sequence_length=2 * BLOCK_TOKENS,
        num_heads=2,
        head_dim=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    torch.manual_seed(5)
    k = torch.randn(3, 4, 2, 4)
    v = torch.randn(3, 4, 2, 4)

    outputs = []
    for shuffle in (False, True):
        state = backend.init_state(**kwargs)
        state["kv"].storage.zero_()
        backend._materialize_row_offsets(state)
        if shuffle:
            order = torch.randperm(
                state["kv"].table.numel(),
                generator=torch.Generator().manual_seed(2),
            )
            state["kv"].table = order.view(state["kv"].table.shape)
        outputs.append(backend.complete_kv(k, v, state))

    contiguous, shuffled = outputs
    assert torch.equal(contiguous[0], shuffled[0])
    assert torch.equal(contiguous[1], shuffled[1])
    assert contiguous[2].host == shuffled[2].host


def test_cuda_contiguous_cache_uses_decode_dtype():
    backend = CudaContiguousBackend(cache_dtype=torch.float16)
    state = backend.init_state(
        batch_size=2,
        sequence_length=9,
        num_heads=2,
        head_dim=64,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    # 9 positions round up to one whole block: a logical position always has a
    # block to live in, so the addressing needs no partial-tail case.
    from muscriptor.modules.paged_kv import padded_length_for

    assert state["kv"].slab().shape == (
        2, 2, padded_length_for(BLOCK_TOKENS), 2, 64
    )
    assert state["kv"].storage.dtype == torch.float16


def test_cuda_contiguous_dense_seam_preserves_residual_dtype():
    backend = CudaContiguousBackend(cache_dtype=torch.float16)
    q = torch.randn(2, 1, 2, 64)
    k = torch.randn(2, 7, 2, 64).half()
    v = torch.randn_like(k)

    output = backend.attend(q, k, v, None)

    assert output.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_contiguous_matches_dense_ragged_rows_and_appends():
    torch.manual_seed(79)
    device = torch.device("cuda")
    backend = CudaContiguousBackend(cache_dtype=torch.float16)
    state = backend.init_state(
        batch_size=3,
        sequence_length=128,
        num_heads=2,
        head_dim=64,
        device=device,
        dtype=torch.float32,
    )
    lengths = [48, 83, 127]
    starts = [7, 13, 19]
    state["kv"].storage.normal_()
    state["row_offsets"] = torch.tensor(lengths, device=device)
    state["valid_starts"] = torch.tensor(starts, device=device)
    state["row_offsets_host"] = lengths.copy()
    state["valid_starts_host"] = starts.copy()
    original = state["kv"].slab().clone()
    q = torch.randn(3, 1, 2, 64, device=device)
    current_k = torch.randn_like(q)
    current_v = torch.randn_like(q)

    k, v, ranges = backend.complete_kv(current_k, current_v, state)
    actual = backend.attend(q, k, v, ranges)
    expected = []
    dense = TorchDenseBackend()
    for row, (start, end) in enumerate(zip(starts, lengths, strict=True)):
        key = torch.cat(
            (original[0, row : row + 1, start:end], current_k[row : row + 1]),
            dim=1,
        )
        value = torch.cat(
            (original[1, row : row + 1, start:end], current_v[row : row + 1]),
            dim=1,
        )
        expected.append(dense.attend(q[row : row + 1], key, value, None))

    torch.testing.assert_close(actual, torch.cat(expected), atol=3e-3, rtol=3e-3)
    # Through the table, because that is what the fused append wrote through:
    # `k`/`v` are the pool in block space now, not one row per index.
    arena = state['kv']
    for row, end in enumerate(lengths):
        rows_index = torch.tensor([row], device=device)
        torch.testing.assert_close(
            arena.gather(0, rows_index, end + 1)[0, end], current_k[row, 0].half()
        )
        torch.testing.assert_close(
            arena.gather(1, rows_index, end + 1)[0, end], current_v[row, 0].half()
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_defective_block_table_entry_is_a_named_fault_not_silent_corruption():
    """The kernel clamps an UNMAPPED or out-of-range entry and sets the fault
    flag; `check_block_table_fault` turns it into the `IndexError` the dense
    path raises on the same state. Both defect shapes share one unsigned
    compare, so both are exercised; the clean run in between proves the flag
    is consumed, not sticky."""
    from muscriptor.modules.cuda_contiguous_attention import (
        check_block_table_fault,
        consume_block_table_fault,
    )
    from muscriptor.modules.paged_kv import UNMAPPED

    torch.manual_seed(101)
    device = torch.device("cuda")
    backend = CudaContiguousBackend(cache_dtype=torch.float16)
    state = backend.init_state(
        batch_size=2,
        sequence_length=64,
        num_heads=2,
        head_dim=64,
        device=device,
        dtype=torch.float32,
    )
    state["kv"].storage.normal_()
    lengths = [40, 24]
    state["row_offsets"] = torch.tensor(lengths, device=device)
    state["valid_starts"] = torch.zeros(2, dtype=torch.long, device=device)
    state["row_offsets_host"] = lengths.copy()
    state["valid_starts_host"] = [0, 0]
    arena = state["kv"]
    consume_block_table_fault(device)

    def attend_once():
        q = torch.randn(2, 1, 2, 64, device=device)
        k, v, ranges = backend.complete_kv(
            torch.randn_like(q), torch.randn_like(q), state
        )
        return backend.attend(q, k, v, ranges)

    attend_once()
    check_block_table_fault(device)  # clean table: no fault to report

    healthy = int(arena.table[0, 1])
    arena.table[0, 1] = UNMAPPED  # row 0 reads positions 16..31 through it
    attend_once()
    with pytest.raises(IndexError, match="block-table"):
        check_block_table_fault(device)

    arena.table[0, 1] = healthy
    attend_once()
    check_block_table_fault(device)  # consumed, and a repaired table is clean

    arena.table[0, 1] = arena.total_blocks + 7  # past the cache, not UNMAPPED
    attend_once()
    with pytest.raises(IndexError, match="block-table"):
        check_block_table_fault(device)
    arena.table[0, 1] = healthy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a_graph_replay_reports_a_block_table_fault_the_wrapper_cannot_see():
    """The load-bearing half of the kernel fault check: a replay never
    re-enters the Python wrapper, so only the device-side flag can see a table
    corrupted between replays. The table tensor's address is baked into the
    capture and its *contents* are what change -- exactly production's shape."""
    from muscriptor.modules.cuda_contiguous_attention import (
        check_block_table_fault,
        consume_block_table_fault,
    )
    from muscriptor.modules.paged_kv import UNMAPPED

    torch.manual_seed(103)
    device = torch.device("cuda")
    backend = CudaContiguousBackend(cache_dtype=torch.float16)
    state = backend.init_state(
        batch_size=2,
        sequence_length=64,
        num_heads=2,
        head_dim=64,
        device=device,
        dtype=torch.float32,
    )
    state["kv"].storage.normal_()
    lengths = [40, 24]
    state["row_offsets"] = torch.tensor(lengths, device=device)
    state["valid_starts"] = torch.zeros(2, dtype=torch.long, device=device)
    state["row_offsets_host"] = lengths.copy()
    state["valid_starts_host"] = [0, 0]
    arena = state["kv"]
    consume_block_table_fault(device)

    q = torch.randn(2, 1, 2, 64, device=device)
    append_k = torch.randn_like(q)
    append_v = torch.randn_like(q)
    k, v, ranges = backend.complete_kv(append_k, append_v, state)
    backend.attend(q, k, v, ranges)  # warm: extension loaded, output cached
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.attend(q, k, v, ranges)
    graph.replay()
    check_block_table_fault(device)  # healthy table: capture and replay clean

    healthy = int(arena.table[0, 1])
    arena.table[0, 1] = UNMAPPED
    graph.replay()
    with pytest.raises(IndexError, match="block-table"):
        check_block_table_fault(device)

    arena.table[0, 1] = healthy
    graph.replay()
    check_block_table_fault(device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_contiguous_reads_packed_projection_views_without_cloning():
    torch.manual_seed(89)
    device = torch.device("cuda")
    backend = CudaContiguousBackend(cache_dtype=torch.float16)
    state = backend.init_state(
        batch_size=3,
        sequence_length=64,
        num_heads=2,
        head_dim=64,
        device=device,
        dtype=torch.float32,
    )
    state["kv"].storage.normal_()
    lengths = [31, 43, 55]
    state["row_offsets"] = torch.tensor(lengths, device=device)
    state["valid_starts"] = torch.zeros(3, dtype=torch.long, device=device)
    state["row_offsets_host"] = lengths.copy()
    state["valid_starts_host"] = [0, 0, 0]
    original = state["kv"].slab().clone()
    packed = torch.randn(3, 1, 3, 2, 64, device=device)
    q, current_k, current_v = packed.unbind(dim=2)
    assert not q.is_contiguous()
    assert not current_k.is_contiguous()

    k, v, ranges = backend.complete_kv(current_k, current_v, state)
    actual = backend.attend(q, k, v, ranges)
    expected = []
    dense = TorchDenseBackend()
    for row, end in enumerate(lengths):
        key = torch.cat(
            (original[0, row : row + 1, :end].float(), current_k[row : row + 1]),
            dim=1,
        )
        value = torch.cat(
            (original[1, row : row + 1, :end].float(), current_v[row : row + 1]),
            dim=1,
        )
        expected.append(dense.attend(q[row : row + 1], key, value, None))

    torch.testing.assert_close(actual, torch.cat(expected), atol=3e-3, rtol=3e-3)


def test_lm_configures_one_dense_backend_across_all_layers():
    model = LMModel(
        condition_provider=ConditioningProvider({}, device=torch.device("cpu")),
        card=16,
        dim=16,
        num_heads=2,
        hidden_scale=2,
        num_layers=2,
    )

    selection = model.configure_attention_backend("torch-dense")

    backends = [layer.self_attn.attention_backend for layer in model.transformer.layers]
    assert selection.selected == "torch-dense"
    assert backends[0] is backends[1]


def test_copy_rows_from_moves_each_row_with_its_own_offsets():
    """Install rows out of order, and check every per-row field follows.

    `copy_rows_from` is what a hot admit runs -- `streaming.py:295`, once per
    layer -- and nothing in this suite named it before. It reads three per-row
    quantities out of the source state (`row_offsets`, `valid_starts`, and the
    host mirrors of both) and used to pull each one across the device boundary
    a row at a time. Batching those reads is only safe if each destination
    still gets *its own* source's values.

    The rows are deliberately permuted and every source row given a distinct
    offset, start and payload: any version that gathers by destination index,
    or that zips the batched reads against the wrong order, hands row 2 the
    values belonging to row 0.
    """
    backend = TorchDenseBackend()
    device = torch.device("cpu")
    shape = dict(
        batch_size=3, sequence_length=BLOCK_TOKENS * 4, num_heads=2,
        head_dim=64, device=device, dtype=torch.float32,
    )
    source = backend.init_state(**shape)
    destination = backend.init_state(**shape)

    lengths = [BLOCK_TOKENS, BLOCK_TOKENS * 2, BLOCK_TOKENS * 3]
    starts = [1, 5, 9]
    source["kv"].storage.normal_()
    source["row_offsets"] = torch.tensor(lengths, device=device)
    source["valid_starts"] = torch.tensor(starts, device=device)
    source["row_offsets_host"] = list(lengths)
    source["valid_starts_host"] = list(starts)
    for key in ("row_offsets_host", "valid_starts_host"):
        destination[key] = [0, 0, 0]
    destination["row_offsets"] = torch.zeros(3, dtype=torch.long, device=device)
    destination["valid_starts"] = torch.zeros(3, dtype=torch.long, device=device)
    original = source["kv"].slab().clone()

    # Permuted on purpose: destination 2 <- source 0, destination 0 <- source 1.
    destination_rows = torch.tensor([2, 0], dtype=torch.long, device=device)
    source_rows = torch.tensor([0, 1], dtype=torch.long, device=device)

    backend.copy_rows_from(destination, source, destination_rows, source_rows)

    for target, origin in ((2, 0), (0, 1)):
        end = lengths[origin]
        assert destination["row_offsets_host"][target] == end
        assert destination["valid_starts_host"][target] == starts[origin]
        assert int(destination["row_offsets"][target]) == end
        assert int(destination["valid_starts"][target]) == starts[origin]
        torch.testing.assert_close(
            destination["kv"].slab()[0, target, :end],
            original[0, origin, :end],
        )
    # The row nobody wrote keeps the reset it was given, not a neighbour's copy.
    assert destination["row_offsets_host"][1] == 0


_PREFILL_HEADS = 2
_PREFILL_HEAD_DIM = 4


def _prefill_arenas(rows: int, capacity: int):
    """One private arena and one pool-borrowed arena of identical geometry.

    The pair is the whole point: `complete_kv` picks its access path from
    `arena.borrowed`, so running the same write through both is what says the
    path moved and the bytes did not.
    """
    from muscriptor.modules.paged_kv import (
        KVArena,
        KVBlockPool,
        blocks_for_tokens,
        padded_length_for,
    )

    padded = padded_length_for(capacity)
    per_row = blocks_for_tokens(padded)
    private_storage = torch.zeros(
        (2, rows * per_row, BLOCK_TOKENS, _PREFILL_HEADS, _PREFILL_HEAD_DIM),
        dtype=torch.float32,
    )
    private = KVArena(
        private_storage, rows=rows, capacity=capacity, padded_capacity=padded
    )
    pool = KVBlockPool(
        num_blocks=rows * per_row + 3,
        num_heads=_PREFILL_HEADS,
        head_dim=_PREFILL_HEAD_DIM,
        device="cpu",
        dtype=torch.float32,
    )
    # Offset from zero so a borrowed arena that fell back to row-major
    # addressing would read the wrong blocks rather than accidentally the right
    # ones.
    pool.acquire(3)
    lease = pool.acquire(rows * per_row)
    assert lease is not None
    # Checked, not hoped for: the offset is the whole sensitivity of the
    # comparison below. With a lease starting at block 0 a borrowed arena that
    # ignored its table entirely would read the same bytes as the private one
    # and the test would pass while measuring nothing.
    assert min(lease) >= 3
    borrowed = KVArena(
        pool.reserve_storage(),
        rows=rows,
        capacity=capacity,
        padded_capacity=padded,
        table_blocks=lease,
        blocks=lease,
        pool=pool,
        paged=True,
    )
    return private, borrowed


def _prefill_state(arena):
    return {"kv": arena, "offset": 0, "row_offsets": None}


def test_a_pool_borrowed_prefill_writes_the_bytes_the_slab_path_wrote():
    """The access path moves; the result does not.

    A borrowed prefill addresses its KV through the block table so that a
    captured graph is not tied to a lease's base address. That is only a change
    of route if it reads and writes the same positions, which is what this
    compares -- against the private arena, which still takes `slab`.
    """
    torch.manual_seed(9)
    rows, capacity, steps = 3, 40, 11
    private, borrowed = _prefill_arenas(rows, capacity)
    k = torch.randn(rows, steps, _PREFILL_HEADS, _PREFILL_HEAD_DIM)
    v = torch.randn_like(k)
    backend = TorchDenseBackend()

    private_k, private_v, private_ranges = backend.complete_kv(
        k, v, _prefill_state(private)
    )
    borrowed_k, borrowed_v, borrowed_ranges = backend.complete_kv(
        k, v, _prefill_state(borrowed)
    )

    assert private_ranges is None and borrowed_ranges is None
    torch.testing.assert_close(borrowed_k, private_k)
    torch.testing.assert_close(borrowed_v, private_v)
    # And the caches agree, read the one way both arenas can be read.
    every_row = torch.arange(rows)
    for half in (0, 1):
        torch.testing.assert_close(
            borrowed.gather(half, every_row, steps),
            private.gather(half, every_row, steps),
        )


def test_a_prefill_longer_than_its_arena_is_refused_on_the_host():
    """The bound `physical_positions` no longer asks the device for.

    Skipping the device verdict is only legitimate while the caller states the
    same facts, so the caller's statement has to be able to fail.
    """
    rows, capacity, = 2, 32
    _private, borrowed = _prefill_arenas(rows, capacity)
    too_long = borrowed.padded_capacity + 1
    k = torch.zeros(rows, too_long, _PREFILL_HEADS, _PREFILL_HEAD_DIM)

    with pytest.raises(IndexError, match="exceeds"):
        TorchDenseBackend().complete_kv(k, k.clone(), _prefill_state(borrowed))


def test_a_prefill_arena_holding_unmapped_rows_is_refused_on_the_host():
    """The `UNMAPPED` check, moved to where the fact is already known.

    A lazily-mapped arena addresses nothing until a row grows into it. Writing
    a prefill through it would index block `-1`, which is a negative offset and
    silent corruption rather than an error -- the same trap
    `cuda_contiguous_attention` documents for its own table.
    """
    from muscriptor.modules.paged_kv import (
        KVArena,
        KVBlockPool,
        blocks_for_tokens,
        padded_length_for,
    )

    rows, capacity = 2, 32
    padded = padded_length_for(capacity)
    per_row = blocks_for_tokens(padded)
    pool = KVBlockPool(
        num_blocks=rows * per_row,
        num_heads=_PREFILL_HEADS,
        head_dim=_PREFILL_HEAD_DIM,
        device="cpu",
        dtype=torch.float32,
    )
    lazily_mapped = KVArena(
        pool.reserve_storage(),
        rows=rows,
        capacity=capacity,
        padded_capacity=padded,
        pool=pool,
        paged=True,
    )
    assert not lazily_mapped.rows_are_mapped_whole()
    k = torch.zeros(rows, 4, _PREFILL_HEADS, _PREFILL_HEAD_DIM)

    with pytest.raises(IndexError, match="unmapped"):
        TorchDenseBackend().complete_kv(
            k, k.clone(), _prefill_state(lazily_mapped)
        )


def _tiny_lm(card: int = 16) -> LMModel:
    torch.manual_seed(5)
    model = LMModel(
        condition_provider=ConditioningProvider({}, device=torch.device("cpu")),
        card=card,
        dim=16,
        num_heads=2,
        hidden_scale=2,
        num_layers=2,
    )
    model.configure_attention_backend("torch-dense")
    return model.eval()


def test_a_padded_prefill_samples_the_token_the_unpadded_one_does():
    """The numerics gate for bucketed capture: padding must change nothing.

    A prefill forward is captured per *shape*, so prompts are padded up to a
    bucket. Attention is causal, so trailing pads cannot reach the real final
    position -- but `logits[:, -1]` lands on a pad, and sampling from it is a
    token the model was never asked for. `last_index` is what says which
    position is the real one, and this is what proves it does.
    """
    model = _tiny_lm()
    prompt = [3, 7, 2, 5]
    real = torch.tensor([[model.initial_token_id, *prompt]], dtype=torch.long)
    pad_to = 12
    padded = torch.zeros((1, pad_to), dtype=torch.long)
    padded[0, : real.shape[1]] = real[0]

    def logits(sequence, last_index):
        state = init_states(model, batch_size=1, sequence_length=32)
        with torch.no_grad():
            return model._compute_logits(
                sequence, {}, state, first_step=True, cfg_coef=1.0,
                last_index=last_index,
            )

    def token(sequence, last_index):
        state = init_states(model, batch_size=1, sequence_length=32)
        with torch.no_grad():
            return int(
                model._sample_next_token(
                    sequence, {}, state, first_step=True,
                    use_sampling=False, cfg_coef=1.0, last_index=last_index,
                )[0]
            )

    true_position = torch.tensor([real.shape[1] - 1], dtype=torch.long)
    assert token(padded, true_position) == token(real, None)
    # Compared as logits, not as the sampled token: on a small vocabulary two
    # different positions land on the same argmax often enough that the token
    # cannot tell "padding is ignored" from "padding is read and happens to
    # agree" -- which it did, at 16 tokens.
    torch.testing.assert_close(logits(padded, true_position), logits(real, None))
    assert not torch.allclose(logits(padded, None), logits(real, None))


def test_the_last_position_index_repeats_across_a_cfg_doubled_batch():
    """Under CFG the model sees `[rows, rows]`; the index names `rows` of them."""
    from muscriptor.models.lm import _at_last_position

    values = torch.arange(4 * 3).reshape(4, 3)
    index = torch.tensor([2, 0])

    picked = _at_last_position(values, index)

    assert picked.tolist() == [2, 3, 8, 9]
