"""Tests for muscriptor/modules/transformer.py."""

import torch
from muscriptor.modules.attention_backends import RaggedLayout
from muscriptor.modules.streaming import (
    copy_state_rows,
    increment_state_rows,
    increment_steps,
    init_states,
    reset_state_rows,
)
from muscriptor.modules.transformer import (
    StreamingMultiheadAttention,
    StreamingTransformer,
    create_sin_embedding,
    row_canonical_linear,
)

# ---------------------------------------------------------------------------
# Sinusoidal embeddings
# ---------------------------------------------------------------------------


def test_create_sin_embedding_shape():
    positions = torch.arange(10).float().view(1, 10, 1)  # [B, T, 1]
    emb = create_sin_embedding(positions, dim=16)
    assert emb.shape == (1, 10, 16)


def test_create_sin_embedding_dim_even():
    positions = torch.arange(5).float().view(1, 5, 1)
    emb = create_sin_embedding(positions, dim=8)
    assert emb.shape == (1, 5, 8)


def test_create_sin_embedding_different_positions():
    pos1 = torch.tensor([[[0.0]]])  # [1, 1, 1]
    pos2 = torch.tensor([[[1.0]]])
    e1 = create_sin_embedding(pos1, dim=8)
    e2 = create_sin_embedding(pos2, dim=8)
    assert not torch.allclose(e1, e2)


# ---------------------------------------------------------------------------
# StreamingTransformer forward
# ---------------------------------------------------------------------------


def _make_transformer(**kwargs):
    defaults = dict(d_model=32, num_heads=2, num_layers=2, dim_feedforward=64)
    defaults.update(kwargs)
    return StreamingTransformer(**defaults)


def test_streaming_transformer_output_shape():
    model = _make_transformer()
    model.eval()
    x = torch.randn(2, 10, 32)  # [B, T, D]
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 10, 32)


def test_streaming_transformer_streaming_mode():
    """Feed tokens one at a time with explicit state; check output shape."""
    model = _make_transformer()
    model.eval()
    x = torch.randn(1, 6, 32)

    model_state = init_states(model, batch_size=1, sequence_length=x.shape[1])
    streaming_outs = []
    with torch.no_grad():
        for t in range(x.shape[1]):
            out_t = model(x[:, t : t + 1, :], model_state=model_state)
            streaming_outs.append(out_t)
            increment_steps(model, model_state, increment=1)
    streaming_out = torch.cat(streaming_outs, dim=1)

    assert streaming_out.shape == (1, 6, 32)


def test_streaming_transformer_fresh_state():
    model = _make_transformer()
    model.eval()
    x = torch.randn(1, 3, 32)
    state = init_states(model, batch_size=1, sequence_length=x.shape[1])
    with torch.no_grad():
        model(x, model_state=state)
    # Allocating a new state starts from scratch.
    state = init_states(model, batch_size=1, sequence_length=x.shape[1])
    with torch.no_grad():
        out = model(x, model_state=state)
    assert out.shape == (1, 3, 32)


def test_streaming_transformer_packed_ragged_matches_independent_rows():
    torch.manual_seed(31)
    model = _make_transformer(num_layers=2)
    model.eval()
    rows = [torch.randn(2, 32), torch.randn(4, 32), torch.randn(3, 32)]
    layout = RaggedLayout((0, 2, 6, 9))
    packed = torch.cat(rows, dim=0)
    state = init_states(model, batch_size=len(rows), sequence_length=4)

    with torch.no_grad():
        actual = model.forward_ragged(packed, layout, model_state=state)
        expected = torch.cat([model(row.unsqueeze(0)).squeeze(0) for row in rows])

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    transformer_state = state[model._module_absolute_name]
    assert transformer_state["offsets"].tolist() == [2, 4, 3]
    for module_state in state.values():
        if "kv" in module_state:
            assert module_state["row_offsets"].tolist() == [2, 4, 3]


def test_ragged_kv_row_does_not_change_existing_row_attention():
    attention = StreamingMultiheadAttention(embed_dim=16, num_heads=2)
    attention.eval()
    first = torch.randn(2, 1, 16)
    second = torch.randn(2, 1, 16)
    state = init_states(attention, batch_size=2, sequence_length=4)
    reference = init_states(attention, batch_size=1, sequence_length=4)

    with torch.no_grad():
        attention(first, model_state=state)
        increment_steps(attention, state)
        attention(first[1:], model_state=reference)
        increment_steps(attention, reference)

        reset_state_rows(attention, state, torch.tensor([0]))
        ragged = attention(second, model_state=state)
        expected = attention(second[1:], model_state=reference)

    assert torch.allclose(ragged[1:], expected, atol=1e-6, rtol=1e-5)


def test_reset_state_rows_restarts_one_row_without_changing_another():
    torch.manual_seed(7)
    model = _make_transformer(num_layers=1)
    model.eval()
    old = torch.randn(2, 2, 32)
    replacement = torch.randn(1, 1, 32)
    continuing = torch.randn(1, 1, 32)
    state = init_states(model, batch_size=2, sequence_length=4)
    replacement_reference = init_states(model, batch_size=1, sequence_length=4)
    continuing_reference = init_states(model, batch_size=1, sequence_length=4)

    with torch.no_grad():
        model(old, model_state=state)
        increment_steps(model, state, increment=2)
        model(old[1:], model_state=continuing_reference)
        increment_steps(model, continuing_reference, increment=2)

        reset_state_rows(model, state, torch.tensor([0]))
        actual = model(
            torch.cat((replacement, continuing), dim=0),
            model_state=state,
        )
        expected_replacement = model(
            replacement,
            model_state=replacement_reference,
        )
        expected_continuing = model(
            continuing,
            model_state=continuing_reference,
        )

    assert torch.allclose(actual[:1], expected_replacement, atol=1e-6, rtol=1e-5)
    assert torch.allclose(actual[1:], expected_continuing, atol=1e-6, rtol=1e-5)


def test_increment_state_rows_freezes_inactive_slot_offsets():
    model = _make_transformer(num_layers=1)
    state = init_states(model, batch_size=3, sequence_length=8)

    increment_state_rows(model, state, torch.tensor([0, 2]), increment=3)

    transformer_state = state[model._module_absolute_name]
    assert transformer_state["offsets"].tolist() == [3, 0, 3]
    for module_state in state.values():
        if "kv" in module_state:
            assert module_state["row_offsets"].tolist() == [3, 0, 3]


def test_increment_steps_preserves_transformer_offset_storage():
    model = _make_transformer(num_layers=1)
    state = init_states(model, batch_size=2, sequence_length=8)
    transformer_state = state[model._module_absolute_name]
    offsets = transformer_state["offsets"]
    data_ptr = offsets.data_ptr()

    increment_steps(model, state, increment=3)

    assert transformer_state["offsets"] is offsets
    assert transformer_state["offsets"].data_ptr() == data_ptr
    assert transformer_state["offsets"].tolist() == [3, 3]


def test_copy_state_rows_transplants_private_prefill_into_fixed_slot():
    torch.manual_seed(11)
    model = _make_transformer(num_layers=1)
    model.eval()
    destination = init_states(model, batch_size=2, sequence_length=6)
    private = init_states(model, batch_size=1, sequence_length=6)
    reference = init_states(model, batch_size=1, sequence_length=6)
    old = torch.randn(2, 2, 32)
    prepared = torch.randn(1, 3, 32)
    next_token = torch.randn(1, 1, 32)

    with torch.no_grad():
        model(old, model_state=destination)
        increment_steps(model, destination, increment=2)
        model(prepared, model_state=private)
        increment_steps(model, private, increment=3)
        model(prepared, model_state=reference)
        increment_steps(model, reference, increment=3)

        copy_state_rows(
            model,
            destination,
            private,
            torch.tensor([0]),
            torch.tensor([0]),
        )
        actual = model(
            torch.cat((next_token, torch.randn_like(next_token)), dim=0),
            model_state=destination,
        )
        expected = model(next_token, model_state=reference)

    assert torch.allclose(actual[:1], expected, atol=1e-6, rtol=1e-5)
