"""Tests for muscriptor/utils/sampling.py."""

import pytest
import torch
from muscriptor.utils.sampling import (
    length_to_mask,
    multinomial,
    sample_from_probs,
    sample_from_probs_seeded,
    sample_stratified,
    sample_top_k,
    sample_top_p,
)


def test_length_to_mask_basic():
    lengths = torch.tensor([2, 3, 1])
    mask = length_to_mask(lengths)
    assert mask.shape == (3, 3)
    expected = torch.tensor(
        [
            [True, True, False],
            [True, True, True],
            [True, False, False],
        ]
    )
    assert torch.equal(mask, expected)


def test_length_to_mask_explicit_max_len():
    lengths = torch.tensor([1, 2])
    mask = length_to_mask(lengths, max_len=4)
    assert mask.shape == (2, 4)
    assert mask[0].sum() == 1
    assert mask[1].sum() == 2


def test_length_to_mask_all_zero():
    lengths = torch.tensor([0, 0])
    mask = length_to_mask(lengths)
    assert mask.shape == (2, 1)
    assert not mask.any()


def test_multinomial_shape_1d():
    probs = torch.softmax(torch.randn(10), dim=-1)
    out = multinomial(probs, num_samples=3, replacement=True)
    assert out.shape == (3,)


def test_multinomial_shape_batched():
    probs = torch.softmax(torch.randn(4, 10), dim=-1)
    out = multinomial(probs, num_samples=1, replacement=True)
    assert out.shape == (4, 1)


def test_sample_top_k_only_top_tokens():
    # Concentrate mass on tokens 0-4; tokens 5-9 have zero probability.
    probs = torch.zeros(1, 10)
    probs[0, :5] = 0.2
    # num_samples must be <= vocab size without replacement; sample 5 times repeatedly
    results = torch.cat(
        [sample_top_k(probs, k=5, num_samples=1) for _ in range(30)], dim=-1
    )
    assert (results < 5).all(), "top-k should never sample outside the top-k"


def test_sample_top_k_shape():
    probs = torch.softmax(torch.randn(3, 20), dim=-1)
    out = sample_top_k(probs, k=5, num_samples=1)
    assert out.shape == (3, 1)


def test_sample_top_p_shape():
    probs = torch.softmax(torch.randn(2, 15), dim=-1)
    out = sample_top_p(probs, p=0.9, num_samples=1)
    assert out.shape == (2, 1)


def test_sample_top_p_within_vocab():
    probs = torch.softmax(torch.randn(1, 20), dim=-1)
    out = sample_top_p(probs, p=0.95, num_samples=10)
    assert (out >= 0).all() and (out < 20).all()


def test_sample_stratified_returns_special_when_mass_concentrated():
    special = 5
    vocab = 10
    # Put almost all mass on the special token.
    logits = torch.full((1, vocab), -10.0)
    logits[0, special] = 10.0
    probs = torch.softmax(logits, dim=-1)
    results = torch.cat(
        [sample_stratified(probs, special, first_temp=1.0) for _ in range(50)]
    )
    assert (results == special).all(), "should almost always pick the special token"


def test_sample_stratified_shape():
    probs = torch.softmax(torch.randn(2, 12), dim=-1)
    out = sample_stratified(probs, special_token=0, first_temp=1.0)
    assert out.shape == (2, 1)


def test_private_generators_with_same_seed_are_order_independent():
    probs = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    first = torch.Generator().manual_seed(123)
    second = torch.Generator().manual_seed(123)

    first_draws = [sample_from_probs(probs, generator=first).item() for _ in range(8)]
    second_draws = [sample_from_probs(probs, generator=second).item() for _ in range(8)]

    assert first_draws == second_draws


def test_sampling_with_private_generator_does_not_advance_global_rng():
    probs = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    torch.manual_seed(456)
    before = torch.random.get_rng_state()

    sample_from_probs(probs, generator=torch.Generator().manual_seed(789))

    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize(
    "dtype", (torch.float16, torch.bfloat16, torch.float32)
)
def test_stateless_seeded_sampling_does_not_depend_on_the_probability_dtype(
    dtype: torch.dtype,
) -> None:
    """The draw is computed in float32 whatever `probs` is, and must be.

    The state spans 2^31; fp16 saturates at 65,504. Casting it to `probs.dtype`
    gave `inf` -> `nan` -> `argmax` returning token 0 for every row at every
    step, deterministically and silently. Output notes fell ~20x on real runs
    while token counts did not move.

    This is parametrized over the dtype **generation actually uses** because
    the original test sampled a float32 literal, and the suite then ran in a
    separate CPU-only environment -- so the one dtype that broke was the one
    nothing exercised. That environment is gone (the suite runs once, on the
    deployed CUDA stack), which removes the *cause* and not the reason: a test
    fixed to one dtype still exercises one dtype. Equality across dtypes is
    asserted, not just non-degeneracy: a draw that merely varies could still be
    dtype-dependent.
    """
    reference = torch.softmax(torch.arange(64, dtype=torch.float32) / 8.0, dim=-1)
    probs = reference.expand(4, -1).to(dtype).contiguous()
    seeds = torch.tensor([11, 22, 33, 44])

    drawn = torch.cat(
        [
            sample_from_probs_seeded(probs, seeds, torch.full((4,), position))
            for position in range(6)
        ]
    )
    expected = torch.cat(
        [
            sample_from_probs_seeded(
                probs.to(torch.float32), seeds, torch.full((4,), position)
            )
            for position in range(6)
        ]
    )

    assert torch.equal(drawn, expected)
    assert len(set(drawn.flatten().tolist())) > 1, "every draw collapsed to one token"


def test_stateless_seeded_sampling_repeats_by_absolute_position():
    probs = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    seeds = torch.tensor([123])
    positions = torch.arange(8)
    first = torch.cat(
        [
            sample_from_probs_seeded(probs, seeds, position.view(1))
            for position in positions
        ]
    )
    second = torch.cat(
        [
            sample_from_probs_seeded(probs, seeds, position.view(1))
            for position in positions
        ]
    )

    assert torch.equal(first, second)
    assert torch.all((first >= 0) & (first < probs.shape[-1]))
