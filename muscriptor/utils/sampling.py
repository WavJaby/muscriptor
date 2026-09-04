"""Sampling utilities for autoregressive generation."""

import torch


def chosen_token_margins(
    logits: torch.Tensor, chosen: torch.Tensor
) -> torch.Tensor:
    """Chosen-token logit margin for a whole batch, in one capture-safe step.

    `margin = chosen_logit - max(every other logit)`, which is what
    `_ShiftMarginCollector` computes one row at a time in Python. Pure tensor
    ops, so it can run *inside* a captured CUDA Graph -- the collector's
    `.item()` calls cannot, and are why every recovery row is excluded from
    graph decode today (measured: all 4,366 eager steps in a six-song run).

    `logits` is `[rows, vocab]` and `chosen` is `[rows]`; the result is
    `[rows]`. The `.float()` cast happens **before** the max, exactly as the
    per-row path does it -- taking the max in fp16 and casting afterwards is a
    different number, and these two have to agree exactly or the margins that
    select a recovery candidate would change.
    """
    values = logits.float()
    index = chosen.long().unsqueeze(1)
    chosen_logit = values.gather(1, index).squeeze(1)
    competing = values.scatter(1, index, float("-inf"))
    return chosen_logit - competing.max(dim=1).values


def length_to_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Convert a tensor of sequence lengths to a boolean mask."""
    assert len(lengths.shape) == 1
    final_length = max_len if max_len else int(lengths.max().item())
    final_length = max(final_length, 1)
    return torch.arange(final_length, device=lengths.device)[None, :] < lengths[:, None]


def multinomial(
    input: torch.Tensor, num_samples: int, replacement: bool = False, *, generator=None
) -> torch.Tensor:
    """torch.multinomial with arbitrary number of dimensions."""
    input_ = input.reshape(-1, input.shape[-1])
    sample_input = input_
    move_back = False
    if input_.device.type == "mps" and generator is not None:
        sample_input = input_.cpu()
        move_back = True
    output_ = torch.multinomial(
        sample_input,
        num_samples=num_samples,
        replacement=replacement,
        generator=generator,
    )
    if move_back:
        output_ = output_.to(input_.device)
    output = output_.reshape(*list(input.shape[:-1]), -1)
    return output


def sample_top_k(
    probs: torch.Tensor,
    k: int,
    num_samples: int = 1,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample from top-k probabilities."""
    top_k_value, _ = torch.topk(probs, k, dim=-1)
    min_value_top_k = top_k_value[..., [-1]]
    probs = probs * (probs >= min_value_top_k).float()
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return multinomial(probs, num_samples=num_samples, generator=generator)


def sample_top_p(
    probs: torch.Tensor,
    p: float,
    num_samples: int = 1,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample from nucleus (top-p) distribution."""
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    mask = probs_sum - probs_sort > p
    probs_sort = probs_sort * (~mask).float()
    probs_sort = probs_sort / probs_sort.sum(dim=-1, keepdim=True)
    next_token = multinomial(probs_sort, num_samples=num_samples, generator=generator)
    return torch.gather(probs_idx, -1, next_token)


def sample_from_probs(
    probs: torch.Tensor,
    top_p: float = 0.0,
    top_k: int = 0,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one token from probs, optionally filtered by top-p or top-k."""
    if top_p > 0.0:
        return sample_top_p(probs, top_p, generator=generator)
    if top_k > 0:
        return sample_top_k(probs, top_k, generator=generator)
    return multinomial(probs, num_samples=1, generator=generator)


def sample_from_probs_seeded(
    probs: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    top_p: float = 0.0,
    top_k: int = 0,
) -> torch.Tensor:
    """Sample from probabilities using stateless per-token random draws."""
    if probs.ndim != 2:
        raise ValueError("seeded sampling requires [batch, vocab] probabilities")
    if seeds.ndim != 1 or positions.ndim != 1:
        raise ValueError("seeded sampling metadata must be [batch]")
    if seeds.shape[0] != probs.shape[0] or positions.shape[0] != probs.shape[0]:
        raise ValueError("seeded sampling metadata must match probability batch")

    filtered = probs
    if top_p > 0.0:
        sorted_probs, sorted_indices = torch.sort(
            filtered,
            dim=-1,
            descending=True,
        )
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        filtered = torch.zeros_like(filtered).scatter(-1, sorted_indices, sorted_probs)
    elif top_k > 0:
        top_k = min(top_k, filtered.shape[-1])
        threshold = torch.topk(filtered, top_k, dim=-1).values[..., -1:]
        filtered = filtered.masked_fill(filtered < threshold, 0.0)

    token_ids = torch.arange(
        filtered.shape[-1],
        device=filtered.device,
        dtype=torch.int32,
    ).view(1, -1)
    seed_values = seeds.to(device=filtered.device, dtype=torch.int32).view(-1, 1)
    position_values = positions.to(
        device=filtered.device,
        dtype=torch.int32,
    ).view(-1, 1)
    random_state = (
        seed_values.remainder(2_147_483_647)
        + position_values * 1_103_515_245
        + (token_ids + 1) * 12_345
    )
    random_state = (
        (random_state ^ (random_state >> 13)) * 1_274_126_177
        + 1_442_695_041
    )
    random_state = random_state & 2_147_483_647
    # **float32, never `filtered.dtype`.** The state spans 2^31 and `probs` is
    # fp16 on the CUDA generation path, whose maximum is 65,504: the cast
    # saturated to `inf`, `uniform` became `inf`, `-log(-log(inf))` became
    # `nan`, and `argmax` over an all-`nan` row returned token 0 for every row
    # at every step. Deterministically, silently, from the first token of the
    # first chunk -- output notes fell ~20x while token counts did not move.
    #
    # It passed every test because the suite sampled a float32 literal while
    # running in a CPU-only environment, so the one dtype production uses was
    # the one nothing exercised. That environment is gone (2026-08-27) and the
    # test is parametrized over both dtypes, which is the half that matters --
    # removing the environment removed the cause, not the requirement.
    scores = torch.where(
        filtered > 0,
        filtered.to(torch.float32).log(),
        torch.full_like(filtered, -torch.inf, dtype=torch.float32),
    )
    uniform = (random_state.to(torch.float32) + 0.5) / 2_147_483_648.0
    gumbel = -torch.log(-torch.log(uniform.clamp_min(1e-7)))
    return (scores + gumbel).argmax(dim=-1, keepdim=True)


def sample_stratified(
    probs: torch.Tensor,
    special_token: int,
    first_temp: float,
    second_temp: float = 1.0,
    top_p: float = 0.0,
    top_k: int = 0,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample special vs. non-special first, then within non-special tokens."""
    eps = 1e-12
    probs_special = probs[..., special_token : special_token + 1].clamp(
        min=eps, max=1 - eps
    )
    logits_two = torch.cat(
        [torch.log(probs_special), torch.log(1 - probs_special)], dim=-1
    )
    logits_two = logits_two / max(first_temp, eps)
    probs_two = torch.softmax(logits_two, dim=-1)
    probs_special_temp = probs_two[..., 0:1]
    random_device = probs_special_temp.device
    if random_device.type == "mps" and generator is not None:
        random_device = torch.device("cpu")
    random_values = torch.rand(
        probs_special_temp.shape,
        device=random_device,
        dtype=probs_special_temp.dtype,
        generator=generator,
    ).to(probs_special_temp.device)
    next_token_is_special = random_values.lt(probs_special_temp)

    denom = (1 - probs_special).clamp(min=eps)
    new_probs = probs.clone() / denom
    new_probs[..., special_token] = 0.0
    if second_temp > 0:
        log_new = torch.log(new_probs.clamp(min=eps)) / second_temp
        new_probs = torch.softmax(log_new, dim=-1)

    next_token = sample_from_probs(
        new_probs, top_p=top_p, top_k=top_k, generator=generator
    )

    return torch.where(
        next_token_is_special, torch.full_like(next_token, special_token), next_token
    )
