"""Batched chosen-token margins must equal the per-row collector, exactly."""

from __future__ import annotations

import torch
from muscriptor.recovery_runtime import _ShiftMarginCollector
from muscriptor.tokenizer.notes import Event
from muscriptor.utils.sampling import chosen_token_margins


def _vocab(size: int) -> tuple[Event, ...]:
    return tuple(
        Event("shift", index) if index % 3 == 0 else Event("pitch", index)
        for index in range(size)
    )


@torch.no_grad()
def test_batched_margins_match_the_per_row_collector_exactly() -> None:
    """Exact, not close: these margins choose a recovery candidate.

    The per-row path casts to float32 *before* taking the max over competitors.
    Taking the max in the model's own dtype and casting afterwards is a
    different number, so this compares with `torch.equal`.
    """
    torch.manual_seed(11)
    vocab = _vocab(48)
    for dtype in (torch.float32, torch.float16):
        logits = (torch.randn(6, len(vocab)) * 4).to(dtype)
        # Every row chooses a shift token, so the collector records all of them
        # and the two sequences line up one for one.
        shift_ids = [i for i, e in enumerate(vocab) if e.type == "shift"]
        chosen = torch.tensor([shift_ids[i % len(shift_ids)] for i in range(6)])

        batched = chosen_token_margins(logits, chosen)

        collector = _ShiftMarginCollector(vocab)
        for row in range(logits.shape[0]):
            collector.append(None, logits[row : row + 1], chosen[row : row + 1])

        assert len(collector.margins) == logits.shape[0]
        assert torch.equal(
            torch.tensor(collector.margins), batched.cpu()
        ), f"{dtype}: {collector.margins} != {batched.tolist()}"


@torch.no_grad()
def test_batched_margins_are_defined_for_non_shift_tokens_too() -> None:
    """The batch cannot branch per row, so it computes every row.

    Selecting which rows count is the consumer's job afterwards -- that filter
    is Python and does not belong inside a graph capture.
    """
    vocab = _vocab(16)
    logits = torch.randn(3, len(vocab))
    chosen = torch.tensor([1, 2, 4])  # 1 and 2 are not shift events

    margins = chosen_token_margins(logits, chosen)

    assert margins.shape == (3,)
    assert torch.isfinite(margins).all()
