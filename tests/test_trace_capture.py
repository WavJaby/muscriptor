"""The trace reduction must survive CUDA Graph capture, bit for bit."""

from __future__ import annotations

import pytest
import torch
from muscriptor.model_trace import ModelTraceCollector


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_the_trace_reduction_replays_identically_to_eager() -> None:
    """G1-1b's precondition: activations can be exported from graph decode.

    `ModelTraceCollector.reduce` is `topk`, `logsumexp` and two dtype casts.
    Nothing about them is obviously capture-safe -- `topk` in particular picks
    among algorithms -- so this is measured rather than assumed, and compared
    with `torch.equal`: the export is training data, and a value that differs
    between decode modes would be a silent label difference.

    Three trials with different inputs, because a capture that had baked its
    *inputs* would pass a single-trial comparison against the tensors it was
    captured with.
    """
    device = torch.device("cuda")
    rows, vocab, dim = 8, 512, 128
    static_logits = torch.empty((rows, vocab), device=device, dtype=torch.float16)
    static_hidden = torch.empty((rows, dim), device=device, dtype=torch.float16)
    captured = [
        torch.empty((rows, vocab), device=device, dtype=torch.float16),
        torch.empty((rows, 16), device=device, dtype=torch.long),
        torch.empty((rows, 16), device=device, dtype=torch.float32),
        torch.empty((rows,), device=device, dtype=torch.float32),
        torch.empty((rows, dim), device=device, dtype=torch.float16),
    ]

    def body():
        for destination, value in zip(
            captured,
            ModelTraceCollector.reduce(static_hidden, static_logits),
            strict=True,
        ):
            destination.copy_(value)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            body()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()

    torch.manual_seed(3)
    for _ in range(3):
        logits = (torch.randn(rows, vocab, device=device) * 3).half()
        hidden = torch.randn(rows, dim, device=device).half()
        static_logits.copy_(logits)
        static_hidden.copy_(hidden)
        graph.replay()
        torch.cuda.synchronize()

        for replayed, eager in zip(
            captured, ModelTraceCollector.reduce(hidden, logits), strict=True
        ):
            assert torch.equal(replayed, eager)
