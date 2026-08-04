"""Runtime adapter between token generation and anomaly monitoring."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import torch

from muscriptor.generation_anomaly import (
    DEFAULT_ANOMALY_CONFIG,
    AnomalyMode,
    AnomalyMonitorConfig,
    GenerationAnomalyMonitor,
    MonitorDecision,
    MonitorSummary,
)
from muscriptor.tokenizer.notes import Event


@dataclass(frozen=True)
class MonitoredToken:
    token: int
    event: Event
    decision: MonitorDecision


class MonitoredGeneration(Iterator[MonitoredToken]):
    """Consume model steps while excluding forced prompt tokens from metrics."""

    def __init__(
        self,
        steps: Iterable[torch.Tensor],
        *,
        eos_id: int,
        vocab: Sequence[Event],
        mode: AnomalyMode,
        config: AnomalyMonitorConfig = DEFAULT_ANOMALY_CONFIG,
        prompt_tokens: int = 0,
        allow_periodic_recovery: bool = True,
    ) -> None:
        self._steps = iter(steps)
        self._eos_id = eos_id
        self._vocab = vocab
        self._prompt_tokens = prompt_tokens
        self._seen_tokens = 0
        self._monitor = GenerationAnomalyMonitor(
            mode,
            config,
            allow_periodic_recovery=allow_periodic_recovery,
        )
        self.ended = False

    def __iter__(self) -> MonitoredGeneration:
        return self

    def __next__(self) -> MonitoredToken:
        while True:
            step = next(self._steps)
            token = int(step[0])
            if token == self._eos_id:
                self.ended = True
                raise StopIteration
            self._seen_tokens += 1
            event = self._vocab[token]
            decision = (
                self._monitor.observe(event)
                if self._seen_tokens > self._prompt_tokens
                else MonitorDecision("continue")
            )
            return MonitoredToken(token, event, decision)

    def finalize(self) -> MonitorSummary:
        return self._monitor.finalize(self.ended)

    def close(self) -> None:
        close = getattr(self._steps, "close", None)
        if close is not None:
            close()
