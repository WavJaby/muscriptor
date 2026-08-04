"""Tests for the shared monitored-generation runtime adapter."""

import torch
from muscriptor.generation_anomaly import AnomalyMonitorConfig
from muscriptor.monitored_generation import MonitoredGeneration
from muscriptor.tokenizer.notes import Event


def test_prompt_tokens_are_excluded_and_generated_tokens_can_trigger_recovery():
    vocab = [Event("pitch", 60), Event("shift", 1), Event("EOS", 0)]
    prompt = [0] * 12
    generated = [1 if index % 8 == 0 else 0 for index in range(160)]
    steps = [torch.tensor([token]) for token in prompt + generated + [2]]
    runtime = MonitoredGeneration(
        steps,
        eos_id=2,
        vocab=vocab,
        mode="recovery",
        config=AnomalyMonitorConfig(trigger_score=3.0),
        prompt_tokens=len(prompt),
        allow_periodic_recovery=False,
    )

    decisions = [item.decision for item in runtime]
    summary = runtime.finalize()

    assert all(decision.action == "continue" for decision in decisions[:12])
    assert decisions[-1].action == "request_recovery"
    assert summary.generated_tokens == 160
    assert summary.requested_recovery
