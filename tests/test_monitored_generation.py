"""Tests for the shared monitored-generation runtime adapter."""

import torch
from muscriptor.generation_anomaly import AnomalyMonitorConfig
from muscriptor.monitored_generation import MonitoredGeneration
from muscriptor.tokenizer.notes import Event


def test_prompt_tokens_are_excluded_and_rolling_score_stays_advisory():
    vocab = [Event("pitch", 60), Event("shift", 1), Event("EOS", 0)]
    prompt = [0] * 12
    generated = [1 if index % 8 == 0 else 0 for index in range(160)]
    steps = [torch.tensor([token]) for token in prompt + generated + [2]]
    runtime = MonitoredGeneration(
        steps,
        eos_id=2,
        vocab=vocab,
        anomaly_detection=True,
        config=AnomalyMonitorConfig(trigger_score=3.0),
        prompt_tokens=len(prompt),
        allow_periodic_recovery=False,
    )

    decisions = [item.decision for item in runtime]
    summary = runtime.finalize()

    assert all(decision.action == "continue" for decision in decisions[:12])
    assert all(decision.action == "continue" for decision in decisions)
    assert decisions[-1].findings[-1].reason == "anomaly_score"
    assert decisions[-1].findings[-1].status == "warning"
    assert summary.generated_tokens == 160
    assert summary.trigger_reason == "anomaly_score"


def test_continuation_extends_same_monitor_and_preserves_eos_state():
    vocab = [Event("pitch", 60), Event("shift", 1), Event("EOS", 0)]
    runtime = MonitoredGeneration(
        [torch.tensor([0]), torch.tensor([1])],
        eos_id=2,
        vocab=vocab,
        anomaly_detection=True,
    )

    assert [item.token for item in runtime] == [0, 1]
    runtime.extend([torch.tensor([0]), torch.tensor([2])])

    assert [item.token for item in runtime] == [0]
    assert runtime.ended
    assert runtime.finalize().generated_tokens == 3
