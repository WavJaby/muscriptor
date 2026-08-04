"""Focused policy tests for the rolling generation anomaly monitor."""

import pytest
from muscriptor.generation_anomaly import (
    AnomalyMonitorConfig,
    GenerationAnomalyMonitor,
    repeated_ngram_rate,
    semantic_gzip_ratio,
    semantic_symbol,
    severity,
)
from muscriptor.tokenizer.notes import Event


def _event(type_: str, value: int = 0) -> Event:
    return Event(type_, value)


def _observe_repeated_with_shifts(monitor, count, *, start=0):
    decisions = []
    for index in range(start, start + count):
        # A shift every eight tokens prevents the independent 80-token hard trigger.
        event = _event("shift", 1) if index % 8 == 0 else _event("pitch", 60)
        decisions.append(monitor.observe(event))
    return decisions


def test_off_mode_does_no_metric_work():
    monitor = GenerationAnomalyMonitor("off")
    for _ in range(200):
        decision = monitor.observe(_event("pitch", 60))
        assert decision.action == "continue"
        assert decision.metrics is None
    summary = monitor.finalize(emitted_eos=False)
    assert summary.generated_tokens == 0
    assert summary.last_metrics is None
    assert not summary.requested_recovery


def test_warmup_and_poll_boundaries_are_127_128_159_160():
    monitor = GenerationAnomalyMonitor("diagnostics")
    decisions = _observe_repeated_with_shifts(monitor, 160)
    assert decisions[126].action == "continue"
    assert decisions[127].action == "diagnostic_only"
    assert decisions[127].metrics.generated_tokens == 128
    assert decisions[158].action == "continue"
    assert decisions[159].action == "diagnostic_only"
    assert decisions[159].metrics.generated_tokens == 160


def test_two_high_polls_request_recovery():
    config = AnomalyMonitorConfig(trigger_score=3.0)
    monitor = GenerationAnomalyMonitor(
        "recovery", config, allow_periodic_recovery=False
    )
    decisions = _observe_repeated_with_shifts(monitor, 160)
    assert decisions[127].metrics.score >= 3.0
    assert decisions[127].action == "diagnostic_only"
    assert decisions[159].action == "request_recovery"
    assert decisions[159].trigger_reason == "anomaly_score"


def test_low_poll_resets_two_hit_streak():
    config = AnomalyMonitorConfig(
        warmup_tokens=8,
        window_tokens=8,
        poll_tokens=8,
        trigger_score=2.0,
    )
    monitor = GenerationAnomalyMonitor("recovery", config)

    first = [monitor.observe(_event("pitch", 60)) for _ in range(7)]
    first.append(monitor.observe(_event("shift", 1)))
    assert first[-1].metrics.score >= 2.0
    assert first[-1].action == "diagnostic_only"

    # Eight distinct semantic symbols clear repetition/uniqueness severity.
    low = [monitor.observe(_event("program", index + 1)) for index in range(8)]
    assert low[-1].metrics.score == 0.0

    high = [monitor.observe(_event("pitch", 60)) for _ in range(7)]
    high.append(monitor.observe(_event("shift", 1)))
    assert high[-1].action == "diagnostic_only"


def test_diagnostics_mode_never_requests_recovery():
    monitor = GenerationAnomalyMonitor("diagnostics")
    decisions = [monitor.observe(_event("pitch", 60)) for _ in range(80)]
    assert decisions[-1].action == "diagnostic_only"
    assert decisions[-1].trigger_reason == "repetition_and_time_stall"
    summary = monitor.finalize(False)
    assert not summary.requested_recovery
    assert summary.trigger_reason == "repetition_and_time_stall"


def test_periodic_mode_collapse_requests_recovery_at_first_full_window():
    monitor = GenerationAnomalyMonitor("recovery")
    cycle = (
        _event("shift", 1),
        _event("program", 0),
        _event("velocity", 1),
        _event("pitch", 60),
    )

    decisions = [monitor.observe(cycle[index % len(cycle)]) for index in range(128)]

    assert decisions[-1].action == "request_recovery"
    assert decisions[-1].trigger_reason == "periodic_mode_collapse"
    assert decisions[-1].metrics.repeated_8gram_rate == 1.0
    assert decisions[-1].metrics.repeated_16gram_rate == 1.0


def test_drums_profile_does_not_recover_periodic_rhythm_without_stall():
    monitor = GenerationAnomalyMonitor("recovery", allow_periodic_recovery=False)
    cycle = (_event("shift", 1), _event("drum", 38))

    decisions = [monitor.observe(cycle[index % len(cycle)]) for index in range(160)]

    assert all(decision.action != "request_recovery" for decision in decisions)


def test_bass_profile_can_carry_one_periodic_window_across_chunks():
    first = GenerationAnomalyMonitor("recovery", periodic_trigger_windows=2)
    cycle = (_event("shift", 1), _event("pitch", 40))
    first_decisions = [first.observe(cycle[index % len(cycle)]) for index in range(128)]
    first_summary = first.finalize(True)

    second = GenerationAnomalyMonitor(
        "recovery",
        periodic_trigger_windows=2,
        initial_periodic_windows=first_summary.periodic_window_streak,
    )
    second_decisions = [
        second.observe(cycle[index % len(cycle)]) for index in range(128)
    ]

    assert first_decisions[-1].action == "diagnostic_only"
    assert first_summary.periodic_window_streak == 1
    assert second_decisions[-1].action == "request_recovery"
    assert second_decisions[-1].trigger_reason == "periodic_mode_collapse"


def test_first_hard_trigger_is_not_overwritten_by_later_soft_trigger():
    monitor = GenerationAnomalyMonitor("diagnostics")
    for _ in range(160):
        monitor.observe(_event("pitch", 60))
    summary = monitor.finalize(False)
    assert summary.trigger_reason == "repetition_and_time_stall"


def test_eighty_tokens_without_shift_is_an_immediate_hard_trigger():
    monitor = GenerationAnomalyMonitor("recovery")
    decisions = [monitor.observe(_event("program", index)) for index in range(80)]
    assert all(decision.action == "continue" for decision in decisions[:79])
    assert decisions[79].action == "request_recovery"
    assert decisions[79].trigger_reason == "musical_time_stall"
    assert decisions[79].metrics.tokens_since_shift == 80


def test_shift_resets_stall_counter():
    monitor = GenerationAnomalyMonitor("recovery")
    for _ in range(79):
        monitor.observe(_event("program", 1))
    decision = monitor.observe(_event("shift", 1))
    assert decision.action == "continue"
    for _ in range(79):
        decision = monitor.observe(_event("program", 1))
    assert decision.action != "request_recovery"
    assert monitor._tokens_since_shift == 79


def test_rolling_window_evicts_the_oldest_symbol_at_129():
    monitor = GenerationAnomalyMonitor("diagnostics")
    monitor.observe(_event("program", 99))
    for index in range(127):
        monitor.observe(_event("shift", index + 1))
    assert list(monitor._symbols)[0] == "r99"
    monitor.observe(_event("drum", 38))
    assert len(monitor._symbols) == 128
    assert "r99" not in monitor._symbols
    assert list(monitor._symbols)[-1] == "d38"


def test_repeated_ngram_rate_counts_overlapping_occurrences():
    assert repeated_ngram_rate(["a", "a", "a", "a"], 2) == 1.0
    assert repeated_ngram_rate(["a", "b", "c"], 4) == 0.0
    with pytest.raises(ValueError, match="positive"):
        repeated_ngram_rate(["a"], 0)


def test_semantic_symbols_and_gzip_are_stable():
    assert semantic_symbol(_event("shift", 99)) == "s"
    assert semantic_symbol(_event("velocity", 1)) == "v1"
    assert semantic_symbol(_event("program", 5)) == "r5"
    assert semantic_symbol(_event("pitch", 60)) == "p60"
    assert semantic_symbol(_event("drum", 38)) == "d38"
    assert semantic_gzip_ratio([]) == 0.0
    repeated = ["p60", "v1"] * 100
    varied = [f"p{index}" for index in range(100)]
    assert semantic_gzip_ratio(repeated) > semantic_gzip_ratio(varied)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.349, 0.0), (0.35, 0.5), (0.549, 0.5), (0.55, 1.0)],
)
def test_higher_is_worse_severity_boundaries(value, expected):
    assert severity(value, 0.35, 0.55, higher_is_worse=True) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.451, 0.0), (0.45, 0.5), (0.301, 0.5), (0.30, 1.0)],
)
def test_lower_is_worse_severity_boundaries(value, expected):
    assert severity(value, 0.45, 0.30, higher_is_worse=False) == expected


def test_finalize_preserves_recovery_state_and_last_metrics():
    monitor = GenerationAnomalyMonitor("recovery")
    for _ in range(80):
        decision = monitor.observe(_event("pitch", 60))
    summary = monitor.finalize(emitted_eos=False)
    assert summary.mode == "recovery"
    assert summary.generated_tokens == 80
    assert not summary.emitted_eos
    assert summary.requested_recovery
    assert summary.trigger_reason == decision.trigger_reason
    assert summary.last_metrics == decision.metrics


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup_tokens": 0},
        {"window_tokens": 0},
        {"poll_tokens": 0},
        {"consecutive_trigger_windows": 0},
    ],
)
def test_invalid_monitor_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        AnomalyMonitorConfig(**kwargs)


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown anomaly mode"):
        GenerationAnomalyMonitor("invalid")
