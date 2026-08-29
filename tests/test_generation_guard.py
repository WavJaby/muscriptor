from muscriptor.chunk_quality import (
    AdaptiveChunkQualityConfig,
    ChunkQualityMetrics,
    ChunkQualityReference,
    RestartChainCollapseEvidence,
)
from muscriptor.generation_anomaly import AnomalyMonitorConfig, MonitorSummary
from muscriptor.generation_guard import (
    DEFAULT_HARD_PITCH_ENVELOPE,
    ChunkQualityReady,
    GenerationGuard,
    GenerationGuardConfig,
    TokenBatchObserved,
    VerifyReady,
)
from muscriptor.generation_position import GenerationPosition
from muscriptor.tokenizer.notes import Event


def _trigger_config(role: str) -> GenerationGuardConfig:
    return GenerationGuardConfig(
        mode="recovery",
        role=role,
        anomaly=AnomalyMonitorConfig(
            warmup_tokens=2,
            window_tokens=2,
            poll_tokens=1,
            trigger_score=0.0,
            consecutive_trigger_windows=1,
        ),
        allow_periodic_recovery=False,
        chunk_quality=AdaptiveChunkQualityConfig(
            history_size=4,
            min_history=4,
            robust_z_threshold=4.0,
            min_outlier_features=2,
        ),
    )


def test_rolling_score_is_warning_only():
    guard = GenerationGuard(_trigger_config("primary"))

    decision = guard.dispatch(
        TokenBatchObserved((Event("pitch", 60), Event("pitch", 60)))
    )

    assert decision.action == "continue"
    assert decision.findings[-1].reason == "anomaly_score"
    assert decision.findings[-1].status == "warning"


def test_primary_hard_stall_interrupts_to_recovery():
    guard = GenerationGuard(_trigger_config("primary"))

    decision = guard.dispatch(
        TokenBatchObserved(tuple(Event("pitch", 60) for _ in range(80)))
    )

    assert decision.action == "interrupt_to_recovery"
    assert decision.findings[-1].status == "critical"


def test_hard_stall_positions_bound_suspect_window_after_shift():
    guard = GenerationGuard(_trigger_config("primary"))

    decision = guard.dispatch(
        TokenBatchObserved(
            (Event("shift", 125),)
            + tuple(Event("pitch", 60) for _ in range(80))
        )
    )

    finding = decision.findings[-1]
    assert finding.reason == "musical_time_stall"
    assert finding.observed_at is not None
    assert finding.observed_at.token_index == 80
    assert finding.observed_at.shift_value == 125
    assert finding.suspected_start is not None
    assert finding.suspected_start.token_index == 1
    assert finding.suspected_start.shift_value == 125
    assert finding.last_safe_frontier is not None
    assert finding.last_safe_frontier.token_index == 0
    assert finding.last_safe_frontier.shift_value == 125


def test_rolling_window_frontier_precedes_suspected_start():
    guard = GenerationGuard(_trigger_config("primary"))

    guard.dispatch(
        TokenBatchObserved(
            (
                Event("shift", 100),
                Event("pitch", 60),
                Event("shift", 150),
            )
        )
    )
    decision = guard.dispatch(
        TokenBatchObserved((Event("pitch", 61), Event("pitch", 62)))
    )

    finding = decision.findings[-1]
    assert finding.reason == "anomaly_score"
    assert finding.observed_at is not None
    assert finding.observed_at.token_index == 4
    assert finding.observed_at.shift_value == 150
    assert finding.suspected_start is not None
    assert finding.suspected_start.token_index == 3
    assert finding.last_safe_frontier is not None
    assert finding.last_safe_frontier.token_index == 2
    assert finding.last_safe_frontier.shift_value == 150


def test_fresh_hard_stall_rejects_terminally():
    guard = GenerationGuard(_trigger_config("fresh"))

    decision = guard.dispatch(
        TokenBatchObserved(tuple(Event("pitch", 60) for _ in range(80)))
    )

    assert decision.action == "reject_terminal"
    assert decision.findings[-1].status == "critical"


def _quality(**changes):
    values = {
        "duration_seconds": 4.0,
        "generated_tokens": 100,
        "canonical_tokens": 100,
        "token_inflation_ratio": 1.0,
        "generated_token_rate": 25.0,
        "tokens_per_event": 5.0,
        "note_on_count": 20,
        "note_off_count": 20,
        "drum_hit_count": 0,
        "event_rate": 5.0,
        "peak_polyphony": 1,
        "pitch_min": 48,
        "pitch_median": 60.0,
        "pitch_max": 72,
        "open_notes_start": 0,
        "open_notes_end": 0,
        "same_pitch_retriggers": 0,
        "retrigger_rate": 0.0,
        "max_sounded_duration_seconds": 1.0,
    }
    values.update(changes)
    return ChunkQualityMetrics(**values)


def _reference():
    return ChunkQualityReference(
        tuple(
            _quality(
                generated_tokens=80 + offset,
                generated_token_rate=(80 + offset) / 4,
                tokens_per_event=(80 + offset) / (20 + offset),
                note_on_count=20 + offset,
                note_off_count=20 + offset,
                event_rate=(20 + offset) / 4,
                peak_polyphony=2,
            )
            for offset in range(4)
        )
    )


def test_primary_adaptive_chunk_burst_requests_recovery():
    guard = GenerationGuard(_trigger_config("primary"))

    decision = guard.dispatch(
        ChunkQualityReady(
            _quality(
                generated_tokens=400,
                generated_token_rate=100.0,
                tokens_per_event=10.0,
                note_on_count=40,
                note_off_count=40,
                event_rate=10.0,
                peak_polyphony=18,
            ),
            _reference(),
        )
    )

    assert decision.action == "request_recovery"
    assert {finding.reason for finding in decision.findings} == {
        "adaptive_generated_token_rate_outlier",
        "adaptive_tokens_per_event_outlier",
        "adaptive_peak_polyphony_outlier",
    }


def test_recovery_adaptive_chunk_burst_remains_structurally_eligible():
    guard = GenerationGuard(_trigger_config("recovery"))

    decision = guard.dispatch(
        ChunkQualityReady(
            _quality(
                generated_tokens=400,
                generated_token_rate=100.0,
                tokens_per_event=10.0,
                event_rate=10.0,
                peak_polyphony=18,
            ),
            _reference(),
        )
    )

    assert decision.action == "accept_candidate"
    assert all(finding.status == "warning" for finding in decision.findings)


def test_completed_quality_rejects_rate_outlier_with_synchronized_restarts():
    config = _trigger_config("recovery")
    config = GenerationGuardConfig(
        **{
            **config.__dict__,
            "enforce_completed_quality": True,
        }
    )
    decision = GenerationGuard(config).dispatch(
        ChunkQualityReady(
            _quality(
                generated_tokens=400,
                generated_token_rate=100.0,
                note_on_count=80,
                note_off_count=80,
                event_rate=40.0,
                max_synchronized_restarts=6,
            ),
            _reference(),
        )
    )

    assert any(
        finding.reason == "adaptive_synchronized_restart_burst"
        for finding in decision.findings
    )


def test_checkpoint_policy_keeps_same_burst_advisory():
    decision = GenerationGuard(_trigger_config("recovery")).dispatch(
        ChunkQualityReady(
            _quality(
                generated_tokens=400,
                generated_token_rate=100.0,
                note_on_count=80,
                note_off_count=80,
                event_rate=40.0,
                max_synchronized_restarts=6,
            ),
            _reference(),
        )
    )

    assert all(
        finding.reason != "adaptive_synchronized_restart_burst"
        for finding in decision.findings
    )


def test_coherent_restart_episode_is_located_but_warning_only():
    evidence = RestartChainCollapseEvidence(
        observed_at=GenerationPosition(30, 140),
        suspected_start=GenerationPosition(10, 100),
        last_safe_frontier=GenerationPosition(9, 100),
        adjacent_restarts=10,
        maximum_chain=6,
        synchronized_restarts=2,
    )

    decision = GenerationGuard(_trigger_config("primary")).dispatch(
        ChunkQualityReady(
            _quality(),
            restart_chain_collapse=evidence,
        )
    )

    assert decision.action == "continue"
    finding = decision.findings[0]
    assert finding.reason == "adjacent_same_pitch_restart_collapse"
    assert finding.observed_at == evidence.observed_at
    assert finding.suspected_start == evidence.suspected_start
    assert finding.last_safe_frontier == evidence.last_safe_frontier


def test_primary_hard_pitch_envelope_requests_recovery_without_history():
    config = GenerationGuardConfig(
        mode="recovery",
        role="primary",
        hard_pitch_envelope=DEFAULT_HARD_PITCH_ENVELOPE,
    )

    decision = GenerationGuard(config).dispatch(
        ChunkQualityReady(_quality(pitch_min=3, pitch_max=124))
    )

    assert decision.action == "request_recovery"
    assert decision.findings[-1].reason == "pitch_outside_hard_envelope"


def test_recovery_hard_pitch_envelope_rejects_candidate():
    config = GenerationGuardConfig(
        mode="recovery",
        role="recovery",
        hard_pitch_envelope=DEFAULT_HARD_PITCH_ENVELOPE,
    )

    decision = GenerationGuard(config).dispatch(
        ChunkQualityReady(_quality(pitch_min=12, pitch_max=120))
    )

    assert decision.action == "reject_candidate"


def test_unbounded_source_does_not_apply_hard_pitch_envelope():
    config = GenerationGuardConfig(mode="recovery", role="recovery")

    decision = GenerationGuard(config).dispatch(
        ChunkQualityReady(_quality(pitch_min=3, pitch_max=124))
    )

    assert decision.action == "continue"


def test_clean_completed_chunk_continues():
    guard = GenerationGuard(_trigger_config("primary"))

    decision = guard.dispatch(ChunkQualityReady(_quality()))

    assert decision.action == "continue"


def test_chunk_end_keeps_rolling_score_advisory():
    guard = GenerationGuard(_trigger_config("primary"))
    summary = MonitorSummary(
        generated_tokens=160,
        emitted_eos=True,
        trigger_reason="anomaly_score",
        last_metrics=None,
        poll_metrics=(),
    )

    decision = guard.dispatch(
        ChunkQualityReady(_quality(), rolling_summary=summary)
    )

    assert decision.action == "continue"
    assert decision.findings[-1].reason == "rolling_anomaly_score"
    assert decision.findings[-1].status == "warning"


def test_verify_policy_requires_enough_evidence_and_low_score():
    guard = GenerationGuard(GenerationGuardConfig())

    sparse = guard.dispatch(VerifyReady(0.1, True, 3))
    low = guard.dispatch(VerifyReady(0.79, True, 4))
    good = guard.dispatch(VerifyReady(0.80, True, 4))

    assert sparse.action == "pause_for_verify"
    assert sparse.findings == ()
    assert low.findings[-1].reason == "low_overlap_verification"
    assert good.findings == ()
