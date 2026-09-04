"""Recovery seed, safety validation, and verify-only selection tests."""

from dataclasses import replace

import pytest
from muscriptor.chunk_quality import (
    locate_restart_chain_collapse,
    measure_chunk_quality,
)
from muscriptor.generation_guard import GuardFinding
from muscriptor.generation_position import GenerationPosition
from muscriptor.overlap import OverlapMatch
from muscriptor.recovery import (
    PRIMARY_REPLAY_MIN_VERIFY_SCORE,
    build_overlap_probe_stream,
    candidate_safe_frontier,
    derive_recovery_seed,
    evaluate_candidate,
    recovery_candidate_order,
    select_checkpoint_candidate,
)
from muscriptor.tokenizer.mt3 import MT3Tokenizer
from muscriptor.tokenizer.notes import NoteEvent

from tests.encode_helpers import encode_note_events


@pytest.fixture(scope="module")
def tokenizer() -> MT3Tokenizer:
    return MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)


def _index(tokenizer: MT3Tokenizer, event_type: str, value: int) -> int:
    return tokenizer._token_index[(event_type, value)]


def _match(
    f1: float,
    *,
    score: float | None = None,
    evidence: int = 4,
    informative: bool = True,
) -> OverlapMatch:
    return OverlapMatch(
        reference_events=1,
        candidate_events=1,
        matched_events=int(f1 == 1.0),
        precision=f1,
        recall=f1,
        f1=f1,
        informative=informative,
        score=f1 if score is None else score,
        comparable_evidence=evidence,
        reliability="medium" if evidence >= 4 else "low",
    )


def test_overlap_probe_marks_checkpoint_time_regression(tokenizer):
    tokens = [
        _index(tokenizer, "program", 0),
        _index(tokenizer, "tie", 0),
        _index(tokenizer, "shift", 100),
        _index(tokenizer, "pitch", 29),
        _index(tokenizer, "shift", 200),
        _index(tokenizer, "shift", 138),
        _index(tokenizer, "pitch", 89),
    ]

    stream = build_overlap_probe_stream(
        "shifted_replay",
        tokens,
        tokenizer._vocab,
        origin=146.21,
        frame_rate=100,
        window_start=147.21,
        window_end=148.21,
        prompt_tokens=2,
        checkpoint_tokens=5,
    )

    assert stream.time_regressions == 1
    regression = next(item for item in stream.captured_tokens if item.time_regression)
    assert regression.value == 138
    assert regression.absolute_time == pytest.approx(147.59)
    assert regression.phase == "continuation"
    pitch = next(
        item
        for item in stream.captured_tokens
        if item.event_type == "pitch" and item.value == 89
    )
    assert pitch.absolute_time == pytest.approx(147.59)
    assert pitch.phase == "continuation"


def _candidate(
    tokenizer: MT3Tokenizer,
    name: str,
    f1: float,
    *,
    emitted_eos: bool = True,
    malformed: bool = False,
):
    tie = _index(tokenizer, "tie", 0)
    program = _index(tokenizer, "program", 0)
    pitch = _index(tokenizer, "pitch", 60)
    tokens = [pitch, tie] if malformed else [tie, program, pitch]
    return evaluate_candidate(
        name,
        tokens,
        1,
        emitted_eos,
        tokenizer._vocab,
        verification_match=_match(f1),
    )


def test_seed_is_stable_and_changes_by_chunk_or_attempt():
    seed = derive_recovery_seed(0, 17, 0)

    assert seed == derive_recovery_seed(0, 17, 0)
    assert 0 <= seed < 2**63
    assert seed != derive_recovery_seed(0, 18, 0)
    assert seed != derive_recovery_seed(0, 17, 1)


def test_candidate_keeps_eos_and_grammar_as_safety_gates(tokenizer):
    valid = _candidate(tokenizer, "new_seed", 0.2)
    missing_eos = _candidate(tokenizer, "shifted_replay", 1.0, emitted_eos=False)
    malformed = _candidate(tokenizer, "primary", 1.0, malformed=True)

    assert valid.structural_valid
    assert valid.verification_match.f1 == 0.2
    assert missing_eos.invalid_reason == "missing_eos"
    assert malformed.invalid_reason == "pitch_without_program_in_tie"


def test_live_anomaly_abort_overrides_missing_eos_reason(tokenizer):
    tie = _index(tokenizer, "tie", 0)
    candidate = evaluate_candidate(
        "new_seed",
        [tie],
        0,
        False,
        tokenizer._vocab,
        verification_match=_match(0.5),
        forced_invalid_reason="repetition_and_time_stall",
    )

    assert not candidate.structural_valid
    assert candidate.invalid_reason == "repetition_and_time_stall"


def test_candidate_diagnostics_preserve_typed_guard_positions(tokenizer):
    tie = _index(tokenizer, "tie", 0)
    finding = GuardFinding(
        "rolling_anomaly",
        "critical",
        "musical_time_stall",
        observed_at=GenerationPosition(80, 125),
        suspected_start=GenerationPosition(1, 125),
        last_safe_frontier=GenerationPosition(0, 125),
    )

    candidate = evaluate_candidate(
        "new_seed",
        [tie],
        0,
        False,
        tokenizer._vocab,
        verification_match=_match(0.5),
        forced_invalid_reason=finding.reason,
        guard_findings=(finding,),
    )

    assert candidate.guard_findings == (finding,)
    assert candidate_safe_frontier(candidate) == GenerationPosition(0, 125)


def test_candidate_without_complete_failure_frontiers_cannot_salvage(tokenizer):
    tie = _index(tokenizer, "tie", 0)
    findings = (
        GuardFinding(
            "rolling_anomaly",
            "critical",
            "periodic_mode_collapse",
            observed_at=GenerationPosition(80, 200),
            suspected_start=GenerationPosition(20, 100),
            last_safe_frontier=GenerationPosition(19, 90),
        ),
        GuardFinding(
            "hard_pitch_envelope",
            "critical",
            "pitch_outside_hard_envelope",
        ),
    )
    candidate = evaluate_candidate(
        "new_seed",
        [tie],
        0,
        False,
        tokenizer._vocab,
        verification_match=_match(0.5),
        forced_invalid_reason="periodic_mode_collapse",
        guard_findings=findings,
    )

    assert candidate_safe_frontier(candidate) is None


def test_candidate_diagnostics_drop_anomaly_and_gzip_selection_fields(tokenizer):
    candidate = _candidate(tokenizer, "primary", 0.5)

    assert not hasattr(candidate, "anomaly_valid")
    assert not hasattr(candidate, "anomaly_reason")
    assert not hasattr(candidate, "gzip_ratio")


def test_clean_secondary_keeps_priority_over_higher_primary_replay(tokenizer):
    primary = _candidate(tokenizer, "primary", 1.0)
    secondary = _candidate(tokenizer, "secondary_model", 0.70)
    replay = _candidate(tokenizer, "shifted_replay", 0.71)

    assert [candidate.name for candidate in recovery_candidate_order(
        primary, replay, secondary
    )] == ["secondary_model", "shifted_replay", "primary"]


def test_primary_replay_at_floor_does_not_block_lower_secondary(tokenizer):
    primary = _candidate(tokenizer, "primary", 1.0)
    replay = _candidate(
        tokenizer,
        "shifted_replay",
        PRIMARY_REPLAY_MIN_VERIFY_SCORE,
    )
    secondary = _candidate(tokenizer, "secondary_model", 0.10)

    assert recovery_candidate_order(primary, replay, secondary) == (
        secondary,
        primary,
    )


def test_secondary_has_no_absolute_score_floor(tokenizer):
    primary = _candidate(tokenizer, "primary", 1.0)
    replay = _candidate(tokenizer, "shifted_replay", 0.20)
    secondary = _candidate(tokenizer, "secondary_model", 0.01)

    assert recovery_candidate_order(primary, replay, secondary) == (
        secondary,
        primary,
    )


def test_higher_secondary_is_preferred_with_primary_replay_fallback(tokenizer):
    primary = _candidate(tokenizer, "primary", 1.0)
    replay = _candidate(tokenizer, "shifted_replay", 0.80)
    secondary = _candidate(tokenizer, "secondary_model", 0.90)

    assert recovery_candidate_order(primary, replay, secondary) == (
        secondary,
        replay,
        primary,
    )


def test_anomalous_secondary_does_not_veto_safe_primary_replay(tokenizer):
    primary = _candidate(tokenizer, "primary", 1.0)
    replay = _candidate(tokenizer, "shifted_replay", 0.80)
    secondary = _candidate(
        tokenizer,
        "secondary_model",
        0.90,
        emitted_eos=False,
    )

    assert recovery_candidate_order(primary, replay, secondary) == (
        replay,
        primary,
    )


def test_collapsed_secondary_cannot_seed_continuity(tokenizer):
    primary = _candidate(tokenizer, "primary", 1.0)
    replay = _candidate(tokenizer, "shifted_replay", 0.80)
    secondary = replace(
        _candidate(tokenizer, "secondary_model", 0.90),
        reference_eligible=False,
        reference_ineligible_reason="adjacent_same_pitch_restart_collapse",
    )

    assert recovery_candidate_order(primary, replay, secondary) == (
        replay,
        primary,
    )


def test_selection_rejects_primary_below_floor_and_invalid_secondary(tokenizer):
    primary = _candidate(tokenizer, "primary", 1.0, emitted_eos=False)
    replay = _candidate(tokenizer, "shifted_replay", 0.65)
    secondary = _candidate(
        tokenizer,
        "secondary_model",
        1.0,
        malformed=True,
    )

    assert recovery_candidate_order(primary, replay, secondary) == ()


def test_checkpoint_selects_highest_recovery_only_when_it_beats_primary(tokenizer):
    primary = _candidate(tokenizer, "primary", 0.80)
    shifted = _candidate(tokenizer, "shifted_replay", 0.81)
    secondary = _candidate(tokenizer, "secondary_model", 0.90)

    assert select_checkpoint_candidate(
        primary,
        (shifted, secondary),
    ) is secondary


def test_checkpoint_keeps_primary_when_recovery_does_not_beat_it(tokenizer):
    primary = _candidate(tokenizer, "primary", 0.80)
    shifted = _candidate(tokenizer, "shifted_replay", 0.79)
    secondary = _candidate(tokenizer, "secondary_model", 0.20)

    assert select_checkpoint_candidate(
        primary,
        (shifted, secondary),
    ) is primary


def test_checkpoint_never_reselects_invalid_primary(tokenizer):
    primary = _candidate(
        tokenizer,
        "primary",
        1.0,
        emitted_eos=False,
    )
    invalid_recovery = _candidate(
        tokenizer,
        "secondary_model",
        1.0,
        malformed=True,
    )

    assert select_checkpoint_candidate(primary, (invalid_recovery,)) is None


def test_invalid_primary_cannot_set_recovery_score_floor(tokenizer):
    primary = _candidate(
        tokenizer,
        "primary",
        1.0,
        emitted_eos=False,
    )
    recovery = _candidate(tokenizer, "secondary_model", 0.20)

    assert select_checkpoint_candidate(primary, (recovery,)) is recovery


def _restart_chain_candidate(
    tokenizer,
    *,
    synchronized_pitches: tuple[int, ...],
    guard_reasons: tuple[str, ...] = (),
):
    events = [
        NoteEvent(False, 0, 0.1, 1, pitch) for pitch in synchronized_pitches
    ]
    for index in range(1, 9):
        time = 0.1 + index * 0.2
        events.extend(
            NoteEvent(False, 0, time, velocity, pitch)
            for velocity in (0, 1)
            for pitch in synchronized_pitches
        )
    events.extend(
        NoteEvent(False, 0, 2.0, 0, pitch) for pitch in synchronized_pitches
    )
    tokens = encode_note_events(events, 1001)
    model = type("Model", (), {"_tokenizer": tokenizer})()
    metrics = measure_chunk_quality(
        model._tokenizer,
        tokens,
        0.0,
        0.0,
        4.0,
        generated_tokens=len(tokens),
    )
    collapse = locate_restart_chain_collapse(
        model._tokenizer,
        tokens,
        0.0,
        0.0,
        4.0,
    )
    return evaluate_candidate(
        "secondary_model",
        tokens,
        0,
        True,
        tokenizer._vocab,
        verification_match=_match(0.1),
        chunk_quality=metrics,
        chunk_guard_reasons=(
            *guard_reasons,
            *(
                ("adjacent_same_pitch_restart_collapse",)
                if collapse is not None
                else ()
            ),
        ),
    )


def test_synchronized_adjacent_restart_chain_is_advisory_without_corroboration(
    tokenizer,
):
    candidate = _restart_chain_candidate(
        tokenizer,
        synchronized_pitches=(60, 64),
    )

    assert candidate.structural_valid
    assert candidate.reference_eligible
    assert candidate.reference_ineligible_reason is None
    assert candidate.chunk_quality.max_adjacent_same_pitch_restart_chain == 9
    assert candidate.chunk_quality.max_synchronized_restarts == 2


def test_restart_chain_locator_returns_one_coherent_episode(tokenizer):
    events = [
        NoteEvent(False, 0, 0.1, 1, pitch) for pitch in (60, 64)
    ]
    for index in range(1, 7):
        time = 0.1 + index * 0.2
        events.extend(
            NoteEvent(False, 0, time, velocity, pitch)
            for velocity in (0, 1)
            for pitch in (60, 64)
        )
    tokens = encode_note_events(events, 1001)
    model = type("Model", (), {"_tokenizer": tokenizer})()

    evidence = locate_restart_chain_collapse(
        model._tokenizer,
        tokens,
        0.0,
        0.0,
        4.0,
    )

    assert evidence is not None
    assert evidence.adjacent_restarts == 10
    assert evidence.maximum_chain == 6
    assert evidence.synchronized_restarts == 2
    assert evidence.observed_at.token_index > evidence.suspected_start.token_index
    assert evidence.last_safe_frontier is not None
    assert evidence.last_safe_frontier.shift_value == 10


def test_restart_chain_locator_does_not_combine_unrelated_maxima(tokenizer):
    events = [NoteEvent(False, 0, 0.1, 1, 60)]
    for index in range(1, 7):
        time = 0.1 + index * 0.2
        events.extend(
            (
                NoteEvent(False, 0, time, 0, 60),
                NoteEvent(False, 0, time, 1, 60),
            )
        )
    events.extend(
        NoteEvent(False, 0, 2.0, 1, pitch) for pitch in (64, 67)
    )
    events.extend(
        NoteEvent(False, 0, 2.2, velocity, pitch)
        for velocity in (0, 1)
        for pitch in (64, 67)
    )
    tokens = encode_note_events(events, 1001)
    model = type("Model", (), {"_tokenizer": tokenizer})()
    metrics = measure_chunk_quality(
        model._tokenizer,
        tokens,
        0.0,
        0.0,
        4.0,
        generated_tokens=len(tokens),
    )

    assert metrics.adjacent_same_pitch_restarts == 8
    assert metrics.max_adjacent_same_pitch_restart_chain == 7
    assert metrics.max_synchronized_restarts == 2
    assert locate_restart_chain_collapse(
        model._tokenizer,
        tokens,
        0.0,
        0.0,
        4.0,
    ) is None


def test_synchronized_restart_evidence_does_not_create_standalone_gate(tokenizer):
    candidate = _restart_chain_candidate(
        tokenizer,
        synchronized_pitches=(60, 64, 67),
    )

    assert candidate.reference_eligible


def test_single_pitch_repetition_is_not_intrinsic_collapse(tokenizer):
    candidate = _restart_chain_candidate(tokenizer, synchronized_pitches=(60,))

    assert candidate.structural_valid
    assert candidate.reference_eligible
