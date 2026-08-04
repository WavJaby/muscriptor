"""Recovery seed, safety validation, and verify-only selection tests."""

import pytest
from muscriptor.overlap import OverlapMatch
from muscriptor.recovery import (
    VERIFY_RECOVERY_THRESHOLD,
    derive_recovery_seed,
    evaluate_candidate,
    select_candidate,
    verification_requests_recovery,
)
from muscriptor.tokenizer.mt3 import MT3Tokenizer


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


def test_verify_trigger_is_strictly_below_point_eight():
    assert VERIFY_RECOVERY_THRESHOLD == 0.80
    assert verification_requests_recovery(_match(0.7999))
    assert not verification_requests_recovery(_match(0.80))
    assert not verification_requests_recovery(_match(0.90))


def test_verify_trigger_requires_four_comparable_evidence_items():
    assert not verification_requests_recovery(_match(0.1, evidence=3))
    assert verification_requests_recovery(_match(0.1, evidence=4))


def test_verify_trigger_uses_continuous_score_not_legacy_f1():
    assert verification_requests_recovery(_match(0.9, score=0.1))
    assert not verification_requests_recovery(_match(0.1, score=0.9))


def test_empty_verification_does_not_request_recovery():
    empty = OverlapMatch(0, 0, 0, None, None, None, False)

    assert not verification_requests_recovery(empty)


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


def test_candidate_diagnostics_drop_anomaly_and_gzip_selection_fields(tokenizer):
    candidate = _candidate(tokenizer, "primary", 0.5)

    assert not hasattr(candidate, "anomaly_valid")
    assert not hasattr(candidate, "anomaly_reason")
    assert not hasattr(candidate, "gzip_ratio")


def test_selection_uses_only_valid_candidate(tokenizer):
    invalid = _candidate(tokenizer, "shifted_replay", 1.0, emitted_eos=False)
    valid = _candidate(tokenizer, "new_seed", 0.1)

    assert select_candidate((invalid, valid)) == (
        "new_seed",
        "only_valid_candidate",
    )


def test_selection_uses_highest_verification_score_not_legacy_f1(tokenizer):
    new_seed = _candidate(tokenizer, "new_seed", 0.7)
    primary = evaluate_candidate(
        "primary",
        [_index(tokenizer, "tie", 0)],
        1,
        True,
        tokenizer._vocab,
        verification_match=_match(0.9, score=0.2),
    )
    shifted = evaluate_candidate(
        "shifted_replay",
        [_index(tokenizer, "tie", 0)],
        1,
        True,
        tokenizer._vocab,
        verification_match=_match(0.4, score=0.9),
    )

    selected, reason = select_candidate((primary, shifted, new_seed))

    assert selected == "shifted_replay"
    assert reason == "highest_verification_score"


def test_invalid_perfect_match_cannot_beat_safe_candidate(tokenizer):
    invalid = _candidate(tokenizer, "shifted_replay", 1.0, malformed=True)
    safe = _candidate(tokenizer, "primary", 0.0)

    assert select_candidate((invalid, safe)) == (
        "primary",
        "only_valid_candidate",
    )


def test_selection_rejects_all_invalid(tokenizer):
    invalid = _candidate(tokenizer, "new_seed", 1.0, emitted_eos=False)

    with pytest.raises(RuntimeError, match="no valid EOS candidate"):
        select_candidate((invalid,))
