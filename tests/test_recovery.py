"""Recovery seed, validation, and candidate-selection tests."""

import pytest
from muscriptor.recovery import (
    derive_recovery_seed,
    evaluate_candidate,
    select_candidate,
)
from muscriptor.tokenizer.mt3 import MT3Tokenizer


@pytest.fixture(scope="module")
def tokenizer() -> MT3Tokenizer:
    return MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)


def _index(tokenizer: MT3Tokenizer, event_type: str, value: int) -> int:
    return tokenizer._token_index[(event_type, value)]


def test_seed_is_stable_and_changes_by_chunk_or_attempt():
    seed = derive_recovery_seed(0, 17, 0)

    assert seed == derive_recovery_seed(0, 17, 0)
    assert 0 <= seed < 2**63
    assert seed != derive_recovery_seed(0, 18, 0)
    assert seed != derive_recovery_seed(0, 17, 1)


def test_candidate_requires_eos_and_valid_tie_prologue(tokenizer):
    tie = _index(tokenizer, "tie", 0)
    pitch = _index(tokenizer, "pitch", 60)
    program = _index(tokenizer, "program", 0)

    valid = evaluate_candidate(
        "tie_only", [tie, program, pitch], 1, True, tokenizer._vocab
    )
    missing_eos = evaluate_candidate(
        "tie_only", [tie, program, pitch], 1, False, tokenizer._vocab
    )
    malformed = evaluate_candidate("tie_only", [pitch, tie], 0, True, tokenizer._vocab)

    assert valid.structural_valid
    assert missing_eos.invalid_reason == "missing_eos"
    assert malformed.invalid_reason == "pitch_without_program_in_tie"


def test_selection_uses_only_valid_candidate(tokenizer):
    tie = _index(tokenizer, "tie", 0)
    valid = evaluate_candidate("tie_only", [tie], 1, True, tokenizer._vocab)
    invalid = evaluate_candidate("overlap_replay", [tie], 1, False, tokenizer._vocab)

    assert select_candidate((invalid, valid)) == (
        "tie_only",
        "only_valid_candidate",
    )


def test_selection_uses_lower_generated_suffix_gzip(tokenizer):
    tie = _index(tokenizer, "tie", 0)
    program = _index(tokenizer, "program", 0)
    pitches = [_index(tokenizer, "pitch", pitch) for pitch in range(60, 68)]
    repetitive = evaluate_candidate(
        "overlap_replay",
        [tie, program] + [pitches[0]] * 32,
        1,
        True,
        tokenizer._vocab,
    )
    varied = evaluate_candidate(
        "tie_only",
        [tie, program] + pitches * 4,
        1,
        True,
        tokenizer._vocab,
    )

    selected, reason = select_candidate((repetitive, varied))

    assert repetitive.gzip_ratio > varied.gzip_ratio
    assert selected == "tie_only"
    assert reason == "lowest_semantic_gzip_ratio"


def test_selection_rejects_all_invalid(tokenizer):
    tie = _index(tokenizer, "tie", 0)
    invalid = evaluate_candidate("tie_only", [tie], 1, False, tokenizer._vocab)

    with pytest.raises(RuntimeError, match="no structurally valid"):
        select_candidate((invalid,))
