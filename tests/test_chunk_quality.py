from dataclasses import replace

import pytest
from muscriptor.chunk_quality import (
    AdaptiveChunkQualityConfig,
    ChunkQualityHistory,
    ChunkQualityMetrics,
    adaptive_feature_outliers,
    measure_chunk_quality,
)
from muscriptor.tokenizer.mt3 import MT3Tokenizer
from muscriptor.tokenizer.notes import NoteEvent

from tests.encode_helpers import encode_note_events


@pytest.fixture(scope="module")
def tokenizer() -> MT3Tokenizer:
    return MT3Tokenizer(
        instrument_vocabulary="MT3_FULL_PLUS",
        max_shift_steps=1001,
    )


def _metrics(
    *,
    token_rate: float,
    event_rate: float,
    polyphony: int,
    retrigger_rate: float = 0.0,
) -> ChunkQualityMetrics:
    duration = 4.0
    return ChunkQualityMetrics(
        duration_seconds=duration,
        generated_tokens=round(token_rate * duration),
        canonical_tokens=round(token_rate * duration),
        token_inflation_ratio=1.0,
        generated_token_rate=token_rate,
        tokens_per_event=token_rate / event_rate,
        note_on_count=max(1, round(event_rate * duration)),
        note_off_count=max(1, round(event_rate * duration)),
        drum_hit_count=0,
        event_rate=event_rate,
        peak_polyphony=polyphony,
        pitch_min=40,
        pitch_median=60.0,
        pitch_max=80,
        open_notes_start=0,
        open_notes_end=0,
        same_pitch_retriggers=round(retrigger_rate * duration),
        retrigger_rate=retrigger_rate,
        max_sounded_duration_seconds=0.5,
    )


def test_chunk_metrics_are_scale_normalized_without_instrument_ranges(tokenizer):
    events = [
        NoteEvent(False, 0, 0.20, 1, pitch)
        for pitch in (*range(48, 58), 20, 110)
    ] + [
        NoteEvent(False, 0, 0.50, 0, pitch)
        for pitch in (*range(48, 58), 20, 110)
    ]
    tokens = encode_note_events(events, 1001)
    model = type("Model", (), {"_tokenizer": tokenizer})()

    metrics = measure_chunk_quality(
        model._tokenizer,
        tokens,
        0.0,
        0.0,
        4.0,
        generated_tokens=120,
    )

    assert metrics.generated_token_rate == 30.0
    assert metrics.canonical_tokens == len(tokens)
    assert metrics.token_inflation_ratio == pytest.approx(120 / len(tokens))
    assert metrics.tokens_per_event == 10.0
    assert metrics.event_rate == 3.0
    assert metrics.note_on_count == 12
    assert metrics.note_off_count == 12
    assert metrics.peak_polyphony == 12
    assert metrics.pitch_min == 20
    assert metrics.pitch_median == pytest.approx(52.5)
    assert metrics.pitch_max == 110
    assert metrics.open_notes_end == 0
    assert metrics.max_sounded_duration_seconds == pytest.approx(0.3)


def test_adaptive_outliers_require_history_and_multiple_features():
    config = AdaptiveChunkQualityConfig(
        history_size=8,
        min_history=4,
        robust_z_threshold=4.0,
        min_outlier_features=2,
    )
    history = ChunkQualityHistory(config.history_size)
    for offset in (-0.5, 0.0, 0.5, 1.0):
        history.accept(
            _metrics(
                token_rate=20.0 + offset,
                event_rate=8.0 + offset,
                polyphony=3,
            )
        )
    for token_rate in (30.0, 40.0, 50.0, 60.0):
        history.accept(
            _metrics(
                token_rate=token_rate,
                event_rate=0.5,
                polyphony=5,
            )
        )

    non_pathological_dense = _metrics(
        token_rate=100.0,
        event_rate=40.0,
        polyphony=3,
    )
    unreliable_sparse = _metrics(
        token_rate=100.0,
        event_rate=0.5,
        polyphony=18,
    )
    burst = _metrics(token_rate=100.0, event_rate=10.0, polyphony=18)

    assert adaptive_feature_outliers(
        non_pathological_dense, history.reference(), config
    ) == {}
    assert adaptive_feature_outliers(
        unreliable_sparse, history.reference(), config
    ) == {}
    assert set(adaptive_feature_outliers(burst, history.reference(), config)) == {
        "generated_token_rate",
        "tokens_per_event",
        "peak_polyphony",
    }


def test_rejected_candidate_cannot_mutate_accepted_history():
    history = ChunkQualityHistory(4)
    accepted = _metrics(token_rate=20.0, event_rate=8.0, polyphony=3)
    rejected = _metrics(token_rate=100.0, event_rate=10.0, polyphony=18)
    history.accept(accepted)
    snapshot = history.reference()

    _ = adaptive_feature_outliers(
        rejected,
        snapshot,
        AdaptiveChunkQualityConfig(history_size=4, min_history=1),
    )

    assert history.reference() == snapshot


def test_adaptive_pitch_excursion_uses_local_history() -> None:
    config = AdaptiveChunkQualityConfig(history_size=8, min_history=4)
    history = ChunkQualityHistory(config.history_size)
    for center in (59, 60, 61, 60):
        history.accept(
            replace(
                _metrics(token_rate=20.0, event_rate=8.0, polyphony=2),
                pitch_min=center - 8,
                pitch_median=float(center),
                pitch_max=center + 8,
            )
        )
    candidate = _metrics(token_rate=60.0, event_rate=10.0, polyphony=5)
    candidate = replace(
        candidate,
        pitch_min=58,
        pitch_median=104.0,
        pitch_max=112,
    )

    outliers = adaptive_feature_outliers(candidate, history.reference(), config)

    assert "pitch_median" in outliers
    assert "pitch_span" in outliers
    assert "generated_token_rate" in outliers
