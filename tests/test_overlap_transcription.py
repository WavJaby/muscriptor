"""Focused tests for fixed overlap replay and diagnostics."""

from types import SimpleNamespace

import pytest
import torch
from muscriptor.events import ChunkBoundary, ProgressEvent, decode_model_tokens
from muscriptor.generation_anomaly import (
    DEFAULT_ANOMALY_CONFIG,
    AnomalyMonitorConfig,
    GenerationAnomalyEvent,
)
from muscriptor.overlap import (
    DEFAULT_OVERLAP_WINDOW,
    OverlapDiagnosticsEvent,
    OverlapWindow,
    match_note_events,
)
from muscriptor.recovery import RecoveryDiagnosticsEvent
from muscriptor.tokenizer.mt3 import MT3Tokenizer
from muscriptor.tokenizer.notes import NoteEvent, TieNoteEvent
from muscriptor.transcription_model import TranscriptionModel

from tests.encode_helpers import encode_index_map, encode_note_events, note_event2event

_MAX_SHIFT_STEPS = 1001
_INDEX = encode_index_map(_MAX_SHIFT_STEPS)
_EOS = _INDEX[("EOS", 0)]


@pytest.fixture(scope="module")
def tokenizer() -> MT3Tokenizer:
    return MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)


def _note(time: float, pitch: int, velocity: int = 1, program: int = 0) -> NoteEvent:
    return NoteEvent(False, program, time, velocity, pitch)


def _drum(time: float, pitch: int) -> NoteEvent:
    return NoteEvent(True, 128, time, 1, pitch)


def _rows(tokens: list[int]) -> list[list[int]]:
    return [[token] for token in tokens]


def _bare_model(tokenizer: MT3Tokenizer) -> TranscriptionModel:
    model = object.__new__(TranscriptionModel)
    model._tokenizer = tokenizer
    model._device = torch.device("cpu")
    return model


def _run_stream(
    scripts,
    tokenizer,
    *,
    seek_times,
    max_gen_len=64,
    anomaly_mode="off",
    anomaly_config=DEFAULT_ANOMALY_CONFIG,
):
    prompts: list[list[int] | None] = []

    def generate(prompt=None, **kwargs):
        prompts.append(None if prompt is None else prompt[0].tolist())
        if prompt is not None:
            for token in prompt[0].tolist():
                yield torch.tensor([token])
        for row in scripts[len(prompts) - 1]:
            yield torch.tensor(row)

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    stream = list(
        model._generate_token_stream(
            [object()] * len(seek_times),
            seek_times,
            batch_size=1,
            max_gen_len=max_gen_len,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=True,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_mode=anomaly_mode,
            anomaly_config=anomaly_config,
        )
    )
    return stream, prompts


def test_overlap_window_defaults_and_stride():
    assert OverlapWindow() == DEFAULT_OVERLAP_WINDOW
    assert DEFAULT_OVERLAP_WINDOW.overlap_seconds == 1.0
    assert DEFAULT_OVERLAP_WINDOW.replay_seconds == 0.6
    assert DEFAULT_OVERLAP_WINDOW.verification_seconds == 0.4
    assert DEFAULT_OVERLAP_WINDOW.stride_seconds == 4.0


def test_recovery_buffers_primary_and_emits_selected_candidate(tokenizer):
    tie = tokenizer._token_index[("tie", 0)]
    program = tokenizer._token_index[("program", 0)]
    pitch = tokenizer._token_index[("pitch", 60)]
    varied_pitches = [tokenizer._token_index[("pitch", p)] for p in range(60, 68)]
    primary = [tie] + [program, pitch] * 40 + [_EOS]
    overlap_candidate = [tie, program] + [pitch] * 32 + [_EOS]
    tie_candidate = [program] + varied_pitches * 4 + [_EOS]
    scripts = [primary, overlap_candidate, tie_candidate]
    calls = 0

    def generate(prompt=None, **kwargs):
        nonlocal calls
        script = scripts[calls]
        calls += 1
        if prompt is not None:
            yield from (torch.tensor([token]) for token in prompt[0].tolist())
        yield from (torch.tensor([token]) for token in script)

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    stream = list(
        model._generate_token_stream(
            [object()],
            [0.0],
            batch_size=1,
            max_gen_len=256,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=True,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_mode="recovery",
            anomaly_config=DEFAULT_ANOMALY_CONFIG,
            recovery_seed=7,
        )
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    emitted_tokens = [item for item in stream if isinstance(item, int)]

    assert calls == 3
    assert recovery.selected_candidate == "tie_only"
    assert recovery.trigger_reason == "repetition_and_time_stall"
    assert emitted_tokens == [tie] + tie_candidate[:-1]
    assert emitted_tokens != primary[:-1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "adaptive"},
        {"overlap_seconds": 5.0, "replay_seconds": 4.6},
        {"verification_seconds": -0.1, "replay_seconds": 1.1},
        {"verification_seconds": 1.0, "replay_seconds": 0.0},
        {"replay_seconds": 0.5},
    ],
)
def test_overlap_window_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        OverlapWindow(**kwargs)


def test_match_note_events_is_one_to_one_and_time_tolerant():
    reference = [_note(4.60, 60), _note(4.70, 62), _drum(4.75, 38)]
    candidate = [_note(4.64, 60), _note(4.64, 60), _note(4.80, 62), _drum(4.75, 38)]
    match = match_note_events(reference, candidate)
    assert (match.reference_events, match.candidate_events, match.matched_events) == (
        3,
        4,
        2,
    )
    assert match.precision == 0.5
    assert match.recall == pytest.approx(2 / 3)
    assert match.f1 == pytest.approx(4 / 7)
    assert match.informative


def test_match_note_events_empty_is_not_informative():
    match = match_note_events([], [])
    assert not match.informative
    assert match.precision is None and match.recall is None and match.f1 is None
    with pytest.raises(ValueError, match="non-negative"):
        match_note_events([], [], tolerance_seconds=-0.01)


def test_tokenizer_replay_matches_training_encoder_for_first_point_six_seconds(
    tokenizer,
):
    seek = 4.0
    replay = [_note(4.20, 62), _drum(4.40, 38), _note(4.59, 62, velocity=0)]
    ties = [(0, 60)]
    expected_events = note_event2event(
        list(replay),
        tie_note_events=[TieNoteEvent(program, pitch) for program, pitch in ties],
        start_time=seek,
    )
    expected = [_INDEX[(event.type, event.value)] for event in expected_events]
    assert tokenizer.overlap_prompt_token_ids(ties, replay, seek) == expected


def test_forcing_prompt_excludes_verification_boundary(tokenizer):
    model = _bare_model(tokenizer)
    previous = encode_note_events(
        [_note(4.59, 60), _note(4.60, 62), _note(4.99, 64)],
        _MAX_SHIFT_STEPS,
    )
    prompt = model._forcing_prompt_ids(
        [], previous, 0.0, 4.0, DEFAULT_OVERLAP_WINDOW, 2000, 1
    )
    expected = tokenizer.overlap_prompt_token_ids([], [_note(4.59, 60)], 4.0)
    assert prompt == expected


def test_verification_keeps_offset_for_note_carried_by_tie(tokenizer):
    model = _bare_model(tokenizer)
    tokens = encode_note_events(
        [_note(4.70, 60, velocity=0)],
        _MAX_SHIFT_STEPS,
        tie_note_events=[TieNoteEvent(0, 60)],
        start_time=4.0,
    )
    assert model._note_events_in_range(tokens, 4.0, 4.6, 5.0) == [
        _note(4.70, 60, velocity=0)
    ]


def test_transcribe_uses_four_second_seek_layout(tokenizer):
    captured = {}

    class Fake:
        _device = torch.device("cpu")
        _tokenizer = tokenizer
        _instrument_for_program = staticmethod(lambda program: program)
        _resolve_batch_size = TranscriptionModel._resolve_batch_size

        def _load_wav(self, audio, sample_rate):
            return torch.zeros(1, 12 * 16000)

        def _build_conditions(self, wav, instrument_group=None):
            return [object()]

        def _generate_token_stream(self, conditions, seek_times, *args, **kwargs):
            captured["seek_times"] = seek_times
            captured["conditions"] = len(conditions)
            return iter(())

    list(TranscriptionModel.transcribe(Fake(), "unused.wav"))
    assert captured == {"seek_times": [0.0, 4.0, 8.0], "conditions": 3}


def test_forcing_stream_replays_only_prefix_and_emits_diagnostics(tokenizer):
    previous_events = [
        _note(3.0, 55),
        _note(4.20, 60),
        _note(4.60, 62),
        _note(4.80, 64),
    ]
    chunk0 = encode_note_events(previous_events, _MAX_SHIFT_STEPS) + [_EOS]
    # Prompt is echoed first. This generated suffix supplies verification events.
    chunk1_suffix = [
        _INDEX[("shift", 60)],
        _INDEX[("program", 0)],
        _INDEX[("velocity", 1)],
        _INDEX[("pitch", 62)],
        _INDEX[("shift", 80)],
        _INDEX[("pitch", 65)],
        _EOS,
    ]
    stream, prompts = _run_stream(
        [_rows(chunk0), _rows(chunk1_suffix)], tokenizer, seek_times=[0.0, 4.0]
    )

    assert prompts[1] == tokenizer.overlap_prompt_token_ids(
        [(0, 55)], [_note(4.20, 60)], 4.0
    )
    diagnostic = next(
        item for item in stream if isinstance(item, OverlapDiagnosticsEvent)
    )
    assert diagnostic.chunk_index == 1
    assert diagnostic.match.reference_events == 2
    assert diagnostic.match.candidate_events == 2
    assert diagnostic.match.matched_events == 1

    # Diagnostics do not select or replace generation: both candidate events remain.
    assert _INDEX[("pitch", 65)] in stream


def test_anomaly_monitor_excludes_forced_overlap_prompt(tokenizer):
    chunk0 = encode_note_events([_note(4.20, 60)], _MAX_SHIFT_STEPS) + [_EOS]
    chunk1_suffix = [_INDEX[("shift", 70)], _INDEX[("pitch", 62)], _EOS]
    stream, prompts = _run_stream(
        [_rows(chunk0), _rows(chunk1_suffix)],
        tokenizer,
        seek_times=[0.0, 4.0],
        anomaly_mode="diagnostics",
        anomaly_config=AnomalyMonitorConfig(
            warmup_tokens=1, window_tokens=8, poll_tokens=1
        ),
    )
    anomaly = [item for item in stream if isinstance(item, GenerationAnomalyEvent)]
    assert len(anomaly) == 2
    assert prompts[1]
    assert anomaly[1].summary.generated_tokens == 2
    assert anomaly[1].summary.last_metrics.generated_tokens == 2


def test_canonical_ownership_assigns_boundary_event_to_next_chunk(tokenizer):
    chunk0 = encode_note_events([_note(4.0, 60)], _MAX_SHIFT_STEPS) + [_EOS]
    replay = tokenizer.overlap_prompt_token_ids([], [_note(4.0, 60)], 4.0)
    stream = [
        ChunkBoundary(0.0, 4.0),
        *chunk0[:-1],
        ChunkBoundary(4.0, None),
        *replay,
    ]
    events = [
        event
        for event in decode_model_tokens(
            iter(stream), tokenizer._vocab, lambda program: str(program)
        )
        if not isinstance(event, ProgressEvent)
    ]
    starts = [event for event in events if hasattr(event, "start_time")]
    assert len(starts) == 1
    assert starts[0].start_time == 4.0


def test_prompt_length_falls_back_to_tie_then_no_forcing(tokenizer, caplog):
    model = _bare_model(tokenizer)
    previous = encode_note_events(
        [_note(4.0 + index / 100, 40 + index) for index in range(12)],
        _MAX_SHIFT_STEPS,
    )
    tie_only = tokenizer.tie_section_token_ids([])
    assert (
        model._forcing_prompt_ids([], previous, 0.0, 4.0, DEFAULT_OVERLAP_WINDOW, 6, 1)
        == tie_only
    )

    many_open = [(program, 60) for program in range(20)]
    assert (
        model._forcing_prompt_ids(
            many_open, [], 0.0, 4.0, DEFAULT_OVERLAP_WINDOW, 10, 1
        )
        == []
    )
    assert "using tie-only forcing" in caplog.text
    assert "generating without forcing" in caplog.text
