"""Focused tests for fixed overlap replay and diagnostics."""

from types import SimpleNamespace

import pytest
import torch
from muscriptor.events import ChunkBoundary, ProgressEvent, decode_model_tokens
from muscriptor.generation_anomaly import GenerationAnomalyEvent
from muscriptor.overlap import (
    DEFAULT_OVERLAP_WINDOW,
    OverlapDiagnosticsEvent,
    OverlapWindow,
    match_note_events,
)
from muscriptor.recovery import RecoveryDiagnosticsEvent
from muscriptor.recovery_runtime import (
    SecondaryRecoveryRequest,
    SecondaryRecoveryResult,
    run_secondary_recovery_candidate,
)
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
    total_samples = round((max(seek_times) + 5.0) * 16000)
    stream = list(
        model._generate_token_stream(
            [object()] * len(seek_times),
            seek_times,
            torch.zeros(1, total_samples),
            None,
            batch_size=1,
            max_gen_len=max_gen_len,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=True,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_mode=anomaly_mode,
        )
    )
    return stream, prompts


def test_overlap_window_defaults_and_stride():
    assert OverlapWindow() == DEFAULT_OVERLAP_WINDOW
    assert DEFAULT_OVERLAP_WINDOW.replay_seconds == 0.6
    assert DEFAULT_OVERLAP_WINDOW.verification_seconds == 0.4
    assert DEFAULT_OVERLAP_WINDOW.overlap_seconds == 1.0
    assert DEFAULT_OVERLAP_WINDOW.stride_seconds == 4.0


def test_primary_stream_emits_rolling_anomaly_summary(tokenizer):
    pitch = _INDEX[("pitch", 60)]
    shift = _INDEX[("shift", 1)]
    generated = [shift if index % 8 == 0 else pitch for index in range(128)]
    stream, _ = _run_stream(
        [_rows(generated + [_EOS])],
        tokenizer,
        seek_times=[0.0],
        max_gen_len=160,
        anomaly_mode="diagnostics",
    )

    event = next(item for item in stream if isinstance(item, GenerationAnomalyEvent))
    assert event.summary.generated_tokens == 128
    assert event.summary.last_metrics is not None
    assert event.summary.last_metrics.window_tokens == 128


@pytest.mark.parametrize(
    ("events", "expected_verification"),
    [
        (
            [_drum(4.65, 36), _drum(4.70, 38), _drum(4.75, 42), _drum(4.80, 46)],
            0.4,
        ),
        (
            [_drum(4.52, 36), _drum(4.55, 38), _drum(4.65, 42), _drum(4.70, 46)],
            0.5,
        ),
        (
            [_drum(4.22, 36), _drum(4.25, 38), _drum(4.45, 42), _drum(4.65, 46)],
            0.8,
        ),
    ],
)
def test_dynamic_verify_expands_only_until_reference_evidence_is_sufficient(
    tokenizer,
    events,
    expected_verification,
):
    model = _bare_model(tokenizer)
    reference = encode_note_events(events, _MAX_SHIFT_STEPS)

    resolved = model._resolve_overlap_window(
        reference,
        0.0,
        4.0,
        DEFAULT_OVERLAP_WINDOW,
    )

    assert resolved.replay_seconds == pytest.approx(0.6)
    assert resolved.verification_seconds == pytest.approx(expected_verification)
    assert resolved.overlap_seconds == pytest.approx(0.6 + expected_verification)


def test_dynamic_verify_stops_at_point_eight_with_low_reference_evidence(tokenizer):
    model = _bare_model(tokenizer)
    reference = encode_note_events([_drum(4.70, 38)], _MAX_SHIFT_STEPS)

    resolved = model._resolve_overlap_window(
        reference,
        0.0,
        4.0,
        DEFAULT_OVERLAP_WINDOW,
    )
    evidence = model._match_verification(
        reference,
        0.0,
        reference,
        0.0,
        5.0 - resolved.verification_seconds,
        5.0,
    ).comparable_evidence

    assert resolved.replay_seconds == pytest.approx(0.6)
    assert resolved.verification_seconds == pytest.approx(0.8)
    assert resolved.overlap_seconds == pytest.approx(1.4)
    assert evidence == 1


def test_dynamic_verify_counts_open_state_at_start_and_end(tokenizer):
    model = _bare_model(tokenizer)
    reference = encode_note_events(
        [_note(3.00, 60), _note(3.10, 62)],
        _MAX_SHIFT_STEPS,
    )

    resolved = model._resolve_overlap_window(
        reference,
        0.0,
        4.0,
        DEFAULT_OVERLAP_WINDOW,
    )
    match = model._match_verification(
        reference,
        0.0,
        reference,
        0.0,
        4.6,
        5.0,
    )

    assert resolved == DEFAULT_OVERLAP_WINDOW
    assert match.reference_events == 0
    assert match.open_start_score == 1.0
    assert match.open_end_score == 1.0
    assert match.comparable_evidence == 4


def test_secondary_candidate_helper_returns_only_completed_plain_data(tokenizer):
    model = _bare_model(tokenizer)
    model._model_name = "medium"
    model._build_conditions = lambda chunk, instrument_group=None: [
        (chunk.device.type, instrument_group)
    ]
    prompt_ids = tuple(tokenizer.tie_section_token_ids([]))
    generated = _INDEX[("shift", 80)]
    calls = []

    def generate(prompt=None, **kwargs):
        calls.append(kwargs)
        yield from (torch.tensor([token]) for token in prompt[0].tolist())
        yield torch.tensor([generated])
        yield torch.tensor([_EOS])

    model._model = SimpleNamespace(generate=generate)
    request = SecondaryRecoveryRequest(
        audio_chunk=torch.zeros(1, 5 * 16000),
        prompt_ids=prompt_ids,
        instrument_group="drums",
        forbidden_token_ids=(12, 13),
        max_gen_len=256,
        temperature=1.0,
        cfg_coef=1.0,
        expected_eos_id=tokenizer.eos_id,
        expected_frame_rate=tokenizer.frame_rate,
        expected_vocab=tuple(tokenizer._vocab),
    )

    result = run_secondary_recovery_candidate(model, request)

    assert isinstance(result, SecondaryRecoveryResult)
    assert result.tokens == (*prompt_ids, generated)
    assert result.emitted_eos
    assert result.model_name == "medium"
    assert not hasattr(result, "model")
    assert calls[0]["conditions"] == [("cpu", "drums")]
    assert not calls[0]["use_sampling"]
    assert calls[0]["generator"] is None
    assert calls[0]["forbidden_tokens"].tolist() == [12, 13]


def test_recovery_buffers_primary_and_emits_selected_candidate(tokenizer):
    previous_events = [
        _note(3.20, 55),
        _note(3.30, 55, velocity=0),
        _note(4.20, 62),
        _note(4.30, 62, velocity=0),
        _drum(4.45, 36),
        _drum(4.50, 38),
        _drum(4.65, 42),
        _drum(4.70, 46),
    ]
    chunk0 = encode_note_events(previous_events, _MAX_SHIFT_STEPS) + [_EOS]
    primary_suffix = encode_note_events(
        [_drum(4.45, 51), _drum(4.50, 52), _drum(4.65, 53), _drum(4.70, 54)],
        _MAX_SHIFT_STEPS,
        start_time=3.8,
    )[1:] + [
        _INDEX[("shift", 100)],
        _INDEX[("pitch", 99)],
        _EOS,
    ]
    shifted_suffix = encode_note_events(
        [
            _drum(4.35, 50),
            _drum(4.45, 36),
            _drum(4.50, 38),
            _drum(4.65, 42),
            _drum(4.70, 46),
            _drum(5.20, 65),
        ],
        _MAX_SHIFT_STEPS,
        start_time=2.8,
    )[1:] + [_EOS]
    new_seed_suffix = encode_note_events(
        [_drum(4.45, 55), _drum(4.50, 56), _drum(4.65, 57), _drum(4.70, 58)],
        _MAX_SHIFT_STEPS,
        start_time=3.8,
    )[1:] + [
        _INDEX[("shift", 100)],
        _INDEX[("drum", 59)],
        _EOS,
    ]
    scripts = [chunk0, primary_suffix, shifted_suffix, [_EOS]]
    calls = []
    secondary_requests: list[SecondaryRecoveryRequest] = []

    def generate(prompt=None, **kwargs):
        index = len(calls)
        calls.append(
            {
                "prompt": None if prompt is None else prompt[0].tolist(),
                "condition": kwargs["conditions"][0],
                "use_sampling": kwargs["use_sampling"],
                "generator": kwargs.get("generator"),
                "pulled": [],
            }
        )
        if prompt is not None:
            yield from (torch.tensor([token]) for token in prompt[0].tolist())
        for token in scripts[index]:
            calls[index]["pulled"].append(token)
            yield torch.tensor([token])

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    shifted_chunks = []

    def build_conditions(chunk, instrument_group=None):
        shifted_chunks.append((chunk.clone(), instrument_group))
        return ["shifted-condition"]

    model._build_conditions = build_conditions
    original_conditions = ["chunk-0-condition", "chunk-1-condition"]
    wav = torch.arange(8 * 16000, dtype=torch.float32).unsqueeze(0)

    def run_secondary(request: SecondaryRecoveryRequest) -> SecondaryRecoveryResult:
        assert not isinstance(request, TranscriptionModel)
        assert not hasattr(request, "_model")
        secondary_requests.append(request)
        return SecondaryRecoveryResult(
            tokens=tuple(request.prompt_ids) + tuple(new_seed_suffix[:-1]),
            emitted_eos=True,
            model_name="medium",
        )

    stream = list(
        model._generate_token_stream(
            original_conditions,
            [0.0, 4.0],
            wav,
            None,
            batch_size=1,
            max_gen_len=256,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=True,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_mode="off",
            overlap_recovery=True,
            recovery_seed=7,
            secondary_recovery_runner=run_secondary,
        )
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )

    expected_normal_prompt = tokenizer.overlap_prompt_token_ids(
        [],
        [_note(4.20, 62), _note(4.30, 62, velocity=0)],
        3.8,
    )
    expected_shifted_prompt = tokenizer.overlap_prompt_token_ids(
        [],
        [
            _note(3.20, 55),
            _note(3.30, 55, velocity=0),
            _note(4.20, 62),
            _note(4.30, 62, velocity=0),
        ],
        2.8,
    )
    assert len(calls) == 4
    assert calls[1]["prompt"] == expected_normal_prompt
    assert calls[2]["prompt"] == expected_shifted_prompt
    assert calls[2]["condition"] == "shifted-condition"
    assert not calls[0]["use_sampling"] and not calls[1]["use_sampling"]
    assert calls[2]["use_sampling"]
    assert calls[2]["generator"].initial_seed() == recovery.derived_seed
    assert calls[1]["pulled"][-1] == _EOS
    assert _INDEX[("shift", 100)] in calls[1]["pulled"]
    assert _INDEX[("pitch", 99)] in calls[1]["pulled"]
    assert len(secondary_requests) == 1
    secondary_request = secondary_requests[0]
    assert list(secondary_request.prompt_ids) == expected_normal_prompt
    assert secondary_request.audio_chunk.device.type == "cpu"
    assert secondary_request.audio_chunk[0, 0] == pytest.approx(3.8 * 16000)

    assert len(shifted_chunks) == 3
    extended_wav, extended_group = shifted_chunks[0]
    shifted_wav, shifted_group = shifted_chunks[1]
    assert extended_group is None and shifted_group is None
    assert extended_wav.shape == shifted_wav.shape == (1, 5 * 16000)
    assert extended_wav[0, 0] == pytest.approx(3.8 * 16000)
    assert shifted_wav[0, 0] == pytest.approx(2.8 * 16000)
    assert shifted_chunks[2][0][0, 0] == pytest.approx(6.4 * 16000)

    assert recovery.trigger_reason == "low_overlap_verification"
    assert recovery.trigger_match.comparable_evidence >= 4
    assert recovery.selected_candidate == "shifted_replay"
    assert recovery.selection_reason == "highest_verification_score"
    assert [candidate.name for candidate in recovery.candidates] == [
        "shifted_replay",
        "secondary_model",
    ]
    assert [candidate.verification_match.f1 for candidate in recovery.candidates] == [
        1.0,
        0.0,
    ]
    assert (
        recovery.candidates[0].verification_match.score
        > recovery.candidates[1].verification_match.score
    )
    assert recovery.candidates[0].emitted_eos
    assert recovery.candidates[1].emitted_eos
    assert recovery.candidates[1].model_name == "medium"
    assert all(
        candidate.verification_match.comparable_evidence >= 4
        for candidate in recovery.candidates
    )

    boundary_index = next(
        index
        for index, item in enumerate(stream)
        if isinstance(item, ChunkBoundary) and item.seek_time == 4.0
    )
    next_boundary_index = next(
        index
        for index, item in enumerate(stream[boundary_index + 1 :], boundary_index + 1)
        if isinstance(item, ChunkBoundary)
    )
    chunk1_tokens = [
        item
        for item in stream[boundary_index + 1 : next_boundary_index]
        if isinstance(item, int)
    ]
    canonical = model._note_events_in_range(chunk1_tokens, 4.0, 4.0, 9.0)
    assert _note(3.20, 55) not in canonical
    assert _drum(4.35, 50) in canonical
    assert _drum(4.45, 36) in canonical
    assert _drum(4.70, 46) in canonical
    assert _drum(5.20, 65) in canonical

    overlap = next(item for item in stream if isinstance(item, OverlapDiagnosticsEvent))
    assert overlap.replay_seconds == pytest.approx(0.6)
    assert overlap.verification_seconds == pytest.approx(0.6)
    assert overlap.overlap_seconds == pytest.approx(1.2)
    assert overlap.match.score == pytest.approx(1.0)


def test_shifted_recovery_reflows_remaining_chunks(tokenizer):
    """A shifted winner replaces the remaining fixed-grid schedule."""
    previous_events = [
        _note(7.20, 55),
        _note(7.30, 55, velocity=0),
        _note(8.20, 62),
        _note(8.30, 62, velocity=0),
        _drum(8.45, 36),
        _drum(8.50, 38),
        _drum(8.65, 42),
        _drum(8.70, 46),
    ]
    previous = encode_note_events(
        previous_events, _MAX_SHIFT_STEPS, start_time=4.0
    ) + [_EOS]
    primary = encode_note_events(
        [_drum(8.45, 51), _drum(8.50, 52), _drum(8.65, 53), _drum(8.70, 54)],
        _MAX_SHIFT_STEPS,
        start_time=7.8,
    )[1:] + [_INDEX[("shift", 100)], _INDEX[("pitch", 99)], _EOS]
    shifted = encode_note_events(
        [
            _drum(8.45, 36),
            _drum(8.50, 38),
            _drum(8.65, 42),
            _drum(8.70, 46),
            _drum(10.40, 65),
            _drum(10.80, 66),
        ],
        _MAX_SHIFT_STEPS,
        start_time=5.3,
    )[1:] + [_EOS]
    reflow = encode_note_events(
        [_drum(10.40, 65), _drum(11.20, 67), _drum(12.40, 68)],
        _MAX_SHIFT_STEPS,
        start_time=8.9,
    )[1:] + [_EOS]
    following = [_EOS]
    scripts = [previous, primary, shifted, reflow, following, [_EOS]]
    calls = []

    def generate(prompt=None, **kwargs):
        index = len(calls)
        calls.append(
            {
                "prompt": None if prompt is None else prompt[0].tolist(),
                "condition": kwargs["conditions"][0],
            }
        )
        if prompt is not None:
            yield from (torch.tensor([token]) for token in prompt[0].tolist())
        yield from (torch.tensor([token]) for token in scripts[index])

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    built_chunks = []

    def build_conditions(chunk, instrument_group=None):
        built_chunks.append(chunk.clone())
        return [f"dynamic-{len(built_chunks)}"]

    model._build_conditions = build_conditions
    wav = torch.arange(17 * 16000, dtype=torch.float32).unsqueeze(0)

    def run_secondary(request: SecondaryRecoveryRequest) -> SecondaryRecoveryResult:
        return SecondaryRecoveryResult(
            tokens=tuple(request.prompt_ids) + (_EOS,),
            emitted_eos=True,
            model_name="medium",
        )

    stream = list(
        model._generate_token_stream(
            ["chunk-4", "chunk-8", "chunk-12"],
            [4.0, 8.0, 12.0],
            wav,
            None,
            batch_size=1,
            max_gen_len=256,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=True,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_mode="off",
            overlap_recovery=True,
            recovery_shift_seconds=2.5,
            recovery_seed=7,
            secondary_recovery_runner=run_secondary,
        )
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert recovery.seek_time == 8.0
    assert recovery.selected_candidate == "shifted_replay"

    boundaries = [item for item in stream if isinstance(item, ChunkBoundary)]
    assert boundaries == [
        ChunkBoundary(4.0, 8.0),
        ChunkBoundary(8.0, 10.3),
        ChunkBoundary(10.3, 12.9),
        ChunkBoundary(12.9, 16.5),
        ChunkBoundary(16.5, None),
    ]

    # Each boundary resolves its own evidence. The recovery condition moves
    # from 8.0 to 7.8, while the next boundary independently expands its base
    # 9.3 origin to 8.9. Every rebuilt condition remains exactly five seconds.
    assert [chunk.shape[-1] for chunk in built_chunks] == [
        5 * 16000,
        5 * 16000,
        5 * 16000,
        5 * 16000,
        5 * 16000,
    ]
    assert built_chunks[0][0, 0] == pytest.approx(7.8 * 16000)
    assert built_chunks[0][0, -1] == pytest.approx(12.8 * 16000 - 1)
    assert built_chunks[1][0, 0] == pytest.approx(5.3 * 16000)
    assert built_chunks[1][0, -1] == pytest.approx(10.3 * 16000 - 1)
    assert built_chunks[2][0, 0] == pytest.approx(8.9 * 16000)
    assert built_chunks[2][0, -1] == pytest.approx(13.9 * 16000 - 1)
    assert built_chunks[3][0, 0] == pytest.approx(12.5 * 16000)
    assert built_chunks[3][0, int(4.5 * 16000) - 1] == 17 * 16000 - 1
    assert built_chunks[3][0, -1] == 0
    assert built_chunks[4][0, 0] == pytest.approx(16.1 * 16000)
    assert built_chunks[4][0, int(0.9 * 16000) - 1] == 17 * 16000 - 1
    assert built_chunks[4][0, -1] == 0

    reflow_index = stream.index(ChunkBoundary(10.3, 12.9))
    following_index = stream.index(ChunkBoundary(12.9, 16.5))
    recovered_tokens = [
        item
        for item in stream[
            stream.index(ChunkBoundary(8.0, 10.3)) + 1 : reflow_index
        ]
        if isinstance(item, int)
    ]
    reflow_tokens = [
        item
        for item in stream[reflow_index + 1 : following_index]
        if isinstance(item, int)
    ]
    recovered_events = model._note_events_in_range(
        recovered_tokens, 8.0, 8.0, 12.0
    )
    reflowed_events = model._note_events_in_range(
        reflow_tokens, 10.3, 10.3, 12.9
    )
    assert _drum(10.40, 65) not in recovered_events
    assert _drum(10.80, 66) not in recovered_events
    assert _drum(10.40, 65) in reflowed_events
    assert _drum(11.20, 67) in reflowed_events
    assert _drum(12.40, 68) in reflowed_events


def test_good_early_checkpoint_continues_primary_through_tail_and_eos(tokenizer):
    reference_events = [
        _drum(4.65, 36),
        _drum(4.70, 38),
        _drum(4.75, 42),
        _drum(4.80, 46),
    ]
    chunk0 = encode_note_events(reference_events, _MAX_SHIFT_STEPS) + [_EOS]
    boundary = _INDEX[("shift", 100)]
    tail_shift = _INDEX[("shift", 120)]
    tail_drum = _INDEX[("drum", 50)]
    primary = encode_note_events(
        reference_events,
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    )[1:] + [boundary, tail_shift, tail_drum, _EOS]
    scripts = [chunk0, primary]
    pulled = [[], []]
    calls = 0

    def generate(prompt=None, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        if prompt is not None:
            yield from (torch.tensor([token]) for token in prompt[0].tolist())
        for token in scripts[index]:
            pulled[index].append(token)
            yield torch.tensor([token])

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    stream = list(
        model._generate_token_stream(
            ["chunk-0-condition", "chunk-1-condition"],
            [0.0, 4.0],
            torch.zeros(1, 9 * 16000),
            None,
            batch_size=1,
            max_gen_len=256,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=True,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_mode="recovery",
            recovery_model_loader=lambda: pytest.fail(
                "recovery model loaded without a recovery trigger"
            ),
            secondary_recovery_runner=lambda _request: pytest.fail(
                "secondary runner called without a recovery trigger"
            ),
        )
    )

    assert calls == 2
    assert pulled[1][-4:] == [boundary, tail_shift, tail_drum, _EOS]
    assert not any(isinstance(item, RecoveryDiagnosticsEvent) for item in stream)
    overlap = next(item for item in stream if isinstance(item, OverlapDiagnosticsEvent))
    assert overlap.replay_seconds == pytest.approx(0.6)
    assert overlap.verification_seconds == pytest.approx(0.4)
    assert overlap.match.score == pytest.approx(1.0)


def test_recovery_model_requires_matching_device_and_tokenizer(tokenizer):
    primary = _bare_model(tokenizer)
    compatible = _bare_model(
        MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
    )
    primary._validate_recovery_model(compatible)

    wrong_device = _bare_model(tokenizer)
    wrong_device._device = torch.device("meta")
    with pytest.raises(ValueError, match="primary model device"):
        primary._validate_recovery_model(wrong_device)

    incompatible = _bare_model(
        MT3Tokenizer(instrument_vocabulary="FULL", max_shift_steps=1001)
    )
    with pytest.raises(ValueError, match="tokenizer is incompatible"):
        primary._validate_recovery_model(incompatible)


def test_invalid_recoveries_resume_primary_iterator_for_safe_fallback(tokenizer):
    reference_events = [
        _drum(4.65, 36),
        _drum(4.70, 38),
        _drum(4.75, 42),
        _drum(4.80, 46),
    ]
    chunk0 = encode_note_events(reference_events, _MAX_SHIFT_STEPS) + [_EOS]
    boundary = _INDEX[("shift", 100)]
    tail_shift = _INDEX[("shift", 120)]
    tail_drum = _INDEX[("drum", 50)]
    primary = encode_note_events(
        [_drum(4.65, 51), _drum(4.70, 52), _drum(4.75, 53), _drum(4.80, 54)],
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    )[1:] + [boundary, tail_shift, tail_drum, _EOS]
    shifted_missing_eos = encode_note_events(
        reference_events,
        _MAX_SHIFT_STEPS,
        start_time=3.0,
    )[1:]
    new_seed_missing_eos = encode_note_events(
        [_drum(4.65, 55)],
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    )[1:]
    scripts = [chunk0, primary, shifted_missing_eos, new_seed_missing_eos]
    pulled = [[], [], [], []]
    consumption_order = []
    calls = 0

    def generate(prompt=None, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        if prompt is not None:
            yield from (torch.tensor([token]) for token in prompt[0].tolist())
        for token in scripts[index]:
            pulled[index].append(token)
            consumption_order.append((index, token))
            yield torch.tensor([token])

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    model._build_conditions = lambda chunk, instrument_group=None: ["shifted-condition"]
    stream = list(
        model._generate_token_stream(
            ["chunk-0-condition", "chunk-1-condition"],
            [0.0, 4.0],
            torch.zeros(1, 9 * 16000),
            None,
            batch_size=1,
            max_gen_len=256,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=False,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_mode="recovery",
        )
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    tail_position = consumption_order.index((1, tail_shift))
    last_recovery_position = max(
        index
        for index, (call_index, _) in enumerate(consumption_order)
        if call_index in (2, 3)
    )

    assert calls == 4
    assert pulled[1][-4:] == [boundary, tail_shift, tail_drum, _EOS]
    assert tail_position > last_recovery_position
    assert recovery.selected_candidate == "primary"
    assert recovery.selection_reason == "recovery_not_better_than_primary"
    assert [candidate.invalid_reason for candidate in recovery.candidates] == [
        "missing_eos",
        "missing_eos",
        None,
    ]
    assert recovery.candidates[-1].emitted_eos
    assert recovery.candidates[-1].structural_valid

    boundary_index = stream.index(ChunkBoundary(4.0, None))
    chunk1_tokens = [
        item for item in stream[boundary_index + 1 :] if isinstance(item, int)
    ]
    canonical = model._note_events_in_range(chunk1_tokens, 4.0, 4.0, 9.0)
    assert _drum(5.20, 50) in canonical


def test_all_missing_eos_primary_fallback_respects_strict_mode(tokenizer):
    reference_events = [
        _drum(4.65, 36),
        _drum(4.70, 38),
        _drum(4.75, 42),
        _drum(4.80, 46),
    ]
    chunk0 = encode_note_events(reference_events, _MAX_SHIFT_STEPS) + [_EOS]
    boundary = _INDEX[("shift", 100)]
    tail_shift = _INDEX[("shift", 120)]
    tail_drum = _INDEX[("drum", 50)]
    primary_without_eos = encode_note_events(
        [_drum(4.65, 51), _drum(4.70, 52), _drum(4.75, 53), _drum(4.80, 54)],
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    )[1:] + [boundary, tail_shift, tail_drum]
    shifted_without_eos = encode_note_events(
        reference_events,
        _MAX_SHIFT_STEPS,
        start_time=3.0,
    )[1:]
    new_seed_without_eos = encode_note_events(
        [_drum(4.65, 55)],
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    )[1:]
    scripts = [
        chunk0,
        primary_without_eos,
        shifted_without_eos,
        new_seed_without_eos,
    ]

    def run(no_eos_is_ok):
        calls = 0
        pulled = [[], [], [], []]

        def generate(prompt=None, **kwargs):
            nonlocal calls
            index = calls
            calls += 1
            if prompt is not None:
                yield from (torch.tensor([token]) for token in prompt[0].tolist())
            for token in scripts[index]:
                pulled[index].append(token)
                yield torch.tensor([token])

        model = _bare_model(tokenizer)
        model._model = SimpleNamespace(generate=generate)
        model._build_conditions = lambda chunk, instrument_group=None: [
            "shifted-condition"
        ]
        stream = list(
            model._generate_token_stream(
                ["chunk-0-condition", "chunk-1-condition"],
                [0.0, 4.0],
                torch.zeros(1, 9 * 16000),
                None,
                batch_size=1,
                max_gen_len=256,
                use_sampling=False,
                temperature=1.0,
                cfg_coef=1.0,
                no_eos_is_ok=no_eos_is_ok,
                prelude_forcing=True,
                overlap_window=DEFAULT_OVERLAP_WINDOW,
                anomaly_mode="recovery",
            )
        )
        return stream, calls, pulled

    with pytest.warns(RuntimeWarning, match="did not emit EOS"):
        stream, calls, pulled = run(True)

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert calls == 4
    assert pulled[1][-2:] == [tail_shift, tail_drum]
    assert recovery.selected_candidate == "primary"
    assert recovery.selection_reason == "recovery_not_better_than_primary"
    assert [candidate.invalid_reason for candidate in recovery.candidates] == [
        "missing_eos",
        "missing_eos",
        None,
    ]
    assert not recovery.candidates[-1].emitted_eos
    assert recovery.candidates[-1].structural_valid

    with pytest.raises(RuntimeError, match="no valid candidate"):
        run(False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"verification_seconds": 0.4, "replay_seconds": 4.6},
        {"verification_seconds": -0.1, "replay_seconds": 0.6},
        {"verification_seconds": 1.0, "replay_seconds": 0.0},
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
    assert match.onset_score == pytest.approx(3.2 / 7)
    assert match.score == pytest.approx(3.2 / 7)
    assert match.comparable_evidence == 4
    assert match.reliability == "medium"
    assert match.informative


def test_soft_timing_credit_is_linear_within_one_hundred_milliseconds():
    reference = [_note(4.60, 60)]
    candidate = [_note(4.66, 60)]

    match = match_note_events(reference, candidate)

    assert match.matched_events == 0
    assert match.f1 == 0.0
    assert match.onset_score == pytest.approx(0.4)
    assert match.score == pytest.approx(0.4)
    assert match.comparable_evidence == 1
    assert match.reliability == "low"


def test_scoring_separates_onsets_offsets_and_open_note_state():
    reference = [_note(4.70, 60), _note(4.80, 62, velocity=0)]
    candidate = [_note(4.70, 60), _note(4.80, 63, velocity=0)]

    match = match_note_events(
        reference,
        candidate,
        reference_open_start={(0, 50), (0, 51)},
        candidate_open_start={(0, 50), (0, 51)},
        reference_open_end={(0, 50), (0, 51)},
        candidate_open_end={(0, 52), (0, 53)},
    )

    assert match.onset_score == 1.0
    assert match.offset_score == 0.0
    assert match.open_start_score == 1.0
    assert match.open_end_score == 0.0
    assert match.score == pytest.approx(0.60)
    assert match.comparable_evidence == 6
    assert match.reliability == "medium"


def test_state_only_evidence_preserves_empty_legacy_event_diagnostics():
    state = {(0, pitch) for pitch in range(60, 64)}

    match = match_note_events(
        [],
        [],
        reference_open_start=state,
        candidate_open_start=state,
        reference_open_end=state,
        candidate_open_end=state,
    )

    assert match.precision is None
    assert match.recall is None
    assert match.f1 is None
    assert match.open_start_score == 1.0
    assert match.open_end_score == 1.0
    assert match.score == 1.0
    assert match.comparable_evidence == 8
    assert match.reliability == "high"
    assert match.informative


def test_match_note_events_empty_is_not_informative():
    match = match_note_events([], [])
    assert not match.informative
    assert match.precision is None and match.recall is None and match.f1 is None
    assert match.score is None
    assert match.comparable_evidence == 0
    assert match.reliability == "none"
    with pytest.raises(ValueError, match="non-negative"):
        match_note_events([], [], tolerance_seconds=-0.01)
    with pytest.raises(ValueError, match="positive"):
        match_note_events([], [], soft_tolerance_seconds=0.0)


def test_transcription_verification_includes_open_state_at_both_boundaries(
    tokenizer,
):
    model = _bare_model(tokenizer)
    ties = [TieNoteEvent(0, 60), TieNoteEvent(0, 62)]
    reference = encode_note_events(
        [_note(4.80, 60, velocity=0)],
        _MAX_SHIFT_STEPS,
        tie_note_events=ties,
        start_time=4.0,
    )
    candidate = encode_note_events(
        [_note(4.80, 62, velocity=0)],
        _MAX_SHIFT_STEPS,
        tie_note_events=ties,
        start_time=4.0,
    )

    match = model._match_verification(
        reference,
        4.0,
        candidate,
        4.0,
        4.6,
        5.0,
    )

    assert match.offset_score == 0.0
    assert match.open_start_score == 1.0
    assert match.open_end_score == 0.0
    assert match.score == pytest.approx(0.15 / 0.55)
    assert match.comparable_evidence == 4
    assert match.reliability == "medium"


def test_open_end_state_is_immediately_before_half_open_verify_boundary(tokenizer):
    model = _bare_model(tokenizer)
    ties = [TieNoteEvent(0, 60)]
    reference = encode_note_events(
        [],
        _MAX_SHIFT_STEPS,
        tie_note_events=ties,
        start_time=4.0,
    )
    candidate = encode_note_events(
        [_note(5.0, 60, velocity=0)],
        _MAX_SHIFT_STEPS,
        tie_note_events=ties,
        start_time=4.0,
    )

    match = model._match_verification(
        reference,
        4.0,
        candidate,
        4.0,
        4.6,
        5.0,
    )

    assert match.reference_events == 0
    assert match.candidate_events == 0
    assert match.offset_score is None
    assert match.open_start_score == 1.0
    assert match.open_end_score == 1.0
    assert match.score == 1.0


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


def test_transcribe_accepts_replay_and_minimum_verification_durations(tokenizer):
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
            captured["overlap_window"] = kwargs["overlap_window"]
            return iter(())

    list(
        TranscriptionModel.transcribe(
            Fake(),
            "unused.wav",
            replay_seconds=0.7,
            min_verify_seconds=0.5,
        )
    )
    assert captured["seek_times"] == [0.0, 3.8, 7.6]
    assert captured["overlap_window"] == OverlapWindow(
        replay_seconds=0.7,
        verification_seconds=0.5,
    )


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
