"""Focused tests for fixed overlap replay and diagnostics."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from muscriptor import overlap_runtime, recovery_runtime
from muscriptor.chunk_quality import ChunkQualityHistory
from muscriptor.events import ChunkBoundary, ProgressEvent, decode_model_tokens
from muscriptor.generation_anomaly import DEFAULT_ANOMALY_CONFIG, GenerationAnomalyEvent
from muscriptor.generation_batch import (
    GenerationControlRequest,
    GenerationControlResult,
    GenerationRequest,
    GenerationResult,
    resolve_generation_requests,
)
from muscriptor.generation_guard import (
    DEFAULT_HARD_PITCH_ENVELOPE,
    GenerationGuardConfig,
    GuardFinding,
)
from muscriptor.generation_position import GenerationPosition
from muscriptor.overlap import (
    DEFAULT_OVERLAP_WINDOW,
    OverlapDiagnosticsEvent,
    OverlapWindow,
    match_note_events,
)
from muscriptor.recovery import RecoveryDiagnosticsEvent
from muscriptor.recovery_runtime import (
    RecoveryCandidateGroupRequest,
    RecoveryCandidateResult,
    RecoveryCandidateSpec,
    _ShiftMarginCollector,
    checkpoint_shift_tokens,
    forcing_stream,
    run_recovery_candidate,
    run_recovery_candidates,
)
from muscriptor.tokenizer.mt3 import MT3Tokenizer
from muscriptor.tokenizer.notes import NoteEvent, TieNoteEvent
from muscriptor.transcription_model import TranscriptionModel

from tests.encode_helpers import encode_index_map, encode_note_events, note_event2event


def _forcing_token_stream(
    model,
    all_conditions,
    seek_times,
    wav,
    instrument_group,
    *,
    batch_size=1,
    prelude_forcing=True,
    max_gen_len=256,
    use_sampling=False,
    temperature=1.0,
    cfg_coef=1.0,
    no_eos_is_ok=True,
    beam_size=1,
    forbidden_tokens=None,
    overlap_window=None,
    anomaly_detection=True,
    overlap_detection=True,
    recovery=True,
    recovery_shift_seconds=1.0,
    recovery_selection="checkpoint",
    secondary_recovery_shifted=False,
    anomaly_config=DEFAULT_ANOMALY_CONFIG,
    recovery_seed=0,
    stdout_logger=None,
    stderr_logger=None,
    _defer_generation=False,
    _checkpoint_generation=False,
    _trace_collector=None,
    _trace_context_prefix=(),
    _first_chunk_model=None,
    _fresh_reanchor_model=None,
    _fresh_reanchor=True,
    _chunk_quality_history=None,
    _hard_pitch_envelope=None,
    _overlap_probe=False,
):
    """Drive `forcing_stream` the way a caller-supplied plan does.

    `transcribe` no longer knows these arguments -- a plan carries them -- so
    the tests below name them here instead. `batch_size`/`prelude_forcing`
    stay in the signature because a plan *is* the ordered single-chunk
    schedule; passing anything else would not reach this code path.
    """
    assert batch_size == 1 and prelude_forcing, "a plan runs one chunk at a time"
    stream = forcing_stream(
        model,
        all_conditions,
        seek_times,
        wav,
        instrument_group,
        max_gen_len,
        use_sampling,
        temperature,
        cfg_coef,
        no_eos_is_ok,
        beam_size,
        forbidden_tokens,
        overlap_window,
        anomaly_detection,
        overlap_detection,
        recovery,
        recovery_shift_seconds,
        recovery_selection,
        secondary_recovery_shifted,
        anomaly_config,
        recovery_seed,
        stdout_logger,
        stderr_logger,
        _defer_generation,
        _checkpoint_generation,
        _trace_collector,
        _trace_context_prefix,
        _first_chunk_model,
        _fresh_reanchor_model,
        _chunk_quality_history,
        _hard_pitch_envelope,
        _overlap_probe,
        fresh_reanchor=_fresh_reanchor,
    )
    if not _defer_generation:
        stream = resolve_generation_requests(model, stream, stdout_logger=stdout_logger)
    return stream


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


def _candidate_spec(
    tokenizer,
    *,
    candidate_name,
    condition,
    prompt_ids=(),
    forbidden_token_ids=(),
    max_gen_len=256,
    use_sampling=False,
    temperature=1.0,
    cfg_coef=1.0,
    guard_config=None,
    verify_shift_value=None,
    **spec_kwargs,
):
    """Build one candidate the way production does: a plain GenerationRequest
    inside the routing envelope, checkpoint derived by the shared helper."""
    vocab = tuple(tokenizer._vocab)
    checkpoint = checkpoint_shift_tokens(vocab, verify_shift_value)
    return RecoveryCandidateSpec(
        candidate_name=candidate_name,
        request=GenerationRequest(
            condition=condition,
            prompt_ids=tuple(prompt_ids),
            forbidden_token_ids=tuple(forbidden_token_ids),
            max_gen_len=max_gen_len,
            use_sampling=use_sampling,
            temperature=temperature,
            cfg_coef=cfg_coef,
            eos_id=tokenizer.eos_id,
            checkpoint_token_ids=checkpoint,
            guard_config=guard_config,
            guard_vocab=vocab,
        ),
        expected_frame_rate=tokenizer.frame_rate,
        **spec_kwargs,
    )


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
    anomaly_detection=False,
    overlap_detection=True,
    recovery=False,
    hard_pitch_envelope=None,
    overlap_probe=False,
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
        _forcing_token_stream(
        model,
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
            anomaly_detection=anomaly_detection,
            overlap_detection=overlap_detection,
            recovery=recovery,
            _hard_pitch_envelope=hard_pitch_envelope,
            _overlap_probe=overlap_probe,
        )
    )
    return stream, prompts


def test_recovery_enforces_chunk_quality_when_anomaly_detection_is_disabled(
    tokenizer,
):
    unsafe = encode_note_events([_note(0.2, 1)], _MAX_SHIFT_STEPS) + [_EOS]
    safe = encode_note_events([_note(0.2, 60)], _MAX_SHIFT_STEPS) + [_EOS]

    stream, _ = _run_stream(
        [_rows(unsafe), _rows(safe), _rows(safe)],
        tokenizer,
        seek_times=[0.0],
        anomaly_detection=False,
        recovery=True,
        hard_pitch_envelope=DEFAULT_HARD_PITCH_ENVELOPE,
        overlap_probe=True,
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert recovery.trigger_reason == "pitch_outside_hard_envelope"
    assert recovery.selected_candidate == "shifted_replay"
    assert recovery.overlap_probe is not None
    assert recovery.overlap_probe.reference.name == "reference"
    assert {stream.name for stream in recovery.overlap_probe.candidates} >= {
        "primary",
        "shifted_replay",
    }
    anomaly = next(
        item for item in stream if isinstance(item, GenerationAnomalyEvent)
    )
    assert anomaly.chunk_quality is not None
    assert anomaly.chunk_guard_action == "request_recovery"
    assert anomaly.chunk_guard_reasons == ("pitch_outside_hard_envelope",)


def test_adaptive_advisory_cannot_empty_the_legal_candidate_set(
    tokenizer,
    monkeypatch,
):
    complete = encode_note_events([_note(0.2, 60)], _MAX_SHIFT_STEPS) + [_EOS]
    incomplete = encode_note_events([_note(0.2, 62)], _MAX_SHIFT_STEPS)
    original = recovery_runtime._evaluate_chunk_quality

    def request_soft_recovery(*args, **kwargs):
        metrics, _, _, assessment = original(*args, **kwargs)
        finding = GuardFinding(
            "chunk_quality",
            "warning",
            "adaptive_peak_polyphony_outlier",
        )
        return metrics, "request_recovery", (finding,), assessment

    monkeypatch.setattr(
        recovery_runtime,
        "_evaluate_chunk_quality",
        request_soft_recovery,
    )
    stream, _ = _run_stream(
        [_rows(complete), _rows(incomplete), _rows(incomplete)],
        tokenizer,
        seek_times=[0.0],
        recovery=True,
    )

    diagnostic = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert diagnostic.selected_candidate == "primary"
    assert diagnostic.selection_reason == "primary_reference_eligible"
    assert diagnostic.candidates[0].name == "primary"
    assert diagnostic.candidates[0].structural_valid
    assert any(item == _INDEX[("pitch", 60)] for item in stream)


def test_recovery_discards_non_eos_chunk_when_anomaly_detection_is_disabled(
    tokenizer,
):
    incomplete = encode_note_events([_drum(0.2, 36)], _MAX_SHIFT_STEPS)

    stream, _ = _run_stream(
        [
            _rows(incomplete),
            _rows(incomplete),
            _rows(incomplete),
            _rows(incomplete),
        ],
        tokenizer,
        seek_times=[0.0],
        anomaly_detection=False,
        recovery=True,
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert recovery.trigger_reason == "missing_eos_at_max_length"
    assert recovery.selected_candidate == "discarded"
    assert all(
        not candidate.structural_valid for candidate in recovery.candidates
    )
    assert recovery.candidates[-1].name == "fresh_reanchor"


def test_fresh_reanchor_recovers_after_three_invalid_candidates(tokenizer):
    incomplete = encode_note_events([_note(0.2, 60)], _MAX_SHIFT_STEPS)
    fresh = encode_note_events([_note(0.3, 64)], _MAX_SHIFT_STEPS) + [_EOS]

    stream, prompts = _run_stream(
        [
            _rows(incomplete),
            _rows(incomplete),
            _rows(incomplete),
            _rows(fresh),
        ],
        tokenizer,
        seek_times=[0.0],
        recovery=True,
    )

    diagnostic = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert prompts[-1] is None
    assert diagnostic.selected_candidate == "fresh_reanchor"
    assert diagnostic.selection_reason == "fresh_reanchor_reference_eligible"
    assert diagnostic.replay_start_time is None
    assert diagnostic.verification_start_time is None
    assert diagnostic.output_start_time == 0.0
    assert diagnostic.output_end_time == 5.0
    assert diagnostic.selected_reference_eligible
    assert any(item == _INDEX[("pitch", 64)] for item in stream)


def test_deferred_fresh_reanchor_is_standalone_larger_model_request(tokenizer):
    incomplete = encode_note_events([_note(0.2, 60)], _MAX_SHIFT_STEPS)
    fresh = encode_note_events([_note(0.3, 64)], _MAX_SHIFT_STEPS)
    model = _bare_model(tokenizer)
    stream = _forcing_token_stream(
        model,
        ["condition"],
        [0.0],
        torch.zeros(1, 5 * 16000),
        None,
        batch_size=1,
        max_gen_len=256,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=1.0,
        no_eos_is_ok=True,
        prelude_forcing=True,
        overlap_window=DEFAULT_OVERLAP_WINDOW,
        anomaly_detection=True,
        recovery=True,
        _defer_generation=True,
        _fresh_reanchor_model="large",
    )

    primary_request = next(stream)
    assert isinstance(primary_request, GenerationRequest)
    primary_handle = object()
    item = stream.send(
        GenerationResult(
            tuple(incomplete),
            False,
            resident_handle=primary_handle,
            guard_action="interrupt_to_recovery",
            guard_findings=(
                GuardFinding(
                    "rolling_anomaly",
                    "critical",
                    "repetition_and_time_stall",
                    observed_at=GenerationPosition(80, 125),
                    suspected_start=GenerationPosition(1, 125),
                    last_safe_frontier=GenerationPosition(0, 125),
                ),
            ),
        )
    )
    while not isinstance(item, RecoveryCandidateGroupRequest):
        item = next(stream)
    group = item
    assert len(group.requests) == 2
    candidate_handles = (object(), object())
    group_results = tuple(
        RecoveryCandidateResult(
            request.candidate_name,
            tuple(incomplete),
            False,
            "small" if request.model_role == "primary" else "medium",
            resident_handle=handle,
        )
        for request, handle in zip(group.requests, candidate_handles, strict=True)
    )
    item = stream.send(group_results)
    discarded_handles = []
    while not isinstance(item, RecoveryCandidateSpec):
        if isinstance(item, GenerationControlRequest):
            assert item.action == "discard"
            discarded_handles.append(item.resident_handle)
            item = stream.send(GenerationControlResult(discarded=True))
        else:
            item = next(stream)
    request = item
    assert discarded_handles == [*candidate_handles, primary_handle]
    assert request.candidate_name == "fresh_reanchor"
    assert request.target_model == "large"
    assert request.prompt_ids == ()
    assert request.request.checkpoint_token_ids == ()
    assert request.recovery_group_claim is None
    assert not request.requires_dependency_credit
    assert request.request.guard_config is not None
    assert request.request.guard_config.role == "fresh"

    remaining = [
        stream.send(
            RecoveryCandidateResult(
                "fresh_reanchor",
                tuple(fresh),
                True,
                "large",
            )
        )
    ]
    remaining.extend(stream)
    diagnostic = next(
        item for item in remaining if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert diagnostic.selected_candidate == "fresh_reanchor"
    assert diagnostic.selected_model_name == "large"
    primary = next(
        candidate for candidate in diagnostic.candidates if candidate.name == "primary"
    )
    finding = primary.guard_findings[0]
    assert finding.suspected_start == GenerationPosition(1, 125)
    assert finding.last_safe_frontier == GenerationPosition(0, 125)


def _drive_deferred_policy(
    tokenizer,
    policy,
    *,
    trust_secondary,
    failed_secondary_frontier=False,
    seek_times=(0.0,),
    return_stream=False,
):
    incomplete = encode_note_events([_note(0.2, 60)], _MAX_SHIFT_STEPS)
    model = _bare_model(tokenizer)
    stream = _forcing_token_stream(
        model,
        ["condition"] * len(seek_times),
        list(seek_times),
        torch.zeros(1, round((seek_times[-1] + 5.0) * 16000)),
        None,
        batch_size=1,
        max_gen_len=256,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=1.0,
        no_eos_is_ok=True,
        prelude_forcing=True,
        overlap_window=DEFAULT_OVERLAP_WINDOW,
        anomaly_detection=True,
        recovery=True,
        recovery_selection=policy,
        _defer_generation=True,
    )
    assert isinstance(next(stream), GenerationRequest)
    item = stream.send(GenerationResult(tuple(incomplete), False))
    while not isinstance(item, RecoveryCandidateGroupRequest):
        item = next(stream)
    handles = {request.candidate_name: object() for request in item.requests}
    requests_by_name = {
        request.candidate_name: request for request in item.requests
    }
    checkpoint_tokens = {
        request.candidate_name: (
            *request.prompt_ids,
            *tokenizer.tie_section_token_ids([]),
            # The first checkpoint token IS the shift at the verification
            # boundary -- the same derivation production pauses on.
            request.request.checkpoint_token_ids[0],
        )
        for request in item.requests
    }
    results = tuple(
        RecoveryCandidateResult(
            request.candidate_name,
            checkpoint_tokens[request.candidate_name],
            False,
            "medium" if request.model_role == "recovery" else "small",
            resident_handle=handles[request.candidate_name],
        )
        for request in item.requests
    )
    item = stream.send(results)
    controls = []
    while True:
        if isinstance(item, GenerationControlRequest):
            name = next(name for name, handle in handles.items() if handle is item.resident_handle)
            controls.append((item.action, name))
            if item.action == "discard":
                item = stream.send(GenerationControlResult(discarded=True))
                continue
            complete = name == "shifted_replay" or trust_secondary
            completion_tokens = checkpoint_tokens[name] + (
                (
                    _INDEX[("shift", 50)],
                    _INDEX[("program", 0)],
                    _INDEX[("velocity", 1)],
                    _INDEX[("pitch", 60)],
                    _INDEX[("shift", 100)],
                )
                if name == "secondary_model"
                and not complete
                and failed_secondary_frontier
                else ()
            )
            failure_findings = (
                (
                    GuardFinding(
                        "rolling_anomaly",
                        "critical",
                        "periodic_mode_collapse",
                        observed_at=GenerationPosition(
                            len(completion_tokens)
                            - len(requests_by_name[name].prompt_ids),
                            120,
                        ),
                        suspected_start=GenerationPosition(
                            len(completion_tokens)
                            - len(requests_by_name[name].prompt_ids),
                            100,
                        ),
                        last_safe_frontier=GenerationPosition(
                            len(completion_tokens)
                            - len(requests_by_name[name].prompt_ids)
                            - 1,
                            100,
                        ),
                    ),
                )
                if name == "secondary_model"
                and not complete
                and failed_secondary_frontier
                else ()
            )
            item = stream.send(
                GenerationResult(
                    completion_tokens + ((_EOS,) if complete else ()),
                    complete,
                    guard_action=(
                        "reject_candidate" if failure_findings else "continue"
                    ),
                    guard_findings=failure_findings,
                )
            )
            continue
        if isinstance(item, (RecoveryCandidateSpec, RecoveryDiagnosticsEvent)):
            if return_stream:
                return controls, item, stream
            return controls, item
        item = next(stream)


def test_checkpoint_policy_resumes_only_checkpoint_winner(tokenizer, monkeypatch):
    monkeypatch.setattr(
        recovery_runtime,
        "select_checkpoint_candidate",
        lambda _primary, recoveries: recoveries[1],
    )
    controls, terminal = _drive_deferred_policy(
        tokenizer,
        "checkpoint",
        trust_secondary=True,
    )

    assert controls == [
        ("resume", "secondary_model"),
        ("discard", "shifted_replay"),
    ]
    assert isinstance(terminal, RecoveryDiagnosticsEvent)
    assert terminal.selected_candidate == "secondary_model"


def test_checkpoint_winner_failure_without_a_scored_loser_does_not_backtrack(
    tokenizer,
    monkeypatch,
):
    """Fallback needs a loser the checkpoint ranking could have ranked: a
    candidate whose verification never produced a score cannot be preferred
    over anything, so a failed winner still ends at fresh/frontier here."""
    monkeypatch.setattr(
        recovery_runtime,
        "select_checkpoint_candidate",
        lambda _primary, recoveries: recoveries[1],
    )
    controls, terminal = _drive_deferred_policy(
        tokenizer,
        "checkpoint",
        trust_secondary=False,
    )

    assert controls == [
        ("resume", "secondary_model"),
        ("discard", "shifted_replay"),
    ]
    assert isinstance(terminal, RecoveryCandidateSpec)
    assert terminal.candidate_name == "fresh_reanchor"


def test_checkpoint_winner_failure_resumes_the_standing_loser(
    tokenizer,
    monkeypatch,
):
    """The loser's paused KV is kept through the winner's continuation, so a
    winner whose completed chunk fails hands the chunk to the next
    checkpoint-eligible candidate instead of a frontier prefix or a discard.
    Owner-directed 2026-08-29; the pool it recovers measured at 57 discarded
    + 23 frontier of 2053 decisions."""
    from muscriptor.overlap import OverlapMatch

    monkeypatch.setattr(
        recovery_runtime,
        "select_checkpoint_candidate",
        lambda _primary, recoveries: recoveries[1],
    )
    scored = OverlapMatch(
        reference_events=4,
        candidate_events=4,
        matched_events=4,
        precision=1.0,
        recall=1.0,
        f1=1.0,
        informative=True,
        score=0.9,
        comparable_evidence=4,
        reliability="high",
    )
    monkeypatch.setattr(
        overlap_runtime,
        "match_verification",
        lambda *args, **kwargs: scored,
    )
    controls, terminal = _drive_deferred_policy(
        tokenizer,
        "checkpoint",
        trust_secondary=False,
    )

    assert controls == [
        ("resume", "secondary_model"),
        ("resume", "shifted_replay"),
    ]
    assert isinstance(terminal, RecoveryDiagnosticsEvent)
    assert terminal.selected_candidate == "shifted_replay"


def test_checkpoint_failure_retains_only_typed_safe_frontier(tokenizer, monkeypatch):
    monkeypatch.setattr(
        recovery_runtime,
        "select_checkpoint_candidate",
        lambda _primary, recoveries: recoveries[1],
    )
    controls, terminal = _drive_deferred_policy(
        tokenizer,
        "checkpoint",
        trust_secondary=False,
        failed_secondary_frontier=True,
    )

    assert controls == [
        ("resume", "secondary_model"),
        ("discard", "shifted_replay"),
    ]
    assert isinstance(terminal, RecoveryDiagnosticsEvent)
    assert terminal.selected_candidate == "safe_frontier"
    assert terminal.selection_reason == "safe_frontier_prefix_retained"
    assert terminal.safe_frontier_source == "secondary_model"
    assert terminal.safe_frontier_time == 1.0
    assert not terminal.selected_reference_eligible


def test_safe_frontier_reflows_next_owner_through_existing_prompt(tokenizer, monkeypatch):
    monkeypatch.setattr(
        recovery_runtime,
        "select_checkpoint_candidate",
        lambda _primary, recoveries: recoveries[1],
    )
    _, terminal, stream = _drive_deferred_policy(
        tokenizer,
        "checkpoint",
        trust_secondary=False,
        failed_secondary_frontier=True,
        seek_times=(0.0, 4.0),
        return_stream=True,
    )
    assert terminal.selected_candidate == "safe_frontier"

    while True:
        item = next(stream)
        if isinstance(item, GenerationRequest):
            next_request = item
            break

    assert next_request.prompt_ids
    item = stream.send(
        GenerationResult(tuple(next_request.prompt_ids), True)
    )
    while not isinstance(item, ChunkBoundary):
        assert not isinstance(item, RecoveryCandidateGroupRequest)
        item = next(stream)

    assert item.seek_time == 1.0
    assert item.next_seek_time == 4.0


def test_safe_frontier_appends_reflow_after_last_planned_chunk(tokenizer, monkeypatch):
    monkeypatch.setattr(
        recovery_runtime,
        "select_checkpoint_candidate",
        lambda _primary, recoveries: recoveries[1],
    )
    _, terminal, stream = _drive_deferred_policy(
        tokenizer,
        "checkpoint",
        trust_secondary=False,
        failed_secondary_frontier=True,
        return_stream=True,
    )
    assert terminal.safe_frontier_time == 1.0

    while True:
        item = next(stream)
        if isinstance(item, GenerationRequest):
            break

    assert item.prompt_ids


def test_completed_quality_resumes_shifted_only_after_untrusted_medium(tokenizer):
    controls, terminal = _drive_deferred_policy(
        tokenizer,
        "completed_quality",
        trust_secondary=False,
    )

    assert controls == [
        ("resume", "secondary_model"),
        ("resume", "shifted_replay"),
    ]
    assert isinstance(terminal, RecoveryCandidateSpec)
    assert terminal.candidate_name == "fresh_reanchor"


def test_completed_quality_discards_shifted_after_trusted_medium(tokenizer):
    controls, terminal = _drive_deferred_policy(
        tokenizer,
        "completed_quality",
        trust_secondary=True,
    )

    assert controls == [
        ("resume", "secondary_model"),
        ("discard", "shifted_replay"),
    ]
    assert isinstance(terminal, RecoveryDiagnosticsEvent)
    assert terminal.selected_candidate == "secondary_model"


def test_disabling_overlap_detection_does_not_disable_non_eos_recovery(tokenizer):
    incomplete = encode_note_events([_drum(0.2, 36)], _MAX_SHIFT_STEPS)
    safe = encode_note_events([_drum(0.2, 38)], _MAX_SHIFT_STEPS) + [_EOS]

    stream, _ = _run_stream(
        [_rows(incomplete), _rows(safe), _rows(safe), _rows(safe)],
        tokenizer,
        seek_times=[0.0],
        overlap_detection=False,
        recovery=True,
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert recovery.trigger_reason == "missing_eos_at_max_length"
    assert recovery.selected_candidate != "discarded"


def test_disabling_recovery_discards_unsafe_primary_without_candidates(tokenizer):
    unsafe = encode_note_events([_note(0.2, 1)], _MAX_SHIFT_STEPS) + [_EOS]

    stream, prompts = _run_stream(
        [_rows(unsafe)],
        tokenizer,
        seek_times=[0.0],
        recovery=False,
        hard_pitch_envelope=DEFAULT_HARD_PITCH_ENVELOPE,
    )

    diagnostic = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert len(prompts) == 1
    assert diagnostic.execution == "disabled"
    assert diagnostic.trigger_reason == "pitch_outside_hard_envelope"
    assert len(diagnostic.candidates) == 1
    assert diagnostic.candidates[0].name == "primary"
    assert diagnostic.candidates[0].invalid_reason == "pitch_outside_hard_envelope"
    assert diagnostic.selected_candidate == "discarded"
    assert not any(item == _INDEX[("pitch", 1)] for item in stream)


def test_disabling_recovery_keeps_soft_advisory_primary(tokenizer, monkeypatch):
    complete = encode_note_events([_note(0.2, 60)], _MAX_SHIFT_STEPS) + [_EOS]
    original = recovery_runtime._evaluate_chunk_quality

    def request_soft_recovery(*args, **kwargs):
        metrics, _, _, assessment = original(*args, **kwargs)
        finding = GuardFinding(
            "chunk_quality",
            "warning",
            "adaptive_peak_polyphony_outlier",
        )
        return metrics, "request_recovery", (finding,), assessment

    monkeypatch.setattr(
        recovery_runtime,
        "_evaluate_chunk_quality",
        request_soft_recovery,
    )
    stream, _ = _run_stream(
        [_rows(complete)],
        tokenizer,
        seek_times=[0.0],
        recovery=False,
    )

    diagnostic = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert diagnostic.execution == "disabled"
    assert diagnostic.selected_candidate == "primary"
    assert diagnostic.selection_reason == "primary_legal_recovery_disabled"
    assert any(item == _INDEX[("pitch", 60)] for item in stream)


def test_overlap_window_defaults_and_stride():
    assert OverlapWindow() == DEFAULT_OVERLAP_WINDOW
    assert DEFAULT_OVERLAP_WINDOW.replay_seconds == 0.6
    assert DEFAULT_OVERLAP_WINDOW.verification_seconds == 0.4
    assert DEFAULT_OVERLAP_WINDOW.overlap_seconds == 1.0
    assert DEFAULT_OVERLAP_WINDOW.stride_seconds == 4.0


def test_empty_reference_reanchors_without_overlap_or_phase_shift(tokenizer):
    chunk0 = [_EOS]
    chunk1 = encode_note_events(
        [
            _note(4.2, 60),
            _note(4.4, 60, velocity=0),
            _note(8.65, 63),
            _note(8.70, 63, velocity=0),
            _note(8.75, 64),
            _note(8.80, 64, velocity=0),
        ],
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    ) + [_EOS]
    chunk2 = encode_note_events(
        [_note(8.2, 62), _note(8.4, 62, velocity=0)],
        _MAX_SHIFT_STEPS,
        start_time=8.0,
    ) + [_EOS]
    model = _bare_model(tokenizer)
    assert len(
        overlap_runtime.note_events_in_range(
            model._tokenizer, chunk1, 4.0, 8.0, 9.0
        )
    ) >= 4

    stream, prompts = _run_stream(
        [_rows(chunk0), _rows(chunk1), _rows(chunk2), _rows([_EOS]), _rows([_EOS])],
        tokenizer,
        seek_times=[0.0, 4.0, 8.0],
        overlap_detection=True,
    )

    assert prompts[1] is None
    assert [item for item in stream if isinstance(item, ChunkBoundary)] == [
        ChunkBoundary(0.0, 4.0),
        ChunkBoundary(4.0, 8.0),
        ChunkBoundary(8.0, None),
    ]
    diagnostics = [
        item for item in stream if isinstance(item, OverlapDiagnosticsEvent)
    ]
    assert [diagnostic.chunk_index for diagnostic in diagnostics] == [2]


def test_primary_stream_emits_rolling_anomaly_summary(tokenizer):
    pitch = _INDEX[("pitch", 60)]
    shift = _INDEX[("shift", 1)]
    generated = [shift if index % 8 == 0 else pitch for index in range(128)]
    stream, _ = _run_stream(
        [_rows(generated + [_EOS])],
        tokenizer,
        seek_times=[0.0],
        max_gen_len=160,
        anomaly_detection=True,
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

    resolved = overlap_runtime.resolve_overlap_window(
        model._tokenizer,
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

    resolved = overlap_runtime.resolve_overlap_window(
        model._tokenizer,
        reference,
        0.0,
        4.0,
        DEFAULT_OVERLAP_WINDOW,
    )
    evidence = overlap_runtime.match_verification(
        model._tokenizer,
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

    resolved = overlap_runtime.resolve_overlap_window(
        model._tokenizer,
        reference,
        0.0,
        4.0,
        DEFAULT_OVERLAP_WINDOW,
    )
    match = overlap_runtime.match_verification(
        model._tokenizer,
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


def test_recovery_candidate_helper_returns_only_completed_plain_data(tokenizer):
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
    request = _candidate_spec(
        tokenizer,
        candidate_name="secondary_model",
        condition=("cpu", "drums"),
        prompt_ids=prompt_ids,
        forbidden_token_ids=(12, 13),
    )

    result = run_recovery_candidate(model, request)

    assert isinstance(result, RecoveryCandidateResult)
    assert result.tokens == (*prompt_ids, generated)
    assert result.emitted_eos
    assert result.model_name == "medium"
    assert not hasattr(result, "model")
    assert calls[0]["conditions"] == [("cpu", "drums")]
    assert not calls[0]["use_sampling"]
    assert calls[0]["generator"] is None
    mask = calls[0]["forbidden_tokens"]
    assert mask.shape == (1, len(tokenizer._vocab))
    assert mask[0, 12] and mask[0, 13]
    assert mask.sum() == 2


def test_recovery_session_key_ignores_per_row_guard_roles(
    tokenizer,
):
    request = _candidate_spec(
        tokenizer,
        candidate_name="bootstrap",
        condition="condition",
        guard_config=GenerationGuardConfig(mode="recovery", role="primary"),
    )
    candidate = dataclasses.replace(
        request,
        candidate_name="secondary_model",
        request=dataclasses.replace(
            request.request,
            guard_config=GenerationGuardConfig(mode="recovery", role="recovery"),
        ),
    )

    assert request.session_compatibility_key == candidate.session_compatibility_key


def test_secondary_candidates_share_one_generation_with_per_row_constraints(
    tokenizer,
):
    model = _bare_model(tokenizer)
    model._model_name = "medium"
    prompt_ids = tuple(tokenizer.tie_section_token_ids([]))
    generated = _INDEX[("shift", 80)]
    calls = []

    def generate(prompt=None, **kwargs):
        calls.append((prompt.clone(), kwargs))
        yield from prompt.T
        yield torch.tensor([generated, generated])
        yield torch.tensor([_EOS, _EOS])

    model._model = SimpleNamespace(generate=generate)

    def request(level, instrument, forbidden):
        return _candidate_spec(
            tokenizer,
            candidate_name="secondary_model",
            condition=(pytest.approx(level), instrument),
            prompt_ids=prompt_ids,
            forbidden_token_ids=forbidden,
        )

    results = run_recovery_candidates(
        model,
        (
            request(0.1, "drums", (12, 13)),
            request(0.2, "electric_bass", (14, 15)),
        ),
    )

    assert len(calls) == 1
    prompt, kwargs = calls[0]
    assert prompt.shape == (2, len(prompt_ids))
    assert kwargs["conditions"] == [
        (pytest.approx(0.1), "drums"),
        (pytest.approx(0.2), "electric_bass"),
    ]
    mask = kwargs["forbidden_tokens"]
    assert mask.shape == (2, len(tokenizer._vocab))
    assert mask[0, 12] and mask[0, 13] and not mask[0, 14]
    assert mask[1, 14] and mask[1, 15] and not mask[1, 12]
    assert [result.tokens for result in results] == [
        (*prompt_ids, generated),
        (*prompt_ids, generated),
    ]
    assert all(result.emitted_eos for result in results)


def test_shift_margin_compares_chosen_shift_with_best_legal_token(tokenizer):
    vocab = tuple(tokenizer._vocab)
    shift_id = next(
        index for index, event in enumerate(vocab) if event.type == "shift"
    )
    competitor = next(index for index in range(len(vocab)) if index != shift_id)
    logits = torch.full((1, len(vocab)), -10.0)
    logits[0, shift_id] = 2.25
    logits[0, competitor] = 2.0
    collector = _ShiftMarginCollector(vocab)

    collector.append(
        torch.empty(1, 1),
        logits,
        torch.tensor([shift_id]),
    )

    assert collector.margins == [0.25]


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
    scripts = [chunk0, primary_suffix, shifted_suffix, [_EOS], [_EOS]]
    calls = []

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

    stream = list(
        _forcing_token_stream(
        model,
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
            anomaly_detection=False,
            recovery=True,
            recovery_seed=7,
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
    assert len(calls) == 5
    assert calls[1]["prompt"] == expected_normal_prompt
    assert calls[2]["prompt"] == expected_shifted_prompt
    assert calls[2]["condition"] == "shifted-condition"
    assert not calls[0]["use_sampling"] and not calls[1]["use_sampling"]
    assert calls[2]["use_sampling"]
    assert calls[2]["generator"].initial_seed() == recovery.derived_seed
    assert calls[3]["condition"] == "shifted-condition"
    assert calls[3]["prompt"] == expected_normal_prompt
    assert calls[3]["use_sampling"]
    assert calls[3]["generator"].initial_seed() == recovery.derived_seed
    assert calls[1]["pulled"][-1] == _EOS
    assert _INDEX[("shift", 100)] in calls[1]["pulled"]
    assert _INDEX[("pitch", 99)] in calls[1]["pulled"]
    assert len(shifted_chunks) == 3
    extended_wav, extended_group = shifted_chunks[0]
    shifted_wav, shifted_group = shifted_chunks[1]
    assert extended_group is None and shifted_group is None
    assert extended_wav.shape == shifted_wav.shape == (1, 5 * 16000)
    assert extended_wav[0, 0] == pytest.approx(3.8 * 16000)
    assert shifted_wav[0, 0] == pytest.approx(2.8 * 16000)
    assert shifted_chunks[2][0][0, 0] == pytest.approx(6.8 * 16000)

    assert recovery.trigger_reason == "low_overlap_verification"
    assert recovery.trigger_match.comparable_evidence >= 4
    assert recovery.selected_candidate == "shifted_replay"
    assert recovery.selection_reason == "shifted_replay_reference_eligible"
    assert [candidate.name for candidate in recovery.candidates] == [
        "primary",
        "shifted_replay",
        "new_seed",
    ]
    assert [candidate.verification_match.f1 for candidate in recovery.candidates] == [
        0.0,
        1.0,
        0.0,
    ]
    assert (
        recovery.candidates[1].verification_match.score
        > recovery.candidates[2].verification_match.score
    )
    assert recovery.candidates[1].emitted_eos
    assert recovery.candidates[2].emitted_eos
    assert recovery.candidates[2].model_name == "secondary"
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
    canonical = overlap_runtime.note_events_in_range(model._tokenizer, chunk1_tokens, 4.0, 4.0, 9.0)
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


def test_first_chunk_has_no_untrained_absolute_profile_rejection(tokenizer):
    burst = [_note(0.20, pitch) for pitch in range(48, 60)]
    primary = encode_note_events(burst, _MAX_SHIFT_STEPS) + [_EOS]
    scripts = [primary]
    calls = 0

    def generate(prompt=None, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        if prompt is not None:
            yield from (torch.tensor([token]) for token in prompt[0].tolist())
        yield from (torch.tensor([token]) for token in scripts[index])

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    model._build_conditions = lambda chunk, instrument_group=None: ["condition"]
    stream = list(
        _forcing_token_stream(
        model,
            ["condition"],
            [0.0],
            torch.zeros(1, 5 * 16000),
            "17",
            batch_size=1,
            max_gen_len=256,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=False,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_detection=True,
            recovery=True,
        )
    )

    anomaly = next(
        item for item in stream if isinstance(item, GenerationAnomalyEvent)
    )
    assert calls == 1
    assert not any(
        isinstance(item, RecoveryDiagnosticsEvent) for item in stream
    )
    assert anomaly.chunk_guard_action == "continue"
    assert anomaly.chunk_guard_reasons == ()
    assert anomaly.chunk_quality is not None
    assert anomaly.chunk_quality.peak_polyphony == 12

    boundary_index = stream.index(ChunkBoundary(0.0, None))
    emitted = [
        item for item in stream[boundary_index + 1 :] if isinstance(item, int)
    ]
    notes = overlap_runtime.note_events_in_range(model._tokenizer, emitted, 0.0, 0.0, 5.0)
    assert notes == burst


def test_deferred_bootstrap_declares_maximum_recovery_claim(tokenizer):
    model = _bare_model(tokenizer)
    model._model_name = "small"
    stream = _forcing_token_stream(
        model,
        ["condition"],
        [0.0],
        torch.zeros(1, 5 * 16000),
        None,
        batch_size=1,
        max_gen_len=256,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=1.0,
        no_eos_is_ok=True,
        prelude_forcing=True,
        overlap_window=DEFAULT_OVERLAP_WINDOW,
        anomaly_detection=True,
        recovery=True,
        _defer_generation=True,
        _first_chunk_model="medium",
    )

    request = next(stream)

    assert isinstance(request, RecoveryCandidateSpec)
    assert request.candidate_name == "bootstrap"
    assert request.recovery_group_claim is not None
    assert tuple(
        (member.model_role, member.target_model)
        for member in request.recovery_group_claim.members
    ) == (("primary", "small"), ("recovery", None))
    assert request.requires_dependency_credit
    stream.close()


def test_chunk_quality_history_is_shared_across_region_calls(tokenizer):
    history = ChunkQualityHistory(64)
    normal = encode_note_events(
        [_note(0.20, 60), _note(0.40, 60, velocity=0)],
        _MAX_SHIFT_STEPS,
    ) + [_EOS]
    model = _bare_model(tokenizer)
    model._build_conditions = lambda chunk, instrument_group=None: ["condition"]

    for expected_samples in range(3):
        def generate(prompt=None, **kwargs):
            if prompt is not None:
                yield from (
                    torch.tensor([token]) for token in prompt[0].tolist()
                )
            yield from (torch.tensor([token]) for token in normal)

        model._model = SimpleNamespace(generate=generate)
        stream = list(
            _forcing_token_stream(
        model,
                ["condition"],
                [0.0],
                torch.zeros(1, 5 * 16000),
                "17",
                batch_size=1,
                max_gen_len=256,
                use_sampling=False,
                temperature=1.0,
                cfg_coef=1.0,
                no_eos_is_ok=False,
                prelude_forcing=True,
                overlap_window=DEFAULT_OVERLAP_WINDOW,
                anomaly_detection=True,
                recovery=True,
                _chunk_quality_history=history,
            )
        )
        anomaly = next(
            item for item in stream if isinstance(item, GenerationAnomalyEvent)
        )
        assert anomaly.chunk_quality_reference_samples == expected_samples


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
        start_time=9.3,
    ) + [_EOS]
    following = [_EOS]
    scripts = [previous, primary, shifted, [_EOS], reflow, following, [_EOS]]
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

    stream = list(
        _forcing_token_stream(
        model,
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
            anomaly_detection=False,
            recovery=True,
            recovery_shift_seconds=2.5,
            recovery_seed=7,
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
        ChunkBoundary(10.3, 13.3),
        ChunkBoundary(13.3, None),
    ]

    # The empty reflow boundary starts at 9.3 without expansion. The next empty
    # boundary reanchors at 13.3 without another phase shift.
    assert [chunk.shape[-1] for chunk in built_chunks] == [
        5 * 16000,
        5 * 16000,
        5 * 16000,
        5 * 16000,
    ]
    assert built_chunks[0][0, 0] == pytest.approx(7.8 * 16000)
    assert built_chunks[0][0, -1] == pytest.approx(12.8 * 16000 - 1)
    assert built_chunks[1][0, 0] == pytest.approx(5.3 * 16000)
    assert built_chunks[1][0, -1] == pytest.approx(10.3 * 16000 - 1)
    assert built_chunks[2][0, 0] == pytest.approx(9.3 * 16000)
    assert built_chunks[2][0, -1] == pytest.approx(14.3 * 16000 - 1)
    assert built_chunks[3][0, 0] == pytest.approx(13.3 * 16000)
    assert built_chunks[3][0, int(3.7 * 16000) - 1] == 17 * 16000 - 1
    assert built_chunks[3][0, -1] == 0

    reflow_index = stream.index(ChunkBoundary(10.3, 13.3))
    following_index = stream.index(ChunkBoundary(13.3, None))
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
    recovered_events = overlap_runtime.note_events_in_range(
        model._tokenizer,
        recovered_tokens, 8.0, 8.0, 12.0
    )
    reflowed_events = overlap_runtime.note_events_in_range(
        model._tokenizer,
        reflow_tokens, 10.3, 10.3, 13.3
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
        _forcing_token_stream(
        model,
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
            anomaly_detection=True,
            recovery=True,
        )
    )

    assert calls == 2
    assert pulled[1][-4:] == [boundary, tail_shift, tail_drum, _EOS]
    assert not any(isinstance(item, RecoveryDiagnosticsEvent) for item in stream)
    overlap = next(item for item in stream if isinstance(item, OverlapDiagnosticsEvent))
    assert overlap.replay_seconds == pytest.approx(0.6)
    assert overlap.verification_seconds == pytest.approx(0.4)
    assert overlap.match.score == pytest.approx(1.0)


def test_deferred_checkpoint_resumes_resident_primary_without_replaying_prefix(
    tokenizer,
):
    reference_events = [
        _drum(4.65, 36),
        _drum(4.70, 38),
        _drum(4.75, 42),
        _drum(4.80, 46),
    ]
    chunk0 = encode_note_events(reference_events, _MAX_SHIFT_STEPS)
    boundary = _INDEX[("shift", 100)]
    tail_shift = _INDEX[("shift", 120)]
    tail_drum = _INDEX[("drum", 50)]
    primary = encode_note_events(
        reference_events,
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    )[1:] + [boundary, tail_shift, tail_drum]
    model = _bare_model(tokenizer)
    stream = _forcing_token_stream(
        model,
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
        anomaly_detection=True,
        recovery=True,
        _defer_generation=True,
        _checkpoint_generation=True,
    )
    output = []
    response = None
    checkpoint_prefix = None
    primary_full = None
    handle = SimpleNamespace(session_id=41)
    while True:
        try:
            item = stream.send(response) if response is not None else next(stream)
        except StopIteration:
            break
        response = None
        if isinstance(item, GenerationRequest):
            assert item.recovery_group_claim is not None
            assert item.requires_dependency_credit
            if not item.checkpoint_token_ids:
                response = GenerationResult(
                    tuple(item.prompt_ids) + tuple(chunk0),
                    True,
                )
                continue
            full = tuple(item.prompt_ids) + tuple(primary)
            primary_full = full
            checkpoint_index = next(
                index
                for index, token in enumerate(full)
                if token in item.checkpoint_token_ids
            )
            checkpoint_prefix = full[: checkpoint_index + 1]
            response = GenerationResult(
                checkpoint_prefix,
                False,
                resident_handle=handle,
            )
            continue
        if isinstance(item, GenerationControlRequest):
            assert item.action == "resume"
            assert item.resident_handle is handle
            assert checkpoint_prefix is not None
            assert primary_full is not None
            response = GenerationResult(
                primary_full,
                True,
            )
            continue
        output.append(item)

    assert tail_drum in output
    assert not any(isinstance(item, RecoveryDiagnosticsEvent) for item in output)


def test_checkpoint_fallback_resumes_primary_to_eos_before_commit(tokenizer):
    reference_events = [
        _drum(4.65, 36),
        _drum(4.70, 38),
        _drum(4.75, 42),
        _drum(4.80, 46),
    ]
    chunk0 = encode_note_events(reference_events, _MAX_SHIFT_STEPS)
    boundary = _INDEX[("shift", 100)]
    primary = encode_note_events(
        [
            _drum(4.65, 51),
            _drum(4.70, 52),
            _drum(4.75, 53),
            _drum(4.80, 54),
        ],
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    )[1:] + [boundary, _INDEX[("shift", 120)], _INDEX[("drum", 50)]]
    model = _bare_model(tokenizer)
    model._build_conditions = lambda chunk, instrument_group=None: ["shifted"]
    stream = _forcing_token_stream(
        model,
        ["chunk-0", "chunk-1"],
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
        anomaly_detection=True,
        recovery=True,
        recovery_selection="checkpoint",
        _defer_generation=True,
        _checkpoint_generation=True,
    )
    response = None
    primary_handle = object()
    candidate_handles = (object(), object())
    controls = []
    output = []
    primary_full = None
    while True:
        try:
            item = stream.send(response) if response is not None else next(stream)
        except StopIteration:
            break
        response = None
        if isinstance(item, GenerationRequest):
            if not item.checkpoint_token_ids:
                response = GenerationResult(
                    tuple(item.prompt_ids) + tuple(chunk0),
                    True,
                )
                continue
            primary_full = tuple(item.prompt_ids) + tuple(primary)
            checkpoint_index = primary_full.index(boundary)
            response = GenerationResult(
                primary_full[: checkpoint_index + 1],
                False,
                resident_handle=primary_handle,
            )
            continue
        if isinstance(item, RecoveryCandidateGroupRequest):
            response = tuple(
                RecoveryCandidateResult(
                    request.candidate_name,
                    (),
                    False,
                    "medium" if request.model_role == "recovery" else "small",
                    resident_handle=handle,
                )
                for request, handle in zip(
                    item.requests,
                    candidate_handles,
                    strict=True,
                )
            )
            continue
        if isinstance(item, GenerationControlRequest):
            controls.append((item.action, item.resident_handle))
            if item.action == "resume":
                assert item.resident_handle is primary_handle
                assert primary_full is not None
                response = GenerationResult(primary_full, True)
            else:
                response = GenerationControlResult(discarded=True)
            continue
        output.append(item)

    assert controls == [
        ("resume", primary_handle),
        ("discard", candidate_handles[0]),
        ("discard", candidate_handles[1]),
    ]
    diagnostic = next(
        item for item in output if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert diagnostic.selected_candidate == "primary"
    assert diagnostic.selected_reference_eligible


def test_invalid_recoveries_discard_chunk_without_resuming_primary(tokenizer):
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
    scripts = [
        chunk0,
        primary,
        shifted_missing_eos,
        new_seed_missing_eos,
        [_EOS],
        [_EOS],
        [_EOS],
    ]
    pulled = [[] for _ in scripts]
    prompts = []
    calls = 0

    def generate(prompt=None, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        prompts.append(None if prompt is None else prompt[0].tolist())
        if prompt is not None:
            yield from (torch.tensor([token]) for token in prompt[0].tolist())
        for token in scripts[index]:
            pulled[index].append(token)
            yield torch.tensor([token])

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    model._build_conditions = lambda chunk, instrument_group=None: ["shifted-condition"]
    stream = list(
        _forcing_token_stream(
        model,
            ["chunk-0-condition", "chunk-1-condition", "chunk-2-condition"],
            [0.0, 4.0, 8.0],
            torch.zeros(1, 13 * 16000),
            None,
            batch_size=1,
            max_gen_len=256,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=False,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_detection=True,
            recovery=True,
        )
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert calls >= 5
    assert tail_shift not in pulled[1]
    assert tail_drum not in pulled[1]
    assert recovery.selected_candidate == "discarded"
    assert (
        recovery.selection_reason
        == "fresh_reanchor_rejected_chunk_discarded"
    )
    assert recovery.candidates[-1].name == "fresh_reanchor"
    assert not recovery.candidates[-1].structural_valid

    assert prompts[4] is None
    boundary_index = stream.index(ChunkBoundary(4.0, 8.0))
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
    assert chunk1_tokens == tokenizer.tie_section_token_ids([])
    canonical = overlap_runtime.note_events_in_range(model._tokenizer, chunk1_tokens, 4.0, 4.0, 9.0)
    assert canonical == []


def test_disabling_fresh_reanchor_discards_without_generating_it(tokenizer):
    """The last-resort re-anchor is a full unprompted chunk on the larger model.

    Turning it off must reach the same discard without paying for it, so the
    only observable differences are the reason and one fewer generation.
    """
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
    scripts = [
        chunk0,
        primary,
        shifted_missing_eos,
        new_seed_missing_eos,
        [_EOS],
        [_EOS],
        [_EOS],
    ]
    prompts = []
    calls = 0

    def generate(prompt=None, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        prompts.append(None if prompt is None else prompt[0].tolist())
        if prompt is not None:
            yield from (torch.tensor([token]) for token in prompt[0].tolist())
        for token in scripts[index]:
            yield torch.tensor([token])

    model = _bare_model(tokenizer)
    model._model = SimpleNamespace(generate=generate)
    model._build_conditions = lambda chunk, instrument_group=None: ["shifted-condition"]
    stream = list(
        _forcing_token_stream(
        model,
            ["chunk-0-condition", "chunk-1-condition", "chunk-2-condition"],
            [0.0, 4.0, 8.0],
            torch.zeros(1, 13 * 16000),
            None,
            batch_size=1,
            max_gen_len=256,
            use_sampling=False,
            temperature=1.0,
            cfg_coef=1.0,
            no_eos_is_ok=False,
            prelude_forcing=True,
            overlap_window=DEFAULT_OVERLAP_WINDOW,
            anomaly_detection=True,
            recovery=True,
            _fresh_reanchor=False,
        )
    )

    recovery = next(
        item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
    )
    assert recovery.selected_candidate == "discarded"
    assert recovery.selection_reason == "fresh_reanchor_disabled_chunk_discarded"
    # The candidate was never requested, so it cannot appear in the diagnostics.
    assert all(
        candidate.name != "fresh_reanchor" for candidate in recovery.candidates
    )
    # chunk 0, primary, Recovery A, Recovery B, chunk 2 -- and nothing else.
    # The enabled path inserts a sixth generation for the re-anchor before
    # chunk 2, and that one generation is the whole cost this flag removes.
    assert calls == 5
    # Not a prompt assertion: chunk 2 also generates unprompted here, because
    # chunk 1 was discarded and left it no prelude to force. The count is the
    # evidence.
    assert prompts[1] is not None

    boundary_index = stream.index(ChunkBoundary(4.0, 8.0))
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
    assert chunk1_tokens == tokenizer.tie_section_token_ids([])


def test_all_missing_eos_discards_chunk_in_both_eos_modes(tokenizer):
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
    fresh_without_eos = encode_note_events(
        [_drum(4.65, 56)],
        _MAX_SHIFT_STEPS,
        start_time=4.0,
    )
    scripts = [
        chunk0,
        primary_without_eos,
        shifted_without_eos,
        new_seed_without_eos,
        fresh_without_eos,
    ]

    def run(no_eos_is_ok):
        calls = 0
        pulled = [[] for _ in scripts]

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
            _forcing_token_stream(
        model,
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
                anomaly_detection=True,
                recovery=True,
            )
        )
        return stream, calls, pulled

    for no_eos_is_ok in (True, False):
        stream, calls, pulled = run(no_eos_is_ok)
        recovery = next(
            item for item in stream if isinstance(item, RecoveryDiagnosticsEvent)
        )
        assert calls == 5
        assert tail_shift not in pulled[1]
        assert tail_drum not in pulled[1]
        assert recovery.selected_candidate == "discarded"
        assert all(
            not candidate.structural_valid for candidate in recovery.candidates
        )
        assert recovery.candidates[-1].name == "fresh_reanchor"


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

    match = overlap_runtime.match_verification(
        model._tokenizer,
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

    match = overlap_runtime.match_verification(
        model._tokenizer,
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
    prompt = overlap_runtime.forcing_prompt_ids(
        model._tokenizer,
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
    assert overlap_runtime.note_events_in_range(model._tokenizer, tokens, 4.0, 4.6, 5.0) == [
        _note(4.70, 60, velocity=0)
    ]


def test_transcribe_without_a_plan_uses_whole_segment_strides(tokenizer):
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
            captured["conditions"] = conditions
            return iter(())

    list(TranscriptionModel.transcribe(Fake(), "unused.wav"))
    # No plan, so nothing replays: chunks tile the audio end to end.
    assert captured == {"seek_times": [0.0, 5.0, 10.0], "conditions": None}


def test_a_plan_sets_the_chunk_stride(tokenizer):
    captured = {}

    class Plan:
        # 0.7s replayed plus 0.5s verified leaves 3.8s of new audio a chunk.
        stride_seconds = 3.8

        def stream(self, model, request):
            captured["seek_times"] = request.seek_times
            return iter(())

    class Fake:
        _device = torch.device("cpu")
        _tokenizer = tokenizer
        _instrument_for_program = staticmethod(lambda program: program)
        _resolve_batch_size = TranscriptionModel._resolve_batch_size

        def _load_wav(self, audio, sample_rate):
            return torch.zeros(1, 12 * 16000)

        def _build_conditions(self, wav, instrument_group=None):
            return [object()]

    list(TranscriptionModel.transcribe(Fake(), "unused.wav", plan=Plan()))
    assert captured["seek_times"] == [0.0, 3.8, 7.6]


def test_a_plan_refuses_a_wider_batch(tokenizer):
    class Plan:
        stride_seconds = 3.8

        def stream(self, model, request):  # pragma: no cover - never reached
            raise AssertionError("stream must not run")

    class Fake:
        _device = torch.device("cpu")
        _tokenizer = tokenizer
        _resolve_batch_size = TranscriptionModel._resolve_batch_size

    with pytest.raises(ValueError, match="batch_size=1"):
        list(
            TranscriptionModel.transcribe(
                Fake(),
                "unused.wav",
                batch_size=2,
                prelude_forcing=False,
                plan=Plan(),
            )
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


def test_prompt_budget_keeps_newest_complete_event_then_no_forcing(tokenizer, caplog):
    model = _bare_model(tokenizer)
    previous = encode_note_events(
        [_note(4.0 + index / 100, 40 + index) for index in range(12)],
        _MAX_SHIFT_STEPS,
    )
    prompt = overlap_runtime.forcing_prompt_ids(
        model._tokenizer,
        [], previous, 0.0, 4.0, DEFAULT_OVERLAP_WINDOW, 6, 1
    )
    assert prompt == tokenizer.overlap_prompt_token_ids(
        [], [_note(4.11, 51)], 4.0
    )

    many_open = [(program, 60) for program in range(20)]
    assert (
        overlap_runtime.forcing_prompt_ids(
            model._tokenizer,
            many_open, [], 0.0, 4.0, DEFAULT_OVERLAP_WINDOW, 10, 1
        )
        == []
    )
    assert "dropped 11 oldest replay events" in caplog.text
    assert "generating without forcing" in caplog.text


def test_prompt_plan_preserves_replay_beyond_largest_bucket(tokenizer):
    ties = [(0, 60), (0, 64)]
    replay = [
        _note(4.0 + index / 200, 40 + index % 40)
        for index in range(100)
    ]

    plan = overlap_runtime.plan_prompt(tokenizer, ties, replay, 4.0, 256)

    assert plan.padded_tokens == len(plan.prompt_ids)
    assert len(plan.prompt_ids) > 96
    assert plan.open_note_count == 2
    assert plan.dropped_event_count == 0
    assert plan.retained_event_count + plan.dropped_event_count == len(replay)
    assert list(plan.prompt_ids[: len(tokenizer.tie_section_token_ids(ties))]) == (
        tokenizer.tie_section_token_ids(ties)
    )
