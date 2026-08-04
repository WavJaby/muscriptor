"""Sequential overlap forcing and anomaly-recovery orchestration."""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from muscriptor import overlap_runtime
from muscriptor.diagnostics import route_iterator
from muscriptor.events import ChunkBoundary, OpenNoteTracker, ProgressEvent
from muscriptor.generation_anomaly import (
    AnomalyMode,
    AnomalyMonitorConfig,
    GenerationAnomalyEvent,
)
from muscriptor.modules.conditioners import ConditioningAttributes
from muscriptor.monitored_generation import MonitoredGeneration
from muscriptor.overlap import (
    OverlapDiagnosticsEvent,
    OverlapMatch,
    OverlapWindow,
    match_note_events,
)
from muscriptor.recovery import (
    RecoveryDiagnosticsEvent,
    derive_recovery_seed,
    evaluate_candidate,
    make_recovery_generator,
    verification_requests_recovery,
)
from muscriptor.tokenizer.notes import Event

if TYPE_CHECKING:
    from muscriptor.transcription_model import TranscriptionModel

_SAMPLE_RATE = 16000
_SEGMENT_DURATION = 5.0


@dataclass(frozen=True)
class SecondaryRecoveryRequest:
    """Model-independent input for one complete external recovery candidate."""

    audio_chunk: torch.Tensor
    prompt_ids: tuple[int, ...]
    instrument_group: str | None
    forbidden_token_ids: tuple[int, ...]
    max_gen_len: int
    temperature: float
    cfg_coef: float
    expected_eos_id: int
    expected_frame_rate: int
    expected_vocab: tuple[Event, ...]


@dataclass(frozen=True)
class SecondaryRecoveryResult:
    """Plain completed candidate data returned by an external model worker."""

    tokens: tuple[int, ...]
    emitted_eos: bool
    model_name: str


SecondaryRecoveryRunner = Callable[
    [SecondaryRecoveryRequest], SecondaryRecoveryResult | None
]


def run_secondary_recovery_candidate(
    model: TranscriptionModel,
    request: SecondaryRecoveryRequest,
    *,
    stdout_logger: logging.Logger | None = None,
) -> SecondaryRecoveryResult:
    """Run recovery B to EOS on the caller-owned model worker."""
    tokenizer = model._tokenizer
    if (
        tokenizer.eos_id != request.expected_eos_id
        or tokenizer.frame_rate != request.expected_frame_rate
        or tuple(tokenizer._vocab) != request.expected_vocab
    ):
        raise ValueError("secondary recovery tokenizer is incompatible with primary")
    chunk = request.audio_chunk.to(model._device)
    condition = model._build_conditions(chunk, request.instrument_group)[0]
    prompt = torch.tensor([request.prompt_ids], device=model._device, dtype=torch.long)
    forbidden_tokens = (
        torch.tensor(
            request.forbidden_token_ids,
            device=model._device,
            dtype=torch.long,
        )
        if request.forbidden_token_ids
        else None
    )
    tokens: list[int] = []
    emitted_eos = False
    for step in route_iterator(
        model._model.generate(
            prompt=prompt,
            conditions=[condition],
            max_gen_len=request.max_gen_len,
            use_sampling=False,
            temp=request.temperature,
            top_k=0,
            top_p=0.0,
            cfg_coef=request.cfg_coef,
            early_stop_on_token=tokenizer.eos_id,
            beam_size=1,
            forbidden_tokens=forbidden_tokens,
            generator=None,
        ),
        stdout_logger,
    ):
        token = int(step[0])
        if token == tokenizer.eos_id:
            emitted_eos = True
            break
        tokens.append(token)
    return SecondaryRecoveryResult(
        tokens=tuple(tokens),
        emitted_eos=emitted_eos,
        model_name=getattr(model, "_model_name", "secondary"),
    )


def forcing_stream(
    self,
    all_conditions: list[ConditioningAttributes],
    seek_times: list[float],
    wav: torch.Tensor,
    instrument_group: str | None,
    max_gen_len: int,
    use_sampling: bool,
    temperature: float,
    cfg_coef: float,
    no_eos_is_ok: bool,
    beam_size: int,
    forbidden_tokens: torch.Tensor | None,
    overlap_window: OverlapWindow | None,
    anomaly_mode: AnomalyMode,
    overlap_recovery: bool,
    recovery_shift_seconds: float,
    secondary_recovery_shifted: bool,
    anomaly_config: AnomalyMonitorConfig,
    recovery_seed: int,
    recovery_model_loader: Callable[[], TranscriptionModel] | None,
    secondary_recovery_runner: SecondaryRecoveryRunner | None,
    stdout_logger: logging.Logger | None,
    stderr_logger: logging.Logger | None,
) -> Iterator[
    int
    | ChunkBoundary
    | ProgressEvent
    | OverlapDiagnosticsEvent
    | GenerationAnomalyEvent
    | RecoveryDiagnosticsEvent
]:
    """Generate sequential chunks with tie/overlap teacher forcing."""
    recovery_enabled = anomaly_mode == "recovery" or overlap_recovery
    eos_id = self._tokenizer.eos_id
    tracker = OpenNoteTracker(self._tokenizer._vocab, self._tokenizer.frame_rate)
    previous_tokens: list[int] = []
    previous_seek = 0.0
    secondary_model: TranscriptionModel | None = None
    total = len(seek_times)
    audio_duration = wav.shape[-1] / _SAMPLE_RATE
    stride = seek_times[1] - seek_times[0] if total > 1 else _SEGMENT_DURATION
    # condition_origin and ownership_start normally coincide. A reflow chunk is
    # the sole exception: its condition starts one overlap before ownership.
    schedule: list[tuple[ConditioningAttributes | None, float, float]] = [
        (condition, seek, seek)
        for condition, seek in zip(all_conditions, seek_times, strict=True)
    ]
    chunk_index = 0
    progress_completed = 0
    while chunk_index < len(schedule):
        condition, condition_origin, ownership_start = schedule[chunk_index]
        selected_reference_tokens: list[int] | None = None
        selected_reference_origin: float | None = None
        selected_reference_end: float | None = None
        next_seek = (
            schedule[chunk_index + 1][2]
            if chunk_index + 1 < len(schedule)
            else None
        )
        boundary = ChunkBoundary(ownership_start, next_seek)

        resolved_window = overlap_window
        if chunk_index > 0 and overlap_window is not None:
            resolved_window = overlap_runtime.resolve_overlap_window(
                self,
                previous_tokens,
                previous_seek,
                condition_origin,
                overlap_window,
            )
            extension = (
                resolved_window.verification_seconds
                - overlap_window.verification_seconds
            )
            desired_origin = max(0.0, condition_origin - extension)
            if abs(desired_origin - condition_origin) > 1e-9:
                condition_origin = desired_origin
                condition = None
                replacement: list[
                    tuple[ConditioningAttributes | None, float, float]
                ] = []
                owner = condition_origin + stride
                while owner < audio_duration:
                    replacement.append((None, owner, owner))
                    owner += stride
                schedule[chunk_index + 1 :] = replacement
                next_seek = replacement[0][2] if replacement else None
                boundary = ChunkBoundary(ownership_start, next_seek)

        tracker.feed(boundary)

        seek = condition_origin
        if condition is None:
            segment_samples = int(_SEGMENT_DURATION * _SAMPLE_RATE)
            start = round(condition_origin * _SAMPLE_RATE)
            chunk = wav[:, start : start + segment_samples]
            if chunk.shape[-1] < segment_samples:
                chunk = F.pad(chunk, (0, segment_samples - chunk.shape[-1]))
            condition = self._build_conditions(chunk, instrument_group)[0]

        prompt_ids: list[int] = []
        if chunk_index > 0:
            prompt_ids = overlap_runtime.forcing_prompt_ids(
                self,
                tracker.open_keys(),
                previous_tokens,
                previous_seek,
                seek,
                resolved_window,
                max_gen_len,
                chunk_index,
                stderr_logger,
            )
        prompt = (
            torch.tensor([prompt_ids], device=self._device, dtype=torch.long)
            if prompt_ids
            else None
        )
        if not recovery_enabled:
            yield boundary

        verification_start = (
            seek + resolved_window.replay_seconds
            if resolved_window is not None
            else seek
        )
        verification_end = (
            seek + resolved_window.overlap_seconds
            if resolved_window is not None
            else seek
        )
        verification_end_shift = round(
            (verification_end - seek) * self._tokenizer.frame_rate
        )

        chunk_tokens: list[int] = []
        ended = False
        primary_match: OverlapMatch | None = None
        trigger_reason: str | None = None
        primary_steps = route_iterator(
            self._model.generate(
                prompt=prompt,
                conditions=[condition],
                max_gen_len=max_gen_len,
                use_sampling=use_sampling,
                temp=temperature,
                top_k=0,
                top_p=0.0,
                cfg_coef=cfg_coef,
                early_stop_on_token=eos_id,
                beam_size=beam_size,
                forbidden_tokens=forbidden_tokens,
            ),
            stdout_logger,
        )
        primary_generation = MonitoredGeneration(
            primary_steps,
            eos_id=eos_id,
            vocab=self._tokenizer._vocab,
            mode=anomaly_mode,
            config=anomaly_config,
            prompt_tokens=len(prompt_ids),
            allow_periodic_recovery=False,
        )
        for monitored in primary_generation:
            token = monitored.token
            chunk_tokens.append(token)
            event = monitored.event
            if monitored.decision.action == "request_recovery":
                trigger_reason = monitored.decision.trigger_reason
                break
            if (
                recovery_enabled
                and chunk_index > 0
                and resolved_window is not None
                and primary_match is None
                and event.type == "shift"
                and event.value >= verification_end_shift
            ):
                primary_match = overlap_runtime.match_verification(
                    self,
                    previous_tokens,
                    previous_seek,
                    chunk_tokens,
                    seek,
                    verification_start,
                    verification_end,
                )
                if verification_requests_recovery(primary_match):
                    trigger_reason = "low_overlap_verification"
                    break
            if not recovery_enabled:
                tracker.feed(token)
                yield token
        ended = primary_generation.ended

        selected_tokens = chunk_tokens
        if primary_match is None:
            primary_match = (
                overlap_runtime.match_verification(
                    self,
                    previous_tokens,
                    previous_seek,
                    chunk_tokens,
                    seek,
                    verification_start,
                    verification_end,
                )
                if chunk_index > 0 and resolved_window is not None
                else match_note_events([], [])
            )
        if (
            trigger_reason is None
            and recovery_enabled
            and chunk_index > 0
            and resolved_window is not None
            and verification_requests_recovery(primary_match)
        ):
            trigger_reason = "low_overlap_verification"
        recovery_event: RecoveryDiagnosticsEvent | None = None
        if recovery_enabled and trigger_reason is not None:
            seed = derive_recovery_seed(recovery_seed, chunk_index, 0)
            shifted_seek = max(0.0, seek - recovery_shift_seconds)
            shifted_start = round(shifted_seek * _SAMPLE_RATE)
            segment_samples = int(_SEGMENT_DURATION * _SAMPLE_RATE)
            shifted_chunk = wav[:, shifted_start : shifted_start + segment_samples]
            if shifted_chunk.shape[-1] < segment_samples:
                shifted_chunk = F.pad(
                    shifted_chunk,
                    (0, segment_samples - shifted_chunk.shape[-1]),
                )
            shifted_condition = self._build_conditions(
                shifted_chunk,
                instrument_group,
            )[0]
            shifted_open = overlap_runtime.open_keys_at(
                self,
                previous_tokens,
                previous_seek,
                shifted_seek,
            )
            extended_replay = overlap_runtime.note_events_in_range(
                self,
                previous_tokens,
                previous_seek,
                shifted_seek,
                verification_start,
            )
            shifted_prompt_ids = self._tokenizer.overlap_prompt_token_ids(
                shifted_open,
                extended_replay,
                shifted_seek,
            )
            secondary_condition = condition
            secondary_candidate_model = self
            secondary_name = "new_seed"
            secondary_sampling = True
            secondary_forbidden_tokens = forbidden_tokens
            external_secondary: SecondaryRecoveryResult | None = None
            if secondary_recovery_runner is not None:
                secondary_chunk = shifted_chunk if secondary_recovery_shifted else None
                secondary_prompt_ids = (
                    shifted_prompt_ids if secondary_recovery_shifted else prompt_ids
                )
                secondary_seek = shifted_seek if secondary_recovery_shifted else seek
                if secondary_chunk is None:
                    normal_start = round(seek * _SAMPLE_RATE)
                    secondary_chunk = wav[
                        :, normal_start : normal_start + segment_samples
                    ]
                    if secondary_chunk.shape[-1] < segment_samples:
                        secondary_chunk = F.pad(
                            secondary_chunk,
                            (0, segment_samples - secondary_chunk.shape[-1]),
                        )
                external_secondary = secondary_recovery_runner(
                    SecondaryRecoveryRequest(
                        audio_chunk=secondary_chunk.detach().cpu(),
                        prompt_ids=tuple(secondary_prompt_ids),
                        instrument_group=instrument_group,
                        forbidden_token_ids=(
                            tuple(int(token) for token in forbidden_tokens.tolist())
                            if forbidden_tokens is not None
                            else ()
                        ),
                        max_gen_len=max_gen_len,
                        temperature=temperature,
                        cfg_coef=cfg_coef,
                        expected_eos_id=eos_id,
                        expected_frame_rate=self._tokenizer.frame_rate,
                        expected_vocab=tuple(self._tokenizer._vocab),
                    )
                )
                if external_secondary is not None:
                    secondary_name = "secondary_model"
                    secondary_sampling = False
            elif recovery_model_loader is not None:
                if secondary_model is None:
                    secondary_model = recovery_model_loader()
                    try:
                        type(self)._validate_recovery_model(
                            self,
                            secondary_model,
                        )
                    except Exception:
                        primary_generation.close()
                        raise
                normal_start = round(seek * _SAMPLE_RATE)
                normal_chunk = wav[:, normal_start : normal_start + segment_samples]
                if normal_chunk.shape[-1] < segment_samples:
                    normal_chunk = F.pad(
                        normal_chunk,
                        (0, segment_samples - normal_chunk.shape[-1]),
                    )
                secondary_condition = secondary_model._build_conditions(
                    normal_chunk,
                    instrument_group,
                )[0]
                secondary_candidate_model = secondary_model
                secondary_name = "secondary_model"
                secondary_sampling = False
                if forbidden_tokens is not None:
                    secondary_forbidden_tokens = forbidden_tokens.to(
                        secondary_model._device
                    )
            candidate_specs = [
                (
                    "shifted_replay",
                    shifted_prompt_ids,
                    shifted_condition,
                    shifted_seek,
                    self,
                    True,
                    forbidden_tokens,
                ),
            ]
            if external_secondary is None:
                candidate_specs.append(
                    (
                        secondary_name,
                        prompt_ids,
                        secondary_condition,
                        seek,
                        secondary_candidate_model,
                        secondary_sampling,
                        secondary_forbidden_tokens,
                    )
                )
            candidate_tokens: dict[str, list[int]] = {}
            candidate_diagnostics_by_name = {}
            candidate_origins: dict[str, float] = {}
            candidate_steps = {}
            candidate_prompt_lengths: dict[str, int] = {}
            candidate_ended_by_name: dict[str, bool] = {}
            candidate_abort_reasons: dict[str, str | None] = {}
            candidate_reached_checkpoints: dict[str, bool] = {}
            for (
                name,
                candidate_prompt_ids,
                candidate_condition,
                candidate_seek,
                candidate_model,
                candidate_sampling,
                candidate_forbidden_tokens,
            ) in candidate_specs:
                candidate_prompt = torch.tensor(
                    [candidate_prompt_ids],
                    device=candidate_model._device,
                    dtype=torch.long,
                )
                tokens: list[int] = []
                candidate_ended = False
                candidate_abort_reason: str | None = None
                candidate_reached_checkpoint = False
                generator = (
                    make_recovery_generator(candidate_model._device, seed)
                    if candidate_sampling
                    else None
                )
                steps = route_iterator(
                    candidate_model._model.generate(
                        prompt=candidate_prompt,
                        conditions=[candidate_condition],
                        max_gen_len=max_gen_len,
                        use_sampling=candidate_sampling,
                        temp=temperature,
                        top_k=0,
                        top_p=0.0,
                        cfg_coef=cfg_coef,
                        early_stop_on_token=eos_id,
                        beam_size=1,
                        forbidden_tokens=candidate_forbidden_tokens,
                        generator=generator,
                    ),
                    stdout_logger,
                )
                generation = MonitoredGeneration(
                    steps,
                    eos_id=eos_id,
                    vocab=self._tokenizer._vocab,
                    mode="recovery",
                    prompt_tokens=len(candidate_prompt_ids),
                )
                verification_checkpoint_shift = round(
                    (verification_end - candidate_seek) * self._tokenizer.frame_rate
                )
                for monitored in generation:
                    token = monitored.token
                    tokens.append(token)
                    decision = monitored.decision
                    if decision.action == "request_recovery":
                        candidate_abort_reason = decision.trigger_reason
                        break
                    event = self._tokenizer._vocab[token]
                    if (
                        event.type == "shift"
                        and event.value >= verification_checkpoint_shift
                    ):
                        candidate_reached_checkpoint = True
                        break
                candidate_ended = generation.ended
                candidate_tokens[name] = tokens
                candidate_origins[name] = candidate_seek
                candidate_steps[name] = generation
                candidate_prompt_lengths[name] = len(candidate_prompt_ids)
                candidate_ended_by_name[name] = candidate_ended
                candidate_abort_reasons[name] = candidate_abort_reason
                candidate_reached_checkpoints[name] = candidate_reached_checkpoint
                candidate_diagnostics_by_name[name] = evaluate_candidate(
                    name,
                    tokens,
                    len(candidate_prompt_ids),
                    candidate_ended,
                    self._tokenizer._vocab,
                    verification_match=overlap_runtime.match_verification(
                        self,
                        previous_tokens,
                        previous_seek,
                        tokens,
                        candidate_seek,
                        verification_start,
                        verification_end,
                    ),
                    allow_missing_eos=(
                        candidate_abort_reason is None and candidate_reached_checkpoint
                    ),
                    forced_invalid_reason=candidate_abort_reason,
                    model_name=getattr(
                        candidate_model,
                        "_model_name",
                        "primary",
                    ),
                    sampling=candidate_sampling,
                    condition_seek_time=candidate_seek,
                )

            if external_secondary is not None:
                name = "secondary_model"
                tokens = list(external_secondary.tokens)
                candidate_tokens[name] = tokens
                candidate_origins[name] = secondary_seek
                candidate_prompt_lengths[name] = len(secondary_prompt_ids)
                candidate_ended_by_name[name] = external_secondary.emitted_eos
                candidate_abort_reasons[name] = None
                candidate_reached_checkpoints[name] = True
                candidate_diagnostics_by_name[name] = evaluate_candidate(
                    name,
                    tokens,
                    len(secondary_prompt_ids),
                    external_secondary.emitted_eos,
                    self._tokenizer._vocab,
                    verification_match=overlap_runtime.match_verification(
                        self,
                        previous_tokens,
                        previous_seek,
                        tokens,
                        secondary_seek,
                        verification_start,
                        verification_end,
                    ),
                    model_name=external_secondary.model_name,
                    sampling=False,
                    condition_seek_time=secondary_seek,
                )

            candidate_names = ["shifted_replay", secondary_name]

            candidate_diagnostics = list(candidate_diagnostics_by_name.values())
            try:
                recovery_order = sorted(
                    (
                        candidate
                        for candidate in candidate_diagnostics
                        if candidate.structural_valid
                    ),
                    key=lambda candidate: (
                        candidate.verification_match.score
                        if candidate.verification_match.score is not None
                        else -1.0
                    ),
                    reverse=True,
                )
                primary_score = primary_match.score
                recovery_order = [
                    candidate
                    for candidate in recovery_order
                    if candidate.verification_match.score is not None
                    and (
                        primary_score is None
                        or candidate.verification_match.score > primary_score
                    )
                ]
                selected_name = None
                selection_reason = "recovery_not_better_than_primary"
                for checkpoint_candidate in recovery_order[:1]:
                    name = checkpoint_candidate.name
                    tokens = candidate_tokens[name]
                    candidate_ended = candidate_ended_by_name[name]
                    candidate_abort_reason = candidate_abort_reasons[name]
                    if not candidate_ended and candidate_abort_reason is None:
                        for monitored in candidate_steps[name]:
                            token = monitored.token
                            tokens.append(token)
                            decision = monitored.decision
                            if decision.action == "request_recovery":
                                candidate_abort_reason = decision.trigger_reason
                                break
                        candidate_ended = candidate_steps[name].ended
                    candidate_ended_by_name[name] = candidate_ended
                    candidate_abort_reasons[name] = candidate_abort_reason
                    final_diagnostic = evaluate_candidate(
                        name,
                        tokens,
                        candidate_prompt_lengths[name],
                        candidate_ended,
                        self._tokenizer._vocab,
                        verification_match=(checkpoint_candidate.verification_match),
                        forced_invalid_reason=candidate_abort_reason,
                        model_name=checkpoint_candidate.model_name,
                        sampling=checkpoint_candidate.sampling,
                        condition_seek_time=(checkpoint_candidate.condition_seek_time),
                    )
                    candidate_diagnostics_by_name[name] = final_diagnostic
                    if final_diagnostic.structural_valid:
                        selected_name = name
                        selection_reason = "highest_verification_score"
                        break

                if selected_name is None:
                    if not ended:
                        for monitored in primary_generation:
                            chunk_tokens.append(monitored.token)
                        ended = primary_generation.ended
                    primary = evaluate_candidate(
                        "primary",
                        chunk_tokens,
                        len(prompt_ids),
                        ended,
                        self._tokenizer._vocab,
                        verification_match=primary_match,
                        allow_missing_eos=no_eos_is_ok,
                    )
                    candidate_diagnostics.append(primary)
                    if primary.structural_valid:
                        selected_name = "primary"
                        selected_tokens = chunk_tokens
                    else:
                        raise RuntimeError("primary recovery fallback is invalid")
                    selected_origin = seek
                else:
                    selected_tokens = candidate_tokens[selected_name]
                    selected_origin = candidate_origins[selected_name]
                for name in candidate_names:
                    if (
                        name != selected_name
                        and candidate_reached_checkpoints[name]
                        and not candidate_ended_by_name[name]
                        and candidate_abort_reasons[name] is None
                    ):
                        checkpoint = candidate_diagnostics_by_name[name]
                        candidate_diagnostics_by_name[name] = evaluate_candidate(
                            name,
                            candidate_tokens[name],
                            candidate_prompt_lengths[name],
                            False,
                            self._tokenizer._vocab,
                            verification_match=checkpoint.verification_match,
                            forced_invalid_reason=("not_resumed_after_checkpoint"),
                            model_name=checkpoint.model_name,
                            sampling=checkpoint.sampling,
                            condition_seek_time=(checkpoint.condition_seek_time),
                        )
                candidate_diagnostics = [
                    candidate_diagnostics_by_name[name] for name in candidate_names
                ] + [
                    candidate
                    for candidate in candidate_diagnostics
                    if candidate.name == "primary"
                ]
                for name, steps in candidate_steps.items():
                    if name != selected_name:
                        close_candidate = getattr(steps, "close", None)
                        if close_candidate is not None:
                            close_candidate()
                if selected_name != "primary":
                    primary_generation.close()
                selected_reference_tokens = selected_tokens
                selected_reference_origin = selected_origin
                selected_reference_end = min(
                    selected_origin + _SEGMENT_DURATION,
                    wav.shape[-1] / _SAMPLE_RATE,
                )
                ownership_end = min(
                    next_seek or audio_duration,
                    selected_reference_end,
                )
                selected_tokens = overlap_runtime.canonicalize_tokens(
                    self,
                    selected_tokens,
                    selected_origin,
                    ownership_start,
                    ownership_end,
                )
                ended = candidate_ended_by_name.get(selected_name, ended)
            except RuntimeError as recovery_error:
                if not ended:
                    for monitored in primary_generation:
                        token = monitored.token
                        chunk_tokens.append(token)
                    ended = primary_generation.ended
                primary = evaluate_candidate(
                    "primary",
                    chunk_tokens,
                    len(prompt_ids),
                    ended,
                    self._tokenizer._vocab,
                    verification_match=primary_match,
                    allow_missing_eos=no_eos_is_ok,
                )
                candidate_diagnostics.append(primary)
                if not primary.structural_valid:
                    raise RuntimeError(
                        f"chunk {chunk_index} recovery produced no valid candidate"
                    ) from recovery_error
                selected_name = "primary"
                selection_reason = "recovery_candidates_invalid_primary_fallback"
                selected_tokens = chunk_tokens
            recovery_event = RecoveryDiagnosticsEvent(
                chunk_index=chunk_index,
                seek_time=ownership_start,
                trigger_reason=trigger_reason,
                trigger_token_index=len(chunk_tokens) - len(prompt_ids),
                base_seed=recovery_seed,
                derived_seed=seed,
                attempt=0,
                execution="sequential",
                trigger_match=primary_match,
                candidates=tuple(candidate_diagnostics),
                selected_candidate=selected_name,
                selection_reason=selection_reason,
            )

        # Preserve condition-relative tokens for the next forcing prompt, but
        # emit only the portion owned by this chunk on the canonical timeline.
        if selected_reference_tokens is None:
            selected_reference_tokens = selected_tokens
            selected_reference_origin = condition_origin
            selected_reference_end = min(
                condition_origin + _SEGMENT_DURATION,
                audio_duration,
            )
            selected_tokens = overlap_runtime.canonicalize_tokens(
                self,
                selected_tokens,
                condition_origin,
                ownership_start,
                min(next_seek or audio_duration, selected_reference_end),
            )

        # A shifted winner cannot own beyond its condition. Replace every
        # remaining fixed-grid entry with a new schedule rooted at coverage_end.
        # The first condition reaches one overlap backward for forcing; later
        # entries advance by the normal stride and return to condition==owner.
        if (
            recovery_enabled
            and selected_reference_origin is not None
            and selected_reference_origin != condition_origin
            and selected_reference_end is not None
            and next_seek is not None
            and selected_reference_end < next_seek + (
                overlap_window.overlap_seconds if overlap_window is not None else 0.0
            )
        ):
            overlap_seconds = (
                overlap_window.overlap_seconds if overlap_window is not None else 0.0
            )
            first_owner = selected_reference_end
            first_origin = max(0.0, first_owner - overlap_seconds)
            replacement: list[tuple[ConditioningAttributes | None, float, float]] = [
                (None, first_origin, first_owner)
            ]
            origin = first_origin + stride
            while origin < audio_duration:
                replacement.append((None, origin, origin))
                origin += stride
            schedule[chunk_index + 1 :] = replacement
            next_seek = first_owner
            boundary = ChunkBoundary(ownership_start, next_seek)
            (stderr_logger or logging.getLogger("muscriptor.stderr")).info(
                "[muscriptor] recovery reflow: next condition %.2f-%.2fs; "
                "ownership starts %.2fs",
                first_origin,
                min(first_origin + _SEGMENT_DURATION, audio_duration),
                first_owner,
            )

        if recovery_enabled:
            yield boundary
            for token in selected_tokens:
                tracker.feed(token)
                yield token

        if not ended:
            message = (
                f"chunk {chunk_index} (seek={seek:.1f}s) did not emit EOS "
                f"within {max_gen_len} tokens"
            )
            if no_eos_is_ok:
                if stderr_logger is None:
                    warnings.warn(message, RuntimeWarning, stacklevel=2)
                else:
                    stderr_logger.warning(message)
            else:
                raise RuntimeError(
                    message + " (this is only raised under --strict-eos)"
                )

        if recovery_event is not None:
            yield recovery_event

        if anomaly_mode != "off":
            yield GenerationAnomalyEvent(
                chunk_index=chunk_index,
                seek_time=ownership_start,
                summary=primary_generation.finalize(),
            )

        if chunk_index > 0 and resolved_window is not None:
            yield OverlapDiagnosticsEvent(
                chunk_index=chunk_index,
                seek_time=ownership_start,
                condition_origin=condition_origin,
                overlap_seconds=resolved_window.overlap_seconds,
                replay_seconds=resolved_window.replay_seconds,
                verification_seconds=resolved_window.verification_seconds,
                match=overlap_runtime.match_verification(
                    self,
                    previous_tokens,
                    previous_seek,
                    selected_reference_tokens or selected_tokens,
                    (
                        selected_reference_origin
                        if selected_reference_origin is not None
                        else seek
                    ),
                    verification_start,
                    verification_end,
                ),
            )

        reference_tokens = selected_reference_tokens or selected_tokens
        reference_seek = (
            selected_reference_origin
            if selected_reference_origin is not None
            else seek
        )
        previous_tokens = reference_tokens
        previous_seek = reference_seek
        ownership_end = next_seek or audio_duration
        progress_completed = max(
            progress_completed,
            min(total, math.ceil(ownership_end / stride)),
        )
        yield ProgressEvent(completed=progress_completed, total=total)
        chunk_index += 1
