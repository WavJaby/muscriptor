"""Token-level overlap prompt, evidence, and ownership helpers."""

from __future__ import annotations

import logging

from muscriptor.overlap import OverlapMatch, OverlapWindow, match_note_events
from muscriptor.tokenizer.notes import DRUM_PROGRAM, NoteEvent


def forcing_prompt_ids(
    model,
    open_keys: list[tuple[int, int]],
    previous_tokens: list[int],
    previous_seek: float,
    seek: float,
    overlap_window: OverlapWindow | None,
    max_gen_len: int,
    chunk_index: int,
    stderr_logger: logging.Logger | None = None,
) -> list[int]:
    if overlap_window is None:
        prompt_ids = model._tokenizer.tie_section_token_ids(open_keys)
    else:
        replay = note_events_in_range(
            model,
            previous_tokens,
            previous_seek,
            seek,
            seek + overlap_window.replay_seconds,
        )
        prompt_ids = model._tokenizer.overlap_prompt_token_ids(open_keys, replay, seek)

    max_prompt = max_gen_len - 1
    if len(prompt_ids) <= max_prompt:
        return prompt_ids
    tie_only = model._tokenizer.tie_section_token_ids(open_keys)
    logger = stderr_logger or logging.getLogger("muscriptor.stderr")
    if len(tie_only) <= max_prompt:
        logger.warning(
            "chunk %s (seek=%.1fs): overlap prompt has %s tokens and exceeds "
            "the %s-token generation budget; using tie-only forcing",
            chunk_index,
            seek,
            len(prompt_ids),
            max_gen_len,
        )
        return tie_only
    logger.warning(
        "chunk %s (seek=%.1fs): tie prompt has %s tokens and exceeds the "
        "%s-token generation budget; generating without forcing",
        chunk_index,
        seek,
        len(tie_only),
        max_gen_len,
    )
    return []


def note_events_in_range(
    model,
    tokens: list[int],
    chunk_seek: float,
    start: float,
    end: float,
) -> list[NoteEvent]:
    """Decode raw semantic events in the half-open absolute-time range."""
    frame_rate = model._tokenizer.frame_rate
    start_tick = round(chunk_seek * frame_rate)
    tick = start_tick
    program: int | None = None
    velocity: int | None = None
    in_prologue = True
    events: list[NoteEvent] = []
    for token in tokens:
        event = model._tokenizer._vocab[token]
        if in_prologue:
            if event.type == "tie":
                in_prologue = False
            elif event.type == "program":
                program = event.value
            elif event.type == "shift":
                return []
            continue
        if event.type == "shift" and event.value > 0:
            tick = start_tick + event.value
        elif event.type == "program":
            program = event.value
        elif event.type == "velocity":
            velocity = event.value
        elif event.type == "drum":
            time = tick / frame_rate
            if start <= time < end:
                events.append(NoteEvent(True, DRUM_PROGRAM, time, 1, event.value))
        elif event.type == "pitch" and program is not None and velocity is not None:
            time = tick / frame_rate
            if start <= time < end:
                events.append(NoteEvent(False, program, time, velocity, event.value))
    return events


def open_keys_at(
    model,
    tokens: list[int],
    chunk_seek: float,
    target_time: float,
) -> list[tuple[int, int]]:
    """Return notes open immediately before an absolute target time."""
    frame_rate = model._tokenizer.frame_rate
    tick = round(chunk_seek * frame_rate)
    target_tick = round(target_time * frame_rate)
    program: int | None = None
    velocity: int | None = None
    in_prologue = True
    open_keys: set[tuple[int, int]] = set()
    for token in tokens:
        event = model._tokenizer._vocab[token]
        if in_prologue:
            if event.type == "tie":
                in_prologue = False
            elif event.type == "program":
                program = event.value
            elif event.type == "pitch" and program is not None:
                open_keys.add((program, event.value))
            continue
        if event.type == "shift" and event.value > 0:
            tick = round(chunk_seek * frame_rate) + event.value
            if tick >= target_tick:
                break
        elif event.type == "program":
            program = event.value
        elif event.type == "velocity":
            velocity = event.value
        elif event.type == "pitch" and program is not None and velocity is not None:
            key = (program, event.value)
            if velocity > 0:
                open_keys.add(key)
            else:
                open_keys.discard(key)
    return sorted(open_keys)


def match_verification(
    model,
    reference_tokens: list[int],
    reference_seek: float,
    candidate_tokens: list[int],
    candidate_seek: float,
    start: float,
    end: float,
) -> OverlapMatch:
    """Compare decoded events and sustained-note state in one interval."""
    reference = note_events_in_range(
        model,
        reference_tokens,
        reference_seek,
        start,
        end,
    )
    candidate = note_events_in_range(
        model,
        candidate_tokens,
        candidate_seek,
        start,
        end,
    )
    return match_note_events(
        reference,
        candidate,
        reference_open_start=set(
            open_keys_at(
                model,
                reference_tokens,
                reference_seek,
                start,
            )
        ),
        candidate_open_start=set(
            open_keys_at(
                model,
                candidate_tokens,
                candidate_seek,
                start,
            )
        ),
        reference_open_end=set(
            open_keys_at(
                model,
                reference_tokens,
                reference_seek,
                end,
            )
        ),
        candidate_open_end=set(
            open_keys_at(
                model,
                candidate_tokens,
                candidate_seek,
                end,
            )
        ),
    )


def resolve_overlap_window(
    model,
    reference_tokens: list[int],
    reference_seek: float,
    seek: float,
    base: OverlapWindow,
    *,
    target_evidence: int = 4,
    maximum_verification_seconds: float = 0.8,
    step_seconds: float = 0.1,
) -> OverlapWindow:
    """Extend verification backward without reducing replay history."""
    verification = base.verification_seconds
    while True:
        extension = verification - base.verification_seconds
        verification_start = seek + base.replay_seconds - extension
        verification_end = seek + base.overlap_seconds
        events = note_events_in_range(
            model,
            reference_tokens,
            reference_seek,
            verification_start,
            verification_end,
        )
        open_start = open_keys_at(
            model,
            reference_tokens,
            reference_seek,
            verification_start,
        )
        open_end = open_keys_at(
            model,
            reference_tokens,
            reference_seek,
            verification_end,
        )
        evidence = len(events) + len(open_start) + len(open_end)
        if evidence >= target_evidence or verification >= maximum_verification_seconds:
            return OverlapWindow(
                replay_seconds=base.replay_seconds,
                verification_seconds=verification,
            )
        verification = min(maximum_verification_seconds, verification + step_seconds)


def canonicalize_tokens(
    model,
    tokens: list[int],
    source_seek: float,
    output_seek: float,
    output_end: float,
) -> list[int]:
    """Rebase a shifted recovery result onto canonical chunk ownership."""
    open_keys = open_keys_at(
        model,
        tokens,
        source_seek,
        output_seek,
    )
    events = note_events_in_range(
        model,
        tokens,
        source_seek,
        output_seek,
        output_end,
    )
    return model._tokenizer.overlap_prompt_token_ids(
        open_keys,
        events,
        output_seek,
    )
