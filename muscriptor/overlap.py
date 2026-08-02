"""Fixed-window overlap configuration and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

from muscriptor.tokenizer.notes import NoteEvent


@dataclass(frozen=True)
class OverlapWindow:
    """Resolved overlap split for sequential five-second windows."""

    overlap_seconds: float = 1.0
    replay_seconds: float = 0.6
    verification_seconds: float = 0.4
    strategy: str = "fixed"

    def __post_init__(self) -> None:
        if self.strategy != "fixed":
            raise ValueError("only the fixed overlap strategy is supported")
        if not 0 <= self.verification_seconds < self.overlap_seconds < 5:
            raise ValueError(
                "overlap window must satisfy "
                "0 <= verification_seconds < overlap_seconds < 5"
            )
        expected_replay = self.overlap_seconds - self.verification_seconds
        if (
            self.replay_seconds <= 0
            or abs(self.replay_seconds - expected_replay) > 1e-9
        ):
            raise ValueError(
                "replay_seconds must be positive and equal "
                "overlap_seconds - verification_seconds"
            )

    @property
    def stride_seconds(self) -> float:
        return 5.0 - self.overlap_seconds


DEFAULT_OVERLAP_WINDOW = OverlapWindow()


@dataclass(frozen=True)
class OverlapMatch:
    reference_events: int
    candidate_events: int
    matched_events: int
    precision: float | None
    recall: float | None
    f1: float | None
    informative: bool


@dataclass(frozen=True)
class OverlapDiagnosticsEvent:
    """Diagnostics-only agreement for one generated verification suffix."""

    chunk_index: int
    seek_time: float
    overlap_seconds: float
    replay_seconds: float
    verification_seconds: float
    match: OverlapMatch


def match_note_events(
    reference: list[NoteEvent],
    candidate: list[NoteEvent],
    *,
    tolerance_seconds: float = 0.05,
) -> OverlapMatch:
    """One-to-one event F1 with instrument/pitch/type identity and time tolerance."""
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")

    unmatched = set(range(len(candidate)))
    matched = 0
    for expected in reference:
        choices = [
            index
            for index in unmatched
            if _same_event(expected, candidate[index])
            and abs(expected.time - candidate[index].time) <= tolerance_seconds
        ]
        if not choices:
            continue
        best = min(
            choices, key=lambda index: abs(expected.time - candidate[index].time)
        )
        unmatched.remove(best)
        matched += 1

    reference_count = len(reference)
    candidate_count = len(candidate)
    informative = bool(reference_count or candidate_count)
    precision = matched / candidate_count if candidate_count else 0.0
    recall = matched / reference_count if reference_count else 0.0
    f1 = (
        None
        if not informative
        else (
            0.0
            if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
    )
    if not informative:
        precision = None
        recall = None
    return OverlapMatch(
        reference_events=reference_count,
        candidate_events=candidate_count,
        matched_events=matched,
        precision=precision,
        recall=recall,
        f1=f1,
        informative=informative,
    )


def _same_event(left: NoteEvent, right: NoteEvent) -> bool:
    return (
        left.is_drum == right.is_drum
        and left.program == right.program
        and left.pitch == right.pitch
        and left.velocity == right.velocity
    )
