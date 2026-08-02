"""Beat-grid detection, for writing real tempo and time signatures into MIDI."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Used to detect songs that don't have a constant tempo (don't use a metronome)
MAX_TEMPO_RESIDUAL = 0.05

# Fraction of bars that must agree on a beats-per-bar count to write a time
# signature. Trackers that lose the meter spread their downbeats across several
# spacings, and a wrong time signature is worse than none.
MIN_METER_AGREEMENT = 0.9

MIN_BEATS = 8
MIN_EVENT_SPACING = 0.5

MAX_GRID_OUTLIER_DISTANCE = 0.25
MAX_GRID_OUTLIER_FRACTION = 0.05
GRID_FIT_ITERATIONS = 4
# Marker text prefix recording how far notes were delayed to align bar lines,
# so `/auralize` can line the synthesis back up with the original audio.
BAR_OFFSET_MARKER = "muscriptor:bar_offset="


class BeatDetectionError(RuntimeError):
    """No usable beat grid, optionally with a rejected tempo fit."""

    def __init__(self, message: str, *, fit: TempoFit | None = None):
        super().__init__(message)
        self.fit = fit


@dataclass(frozen=True)
class TempoFit:
    bpm: float
    residual_seconds: float
    outlier_fraction: float
    beat_count: int

# What to do when the tempo can't be detected: True raises, False doesn't even
# try (the escape hatch for songs the detector gets wrong), and "best-effort"
# warns and falls back to the placeholder tempo.
TempoDetection = bool | Literal["best-effort"]


def read_bar_offset(midi) -> float:
    """Seconds of bar-alignment delay recorded in a MidiFile, 0.0 if absent."""
    for track in midi.tracks:
        for msg in track:
            if msg.type == "marker" and msg.text.startswith(BAR_OFFSET_MARKER):
                try:
                    return float(msg.text.removeprefix(BAR_OFFSET_MARKER))
                except ValueError:
                    return 0.0
    return 0.0


@dataclass
class BeatGrid:
    """A constant-tempo beat grid detected from audio."""

    bpm: float
    # None when the meter could not be determined; write no time signature.
    beats_per_bar: int | None
    # Time of the first detected bar line, in seconds.
    first_downbeat: float
    residual_seconds: float = 0.0
    beat_count: int = 0
    downbeat_count: int = 0
    coverage_ratio: float = 0.0
    meter_agreement: float | None = None
    outlier_fraction: float = 0.0

    @property
    def bar_seconds(self) -> float | None:
        if self.beats_per_bar is None:
            return None
        return self.beats_per_bar * 60.0 / self.bpm

    def bar_offset(self) -> float:
        """Seconds to delay every note so bar lines land on downbeats.

        MIDI has no pickup measure: bar 1 starts at tick 0, so the only way to
        put a bar line on the first downbeat is to shift the music later. Always
        a forward shift, keeping ticks non-negative and dropping no notes; the
        leading partial bar holds whatever preceded the first downbeat.
        """
        bar = self.bar_seconds
        if bar is None:
            return 0.0
        return (bar - self.first_downbeat % bar) % bar


def _deduplicate_events(events: np.ndarray, period: float) -> np.ndarray:
    """Drop detections too close together to represent distinct events."""
    if len(events) < 2:
        return events
    kept = [float(events[0])]
    for event in events[1:]:
        if float(event) - kept[-1] >= MIN_EVENT_SPACING * period:
            kept.append(float(event))
    return np.asarray(kept)


def _musical_beat_numbers(beats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return cleaned beat times and indices that preserve missing beats."""
    period = float(np.median(np.diff(beats)))
    cleaned = _deduplicate_events(beats, period)
    intervals = np.diff(cleaned)
    steps = np.maximum(1, np.rint(intervals / period).astype(int))
    numbers = np.concatenate(([0], np.cumsum(steps)))
    return cleaned, numbers


def fit_tempo(beats: np.ndarray) -> TempoFit:
    """Least-squares tempo over cleaned musical beat numbers.

    Returns (bpm, residual RMS in seconds). Close duplicate detections are
    removed and long intervals advance by multiple beat numbers. This prevents
    one inserted or missing detection from shifting every later beat index.
    """
    cleaned, numbers = _musical_beat_numbers(beats)
    inliers = np.ones(len(cleaned), dtype=bool)
    for _ in range(GRID_FIT_ITERATIONS):
        slope, intercept = np.polyfit(numbers[inliers], cleaned[inliers], 1)
        residual = cleaned - (intercept + slope * numbers)
        inliers = np.abs(residual) <= MAX_GRID_OUTLIER_DISTANCE * slope

    slope, intercept = np.polyfit(numbers[inliers], cleaned[inliers], 1)
    residual = cleaned - (intercept + slope * numbers)
    outlier_fraction = 1.0 - float(np.mean(inliers))
    if outlier_fraction > MAX_GRID_OUTLIER_FRACTION:
        measured_residual = float(residual.std())
    else:
        measured_residual = float(residual[inliers].std())
    return TempoFit(
        bpm=60.0 / float(slope),
        residual_seconds=measured_residual,
        outlier_fraction=outlier_fraction,
        beat_count=len(cleaned),
    )


def infer_meter(
    beats: np.ndarray,
    downbeats: np.ndarray,
) -> tuple[int | None, float | None]:
    """Return the dominant downbeat spacing and its agreement ratio."""
    if len(downbeats) < 3 or len(beats) < 2:
        return None, None
    beat = float(np.median(np.diff(beats)))
    cleaned_downbeats = _deduplicate_events(downbeats, beat)
    counts = np.round(np.diff(cleaned_downbeats) / beat).astype(int)
    counts = counts[counts >= 2]
    if not len(counts):
        return None, None
    values, tally = np.unique(counts, return_counts=True)
    best = int(tally.argmax())
    agreement = float(tally[best] / len(counts))
    return int(values[best]), agreement


def infer_beats_per_bar(
    beats: np.ndarray,
    downbeats: np.ndarray,
    min_agreement: float = MIN_METER_AGREEMENT,
) -> int | None:
    """Beats per bar from downbeat spacing, or None if the bars disagree.

    Only measures how far apart the downbeats are; it cannot tell whether the
    downbeats themselves are on the right beat. Note that a tracker that
    subdivides the bar wrongly (reporting two beats per bar for music in 3/4)
    can still be self-consistent here, which is why this stays conservative.
    """
    meter, agreement = infer_meter(beats, downbeats)
    return meter if agreement is None or agreement >= min_agreement else None


def detect_grid(
    wav: torch.Tensor, sr: int, checkpoint: str = "final0", device: str = "cpu"
) -> BeatGrid:
    """Detect a constant-tempo beat grid.

    Args:
        wav: Audio as [C, T] (this repo's convention), float32.
        sr: Sample rate of `wav`; beat_this resamples internally.
        checkpoint: beat_this checkpoint name. "final0" over "small0": the small
            model emits spurious beats before the first downbeat, which shifts
            the bar offset by a beat or two.
        device: Torch device for the beat model.

    Raises BeatDetectionError when the audio is too short or the beats do not
    fit a constant tempo. An unclear meter is not fatal: the BeatGrid comes back
    with beats_per_bar=None, since tempo alone is worth writing.
    """
    # Imported here, not at module scope: beat_this pulls in torchaudio and soxr,
    # which would slow every CLI invocation that never transcribes anything.
    from beat_this.inference import Audio2Beats

    # This triggers an error in beat_this so report as BeatDetectionError directly
    min_duration_s = 1.0
    if wav.shape[-1] < min_duration_s * sr:
        raise BeatDetectionError(
            f"Audio is {wav.shape[-1] / sr:.2f}s long, too short to detect a tempo"
        )

    signal = wav.mean(dim=0).detach().cpu().numpy()  # beat_this wants mono, 1-D
    # Returns (beats, downbeats) despite beat_this's own File2File unpacking
    # them the other way round.
    beats, downbeats = Audio2Beats(
        checkpoint_path=checkpoint, device=device, dbn=False
    )(signal, sr)

    beats = np.asarray(beats, dtype=float)
    downbeats = np.asarray(downbeats, dtype=float)
    if len(beats) < MIN_BEATS:
        raise BeatDetectionError(
            f"Only {len(beats)} beats detected, need at least {MIN_BEATS}"
        )

    fit = fit_tempo(beats)
    beat_seconds = 60.0 / fit.bpm
    if fit.residual_seconds > MAX_TEMPO_RESIDUAL * beat_seconds:
        raise BeatDetectionError(
            f"The recording has no fixed tempo (beats deviate {fit.residual_seconds * 1000:.0f} ms "
            f"RMS from a constant {fit.bpm:.1f} BPM)",
            fit=fit,
        )

    beats_per_bar, meter_agreement = infer_meter(beats, downbeats)
    if meter_agreement is not None and meter_agreement < MIN_METER_AGREEMENT:
        beats_per_bar = None
    first_downbeat = float(downbeats[0]) if len(downbeats) else float(beats[0])
    logger.info(
        "detected %.3f BPM, %s, first downbeat %.3fs (beat residual %.1f ms)",
        fit.bpm,
        f"{beats_per_bar}/4" if beats_per_bar else "meter unknown",
        first_downbeat,
        fit.residual_seconds * 1000,
    )
    duration_seconds = wav.shape[-1] / sr
    coverage_ratio = (float(beats[-1]) - float(beats[0])) / duration_seconds
    return BeatGrid(
        bpm=fit.bpm,
        beats_per_bar=beats_per_bar,
        first_downbeat=first_downbeat,
        residual_seconds=fit.residual_seconds,
        beat_count=fit.beat_count,
        downbeat_count=len(_deduplicate_events(downbeats, beat_seconds)),
        coverage_ratio=float(np.clip(coverage_ratio, 0.0, 1.0)),
        meter_agreement=meter_agreement,
        outlier_fraction=fit.outlier_fraction,
    )
