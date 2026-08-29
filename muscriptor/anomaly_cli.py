"""Standalone real-generation anomaly trace CLI."""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from muscriptor.events import ProgressEvent
from muscriptor.generation_anomaly import GenerationAnomalyEvent
from muscriptor.recovery import RecoveryDiagnosticsEvent
from muscriptor.tokenizer.mt3 import resolve_instrument_names
from muscriptor.transcription_model import TranscriptionModel


def event_records(event: object) -> Iterator[dict[str, object]]:
    """Expand chunk summaries into one streaming record per monitor poll."""
    if isinstance(event, ProgressEvent):
        yield {"type": "progress", **dataclasses.asdict(event)}
    elif isinstance(event, GenerationAnomalyEvent):
        for index, metrics in enumerate(event.summary.poll_metrics):
            yield {
                "type": "anomaly_poll",
                "chunk_index": event.chunk_index,
                "seek_time": event.seek_time,
                "poll_index": index,
                "metrics": dataclasses.asdict(metrics),
            }
        yield {"type": "generation_anomaly", **dataclasses.asdict(event)}
    elif isinstance(event, RecoveryDiagnosticsEvent):
        yield {"type": "recovery_diagnostics", **dataclasses.asdict(event)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run MuScriptor generation and emit JSONL anomaly polls, triggers, "
            "and recovery decisions without writing MIDI"
        )
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype")
    parser.add_argument("--instruments")
    parser.add_argument("--recovery-seed", type=int, default=0)
    parser.add_argument("--disable-overlap-detection", action="store_true")
    parser.add_argument("--disable-recovery", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser


def _instrument_names(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return resolve_instrument_names(part.strip() for part in value.split(","))


def _write_records(records: Iterable[dict[str, object]], output: Path | None) -> None:
    handle = output.open("w", encoding="utf-8") if output is not None else None
    try:
        for record in records:
            line = json.dumps(record, ensure_ascii=False)
            if handle is None:
                print(line, flush=True)
            else:
                handle.write(line + "\n")
                handle.flush()
    finally:
        if handle is not None:
            handle.close()


def main() -> None:
    args = _parser().parse_args()
    if not args.audio.is_file():
        raise SystemExit(f"audio file not found: {args.audio}")
    if args.recovery_seed < 0:
        raise SystemExit("--recovery-seed must be non-negative")
    device = None if args.device == "auto" else args.device
    model = TranscriptionModel.load_model(
        weights_path=args.model,
        device=device,
        dtype=args.dtype,
    )
    events = model.transcribe(
        args.audio,
        instruments=_instrument_names(args.instruments),
        anomaly_detection=True,
        overlap_detection=not args.disable_overlap_detection,
        recovery=not args.disable_recovery,
        recovery_seed=args.recovery_seed,
    )
    _write_records(
        (record for event in events for record in event_records(event)),
        args.output,
    )


if __name__ == "__main__":
    main()
