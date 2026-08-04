"""Standalone anomaly trace record tests."""

from muscriptor.anomaly_cli import event_records
from muscriptor.generation_anomaly import (
    AnomalyMetrics,
    GenerationAnomalyEvent,
    MonitorSummary,
)


def test_generation_summary_expands_poll_records_before_summary():
    metrics = AnomalyMetrics(
        generated_tokens=128,
        window_tokens=128,
        repeated_4gram_rate=1.0,
        repeated_8gram_rate=1.0,
        repeated_16gram_rate=1.0,
        unique_token_rate=0.05,
        gzip_ratio=10.0,
        tokens_since_shift=2,
        score=3.0,
    )
    event = GenerationAnomalyEvent(
        chunk_index=2,
        seek_time=8.0,
        summary=MonitorSummary(
            mode="recovery",
            generated_tokens=140,
            emitted_eos=True,
            requested_recovery=True,
            trigger_reason="periodic_mode_collapse",
            last_metrics=metrics,
            poll_metrics=(metrics,),
        ),
    )

    records = list(event_records(event))

    assert [record["type"] for record in records] == [
        "anomaly_poll",
        "generation_anomaly",
    ]
    assert records[0]["chunk_index"] == 2
    assert records[0]["metrics"]["generated_tokens"] == 128
