"""Tests for TranscriptionModel._generate_token_stream.

These check the streaming contract of the token stream without a real model:
a fake `generate()` yields one row (`[batch]`) per timestep and records how
many timesteps have been pulled, so we can assert that a chunk's events come
out *as soon as that chunk finishes* — before the rest of the batch is even
generated.
"""

import io
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from muscriptor.diagnostics import diagnostic_stdout, route_iterator
from muscriptor.events import ChunkBoundary, ProgressEvent
from muscriptor.model_loading import _SAMPLE_RATE, _SEGMENT_DURATION
from muscriptor.modules.conditioners import (
    ClassConditioner,
    ConditioningProvider,
    MelSpectrogramConditioner,
)
from muscriptor.tokenizer.mt3 import (
    MT3_FULL_PLUS_GROUP_NAMES,
    instrument_group_from_names,
)
from muscriptor.transcription_model import TranscriptionModel, _condition_span_bounds
from muscriptor.utils.beats import BeatDetectionError

EOS = 99


def test_transcribe_rejects_unknown_recovery_selection():
    model = SimpleNamespace(
        _resolve_batch_size=lambda batch_size, forcing: 1,
    )

    with pytest.raises(ValueError, match="invalid recovery selection policy"):
        list(
            TranscriptionModel.transcribe(
                model,
                "unused.wav",
                _recovery_selection="unknown",
            )
        )


def test_concurrent_iterators_route_nested_diagnostics_per_call():
    barrier = threading.Barrier(2)
    streams = [io.StringIO(), io.StringIO()]

    def run(index):
        logger = logging.Logger(f"test.muscriptor.nested.{index}")
        logger.addHandler(logging.StreamHandler(streams[index]))

        def values():
            barrier.wait(timeout=2)
            diagnostic_stdout("stream-%s", index)
            yield index

        return list(route_iterator(values(), logger))

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(run, range(2)))

    assert results == [[0], [1]]
    assert streams[0].getvalue().strip() == "stream-0"
    assert streams[1].getvalue().strip() == "stream-1"


def test_concurrent_transcriptions_keep_diagnostics_in_their_own_streams(
    monkeypatch,
):
    barrier = threading.Barrier(2)
    synchronizations = []

    class FakeModel:
        _device = torch.device("cpu")
        _tokenizer = SimpleNamespace(_vocab=object(), frame_rate=100.0)
        _resolve_batch_size = staticmethod(lambda batch_size, forcing: 1)
        _instrument_for_program = staticmethod(lambda program: str(program))

        @staticmethod
        def _load_wav(audio, sample_rate):
            barrier.wait(timeout=2)
            return torch.zeros((1, 16_000))

        @staticmethod
        def _build_conditions(chunk, instrument_group):
            return [object()]

        @staticmethod
        def _generate_token_stream(*args, **kwargs):
            return iter(())

        transcribe = TranscriptionModel.transcribe

    monkeypatch.setattr(
        "muscriptor.transcription_model.muscriptor.accelerator.synchronize",
        lambda: synchronizations.append(threading.get_ident()),
    )
    monkeypatch.setattr(
        "muscriptor.transcription_model.decode_model_tokens",
        lambda stream, *args, **kwargs: stream,
    )
    model = FakeModel()
    streams = [io.StringIO(), io.StringIO()]

    def stream_logger(index):
        logger = logging.getLogger(f"test.muscriptor.{index}")
        logger.handlers.clear()
        logger.propagate = False
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.StreamHandler(streams[index]))
        return logger

    loggers = [stream_logger(0), stream_logger(1)]

    def run(index):
        return list(
            model.transcribe(
                f"stem-{index}.wav",
                stdout_logger=loggers[index],
                stderr_logger=loggers[index],
            )
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(run, range(2)))

    assert results == [
        [ProgressEvent(completed=0, total=1)],
        [ProgressEvent(completed=0, total=1)],
    ]
    assert synchronizations == []
    for stream in streams:
        output = stream.getvalue()
        assert output.count("[muscriptor] load audio:") == 1
        assert output.count("[muscriptor] audio:") == 1
        assert "[muscriptor] build conditions:" not in output
        assert output.count("[muscriptor] generate total:") == 1
        assert output.count("[muscriptor] transcribe total:") == 1


def _run(batches, *, batch_size, seek_times, no_eos_is_ok=False):
    """Drive _generate_token_stream with a fake model.

    ``batches`` is one list of rows per expected ``generate()`` call; each row
    is the per-chunk token for one timestep. Returns ``(stream, pulled)`` where
    ``pulled`` grows by one entry every time the fake yields a timestep, so its
    length is how far generation has progressed.
    """
    pulled: list[list[int]] = []
    calls = iter(batches)

    def generate(**kwargs):
        for row in next(calls):
            pulled.append(row)
            yield torch.tensor(row)

    fake = SimpleNamespace(
        _model=SimpleNamespace(generate=generate),
        _tokenizer=SimpleNamespace(eos_id=EOS),
    )
    conditions = [object()] * len(seek_times)
    stream = TranscriptionModel._generate_token_stream(
        fake,
        conditions,
        seek_times,
        torch.zeros(1, round((max(seek_times) + 5.0) * 16000)),
        None,
        batch_size,
        max_gen_len=64,
        use_sampling=False,
        temperature=1.0,
        cfg_coef=2.0,
        no_eos_is_ok=no_eos_is_ok,
        # The fake tokenizer has no vocab; prelude forcing has its own tests
        # (test_prelude_forcing.py).
        prelude_forcing=False,
    )
    return stream, pulled


# ---------------------------------------------------------------------------
# Emitted as soon as possible
# ---------------------------------------------------------------------------


def test_first_chunk_streams_before_the_batch_finishes():
    # batch of 2 chunks: chunk 0 ends at row 2, chunk 1 only at row 4.
    rows = [[10, 20], [11, 21], [EOS, 22], [12, 23], [13, EOS]]
    stream, pulled = _run([rows], batch_size=2, seek_times=[0.0, 5.0])
    it = iter(stream)

    assert next(it) == ChunkBoundary(0.0, 5.0)
    assert len(pulled) == 0  # the boundary is emitted before any generation
    assert next(it) == 10
    assert len(pulled) == 1  # first token after a single timestep
    assert next(it) == 11
    # Chunk 0 is fully streamed having generated only its own timesteps —
    # chunk 1 (which finishes at row 4) has not been generated to completion.
    assert len(pulled) == 2


def test_single_chunk_streams_token_by_token():
    rows = [[10], [11], [12], [EOS]]
    stream, pulled = _run([rows], batch_size=1, seek_times=[0.0])
    it = iter(stream)

    assert next(it) == ChunkBoundary(0.0, None)
    assert len(pulled) == 0
    for expected, count in [(10, 1), (11, 2), (12, 3)]:
        assert next(it) == expected
        assert len(pulled) == count


# ---------------------------------------------------------------------------
# Ordering and buffering
# ---------------------------------------------------------------------------


def test_full_stream_order_for_a_batch():
    rows = [[10, 20], [11, 21], [EOS, 22], [12, 23], [13, EOS]]
    stream, _ = _run([rows], batch_size=2, seek_times=[0.0, 5.0])
    assert list(stream) == [
        ChunkBoundary(0.0, 5.0),
        10,
        11,
        ChunkBoundary(5.0, None),
        20,
        21,
        22,
        23,
        # End of the (only) batch: both chunks done.
        ProgressEvent(completed=2, total=2),
    ]


def test_later_chunk_finishing_first_is_buffered_until_its_turn():
    # chunk 1 hits EOS (row 1) before chunk 0 (row 3); its tokens must wait.
    rows = [[10, 20], [11, EOS], [12, 88], [EOS, 88]]
    stream, _ = _run([rows], batch_size=2, seek_times=[0.0, 5.0])
    assert list(stream) == [
        ChunkBoundary(0.0, 5.0),
        10,
        11,
        12,
        ChunkBoundary(5.0, None),
        20,
        ProgressEvent(completed=2, total=2),
    ]


def test_chunks_across_multiple_batches_stay_in_order():
    # batch_size=1 → one generate() call per chunk.
    batches = [[[10], [11], [EOS]], [[20], [EOS]]]
    stream, _ = _run(batches, batch_size=1, seek_times=[0.0, 5.0])
    assert list(stream) == [
        ChunkBoundary(0.0, 5.0),
        10,
        11,
        # batch_size=1 => a completion anchor trails each chunk.
        ProgressEvent(completed=1, total=2),
        ChunkBoundary(5.0, None),
        20,
        ProgressEvent(completed=2, total=2),
    ]


# ---------------------------------------------------------------------------
# Missing EOS
# ---------------------------------------------------------------------------


def test_missing_eos_raises_by_default():
    rows = [[10, 20], [11, 21]]  # neither chunk emits EOS
    stream, _ = _run([rows], batch_size=2, seek_times=[0.0, 5.0])
    with pytest.raises(RuntimeError, match="did not emit EOS"):
        list(stream)


def test_missing_eos_warns_and_still_emits_when_allowed():
    rows = [[10, 20], [11, 21]]
    stream, _ = _run([rows], batch_size=2, seek_times=[0.0, 5.0], no_eos_is_ok=True)
    with pytest.warns(RuntimeWarning, match="did not emit EOS"):
        events = list(stream)
    assert events == [
        ChunkBoundary(0.0, 5.0),
        10,
        11,
        ChunkBoundary(5.0, None),
        20,
        21,
        ProgressEvent(completed=2, total=2),
    ]


# ---------------------------------------------------------------------------
# Tempo detection modes
# ---------------------------------------------------------------------------


class _FakeAudio:
    """Just enough of a model for detect_beat_grid_for's mode dispatch."""

    _load_wav = staticmethod(lambda tensor, sr: tensor)
    detect_beat_grid_for = TranscriptionModel.detect_beat_grid_for


def test_detect_tempo_modes(monkeypatch):
    def boom(*args, **kwargs):
        raise BeatDetectionError("no fixed tempo")

    monkeypatch.setattr("muscriptor.transcription_model.detect_grid", boom)
    model = _FakeAudio()
    # false: never even calls the detector.
    assert model.detect_beat_grid_for((None, None), False) is None
    # best-effort: swallows the failure, no grid written.
    assert model.detect_beat_grid_for((None, None), "best-effort") is None
    # true: the caller wanted to know.
    with pytest.raises(BeatDetectionError):
        model.detect_beat_grid_for((None, None), True)


# ---------------------------------------------------------------------------
# Condition span bounds
# ---------------------------------------------------------------------------


def test_declared_condition_spans_match_a_real_maximal_condition():
    """Pin the bound a continuous session allocates from to what it encodes.

    The session sizes its shared KV and position tensors once and then admits
    hot-replacement rows against that size, so an underestimate here is an
    out-of-range index into device tensors rather than a wrong number.
    """
    provider = ConditioningProvider(
        conditioners={
            "self_wav": MelSpectrogramConditioner(
                output_dim=8,
                device="cpu",
                sample_rate=_SAMPLE_RATE,
                n_fft=2048,
                frame_rate=100,
                n_mel_bins=512,
            ),
            "instrument_group": ClassConditioner(
                num_classes=1000, output_dim=8, device="cpu"
            ),
            "dataset_name": ClassConditioner(
                num_classes=4, output_dim=8, device="cpu"
            ),
        },
        device="cpu",
    )
    attributes = TranscriptionModel._build_conditions(
        SimpleNamespace(_device=torch.device("cpu")),
        torch.zeros(1, int(_SEGMENT_DURATION * _SAMPLE_RATE)),
        instrument_group_from_names(list(MT3_FULL_PLUS_GROUP_NAMES)),
    )
    encoded = provider(provider.tokenize(attributes))

    assert {
        name: int(tensor.shape[1]) for name, (tensor, _) in encoded.items()
    } == _condition_span_bounds(SimpleNamespace(condition_provider=provider))
