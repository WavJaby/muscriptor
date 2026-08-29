"""TranscriptionModel: main user-facing entry point."""

import contextlib
import io
import logging
import math
import time
import warnings
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import muscriptor.accelerator
from muscriptor import overlap_runtime
from muscriptor.chunk_quality import ChunkQualityHistory
from muscriptor.diagnostics import route_iterator
from muscriptor.events import (
    ChunkBoundary,
    NoteEndEvent,
    NoteStartEvent,
    ProgressEvent,
    decode_model_tokens,
)
from muscriptor.generation_anomaly import (
    DEFAULT_ANOMALY_CONFIG,
    AnomalyMonitorConfig,
    GenerationAnomalyEvent,
)
from muscriptor.generation_batch import resolve_generation_requests
from muscriptor.generation_guard import HardPitchEnvelopeConfig
from muscriptor.model_loading import (
    _SAMPLE_RATE,
    _SEGMENT_DURATION,
    _build_instrument_for_program,
    _build_model,
    _model_revision,
    _remap_single_codebook_keys,
    _resolve_config,
    _resolve_source,
)
from muscriptor.models.lm import LMModel
from muscriptor.modules.conditioners import (
    ConditioningAttributes,
    WavCondition,
)
from muscriptor.overlap import (
    DEFAULT_OVERLAP_WINDOW,
    OverlapDiagnosticsEvent,
    OverlapWindow,
)
from muscriptor.recovery import (
    RecoveryDiagnosticsEvent,
)
from muscriptor.recovery_runtime import RecoverySelection, forcing_stream
from muscriptor.tokenizer.mt3 import (
    MT3_FULL_PLUS_GROUP_NAMES,
    MT3Tokenizer,
    instrument_group_from_names,
)
from muscriptor.tokenizer.notes import (
    DRUM_PROGRAM,
    Note,
    trim_overlapping_notes,
    validate_notes,
)
from muscriptor.utils.audio import load_audio, resample
from muscriptor.utils.beats import (
    BeatDetectionError,
    BeatGrid,
    TempoDetection,
    detect_grid,
)
from muscriptor.utils.download import download_if_necessary
from muscriptor.utils.midi import notes_to_midi


@contextlib.contextmanager
def _timed(
    label: str,
    store: list[tuple[str, float]] | None = None,
    stderr_logger: logging.Logger | None = None,
    *,
    device: torch.device | None = None,
):
    """Log and (optionally) record how long a block of work takes."""
    if device is not None and device.type != "cpu":
        muscriptor.accelerator.synchronize()
    t0 = time.perf_counter()
    yield
    if device is not None and device.type != "cpu":
        muscriptor.accelerator.synchronize()
    dt = time.perf_counter() - t0
    (stderr_logger or logging.getLogger("muscriptor.stderr")).info(
        "[muscriptor] %s: %.2fs",
        label,
        dt,
    )
    if store is not None:
        store.append((label, dt))


def _condition_span_bounds(model: LMModel) -> dict[str, int]:
    """Longest prefix each conditioner can contribute to one prepared row.

    `_build_conditions` is the only producer of transcription conditions and
    every term in it has an exact ceiling: the chunk is padded to
    `_SEGMENT_DURATION` before the mel window, so its frame count is constant;
    `instrument_group_from_names` emits one id per distinct named group, so the
    instrument span is bounded by the group vocabulary; `dataset_name` is always
    the null class. A continuous session sizes its shared KV and position
    tensors from this, because it allocates them once from whichever batch
    created it and then hot-replaces slots with rows conditioned on other
    instrument sets — which is the only quantity here that varies between rows.
    """
    mel = model.condition_provider.conditioners["self_wav"]
    segment_samples = int(_SEGMENT_DURATION * _SAMPLE_RATE)
    return {
        # Centred frames: one per hop, plus the window opening at sample zero.
        "self_wav": 1 + segment_samples // mel.hop_length,
        "instrument_group": len(MT3_FULL_PLUS_GROUP_NAMES),
        "dataset_name": 1,
    }


class TranscriptionModel:
    """Transcribes audio to MIDI using the muscriptor model.

    Example::

        from pathlib import Path

        model = TranscriptionModel.load_model()
        for event in model.transcribe("audio.wav"):
            print(event)

        Path("out.mid").write_bytes(model.transcribe_to_midi("audio.wav"))
    """

    def __init__(self, model: LMModel, tokenizer: MT3Tokenizer, device: torch.device):
        self._model = model
        self._tokenizer = tokenizer
        self._device = device
        self._instrument_for_program = _build_instrument_for_program(tokenizer)
        self._model_name = "unknown"

    def move_to(self, device: str | torch.device) -> None:
        """Move resident weights while preserving suspended session identity."""
        target = torch.device(device)
        self._model.to(target)
        for module in self._model.modules():
            if hasattr(module, "device"):
                module.device = target
        self._device = target

    def producer_view(self) -> "TranscriptionModel":
        """Return a weight-free view for deferred event production.

        Deferred transcription advances build audio/conditioning payloads and
        route generation events; they must not invoke model weights. Keeping a
        tokenizer/device view lets that CPU-side work continue while the
        worker lane decodes, without retaining a second weight instance or
        observing a model that the cache moved to CPU.
        """
        view = object.__new__(type(self))
        view._model = None
        view._tokenizer = self._tokenizer
        # Event/prompt preparation must stay off the accelerator. The weighted
        # scheduler model moves/encodes the returned conditions on submission.
        view._device = torch.device("cpu")
        view._instrument_for_program = self._instrument_for_program
        view._model_name = self._model_name
        return view

    @classmethod
    def load_model(
        cls,
        weights_path: str | Path | None = None,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
    ) -> "TranscriptionModel":
        """Load model weights and return a ready-to-use TranscriptionModel.

        Args:
            weights_path: A size keyword (``"small"``/``"medium"``/``"large"``)
                selecting a published HuggingFace variant, a local safetensors
                path, an ``hf://`` or ``https://`` URL, or None.  If None, the
                default ``medium`` variant is downloaded from HuggingFace.
                Remote URLs are cached under ~/.cache/muscriptor/.
            device: Torch device to use.  Defaults to the current accelerator
                (CUDA, MPS, ...) if one is available, else CPU.
            dtype: Transformer weight/compute dtype: ``"float32"``,
                ``"float16"``, ``"bfloat16"`` (or the torch dtypes). ``None``
                picks per device: float16 on MPS (halves memory traffic —
                decode is bandwidth-bound), float32 elsewhere (CUDA gets fp16
                compute via autocast instead). The conditioning pipeline
                (mel-spectrogram/class embeddings) always stays in fp32; its
                outputs are cast at the transformer boundary.
        """
        if device is None:
            device = (
                muscriptor.accelerator.current_accelerator()
                if muscriptor.accelerator.is_available()
                else torch.device("cpu")
            )
        elif isinstance(device, str):
            device = torch.device(device)

        if dtype is None:
            dtype = torch.float16 if device.type == "mps" else torch.float32
        elif isinstance(dtype, str):
            dtype = getattr(torch, dtype)

        requested_source = "medium" if weights_path is None else str(weights_path)
        source = _resolve_source(weights_path)
        weights_path = download_if_necessary(source)
        model = _build_model(device, _resolve_config(source, weights_path))
        model.eval()
        model.condition_span_bounds = _condition_span_bounds(model)

        state_dict = load_file(weights_path, device=str(device))
        state_dict = _remap_single_codebook_keys(state_dict)
        model.load_state_dict(state_dict)
        model.to(device)
        if dtype != torch.float32:
            model.to(dtype)
            # Conditioners keep fp32 numerics (log-mel of quiet passages
            # underflows in fp16); LMModel.forward casts their outputs.
            model.condition_provider.float()

        tokenizer = MT3Tokenizer(
            instrument_vocabulary="MT3_FULL_PLUS",
            max_shift_steps=1001,
        )

        loaded = cls(model=model, tokenizer=tokenizer, device=device)
        loaded._model_name = requested_source
        loaded._model_revision = _model_revision(weights_path)
        return loaded

    # ------------------------------------------------------------------
    def transcribe(
        self,
        audio: str | Path | tuple[torch.Tensor, int],
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.0,
        instruments: list[str] | None = None,
        batch_size: int | None = None,
        no_eos_is_ok: bool = True,
        beam_size: int = 1,
        prelude_forcing: bool = True,
        stdout_logger: logging.Logger | None = None,
        stderr_logger: logging.Logger | None = None,
        _overlap_window: OverlapWindow | None = None,
        anomaly_detection: bool = True,
        overlap_detection: bool = True,
        recovery: bool = True,
        _recovery_shift_seconds: float = 1.0,
        _recovery_selection: RecoverySelection = "checkpoint",
        _secondary_recovery_shifted: bool = False,
        recovery_seed: int = 0,
        replay_seconds: float = 0.6,
        min_verify_seconds: float = 0.4,
        _anomaly_config: AnomalyMonitorConfig = DEFAULT_ANOMALY_CONFIG,
        _defer_generation: bool = False,
        _checkpoint_generation: bool = False,
        _trace_collector=None,
        _trace_context_prefix: tuple[object, ...] = (),
        _first_chunk_model: str | None = None,
        _fresh_reanchor_model: str | None = None,
        _fresh_reanchor: bool = True,
        _chunk_quality_history: ChunkQualityHistory | None = None,
        _hard_pitch_envelope: HardPitchEnvelopeConfig | None = None,
        _overlap_probe: bool = False,
    ) -> Iterator[
        NoteStartEvent
        | NoteEndEvent
        | ProgressEvent
        | OverlapDiagnosticsEvent
        | GenerationAnomalyEvent
        | RecoveryDiagnosticsEvent
    ]:
        """Transcribe audio into a stream of note events.

        See the README for full argument documentation and the streaming /
        chunk-ordering guarantees. The audio is split into 5-second chunks;
        within each chunk events arrive in temporal order, and all events
        from chunk N are yielded before any event from chunk N+1.

        ``instruments``, when given, is a hard constraint: every program/drum
        token outside the listed groups is masked out during generation, so
        no other instrument can appear in the output. Leave it unset to let
        the model decode whatever instruments it detects.

        ``prelude_forcing`` (default True) teacher-forces each chunk's tie
        prologue — the tokens declaring which notes are sustained from the
        previous chunk — from the previous chunk's actually-unfinished notes,
        instead of letting the model guess (and occasionally re-enter with
        the wrong instruments). It requires chunks to be generated strictly
        in order, so while it is on the batch size defaults to (and must be)
        1; combining it with ``batch_size > 1`` raises ValueError — pass
        ``prelude_forcing=False`` explicitly to trade chunk-boundary quality
        for batched throughput.

        Interleaved with the note events are coarse :class:`ProgressEvent`
        anchors (``completed`` of ``total`` chunks): one up front with
        ``completed == 0``, then one as each chunk finishes. Consumers that
        only care about notes can ignore them.

        ``stdout_logger`` and ``stderr_logger`` receive per-call diagnostics
        without replacing process-global streams, so concurrent calls remain
        isolated.
        """
        batch_size = self._resolve_batch_size(batch_size, prelude_forcing)
        if recovery_seed < 0:
            raise ValueError("recovery_seed must be non-negative")
        if _recovery_selection not in {"checkpoint", "completed_quality"}:
            raise ValueError("invalid recovery selection policy")
        if not 0 <= _recovery_shift_seconds < _SEGMENT_DURATION:
            raise ValueError("recovery shift must be in [0, 5)")
        if replay_seconds < 0 or min_verify_seconds < 0:
            raise ValueError("replay and minimum verification must be non-negative")
        base_overlap_seconds = replay_seconds + min_verify_seconds
        maximum_verify_seconds = max(min_verify_seconds, 0.8)
        if replay_seconds + maximum_verify_seconds >= _SEGMENT_DURATION:
            raise ValueError("replay plus minimum verification must be less than 5")
        if _recovery_shift_seconds + base_overlap_seconds > _SEGMENT_DURATION:
            raise ValueError(
                "recovery shift plus base overlap must not exceed the "
                "five-second "
                "audio condition"
            )
        if recovery and (
            replay_seconds == 0 or min_verify_seconds == 0
        ):
            raise ValueError("recovery requires positive replay and verification")
        if recovery and (
            not prelude_forcing or beam_size != 1
        ):
            raise ValueError(
                "recovery requires prelude_forcing=True, batch_size=1, and beam_size=1"
            )
        if not prelude_forcing or base_overlap_seconds == 0:
            overlap_window = None
        elif _overlap_window is not None:
            overlap_window = _overlap_window
        elif (
            replay_seconds == DEFAULT_OVERLAP_WINDOW.replay_seconds
            and min_verify_seconds == DEFAULT_OVERLAP_WINDOW.verification_seconds
        ):
            overlap_window = DEFAULT_OVERLAP_WINDOW
        else:
            overlap_window = OverlapWindow(
                replay_seconds=replay_seconds,
                verification_seconds=min_verify_seconds,
            )

        # Exact names only here — the CLI resolves abbreviations before
        # calling in (resolve_instrument_names).
        instrument_group = (
            instrument_group_from_names(instruments) if instruments else None
        )
        forbidden_tokens = None
        if instruments:
            forbidden_tokens = torch.tensor(
                self._tokenizer.forbidden_token_ids(instruments),
                device=self._device,
                dtype=torch.long,
            )

        timings: list[tuple[str, float]] = []
        t_total = time.perf_counter()

        if isinstance(audio, tuple):
            tensor, sample_rate = audio
            with _timed(
                "load audio", timings, stderr_logger, device=self._device
            ):
                wav = self._load_wav(tensor, sample_rate)
        else:
            with _timed(
                "load audio", timings, stderr_logger, device=self._device
            ):
                wav = self._load_wav(audio, None)

        total_samples = wav.shape[-1]
        total_duration = total_samples / _SAMPLE_RATE

        segment_samples = int(_SEGMENT_DURATION * _SAMPLE_RATE)
        stride_seconds = (
            overlap_window.stride_seconds
            if overlap_window is not None
            else _SEGMENT_DURATION
        )
        if total_samples <= segment_samples:
            num_chunks = 1
        else:
            num_chunks = 1 + math.ceil(
                (total_duration - _SEGMENT_DURATION) / stride_seconds
            )
        max_gen_len = 2000
        (stderr_logger or logging.getLogger("muscriptor.stderr")).info(
            "[muscriptor] audio: %.1fs → %s chunk(s) of %ss (stride %.1fs)",
            total_duration,
            num_chunks,
            _SEGMENT_DURATION,
            stride_seconds,
        )

        seek_times = [index * stride_seconds for index in range(num_chunks)]

        t_gen = time.perf_counter()

        # Up-front anchor: tells consumers the total chunk count and gives them a
        # timing baseline (t0) for the first chunk, before any tokens are gen'd.
        yield ProgressEvent(completed=0, total=num_chunks)

        token_stream = self._generate_token_stream(
                None,
                seek_times,
                wav,
                instrument_group,
                batch_size,
                max_gen_len,
                use_sampling,
                temperature,
                cfg_coef,
                no_eos_is_ok,
                prelude_forcing,
                beam_size,
                forbidden_tokens,
                overlap_window=overlap_window,
                anomaly_detection=anomaly_detection,
                overlap_detection=overlap_detection,
                recovery=recovery,
                recovery_shift_seconds=_recovery_shift_seconds,
                recovery_selection=_recovery_selection,
                secondary_recovery_shifted=_secondary_recovery_shifted,
                anomaly_config=_anomaly_config,
                recovery_seed=recovery_seed,
                stdout_logger=stdout_logger,
                stderr_logger=stderr_logger,
                _defer_generation=_defer_generation,
                _checkpoint_generation=_checkpoint_generation,
                _trace_collector=_trace_collector,
                _trace_context_prefix=_trace_context_prefix,
                _first_chunk_model=_first_chunk_model,
                _fresh_reanchor_model=_fresh_reanchor_model,
                _fresh_reanchor=_fresh_reanchor,
                _chunk_quality_history=_chunk_quality_history,
                _hard_pitch_envelope=_hard_pitch_envelope,
                _overlap_probe=_overlap_probe,
            )
        yield from decode_model_tokens(
            token_stream,
            self._tokenizer._vocab,
            self._instrument_for_program,
            frame_rate=self._tokenizer.frame_rate,
        )

        if self._device.type != "cpu":
            muscriptor.accelerator.synchronize()
        target_logger = stderr_logger or logging.getLogger("muscriptor.stderr")
        target_logger.info(
            "[muscriptor] generate total: %.2fs",
            time.perf_counter() - t_gen,
        )
        target_logger.info(
            "[muscriptor] transcribe total: %.2fs (%.1fs audio)",
            time.perf_counter() - t_total,
            total_duration,
        )

    def _resolve_batch_size(self, batch_size: int | None, prelude_forcing: bool) -> int:
        """Default the batch size, favouring transcription quality.

        Prelude forcing needs chunks generated strictly in order, so while it
        is on (the default) the batch size defaults to — and must be — 1.
        Batching is an explicit quality trade-off: asking for both raises
        instead of silently dropping the forcing.
        """
        if batch_size is None:
            if prelude_forcing:
                return 1
            return 4 if self._device.type in ("cuda", "mps") else 1
        if prelude_forcing and batch_size > 1:
            raise ValueError(
                f"batch_size={batch_size} disables prelude forcing, which lowers "
                "quality at chunk boundaries; pass prelude_forcing=False to "
                "accept that trade-off"
            )
        return batch_size

    # ------------------------------------------------------------------
    def _generate_token_stream(
        self,
        all_conditions: list[ConditioningAttributes] | None,
        seek_times: list[float],
        wav: torch.Tensor,
        instrument_group: str | None,
        batch_size: int,
        max_gen_len: int,
        use_sampling: bool,
        temperature: float,
        cfg_coef: float,
        no_eos_is_ok: bool,
        prelude_forcing: bool = True,
        beam_size: int = 1,
        forbidden_tokens: torch.Tensor | None = None,
        overlap_window: OverlapWindow | None = None,
        anomaly_detection: bool = True,
        overlap_detection: bool = True,
        recovery: bool = True,
        recovery_shift_seconds: float = 1.0,
        recovery_selection: RecoverySelection = "checkpoint",
        secondary_recovery_shifted: bool = False,
        anomaly_config: AnomalyMonitorConfig = DEFAULT_ANOMALY_CONFIG,
        recovery_seed: int = 0,
        stdout_logger: logging.Logger | None = None,
        stderr_logger: logging.Logger | None = None,
        _defer_generation: bool = False,
        _checkpoint_generation: bool = False,
        _trace_collector=None,
        _trace_context_prefix: tuple[object, ...] = (),
        _first_chunk_model: str | None = None,
        _fresh_reanchor_model: str | None = None,
        _fresh_reanchor: bool = True,
        _chunk_quality_history: ChunkQualityHistory | None = None,
        _hard_pitch_envelope: HardPitchEnvelopeConfig | None = None,
        _overlap_probe: bool = False,
    ) -> Iterator[
        int
        | ChunkBoundary
        | ProgressEvent
        | OverlapDiagnosticsEvent
        | GenerationAnomalyEvent
        | RecoveryDiagnosticsEvent
    ]:
        """Generate tokens and yield them per chunk, as soon as they are ready.

        The model emits one token per chunk per timestep across the batch, but
        the decoder consumes whole chunks in order. So within each batch we
        stream the first chunk's tokens live as they are generated and buffer
        the others; once the first chunk hits EOS we flush the next chunk's
        buffered tokens and stream it live, and so on. EOS (and anything after
        it) is dropped.

        With ``prelude_forcing`` (and ``batch_size == 1``, so chunks generate
        strictly in order), every chunk after the first has its tie prologue
        teacher-forced: the notes left open by the previous chunk are encoded
        as ``(program, pitch)…tie`` tokens and passed to ``generate`` as a
        prompt, so the model can't restate them with the wrong instruments.
        The forced tokens flow through this stream like generated ones, which
        keeps the downstream decoder's view consistent by construction.
        """
        eos_id = self._tokenizer.eos_id
        num_chunks = len(seek_times)

        if prelude_forcing and batch_size == 1:
            stream = forcing_stream(
                self,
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
                stream = resolve_generation_requests(
                    self,
                    stream,
                    stdout_logger=stdout_logger,
                )
            yield from stream
            return

        # Chunks in a batch generate concurrently, so with batch_size > 1 the
        # previous chunk's open notes aren't known when the next one starts —
        # forcing is only possible chunk-by-chunk. transcribe() rejects that
        # combination up front (_resolve_batch_size); this guard keeps the
        # invariant for direct callers too.
        def boundary(chunk_index: int) -> ChunkBoundary:
            next_seek_time = (
                seek_times[chunk_index + 1] if chunk_index + 1 < num_chunks else None
            )
            return ChunkBoundary(seek_times[chunk_index], next_seek_time)

        for batch_start in range(0, num_chunks, batch_size):
            if all_conditions is None:
                batch_conditions = []
                for chunk_index in range(
                    batch_start,
                    min(batch_start + batch_size, num_chunks),
                ):
                    start = round(seek_times[chunk_index] * _SAMPLE_RATE)
                    chunk = wav[:, start : start + int(_SEGMENT_DURATION * _SAMPLE_RATE)]
                    if chunk.shape[-1] < int(_SEGMENT_DURATION * _SAMPLE_RATE):
                        chunk = F.pad(
                            chunk,
                            (
                                0,
                                int(_SEGMENT_DURATION * _SAMPLE_RATE)
                                - chunk.shape[-1],
                            ),
                        )
                    batch_conditions.append(
                        self._build_conditions(chunk, instrument_group)[0]
                    )
            else:
                batch_conditions = all_conditions[
                    batch_start : batch_start + batch_size
                ]
            n = len(batch_conditions)
            buffers: list[list[int]] = [[] for _ in range(n)]
            done = [False] * n
            active = 0  # within-batch index of the chunk streaming live

            # The first chunk in the batch streams live from the start.
            bnd = boundary(batch_start)
            yield bnd

            batch_steps = route_iterator(
                self._model.generate(
                    prompt=None,
                    conditions=batch_conditions,
                    max_gen_len=max_gen_len,
                    use_sampling=use_sampling,
                    temp=temperature,
                    top_k=0,
                    top_p=0.0,
                    cfg_coef=cfg_coef,
                    early_stop_on_token=eos_id,
                    beam_size=beam_size,
                    forbidden_tokens=forbidden_tokens,
                    trace_collectors=tuple(_trace_collector for _ in range(n)),
                    trace_contexts=tuple(
                        (*_trace_context_prefix, "primary", batch_start + j)
                        for j in range(n)
                    ),
                ),
                stdout_logger,
            )
            for step in batch_steps:
                row = step.tolist()  # one token per chunk: [n]
                for j in range(n):
                    if done[j]:
                        continue
                    tok = row[j]
                    if tok == eos_id:
                        done[j] = True
                    else:
                        if j == active:
                            yield tok
                        else:
                            buffers[j].append(tok)
                # When the live chunk finishes, flush and stream the next one(s).
                while active < n and done[active]:
                    active += 1
                    if active < n:
                        yield boundary(batch_start + active)
                        yield from buffers[active]
                        buffers[active] = []

            # Any chunk still open never emitted EOS within max_gen_len.
            for j in range(active, n):
                if not done[j]:
                    chunk_index = batch_start + j
                    msg = (
                        f"chunk {chunk_index} (seek={seek_times[chunk_index]:.1f}s) "
                        f"did not emit EOS within {max_gen_len} tokens"
                    )
                    if no_eos_is_ok:
                        if stderr_logger is None:
                            warnings.warn(msg, RuntimeWarning, stacklevel=2)
                        else:
                            stderr_logger.warning(msg)
                    else:
                        raise RuntimeError(
                            msg + " (this is only raised under --strict-eos)"
                        )
                # The live (active) chunk has already streamed; emit the rest.
                if j != active:
                    yield boundary(batch_start + j)
                    yield from buffers[j]

            # This batch's chunks are fully generated: emit a completion anchor.
            # (batch_size=1 on the web path => one event per chunk.) The event
            # trails the chunk's tokens, so by the time it surfaces from
            # decode_model_tokens all of that chunk's notes have been yielded.
            yield ProgressEvent(completed=batch_start + n, total=num_chunks)

    _forcing_prompt_ids = overlap_runtime.forcing_prompt_ids
    _note_events_in_range = overlap_runtime.note_events_in_range
    _open_keys_at = overlap_runtime.open_keys_at
    _match_verification = overlap_runtime.match_verification
    _resolve_overlap_window = overlap_runtime.resolve_overlap_window
    _canonicalize_tokens = overlap_runtime.canonicalize_tokens

    # ------------------------------------------------------------------
    def transcribe_to_midi(
        self,
        audio: str | Path | tuple[torch.Tensor, int],
        use_sampling: bool = False,
        temperature: float = 1.0,
        cfg_coef: float = 1.0,
        instruments: list[str] | None = None,
        batch_size: int | None = None,
        no_eos_is_ok: bool = True,
        beam_size: int = 1,
        prelude_forcing: bool = True,
        anomaly_detection: bool = True,
        overlap_detection: bool = True,
        recovery: bool = True,
        recovery_seed: int = 0,
        detect_tempo: TempoDetection = "best-effort",
        stdout_logger: logging.Logger | None = None,
        stderr_logger: logging.Logger | None = None,
    ) -> bytes:
        """Same as :meth:`transcribe` but returns a MIDI file as bytes."""
        beat_grid = self.detect_beat_grid_for(
            audio,
            detect_tempo,
            stderr_logger=stderr_logger,
        )
        events = self.transcribe(
            audio,
            use_sampling=use_sampling,
            temperature=temperature,
            cfg_coef=cfg_coef,
            instruments=instruments,
            batch_size=batch_size,
            no_eos_is_ok=no_eos_is_ok,
            beam_size=beam_size,
            prelude_forcing=prelude_forcing,
            anomaly_detection=anomaly_detection,
            overlap_detection=overlap_detection,
            recovery=recovery,
            recovery_seed=recovery_seed,
            stdout_logger=stdout_logger,
            stderr_logger=stderr_logger,
        )
        return self.events_to_midi_bytes(events, beat_grid=beat_grid)

    def detect_beat_grid_for(
        self,
        audio: str | Path | tuple[torch.Tensor, int],
        mode: TempoDetection = "best-effort",
        *,
        stderr_logger: logging.Logger | None = None,
    ) -> BeatGrid | None:
        """Detect the beat grid of `audio`, or None if there isn't a usable one.

        Accepts the same input forms as :meth:`transcribe`.
        `mode` decides what a failed detection means: raise (True), skip detection
        entirely (False), or warn and fall back to the placeholder tempo
        ("best-effort").
        """
        if mode is False:
            return None
        tensor, sample_rate = audio if isinstance(audio, tuple) else (audio, None)
        try:
            return detect_grid(self._load_wav(tensor, sample_rate), _SAMPLE_RATE)
        except BeatDetectionError as e:
            if mode is True:
                raise
            (stderr_logger or logging.getLogger("muscriptor.stderr")).warning(
                "%s; falling back to the placeholder tempo",
                e,
            )
            return None

    def events_to_midi_bytes(
        self,
        events: Iterator[
            NoteStartEvent
            | NoteEndEvent
            | ProgressEvent
            | OverlapDiagnosticsEvent
            | GenerationAnomalyEvent
            | RecoveryDiagnosticsEvent
        ],
        beat_grid: BeatGrid | None = None,
    ) -> bytes:
        """Reassemble Notes from a NoteStart/NoteEnd stream and serialize MIDI.

        Shared by :meth:`transcribe_to_midi` and the HTTP server, so the MIDI
        bytes are identical regardless of how the events were obtained.
        """
        notes: list[Note] = []
        open_notes: dict[int, Note] = {}
        program_names: dict[int, str] = {}
        for ev in events:
            if isinstance(
                ev,
                (
                    ProgressEvent,
                    OverlapDiagnosticsEvent,
                    GenerationAnomalyEvent,
                    RecoveryDiagnosticsEvent,
                ),
            ):
                continue
            if isinstance(ev, NoteStartEvent):
                is_drum = ev.instrument == "drums"
                program = (
                    DRUM_PROGRAM
                    if is_drum
                    else self._program_for_instrument(ev.instrument)
                )
                program_names[program] = ev.instrument.replace("_", " ")
                note = Note(
                    is_drum=is_drum,
                    program=program,
                    onset=ev.start_time,
                    offset=ev.start_time,  # patched on NoteEndEvent
                    pitch=ev.pitch,
                )
                open_notes[ev.index] = note
            else:  # NoteEndEvent
                note = open_notes.pop(ev.start_event_index)
                note.offset = ev.end_time
                notes.append(note)

        # Match the legacy decoder's note-cleanup pass so the MIDI bytes
        # don't drift from earlier reference outputs.
        notes = validate_notes(notes, fix=True)
        notes = trim_overlapping_notes(notes, sort=True)
        midi = notes_to_midi(notes, program_names=program_names, beat_grid=beat_grid)
        buf = io.BytesIO()
        midi.save(file=buf)
        return buf.getvalue()

    def _program_for_instrument(self, instrument: str) -> int:
        """Inverse of `_instrument_for_program` for non-drum instruments."""
        if not hasattr(self, "_inst_to_program"):
            group_map = self._tokenizer.group_program_map
            self._inst_to_program = {
                name: group_map[gid][0]
                for name, gid in MT3_FULL_PLUS_GROUP_NAMES.items()
                if gid in group_map and group_map[gid]
            }
        if instrument in self._inst_to_program:
            return self._inst_to_program[instrument]
        # fallback for unknown names like "program_42"
        if instrument.startswith("program_"):
            return int(instrument.removeprefix("program_"))
        raise ValueError(f"Unknown instrument name: {instrument!r}")

    # ------------------------------------------------------------------
    def _load_wav(
        self, audio: str | Path | torch.Tensor, sample_rate: int | None
    ) -> torch.Tensor:
        """Return mono float32 waveform at 16 kHz, shape [1, T]."""
        if isinstance(audio, (str, Path)):
            wav = load_audio(audio, target_sr=_SAMPLE_RATE)
        else:
            wav = audio.float()
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)
            if wav.dim() == 3:
                wav = wav.squeeze(0)
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)
            if sample_rate is not None and sample_rate != _SAMPLE_RATE:
                wav = resample(wav, sample_rate, _SAMPLE_RATE)
        return wav.to(self._device)

    def _build_conditions(
        self,
        wav: torch.Tensor,
        instrument_group: str | None = None,
    ) -> list[ConditioningAttributes]:
        """Build conditioning attributes for one five-second chunk."""
        T = wav.shape[-1]
        wav_3d = wav.unsqueeze(0)  # [1, 1, T]
        length = torch.tensor([T], device=self._device)
        wav_cond = WavCondition(
            wav=wav_3d,
            length=length,
            sample_rate=[_SAMPLE_RATE],
            path=[None],
            seek_time=[0.0],
        )
        return [
            ConditioningAttributes(
                wav={"self_wav": wav_cond},
                text={
                    "instrument_group": instrument_group,
                    # Always unconditional on dataset: the null/pad class.
                    "dataset_name": None,
                },
            )
        ]
