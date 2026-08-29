"""Language model for MIDI token generation.

Adapted from audiocraft/models/lm.py.
"""

import logging
import time
from collections.abc import Iterator

import torch
from torch import nn

import muscriptor.accelerator
import muscriptor.utils.sampling as utils
from muscriptor.diagnostics import diagnostic_stdout
from muscriptor.modules.attention_backends import (
    AttentionBackendName,
    AttentionBackendSelection,
    CudaContiguousBackend,
    RaggedLayout,
    select_attention_backend,
)
from muscriptor.modules.conditioners import (
    ConditioningAttributes,
    ConditioningProvider,
    ConditionType,
    nullify_all_conditions,
)
from muscriptor.modules.streaming import (
    ModelState,
    increment_steps,
    init_states,
)
from muscriptor.modules.transformer import RowCanonicalLinear, StreamingTransformer

logger = logging.getLogger(__name__)
ConditionTensors = dict[str, ConditionType]


def _at_last_position(
    values: torch.Tensor, last_index: torch.Tensor | None
) -> torch.Tensor:
    """`values[:, -1]`, or `values[row, last_index[row]]` when the tail is padding.

    Why a padded tail exists: a prefill forward is captured as a CUDA Graph once per SHAPE, so prompts are padded up to a bucket
    -- 615 prefills of a song fall in 69 exact lengths but only 10 buckets of 32, and a capture costs 130-520 ms. The padding is what makes the graph reusable.

    Padding is safe BEHIND the real tokens and nowhere else: attention is causal, so the true final position can't see what follows and its KV is written before the padding's.
    What padding breaks is `-1` -- the last row of a padded sequence is a pad, not the token being continued. Without this, a bucketed prefill samples from a position the model was never asked about.

    `last_index` is `[B]` while `values` may be `[2B, ...]` under CFG, where the doubled half is the same rows in the same order.
    """
    if last_index is None:
        return values[:, -1]
    rows = values.shape[0]
    if rows % last_index.shape[0]:
        raise ValueError("last-position index does not divide the batch")
    index = last_index.repeat(rows // last_index.shape[0])
    return values[torch.arange(rows, device=values.device), index]


# ---------------------------------------------------------------------------
# ScaledEmbedding  (used for token embeddings, keeps weight compatible with ckpt)
# ---------------------------------------------------------------------------


class ScaledEmbedding(nn.Embedding):
    """Embedding that maps zero_idx (a negative index) to a zero vector."""

    def __init__(self, *args, zero_idx: int = -1, **kwargs):
        super().__init__(*args, **kwargs)
        assert zero_idx < 0
        self.zero_idx = zero_idx

    def forward(self, input, *args, **kwargs):
        is_zero = input == self.zero_idx
        input = input.clamp(min=0)
        y = super().forward(input, *args, **kwargs)
        return torch.where(is_zero[..., None], torch.zeros_like(y), y)


# ---------------------------------------------------------------------------
# TorchAutocast
# ---------------------------------------------------------------------------


class TorchAutocast:
    """Minimal autocast context manager (matches the audiocraft interface)."""

    def __init__(
        self,
        enabled: bool = False,
        device_type: str = "cuda",
        dtype: torch.dtype | None = None,
        cache_enabled: bool = True,
    ):
        self.enabled = enabled
        self.device_type = device_type
        self.dtype = dtype
        self.cache_enabled = cache_enabled
        self._ctx = None

    def without_weight_cache(self) -> "TorchAutocast":
        """The same casting, with nothing kept between regions.

        What a CUDA Graph capture needs, and the reason isn't obvious: autocast keeps the half-precision copies it makes of full-precision weights and frees them when the outermost region exits.
        A capture taken inside such a region bakes their addresses, and every replay after the region exits reads freed memory -- an illegal access whose traceback names whatever ran next.

        Diagnosed the long way: a captured prefill replayed correctly INSIDE the region it was captured in (which is what a capture-time verification does) and faulted on the first replay outside it.
        The pointers this module tracks are the KV pool, the block tables and the offsets; the weights are not among them, so every address check passed.
        """
        return TorchAutocast(
            self.enabled, self.device_type, self.dtype, cache_enabled=False
        )

    def __enter__(self):
        if self.enabled:
            self._ctx = torch.autocast(
                device_type=self.device_type,
                dtype=self.dtype,
                cache_enabled=self.cache_enabled,
            )
            self._ctx.__enter__()
        return self

    def __exit__(self, *args):
        if self.enabled and self._ctx is not None:
            self._ctx.__exit__(*args)


# ---------------------------------------------------------------------------
# LMModel
# ---------------------------------------------------------------------------


class LMModel(nn.Module):
    """Causal transformer LM for MIDI token generation.

    Single-stream
    Supports classifier-free guidance at inference time.
    """

    def __init__(
        self,
        condition_provider: ConditioningProvider,
        card: int = 1024,
        dim: int = 128,
        num_heads: int = 8,
        hidden_scale: int = 4,
        cfg_coef: float = 1.0,
        autocast: TorchAutocast | None = None,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        self.condition_provider = condition_provider
        self.card = card
        self.dim = dim
        self.cfg_coef = cfg_coef
        self.autocast = (
            autocast if autocast is not None else TorchAutocast(enabled=False)
        )

        self.emb = ScaledEmbedding(
            self.card + 1,
            dim,
            device=device,
            dtype=dtype,
            zero_idx=self.zero_token_id,
        )

        self.transformer = StreamingTransformer(
            d_model=dim,
            num_heads=num_heads,
            dim_feedforward=int(hidden_scale * dim),
            device=device,
            dtype=dtype,
            **kwargs,
        )
        self.out_norm = nn.LayerNorm(dim, eps=1e-5)
        self.linear = RowCanonicalLinear(dim, card, bias=False)
        self.attention_backend_selection = AttentionBackendSelection(
            requested="torch-dense",
            selected="torch-dense",
            supports_hot_replacement=False,
            reason="concrete dense initialization before profile configuration",
        )
        self._decode_graph_enabled = False
        self._decode_graph_bucket_size = 32
        self._decode_graph_capture_bucket_size = 32
        self._decode_graph_max_batch_size = 0
        self._packed_prefill_enabled = False

    def configure_attention_backend(
        self,
        requested: AttentionBackendName = "torch-dense",
    ) -> AttentionBackendSelection:
        """Configure one backend consistently across every transformer layer."""
        device = self.emb.weight.device
        capability = (
            torch.cuda.get_device_capability(device)
            if device.type == "cuda"
            else None
        )
        backend, selection = select_attention_backend(
            requested,
            capability=capability,
        )
        if isinstance(backend, CudaContiguousBackend):
            backend.cache_dtype = (
                self.autocast.dtype
                if self.autocast.enabled and self.autocast.dtype is not None
                else self.emb.weight.dtype
            )
        for layer in self.transformer.layers:
            layer.self_attn.attention_backend = backend
        self.attention_backend_selection = selection
        return selection

    def configure_row_canonical_projections(
        self,
        *,
        attention_out: bool = False,
        ffn: bool = False,
        output: bool = False,
    ) -> None:
        """Select experimental FP32 decode projections explicitly."""
        enabled = attention_out or ffn or output
        device = self.emb.weight.device
        if enabled and (
            device.type != "cuda"
            or torch.cuda.get_device_capability(device)[0] != 6
            or self.emb.weight.dtype != torch.float32
        ):
            raise RuntimeError(
                "row-canonical FFN currently requires Pascal CUDA float32"
            )
        for layer in self.transformer.layers:
            layer.self_attn.row_canonical_in_proj_enabled = attention_out
            layer.self_attn.out_proj.row_canonical_enabled = attention_out
            layer.linear1.row_canonical_enabled = ffn
            layer.linear2.row_canonical_enabled = ffn
        self.linear.row_canonical_enabled = output

    def configure_packed_prefill(self, enabled: bool) -> None:
        """Opt into the standard-operator mixed-length prefill path."""
        if enabled and not all(
            getattr(layer.self_attn.attention_backend, "supports_packed_ragged", False)
            for layer in self.transformer.layers
        ):
            raise RuntimeError(
                "packed prefill requires an attention backend with ragged support"
            )
        self._packed_prefill_enabled = enabled

    @property
    def packed_prefill_enabled(self) -> bool:
        return self._packed_prefill_enabled

    def configure_continuous_graph_decode(
        self,
        enabled: bool,
        *,
        bucket_size: int = 64,
        max_graphs: int = 16,
        max_batch_size: int | None = None,
    ) -> None:
        """Configure the continuous q4/q8 CUDA Graph session."""
        if bucket_size < 1:
            raise ValueError("bucket_size must be positive")
        if max_graphs < 1:
            raise ValueError("max_graphs must be positive")
        if max_batch_size is not None and max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        if enabled and self.emb.weight.device.type != "cuda":
            raise RuntimeError("CUDA Graph decode requires a CUDA model")
        self._decode_graph_enabled = enabled
        self._decode_graph_bucket_size = bucket_size
        # A capture can safely attend to a longer fixed KV prefix than the current logical tail. Coarsening only the capture SHAPE cuts Graph-key churn without changing KV allocation or row offsets.
        # 16, measured; it was 4 and 4 had no derivation. `bucket_end` rounds to this, so it sets how many distinct capture keys a run can reach, and a capture is expensive and paid PER KEY.
        # The cost this was expected to have does not exist: a coarser shape should make every replay attend over a longer prefix so `decode` should rise, and it doesn't move
        # -- the native kernel reads each row's own `[start, end)` from the ranges tensor, so the bucket only ever sized the KEY.
        # Enlarging the cache instead does nothing: 16/32/48 gave 53/58/54 captures with evictions 26 -> 15 -> 0. Those evictions were never re-captured; captures are distinct keys and only their number can fall.
        self._decode_graph_capture_bucket_size = bucket_size * 16
        self._decode_graph_max_graphs = max_graphs
        self._decode_graph_max_batch_size = (
            max_batch_size
            if max_batch_size is not None
            else 8
        )
        if enabled:
            # Graph capture binds this backend's physical state layout. The
            # profile resolver already forbids any other pairing, so a
            # mismatch here means the caller bypassed it.
            current_backends = {
                type(layer.self_attn.attention_backend)
                for layer in self.transformer.layers
            }
            if current_backends != {CudaContiguousBackend}:
                found = sorted(cls.__name__ for cls in current_backends)
                raise RuntimeError(
                    'CUDA Graph decode requires cuda-contiguous attention on '
                    f'every layer; found {found}'
                )

    # ------------------------------------------------------------------
    # Token ID properties
    # ------------------------------------------------------------------

    @property
    def initial_token_id(self) -> int:
        return self.card

    @property
    def zero_token_id(self) -> int:
        return -1

    @property
    def ungenerated_token_id(self) -> int:
        return -2

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        sequence: torch.Tensor,  # [B, S]
        condition_tensors: ConditionTensors,
        first_step: bool = False,
        model_state: ModelState | None = None,
    ) -> torch.Tensor:  # [B, S, card]
        B, S = sequence.shape

        input_ = self.emb(sequence)  # [B, S, D]

        prepend_length = 0
        if first_step:
            for cond, _ in condition_tensors.values():
                # Conditioners run in fp32 even when the transformer runs in
                # half precision (mel numerics degrade in fp16) — cast at the
                # seam.
                input_ = torch.cat([cond.to(input_.dtype), input_], dim=1)
            prepend_length = input_.shape[1] - S

        transformer_out = self.transformer(
            input_,
            prepend_length=prepend_length,
            model_state=model_state,
        )
        if self.out_norm:
            transformer_out = self.out_norm(transformer_out)

        if getattr(self, "_trace_hidden_requested", False):
            # Read only inside the same synchronous sampling call.
            self._last_post_norm_hidden = _at_last_position(
                transformer_out, getattr(self, "_last_position_index", None)
            )

        # Remove prepended conditioning tokens
        if prepend_length > 0:
            transformer_out = transformer_out[:, -S:]

        logits = self.linear(transformer_out)
        return logits  # [B, S, card]

    # ------------------------------------------------------------------
    # Sampling helpers
    # ------------------------------------------------------------------

    def _compute_logits(
        self,
        sequence: torch.Tensor,
        cfg_conditions: ConditionTensors,
        model_state: ModelState,
        first_step: bool,
        cfg_coef: float | None = None,
        forbidden_tokens: torch.Tensor | None = None,
        temporal_shift_values: torch.Tensor | None = None,
        temporal_floors: torch.Tensor | None = None,
        return_hidden: bool = False,
        last_index: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the forward pass and return masked logits at the last timestep.

        `last_index` names the true final position per row when the sequence
        carries padding; see `_at_last_position`.
        """
        B = sequence.shape[0]
        cfg_coef = self.cfg_coef if cfg_coef is None else cfg_coef
        self._trace_hidden_requested = return_hidden
        # Read by `forward`, which reduces the hidden state at the same
        # position and cannot be passed an argument -- the same channel
        # `_trace_hidden_requested` already uses, for the same reason.
        self._last_position_index = last_index

        try:
            if cfg_coef == 1.0:
                logits = self(
                    sequence, cfg_conditions, first_step=first_step,
                    model_state=model_state,
                )
                hidden = self._last_post_norm_hidden if return_hidden else None
            else:
                doubled = torch.cat([sequence, sequence], dim=0)
                all_logits = self(
                    doubled, cfg_conditions, first_step=first_step,
                    model_state=model_state,
                )
                cond_logits, uncond_logits = all_logits.split(B, dim=0)
                logits = uncond_logits + (cond_logits - uncond_logits) * cfg_coef
                if return_hidden:
                    cond_hidden, uncond_hidden = self._last_post_norm_hidden.split(B, dim=0)
                    hidden = uncond_hidden + (cond_hidden - uncond_hidden) * cfg_coef
                else:
                    hidden = None
        finally:
            self._trace_hidden_requested = False
            self._last_position_index = None

        logits = _at_last_position(logits, last_index).float()  # [B, card]
        logits[:, 1393:] = -torch.inf  # mask reserved / OOV tokens
        if forbidden_tokens is not None:
            if forbidden_tokens.dtype == torch.bool:
                if forbidden_tokens.shape != logits.shape:
                    raise ValueError(
                        "per-row forbidden token mask must match [batch, card]"
                    )
                logits.masked_fill_(forbidden_tokens, -torch.inf)
            else:
                logits[:, forbidden_tokens] = -torch.inf
        self._mask_temporal_logits(
            logits,
            temporal_shift_values,
            temporal_floors,
        )
        return (logits, hidden) if return_hidden else logits

    @staticmethod
    def _mask_temporal_logits(
        logits: torch.Tensor,
        shift_values: torch.Tensor | None,
        floors: torch.Tensor | None,
    ) -> None:
        """Forbid absolute musical shifts below each row's monotonic floor."""
        if shift_values is None and floors is None:
            return
        if shift_values is None or floors is None:
            raise ValueError("temporal shift values and floors are required together")
        if shift_values.ndim != 1 or shift_values.shape[0] != logits.shape[1]:
            raise ValueError("temporal shift values must match the token vocabulary")
        if floors.shape != (logits.shape[0],):
            raise ValueError("temporal floors must match the logits batch")
        values = shift_values.unsqueeze(0)
        logits.masked_fill_(
            (values >= 0) & (values < floors.unsqueeze(1)),
            -torch.inf,
        )

    def _compute_logits_ragged(
        self,
        token_rows: tuple[torch.Tensor, ...],
        cfg_conditions: ConditionTensors,
        model_state: ModelState,
        cfg_coef: float | None = None,
        forbidden_tokens: torch.Tensor | None = None,
        temporal_shift_values: torch.Tensor | None = None,
        temporal_floors: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute first-step logits from packed variable-length token rows."""
        if not token_rows:
            raise ValueError("packed prefill requires at least one token row")
        cfg_coef = self.cfg_coef if cfg_coef is None else cfg_coef
        batch_size = len(token_rows)
        cfg_enabled = cfg_coef != 1.0
        physical_rows = token_rows + token_rows if cfg_enabled else token_rows
        packed_rows: list[torch.Tensor] = []
        offsets = [0]
        for row, tokens in enumerate(physical_rows):
            if tokens.ndim != 1 or tokens.numel() < 1:
                raise ValueError("packed prefill token rows must be non-empty vectors")
            token_input = self.emb(tokens.unsqueeze(0))
            condition_inputs = [
                condition[row : row + 1].to(token_input.dtype)
                for condition, _mask in cfg_conditions.values()
            ]
            # ``forward`` prepends each condition in mapping order, so the
            # final sequence has the last condition first. Keep packed rows
            # bitwise-aligned with that canonical order.
            row_input = torch.cat((*reversed(condition_inputs), token_input), dim=1)
            packed_rows.append(row_input.squeeze(0))
            offsets.append(offsets[-1] + row_input.shape[1])

        layout = RaggedLayout(tuple(offsets))
        packed_input = torch.cat(packed_rows, dim=0)
        hidden_packed = self.transformer.forward_ragged(
            packed_input,
            layout,
            model_state=model_state,
        )
        if self.out_norm:
            hidden_packed = self.out_norm(hidden_packed)
        last_indices = torch.tensor(
            [end - 1 for end in layout.offsets[1:]],
            dtype=torch.long,
            device=packed_input.device,
        )
        all_hidden = hidden_packed.index_select(0, last_indices)
        all_logits = self.linear(all_hidden).float()
        if cfg_enabled:
            cond_logits, uncond_logits = all_logits.split(batch_size, dim=0)
            logits = uncond_logits + (cond_logits - uncond_logits) * cfg_coef
            if return_hidden:
                cond_hidden, uncond_hidden = all_hidden.split(batch_size, dim=0)
                hidden = uncond_hidden + (cond_hidden - uncond_hidden) * cfg_coef
            else:
                hidden = None
        else:
            logits = all_logits
            hidden = all_hidden if return_hidden else None

        logits[:, 1393:] = -torch.inf
        if forbidden_tokens is not None:
            if forbidden_tokens.dtype == torch.bool:
                if forbidden_tokens.shape != logits.shape:
                    raise ValueError(
                        "per-row forbidden token mask must match [batch, card]"
                    )
                logits.masked_fill_(forbidden_tokens, -torch.inf)
            else:
                logits[:, forbidden_tokens] = -torch.inf
        self._mask_temporal_logits(
            logits,
            temporal_shift_values,
            temporal_floors,
        )
        return (logits, hidden) if return_hidden else logits

    def _sample_next_token(
        self,
        sequence: torch.Tensor,
        cfg_conditions: ConditionTensors,
        model_state: ModelState,
        first_step: bool,
        use_sampling: bool = False,
        temp: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        cfg_coef: float | None = None,
        forbidden_tokens: torch.Tensor | None = None,
        temporal_shift_values: torch.Tensor | None = None,
        temporal_floors: torch.Tensor | None = None,
        sample_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        sampling_seeds: torch.Tensor | None = None,
        sampling_positions: torch.Tensor | None = None,
        trace_collectors=None,
        trace_contexts=None,
        trace_active=None,
        margin_out: torch.Tensor | None = None,
        trace_out=None,
        last_index: torch.Tensor | None = None,
    ) -> torch.Tensor:  # [B]
        tracing = trace_collectors is not None and any(trace_collectors)
        # The activation export wants the final hidden state too, and both the
        # graph buffers and the eager path go through the same reduction, so
        # one flag decides whether the forward returns it.
        # One sink per loaded model, not a per-request field: `trace_collector`
        # is threaded by hand through six `GenerationRequest` construction
        # sites, and a parallel field would be a seventh list to keep in step.
        # Provenance still comes per row, from `trace_context`.
        exports = getattr(self, "_activation_export", None)
        exporting = bool(exports) or trace_out is not None
        computed = self._compute_logits(
            sequence,
            cfg_conditions,
            model_state,
            first_step,
            cfg_coef,
            forbidden_tokens=forbidden_tokens,
            temporal_shift_values=temporal_shift_values,
            temporal_floors=temporal_floors,
            return_hidden=tracing or exporting,
            last_index=last_index,
        )
        if tracing or exporting:
            logits, hidden = computed
        else:
            logits = computed
        if use_sampling and temp > 0.0:
            probs = torch.softmax(logits / temp, dim=-1)
            if sample_mask is None:
                if sampling_seeds is not None or sampling_positions is not None:
                    if sampling_seeds is None or sampling_positions is None:
                        raise ValueError(
                            "sampling seeds and positions must be provided together"
                        )
                    next_tokens = utils.sample_from_probs_seeded(
                        probs,
                        sampling_seeds,
                        sampling_positions,
                        top_p=top_p,
                        top_k=top_k,
                    )[:, 0]
                else:
                    next_tokens = utils.sample_from_probs(
                        probs,
                        top_p=top_p,
                        top_k=top_k,
                        generator=generator,
                    )[:, 0]
            else:
                greedy_tokens = torch.argmax(logits, dim=-1)
                if sampling_seeds is not None or sampling_positions is not None:
                    if sampling_seeds is None or sampling_positions is None:
                        raise ValueError(
                            "sampling seeds and positions must be provided together"
                        )
                    sampled_tokens = utils.sample_from_probs_seeded(
                        probs,
                        sampling_seeds,
                        sampling_positions,
                        top_p=top_p,
                        top_k=top_k,
                    )[:, 0]
                else:
                    sampled_tokens = utils.sample_from_probs(
                        probs,
                        top_p=top_p,
                        top_k=top_k,
                        generator=generator,
                    )[:, 0]
                next_tokens = torch.where(
                    sample_mask,
                    sampled_tokens,
                    greedy_tokens,
                )
        else:
            next_tokens = torch.argmax(logits, dim=-1)  # [B]
        if margin_out is not None:
            # The chosen-token margin, written here so the logits never leave
            # this call. Pure tensor arithmetic, which is what lets a recovery
            # row decode inside a captured CUDA Graph: the collector that used
            # to compute this is per-step Python and a replay runs none.
            from muscriptor.recovery_runtime import chosen_token_margins

            margin_out.copy_(chosen_token_margins(logits, next_tokens))
        if trace_out is not None:
            # The device half of a trace step, written into caller-owned static
            # buffers so a captured graph can produce it. Everything after this
            # -- the host copy, the byte cap, the per-row bookkeeping -- runs
            # once the replay is done. See `ModelTraceCollector.reduce`.
            from muscriptor.model_trace import ModelTraceCollector

            for destination, value in zip(
                trace_out,
                ModelTraceCollector.reduce(hidden, logits),
                strict=True,
            ):
                if destination is not None and value is not None:
                    destination.copy_(value)
        if exports and trace_out is None:
            # The eager half of the activation export. Reduced once for the
            # batch and stored per row, which is exactly what the graph path
            # does after a replay -- the two differ only in where `reduce` ran.
            from muscriptor.model_trace import ModelTraceCollector

            reduced = ModelTraceCollector.reduce(hidden, logits)
            for row in range(logits.shape[0]):
                context = trace_contexts[row] if trace_contexts else ()
                export = exports.get(context[0] if context else None)
                if export is None:
                    continue
                export.observe(
                    *[
                        None if value is None else value[row : row + 1]
                        for value in reduced
                    ],
                    next_tokens[row : row + 1],
                    rows=1,
                    context=context,
                )
        if tracing:
            for row, collector in enumerate(trace_collectors):
                if collector is None or (trace_active is not None and not trace_active[row]):
                    continue
                collector.append(
                    hidden[row : row + 1], logits[row : row + 1],
                    next_tokens[row : row + 1],
                    context=trace_contexts[row] if trace_contexts else (),
                )
        return next_tokens  # [B]

    def _sample_next_token_ragged(
        self,
        token_rows: tuple[torch.Tensor, ...],
        cfg_conditions: ConditionTensors,
        model_state: ModelState,
        use_sampling: bool = False,
        temp: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        cfg_coef: float | None = None,
        forbidden_tokens: torch.Tensor | None = None,
        temporal_shift_values: torch.Tensor | None = None,
        temporal_floors: torch.Tensor | None = None,
        sample_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        sampling_seeds: torch.Tensor | None = None,
        sampling_positions: torch.Tensor | None = None,
        trace_collectors=None,
        trace_contexts=None,
        trace_active=None,
    ) -> torch.Tensor:
        """Sample one token per row after packed mixed-length prefill."""
        tracing = trace_collectors is not None and any(trace_collectors)
        computed = self._compute_logits_ragged(
            token_rows,
            cfg_conditions,
            model_state,
            cfg_coef,
            forbidden_tokens=forbidden_tokens,
            temporal_shift_values=temporal_shift_values,
            temporal_floors=temporal_floors,
            return_hidden=tracing,
        )
        if tracing:
            logits, hidden = computed
        else:
            logits = computed
        if use_sampling and temp > 0.0:
            probs = torch.softmax(logits / temp, dim=-1)
            if sample_mask is None:
                if sampling_seeds is not None or sampling_positions is not None:
                    if sampling_seeds is None or sampling_positions is None:
                        raise ValueError(
                            "sampling seeds and positions must be provided together"
                        )
                    next_tokens = utils.sample_from_probs_seeded(
                        probs,
                        sampling_seeds,
                        sampling_positions,
                        top_p=top_p,
                        top_k=top_k,
                    )[:, 0]
                else:
                    next_tokens = utils.sample_from_probs(
                        probs,
                        top_p=top_p,
                        top_k=top_k,
                        generator=generator,
                    )[:, 0]
            else:
                greedy_tokens = torch.argmax(logits, dim=-1)
                if sampling_seeds is not None or sampling_positions is not None:
                    if sampling_seeds is None or sampling_positions is None:
                        raise ValueError(
                            "sampling seeds and positions must be provided together"
                        )
                    sampled_tokens = utils.sample_from_probs_seeded(
                        probs,
                        sampling_seeds,
                        sampling_positions,
                        top_p=top_p,
                        top_k=top_k,
                    )[:, 0]
                else:
                    sampled_tokens = utils.sample_from_probs(
                        probs,
                        top_p=top_p,
                        top_k=top_k,
                        generator=generator,
                    )[:, 0]
                next_tokens = torch.where(
                    sample_mask,
                    sampled_tokens,
                    greedy_tokens,
                )
        else:
            next_tokens = torch.argmax(logits, dim=-1)
        if tracing:
            for row, collector in enumerate(trace_collectors):
                if collector is None or (
                    trace_active is not None and not trace_active[row]
                ):
                    continue
                collector.append(
                    hidden[row : row + 1],
                    logits[row : row + 1],
                    next_tokens[row : row + 1],
                    context=trace_contexts[row] if trace_contexts else (),
                )
        return next_tokens

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def prepare_generation_conditions(
        self,
        conditions: list[ConditioningAttributes],
        cfg_coef: float,
    ) -> ConditionTensors:
        """Encode one or more slot conditions in canonical CFG row order."""
        if not conditions:
            return {}
        all_conditions = (
            conditions
            if cfg_coef == 1.0
            else conditions + nullify_all_conditions(conditions)
        )
        prepared = self.condition_provider.tokenize(all_conditions)
        if cfg_coef != 1.0:
            diagnostic_stdout(
                "[muscriptor] instrument_group tokens: %s",
                prepared.get("instrument_group"),
            )
            diagnostic_stdout(
                "[muscriptor] dataset_name tokens:     %s",
                prepared.get("dataset_name"),
            )
        muscriptor.accelerator.synchronize()
        started_at = time.perf_counter()
        encoded: ConditionTensors = self.condition_provider(prepared)
        muscriptor.accelerator.synchronize()
        diagnostic_stdout(
            "[muscriptor] encode conditions (total): %.3fs",
            time.perf_counter() - started_at,
        )
        return encoded

    @torch.inference_mode()
    def generate(
        self,
        prompt: torch.Tensor | None = None,
        conditions: list[ConditioningAttributes] | None = None,
        num_samples: int | None = None,
        max_gen_len: int = 256,
        use_sampling: bool = True,
        temp: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        cfg_coef: float | None = None,
        early_stop_on_token: int | None = None,
        beam_size: int = 1,
        beam_length_score_alpha: float = 0.75,
        forbidden_tokens: torch.Tensor | list[int] | None = None,
        generator: torch.Generator | None = None,
        early_stop_check_interval: int = 1,
        trace_collectors=None,
        trace_contexts=None,
        trace_prompt_lengths=None,
        temporal_shift_values: torch.Tensor | None = None,
        temporal_floors: torch.Tensor | None = None,
    ) -> Iterator[torch.Tensor]:
        """Autoregressively generate tokens, yielding one timestep at a time.

        Each yield is a ``[num_samples]`` tensor. For beam_size == 1 (default),
        tokens are yielded as they are generated. For beam_size > 1, beam search
        is run non-streamingly and all tokens are yielded at the end.

        ``forbidden_tokens`` may be shared token ids or a ``[batch, card]``
        boolean mask. The latter preserves independent instrument constraints
        when unrelated sessions share one generation batch.
        """
        assert not self.training
        if early_stop_check_interval < 1:
            raise ValueError("early_stop_check_interval must be positive")
        if trace_collectors is not None and any(trace_collectors) and self._decode_graph_enabled:
            raise ValueError("model tracing cannot be combined with CUDA Graph decode")
        conditions = conditions or []
        if beam_size > 1:
            assert early_stop_on_token is not None, (
                "beam search requires early_stop_on_token"
            )
            if generator is not None:
                raise ValueError("generator is only supported with beam_size=1")
            if temporal_shift_values is not None or temporal_floors is not None:
                raise ValueError("temporal grammar requires beam_size=1")
        device = self.emb.weight.device

        if forbidden_tokens is not None and not isinstance(
            forbidden_tokens, torch.Tensor
        ):
            forbidden_tokens = torch.tensor(
                forbidden_tokens, device=device, dtype=torch.long
            )

        if num_samples is None:
            num_samples = (
                len(conditions)
                if conditions
                else (prompt.shape[0] if prompt is not None else 1)
            )

        cfg_coef = self.cfg_coef if cfg_coef is None else cfg_coef

        cfg_conditions = self.prepare_generation_conditions(conditions, cfg_coef)

        eff_batch = num_samples * beam_size

        if (
            forbidden_tokens is not None
            and forbidden_tokens.dtype == torch.bool
            and beam_size > 1
        ):
            forbidden_tokens = torch.repeat_interleave(
                forbidden_tokens,
                beam_size,
                dim=0,
            )

        # Expand conditions so each beam gets its own copy (interleaved for CFG).
        if beam_size > 1 and cfg_conditions:
            cfg_conditions = {
                k: (
                    torch.repeat_interleave(cond, beam_size, dim=0),
                    torch.repeat_interleave(mask, beam_size, dim=0),
                )
                for k, (cond, mask) in cfg_conditions.items()
            }

        # Initialise generation buffer (eff_batch rows = num_samples × beam_size)
        ungenerated = self.ungenerated_token_id
        gen_sequence = torch.full(
            (eff_batch, max_gen_len + 1),
            ungenerated,
            device=device,
            dtype=torch.long,
        )
        gen_sequence[:, 0] = self.initial_token_id

        start_offset = 0
        if prompt is not None:
            PT = prompt.shape[-1]
            if beam_size > 1:
                prompt = torch.repeat_interleave(prompt, beam_size, dim=0)
            gen_sequence[:, 1 : 1 + PT] = prompt
            ungenerated_steps = (gen_sequence == ungenerated).nonzero()[:, 1]
            start_offset = (
                max(0, int(ungenerated_steps.amin()) - 1)
                if ungenerated_steps.numel()
                else max_gen_len
            )

        prepend_length = sum(cond.shape[1] for cond, _ in cfg_conditions.values())
        cache_seq_len = prepend_length + max_gen_len
        model_state = init_states(
            self,
            batch_size=eff_batch * (1 if cfg_coef == 1.0 else 2),
            sequence_length=cache_seq_len,
        )

        # Accumulated log-prob scores, one per beam row.
        beam_scores = torch.zeros(eff_batch, device=device, dtype=torch.float)

        # For greedy/sampling emit prompt steps now; beam search emits at the end.
        if beam_size == 1:
            for t in range(start_offset):
                yield gen_sequence[:, t + 1]

        last_offset = start_offset - 1
        with self.autocast:
            for offset in range(start_offset, max_gen_len):
                last_offset = offset
                first_iter = offset == start_offset
                input_ = (
                    gen_sequence[:, : offset + 1]
                    if first_iter
                    else gen_sequence[:, offset : offset + 1]
                )

                if beam_size == 1:
                    # ── Standard greedy / sampling path ──────────────────
                    if (
                        early_stop_on_token is not None
                        and offset % early_stop_check_interval == 0
                    ):
                        ended = (gen_sequence == early_stop_on_token).any(dim=1)
                        if ended.all():
                            break

                    this_gen_step = gen_sequence[:, offset + 1]
                    input_T = input_.shape[-1]
                    trace_active = None
                    if trace_collectors is not None and any(trace_collectors):
                        trace_ended = (
                            (gen_sequence == early_stop_on_token).any(dim=1).tolist()
                            if early_stop_on_token is not None
                            else [False] * gen_sequence.shape[0]
                        )
                        trace_active = tuple(
                            offset >= prompt_length and not row_ended
                            for prompt_length, row_ended in zip(
                                trace_prompt_lengths
                                or (0,) * gen_sequence.shape[0],
                                trace_ended,
                                strict=True,
                            )
                        )
                    next_token = self._sample_next_token(
                        input_,
                        cfg_conditions,
                        model_state,
                        first_step=first_iter,
                        use_sampling=use_sampling,
                        temp=temp,
                        top_k=top_k,
                        top_p=top_p,
                        cfg_coef=cfg_coef,
                        forbidden_tokens=forbidden_tokens,
                        sample_mask=this_gen_step == ungenerated,
                        generator=generator,
                        trace_collectors=trace_collectors,
                        trace_contexts=trace_contexts,
                        trace_active=trace_active,
                        temporal_shift_values=temporal_shift_values,
                        temporal_floors=temporal_floors,
                    )  # [B]
                    increment_steps(
                        self.transformer,
                        model_state,
                        increment=input_T
                        + (prepend_length if first_iter else 0),
                    )

                    next_token = torch.where(
                        this_gen_step == ungenerated, next_token, this_gen_step
                    )
                    if temporal_shift_values is not None:
                        assert temporal_floors is not None
                        temporal_floors.copy_(
                            torch.maximum(
                                temporal_floors,
                                temporal_shift_values.index_select(0, next_token),
                            )
                        )
                    gen_sequence[:, offset + 1] = next_token

                    yield gen_sequence[:, offset + 1]  # [num_samples]

                else:
                    # ── Beam search step ──────────────────────────────────
                    logits = self._compute_logits(
                        input_,
                        cfg_conditions,
                        model_state,
                        first_step=first_iter,
                        cfg_coef=cfg_coef,
                        forbidden_tokens=forbidden_tokens,
                    )  # [eff_batch, card]
                    input_T = input_.shape[-1]
                    increment_steps(
                        self.transformer,
                        model_state,
                        increment=input_T + (prepend_length if first_iter else 0),
                    )

                    log_probs = torch.log_softmax(logits.float(), dim=-1)

                    # Top beam_size candidate tokens per current beam
                    topk_scores, topk_tokens = torch.topk(
                        log_probs, k=beam_size, dim=-1
                    )

                    # Track which beams have already emitted EOS
                    eos_mask = gen_sequence == early_stop_on_token
                    beam_has_ended = eos_mask.any(dim=-1)
                    eos_pos = eos_mask.int().argmax(dim=-1).clamp(min=1)
                    beam_lengths = torch.where(
                        beam_has_ended,
                        eos_pos,
                        torch.full_like(eos_pos, offset + 1),
                    )

                    # Finished beams: don't expand further
                    topk_scores = torch.where(
                        beam_has_ended.unsqueeze(-1),
                        torch.zeros_like(topk_scores),
                        topk_scores,
                    )

                    # Length-normalized candidate scores: [eff_batch, beam_size]
                    lp = 1.0 / (beam_lengths.float() ** beam_length_score_alpha)
                    cand = (beam_scores.unsqueeze(-1) + topk_scores) * lp.unsqueeze(-1)

                    # Reshape to [num_samples, beam_size²] for cross-beam selection
                    cand_2d = cand.reshape(num_samples, beam_size * beam_size)

                    if offset == start_offset:
                        # All beams identical at start — take first beam_size tokens
                        new_scores = cand_2d[:, :beam_size]
                        best_idx = (
                            torch.arange(beam_size, device=device)
                            .unsqueeze(0)
                            .expand(num_samples, -1)
                        )
                    else:
                        new_scores, best_idx = torch.topk(cand_2d, k=beam_size, dim=-1)

                    # Decode flat index → (prev_beam_within_sample, token_rank)
                    prev_local = (best_idx // beam_size).reshape(-1)
                    tok_rank = (best_idx % beam_size).reshape(-1)

                    # Map to global row indices in [eff_batch, …] tensors
                    sample_base = (
                        torch.arange(num_samples, device=device).repeat_interleave(
                            beam_size
                        )
                        * beam_size
                    )
                    prev_global = sample_base + prev_local

                    # Token for each new beam
                    next_token = topk_tokens[prev_global, tok_rank]

                    # Update beam scores (store un-normalized for the next step)
                    beam_scores = new_scores.reshape(-1) / lp[prev_global]

                    # Reorder generation sequences to match winning beams
                    gen_sequence = gen_sequence[prev_global]

                    # Reorder KV by permuting the *table*, not the storage.
                    # Advanced indexing on the cache copies, which silently
                    # detaches a borrowed arena from the pool range still lent
                    # to it; and it is only correct at all while the table is
                    # the identity, because permuting storage under a
                    # non-identity table leaves every entry stale. Addressing
                    # is the table's job either way.
                    for state in model_state.values():
                        arena = state.get("kv")
                        if arena is None:
                            continue
                        if arena.rows == 2 * eff_batch:  # CFG-doubled cache
                            reorder = torch.cat(
                                [prev_global, prev_global + eff_batch]
                            )
                        else:
                            reorder = prev_global
                        arena.reorder(reorder)

                    # Write next token (respecting pre-filled prompt positions)
                    this_step = gen_sequence[:, offset + 1]
                    next_token = torch.where(
                        this_step == ungenerated, next_token, this_step
                    )
                    gen_sequence[:, offset + 1] = next_token

                    # Early stop when every beam in every sample has emitted EOS
                    if (gen_sequence == early_stop_on_token).any(dim=-1).all():
                        break

        # Beam search: select best beam per sample and yield all tokens at once
        if beam_size > 1:
            best_beam = beam_scores.reshape(num_samples, beam_size).argmax(dim=-1)
            best_global = (
                torch.arange(num_samples, device=device) * beam_size + best_beam
            )
            best_sequence = gen_sequence[best_global]  # [num_samples, T]
            for t in range(last_offset + 1):
                yield best_sequence[:, t + 1]
