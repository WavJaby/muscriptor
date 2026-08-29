"""Causal streaming transformer for muscriptor inference."""

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from muscriptor.modules.attention_backends import (
    AttentionBackend,
    RaggedLayout,
    TorchDenseBackend,
)
from muscriptor.modules.streaming import ModelState, State, StatefulModule


def position_capacity_for(sequence_length: int) -> int:
    """Size the sinusoidal position table above the KV length it serves.

    The table is a pure function of the position index with no learned
    parameters, so extending it is exact rather than an approximation, and it
    costs `capacity x d_model` scalars against a KV cache that is larger by
    orders of magnitude. Sizing it to exactly the KV length made an
    off-by-a-few row index a *device-side assert* instead of a Python error:
    that poisons the CUDA context and kills every unrelated session sharing the
    device. Headroom here cannot make a wrong position right, but it moves the
    failure to the KV capacity check, which reports it as a contained error.

    The band mirrors the convention `GenerationRequest.initial_kv_capacity_bucket`
    already uses for the same purpose.
    """

    return sequence_length + max(128, (sequence_length + 3) // 4)


def row_canonical_linear(
    input_: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Apply independent 1xK GEMMs in one active-row batched call."""
    batch_weight = weight.t().unsqueeze(0).expand(input_.shape[0], -1, -1)
    return torch.bmm(input_, batch_weight)


class RowCanonicalLinear(nn.Linear):
    """Linear layer with an opt-in width-invariant CUDA decode path."""

    row_canonical_enabled = False
    row_canonical_calls: int

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.row_canonical_calls = 0
        self.row_canonical_fallbacks: dict[str, int] = {}
        self._row_canonical_weight: torch.Tensor | None = None

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        if self.row_canonical_enabled:
            reason = next(
                (
                    name
                    for condition, name in (
                        (not input_.is_cuda, "not_cuda"),
                        (
                            input_.dtype not in {torch.float16, torch.float32},
                            f"dtype_{input_.dtype}",
                        ),
                        (input_.ndim != 3, f"rank_{input_.ndim}"),
                        (
                            input_.ndim == 3 and input_.shape[1] != 1,
                            "not_decode",
                        ),
                        (self.bias is not None, "bias"),
                    )
                    if condition
                ),
                None,
            )
            if reason is None:
                if (
                    self._row_canonical_weight is None
                    or self._row_canonical_weight.dtype != input_.dtype
                    or self._row_canonical_weight.device != input_.device
                ):
                    self._row_canonical_weight = self.weight.to(input_.dtype)
                self.row_canonical_calls += 1
                return row_canonical_linear(
                    input_,
                    self._row_canonical_weight,
                )
            self.row_canonical_fallbacks[reason] = (
                self.row_canonical_fallbacks.get(reason, 0) + 1
            )
        return F.linear(input_, self.weight, self.bias)


def create_sin_embedding(
    positions: torch.Tensor,
    dim: int,
    max_period: float = 10000,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    assert dim % 2 == 0
    half_dim = dim // 2
    positions = positions.to(dtype)
    adim = torch.arange(half_dim, device=positions.device, dtype=dtype).view(1, 1, -1)
    max_period_tensor = torch.full([], max_period, device=positions.device, dtype=dtype)
    phase = positions / (max_period_tensor ** (adim / (half_dim - 1)))
    return torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)


class StreamingMultiheadAttention(StatefulModule):
    """Causal multi-head self-attention with a preallocated KV cache."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attention_backend: AttentionBackend | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dim_per_head = embed_dim // num_heads
        self.attention_backend = attention_backend or TorchDenseBackend()

        in_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False, **factory_kwargs)
        self.in_proj_weight = in_proj.weight
        self.in_proj_bias = in_proj.bias
        self.row_canonical_in_proj_enabled = False
        self.row_canonical_in_proj_calls = 0
        self._row_canonical_in_proj_weight: torch.Tensor | None = None
        self.out_proj = RowCanonicalLinear(
            embed_dim, embed_dim, bias=False, **factory_kwargs
        )

    def init_state(self, batch_size: int, sequence_length: int) -> State:
        weight = self.in_proj_weight
        return self.attention_backend.init_state(
            batch_size=batch_size,
            sequence_length=sequence_length,
            num_heads=self.num_heads,
            head_dim=self.dim_per_head,
            device=weight.device,
            dtype=weight.dtype,
        )

    def increment_step(self, state: State, increment: int = 1) -> None:
        self.attention_backend.increment_step(state, increment)

    def increment_rows(
        self,
        state: State,
        rows: torch.Tensor,
        *,
        increment: int = 1,
        host_rows: tuple[int, ...] | None = None,
    ) -> None:
        self.attention_backend.increment_rows(
            state,
            rows,
            increment,
            host_rows,
        )

    def reset_rows(
        self,
        state: State,
        rows: torch.Tensor,
        *,
        offset: int = 0,
        host_rows: tuple[int, ...] | None = None,
    ) -> None:
        self.attention_backend.reset_rows(state, rows, offset, host_rows)

    def copy_rows_from(
        self,
        state: State,
        source_state: State,
        destination_rows: torch.Tensor,
        source_rows: torch.Tensor,
        destination_host_rows: tuple[int, ...] | None = None,
        source_host_rows: tuple[int, ...] | None = None,
    ) -> None:
        self.attention_backend.copy_rows_from(
            state,
            source_state,
            destination_rows,
            source_rows,
            destination_host_rows,
            source_host_rows,
        )

    def forward(
        self,
        query: torch.Tensor,
        model_state: ModelState | None = None,
    ):
        state = self.get_state(model_state)
        if (
            self.row_canonical_in_proj_enabled
            and query.is_cuda
            and query.dtype in {torch.float16, torch.float32}
            and query.ndim == 3
            and query.shape[1] == 1
        ):
            if (
                self._row_canonical_in_proj_weight is None
                or self._row_canonical_in_proj_weight.dtype != query.dtype
                or self._row_canonical_in_proj_weight.device != query.device
            ):
                self._row_canonical_in_proj_weight = self.in_proj_weight.to(
                    query.dtype
                )
            self.row_canonical_in_proj_calls += 1
            projected = row_canonical_linear(
                query,
                self._row_canonical_in_proj_weight,
            )
        else:
            projected = F.linear(query, self.in_proj_weight)
        packed = rearrange(projected, "b t (p h d) -> b t p h d", p=3, h=self.num_heads)
        q, k, v = packed.unbind(dim=2)

        k, v, valid_ranges = self.attention_backend.complete_kv(k, v, state)
        dtype = q.dtype
        x = self.attention_backend.attend(q, k, v, valid_ranges)
        x = x.transpose(1, 2).to(dtype)

        x = rearrange(x, "b t h d -> b t (h d)")
        x = self.out_proj(x)
        return x

    def forward_ragged(
        self,
        query: torch.Tensor,
        layout: RaggedLayout,
        model_state: ModelState | None = None,
    ) -> torch.Tensor:
        """Run a packed first-token attention reference path.

        ``query`` is ``[total_tokens, embed_dim]`` and rows are described by
        ``layout``. This path is intentionally limited to fresh rows: a
        production implementation must merge historical KV ranges directly
        in its packed kernel instead of falling back to per-row materializing.
        """
        if query.ndim != 2 or query.shape[0] != layout.token_count:
            raise ValueError("packed query does not match ragged layout")
        if not getattr(self.attention_backend, "supports_packed_ragged", False):
            raise NotImplementedError(
                f"{self.attention_backend.name} has no packed ragged path"
            )
        state = self.get_state(model_state)
        if state is not None:
            offsets = state.get("row_offsets_host")
            if offsets is not None and any(offsets):
                raise NotImplementedError(
                    "packed ragged reference path requires fresh KV rows"
                )

        projected = F.linear(query, self.in_proj_weight)
        packed = projected.view(
            layout.token_count, 3, self.num_heads, self.dim_per_head
        )
        q, k, v = packed.unbind(dim=1)
        if state is not None:
            self.attention_backend.complete_kv_ragged(k, v, state, layout)
        attended = self.attention_backend.attend_ragged(q, k, v, layout)
        x = attended.reshape(layout.token_count, self.embed_dim).to(query.dtype)
        return self.out_proj(x)


class StreamingTransformerLayer(nn.Module):
    """Pre-norm transformer block: self-attention + GELU FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int = 2048,
        attention_backend: AttentionBackend | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.self_attn = StreamingMultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            attention_backend=attention_backend,
            **factory_kwargs,
        )
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5, **factory_kwargs)
        self.linear1 = RowCanonicalLinear(
            d_model, dim_feedforward, bias=False, **factory_kwargs
        )
        self.linear2 = RowCanonicalLinear(
            dim_feedforward, d_model, bias=False, **factory_kwargs
        )

    def forward(
        self,
        x: torch.Tensor,
        model_state: ModelState | None = None,
    ):
        x = x + self.self_attn(self.norm1(x), model_state=model_state)
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x

    def forward_ragged(
        self,
        x: torch.Tensor,
        layout: RaggedLayout,
        model_state: ModelState | None = None,
    ) -> torch.Tensor:
        """Run one packed causal layer over independent fresh rows."""
        x = x + self.self_attn.forward_ragged(
            self.norm1(x), layout, model_state=model_state
        )
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x


class StreamingTransformer(StatefulModule):
    """Stack of causal streaming transformer layers with sinusoidal positions."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int = 2048,
        max_period: float = 10_000,
        attention_backend: AttentionBackend | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.max_period = max_period
        self.d_model = d_model
        self._position_tables: dict[
            tuple[torch.device, int, torch.dtype], torch.Tensor
        ] = {}
        self.layers = nn.ModuleList(
            [
                StreamingTransformerLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    attention_backend=attention_backend,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )

    def init_state(self, batch_size: int, sequence_length: int) -> State:
        device = self.layers[0].norm2.weight.device
        return {
            "offsets": torch.zeros(batch_size, dtype=torch.long, device=device),
            "position_capacity": position_capacity_for(sequence_length),
        }

    def _position_table(
        self,
        device: torch.device,
        sequence_length: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (device, sequence_length, dtype)
        table = self._position_tables.get(key)
        if table is None:
            positions = torch.arange(sequence_length, device=device).view(1, -1, 1)
            table = create_sin_embedding(
                positions,
                self.d_model,
                max_period=self.max_period,
                dtype=torch.float32,
            ).squeeze(0).to(dtype)
            self._position_tables[key] = table
        return table

    def increment_step(self, state: State, increment: int = 1) -> None:
        # Preserve storage identity for CUDA Graph replay and runtimes that
        # bind state tensor addresses once.
        state["offsets"].add_(increment)

    def increment_rows(
        self,
        state: State,
        rows: torch.Tensor,
        *,
        increment: int = 1,
        host_rows: tuple[int, ...] | None = None,
    ) -> None:
        del host_rows
        state["offsets"][rows] += increment

    def reset_rows(
        self,
        state: State,
        rows: torch.Tensor,
        *,
        offset: int = 0,
        host_rows: tuple[int, ...] | None = None,
    ) -> None:
        del host_rows
        state["offsets"][rows] = offset

    def copy_rows_from(
        self,
        state: State,
        source_state: State,
        destination_rows: torch.Tensor,
        source_rows: torch.Tensor,
        destination_host_rows: tuple[int, ...] | None = None,
        source_host_rows: tuple[int, ...] | None = None,
    ) -> None:
        # Device to device, so the host indices buy nothing here.
        del destination_host_rows, source_host_rows
        state["offsets"][destination_rows] = source_state["offsets"][source_rows]

    def forward(
        self,
        x: torch.Tensor,
        prepend_length: int = 0,
        model_state: ModelState | None = None,
    ):
        del prepend_length  # unused; positions come from state['offsets']
        B, T, C = x.shape
        state = self.get_state(model_state)
        offsets = (
            state["offsets"]
            if state is not None
            else torch.zeros(B, dtype=torch.long, device=x.device)
        )
        if state is not None and "active_rows" in state:
            offsets = offsets.index_select(0, state["active_rows"])
        if offsets.shape[0] != B:
            raise RuntimeError("compute rows do not match selected state rows")

        if state is None:
            positions = torch.arange(T, device=x.device).view(1, -1)
            positions = positions + offsets.view(-1, 1)
            pos_emb = create_sin_embedding(
                positions.unsqueeze(-1),
                C,
                max_period=self.max_period,
                dtype=torch.float32,
            ).to(x.dtype)
        else:
            position_table = self._position_table(
                x.device,
                state["position_capacity"],
                x.dtype,
            )
            if T == 1:
                pos_emb = position_table.index_select(0, offsets).unsqueeze(1)
            else:
                positions = torch.arange(T, device=x.device).view(1, -1)
                positions = positions + offsets.view(-1, 1)
                pos_emb = position_table[positions]
        x = x + pos_emb

        for layer in self.layers:
            x = layer(x, model_state=model_state)
        return x

    def forward_ragged(
        self,
        x: torch.Tensor,
        layout: RaggedLayout,
        model_state: ModelState | None = None,
    ) -> torch.Tensor:
        """Run packed causal layers over variable-length independent rows.

        This is an architecture-neutral correctness path for first-token
        prefill. It fills each layer's KV cache, but requires fresh rows and
        uses the backend's standard-operator ragged oracle.
        """
        if x.ndim != 2 or x.shape[0] != layout.token_count:
            raise ValueError("packed input does not match ragged layout")
        state = self.get_state(model_state)
        if state is not None:
            offsets = state["offsets"]
            if torch.any(offsets != 0):
                raise NotImplementedError(
                    "packed ragged reference path requires fresh transformer rows"
                )
        positions = layout.local_positions(device=x.device)
        if state is None:
            pos_emb = create_sin_embedding(
                positions.view(1, -1, 1),
                self.d_model,
                max_period=self.max_period,
                dtype=torch.float32,
            ).squeeze(0).to(x.dtype)
        else:
            position_table = self._position_table(
                x.device,
                state["position_capacity"],
                x.dtype,
            )
            if layout.token_count and positions.max() >= position_table.shape[0]:
                raise ValueError("packed row exceeds transformer position capacity")
            pos_emb = position_table.index_select(0, positions)
        x = x + pos_emb

        for layer in self.layers:
            x = layer.forward_ragged(x, layout, model_state=model_state)
        if state is not None:
            state["offsets"].copy_(
                torch.tensor(layout.row_lengths, dtype=torch.long, device=x.device)
            )
        return x
