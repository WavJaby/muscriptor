"""Stateful module API.

Each :class:`StatefulModule` exposes :meth:`init_state` returning a dict of
per-module tensors. :func:`init_states` walks an ``nn.Module`` tree, calls
``init_state`` on every stateful submodule, and returns a ``dict[name -> state]``
that callers thread through ``forward`` via a ``model_state`` argument.

State is mutated only by :meth:`increment_step` (called explicitly via
:func:`increment_steps`) and by ``forward`` writing into preallocated buffers
at known offsets.  No magic context manager, no implicit per-module storage.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any
from weakref import WeakKeyDictionary

import torch
from torch import nn

from muscriptor.modules.paged_kv import SharedBlockTables

State = dict[str, Any]
ModelState = dict[str, State]


class StatefulModule(ABC, nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._module_absolute_name: str | None = None

    @abstractmethod
    def init_state(self, batch_size: int, sequence_length: int) -> State:
        raise NotImplementedError

    def increment_step(self, state: State, increment: int = 1) -> None:
        pass

    def increment_rows(
        self,
        state: State,
        rows: torch.Tensor,
        *,
        increment: int = 1,
        host_rows: tuple[int, ...] | None = None,
    ) -> None:
        """Advance selected physical rows after a ragged decode step."""
        del rows, host_rows
        self.increment_step(state, increment)

    def reset_rows(
        self,
        state: State,
        rows: torch.Tensor,
        *,
        offset: int = 0,
        host_rows: tuple[int, ...] | None = None,
    ) -> None:
        """Reset selected physical batch rows before hot replacement."""
        del state, rows, offset, host_rows

    def copy_rows_from(
        self,
        state: State,
        source_state: State,
        destination_rows: torch.Tensor,
        source_rows: torch.Tensor,
        destination_host_rows: tuple[int, ...] | None = None,
        source_host_rows: tuple[int, ...] | None = None,
    ) -> None:
        """Transplant prepared private rows into fixed physical slots."""
        del state, source_state, destination_rows, source_rows
        del destination_host_rows, source_host_rows

    def get_state(self, model_state: ModelState | None) -> State | None:
        if model_state is None or self._module_absolute_name is None:
            return None
        return model_state.get(self._module_absolute_name)


def init_states(model: nn.Module, batch_size: int, sequence_length: int) -> ModelState:
    """Allocate state for every :class:`StatefulModule` reachable from ``model``.

    Side effect: each stateful submodule has its ``_module_absolute_name`` set
    so subsequent ``get_state`` calls can find its slot.
    """
    # **All the layers or none of them, and no longer by construction.** A
    # paged arena reserves nothing at open, so for that layout there is no
    # request the supply can serve for one layer and refuse for the next, and
    # the retry this replaced was deleted on exactly that reasoning.
    #
    # `mapped_whole` puts the possibility back: each layer takes every block it
    # will address up front, so layer N can be refused after N-1 have been
    # served. Fragmentation can no longer cause that -- a mapped-whole lease is
    # taken from wherever the supply has pages -- but exhaustion still can. The
    # refusal is a real runtime condition the admission path answers; a
    # *partial* state is not, because its earlier layers hold pages nothing will
    # ever return, and a page never returned is a permanently smaller device.
    #
    # So the guarantee is unwound rather than constructed. Deliberately not a
    # retry: retrying assumes the supply will differ next time, and a caller
    # that can preempt is better placed to decide that than this loop is.
    result: ModelState = {}
    try:
        for module_name, module in model.named_modules():
            if isinstance(module, StatefulModule):
                module._module_absolute_name = module_name
                result[module_name] = module.init_state(
                    batch_size, sequence_length
                )
    except BaseException:
        release_state_blocks(result)
        raise
    return result


def release_state_blocks(model_state: ModelState) -> None:
    """Return every KV range this state borrowed, once.

    Dropping the reference is not enough: the pages are a range inside a pool
    that outlives the state, and nothing frees them but this. A state that
    borrowed nothing -- the measurement paths, which cannot come from the pool
    that measurement sizes -- passes through untouched.
    """
    for state in model_state.values():
        arena = state.get("kv")
        if arena is not None:
            arena.release()


def bind_continuous_decode_metadata(model_state: ModelState) -> None:
    """Share one GPU offset table across a fixed-slot decode state.

    Transformer positions and every attention layer advance in lockstep during
    continuous Tq=1 decode. Keeping duplicate offset tensors makes each token
    launch one identical indexed increment per layer. The transformer owns the
    canonical tensor; one attention state owns the diagnostic host mirror and
    valid-start table while every layer retains its private KV payload.
    """
    transformer_state = next(
        (
            state
            for state in model_state.values()
            if "offsets" in state and "position_capacity" in state
        ),
        None,
    )
    if transformer_state is None:
        raise RuntimeError("continuous decode requires transformer offsets")
    offsets = transformer_state["offsets"]
    starts = torch.zeros_like(offsets)
    offsets_host = [0] * offsets.numel()
    starts_host = [0] * offsets.numel()
    first = True
    for state in model_state.values():
        if "kv" not in state or "row_offsets" not in state:
            continue
        state["row_offsets"] = offsets
        state["valid_starts"] = starts
        state["row_offsets_host"] = offsets_host
        state["valid_starts_host"] = starts_host
        state["shared_offset_tensor"] = True
        state["shared_metadata_owner"] = first
        first = False
    if first:
        raise RuntimeError("continuous decode requires attention cache state")
    # The same idea one level down: every layer maps the same logical extent
    # for a row, so N tables are N copies of one fact and N host-to-device
    # copies per quantum to keep them agreeing.
    tables = SharedBlockTables(
        tuple(state["kv"] for state in model_state.values() if "kv" in state)
    )
    for state in model_state.values():
        if "kv" in state:
            state["block_tables"] = tables


#: Stateful submodules per model root; see `_stateful_modules`.
_STATEFUL_MODULES: "WeakKeyDictionary[nn.Module, tuple[StatefulModule, ...]]" = (
    WeakKeyDictionary()
)


def _stateful_modules(model: nn.Module) -> tuple["StatefulModule", ...]:
    """Every stateful submodule under `model`, walked once per root.

    Four functions here drove the same `named_modules()` filter by hand, and
    the walk is per call: `increment_state_rows` runs it every eager step and
    every replayed token. `grow_state_rows` removed its own walk by asking the
    state instead -- these four cannot, because they call a method ON each
    module, so the walk is cached rather than deleted.

    Cached on the root, never on the names: `init_states` may be re-run on a
    different subtree and re-stamp `_module_absolute_name`, so the name is
    read at call time and only the module set is remembered. A model's module
    set does not change after it is loaded, which is what makes that safe.
    """
    cached = _STATEFUL_MODULES.get(model)
    if cached is None:
        cached = tuple(
            module
            for _name, module in model.named_modules()
            if isinstance(module, StatefulModule)
        )
        _STATEFUL_MODULES[model] = cached
    return cached


def _named_states(
    model: nn.Module, model_state: ModelState
) -> "Iterator[tuple[StatefulModule, dict]]":
    """Each stateful module beside the slot `init_states` gave it."""
    for module in _stateful_modules(model):
        name = module._module_absolute_name
        if name is not None:
            yield module, model_state[name]


def select_state_rows(
    model_state: ModelState,
    rows: torch.Tensor,
    *,
    host_rows: tuple[int, ...],
) -> None:
    """Map compact compute rows to persistent physical state rows."""
    if rows.ndim != 1 or rows.numel() != len(host_rows):
        raise ValueError("state row selection must be one-dimensional")
    for state in model_state.values():
        if "offsets" in state or "kv" in state:
            state["active_rows"] = rows
            state["active_rows_host"] = host_rows


def increment_steps(
    model: nn.Module, model_state: ModelState, increment: int = 1
) -> None:
    """Bump the step counter for every stateful submodule of ``model``.

    Uses each module's ``_module_absolute_name`` (set by :func:`init_states`)
    to look up its slot, so this works on subtrees even when ``init_states``
    was called on a different root.
    """
    for module, state in _named_states(model, model_state):
        module.increment_step(state, increment)


def block_tables(model_state: ModelState) -> "SharedBlockTables | None":
    """The one growth surface a bound decode state has, or None if unbound.

    None is a real answer: a prefill state is allocated whole and has nothing
    to grow, which is the same distinction `private_allocation` already draws
    one level down.
    """
    for state in model_state.values():
        tables = state.get("block_tables")
        if tables is not None:
            return tables
    return None


def grow_state_rows(
    model_state: ModelState,
    rows: tuple[int, ...],
    *,
    ahead: int,
) -> None:
    """Map the pages these rows are about to write, in every layer at once.

    No walk over the module tree: the growth decision is one decision for the
    whole state, so asking each layer separately costs a Python pass per
    quantum for an answer that cannot differ between them.
    """
    if ahead < 1:
        raise ValueError("a row grows by at least one position")
    tables = block_tables(model_state)
    if tables is None:
        return
    offsets = _decode_offsets_host(model_state)
    tables.ensure(rows, tuple(int(offsets[row]) + ahead for row in rows))


def _decode_offsets_host(model_state: ModelState) -> list[int]:
    for state in model_state.values():
        offsets = state.get("row_offsets_host")
        if offsets is not None:
            return offsets
    raise RuntimeError("a bound decode state carries a host offset mirror")


def reset_state_rows(
    model: nn.Module,
    model_state: ModelState,
    rows: torch.Tensor,
    *,
    offset: int = 0,
    host_rows: tuple[int, ...] | None = None,
) -> None:
    """Reset selected rows in every stateful module without moving others.

    `host_rows` for the same reason `copy_state_rows` takes it: this drives one
    layer at a time with one tensor, so a `.tolist()` in the callee is paid per
    layer to learn one thing the caller already knows.
    """
    if rows.ndim != 1:
        raise ValueError("rows must be a one-dimensional tensor")
    for module, state in _named_states(model, model_state):
        module.reset_rows(state, rows, offset=offset, host_rows=host_rows)


def increment_state_rows(
    model: nn.Module,
    model_state: ModelState,
    rows: torch.Tensor,
    *,
    increment: int = 1,
    host_rows: tuple[int, ...] | None = None,
) -> None:
    """Advance selected rows while inactive physical slots stay frozen."""
    if rows.ndim != 1:
        raise ValueError("rows must be a one-dimensional tensor")
    for module, state in _named_states(model, model_state):
        module.increment_rows(state, rows, increment=increment, host_rows=host_rows)


def copy_state_rows(
    model: nn.Module,
    model_state: ModelState,
    source_state: ModelState,
    destination_rows: torch.Tensor,
    source_rows: torch.Tensor,
    *,
    destination_host_rows: tuple[int, ...] | None = None,
    source_host_rows: tuple[int, ...] | None = None,
) -> None:
    """Copy prepared state rows into stable slots across all stateful modules.

    The host row indices are optional and worth passing: this loop calls one
    layer at a time with the *same* two tensors, so a `.tolist()` inside the
    callee is paid once per layer to learn one thing. The caller built the
    tensors from Python integers, so it can hand them over instead.
    """
    if destination_rows.ndim != 1 or source_rows.ndim != 1:
        raise ValueError("state row indices must be one-dimensional tensors")
    if destination_rows.shape != source_rows.shape:
        raise ValueError("source and destination row counts must match")
    for module, state in _named_states(model, model_state):
        module.copy_rows_from(
            state,
            source_state[module._module_absolute_name],
            destination_rows,
            source_rows,
            destination_host_rows,
            source_host_rows,
        )
