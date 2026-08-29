"""Opt-in token decision traces, retained on the host until finalization.

Retained off-device deliberately. The capacity solver sizes decode widths
against a device budget that has no term for a diagnostic buffer, so keeping up
to `max_mib` of trace on the GPU made the scheduler plan widths it could not
afford — measured 2026-08-20 as `no resource-feasible transition for device`,
on a run that succeeded with the identical configuration and no trace. A trace
run is a diagnostic, not a throughput measurement, so the per-step copy to host
is the right trade.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch

TraceLevel = Literal["off", "logits", "final-hidden"]


@dataclass
class ModelTraceCollector:
    level: TraceLevel
    max_mib: int = 256
    contexts: list[tuple[object, ...]] = field(default_factory=list)
    _hidden: list[torch.Tensor] = field(default_factory=list)
    _logits: list[torch.Tensor] = field(default_factory=list)
    _top_ids: list[torch.Tensor] = field(default_factory=list)
    _top_logits: list[torch.Tensor] = field(default_factory=list)
    _chosen: list[torch.Tensor] = field(default_factory=list)
    _logsumexp: list[torch.Tensor] = field(default_factory=list)
    _batch_contexts: list[tuple[object, ...]] = field(default_factory=list)
    _bytes: int = 0

    @staticmethod
    def reduce(hidden, logits):
        """The device-side half of a trace step: everything worth keeping.

        Split out so a captured CUDA Graph can run it. `topk`, `logsumexp` and
        the dtype casts are ordinary tensor arithmetic and capture fine; what
        cannot go inside a graph is the `.cpu()` copy and the Python
        bookkeeping, and those belong after the replay either way.

        Returns device tensors. The caller decides when they cross to the host.
        """
        values = logits.detach().float()
        top_logits, top_ids = torch.topk(values, min(16, values.shape[-1]))
        return (
            values.to(torch.float16),
            top_ids,
            top_logits,
            torch.logsumexp(values, dim=-1),
            None if hidden is None else hidden.detach().to(torch.float16),
        )

    def append(self, hidden, logits, chosen, *, context=()) -> None:
        if self.level == "off":
            return
        keep = self.reduce(
            hidden if self.level == "final-hidden" else None, logits
        )
        self.observe(*keep, chosen, rows=logits.shape[0], context=context)

    def observe(
        self,
        logits_fp16,
        top_ids,
        top_logits,
        logsumexp,
        hidden_fp16,
        chosen,
        *,
        rows: int,
        context=(),
    ) -> None:
        """Retain one already-reduced step. The only place bookkeeping lives.

        `append` computes the reduction eagerly and lands here; a graph replay
        computes it on device inside the capture and lands here too. Two copies
        of this accounting would have to be kept equal by hand, and the byte cap
        is exactly the kind of thing that drifts.
        """
        logits_fp16 = logits_fp16.cpu()
        top_ids = top_ids.cpu()
        top_logits = top_logits.cpu()
        logsumexp = logsumexp.cpu()
        chosen = chosen.detach().to(torch.uint16).cpu()
        hidden_fp16 = None if hidden_fp16 is None else hidden_fp16.cpu()
        items = [logits_fp16, top_ids, top_logits, chosen, logsumexp] + (
            [hidden_fp16] if hidden_fp16 is not None else []
        )
        added = sum(x.numel() * x.element_size() for x in items)
        if self._bytes + added > self.max_mib * 1024 * 1024:
            raise RuntimeError(f"MuScriptor model trace exceeded {self.max_mib} MiB")
        self.contexts.extend([tuple(context)] * rows)
        self._logits.append(logits_fp16)
        self._top_ids.append(top_ids.to(torch.uint16))
        self._top_logits.append(top_logits)
        self._chosen.append(chosen)
        self._logsumexp.append(logsumexp)
        self._batch_contexts.append(tuple(context))
        if hidden_fp16 is not None:
            self._hidden.append(hidden_fp16)
        self._bytes += added

    @property
    def rows(self):
        return len(self.contexts)

    def finalize_bytes(self) -> tuple[bytes, dict[str, object]]:
        """Serialize the trace for an optional artifact sink."""
        grouped: dict[tuple[int, int], list[int]] = {}
        # `append` only retains hidden states at "final-hidden", so this pairing
        # is only well-formed there; running it unguarded made every "logits"
        # trace die at finalization on `strict=True`.
        if self.level == "final-hidden":
            for index, (hidden, logits) in enumerate(
                zip(self._hidden, self._logits, strict=True)
            ):
                grouped.setdefault(
                    (hidden.shape[-1], logits.shape[-1]), []
                ).append(index)
        if self.level == "logits":
            for index, logits in enumerate(self._logits):
                grouped.setdefault((0, logits.shape[-1]), []).append(index)

        arrays: dict[str, np.ndarray] = {}
        manifest: list[dict[str, object]] = []
        tensor_sets = {
            "logits": self._logits,
            "top_ids": self._top_ids,
            "top_logits": self._top_logits,
            "chosen": self._chosen,
            "logsumexp": self._logsumexp,
        }
        if self.level == "final-hidden":
            tensor_sets["final_hidden"] = self._hidden
        for group_id, ((hidden_dim, vocab_size), indices) in enumerate(grouped.items()):
            prefix = f"g{group_id}_"
            for name, values in tensor_sets.items():
                arrays[prefix + name] = (
                    torch.cat([values[index] for index in indices]).cpu().numpy()
                )
            contexts: list[tuple[object, ...]] = []
            context_ids: list[int] = []
            for index in indices:
                context = self._batch_contexts[index]
                if context not in contexts:
                    contexts.append(context)
                context_ids.extend(
                    [contexts.index(context)] * self._logits[index].shape[0]
                )
            arrays[prefix + "context_id"] = np.asarray(context_ids, dtype=np.uint16)
            manifest.append(
                {
                    "prefix": prefix,
                    "hidden_dim": hidden_dim,
                    "vocab_size": vocab_size,
                    "rows": len(context_ids),
                    "contexts": contexts,
                }
            )
        arrays["manifest_json"] = np.frombuffer(
            json.dumps(manifest, separators=(",", ":")).encode(), dtype=np.uint8
        )
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        payload = stream.getvalue()
        return payload, {
            "rows": self.rows,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "level": self.level,
            "groups": len(grouped),
        }

    def finalize(self, path: Path) -> dict[str, object]:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload, descriptor = self.finalize_bytes()
        path.write_bytes(payload)
        return {"path": str(path.resolve()), **descriptor}
