"""Deterministic candidate selection for anomalous chunk generation."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Literal

import torch

from muscriptor.generation_anomaly import semantic_gzip_ratio, semantic_symbol
from muscriptor.tokenizer.notes import Event

RecoveryCandidateName = Literal["overlap_replay", "tie_only", "primary"]


@dataclass(frozen=True)
class RecoveryCandidateDiagnostics:
    name: RecoveryCandidateName
    prompt_tokens: int
    generated_tokens: int
    emitted_eos: bool
    structural_valid: bool
    invalid_reason: str | None
    gzip_ratio: float


@dataclass(frozen=True)
class RecoveryDiagnosticsEvent:
    chunk_index: int
    seek_time: float
    trigger_reason: str
    trigger_token_index: int
    base_seed: int
    derived_seed: int
    attempt: int
    execution: Literal["sequential"]
    candidates: tuple[RecoveryCandidateDiagnostics, ...]
    selected_candidate: RecoveryCandidateName
    selection_reason: str


def derive_recovery_seed(base_seed: int, chunk_index: int, attempt: int) -> int:
    """Derive a stable signed-63-bit seed without coupling candidate identity."""
    if min(base_seed, chunk_index, attempt) < 0:
        raise ValueError("recovery seed inputs must be non-negative")
    digest = hashlib.blake2b(digest_size=8)
    digest.update(b"muscriptor-recovery-v1")
    digest.update(struct.pack(">QQQ", base_seed, chunk_index, attempt))
    return int.from_bytes(digest.digest(), "big") & ((1 << 63) - 1)


def make_recovery_generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a private generator matching the sampling device where supported."""
    generator_device: torch.device | str = "cpu" if device.type == "mps" else device
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(seed)
    return generator


def evaluate_candidate(
    name: RecoveryCandidateName,
    tokens: list[int],
    prompt_tokens: int,
    emitted_eos: bool,
    vocab: list[Event],
) -> RecoveryCandidateDiagnostics:
    """Validate chunk grammar and score only the generated suffix."""
    reason = _structural_invalid_reason(tokens, vocab)
    if not emitted_eos:
        reason = "missing_eos"
    generated = tokens[prompt_tokens:]
    symbols = [semantic_symbol(vocab[token]) for token in generated]
    return RecoveryCandidateDiagnostics(
        name=name,
        prompt_tokens=prompt_tokens,
        generated_tokens=len(generated),
        emitted_eos=emitted_eos,
        structural_valid=reason is None,
        invalid_reason=reason,
        gzip_ratio=semantic_gzip_ratio(symbols),
    )


def select_candidate(
    candidates: tuple[RecoveryCandidateDiagnostics, ...],
) -> tuple[RecoveryCandidateName, str]:
    """Select the least repetitive valid candidate with stable tie-breaking."""
    valid = [candidate for candidate in candidates if candidate.structural_valid]
    if not valid:
        raise RuntimeError("recovery produced no structurally valid EOS candidate")
    selected = min(valid, key=lambda candidate: (candidate.gzip_ratio, candidate.name))
    if len(valid) == 1:
        return selected.name, "only_valid_candidate"
    return selected.name, "lowest_semantic_gzip_ratio"


def _structural_invalid_reason(tokens: list[int], vocab: list[Event]) -> str | None:
    in_prologue = True
    program_seen = False
    for token in tokens:
        if token < 0 or token >= len(vocab):
            return "invalid_token"
        event = vocab[token]
        if not in_prologue:
            continue
        if event.type == "tie":
            in_prologue = False
        elif event.type == "shift":
            return "shift_before_tie"
        elif event.type == "program":
            program_seen = True
        elif event.type == "pitch" and not program_seen:
            return "pitch_without_program_in_tie"
    return "missing_tie" if in_prologue else None
