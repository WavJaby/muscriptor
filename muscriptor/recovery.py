"""Verification-driven recovery candidate validation and selection."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Literal

import torch

from muscriptor.overlap import OverlapMatch
from muscriptor.tokenizer.notes import Event

RecoveryCandidateName = Literal[
    "shifted_replay",
    "new_seed",
    "secondary_model",
    "primary",
]
VERIFY_RECOVERY_THRESHOLD = 0.80


@dataclass(frozen=True)
class RecoveryCandidateDiagnostics:
    name: RecoveryCandidateName
    prompt_tokens: int
    generated_tokens: int
    emitted_eos: bool
    structural_valid: bool
    invalid_reason: str | None
    verification_match: OverlapMatch
    model_name: str | None = None
    sampling: bool | None = None
    condition_seek_time: float | None = None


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
    trigger_match: OverlapMatch
    candidates: tuple[RecoveryCandidateDiagnostics, ...]
    selected_candidate: RecoveryCandidateName
    selection_reason: str


def verification_requests_recovery(
    match: OverlapMatch,
    threshold: float = VERIFY_RECOVERY_THRESHOLD,
) -> bool:
    """Request recovery only for informative verification below the threshold."""
    return (
        match.informative
        and match.score is not None
        and match.comparable_evidence >= 4
        and match.score < threshold
    )


def derive_recovery_seed(base_seed: int, chunk_index: int, attempt: int) -> int:
    """Derive a stable signed-63-bit seed for one recovery attempt."""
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
    *,
    verification_match: OverlapMatch,
    allow_missing_eos: bool = False,
    forced_invalid_reason: str | None = None,
    model_name: str | None = None,
    sampling: bool | None = None,
    condition_seek_time: float | None = None,
) -> RecoveryCandidateDiagnostics:
    """Validate EOS/grammar and attach the candidate's verification evidence."""
    reason = _structural_invalid_reason(tokens, vocab)
    if forced_invalid_reason is not None:
        reason = forced_invalid_reason
    elif not emitted_eos and not allow_missing_eos:
        reason = "missing_eos"
    return RecoveryCandidateDiagnostics(
        name=name,
        prompt_tokens=prompt_tokens,
        generated_tokens=len(tokens[prompt_tokens:]),
        emitted_eos=emitted_eos,
        structural_valid=reason is None,
        invalid_reason=reason,
        verification_match=verification_match,
        model_name=model_name,
        sampling=sampling,
        condition_seek_time=condition_seek_time,
    )


def select_candidate(
    candidates: tuple[RecoveryCandidateDiagnostics, ...],
) -> tuple[RecoveryCandidateName, str]:
    """Select the structurally valid candidate with the highest verify score."""
    valid = [candidate for candidate in candidates if candidate.structural_valid]
    if not valid:
        raise RuntimeError("recovery produced no valid EOS candidate")
    selected = max(
        valid,
        key=lambda candidate: (
            candidate.verification_match.score
            if candidate.verification_match.score is not None
            else -1.0
        ),
    )
    reason = (
        "only_valid_candidate"
        if len(valid) == 1
        else "highest_verification_score"
    )
    return selected.name, reason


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
