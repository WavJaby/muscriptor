"""Concurrency-safe routing for nested MuScriptor diagnostics."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextvars import ContextVar
from typing import TypeVar

_T = TypeVar("_T")
_STDOUT_LOGGER: ContextVar[logging.Logger | None] = ContextVar(
    "muscriptor_stdout_logger",
    default=None,
)
def diagnostic_stdout(message: str, *args: object) -> None:
    logger = _STDOUT_LOGGER.get() or logging.getLogger("muscriptor.stdout")
    logger.info(message, *args)


def route_iterator(
    iterator: Iterator[_T],
    stdout_logger: logging.Logger | None,
) -> Iterator[_T]:
    """Iterate with a task-local stdout logger active."""
    stdout_token = _STDOUT_LOGGER.set(stdout_logger)
    try:
        yield from iterator
    finally:
        _STDOUT_LOGGER.reset(stdout_token)
