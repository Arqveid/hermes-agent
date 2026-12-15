"""Durable, read-only evidence of a turn waiting for its network route.

The gateway drain binds :data:`admission_wait` around one claimed admission's turn (see
``gateway/session_ingress.py``); ``wait_for_network`` reports entering and leaving its wait through it.
The record lives on the admission's own ledger row (``AdmissionRepository.record_wait``) under the
claim's exact owner epoch and generation, so a stale worker cannot write it and a reclaimed row never
reads it. It grants nothing: no resume, no replay, no boot requeue.

Context propagation copies this variable into every thread the turn starts, subagents included, so a
binding only answers for the agent it was bound for (:meth:`WaitBinding.owns`). Every failure here is
logged and swallowed: evidence must never change the turn's own behaviour.
"""

from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

__all__ = ["WaitBinding", "admission_wait", "wait_cleared", "wait_started"]


@dataclass(frozen=True, slots=True)
class WaitBinding:
    """One claimed admission's wait sink: ``owns(agent)`` decides attribution; ``record(first, deadline)``
    and ``clear()`` write under the claim's fence."""

    owns: Callable[[Any], bool]
    record: Callable[[float, float], Any]
    clear: Callable[[], Any]


admission_wait: ContextVar[WaitBinding | None] = ContextVar("admission_wait", default=None)


def _binding_for(agent: Any) -> WaitBinding | None:
    binding = admission_wait.get()
    if binding is None:
        return None
    try:
        return binding if binding.owns(agent) else None
    except Exception:
        logger.debug("wait evidence: ownership check failed; recording nothing", exc_info=True)
        return None


def wait_started(agent: Any, *, remaining_s: float) -> bool:
    """Record that ``agent``'s turn now waits for its route, bounded ``remaining_s`` from now. False when
    nothing was recorded (no binding, another agent, or the write was refused)."""
    binding = _binding_for(agent)
    if binding is None:
        return False
    now = time.time()
    try:
        binding.record(now, now + max(float(remaining_s), 0.0))
        return True
    except Exception:
        logger.debug("wait evidence: record refused or failed", exc_info=True)
        return False


def wait_cleared(agent: Any) -> None:
    """Drop the record before the turn continues, stops or gives up its wait."""
    binding = _binding_for(agent)
    if binding is None:
        return
    try:
        binding.clear()
    except Exception:
        logger.debug("wait evidence: clear failed", exc_info=True)
