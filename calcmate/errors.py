"""Every exception CalcMate raises on purpose.

All of them subclass ``ValueError`` so the API layer can turn any of them
into a 400 response with one ``except`` clause.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from calcmate.models import PhaseTrace


class ExtractionError(ValueError):
    """The LLM extraction boundary could not produce a usable problem."""


class ReasoningError(ValueError):
    """The deterministic graph solver could not produce a verified answer.

    ``phase_trace`` carries the phases that did complete before the failure,
    so the pipeline can show why the graph solver stopped where it did.
    """

    phase_trace: "list[PhaseTrace]" = []


class UnderConstrainedError(ReasoningError):
    """The knowns cannot determine the target (a value is missing)."""


class ContradictionError(ReasoningError):
    """Solving the target equation produced no solution at all."""


class LLMOutputError(ValueError):
    """An LLM returned something that is not the JSON object it was asked for."""
