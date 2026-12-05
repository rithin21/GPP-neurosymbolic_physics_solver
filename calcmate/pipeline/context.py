"""The state of one solve, handed from stage to stage (Context Object).

Each stage reads what earlier stages wrote and fills in its own fields, so
the fields below are listed in the order they get set.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from calcmate.errors import ReasoningError
from calcmate.models import ExtractedProblem, PhaseTrace, ReasoningResult, RetrievedCase


@dataclass
class SolveContext:
    text: str
    # Every stage appends here; it becomes Solution.phase_trace.
    trace: list[PhaseTrace] = field(default_factory=list)

    problem: ExtractedProblem | None = None                    # ExtractionStage
    reasoning: ReasoningResult | None = None                   # GraphSolvingStage or CaseFallbackStage
    graph_error: ReasoningError | None = None                  # GraphSolvingStage, on failure
    retrieved_cases: list[RetrievedCase] = field(default_factory=list)  # CaseFallbackStage
    fallback_case_id: str | None = None                        # CaseFallbackStage
    narration: str = ""                                        # NarrationStage

    @property
    def graph_failed(self) -> bool:
        return self.graph_error is not None
