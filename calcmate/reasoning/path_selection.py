"""Phase 6: pick which solved steps to present.

Forward chaining may derive intermediate quantities on the way to the
target; only the step that solves the target is shown. (The solver stops at
the first equation that reaches the target, so there is exactly one.)
"""

from __future__ import annotations

from calcmate.models import PhaseTrace, SolutionStep
from calcmate.phases import Phase


class SolutionPathSelector:
    def select(self, steps: list[SolutionStep], trace: list[PhaseTrace]) -> list[SolutionStep]:
        chosen = [steps[-1]]
        trace.append(PhaseTrace.ok(
            Phase.PATH_RECONSTRUCTION,
            f"Presenting {', '.join(step.equation_node for step in chosen)}.",
        ))
        return chosen
