"""Phase 8: explain the verified solution to the student."""

from __future__ import annotations

from calcmate.models import PhaseTrace
from calcmate.narration import Narrator
from calcmate.phases import Phase
from calcmate.pipeline.context import SolveContext


class NarrationStage:
    def __init__(self, narrator: Narrator) -> None:
        self.narrator = narrator

    def run(self, ctx: SolveContext) -> None:
        reasoning = ctx.reasoning
        ctx.narration = self.narrator.narrate(reasoning.problem, reasoning.constraints_fired, reasoning.steps)
        ctx.trace.append(PhaseTrace.ok(Phase.NARRATION, "Generated narration from verified solution payload."))
