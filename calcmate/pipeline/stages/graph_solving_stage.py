"""Phases 3-7: the deterministic graph solver gets the first attempt.

It uses only trigger-phrase and meta-rule constraints; no cases have been
retrieved yet. On failure the error is recorded (not raised) so the case
fallback stage can take over.
"""

from __future__ import annotations

from calcmate.errors import ReasoningError
from calcmate.pipeline.context import SolveContext
from calcmate.reasoning import PhysicsReasoner


class GraphSolvingStage:
    def __init__(self, reasoner: PhysicsReasoner) -> None:
        self.reasoner = reasoner

    def run(self, ctx: SolveContext) -> None:
        try:
            ctx.reasoning = self.reasoner.solve(ctx.problem, retrieved_cases=[])
        except ReasoningError as exc:
            ctx.graph_error = exc
            ctx.trace.extend(getattr(exc, "phase_trace", []))
            return
        ctx.trace.extend(ctx.reasoning.phase_trace)
