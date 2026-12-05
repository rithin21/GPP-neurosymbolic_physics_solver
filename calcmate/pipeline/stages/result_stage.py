"""Assembles the final Solution - resolved, or unresolved (phase 5d)."""

from __future__ import annotations

from calcmate.errors import UnderConstrainedError
from calcmate.models import PhaseTrace, Solution, UnitValidation
from calcmate.narration import explain_unresolved
from calcmate.phases import Phase
from calcmate.pipeline.context import SolveContext
from calcmate.reasoning import PhysicsReasoner


class ResultStage:
    def __init__(self, reasoner: PhysicsReasoner) -> None:
        self.reasoner = reasoner

    def resolved(self, ctx: SolveContext) -> Solution:
        reasoning = ctx.reasoning
        answer = reasoning.steps[-1]
        return Solution(
            problem=reasoning.problem,
            applied_constraints=reasoning.constraints_fired,
            steps=reasoning.steps,
            answer_symbol=answer.solved_symbol,
            answer_value=answer.value,
            answer_unit=answer.unit,
            law_nodes=reasoning.law_nodes,
            narration=ctx.narration,
            retrieved_cases=ctx.retrieved_cases,
            unit_validation=reasoning.unit_validation,
            phase_trace=ctx.trace,
            was_under_constrained=reasoning.was_under_constrained,
            was_contradiction=reasoning.was_contradiction,
            fallback_case_id=ctx.fallback_case_id,
        )

    def unresolved(self, ctx: SolveContext) -> Solution:
        """Neither the graph nor any similar case produced a *verified*
        answer. Say so plainly instead of emitting an unverified number."""
        problem, error = ctx.problem, ctx.graph_error
        diagnosis = self._diagnose(error, problem)
        ctx.trace.append(PhaseTrace.blocked(Phase.UNRESOLVED, f"No verified solution for {problem.target!r}: {error}"))
        ctx.trace.append(PhaseTrace.skipped(Phase.NARRATION, "No verified solution to narrate."))
        return Solution(
            problem=problem,
            applied_constraints=[],
            steps=[],
            answer_symbol=problem.target,
            answer_value=None,
            answer_unit="",
            law_nodes=[],
            narration=explain_unresolved(diagnosis, self.reasoner.graph.quantity_name(problem.target)),
            retrieved_cases=ctx.retrieved_cases,
            unit_validation=UnitValidation("", "", False, str(error)),
            phase_trace=ctx.trace,
            was_under_constrained=True,
            was_unresolved=True,
            diagnosis=diagnosis,
        )

    def _diagnose(self, error: Exception | None, problem) -> dict | None:
        # Only an under-constrained failure has missing quantities to point
        # at; other failures (contradiction, units) get the generic message.
        if not isinstance(error, UnderConstrainedError):
            return None
        try:
            return self.reasoner.diagnose_unsolvable(problem)
        except Exception:  # noqa: BLE001 - a diagnosis is a nicety, never fatal
            return None
