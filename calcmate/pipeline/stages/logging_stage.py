"""Phase 9: record the attempt."""

from __future__ import annotations

from calcmate.models import AttemptLog, PhaseTrace, Solution
from calcmate.persistence import AttemptLogger
from calcmate.phases import Phase
from calcmate.pipeline.context import SolveContext


class LoggingStage:
    def __init__(self, attempt_logger: AttemptLogger) -> None:
        self.attempt_logger = attempt_logger

    def run(self, solution: Solution, ctx: SolveContext) -> None:
        self.attempt_logger.log_attempt(AttemptLog(
            problem_text=solution.problem.raw_text,
            law_nodes_used=solution.law_nodes,
            constraints_fired=solution.applied_constraints,
            was_under_constrained=solution.was_under_constrained,
            was_contradiction=solution.was_contradiction,
            was_unresolved=solution.was_unresolved,
        ))
        # solution.phase_trace *is* ctx.trace, so this entry shows up in it.
        ctx.trace.append(PhaseTrace.ok(Phase.OUTPUT_AND_LOGGING, "Prepared output and recorded attempt log."))
