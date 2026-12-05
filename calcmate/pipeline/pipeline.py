"""The nine-phase CalcMate workflow. Start reading the codebase here.

LLMs are boxed into two boundaries - extraction (phase 1) and narration
(phase 8). Everything between is deterministic: graph traversal, SymPy,
unit verification. The graph solver always gets the first attempt; case
retrieval is deferred and only runs if that attempt fails.

    solve()
      ExtractionStage      1, 1b   text -> ExtractedProblem in SI
      GraphSolvingStage    3-7     graph + SymPy + verification
      CaseFallbackStage    5a,2,5b,5c   only if the graph failed
      OutputUnitStage      7b      SI answer -> requested unit
      NarrationStage       8       explanation for the student
      ResultStage          (5d)    build the Solution
      LoggingStage         9       record the attempt

Each stage lives in calcmate/pipeline/stages/<name>_stage.py.
"""

from __future__ import annotations

from calcmate.config import Settings
from calcmate.extraction import Extractor
from calcmate.models import Solution
from calcmate.narration import Narrator
from calcmate.persistence import AttemptLogger
from calcmate.pipeline.context import SolveContext
from calcmate.pipeline.factory import build_components
from calcmate.pipeline.stages import (
    CaseFallbackStage,
    ExtractionStage,
    GraphSolvingStage,
    LoggingStage,
    NarrationStage,
    OutputUnitStage,
    ResultStage,
)
from calcmate.retrieval import CaseRetriever


class CalcMatePipeline:
    def __init__(
        self,
        extractor: Extractor | None = None,
        retriever: CaseRetriever | None = None,
        narrator: Narrator | None = None,
        attempt_logger: AttemptLogger | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.components = build_components(settings, extractor, retriever, narrator, attempt_logger)
        c = self.components
        self.extraction = ExtractionStage(c.extractor)
        self.graph_solving = GraphSolvingStage(c.reasoner)
        self.case_fallback = CaseFallbackStage(c.retriever, c.fallback_solver, c.reasoner.verifier)
        self.output_unit = OutputUnitStage()
        self.narration = NarrationStage(c.narrator)
        self.result = ResultStage(c.reasoner)
        self.logging = LoggingStage(c.attempt_logger)

    def solve(self, text: str) -> Solution:
        ctx = SolveContext(text=text)

        self.extraction.run(ctx)
        self.graph_solving.run(ctx)
        if ctx.graph_failed:
            self.case_fallback.run(ctx)

        if ctx.reasoning is None:
            solution = self.result.unresolved(ctx)
        else:
            self.output_unit.run(ctx)
            self.narration.run(ctx)
            solution = self.result.resolved(ctx)

        self.logging.run(solution, ctx)
        return solution
