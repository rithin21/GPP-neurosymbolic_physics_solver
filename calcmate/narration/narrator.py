"""Phase 8: turn verified steps into a student-facing explanation.

Pattern: Chain of Responsibility over NarrationStrategy objects. Each
strategy either returns text or None ("not me"); the first text wins. The
default chain is [LLMNarration (if a Groq key is set and the DSPy narrator
is enabled), TemplateNarration]. The template always answers, so narration
can never fail the request.
"""

from __future__ import annotations

from typing import Protocol

from calcmate.config import Settings
from calcmate.knowledge import PhysicsKnowledgeGraph, load_default_graph
from calcmate.models import ExtractedProblem, SolutionStep
from calcmate.narration.llm_narrator import LLMNarration
from calcmate.narration.template_narrator import TemplateNarration


class NarrationStrategy(Protocol):
    name: str

    def narrate(self, problem: ExtractedProblem, constraints: list[str], steps: list[SolutionStep]) -> str | None:
        ...


class Narrator:
    def __init__(
        self,
        graph: PhysicsKnowledgeGraph | None = None,
        settings: Settings | None = None,
        strategies: list[NarrationStrategy] | None = None,
    ) -> None:
        self.graph = graph or load_default_graph()
        if strategies is None:
            settings = settings or Settings.from_env()
            strategies = []
            if settings.llm_narration_enabled:
                strategies.append(LLMNarration(self.graph, settings))
            strategies.append(TemplateNarration(self.graph))
        self.strategies = strategies

    def narrate(self, problem: ExtractedProblem, constraints: list[str], steps: list[SolutionStep]) -> str:
        for strategy in self.strategies:
            narration = strategy.narrate(problem, constraints, steps)
            if narration:
                return narration
        return ""
