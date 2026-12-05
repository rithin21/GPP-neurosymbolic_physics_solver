"""Deterministic narration built from the verified steps (no LLM).

Always succeeds, so it is the last link of the Narrator chain. Layout:
Given / Find, what the wording implies, each solving step, the answer.
"""

from __future__ import annotations

from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem, SolutionStep
from calcmate.narration.formatting import equation_info_or_placeholder, pretty_expression


class TemplateNarration:
    name = "template"

    def __init__(self, graph: PhysicsKnowledgeGraph) -> None:
        self.graph = graph

    def narrate(self, problem: ExtractedProblem, constraints: list[str], steps: list[SolutionStep]) -> str:
        final = steps[-1]
        target_name = self.graph.quantity_name(final.solved_symbol)

        lines = self._given_find(problem, constraints, final, target_name)
        if constraints:
            lines.append("## What the wording tells us")
            lines += [f"- {self.graph.constraint_name(constraint_id)}" for constraint_id in constraints]

        lines.append("## Solving")
        for step in steps:
            lines += self._step_lines(step)

        lines.append("## Answer")
        lines.append(f"So, the {target_name} is {final.solved_symbol} = {final.value:g}{_unit(final)}.")
        return "\n".join(lines)

    def _given_find(
        self, problem: ExtractedProblem, constraints: list[str], final: SolutionStep, target_name: str
    ) -> list[str]:
        given = ", ".join(
            f"{symbol} = {quantity.value:g} {quantity.unit}".strip()
            for symbol, quantity in sorted(problem.quantities.items())
            if symbol != final.solved_symbol and quantity.source_text not in constraints
        )
        return [f"Given: {given}", f"Find: {final.solved_symbol} ({target_name})"]

    def _step_lines(self, step: SolutionStep) -> list[str]:
        info = equation_info_or_placeholder(self.graph, step.equation_node)
        law = f", from {info['law']['name'].lower()}" if info["law"] else ""
        substituted = ", ".join(f"{key} = {value:g}" for key, value in step.substitution.items())
        return [
            f"To find the {self.graph.quantity_name(step.solved_symbol)}, use {info['name'].lower()}{law}:",
            pretty_expression(step.equation),
            f"Substituting {substituted}:",
            f"{step.solved_symbol} = {step.value:g}{_unit(step)}",
        ]


def _unit(step: SolutionStep) -> str:
    return f" {step.unit}" if step.unit else ""
