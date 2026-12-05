"""The verified-facts packet handed to the LLM narrator.

Contains only what the solver already verified, with student-facing names
from the graph instead of node ids. The LLM may rephrase these facts but is
never given anything to compute.
"""

from __future__ import annotations

from typing import Any

from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem, SolutionStep
from calcmate.narration.formatting import equation_info_or_placeholder
from calcmate.symbols import UNIT_BY_SYMBOL


def build_verified_payload(
    graph: PhysicsKnowledgeGraph,
    problem: ExtractedProblem,
    constraints: list[str],
    steps: list[SolutionStep],
) -> dict[str, Any]:
    # Values implied by the wording carry their constraint id as
    # source_text; everything else was read straight from the question.
    implied_by: dict[str, dict[str, float]] = {}
    given = []
    for symbol, quantity in sorted(problem.quantities.items()):
        if quantity.source_text in constraints:
            implied_by.setdefault(quantity.source_text, {})[symbol] = quantity.value
            continue
        given.append({
            "symbol": symbol,
            "name": graph.quantity_name(symbol),
            "value": quantity.value,
            "unit": quantity.unit,
            "from_question": quantity.source_text,
        })

    return {
        "question": problem.raw_text,
        "target": {"symbol": problem.target, "name": graph.quantity_name(problem.target)},
        "given": given,
        "wording_constraints": [
            {
                "meaning": graph.constraint_name(constraint_id),
                "implies": {
                    symbol: {"value": value, "unit": UNIT_BY_SYMBOL.get(symbol, ""), "name": graph.quantity_name(symbol)}
                    for symbol, value in implied_by.get(constraint_id, {}).items()
                },
            }
            for constraint_id in constraints
        ],
        "verified_steps": [_step_payload(graph, step) for step in steps],
    }


def _step_payload(graph: PhysicsKnowledgeGraph, step: SolutionStep) -> dict[str, Any]:
    info = equation_info_or_placeholder(graph, step.equation_node)
    return {
        "equation_name": info["name"],
        "law_name": info["law"]["name"] if info["law"] else "",
        "equation": step.equation,
        "substitution": step.substitution,
        "solved_symbol": step.solved_symbol,
        "solved_name": graph.quantity_name(step.solved_symbol),
        "value": step.value,
        "unit": step.unit,
    }
