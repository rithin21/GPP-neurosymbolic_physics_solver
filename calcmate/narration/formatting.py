"""Small text helpers shared by the narration strategies."""

from __future__ import annotations

from typing import Any

from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.symbols import UNIT_BY_SYMBOL


def pretty_expression(expression: str) -> str:
    """"v**2 = u*t" -> "v^2 = u·t".

    "*" is avoided on purpose: the frontend strips it as markdown emphasis.
    """
    return expression.replace("**", "^").replace("*", "·")


def unit_hint(symbol: str) -> str:
    unit = UNIT_BY_SYMBOL.get(symbol, "")
    return f" (in {unit})" if unit else ""


def join_names(names: list[str]) -> str:
    """["a", "b", "c"] -> "a, b and c"."""
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def equation_info_or_placeholder(graph: PhysicsKnowledgeGraph, equation_id: str) -> dict[str, Any]:
    """Graph info for an equation; case-fallback steps can reference
    equations outside the graph, which get a bare placeholder."""
    try:
        return graph.equation_info(equation_id)
    except KeyError:
        return {"name": equation_id, "law": None}
