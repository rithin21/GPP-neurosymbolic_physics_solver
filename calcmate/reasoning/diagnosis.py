"""Explains, for the student, why the graph could not reach the target.

Built for under-constrained attempts only. Replays the same constraint
sources and forward search the solver uses (so the explanation matches what
the solver actually did), then records the traversal: what was known, what
could still be derived, and - for every equation containing the target -
which quantities were missing. The shape is mirrored by the frontend's
``Diagnosis`` type (frontend/src/lib/api/types.ts).
"""

from __future__ import annotations

from typing import Any

from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem
from calcmate.reasoning.constraints import ConstraintResolver, MetaRuleConstraints, TriggerPhraseConstraints
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.reasoning.forward_chaining import derive_reachable


class UnsolvableDiagnoser:
    def __init__(self, graph: PhysicsKnowledgeGraph, gate: EquationGate) -> None:
        self.graph = graph
        self.gate = gate
        # Retrieved-case suggestions are left out on purpose: the diagnosis
        # explains what *this problem's text* supports.
        self.constraints = ConstraintResolver([TriggerPhraseConstraints(graph), MetaRuleConstraints()])

    def diagnose(self, problem: ExtractedProblem) -> dict[str, Any]:
        target = problem.target
        state = self.constraints.resolve(problem, retrieved_cases=[])
        quantities, fired = state.quantities, set(state.fired)

        known = set(quantities)
        equations = self.graph.nodes_by_type("equation")
        derived = derive_reachable(equations, known, self.gate, fired, quantities)
        candidates = self._candidate_equations(equations, target, known, fired, quantities)

        # The cheapest fix: the missing set of the usable equation(s) closest to solvable.
        usable = [c for c in candidates if c["usable"] and c["missing"]]
        fewest = min((len(c["missing"]) for c in usable), default=0)
        suggestions = [c["missing"] for c in usable if len(c["missing"]) == fewest]

        return {
            "target": {"symbol": target, "name": self.graph.quantity_name(target)},
            "knowns": self._knowns(problem, quantities),
            "constraints_fired": [
                {"id": constraint_id, "name": self.graph.constraint_name(constraint_id)}
                for constraint_id in state.fired
            ],
            "derived": [
                {"symbol": symbol, "name": self.graph.quantity_name(symbol), "equation": self.graph.equation_info(equation_id)}
                for symbol, equation_id in derived
            ],
            "candidate_equations": candidates,
            "suggestions": suggestions,
            "target_reachable": target in known,
        }

    def _knowns(self, problem: ExtractedProblem, quantities: dict) -> list[dict[str, Any]]:
        return [
            {
                "symbol": symbol,
                "name": self.graph.quantity_name(symbol),
                "value": quantity.value,
                "unit": quantity.unit,
                "source": "given" if symbol in problem.quantities else "implied",
                "constraint": None if symbol in problem.quantities else quantity.source_text,
            }
            for symbol, quantity in sorted(quantities.items())
        ]

    def _candidate_equations(self, equations, target: str, known: set[str], fired: set[str], quantities: dict) -> list[dict]:
        candidates = []
        for equation_id, attrs in equations:
            if target not in attrs["symbols"]:
                continue
            missing = sorted(set(attrs["symbols"]) - known - {target})
            candidates.append({
                **self.graph.equation_info(equation_id),
                "usable": self.gate.allows(equation_id, fired, quantities),
                "missing": [{"symbol": s, "name": self.graph.quantity_name(s)} for s in missing],
            })
        candidates.sort(key=lambda c: (not c["usable"], len(c["missing"])))
        return candidates
