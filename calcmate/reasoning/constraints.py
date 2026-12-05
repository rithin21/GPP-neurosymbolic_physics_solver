"""Phase 4: add the values the problem's *wording* implies.

"Starts from rest" means u = 0; "maximum height" means v = 0. Those values
are never stated as numbers, so they come from constraints. Three sources
are consulted in a fixed order, each its own Strategy:

  4a TriggerPhraseConstraints  - graph constraints whose trigger phrase is in the text
  4b CaseSuggestedConstraints  - constraints a similar solved case used (corroborated)
  4c MetaRuleConstraints       - built-in fallbacks (free fall -> a = -9.8, ...)

Every source only ever fires on evidence in the problem's *raw text*, never
on the LLM's self-reported trigger list: a hallucinated phrase would
otherwise silently override a correctly extracted value.
"""

from __future__ import annotations

from typing import Protocol

from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem, PhaseTrace, Quantity, RetrievedCase
from calcmate.phases import Phase
from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.text_patterns import any_phrase_present, compile_phrase_set


class ConstraintState:
    """The known quantities plus the ordered list of constraints that fired."""

    def __init__(self, quantities: dict[str, Quantity]) -> None:
        self.quantities = dict(quantities)
        self.fired: list[str] = []

    def apply(self, constraint_id: str, implied: dict[str, float], override: bool = False) -> None:
        """Set each implied value (only if unknown, unless ``override``).

        A constraint is recorded as fired only when it changed something.
        Implied quantities carry the constraint id as their ``source_text``,
        which is how narration later tells "given" from "implied".
        """
        changed = False
        for symbol, value in implied.items():
            if symbol not in self.quantities or override:
                self.quantities[symbol] = Quantity(symbol, float(value), UNIT_BY_SYMBOL.get(symbol, ""), constraint_id)
                changed = True
        if changed and constraint_id not in self.fired:
            self.fired.append(constraint_id)


class ConstraintSource(Protocol):
    phase: str

    def apply(self, problem: ExtractedProblem, state: ConstraintState, retrieved_cases: list[RetrievedCase]) -> None:
        ...

    def describe(self, count: int, total_fired: int) -> str:
        ...


class TriggerPhraseConstraints:
    """4a: every graph constraint whose trigger phrase occurs in the text."""

    phase = Phase.TRIGGER_CONSTRAINTS

    def __init__(self, graph: PhysicsKnowledgeGraph) -> None:
        self.graph = graph

    def apply(self, problem: ExtractedProblem, state: ConstraintState, retrieved_cases: list[RetrievedCase]) -> None:
        raw_text = problem.raw_text.lower()
        for node_id, attrs in self.graph.nodes_by_type("constraint"):
            if any_phrase_present(attrs.get("trigger_phrases", []), raw_text):
                state.apply(node_id, attrs.get("implies", {}), override=True)

    def describe(self, count: int, total_fired: int) -> str:
        return f"Fired {total_fired} graph trigger constraints."


class CaseSuggestedConstraints:
    """4b: constraints used by a strongly similar retrieved case.

    Symbol/domain overlap alone is a weak signal (any "s from u" problem
    resembles the max-height case), so a case's constraint is only accepted
    when that constraint's own trigger phrase is also in this problem's text.
    In practice that makes this layer a subset of 4a; it is kept so the
    corroboration rule is explicit and traceable.
    """

    phase = Phase.CASE_CONSTRAINTS
    MIN_SCORE = 2

    def __init__(self, graph: PhysicsKnowledgeGraph) -> None:
        self.graph = graph

    def apply(self, problem: ExtractedProblem, state: ConstraintState, retrieved_cases: list[RetrievedCase]) -> None:
        current_signature = set(problem.quantities)
        raw_text = problem.raw_text.lower()
        graph_constraints = {node_id for node_id, _ in self.graph.nodes_by_type("constraint")}
        for case in retrieved_cases:
            if case.score < self.MIN_SCORE or case.unknown != problem.target:
                continue
            if not current_signature & case.known_symbols:
                continue
            for constraint_id in case.constraints_fired:
                if constraint_id not in graph_constraints:
                    continue
                attrs = self.graph.node(constraint_id)
                if any_phrase_present(attrs.get("trigger_phrases", []), raw_text):
                    state.apply(constraint_id, attrs.get("implies", {}))

    def describe(self, count: int, total_fired: int) -> str:
        return f"Accepted {count} retrieved-case constraint suggestions."


class MetaRuleConstraints:
    """4c: built-in rules for wording the graph has no constraint node for."""

    phase = Phase.META_RULES

    # Base phrasings; compiled so "dropping", "started from rest" also match.
    FREE_FALL = compile_phrase_set(["free fall", "thrown upward", "thrown up", "dropped"])
    FROM_REST = compile_phrase_set(["from rest", "dropped"])

    def apply(self, problem: ExtractedProblem, state: ConstraintState, retrieved_cases: list[RetrievedCase]) -> None:
        text = problem.raw_text.lower()
        if self.FREE_FALL.search(text):
            state.apply("meta_free_fall_a_minus_g", {"a": -9.8}, override=True)
        if "u" not in state.quantities and self.FROM_REST.search(text):
            state.apply("meta_from_rest_u_zero", {"u": 0.0})

    def describe(self, count: int, total_fired: int) -> str:
        return f"Applied {count} fallback constraints."


class ConstraintResolver:
    """Runs the constraint sources in order and records one trace line each."""

    def __init__(self, sources: list[ConstraintSource]) -> None:
        self.sources = sources

    @classmethod
    def default(cls, graph: PhysicsKnowledgeGraph) -> "ConstraintResolver":
        return cls([TriggerPhraseConstraints(graph), CaseSuggestedConstraints(graph), MetaRuleConstraints()])

    def resolve(
        self,
        problem: ExtractedProblem,
        retrieved_cases: list[RetrievedCase],
        trace: list[PhaseTrace] | None = None,
    ) -> ConstraintState:
        state = ConstraintState(problem.quantities)
        for source in self.sources:
            before = len(state.fired)
            source.apply(problem, state, retrieved_cases)
            if trace is not None:
                trace.append(PhaseTrace.ok(source.phase, source.describe(len(state.fired) - before, len(state.fired))))
        return state
