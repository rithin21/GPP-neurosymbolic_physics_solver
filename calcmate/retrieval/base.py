"""The retriever interface and the structural score every backend shares."""

from __future__ import annotations

from typing import Protocol

from calcmate.models import ExtractedProblem, RetrievedCase


class CaseRetriever(Protocol):
    def retrieve(self, problem: ExtractedProblem, top_k: int = 3) -> list[RetrievedCase]:
        ...


def structural_score(problem: ExtractedProblem, case: RetrievedCase) -> float:
    """Shared knowns + same target + same domain (one point each)."""
    overlap = len(set(problem.quantities) & case.known_symbols)
    unknown_match = 1 if problem.target == case.unknown else 0
    domain_match = 1 if problem.domain_hint == case.domain else 0
    return float(overlap + unknown_match + domain_match)


# Hybrid score = SEMANTIC_WEIGHT * text similarity + STRUCTURAL_WEIGHT * structure.
SEMANTIC_WEIGHT = 0.7
STRUCTURAL_WEIGHT = 0.3


def hybrid_score(semantic: float, structural: float) -> float:
    return semantic * SEMANTIC_WEIGHT + structural * STRUCTURAL_WEIGHT
