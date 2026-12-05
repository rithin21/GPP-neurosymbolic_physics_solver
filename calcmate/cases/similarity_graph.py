"""A weighted graph over cases: an edge means "these two are solved alike".

Built from *structural* attributes (shared equations, constraints, target,
concept, difficulty, knowns), not wording. node2vec (cases/node2vec.py)
then walks this graph to embed each case.
"""

from __future__ import annotations

import networkx as nx

from calcmate.cases.corpus import known_symbol_set

# How much each shared attribute contributes to the edge weight.
# Equations/constraints matter most: they decide whether one case's method
# transfers to another problem. Concept/difficulty are weaker signals.
WEIGHTS = {
    "equations": 3.0,
    "constraints": 2.0,
    "unknown": 1.5,
    "concept": 1.0,
    "difficulty": 0.5,
    "known_symbols": 1.0,
}
EDGE_THRESHOLD = 1.0


def jaccard(a: set, b: set) -> float:
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def case_similarity(a: dict, b: dict) -> float:
    score = WEIGHTS["equations"] * jaccard(set(a.get("equations_used") or []), set(b.get("equations_used") or []))
    score += WEIGHTS["constraints"] * jaccard(
        set(a.get("constraints_fired") or []), set(b.get("constraints_fired") or [])
    )
    for attribute in ("unknown", "concept", "difficulty"):
        if a.get(attribute) and a.get(attribute) == b.get(attribute):
            score += WEIGHTS[attribute]
    score += WEIGHTS["known_symbols"] * jaccard(known_symbol_set(a), known_symbol_set(b))
    return score


def build_case_graph(cases: list[dict]) -> nx.Graph:
    """Nodes are case ids; an edge joins two cases sharing enough structure.
    The weight controls how strongly node2vec's walk favours that step."""
    graph = nx.Graph()
    for case in cases:
        graph.add_node(case["case_id"], **{k: case.get(k) for k in ("concept", "difficulty", "unknown", "problem_text")})

    for i, case_a in enumerate(cases):
        for case_b in cases[i + 1 :]:
            weight = case_similarity(case_a, case_b)
            if weight >= EDGE_THRESHOLD:
                graph.add_edge(case_a["case_id"], case_b["case_id"], weight=weight)
    return graph
