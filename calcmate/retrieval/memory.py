"""Tiny structural-overlap retriever: tests, and the fallback when the
other backends fail to load."""

from __future__ import annotations

from dataclasses import replace

from calcmate.models import ExtractedProblem, RetrievedCase
from calcmate.retrieval.base import structural_score


class InMemoryCaseRetriever:
    def __init__(self, cases: list[RetrievedCase] | None = None) -> None:
        self.cases = cases or self._default_cases()

    def retrieve(self, problem: ExtractedProblem, top_k: int = 3) -> list[RetrievedCase]:
        scored = []
        for case in self.cases:
            score = structural_score(problem, case)
            if score > 0:
                scored.append(replace(case, score=score))
        return sorted(scored, key=lambda case: case.score, reverse=True)[:top_k]

    @staticmethod
    def _default_cases() -> list[RetrievedCase]:
        return [
            RetrievedCase(
                case_id="case_max_height_upward_throw",
                problem_text="A ball is thrown upward. Find maximum height.",
                known_symbols={"u"},
                unknown="s",
                domain="kinematics",
                constraints_fired=["constraint_max_height_v_zero", "constraint_free_fall_upward_a_minus_g"],
                implied_values={"v": 0.0, "a": -9.8},
                equations_used=["eq_v2_u2_2as"],
                law_nodes=["law_kinematics_uniform_acceleration"],
                score=0.0,
            )
        ]
