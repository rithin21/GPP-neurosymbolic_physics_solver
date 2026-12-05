"""Default retriever: TF-IDF + cosine similarity over the merged case pool.

Uses the same pool node2vec trains on (cases.load_all_cases), so the seed
case found here and the neighbourhood CaseFallbackSolver expands from are
the same database. At ~250 cases brute-force cosine is effectively instant,
so there is no index to build or persist.
"""

from __future__ import annotations

from dataclasses import replace

from calcmate.cases import load_all_cases
from calcmate.models import ExtractedProblem, RetrievedCase
from calcmate.retrieval.base import hybrid_score, structural_score
from calcmate.retrieval.loading import case_from_dict


class TfidfCaseRetriever:
    def __init__(self, cases: list[dict] | None = None) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        raw_cases = cases if cases is not None else load_all_cases()
        self.cases: list[RetrievedCase] = [case_from_dict(case) for case in raw_cases]
        texts = [self._case_text(case) for case in raw_cases]
        self._vectorizer = TfidfVectorizer(stop_words="english") if texts else None
        self._matrix = self._vectorizer.fit_transform(texts) if texts else None

    def retrieve(self, problem: ExtractedProblem, top_k: int = 3) -> list[RetrievedCase]:
        if self._matrix is None or not self.cases:
            return []

        from sklearn.metrics.pairwise import cosine_similarity

        query_vector = self._vectorizer.transform([self._problem_text(problem)])
        similarities = cosine_similarity(query_vector, self._matrix)[0]

        candidates: list[RetrievedCase] = []
        for case, semantic in zip(self.cases, similarities):
            total = hybrid_score(float(semantic), structural_score(problem, case))
            if total > 0:
                candidates.append(replace(case, score=total))
        return sorted(candidates, key=lambda case: case.score, reverse=True)[:top_k]

    @staticmethod
    def _problem_text(problem: ExtractedProblem) -> str:
        return " | ".join([
            problem.raw_text,
            f"knowns: {sorted(problem.quantities)}",
            f"unknown: {problem.target}",
            f"domain: {problem.domain_hint}",
            f"triggers: {' '.join(problem.trigger_phrases)}",
        ])

    @staticmethod
    def _case_text(case: dict) -> str:
        return " | ".join(
            str(part)
            for part in [
                case.get("problem_text", ""),
                case.get("concept", ""),
                case.get("subconcept", ""),
                case.get("method", ""),
                " ".join(case.get("trigger_phrases", []) or []),
                " ".join(case.get("equations_used", []) or []),
                " ".join(case.get("constraints_fired", []) or []),
            ]
        )
