"""Pick a retriever backend by name (Factory).

Any backend that fails to load degrades to InMemoryCaseRetriever, so a
missing optional dependency never stops the server from starting.
"""

from __future__ import annotations

from calcmate.retrieval.base import CaseRetriever
from calcmate.retrieval.faiss_retriever import FaissCaseRetriever
from calcmate.retrieval.memory import InMemoryCaseRetriever
from calcmate.retrieval.tfidf import TfidfCaseRetriever


def create_retriever(backend: str, cases: list[dict]) -> CaseRetriever:
    if backend == "memory":
        return InMemoryCaseRetriever()
    try:
        if backend == "faiss":
            return FaissCaseRetriever()
        return TfidfCaseRetriever(cases=cases)  # default, including unknown names
    except Exception:  # noqa: BLE001 - any load failure falls back
        return InMemoryCaseRetriever()
