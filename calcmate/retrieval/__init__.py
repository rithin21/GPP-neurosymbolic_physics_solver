"""Phase 2: find solved cases similar to a problem (only after the graph fails).

Backends (chosen by create_retriever / CALCMATE_RETRIEVAL_BACKEND):
  tfidf  - TfidfCaseRetriever (default)
  faiss  - FaissCaseRetriever (optional dependencies, loaded on construction)
  memory - InMemoryCaseRetriever (tests / fallback)
"""

from calcmate.retrieval.base import CaseRetriever, hybrid_score, structural_score
from calcmate.retrieval.factory import create_retriever
from calcmate.retrieval.faiss_retriever import FaissCaseRetriever
from calcmate.retrieval.loading import case_from_dict, case_to_text, load_cases_dir, load_cases_jsonl
from calcmate.retrieval.memory import InMemoryCaseRetriever
from calcmate.retrieval.tfidf import TfidfCaseRetriever

__all__ = [
    "CaseRetriever",
    "FaissCaseRetriever",
    "InMemoryCaseRetriever",
    "TfidfCaseRetriever",
    "case_from_dict",
    "case_to_text",
    "create_retriever",
    "hybrid_score",
    "load_cases_dir",
    "load_cases_jsonl",
    "structural_score",
]
