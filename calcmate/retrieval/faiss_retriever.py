"""Optional embedding retriever: sentence-transformers + FAISS.

Embeds each case text, searches the FAISS index by nearest neighbours,
then reranks with the structural score. Selected with
CALCMATE_RETRIEVAL_BACKEND=faiss; build the index with
``python -m scripts.build_case_index``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

from calcmate.config import DEFAULT_EMBEDDING_MODEL, FAISS_INDEX_PATH, FAISS_META_PATH, FLAT_CASE_PATHS
from calcmate.models import ExtractedProblem, RetrievedCase
from calcmate.retrieval.base import hybrid_score, structural_score
from calcmate.retrieval.loading import case_to_text, load_cases_jsonl

logger = logging.getLogger(__name__)

DEFAULT_CASES_JSONL = FLAT_CASE_PATHS[0]


class FaissCaseRetriever:
    def __init__(
        self,
        cases_path: Path | str = DEFAULT_CASES_JSONL,
        index_path: Path | str = FAISS_INDEX_PATH,
        meta_path: Path | str = FAISS_META_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.cases_path = Path(cases_path)
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self.embedding_model_name = embedding_model
        self.cases = load_cases_jsonl(self.cases_path)
        self._index = None
        self._case_ids: list[str] = []
        self._load_backend()

    def retrieve(self, problem: ExtractedProblem, top_k: int = 3) -> list[RetrievedCase]:
        query_text = self._query_text(problem)
        vector = self._embed([query_text])
        distances, indices = self._index.search(vector, max(top_k * 4, top_k))
        logger.debug("FAISS query=%r indices=%s distances=%s", query_text, indices, distances)

        candidates: list[RetrievedCase] = []
        for distance, index in zip(distances[0], indices[0]):
            if index < 0 or index >= len(self.cases):
                continue
            case = self.cases[index]
            semantic = float(1.0 / (1.0 + distance))
            candidates.append(replace(case, score=hybrid_score(semantic, structural_score(problem, case))))
        return sorted(candidates, key=lambda case: case.score, reverse=True)[:top_k]

    def build_index(self) -> None:
        embeddings = self._normalize(self._embed([case_to_text(case) for case in self.cases]))
        self._index = self._faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(embeddings)
        self._case_ids = [case.case_id for case in self.cases]
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(self.index_path))
        self.meta_path.write_text(
            json.dumps({"case_ids": self._case_ids, "embedding_model": self.embedding_model_name}, indent=2),
            encoding="utf-8",
        )

    # ---- backend loading

    def _load_backend(self) -> None:
        try:
            import faiss  # type: ignore
            import numpy as np  # type: ignore
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise RuntimeError("FAISS retriever requires `faiss-cpu`, `numpy`, and `sentence-transformers`.") from exc

        self._faiss = faiss
        self._np = np
        self._model = SentenceTransformer(self.embedding_model_name)
        if self.index_path.exists() and self.meta_path.exists():
            self._index = self._faiss.read_index(str(self.index_path))
            self._case_ids = json.loads(self.meta_path.read_text(encoding="utf-8"))["case_ids"]
        else:
            self.build_index()

    # ---- embedding helpers

    def _embed(self, texts: list[str]):
        return self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    def _normalize(self, embeddings):
        norms = self._np.clip(self._np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12, None)
        return embeddings / norms

    @staticmethod
    def _query_text(problem: ExtractedProblem) -> str:
        return " | ".join([
            f"problem: {problem.raw_text}",
            f"knowns: {sorted(problem.quantities)}",
            f"unknown: {problem.target}",
            f"domain: {problem.domain_hint}",
            f"triggers: {problem.trigger_phrases}",
        ])
