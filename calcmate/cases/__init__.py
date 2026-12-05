"""The solved-case dataset: loading it, and its structural embeddings."""

from calcmate.cases.corpus import known_symbol_set, load_all_cases, normalize_case
from calcmate.cases.node2vec import (
    DEFAULT_EMBEDDINGS_PATH,
    generate_walks,
    load_embeddings,
    nearest_cases,
    save_embeddings,
    train_skipgram,
)
from calcmate.cases.similarity_graph import build_case_graph, case_similarity

__all__ = [
    "DEFAULT_EMBEDDINGS_PATH",
    "build_case_graph",
    "case_similarity",
    "generate_walks",
    "known_symbol_set",
    "load_all_cases",
    "load_embeddings",
    "nearest_cases",
    "normalize_case",
    "save_embeddings",
    "train_skipgram",
]
