"""Loading the solved-case dataset (both schemas) into one flat shape.

Two case schemas exist in the corpus. The flat one states its structure
directly (``known_symbols``/``unknown``/``equations_used``/
``constraints_fired``); the v2 one states it as a ``reasoning_program`` of
opcodes, with knowns under ``givens`` and the target under ``target``.

Every consumer downstream - the node2vec similarity graph, the TF-IDF
retriever, and CaseFallbackSolver - reads the flat fields, so v2 cases are
converted once here (Adapter) and "structurally similar case" means the same
thing across both corpora.
"""

from __future__ import annotations

import json
from pathlib import Path

from calcmate.config import FLAT_CASE_PATHS, V2_CASE_DIRS


def normalize_case(data: dict) -> dict:
    """Bring a schema-v2 case up to the flat shape; flat cases pass through.

    ``reasoning_program`` is kept untouched so scripts/replay_validate.py can
    still execute v2 cases through the VM.
    """
    if "reasoning_program" not in data and "givens" not in data:
        return data

    program = data.get("reasoning_program", []) or []
    givens = data.get("givens", {}) or {}
    target = data.get("target", {}) or {}

    normalized = dict(data)
    normalized.setdefault("domain", data.get("chapter", "kinematics"))
    normalized["known_symbols"] = sorted(givens)
    normalized["unknown"] = target.get("symbol", "")
    normalized["equations_used"] = [op["equation"] for op in program if op.get("op") == "solve_equation"]
    normalized["constraints_fired"] = [op["constraint"] for op in program if op.get("op") == "apply_constraint"]
    normalized["law_nodes"] = [op["law"] for op in program if op.get("op") == "identify_law"]
    # v2 states constraints by id and lets the graph supply what they imply,
    # so there is no per-case implied-value map to carry over.
    normalized.setdefault("implied_values", {})
    return normalized


def load_all_cases(paths: list[Path] | None = None, directories: list[Path] | None = None) -> list[dict]:
    """Every case across both corpora, de-duplicated by case_id (first wins),
    all in the flat shape."""
    cases: dict[str, dict] = {}

    def ingest(path: Path) -> None:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                data = normalize_case(json.loads(line))
                cases.setdefault(data["case_id"], data)

    for path in FLAT_CASE_PATHS if paths is None else paths:
        if path.exists():
            ingest(path)
    for directory in V2_CASE_DIRS if directories is None else directories:
        if directory.is_dir():
            for path in sorted(directory.glob("*.jsonl")):
                ingest(path)
    return list(cases.values())


def known_symbol_set(case: dict) -> set[str]:
    """Bare symbols of a case's knowns. Older records store "symbol=value"."""
    return {str(raw).split("=")[0].strip() for raw in case.get("known_symbols", []) or []}
