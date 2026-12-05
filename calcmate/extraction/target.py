"""Decides which symbol a problem asks for (the target)."""

from __future__ import annotations

from calcmate.extraction.parsing import normalize_symbol
from calcmate.extraction.vocabulary import (
    ACCELERATION_EVIDENCE_PATTERN,
    ACCELERATION_UNIT_RE,
    GRADE_6_7_TARGET_TO_SUVAT,
    TARGET_PATTERNS,
)


def resolve_target(text: str, llm_hint: str) -> str:
    """The target symbol for ``text``.

    Grade 6/7 phrasing ("find speed", "how far", ...) is matched straight
    from the text, bypassing alias normalization so "speed" isn't folded into
    "v". Otherwise the LLM's hint is normalized to a canonical symbol.
    Either way, a plain target is promoted to SUVAT when the text shows
    acceleration.
    """
    lowered_text = text.lower()
    for pattern, target in TARGET_PATTERNS:
        if pattern.search(lowered_text):
            return _suvat_if_accelerating(text, target)
    return _suvat_if_accelerating(text, normalize_symbol(llm_hint))


def has_acceleration_evidence(text: str) -> bool:
    lowered = text.lower()
    return bool(ACCELERATION_EVIDENCE_PATTERN.search(lowered) or ACCELERATION_UNIT_RE.search(lowered))


def _suvat_if_accelerating(text: str, symbol: str) -> str:
    # A Grade 6/7 target ("speed"/"distance"/"time") is only valid for
    # constant-speed problems. With acceleration in play the target needs the
    # SUVAT equations (which have the "a" term the Grade 6/7 one lacks).
    if symbol in GRADE_6_7_TARGET_TO_SUVAT and has_acceleration_evidence(text):
        return GRADE_6_7_TARGET_TO_SUVAT[symbol]
    return symbol
