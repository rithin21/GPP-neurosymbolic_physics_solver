"""Small text -> value helpers: symbol names, unit strings, quoted quantities."""

from __future__ import annotations

from calcmate.extraction.vocabulary import NUMBER_AND_UNIT_RE, NUMBER_THEN_UNIT_RE, UNIT_NORMALIZATION_RULES
from calcmate.models import Quantity
from calcmate.symbols import CANONICAL_SYMBOLS, SYMBOL_ALIAS_PATTERNS, UNIT_BY_SYMBOL


def normalize_symbol(symbol: str) -> str:
    """"initial_velocity" -> "u"; unknown names pass through lower-cased."""
    normalized = symbol.strip().lower().replace("_", " ")
    if normalized in CANONICAL_SYMBOLS:
        return normalized
    for canonical, pattern in SYMBOL_ALIAS_PATTERNS.items():
        if pattern.fullmatch(normalized):
            return canonical
    return normalized


def normalize_unit(unit: str) -> str:
    """"meters per second squared" -> "m/s^2"."""
    normalized = unit.strip().lower()
    for pattern, replacement in UNIT_NORMALIZATION_RULES:
        normalized = pattern.sub(replacement, normalized)
    return normalized


def unit_from_quote(source_text: str) -> str | None:
    """The unit trailing the last number of a quote, normalized."""
    match = NUMBER_THEN_UNIT_RE.search(source_text)
    if not match:
        return None
    unit_text = match.group(1).strip()
    if not unit_text:
        return None
    return normalize_unit(unit_text)


def resolve_unit(claimed_unit: str, source_text: str) -> str:
    """Pick the unit for one quantity.

    The LLM's "units" field is occasionally inconsistent with what it wrote
    in "source_text" - e.g. pre-converting "5 km" to 5000/"m" while leaving
    "20 minutes" as 20/"s". source_text is meant to literally quote the
    problem, so a unit parsed from it wins whenever the two disagree.
    """
    from_quote = unit_from_quote(source_text)
    normalized_claim = normalize_unit(claimed_unit)
    if from_quote and from_quote != normalized_claim:
        return from_quote
    return normalized_claim


def quantity_from_quote(symbol: str, quote: str) -> Quantity | None:
    """Recover "6 s" -> Quantity(t, 6, "s"); a bare number gets the SI unit."""
    match = NUMBER_AND_UNIT_RE.search(quote)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    unit_text = match.group(2)
    unit = normalize_unit(unit_text) if unit_text else UNIT_BY_SYMBOL.get(symbol, "")
    return Quantity(symbol=symbol, value=value, unit=unit, source_text=quote)
