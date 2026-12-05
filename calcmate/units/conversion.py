"""Unit conversion: inputs into SI, and the SI answer into the requested unit.

The solver works in canonical SI (metre, second, m/s, ...). This module:

* converts extracted quantities from whatever unit they were stated in
  (km, hours, minutes, km/h, ...) into the SI unit for their symbol, so the
  arithmetic and the attached unit label always agree (phase 1b); and
* parses the output unit a problem asks for ("in km/h", "how many minutes")
  so the verified SI answer can be converted into it (phase 7b).

If Pint is unavailable or a unit cannot be parsed, conversion is a no-op.
"""

from __future__ import annotations

import re

from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.units.registry import get_registry, to_pint


def convert(value: float, from_unit: str, to_unit: str) -> float | None:
    """Convert ``value`` from one unit to another, or None if not possible."""
    registry = get_registry()
    if registry is None:
        return None
    try:
        quantity = registry.Quantity(float(value), to_pint(from_unit)).to(to_pint(to_unit))
        return float(quantity.magnitude)
    except Exception:  # noqa: BLE001 - unparseable/incompatible units are a no-op
        return None


def to_si(value: float, unit: str, symbol: str) -> tuple[float, str]:
    """Convert a quantity to the SI unit registered for its symbol.

    Returns ``(value, unit)`` unchanged when there is nothing to convert or the
    conversion is not possible (e.g. an unexpected/incompatible unit).
    """
    target = UNIT_BY_SYMBOL.get(symbol)
    if not target or not unit:
        return float(value), unit
    converted = convert(value, unit, target)
    if converted is None:
        return float(value), unit
    return converted, target


# How a problem can ask for its answer in a particular unit. "in <unit>" is
# the common phrasing, but questions just as often front the unit instead
# ("How many minutes does it take?", "How many kilometres does it cover?"),
# which the "in" form alone silently misses - the answer then comes back
# correct but in SI, which reads as wrong.
_ASK = r"(?:\bin|\bhow\s+many)\s+"

# Ordered most-specific-first: speed (compound) before length/time (simple), so
# "in km/h" is read as a speed rather than a bare "km".
_OUTPUT_PATTERNS = [
    (_ASK + r"(?:kilomet(?:er|re)s?|km)\s*(?:/|per)\s*(?:hours?|hr|h)\b", "km/h"),
    (_ASK + r"(?:kilomet(?:er|re)s?|km)\s*(?:/|per)\s*(?:minutes?|min)\b", "km/min"),
    (_ASK + r"(?:met(?:er|re)s?|m)\s*(?:/|per)\s*(?:seconds?|sec|s)\b", "m/s"),
    (_ASK + r"(?:met(?:er|re)s?|m)\s*(?:/|per)\s*(?:minutes?|min)\b", "m/min"),
    (_ASK + r"(?:centimet(?:er|re)s?|cm)\s*(?:/|per)\s*(?:seconds?|sec|s)\b", "cm/s"),
    (_ASK + r"(?:kilomet(?:er|re)s?|km)\b", "km"),
    (_ASK + r"(?:centimet(?:er|re)s?|cm)\b", "cm"),
    (_ASK + r"(?:met(?:er|re)s?|m)\b", "m"),
    (_ASK + r"(?:minutes?|min)\b", "min"),
    (_ASK + r"(?:seconds?|sec)\b", "s"),
    (_ASK + r"(?:hours?|hr)\b", "h"),
]


def parse_requested_unit(text: str) -> str | None:
    """The unit the question asks the answer in, or None for "just SI"."""
    lowered = text.lower()
    for pattern, unit in _OUTPUT_PATTERNS:
        if re.search(pattern, lowered):
            return unit
    return None
