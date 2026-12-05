"""Post-processing rules that repair the LLM's quantity list.

Pattern: Strategy + pipeline. Each rule has the same ``apply`` signature
and returns a (possibly) updated quantity map; ExtractionNormalizer runs
them in the order of DEFAULT_RECOVERY_RULES. To handle a new LLM failure
mode, write one more rule class and add it to that list - nothing else
changes (open/closed).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from calcmate.extraction.parsing import normalize_unit
from calcmate.extraction.vocabulary import (
    DURATION_PHRASE_RE,
    GRADE_6_7_FAMILY,
    GRADE_6_7_KNOWN_TO_SUVAT,
    SHORTHAND_ASSIGNMENT_PATTERNS,
    SUVAT_FAMILY,
    SUVAT_TO_GRADE_6_7,
)
from calcmate.models import Quantity
from calcmate.symbols import UNIT_BY_SYMBOL

Quantities = dict[str, Quantity]


class QuantityRecoveryRule(Protocol):
    def apply(self, text: str, target: str, quantities: Quantities) -> Quantities:
        ...


class ShorthandAssignmentRecovery:
    """Reads "t=5sec" / "u = 20 m/s" givens straight from the problem text.

    The small Groq model reliably reads sentence-style phrasing ("for 5 s")
    but sometimes drops this notation from knowns_raw *and* source_text,
    leaving nothing else to recover from.
    """

    def apply(self, text: str, target: str, quantities: Quantities) -> Quantities:
        recovered = dict(quantities)
        for symbol, pattern in SHORTHAND_ASSIGNMENT_PATTERNS.items():
            if symbol in recovered:
                continue
            match = pattern.search(text)
            if not match:
                continue
            unit_text = match.group(2)
            recovered[symbol] = Quantity(
                symbol=symbol,
                value=float(match.group(1)),
                unit=normalize_unit(unit_text) if unit_text else UNIT_BY_SYMBOL.get(symbol, ""),
                source_text=match.group(0).strip(),
            )
        return recovered


class MissingDurationRecovery:
    """Recovers a dropped "for 5 s" / "in 6 s" duration from the raw text,
    rather than reporting under-constrained over one omitted value."""

    def apply(self, text: str, target: str, quantities: Quantities) -> Quantities:
        if target in SUVAT_FAMILY:
            time_symbol = "t"
        elif target in GRADE_6_7_FAMILY:
            time_symbol = "time"
        else:
            return quantities
        if time_symbol in quantities:
            return quantities

        match = DURATION_PHRASE_RE.search(text)
        if not match:
            return quantities

        recovered = dict(quantities)
        recovered[time_symbol] = Quantity(
            symbol=time_symbol,
            value=float(match.group(1)),
            unit=normalize_unit(match.group(2)),
            source_text=match.group(0),
        )
        return recovered


class SymbolFamilyReconciler:
    """Moves stray cross-family knowns into the target's family.

    "t" (SUVAT time) and "time" (grade 6/7 time) are distinct symbols. The
    LLM labels each known independently, so it can land on "t" for one and
    "distance" for another within one problem - a mix that satisfies no
    equation at all. Once the target says which family the problem is in,
    stray knowns are renamed into it.
    """

    def apply(self, text: str, target: str, quantities: Quantities) -> Quantities:
        if target in GRADE_6_7_FAMILY:
            remap = SUVAT_TO_GRADE_6_7
        elif target in SUVAT_FAMILY:
            remap = GRADE_6_7_KNOWN_TO_SUVAT
        else:
            return quantities

        reconciled = dict(quantities)
        for old_symbol, new_symbol in remap.items():
            if old_symbol in reconciled and new_symbol not in reconciled:
                reconciled[new_symbol] = replace(reconciled.pop(old_symbol), symbol=new_symbol)
        return reconciled


# Order matters: recover missing values first, then reconcile families.
DEFAULT_RECOVERY_RULES: list[QuantityRecoveryRule] = [
    ShorthandAssignmentRecovery(),
    MissingDurationRecovery(),
    SymbolFamilyReconciler(),
]
