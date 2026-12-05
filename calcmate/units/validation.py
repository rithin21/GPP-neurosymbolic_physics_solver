"""Final-answer unit check: does the answer carry its symbol's dimension?"""

from __future__ import annotations

from calcmate.models import SolutionStep, UnitValidation
from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.units.registry import get_registry, to_pint


class UnitValidator:
    def validate(self, step: SolutionStep) -> UnitValidation:
        expected = UNIT_BY_SYMBOL.get(step.solved_symbol, "")
        actual = step.unit
        if not expected:
            return UnitValidation(expected, actual, True, "No expected unit registered.")

        registry = get_registry()
        if registry is None:
            return UnitValidation(expected, actual, expected == actual, "Pint not installed; used string unit check.")

        try:
            expected_unit = registry.parse_expression(to_pint(expected))
            actual_unit = registry.parse_expression(to_pint(actual))
        except Exception as exc:  # noqa: BLE001
            return UnitValidation(expected, actual, False, f"Unit parse failed: {exc}")

        is_valid = expected_unit.dimensionality == actual_unit.dimensionality
        message = "Unit dimensions match." if is_valid else "Unit dimensions do not match."
        return UnitValidation(expected, actual, is_valid, message)
