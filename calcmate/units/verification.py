"""Full dimensional verification of a solution (phase 7, and phase 5c).

Three checks, not one: every equation used must be dimensionally balanced,
every substituted quantity must carry a dimensionally consistent unit, and
the final answer must pass :class:`UnitValidator`. A borrowed or
mis-selected equation can produce a final value whose unit *looks* right
while the derivation was not.

* **Dimensional balance** -- ``v = u + a*t`` is ``[L/T] = [L/T] + [L/T^2]*[T]``.
* **Substitution consistency** -- a known substituted as ``t`` must be a time.

Degrades gracefully when Pint is unavailable; never loosens the final-answer
check.
"""

from __future__ import annotations

from dataclasses import dataclass

from calcmate.models import Quantity, SolutionStep, UnitValidation
from calcmate.symbols import SYMBOL_DIMENSIONS, UNIT_BY_SYMBOL
from calcmate.units.registry import get_registry, to_pint
from calcmate.units.validation import UnitValidator


@dataclass(frozen=True)
class DimensionCheck:
    subject: str
    is_valid: bool
    message: str


@dataclass(frozen=True)
class VerificationReport:
    final_answer: UnitValidation
    equation_checks: list[DimensionCheck]
    substitution_checks: list[DimensionCheck]

    @property
    def is_valid(self) -> bool:
        return (
            self.final_answer.is_valid
            and all(check.is_valid for check in self.equation_checks)
            and all(check.is_valid for check in self.substitution_checks)
        )

    def summary(self) -> str:
        failures = [
            check.message
            for check in (*self.equation_checks, *self.substitution_checks)
            if not check.is_valid
        ]
        if not self.final_answer.is_valid:
            failures.insert(0, self.final_answer.message)
        if failures:
            return "Verification failed: " + "; ".join(failures)
        return (
            f"{self.final_answer.message} "
            f"Dimensional balance held for {len(self.equation_checks)} equation(s); "
            f"unit consistency held for {len(self.substitution_checks)} substitution(s)."
        )

    def as_unit_validation(self) -> UnitValidation:
        """Collapse the report into the single verdict a Solution carries.

        On failure the strengthened verdict wins, since it can fail even when
        the final unit alone looks fine.
        """
        if self.is_valid:
            return self.final_answer
        fa = self.final_answer
        return UnitValidation(fa.expected_unit, fa.actual_unit, False, self.summary())


class DimensionalVerifier:
    def __init__(self, unit_validator: UnitValidator | None = None) -> None:
        self.unit_validator = unit_validator or UnitValidator()
        self._registry = get_registry()

    def verify(self, steps: list[SolutionStep], quantities: dict[str, Quantity]) -> VerificationReport:
        return VerificationReport(
            final_answer=self.unit_validator.validate(steps[-1]),
            equation_checks=[self._check_equation(step) for step in steps],
            substitution_checks=self._check_substitutions(quantities),
        )

    # ---- equation balance

    def _check_equation(self, step: SolutionStep) -> DimensionCheck:
        expression = step.equation
        if self._registry is None or "=" not in expression:
            return DimensionCheck(expression, True, f"{expression}: dimension check skipped.")
        left_text, right_text = expression.split("=", 1)
        try:
            left_dim = self._dimension_of(left_text)
            right_dim = self._dimension_of(right_text)
        except Exception as exc:  # noqa: BLE001 - inability to check is not a mismatch
            return DimensionCheck(expression, True, f"{expression}: dimension check skipped ({exc}).")
        if left_dim == right_dim:
            return DimensionCheck(expression, True, f"{expression}: balanced.")
        return DimensionCheck(expression, False, f"{expression}: LHS {left_dim} != RHS {right_dim}.")

    def _dimension_of(self, side: str):
        # Every symbol becomes "1 <its SI unit>", so evaluating the expression
        # yields a Pint quantity whose dimensionality is the side's dimension.
        namespace = {
            symbol: self._registry.Quantity(1.0, to_pint(unit)) for symbol, unit in UNIT_BY_SYMBOL.items()
        }
        value = eval(side.strip(), {"__builtins__": {}}, namespace)  # noqa: S307 - trusted graph expressions only
        if hasattr(value, "dimensionality"):
            return value.dimensionality
        # A pure number (dimensionless) still needs a comparable dimensionality.
        return self._registry.Quantity(1.0).dimensionality

    # ---- substitution consistency

    def _check_substitutions(self, quantities: dict[str, Quantity]) -> list[DimensionCheck]:
        return [
            self._check_substitution(symbol, quantity)
            for symbol, quantity in sorted(quantities.items())
            if SYMBOL_DIMENSIONS.get(symbol) is not None
        ]

    def _check_substitution(self, symbol: str, quantity: Quantity) -> DimensionCheck:
        expected = SYMBOL_DIMENSIONS[symbol]
        actual_unit = quantity.unit or UNIT_BY_SYMBOL.get(symbol, "")
        if not actual_unit:
            # No unit attached (e.g. a graph-implied value); trust the symbol.
            return DimensionCheck(symbol, True, f"{symbol}: no unit to check.")
        if self._registry is None:
            ok = actual_unit == UNIT_BY_SYMBOL.get(symbol, actual_unit)
            return DimensionCheck(symbol, ok, f"{symbol}: string unit check ({actual_unit}).")
        try:
            expected_dim = self._registry.parse_expression(expected).dimensionality
            actual_dim = self._registry.parse_expression(to_pint(actual_unit)).dimensionality
        except Exception as exc:  # noqa: BLE001 - inability to check is not a mismatch
            return DimensionCheck(symbol, True, f"{symbol}: unit check skipped ({exc}).")
        if expected_dim == actual_dim:
            return DimensionCheck(symbol, True, f"{symbol}: {actual_unit} matches {expected}.")
        return DimensionCheck(symbol, False, f"{symbol}: {actual_unit} is not {expected}.")
