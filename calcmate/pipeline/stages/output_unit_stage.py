"""Phase 7b: present the SI answer in the unit the question asked for.

The answer was already solved and verified in SI; this only converts the
final value ("in km/h", "how many minutes"). It never re-derives it.
"""

from __future__ import annotations

from dataclasses import replace

from calcmate.models import PhaseTrace, SolutionStep, UnitValidation
from calcmate.phases import Phase
from calcmate.pipeline.context import SolveContext
from calcmate.units import convert, parse_requested_unit


class OutputUnitStage:
    def run(self, ctx: SolveContext) -> None:
        reasoning = ctx.reasoning
        requested_unit = parse_requested_unit(reasoning.problem.raw_text)
        if requested_unit is None:
            return

        final_step = reasoning.steps[-1]
        converted_step = self._convert(final_step, requested_unit)
        if converted_step is None:
            ctx.trace.append(PhaseTrace.skipped(
                Phase.OUTPUT_UNIT_CONVERSION,
                f"Requested {requested_unit}, but no SI conversion is registered from {final_step.unit}.",
            ))
            return

        ctx.trace.append(PhaseTrace.ok(
            Phase.OUTPUT_UNIT_CONVERSION,
            f"Solved {final_step.value:g} {final_step.unit} (SI) and converted "
            f"to requested unit: {converted_step.value:g} {requested_unit}.",
        ))
        ctx.reasoning = replace(
            reasoning,
            steps=[*reasoning.steps[:-1], converted_step],
            unit_validation=UnitValidation(
                expected_unit=reasoning.unit_validation.expected_unit,
                actual_unit=converted_step.unit,
                is_valid=True,
                message=f"Final answer converted from SI ({final_step.unit}) to requested unit {requested_unit}.",
            ),
        )

    @staticmethod
    def _convert(step: SolutionStep, requested_unit: str) -> SolutionStep | None:
        if step.unit == requested_unit:
            return step
        # Convert from the full-precision value so the result is not degraded
        # by the 4-dp display rounding already applied to step.value.
        base_value = step.raw_value if step.raw_value is not None else step.value
        converted_value = convert(base_value, step.unit, requested_unit)
        if converted_value is None:
            return None
        return replace(step, value=round(converted_value, 4), unit=requested_unit, raw_value=converted_value)
