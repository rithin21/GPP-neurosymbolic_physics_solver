"""When is a graph equation allowed to be used?

Pattern: Specification. Each rule answers one question ("is this equation
physically valid here?"); EquationGate combines them with AND. Most
equations of motion are general identities and pass every rule; the rules
exist for the few that only hold under a specific physical situation.
To add a restriction, write a rule class and add it to DEFAULT_RULES.
"""

from __future__ import annotations

from typing import Protocol

from calcmate.models import Quantity


class EquationRule(Protocol):
    def allows(self, equation_id: str, fired_constraints: set[str], quantities: dict[str, Quantity] | None) -> bool:
        ...


class RequiresConstraintRule:
    """An equation that only holds when a specific constraint fired.

    Most "applicable_when" edges in the graph are informational (eq_v_u_at ->
    constraint_from_rest just documents a common scenario). eq_time_of_flight
    is the genuine exception: it assumes a projectile returning to its launch
    height under gravity. Left ungated, it fires on any problem where u and a
    happen to be known and fabricates a bogus "t".
    """

    REQUIRED_CONSTRAINT: dict[str, str] = {
        "eq_time_of_flight": "constraint_free_fall_upward_a_minus_g",
    }

    @classmethod
    def required_constraint(cls, equation_id: str) -> str | None:
        return cls.REQUIRED_CONSTRAINT.get(equation_id)

    def allows(self, equation_id: str, fired_constraints: set[str], quantities: dict[str, Quantity] | None) -> bool:
        required = self.required_constraint(equation_id)
        return required is None or required in fired_constraints


class UniformMotionOnlyRule:
    """``s = v*t`` holds only at constant velocity (a = 0).

    Left ungated it also matches accelerated problems, where v is the FINAL
    velocity - and since the solver commits to the first equation that reaches
    the target, it wins the race against the correct one. Worst case a
    constraint already set v=0 ("comes to rest") and it returns s = 0 m.
    """

    EQUATIONS = {"eq_s_vt"}

    def allows(self, equation_id: str, fired_constraints: set[str], quantities: dict[str, Quantity] | None) -> bool:
        if equation_id not in self.EQUATIONS:
            return True
        acceleration = (quantities or {}).get("a")
        return not (acceleration is not None and acceleration.value != 0)


DEFAULT_RULES: list[EquationRule] = [RequiresConstraintRule(), UniformMotionOnlyRule()]


class EquationGate:
    """True only when every rule allows the equation."""

    def __init__(self, rules: list[EquationRule] | None = None) -> None:
        self.rules = rules if rules is not None else DEFAULT_RULES

    def allows(
        self,
        equation_id: str,
        fired_constraints: set[str],
        quantities: dict[str, Quantity] | None = None,
    ) -> bool:
        return all(rule.allows(equation_id, fired_constraints, quantities) for rule in self.rules)
