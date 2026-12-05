"""Phase 5: forward chaining over the graph's equations.

Repeatedly find an equation with exactly one unknown symbol, solve it, and
treat the result as known - until the target is reached or nothing new can
be derived.

  derive_reachable()      - symbolic only (no numbers). Used for the 4d
                            completeness check and the unresolved diagnosis.
  ForwardChainingSolver   - the real numeric solve with SymPy.
"""

from __future__ import annotations

from dataclasses import replace

from calcmate.errors import ContradictionError, UnderConstrainedError
from calcmate.models import ExtractedProblem, PhaseTrace, Quantity, SolutionStep
from calcmate.phases import Phase
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.reasoning.equation_solver import SympyEquationSolver

MAX_PASSES = 20  # safety cap on forward-chaining passes

Equations = list[tuple[str, dict]]


def derive_reachable(
    equations: Equations,
    known: set[str],
    gate: EquationGate,
    fired: set[str],
    quantities: dict[str, Quantity],
) -> list[tuple[str, str]]:
    """Symbols derivable from ``known``, as ``[(symbol, equation_id), ...]``
    in discovery order. ``known`` is updated in place."""
    derived: list[tuple[str, str]] = []
    for _ in range(MAX_PASSES):
        progress = False
        for equation_id, attrs in equations:
            if not gate.allows(equation_id, fired, quantities):
                continue
            unknowns = set(attrs["symbols"]) - known
            if len(unknowns) == 1:
                symbol = unknowns.pop()
                known.add(symbol)
                derived.append((symbol, equation_id))
                progress = True
        if not progress:
            break
    return derived


class ForwardChainingSolver:
    def __init__(self, equation_solver: SympyEquationSolver, gate: EquationGate) -> None:
        self.equation_solver = equation_solver
        self.gate = gate

    def solve(
        self,
        problem: ExtractedProblem,
        equations: Equations,
        constraints_fired: list[str],
        trace: list[PhaseTrace],
    ) -> list[SolutionStep]:
        knowns: set[str] = set(problem.quantities)
        fired = set(constraints_fired)
        steps: list[SolutionStep] = []

        for iteration in range(MAX_PASSES):
            new_discoveries = False
            for equation_id, attrs, symbol in self._enabled(knowns, equations, fired, problem.quantities):
                if symbol in knowns:
                    continue  # solved earlier in this same pass
                try:
                    step = self.equation_solver.solve(equation_id, attrs, problem.quantities, symbol)
                except ContradictionError:
                    if symbol == problem.target:
                        raise  # a true contradiction on the target itself
                    continue  # an inconsistent intermediate equation is skipped
                except UnderConstrainedError:
                    continue

                knowns.add(symbol)
                problem = self._with_derived(problem, symbol, step)
                steps.append(step)
                new_discoveries = True

                if symbol == problem.target:
                    trace.append(PhaseTrace.ok(
                        Phase.SYMPY_SOLVING,
                        f"Solved {problem.target} in {iteration + 1} pass(es) via {len(steps)} step(s).",
                    ))
                    return steps

            if not new_discoveries:
                break

        if problem.target in knowns:
            trace.append(PhaseTrace.ok(Phase.SYMPY_SOLVING, f"Solved {problem.target} via {len(steps)} step(s)."))
            return steps

        trace.append(PhaseTrace.blocked(
            Phase.SYMPY_SOLVING,
            f"No numeric result for {problem.target} from knowns {sorted(knowns)}.",
        ))
        raise UnderConstrainedError(f"No numeric SymPy result for target {problem.target!r}.")

    def _enabled(
        self,
        knowns: set[str],
        equations: Equations,
        fired: set[str],
        quantities: dict[str, Quantity],
    ) -> list[tuple[str, dict, str]]:
        """Equations with exactly one unknown, snapshotted at the start of a pass."""
        enabled = []
        for equation_id, attrs in equations:
            if not self.gate.allows(equation_id, fired, quantities):
                continue
            unknowns = set(attrs["symbols"]) - knowns
            if len(unknowns) == 1:
                enabled.append((equation_id, attrs, next(iter(unknowns))))
        return enabled

    @staticmethod
    def _with_derived(problem: ExtractedProblem, symbol: str, step: SolutionStep) -> ExtractedProblem:
        # Feed the *unrounded* value forward. step.value is rounded to 4dp for
        # display; chaining that through several derivations compounds the
        # rounding into the final answer.
        value = step.raw_value if step.raw_value is not None else step.value
        return replace(
            problem,
            quantities={**problem.quantities, symbol: Quantity(symbol, value, step.unit, source_text="derived")},
        )
