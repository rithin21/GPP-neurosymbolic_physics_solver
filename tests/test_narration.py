"""The narrator must never fail a request: a broken or unfaithful LLM reply
falls through to the deterministic template narration."""

import unittest

from calcmate.knowledge import load_default_graph
from calcmate.models import ExtractedProblem, Quantity, SolutionStep
from calcmate.narration import LLMNarration, Narrator, TemplateNarration


def _solved_problem():
    problem = ExtractedProblem(
        raw_text="A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
        target="v",
        quantities={
            "u": Quantity("u", 0.0, "m/s", "constraint_from_rest"),
            "a": Quantity("a", 2.0, "m/s^2", "accelerates at 2 m/s^2"),
            "t": Quantity("t", 5.0, "s", "for 5 s"),
        },
    )
    step = SolutionStep(
        equation_node="eq_v_u_at",
        law_node="law_kinematics_uniform_acceleration",
        equation="v = u + a*t",
        substitution={"u": 0.0, "a": 2.0, "t": 5.0},
        solved_symbol="v",
        value=10.0,
        unit="m/s",
    )
    return problem, ["constraint_from_rest"], [step]


class _StubPrediction:
    def __init__(self, narration):
        self.narration = narration


def _llm_strategy(graph, program):
    # Bypass __init__ so no real Groq model is built.
    strategy = LLMNarration.__new__(LLMNarration)
    strategy.graph = graph
    strategy.program = program
    return strategy


class NarratorFallbackTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_default_graph()
        self.template = TemplateNarration(self.graph)

    def _narrate(self, program):
        narrator = Narrator(self.graph, strategies=[_llm_strategy(self.graph, program), self.template])
        return narrator.narrate(*self._args())

    def _args(self):
        problem, constraints, steps = _solved_problem()
        return problem, constraints, steps

    def test_llm_exception_falls_back_to_template(self):
        def broken_program(**_):
            raise RuntimeError("Failed to validate JSON")

        self.assertEqual(self._narrate(broken_program), self.template.narrate(*self._args()))

    def test_unfaithful_llm_narration_falls_back_to_template(self):
        disputed = lambda **_: _StubPrediction("The answer seems wrong; it should be 12 m/s.")  # noqa: E731
        self.assertEqual(self._narrate(disputed), self.template.narrate(*self._args()))

    def test_faithful_llm_narration_is_used(self):
        faithful = lambda **_: _StubPrediction("## Answer\nThe final velocity is 10 m/s.")  # noqa: E731
        self.assertEqual(self._narrate(faithful), "## Answer\nThe final velocity is 10 m/s.")


if __name__ == "__main__":
    unittest.main()
