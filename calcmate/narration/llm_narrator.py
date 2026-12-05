"""Layer 3: the LLM narration boundary (DSPy + Groq).

The LLM rewrites the verified payload into a tutor-style explanation. Its
output is only accepted if it passes a faithfulness check; otherwise (or if
the call fails outright) ``narrate`` returns None and the Narrator chain
moves on to the template narration.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from calcmate.config import Settings
from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.llm import build_lm, build_program
from calcmate.models import ExtractedProblem, SolutionStep
from calcmate.narration.payload import build_verified_payload

logger = logging.getLogger(__name__)

# Words that signal the model re-derived the answer and is now disputing it.
CONTRADICTION_CUES = (
    "error",
    "discrepancy",
    "however",
    "seems",
    "incorrect",
    "mistake",
    "should be",
    "does not match",
    "doesn't match",
    "wrong",
    "actually",
)


def build_narration_signature() -> Any:
    import dspy

    class NarrateVerifiedSolution(dspy.Signature):
        """You are a patient physics tutor writing a worked solution for a
        high-school student who is learning kinematics. The solution in
        verified_solution_json has already been solved and checked; your job
        is to TEACH it, so the student understands why each step is taken, not
        just what the numbers are.

        Write these sections, in this order. Start each one with a markdown
        heading line exactly as shown:

        ## Understanding the problem
        Two or three sentences: describe in everyday words what is physically
        happening in the question, and say which quantity we must find (use
        target.name, not just its symbol).

        ## What we know
        One "- " bullet per entry in given: its name, symbol, value and unit,
        and the words of the question it came from (from_question). Then one
        bullet per entry in wording_constraints: quote the idea and explain
        WHY the wording implies that value (for example, "starts from rest"
        means it is not moving at the start, so the initial velocity u is 0).

        ## Choosing the equation
        For every verified step, name the equation (equation_name) and the
        law it belongs to (law_name). In one or two sentences explain why it
        fits: it connects the quantities we know to the one we want, leaving
        exactly one unknown. If there is more than one step, explain why the
        intermediate quantity has to be found first.

        ## Solving
        For every verified step, on separate lines: write the equation;
        rearrange it in letters only so the unknown is on its own; write the
        substitution using the numbers in substitution; then give the result
        with the value and unit exactly as provided.

        ## Answer
        One sentence giving the final answer with its value and unit exactly
        as provided. Then one or two sentences on what it means physically,
        for example what a negative sign says about direction.

        ## Key idea
        One or two sentences on the general principle to remember for
        similar problems.

        Aim for roughly 200 to 350 words.

        Hard rules:
        - Use ONLY facts in verified_solution_json. Every value, equation
          and final answer must match it EXACTLY.
        - Do NOT convert units. The answer's unit is already correct.
        - Do NOT recompute, re-derive, or double-check any number, and do
          NOT write any intermediate arithmetic result that is not in
          verified_solution_json.
        - Do NOT question, dispute, or flag the answer; it is verified.
        - Write plain text: no LaTeX (no \\frac, \\text, $ or \\( \\)) and no
          markdown bold or italics. Write powers as v^2 and multiplication as
          a middle dot, for example a·t (never use the * character).
        - Never use these words: however, actually, seems, error, mistake,
          incorrect, wrong, discrepancy, "should be", "does not match".
        """

        verified_solution_json: str = dspy.InputField()
        narration: str = dspy.OutputField(desc="Student-facing worked explanation with the six ## sections.")

    return NarrateVerifiedSolution


def is_faithful(narration: str, steps: list[SolutionStep]) -> bool:
    """Reject narration that disputes or drifts from the verified answer.

    Guards against the model re-deriving the answer, inventing a unit
    conversion, and then contradicting the verified value.
    """
    text = narration.lower()
    if any(cue in text for cue in CONTRADICTION_CUES):
        return False
    # The verified final value must appear (so the narration is about it).
    return f"{steps[-1].value:g}".lower() in text.replace(",", "")


class LLMNarration:
    name = "llm"

    def __init__(self, graph: PhysicsKnowledgeGraph, settings: Settings) -> None:
        self.graph = graph
        lm = build_lm(settings, model=settings.groq_model, temperature=0.2)
        self.program = build_program(build_narration_signature(), lm)

    def narrate(self, problem: ExtractedProblem, constraints: list[str], steps: list[SolutionStep]) -> str | None:
        payload = build_verified_payload(self.graph, problem, constraints, steps)
        try:
            prediction = self.program(verified_solution_json=json.dumps(payload))
        except Exception as exc:  # noqa: BLE001 - any LLM failure falls back to the template
            logger.warning("LLM narration failed, using template narration instead: %s", exc)
            return None
        narration = getattr(prediction, "narration", "").strip()
        if narration and is_faithful(narration, steps):
            return narration
        return None
