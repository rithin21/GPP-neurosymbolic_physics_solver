"""Builds DSPy programs bound to a Groq model, and parses their JSON replies.

Every LLM boundary (extraction, narration, the experimental planner and
fallback) goes through :func:`build_program`. Each program carries its *own*
model via ``Predict.set_lm`` instead of relying on DSPy's process-global
``dspy.configure``, so two boundaries can use different models or
temperatures without silently overwriting each other's settings.
"""

from __future__ import annotations

import json
from typing import Any

from calcmate.config import Settings
from calcmate.errors import LLMOutputError


def build_lm(settings: Settings, *, model: str, temperature: float, max_tokens: int | None = None) -> Any:
    """A DSPy LM pointed at Groq's OpenAI-compatible endpoint."""
    import dspy

    return dspy.LM(
        f"openai/{model}",
        api_key=settings.groq_api_key,
        api_base=settings.groq_api_base,
        temperature=temperature,
        max_tokens=max_tokens if max_tokens is not None else settings.groq_max_tokens,
    )


def build_program(signature: Any, lm: Any) -> Any:
    """``dspy.Predict(signature)`` bound to ``lm``."""
    import dspy

    program = dspy.Predict(signature)
    program.set_lm(lm)
    return program


def parse_json_object(raw: str) -> dict[str, Any]:
    """Pull the first JSON object out of an LLM reply.

    Tolerates a markdown code fence and any text after the object (e.g.
    DSPy's "[[ ## completed ## ]]" marker). Raises LLMOutputError when there
    is no JSON object to be found.
    """
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()
    try:
        # raw_decode stops at the end of the first JSON object.
        data, _ = json.JSONDecoder().raw_decode(cleaned[cleaned.find("{"):])
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"was not valid JSON: {raw}") from exc
    if not isinstance(data, dict):
        raise LLMOutputError("must be a JSON object.")
    return data


def parse_json_object_or_empty(raw: str) -> dict[str, Any]:
    """Like :func:`parse_json_object`, but ``{}`` instead of raising."""
    try:
        return parse_json_object(raw)
    except LLMOutputError:
        return {}
