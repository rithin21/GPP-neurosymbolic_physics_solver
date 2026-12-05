"""Shared plumbing for the LLM boundaries (Groq via DSPy)."""

from calcmate.llm.client import build_lm, build_program, parse_json_object, parse_json_object_or_empty

__all__ = ["build_lm", "build_program", "parse_json_object", "parse_json_object_or_empty"]
