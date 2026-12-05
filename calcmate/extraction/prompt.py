"""The DSPy signature (the LLM's instructions) for phase 1 extraction."""

from __future__ import annotations

from typing import Any


def build_extraction_signature() -> Any:
    import dspy

    class ExtractPhysicsProblem(dspy.Signature):
        """Extract only explicit facts and trigger phrases from a 1D kinematics problem.

        Do not solve the problem. Do not choose equations. Do not infer hidden physics
        Return strict JSON with this shape:
        {
          "knowns_raw": {"u": 20, "a": -10},
          "units": {"u": "m/s", "a": "m/s^2"},
          "source_text": {"u": "initial velocity 20 m/s", "a": "acceleration -10 m/s^2"},
          "unknown_hint": "s",
          "domain_hint": "kinematics",
          "matched_trigger_phrases": ["maximum height", "thrown upward"]
        }

        Symbols: u initial velocity, v final velocity, a acceleration,
        t time, s displacement/distance/height, distance, speed, time,
        avg_v average velocity, v1 velocity of the first object, v2 velocity
        of the second object, separation initial gap between two objects.
        For Grade 6 and Grade 7 uniform-motion questions, use plain targets:
        speed for "find speed", distance for "find distance", and time for
        "find time". Keep acceleration/SUVAT questions on u, v, a, t, s. For
        problems about two moving objects (relative velocity, time to meet,
        time to catch up), use v1 for the first object's speed, v2 for the
        second object's speed, and separation for the initial gap between
        them - do not compute the relative velocity yourself.
        Recognize trigger phrases such as average speed, uniform motion,
        constant speed, starts from rest, comes to rest, travels, covers,
        journey, walks, runs, moves, towards each other, opposite directions,
        same direction, chasing, and catching up.
        Trigger phrases must be copied from phrases present in the problem text.
        Do not infer hidden physics values such as v=0 at maximum height.
        Do not convert units. Report each value exactly as it appears in the
        source text, with its original unit unchanged - e.g. "5 km" must stay
        knowns_raw value 5 with unit "km" (not converted to 5000/"m"), and
        "20 minutes" must stay value 20 with unit "minutes" (not "s"). Unit
        conversion is handled separately downstream; converting here, even
        partially or for only some quantities, produces wrong answers.
        """

        problem_text: str = dspy.InputField()
        extraction_json: str = dspy.OutputField(desc="Strict JSON only, no markdown.")

    return ExtractPhysicsProblem
