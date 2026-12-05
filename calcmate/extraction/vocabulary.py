"""Word lists and regexes the extraction layer uses to read problem text.

Pure data: no functions with behaviour beyond building patterns. When a new
phrasing needs to be accepted, add its base form here; the inflection
tolerance in calcmate.text_patterns handles plurals/tenses automatically.
"""

from __future__ import annotations

import re

from calcmate.symbols import CANONICAL_SYMBOLS, SYMBOL_ALIASES, UNIT_BY_SYMBOL
from calcmate.text_patterns import compile_phrase, compile_phrase_set, phrase_to_pattern

SUPPORTED_SYMBOLS = set(UNIT_BY_SYMBOL)

# ---------------------------------------------------------------- symbol families
# Two vocabularies describe the same motion: SUVAT symbols for accelerated
# motion, and plain Grade 6/7 quantities for constant-speed problems.
GRADE_6_7_FAMILY = {"speed", "distance", "time"}
SUVAT_FAMILY = {"u", "v", "a", "t", "s"}

# eq_average_speed (the only grade 6/7 equation) has no acceleration term -
# it's inherently a uniform-motion/no-acceleration model - so a stray "u"
# (initial velocity) or "v" (final velocity) both just mean "the speed" in
# that context. "v" is checked first since it's the more common LLM label
# for "the" velocity in a single-speed problem; "u" only maps if "speed"
# is still unclaimed.
SUVAT_TO_GRADE_6_7 = {"v": "speed", "u": "speed", "s": "distance", "t": "time"}

# Reverse direction: a stray grade 6/7 "speed" reconciled into a SUVAT-family
# problem *as a known quantity* almost always describes the given speed at
# the start of the problem ("moving at 25 m/s", "starts from rest") rather
# than the final velocity being solved for - the final velocity is either
# the target itself (so it shouldn't also appear as a known) or supplied
# separately by a constraint (comes-to-rest, max-height). Mapping it to "u"
# instead of "v" is what makes braking/free-fall problems phrased with a
# plain "speed" solvable instead of silently asserting the wrong final
# velocity as already known. Deliberately different from
# GRADE_6_7_TARGET_TO_SUVAT: the same word "speed" means the given "u" when
# it's a known, but the sought "v" when it's the target.
GRADE_6_7_KNOWN_TO_SUVAT = {"speed": "u", "distance": "s", "time": "t"}

# Used only to convert the *target* symbol: "find its speed" under
# acceleration means "find the final velocity", i.e. v - not u.
GRADE_6_7_TARGET_TO_SUVAT = {"speed": "v", "distance": "s", "time": "t"}

# ---------------------------------------------------------------- acceleration evidence
# Evidence that a problem involves acceleration (SUVAT), even when it's
# phrased with plain Grade 6/7 vocabulary ("find its speed"). TARGET_PATTERNS
# below would otherwise route these onto the constant-speed-only Grade 6/7
# equation, which has no way to represent a changing speed at all.
ACCELERATION_EVIDENCE_PATTERN = compile_phrase_set(
    ["accelerat", "decelerat", "brak", "free fall", "thrown upward", "thrown up", "dropped"]
)
ACCELERATION_UNIT_RE = re.compile(r"m/s\^?2|m/s²|met(?:er|re)s?\s*per\s*second\s*squared", re.IGNORECASE)

# ---------------------------------------------------------------- grade 6/7 wording
# Uniform-motion trigger phrases, added to the trigger list whenever they
# occur in the text (whether or not the LLM reported them).
GRADE_6_7_TRIGGER_PHRASES = [
    "average speed",
    "uniform motion",
    "constant speed",
    "starts from rest",
    "comes to rest",
    "travels",
    "covers",
    "journey",
    "walks",
    "runs",
    "moves",
]
GRADE_6_7_TRIGGER_PATTERNS = [(phrase, compile_phrase(phrase)) for phrase in GRADE_6_7_TRIGGER_PHRASES]

# Grade 6/7 questions ask for a plain quantity ("speed", "distance", "time")
# rather than a SUVAT symbol. A small set of question-verb patterns catches
# new phrasings ("determine the speed", "compute distance") automatically.
_QUESTION_VERB = r"(?:find|calculate|compute|determine|what(?:'s|\s+is))"
TARGET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"\b{_QUESTION_VERB}\s+(?:its|the)?\s*speed\b", re.IGNORECASE), "speed"),
    (re.compile(rf"\b{_QUESTION_VERB}\s+(?:its|the)?\s*distance\b", re.IGNORECASE), "distance"),
    (re.compile(r"\bhow\s+far\b", re.IGNORECASE), "distance"),
    (re.compile(rf"\b{_QUESTION_VERB}\s+(?:its|the)?\s*time\b", re.IGNORECASE), "time"),
    (re.compile(r"\bhow\s+long\b", re.IGNORECASE), "time"),
]

# ---------------------------------------------------------------- unit spellings
# Unit strings coming back from the LLM vary ("meters/second", "m per s",
# "sec"). Applied in order to collapse every variant to the canonical unit.
UNIT_NORMALIZATION_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bper\b"), "/"),
    (re.compile(r"met(?:er|re)s?\b"), "m"),
    (re.compile(r"kilomet(?:er|re)s?\b"), "km"),
    (re.compile(r"sec(?:ond)?s?\b"), "s"),
    (re.compile(r"\bhrs?\b"), "h"),
    (re.compile(r"\bhours?\b"), "h"),
    (re.compile(r"\bmin(?:ute)?s?\b"), "min"),
    (re.compile(r"\bkmph\b"), "km/h"),
    (re.compile(r"squared\b"), "^2"),
    (re.compile(r"\s+"), ""),
    (re.compile(r"(?<=/m)2\b"), "^2"),
    (re.compile(r"(?<=/s)2\b"), "^2"),
]

# ---------------------------------------------------------------- number + unit regexes
# Unit text trailing the last number of a quote: "initial velocity 20 m/s"
# -> "m/s". Anchored at the end since a quoted value/unit pair ends the quote.
NUMBER_THEN_UNIT_RE = re.compile(r"-?\d+\.?\d*\s*([a-zA-Z][a-zA-Z/\^0-9]*)\s*$")

# Same anchor, but captures the number too (unit optional) - used to recover
# a quantity the LLM quoted in source_text but forgot to put in knowns_raw.
NUMBER_AND_UNIT_RE = re.compile(r"(-?\d+\.?\d*)\s*([a-zA-Z][a-zA-Z/\^0-9]*)?\s*$")

# The trailing duration clause ("for 5 s", "in 6 s", "after 4 s") is the
# single quantity the LLM most often drops from knowns_raw.
DURATION_PHRASE_RE = re.compile(
    r"\b(?:for|in|after|over)\s+(-?\d+\.?\d*)\s*(seconds?|secs?|s|minutes?|mins?|min|hours?|hrs?|h)\b",
    re.IGNORECASE,
)


def _build_shorthand_assignment_patterns() -> dict[str, re.Pattern[str]]:
    """Compact "symbol = value unit" givens ("t=5sec", "u = 20 m/s").

    One pattern per canonical symbol, built from its accepted aliases. The
    right-hand side must start with a digit so a quoted equation
    ("v = u + a*t") never matches.
    """
    patterns: dict[str, re.Pattern[str]] = {}
    for symbol in CANONICAL_SYMBOLS:
        aliases = SYMBOL_ALIASES.get(symbol, set()) | {symbol}
        alternation = "|".join(sorted(filter(None, (phrase_to_pattern(alias) for alias in aliases))))
        if not alternation:
            continue
        patterns[symbol] = re.compile(
            rf"(?:{alternation})\s*=\s*(-?\d+\.?\d*)\s*([a-zA-Z][a-zA-Z/\^0-9]*)?",
            re.IGNORECASE,
        )
    return patterns


SHORTHAND_ASSIGNMENT_PATTERNS = _build_shorthand_assignment_patterns()
