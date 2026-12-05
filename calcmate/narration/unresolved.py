"""The explanation shown when there is no verified answer (phase 5d).

Built deterministically from the graph diagnosis rather than by the LLM:
with no verified answer to anchor to, every reason given must come straight
from the solver's own traversal.
"""

from __future__ import annotations

from calcmate.narration.formatting import join_names, pretty_expression, unit_hint

# Phrasing for quantities whose plain name reads oddly in "add the ...".
_ASK_FOR = {
    "direction": "direction of motion (whether the two bodies move the same way or towards each other)",
}
MAX_EQUATIONS_LISTED = 4


def explain_unresolved(diagnosis: dict | None, target_name: str) -> str:
    if diagnosis is None or diagnosis.get("target_reachable"):
        return _failed_checks_message(target_name)

    target = diagnosis["target"]["name"]
    lines = [
        f"I couldn't work out the {target} from this question. The maths isn't the problem: "
        "the question doesn't give enough information to pin down a single answer, and rather "
        "than guess a number, I stopped here."
    ]
    lines += _what_the_question_tells_us(diagnosis)
    lines += _what_could_be_derived(diagnosis)
    lines += _why_that_isnt_enough(diagnosis, target)
    lines += _how_to_make_it_solvable(diagnosis)
    return "\n".join(lines)


def _failed_checks_message(target_name: str) -> str:
    """No diagnosis: the failure was a contradiction or a failed check."""
    return (
        f"I couldn't reach a verified answer for the {target_name}. The values I read from "
        "the question led to a result that did not pass the solver's checks (for example, the "
        "units did not line up), so I have held it back rather than show you a number that "
        "might not be right.\n"
        "## What you can try\n"
        "- Make sure every value in the question is written with its unit (m, s, m/s, m/s^2).\n"
        "- Rephrase the question so it says clearly which quantity you want to find."
    )


def _what_the_question_tells_us(diagnosis: dict) -> list[str]:
    lines = ["## What the question tells us"]
    seen: set[tuple] = set()  # "t" and "time" can both hold the same value
    for known in diagnosis["knowns"]:
        key = (known["name"], known["value"], known["unit"])
        if key in seen:
            continue
        seen.add(key)
        value = f"{known['value']:g} {known['unit']}".strip()
        suffix = " (implied by the wording)" if known["source"] == "implied" else ""
        lines.append(f"- {known['name']} = {value}{suffix}")
    if not seen:
        lines.append("- I couldn't read any numerical values from the question.")
    return lines


def _what_could_be_derived(diagnosis: dict) -> list[str]:
    if not diagnosis["derived"]:
        return []
    return ["## What I could work out from that"] + [
        f"- the {item['name']}, using {item['equation']['name'].lower()}" for item in diagnosis["derived"]
    ]


def _why_that_isnt_enough(diagnosis: dict, target: str) -> list[str]:
    lines = ["## Why that isn't enough"]
    usable = [c for c in diagnosis["candidate_equations"] if c["usable"] and c["missing"]]
    if not usable:
        lines.append(f"None of the equations in this chapter can find the {target} from what is given.")
        return lines
    lines.append(
        f"Each equation in this chapter that could give the {target} needs at least one more value "
        "that the question doesn't give:"
    )
    for candidate in usable[:MAX_EQUATIONS_LISTED]:
        missing = join_names([m["name"] for m in candidate["missing"]])
        lines.append(f"- {candidate['name']} ({pretty_expression(candidate['expression'])}) also needs the {missing}.")
    return lines


def _how_to_make_it_solvable(diagnosis: dict) -> list[str]:
    if not diagnosis["suggestions"]:
        return []
    options = [
        "the " + join_names([f"{_ASK_FOR.get(m['symbol'], m['name'])}{unit_hint(m['symbol'])}" for m in group])
        for group in diagnosis["suggestions"]
    ]
    lines = ["## How to make it solvable"]
    if len(options) == 1:
        lines.append(f"Add {options[0]} to the question, and I can solve it.")
    else:
        lines.append("Add any one of these to the question, and I can solve it:")
        lines += [f"- {option}" for option in options]
    return lines
