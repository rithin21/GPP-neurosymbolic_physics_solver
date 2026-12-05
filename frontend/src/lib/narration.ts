/**
 * Clean up narrator output for display.
 *
 * The narrator is an LLM writing for a student, and it reaches for LaTeX and
 * markdown unprompted: \( … \), \boxed{…}, \text{m/s}, **Given:**. Rendering
 * that verbatim next to a clean answer card looks broken, so strip the markup
 * down to readable lines and tag the ones that are equations.
 */

export interface NarrationLine {
  text: string;
  kind: "heading" | "math" | "bullet" | "body";
}

export function formatNarration(narration: string): NarrationLine[] {
  return stripMarkup(narration)
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map(classifyLine);
}

function stripMarkup(narration: string): string {
  let cleaned = narration
    // Display and inline math delimiters -> newlines so equations sit alone.
    .replace(/\\\[|\\\]/g, "\n")
    .replace(/\\\(|\\\)/g, "")
    .replace(/\$\$?/g, "")
    // Arrows, spacing and symbol commands.
    .replace(/\\(?:quad|qquad|,|;|:|!|>| )/g, " ")
    .replace(/\\(?:Rightarrow|rightarrow|to|implies)/g, "→")
    .replace(/\\times/g, "×")
    .replace(/\\cdot/g, "·")
    .replace(/\\pm/g, "±")
    .replace(/\\left|\\right/g, "")
    .replace(/\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, "($1)/($2)");

  // \text{…} and \boxed{…} nest — \boxed{s = 20 \text{m}} needs two passes.
  // Repeat until the string stops changing rather than guessing a depth.
  const WRAPPER = /\\(?:text|mathrm|textbf|textit|boxed|operatorname)\s*\{([^{}]*)\}/g;
  for (let i = 0; i < 5; i++) {
    const next = cleaned.replace(WRAPPER, "$1");
    if (next === cleaned) break;
    cleaned = next;
  }

  return cleaned
    // Superscript/subscript braces: v^{2} -> v^2, a_{x} -> a_x
    .replace(/([\^_])\{([^{}]*)\}/g, "$1$2")
    // Any LaTeX command we did not name explicitly.
    .replace(/\\[a-zA-Z]+/g, "")
    // Markdown emphasis — we render plain text, so drop the markers.
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/(?<!\*)\*(?!\*)/g, "")
    // Non-breaking hyphens the model emits mid-word ("Step‑wise").
    .replace(/‑/g, "-")
    // Braces left behind once their command was removed.
    .replace(/[{}]/g, "")
    .replace(/[ \t]{2,}/g, " ");
}

function classifyLine(text: string): NarrationLine {
  // The narrator is prompted to open each section with "## Heading".
  if (/^#{1,6}\s+/.test(text)) {
    return { text: text.replace(/^#{1,6}\s+/, "").replace(/:$/, ""), kind: "heading" };
  }
  if (/^[-•]\s+/.test(text)) {
    return { text: text.replace(/^[-•]\s+/, ""), kind: "bullet" };
  }
  if (/^(given|find|answer|step|solution)\b.*:?$/i.test(text) && text.length < 40) {
    return { text: text.replace(/:$/, ""), kind: "heading" };
  }
  // A line that is mostly symbols and an equals sign is an equation.
  if (/=/.test(text) && text.replace(/[^a-zA-Z]/g, "").length <= text.length / 2) {
    return { text, kind: "math" };
  }
  return { text, kind: "body" };
}
