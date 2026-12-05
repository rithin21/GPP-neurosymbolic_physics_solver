/** Helpers for reading an unresolved attempt's Diagnosis. */

import type { CandidateEquation, Diagnosis, DiagnosisKnown } from "@/lib/api";

const MAX_BLOCKING_EQUATIONS = 4;

/** Knowns with duplicate aliases (t and time, s and distance) collapsed. */
export function uniqueKnowns(diagnosis: Diagnosis): DiagnosisKnown[] {
  const seen = new Set<string>();
  return diagnosis.knowns.filter((k) => {
    const key = `${k.name}|${k.value}|${k.unit}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

/** Usable equations that are each missing at least one value. */
export function blockingEquations(diagnosis: Diagnosis): CandidateEquation[] {
  return diagnosis.candidate_equations
    .filter((c) => c.usable && c.missing.length > 0)
    .slice(0, MAX_BLOCKING_EQUATIONS);
}

/** Every symbol the traversal knew or derived. */
export function knownSymbols(diagnosis: Diagnosis): Set<string> {
  return new Set([...diagnosis.knowns.map((k) => k.symbol), ...diagnosis.derived.map((d) => d.symbol)]);
}
