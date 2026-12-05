/**
 * Turn graph node ids, symbols and units into student-facing text.
 * Pure functions, no React.
 */

const EQUATION_NAMES: Record<string, string> = {
  eq_s_vt: "Distance at constant speed",
  eq_average_speed: "Average speed",
  eq_v_u_at: "First equation of motion",
  eq_s_ut_half_at2: "Second equation of motion",
  eq_v2_u2_2as: "Third equation of motion",
  eq_avg_velocity: "Average velocity",
  eq_time_of_flight: "Time of flight",
  eq_relative_speed: "Relative velocity",
  eq_meeting_time: "Time to meet",
};

const CONSTRAINT_NAMES: Record<string, string> = {
  constraint_from_rest: "Starts from rest, so u = 0",
  constraint_comes_to_rest: "Comes to rest, so v = 0",
  constraint_constant_speed: "Constant speed, so a = 0",
  constraint_max_height_v_zero: "At maximum height, v = 0",
  constraint_free_fall_upward_a_minus_g: "Free fall, so a = −9.8 m/s²",
  constraint_same_direction_relative_motion: "Same direction",
  constraint_opposite_direction_relative_motion: "Opposite directions",
  // The reasoner's meta-rules imply exactly what the graph constraints above
  // imply, and both can fire for one problem. Giving them identical labels
  // lets the UI de-duplicate them into a single chip.
  meta_from_rest_u_zero: "Starts from rest, so u = 0",
  meta_free_fall_a_minus_g: "Free fall, so a = −9.8 m/s²",
};

const SYMBOL_NAMES: Record<string, string> = {
  u: "initial velocity",
  v: "final velocity",
  a: "acceleration",
  t: "time",
  s: "displacement",
  speed: "speed",
  distance: "distance",
  time: "time",
  avg_v: "average velocity",
  v1: "velocity of first body",
  v2: "velocity of second body",
  relative_speed: "relative velocity",
  separation: "separation",
  direction: "direction",
};

/** SI unit per symbol — mirrors UNIT_BY_SYMBOL in calcmate/symbols.py. */
const SI_UNITS: Record<string, string> = {
  u: "m/s", v: "m/s", a: "m/s^2", t: "s", s: "m", speed: "m/s", distance: "m", time: "s",
  avg_v: "m/s", v1: "m/s", v2: "m/s", relative_speed: "m/s", separation: "m",
};

export const equationName = (id: string) => EQUATION_NAMES[id] ?? id;
export const constraintName = (id: string) => CONSTRAINT_NAMES[id] ?? id;
export const symbolName = (id: string) => SYMBOL_NAMES[id] ?? id;

/** "v = u + a*t" → "v = u + a·t" for display. */
export const prettyEquation = (expression: string) =>
  expression.replace(/\*\*/g, "^").replace(/\*/g, "·");

/** "m/s^2" → "m/s²" — the backend stores units ASCII-safe. */
export const prettyUnit = (unit: string) =>
  unit.replace(/\^2/g, "²").replace(/\^3/g, "³");

/** " (in m/s)" for a symbol with an SI unit, "" otherwise. */
export const unitHint = (symbol: string) => {
  const unit = SI_UNITS[symbol];
  return unit ? ` (in ${prettyUnit(unit)})` : "";
};

/** Phase ids like "4a_trigger_constraints" → "Trigger constraints". */
export function phaseLabel(phase: string): string {
  const withoutIndex = phase.replace(/^\d+[a-z]?_/, "");
  return withoutIndex.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
}

/** Phase status → text colour class. */
export const PHASE_STATUS_COLOR: Record<string, string> = {
  ok: "text-emerald-600",
  blocked: "text-red-600",
  skipped: "text-muted-foreground",
};
