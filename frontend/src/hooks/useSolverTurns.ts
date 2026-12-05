/**
 * Conversation state for the solver page: each question becomes a "turn"
 * that is pending until the backend answers (or fails).
 */

import * as React from "react";
import { solveProblem, type Solution } from "@/lib/api";

export interface Turn {
  id: number;
  question: string;
  solution?: Solution;
  error?: string;
  pending: boolean;
}

export function useSolverTurns() {
  const [turns, setTurns] = React.useState<Turn[]>([]);
  const nextId = React.useRef(0);

  const update = (id: number, patch: Partial<Turn>) =>
    setTurns((prev) => prev.map((t) => (t.id === id ? { ...t, ...patch } : t)));

  const ask = React.useCallback(async (text: string) => {
    const question = text.trim();
    if (!question) return;

    const id = nextId.current++;
    setTurns((prev) => [...prev, { id, question, pending: true }]);
    try {
      update(id, { solution: await solveProblem(question), pending: false });
    } catch (err) {
      update(id, { error: err instanceof Error ? err.message : "Something went wrong.", pending: false });
    }
  }, []);

  return { turns, ask };
}
