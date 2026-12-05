/** HTTP calls to the FastAPI backend (proxied to :8000 by Vite in dev). */

import type { Solution } from "./types";

export class ApiError extends Error {}

export async function solveProblem(text: string): Promise<Solution> {
  const response = await fetch("/api/solve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!response.ok) {
    throw new ApiError(await errorDetail(response));
  }
  return response.json();
}

export async function checkHealth(): Promise<boolean> {
  try {
    const response = await fetch("/api/health");
    return response.ok;
  } catch {
    return false;
  }
}

/** FastAPI puts the message in `detail`; fall back to the status line. */
async function errorDetail(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (body?.detail) return String(body.detail);
  } catch {
    /* non-JSON error body — keep the status text */
  }
  return `Request failed (${response.status})`;
}
