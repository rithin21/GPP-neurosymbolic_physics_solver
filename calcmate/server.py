"""HTTP API + static frontend. Run: ``python -m uvicorn calcmate.server:app --reload``

Routes:
  POST /api/solve        problem text -> Solution JSON (+ attempt_id)
  GET  /api/health       liveness
  GET  /api/weak-nodes   per-law mistake counts for the dashboard
  GET  /*                the React build (or legacy web/ page), SPA fallback
"""

from __future__ import annotations

from dotenv import load_dotenv

# Must run before anything reads the environment (Settings.from_env).
load_dotenv()

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from calcmate.config import FRONTEND_DIST_DIR, LEGACY_WEB_DIR  # noqa: E402
from calcmate.persistence import AttemptStore  # noqa: E402
from calcmate.pipeline import CalcMatePipeline  # noqa: E402


class SolveRequest(BaseModel):
    text: str             # the problem text
    correct: bool = True  # whether the student got it right (dashboard analytics)


class PipelineProvider:
    """Builds the pipeline on first use, so the server starts even without
    a GROQ_API_KEY (the first /api/solve then reports the missing key)."""

    def __init__(self) -> None:
        self._pipeline: CalcMatePipeline | None = None

    def get(self) -> CalcMatePipeline:
        if self._pipeline is None:
            self._pipeline = CalcMatePipeline()
        return self._pipeline


app = FastAPI(title="CalcMate")
pipelines = PipelineProvider()
attempt_store = AttemptStore()

# Serve the React build when it exists, else the original plain-HTML page.
# `npm run build` in frontend/ produces frontend/dist.
web_dir = FRONTEND_DIST_DIR if (FRONTEND_DIST_DIR / "index.html").exists() else LEGACY_WEB_DIR
app.mount("/static", StaticFiles(directory=LEGACY_WEB_DIR), name="static")
if (FRONTEND_DIST_DIR / "assets").is_dir():
    # Vite emits hashed bundles under /assets and references them absolutely.
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST_DIR / "assets"), name="assets")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(web_dir / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/solve")
def solve(request: SolveRequest) -> dict:
    try:
        solution = pipelines.get().solve(request.text)
    except ValueError as exc:  # every CalcMate error is a ValueError (see calcmate/errors.py)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    attempt = attempt_store.record(
        request.text,
        solution.law_nodes,
        solution.applied_constraints,
        solution.was_under_constrained,
        solution.was_contradiction,
        request.correct,
    )
    payload = solution.to_jsonable()
    payload["attempt_id"] = attempt.id
    return payload


@app.get("/api/weak-nodes")
def weak_nodes() -> list[dict]:
    return attempt_store.weak_nodes()


# Must be declared LAST: FastAPI matches routes in definition order, so an
# earlier catch-all would swallow every /api/* request above.
@app.get("/{full_path:path}")
def spa_fallback(full_path: str) -> FileResponse:
    """Serve the SPA for client-side routes like /dashboard and /solve.

    React Router owns those paths in the browser, but a refresh or a pasted
    link asks the server for them directly. Any non-API path that is not a
    real file on disk returns index.html and lets the router take over.
    """
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not found")
    candidate = web_dir / full_path
    if full_path and candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(web_dir / "index.html")
