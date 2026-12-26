"""FastAPI REST API and web UI server for Tech Job Hub.

Run locally: `uvicorn app:app --reload`
Locked contract (My_Agent.md):
  - GET /api/jobs?q=&location=&source= -> {"count": int, "sources": list[str], "jobs": list[dict]}
  - GET /api/health                    -> {"status": "ok"}
  - GET /                              -> static/index.html
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import database
import scam_detector

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "static" / "index.html"


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Ensure the SQLite table exists before handling requests."""
    db_path: str | None = getattr(application.state, "db_path", None)
    database.init_db(db_path)
    yield


app = FastAPI(
    title="Tech Job Hub API",
    description="Filterable REST API for the 5-source Tech Job Hub aggregator.",
    version="1.1.0",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=500)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


def _clean_param(value: str | None) -> str | None:
    """Normalize empty or whitespace-only query parameters to None."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


@app.get("/", response_class=FileResponse, include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page search interface."""
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/api/jobs")
def list_jobs(
    request: Request,
    q: str | None = Query(default=None, description="Keyword match across title, company, or tags"),
    location: str | None = Query(default=None, description="Substring match against location"),
    source: str | None = Query(default=None, description="Exact platform source match"),
    eligibility: str | None = Query(
        default=None,
        description="Africa eligibility filter: africa_friendly, africa_local, worldwide, emea, or restricted",
    ),
) -> dict[str, Any]:
    """Query jobs with optional keyword, location, source, and eligibility filters."""
    db_path: str | None = getattr(request.app.state, "db_path", None)
    jobs = database.search_jobs(
        q=_clean_param(q),
        location=_clean_param(location),
        source=_clean_param(source),
        eligibility=_clean_param(eligibility),
        db_path=db_path,
    )
    return {
        "count": len(jobs),
        "sources": list(database.VALID_SOURCES),
        "jobs": jobs,
    }


class JobCheckRequest(BaseModel):
    url: str | None = None
    text: str | None = None


@app.post("/api/check-job")
def check_job_listing(payload: JobCheckRequest) -> dict[str, Any]:
    """Scan a user-pasted job URL and/or job text for fake or scam signals."""
    url_s = (payload.url or "").strip()
    text_s = (payload.text or "").strip()
    if not url_s and not text_s:
        raise HTTPException(
            status_code=422,
            detail="Please paste a job link (URL) or job description text to scan.",
        )
    return scam_detector.analyze_submission(url=url_s or None, text=text_s or None)
