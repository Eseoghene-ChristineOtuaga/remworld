"""FastAPI REST API and web UI server for remWorld.

Run locally: `uvicorn app:app --reload`
Endpoints:
  - GET /api/jobs?q=&location=&source=&eligibility=
  - POST /api/check-job
  - GET /api/health
  - GET / -> static/index.html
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
from pydantic import BaseModel, Field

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
    title="remWorld API",
    description="Remote and local tech jobs for everyone, with built-in Scam & Trust Shield.",
    version="2.0.0",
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
    q: str | None = Query(default=None, max_length=120, description="Keyword match across title, company, or tags"),
    location: str | None = Query(default=None, max_length=120, description="Substring match against location"),
    source: str | None = Query(default=None, max_length=40, description="Exact platform source match"),
    eligibility: str | None = Query(
        default=None,
        max_length=40,
        description="Regional eligibility filter: africa_friendly, africa_local, worldwide, emea, or restricted",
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
    url: str | None = Field(default=None, max_length=2000)
    text: str | None = Field(default=None, max_length=15000)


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
