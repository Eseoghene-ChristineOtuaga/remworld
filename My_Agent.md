# CLAUDE.md — Project Rules & Memory Anchor

## Stack & Constraints
- Python 3.11+, FastAPI, Uvicorn, SQLite3 (standard library), Requests, BeautifulSoup4, Python-Dotenv, Pytest.
- Do NOT introduce heavy ORMs (no SQLAlchemy) or frontend frameworks/bundlers (no React, Vue, or npm).
- Keep functions small, typed, and single-responsibility.

## Locked Database Schema (`jobs.db`)
Table `jobs`:
- `job_id` TEXT PRIMARY KEY  -- Must be prefixed: `{source}_{raw_id}`
- `title` TEXT NOT NULL
- `company` TEXT NOT NULL
- `location` TEXT
- `tags` TEXT
- `source` TEXT NOT NULL      -- 'remoteok' | 'jobicy' | 'opentrain' | 'greenhouse' | 'myjobmag' | 'jobberman' | 'brightermonday' | 'remotive' | 'globaljoblist' | 'hotnigerianjobs'
- `url` TEXT NOT NULL
- `posted_at` TEXT
- `eligibility` TEXT            -- 'africa_local' | 'worldwide' | 'emea' | 'restricted'
- `salary` TEXT
- `summary` TEXT
- `posted_to_tg` INTEGER DEFAULT 0

## Locked API Contract (`app.py`)
- `GET /api/jobs?q=&location=&source=&eligibility=` -> `{ "count": int, "sources": list[str], "jobs": list[dict] }`
- `GET /api/health` -> `{ "status": "ok" }`
- `GET /` -> Serves `static/index.html`

## Engineering & Token-Saving Rules
1. Read `REQUIREMENTS.md` before writing or modifying any module.
2. Never rename database columns, query parameters, or JSON keys without updating `REQUIREMENTS.md` first.
3. Wrap every external HTTP request in `try/except requests.RequestException` with a 15-second timeout so one failing job board never crashes the pipeline.
4. Use parameterized `?` SQL bindings exclusively—never string interpolation.
5. Every backend module must include a corresponding `tests/test_<module>.py` file.
6. Output only the requested target file(s); never reprint unchanged files.
