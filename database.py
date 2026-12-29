"""Database persistence layer for RemWorld (SQLite locally, PostgreSQL when DATABASE_URL is set).

Schema is locked by My_Agent.md / REQUIREMENTS.md.
- Local dev & tests (or explicit `db_path`): SQLite3 with `?` bindings.
- Production (Vercel / GitHub Actions with `DATABASE_URL` set and `db_path is None`):
  PostgreSQL via psycopg3 (`prepare_threshold=None` for Supabase transaction pooler).
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any, Iterable

from dotenv import load_dotenv

load_dotenv()

DEFAULT_DB_PATH: str = os.getenv("DB_PATH", "jobs.db")

VALID_SOURCES: tuple[str, ...] = (
    "remoteok",
    "jobicy",
    "opentrain",
    "greenhouse",
    "ashby",
    "myjobmag",
    "jobberman",
    "brightermonday",
    "remotive",
    "globaljoblist",
    "hotnigerianjobs",
    "weworkremotely",
    "himalayas",
    "workingnomads",
    "jobspresso",
    "landingjobs",
    "nodesk",
    "workable",
    "lever",
)

JOB_FIELDS: tuple[str, ...] = (
    "job_id",
    "title",
    "company",
    "location",
    "tags",
    "source",
    "url",
    "posted_at",
    "eligibility",
    "salary",
    "summary",
    "trust_score",
    "trust_verdict",
)

AFRICA_FRIENDLY_ELIGIBILITIES: tuple[str, ...] = (
    "africa_local",
    "worldwide",
    "emea",
)

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id        TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    company       TEXT NOT NULL,
    location      TEXT,
    tags          TEXT,
    source        TEXT NOT NULL,
    url           TEXT NOT NULL,
    posted_at     TEXT,
    eligibility   TEXT,
    salary        TEXT,
    summary       TEXT,
    trust_score   INTEGER DEFAULT 85,
    trust_verdict TEXT DEFAULT 'verified',
    posted_to_tg  INTEGER DEFAULT 0
)
"""

_INSERT_SQL_SQLITE = """
INSERT OR IGNORE INTO jobs (
    job_id, title, company, location, tags, source, url, posted_at, eligibility, salary, summary, trust_score, trust_verdict
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_SQL_PG = """
INSERT INTO jobs (
    job_id, title, company, location, tags, source, url, posted_at, eligibility, salary, summary, trust_score, trust_verdict
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (job_id) DO NOTHING
"""


def _get_database_url(db_path: str | None = None) -> str | None:
    """Return PostgreSQL URL when no explicit SQLite db_path is passed."""
    if db_path is not None:
        return None
    url = os.getenv("DATABASE_URL", "").strip()
    if url.startswith(("postgres://", "postgresql://")):
        return url
    return None


def _get_pg_connection(db_url: str) -> Any:
    """Open a psycopg3 connection compatible with Supabase Transaction Pooler (port 6543)."""
    import psycopg
    from psycopg.rows import dict_row

    return psycopg.connect(
        db_url,
        row_factory=dict_row,
        prepare_threshold=None,
        connect_timeout=10,
    )


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with dict-like row access."""
    conn = sqlite3.connect(db_path or DEFAULT_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | None = None) -> None:
    """Create the `jobs` table, indexes, and migrate legacy schemas."""
    pg_url = _get_database_url(db_path)
    if pg_url:
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute(_CREATE_TABLE_SQL)
                cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs(source)")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_posted_at ON jobs(posted_at DESC)")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_eligibility ON jobs(eligibility)")
            conn.commit()
        return

    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(_CREATE_TABLE_SQL)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        for col in ("posted_at", "eligibility", "salary", "summary"):
            if col not in columns:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} TEXT")
        if "trust_score" not in columns:
            conn.execute("ALTER TABLE jobs ADD COLUMN trust_score INTEGER DEFAULT 85")
        if "trust_verdict" not in columns:
            conn.execute("ALTER TABLE jobs ADD COLUMN trust_verdict TEXT DEFAULT 'verified'")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs(source)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_posted_at ON jobs(posted_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_eligibility ON jobs(eligibility)")


def make_job_id(source: str, raw_id: str | int) -> str:
    """Build a collision-free primary key: `{source}_{raw_id}`."""
    return f"{source}_{raw_id}"


def _job_to_params(job: dict[str, Any]) -> tuple[Any, ...]:
    """Validate a normalized job dict and convert it to insert parameters."""
    source = job.get("source")
    job_id = job.get("job_id")
    if source not in VALID_SOURCES:
        raise ValueError(f"Invalid source: {source!r}")
    if not isinstance(job_id, str) or not job_id.startswith(f"{source}_"):
        raise ValueError(f"job_id must be prefixed with '{source}_': {job_id!r}")
    for required in ("title", "company", "url"):
        if not job.get(required):
            raise ValueError(f"Missing required field: {required}")
    params = []
    for field in JOB_FIELDS:
        if field == "trust_score":
            params.append(job.get("trust_score") if job.get("trust_score") is not None else 85)
        elif field == "trust_verdict":
            params.append(job.get("trust_verdict") or "verified")
        else:
            params.append(job.get(field))
    return tuple(params)


def insert_jobs(jobs: Iterable[dict[str, Any]], db_path: str | None = None) -> int:
    """Insert jobs idempotently. Returns number of new rows inserted."""
    params = [_job_to_params(job) for job in jobs]
    if not params:
        return 0

    pg_url = _get_database_url(db_path)
    if pg_url:
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS c FROM jobs")
                before = int(cur.fetchone()["c"])
                cur.executemany(_INSERT_SQL_PG, params)
                cur.execute("SELECT COUNT(*) AS c FROM jobs")
                after = int(cur.fetchone()["c"])
            conn.commit()
        return max(0, after - before)

    with get_connection(db_path) as conn:
        before = conn.total_changes
        conn.executemany(_INSERT_SQL_SQLITE, params)
        return conn.total_changes - before


def get_unposted_jobs(limit: int = 10, db_path: str | None = None) -> list[dict[str, Any]]:
    """Return up to `limit` jobs not yet broadcast to Telegram."""
    pg_url = _get_database_url(db_path)
    if pg_url:
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM jobs WHERE posted_to_tg = 0 LIMIT %s", (limit,))
                return [dict(row) for row in cur.fetchall()]

    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM jobs WHERE posted_to_tg = 0 LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def mark_posted(job_id: str, db_path: str | None = None) -> None:
    """Flag a job as broadcast to Telegram."""
    pg_url = _get_database_url(db_path)
    if pg_url:
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE jobs SET posted_to_tg = 1 WHERE job_id = %s", (job_id,))
            conn.commit()
        return

    with get_connection(db_path) as conn:
        conn.execute("UPDATE jobs SET posted_to_tg = 1 WHERE job_id = ?", (job_id,))


def prune_expired_jobs(max_age_days: int = 30, db_path: str | None = None) -> int:
    """Delete listings whose posted_at is older than `max_age_days`. Returns rows removed."""
    pg_url = _get_database_url(db_path)
    if pg_url:
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM jobs "
                    "WHERE posted_at ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}' "
                    "AND NOW() - (posted_at::timestamptz) > (%s || ' days')::interval",
                    (int(max_age_days),),
                )
                deleted = cur.rowcount or 0
            conn.commit()
        return deleted

    with get_connection(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM jobs "
            "WHERE posted_at IS NOT NULL AND posted_at != '' "
            "AND julianday('now') - julianday(posted_at) > ?",
            (max_age_days,),
        )
        return cur.rowcount


def prune_missing_source_jobs(
    source: str,
    active_job_ids: set[str] | list[str],
    db_path: str | None = None,
) -> int:
    """Remove rows for `source` whose job_id is no longer in `active_job_ids`.

    Safety guard: does nothing if `active_job_ids` is empty so a failed scrape
    cannot accidentally wipe a board.
    """
    ids = [jid for jid in active_job_ids if jid]
    if not ids or source not in VALID_SOURCES:
        return 0

    pg_url = _get_database_url(db_path)
    if pg_url:
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM jobs WHERE source = %s AND NOT (job_id = ANY(%s))",
                    (source, ids),
                )
                deleted = cur.rowcount or 0
            conn.commit()
        return deleted

    placeholders = ",".join("?" for _ in ids)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            f"DELETE FROM jobs WHERE source = ? AND job_id NOT IN ({placeholders})",
            [source, *ids],
        )
        return cur.rowcount


def get_oldest_jobs_for_liveness(
    sources: list[str] | tuple[str, ...],
    limit: int = 40,
    db_path: str | None = None,
) -> list[dict[str, str]]:
    """Return oldest listings from `sources` for dead-link verification."""
    valid = [s for s in sources if s in VALID_SOURCES]
    if not valid or limit <= 0:
        return []

    pg_url = _get_database_url(db_path)
    if pg_url:
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT job_id, url, source FROM jobs "
                    "WHERE source = ANY(%s) "
                    "ORDER BY COALESCE(NULLIF(posted_at, ''), '0000-01-01') ASC "
                    "LIMIT %s",
                    (valid, int(limit)),
                )
                return [
                    {"job_id": r["job_id"], "url": r["url"], "source": r["source"]}
                    for r in cur.fetchall()
                ]

    placeholders = ",".join("?" for _ in valid)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT job_id, url, source FROM jobs "
            f"WHERE source IN ({placeholders}) "
            f"ORDER BY COALESCE(NULLIF(posted_at, ''), '0000-01-01') ASC "
            f"LIMIT ?",
            [*valid, int(limit)],
        ).fetchall()
        return [{"job_id": r["job_id"], "url": r["url"], "source": r["source"]} for r in rows]


def delete_jobs_by_ids(job_ids: list[str], db_path: str | None = None) -> int:
    """Delete specific job rows by job_id. Returns number of deleted rows."""
    ids = [jid for jid in job_ids if jid]
    if not ids:
        return 0

    pg_url = _get_database_url(db_path)
    if pg_url:
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM jobs WHERE job_id = ANY(%s)", (ids,))
                deleted = cur.rowcount or 0
            conn.commit()
        return deleted

    placeholders = ",".join("?" for _ in ids)
    with get_connection(db_path) as conn:
        cur = conn.execute(f"DELETE FROM jobs WHERE job_id IN ({placeholders})", ids)
        return cur.rowcount


def _like_pattern(value: str) -> str:
    """Build a case-insensitive LIKE pattern with wildcards escaped."""
    escaped = value.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def search_jobs(
    q: str | None = None,
    location: str | None = None,
    source: str | None = None,
    eligibility: str | None = None,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Filter jobs by optional keyword, location, source, and eligibility."""
    pg_url = _get_database_url(db_path)
    ph = "%s" if pg_url else "?"

    clauses: list[str] = []
    params: list[Any] = []

    if q:
        pattern = _like_pattern(q)
        clauses.append(
            f"(LOWER(title) LIKE {ph} ESCAPE '\\' "
            f"OR LOWER(company) LIKE {ph} ESCAPE '\\' "
            f"OR LOWER(COALESCE(tags, '')) LIKE {ph} ESCAPE '\\')"
        )
        params.extend([pattern, pattern, pattern])
    if location:
        clauses.append(f"LOWER(COALESCE(location, '')) LIKE {ph} ESCAPE '\\'")
        params.append(_like_pattern(location))
    if source:
        clauses.append(f"LOWER(source) = {ph}")
        params.append(source.lower())
    if eligibility:
        elig = eligibility.lower()
        if elig == "africa_friendly":
            placeholders = ", ".join(ph for _ in AFRICA_FRIENDLY_ELIGIBILITIES)
            clauses.append(f"LOWER(COALESCE(eligibility, '')) IN ({placeholders})")
            params.extend(AFRICA_FRIENDLY_ELIGIBILITIES)
        else:
            clauses.append(f"LOWER(COALESCE(eligibility, '')) = {ph}")
            params.append(elig)

    sql = "SELECT * FROM jobs"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)

    if pg_url:
        sql += (
            " ORDER BY CASE WHEN posted_at IS NULL OR posted_at = '' THEN 1 ELSE 0 END,"
            " posted_at DESC, job_id DESC"
        )
        with _get_pg_connection(pg_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return [dict(row) for row in cur.fetchall()]

    sql += (
        " ORDER BY CASE WHEN posted_at IS NULL OR posted_at = '' THEN 1 ELSE 0 END,"
        " julianday(posted_at) DESC, posted_at DESC, rowid DESC"
    )
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]
