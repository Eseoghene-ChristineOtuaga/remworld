"""Unit tests for database.py."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import database as db


def _job(source: str = "remoteok", raw_id: str = "1", **overrides: str) -> dict:
    job = {
        "job_id": db.make_job_id(source, raw_id),
        "title": "Junior Python Developer",
        "company": "Paystack",
        "location": "Lagos, Nigeria",
        "tags": "python,backend",
        "source": source,
        "url": f"https://example.com/{source}/{raw_id}",
    }
    job.update(overrides)
    return job


@pytest.fixture()
def db_path(tmp_path: Path) -> str:
    path = str(tmp_path / "test_jobs.db")
    db.init_db(path)
    return path


def test_init_db_creates_locked_schema(db_path: str) -> None:
    with sqlite3.connect(db_path) as conn:
        cols = {row[1]: row for row in conn.execute("PRAGMA table_info(jobs)")}
    assert list(cols) == [
        "job_id", "title", "company", "location", "tags", "source", "url",
        "posted_at", "eligibility", "salary", "summary", "trust_score",
        "trust_verdict", "posted_to_tg",
    ]
    assert cols["job_id"][5] == 1  # primary key
    assert cols["title"][3] == 1 and cols["company"][3] == 1  # NOT NULL
    assert cols["source"][3] == 1 and cols["url"][3] == 1
    assert cols["posted_to_tg"][4] == "0"  # DEFAULT 0


def test_init_db_is_idempotent(db_path: str) -> None:
    db.init_db(db_path)  # second call must not raise


def test_init_db_migrates_legacy_table_without_posted_at(tmp_path: Path) -> None:
    legacy_path = str(tmp_path / "legacy.db")
    with sqlite3.connect(legacy_path) as conn:
        conn.execute(
            "CREATE TABLE jobs (job_id TEXT PRIMARY KEY, title TEXT NOT NULL, "
            "company TEXT NOT NULL, location TEXT, tags TEXT, source TEXT NOT NULL, "
            "url TEXT NOT NULL, posted_to_tg INTEGER DEFAULT 0)"
        )
    db.init_db(legacy_path)
    with sqlite3.connect(legacy_path) as conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(jobs)")]
    assert {"posted_at", "eligibility", "salary", "summary"}.issubset(set(cols))


def test_make_job_id_prefixes_source() -> None:
    assert db.make_job_id("remoteok", 10492) == "remoteok_10492"
    assert db.make_job_id("myjobmag", "abc12") == "myjobmag_abc12"


def test_insert_jobs_returns_new_row_count(db_path: str) -> None:
    jobs = [_job("remoteok", "1"), _job("jobicy", "1")]
    assert db.insert_jobs(jobs, db_path) == 2


def test_insert_jobs_is_idempotent(db_path: str) -> None:
    jobs = [_job("remoteok", "1"), _job("greenhouse", "99")]
    db.insert_jobs(jobs, db_path)
    assert db.insert_jobs(jobs, db_path) == 0
    assert len(db.search_jobs(db_path=db_path)) == 2


def test_same_raw_id_across_sources_does_not_collide(db_path: str) -> None:
    jobs = [_job(src, "42") for src in db.VALID_SOURCES]
    assert db.insert_jobs(jobs, db_path) == len(db.VALID_SOURCES)


def test_insert_empty_list_returns_zero(db_path: str) -> None:
    assert db.insert_jobs([], db_path) == 0


def test_insert_rejects_invalid_source(db_path: str) -> None:
    with pytest.raises(ValueError):
        db.insert_jobs([_job(source="linkedin")], db_path)


def test_insert_rejects_unprefixed_job_id(db_path: str) -> None:
    with pytest.raises(ValueError):
        db.insert_jobs([_job(job_id="12345")], db_path)


def test_insert_rejects_missing_required_field(db_path: str) -> None:
    with pytest.raises(ValueError):
        db.insert_jobs([_job(title="")], db_path)


def test_new_jobs_default_to_unposted(db_path: str) -> None:
    db.insert_jobs([_job()], db_path)
    assert db.search_jobs(db_path=db_path)[0]["posted_to_tg"] == 0


def test_get_unposted_jobs_respects_limit(db_path: str) -> None:
    db.insert_jobs([_job("remoteok", str(i)) for i in range(15)], db_path)
    assert len(db.get_unposted_jobs(db_path=db_path)) == 10
    assert len(db.get_unposted_jobs(limit=3, db_path=db_path)) == 3


def test_mark_posted_excludes_from_unposted(db_path: str) -> None:
    db.insert_jobs([_job("remoteok", "1"), _job("remoteok", "2")], db_path)
    db.mark_posted("remoteok_1", db_path)
    unposted = db.get_unposted_jobs(db_path=db_path)
    assert [j["job_id"] for j in unposted] == ["remoteok_2"]


@pytest.fixture()
def seeded(db_path: str) -> str:
    db.insert_jobs(
        [
            _job("remoteok", "1", title="Senior Go Engineer", company="Stripe",
                 location="Remote", tags="go,cloud"),
            _job("myjobmag", "a1", title="Graduate Data Analyst", company="Moniepoint",
                 location="Lagos, Nigeria", tags="sql,excel"),
            _job("greenhouse", "7", title="Frontend Developer", company="Cloudflare",
                 location="London, UK", tags="react,python"),
        ],
        db_path,
    )
    return db_path


def test_search_no_filters_returns_all(seeded: str) -> None:
    assert len(db.search_jobs(db_path=seeded)) == 3


def test_search_q_matches_title_case_insensitive(seeded: str) -> None:
    results = db.search_jobs(q="DATA analyst", db_path=seeded)
    assert [j["job_id"] for j in results] == ["myjobmag_a1"]


def test_search_q_matches_company(seeded: str) -> None:
    results = db.search_jobs(q="stripe", db_path=seeded)
    assert [j["job_id"] for j in results] == ["remoteok_1"]


def test_search_q_matches_tags(seeded: str) -> None:
    results = db.search_jobs(q="python", db_path=seeded)
    assert [j["job_id"] for j in results] == ["greenhouse_7"]


def test_search_location_substring(seeded: str) -> None:
    results = db.search_jobs(location="nigeria", db_path=seeded)
    assert [j["job_id"] for j in results] == ["myjobmag_a1"]


def test_search_source_exact_case_insensitive(seeded: str) -> None:
    results = db.search_jobs(source="GreenHouse", db_path=seeded)
    assert [j["job_id"] for j in results] == ["greenhouse_7"]
    assert db.search_jobs(source="green", db_path=seeded) == []


def test_search_combined_filters(seeded: str) -> None:
    assert len(db.search_jobs(q="developer", location="london", db_path=seeded)) == 1
    assert db.search_jobs(q="developer", location="lagos", db_path=seeded) == []


def test_search_wildcards_are_literal(seeded: str) -> None:
    assert db.search_jobs(q="%", db_path=seeded) == []
    assert db.search_jobs(q="_", db_path=seeded) == []


def test_search_is_injection_safe(seeded: str) -> None:
    assert db.search_jobs(q="' OR 1=1 --", db_path=seeded) == []
    assert len(db.search_jobs(db_path=seeded)) == 3


def test_search_orders_most_recent_posted_at_first(db_path: str) -> None:
    db.insert_jobs(
        [
            _job("remoteok", "old", posted_at="2026-12-01T10:00:00+00:00"),
            _job("remoteok", "none"),
            _job("remoteok", "newest", posted_at="2026-12-21T08:00:00+00:00"),
            _job("myjobmag", "mid", posted_at="2026-12-15"),
        ],
        db_path,
    )
    ids = [j["job_id"] for j in db.search_jobs(db_path=db_path)]
    assert ids == ["remoteok_newest", "myjobmag_mid", "remoteok_old", "remoteok_none"]


def test_search_filters_by_eligibility(db_path: str) -> None:
    db.insert_jobs(
        [
            _job("myjobmag", "1", eligibility="africa_local"),
            _job("remoteok", "2", eligibility="worldwide"),
            _job("greenhouse", "3", eligibility="emea"),
            _job("greenhouse", "4", eligibility="restricted"),
        ],
        db_path,
    )
    friendly = {j["job_id"] for j in db.search_jobs(eligibility="africa_friendly", db_path=db_path)}
    assert friendly == {"myjobmag_1", "remoteok_2", "greenhouse_3"}
    local_only = [j["job_id"] for j in db.search_jobs(eligibility="africa_local", db_path=db_path)]
    assert local_only == ["myjobmag_1"]


def test_prune_expired_jobs_removes_old_and_keeps_recent_or_undated(db_path: str) -> None:
    db.insert_jobs(
        [
            _job("remoteok", "stale", posted_at="2020-01-01T00:00:00+00:00"),
            _job("remotive", "fresh", posted_at="2099-01-01T00:00:00+00:00"),
            _job("brightermonday", "undated"),
        ],
        db_path,
    )
    removed = db.prune_expired_jobs(max_age_days=45, db_path=db_path)
    assert removed == 1
    remaining = {j["job_id"] for j in db.search_jobs(db_path=db_path)}
    assert remaining == {"remotive_fresh", "brightermonday_undated"}
