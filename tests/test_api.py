"""API endpoint tests for app.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
import database


def _job(source: str, raw_id: str, **overrides: str) -> dict:
    job = {
        "job_id": database.make_job_id(source, raw_id),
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
def client(tmp_path: Path):
    db_path = str(tmp_path / "api_test.db")
    database.init_db(db_path)
    database.insert_jobs(
        [
            _job(
                "remoteok",
                "101",
                title="Senior Cloud Engineer",
                company="Stripe",
                location="Remote",
                tags="go,cloud,aws",
                eligibility="worldwide",
            ),
            _job(
                "myjobmag",
                "ng-1",
                title="Graduate Data Analyst",
                company="Moniepoint",
                location="Lagos, Nigeria",
                tags="sql,excel,data",
                eligibility="africa_local",
            ),
            _job(
                "greenhouse",
                "55",
                title="Frontend Developer",
                company="Cloudflare",
                location="London, UK",
                tags="typescript,python",
                eligibility="restricted",
            ),
            _job(
                "opentrain",
                "ai-7",
                title="AI Data Trainer",
                company="OpenTrain AI",
                location="US, CA",
                tags="ai,entry-level",
                eligibility="restricted",
            ),
        ],
        db_path,
    )
    app_module.app.state.db_path = db_path
    with TestClient(app_module.app) as test_client:
        yield test_client
    app_module.app.state.db_path = None


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_index_serves_html(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "/api/jobs" in res.text
    assert "filter-q" in res.text
    assert "filter-location" in res.text
    assert "filter-source" in res.text


def test_swagger_docs_available(client: TestClient) -> None:
    res = client.get("/docs")
    assert res.status_code == 200


def test_list_jobs_no_filters_matches_locked_contract(client: TestClient) -> None:
    res = client.get("/api/jobs")
    assert res.status_code == 200
    payload = res.json()
    assert set(payload.keys()) == {"count", "sources", "jobs"}
    assert payload["count"] == 4
    assert payload["sources"] == list(database.VALID_SOURCES)
    assert len(payload["jobs"]) == 4


def test_list_jobs_filter_q_title_company_tags(client: TestClient) -> None:
    by_title = client.get("/api/jobs", params={"q": "data analyst"}).json()
    assert [j["job_id"] for j in by_title["jobs"]] == ["myjobmag_ng-1"]

    by_company = client.get("/api/jobs", params={"q": "STRIPE"}).json()
    assert [j["job_id"] for j in by_company["jobs"]] == ["remoteok_101"]

    by_tags = client.get("/api/jobs", params={"q": "python"}).json()
    assert [j["job_id"] for j in by_tags["jobs"]] == ["greenhouse_55"]


def test_list_jobs_filter_location(client: TestClient) -> None:
    res = client.get("/api/jobs", params={"location": "nigeria"}).json()
    assert res["count"] == 1
    assert [j["job_id"] for j in res["jobs"]] == ["myjobmag_ng-1"]


def test_list_jobs_filter_source_exact_case_insensitive(client: TestClient) -> None:
    res = client.get("/api/jobs", params={"source": "GreenHouse"}).json()
    assert res["count"] == 1
    assert [j["job_id"] for j in res["jobs"]] == ["greenhouse_55"]

    partial = client.get("/api/jobs", params={"source": "green"}).json()
    assert partial["count"] == 0
    assert partial["jobs"] == []


def test_list_jobs_combined_filters(client: TestClient) -> None:
    match = client.get(
        "/api/jobs", params={"q": "developer", "location": "london", "source": "greenhouse"}
    ).json()
    assert match["count"] == 1

    mismatch = client.get(
        "/api/jobs", params={"q": "developer", "location": "lagos", "source": "greenhouse"}
    ).json()
    assert mismatch["count"] == 0
    assert mismatch["sources"] == list(database.VALID_SOURCES)


def test_list_jobs_blank_params_treated_as_unfiltered(client: TestClient) -> None:
    res = client.get("/api/jobs", params={"q": "   ", "location": "", "source": " "}).json()
    assert res["count"] == 4


def test_list_jobs_filter_eligibility_africa_friendly(client: TestClient) -> None:
    res = client.get("/api/jobs", params={"eligibility": "africa_friendly"}).json()
    assert res["count"] == 2
    assert {j["job_id"] for j in res["jobs"]} == {"remoteok_101", "myjobmag_ng-1"}
