"""Unit and API tests for scam_detector.py and POST /api/check-job."""

from __future__ import annotations

from fastapi.testclient import TestClient

import app as app_module
import scam_detector


def test_legitimate_engineering_job_scores_verified() -> None:
    res = scam_detector.analyze_job(
        title="Senior Backend Engineer",
        company="Paystack",
        summary="Build Python and PostgreSQL APIs, review pull requests, collaborate with engineering teams on AWS.",
        url="https://boards.greenhouse.io/paystack/jobs/12345",
        source="greenhouse",
    )
    assert res["verdict"] == "verified"
    assert res["trust_score"] >= 85
    assert res["ml_probability"] < 0.35
    assert res["flags"] == []
    assert len(res["positives"]) >= 2


def test_obvious_scam_job_scores_suspicious() -> None:
    res = scam_detector.analyze_job(
        title="Urgent Data Entry Clerk — Earn $500 Daily",
        company="Unknown",
        summary=(
            "No experience needed! Pay a small registration fee of 15,000 NGN and send your BVN. "
            "Contact recruiter on WhatsApp or email hr.fastjobs99@gmail.com for instant payout."
        ),
        url="http://bit.ly/fast-cash-job",
    )
    assert res["verdict"] == "suspicious"
    assert res["trust_score"] <= 35
    assert res["ml_probability"] > 0.70
    assert len(res["flags"]) >= 4


def test_ssrf_guard_blocks_localhost_and_private_ips() -> None:
    for blocked in (
        "http://localhost:8000/api/jobs",
        "http://127.0.0.1:8000/",
        "http://192.168.1.1/admin",
        "ftp://example.com/file",
    ):
        ok, err = scam_detector._is_safe_public_url(blocked)
        assert ok is False
        assert err


def test_api_check_job_endpoint() -> None:
    client = TestClient(app_module.app)

    empty = client.post("/api/check-job", json={})
    assert empty.status_code == 422

    scam = client.post(
        "/api/check-job",
        json={
            "text": "Earn $500 daily no experience needed. Pay training fee and chat on WhatsApp hr.jobs@gmail.com"
        },
    )
    assert scam.status_code == 200
    scam_data = scam.json()
    assert scam_data["verdict"] == "suspicious"
    assert scam_data["trust_score"] < 45
    assert len(scam_data["flags"]) >= 2

    legit = client.post(
        "/api/check-job",
        json={
            "text": "Senior Software Engineer (Python, TypeScript, PostgreSQL, Docker, AWS). Competitive salary and equity."
        },
    )
    assert legit.status_code == 200
    assert legit.json()["verdict"] == "verified"


def test_fake_linkedin_lookalike_and_404_flagged(monkeypatch) -> None:
    """Lookalike domains (linkedin-jobs.xyz) and 404/blocked URLs must never score verified."""
    lookalike = scam_detector.analyze_job(
        title="Remote Assistant",
        company="LinkedIn Careers",
        url="https://linkedin-jobs-portal.xyz/apply/999",
    )
    assert lookalike["verdict"] == "suspicious"
    assert any("impersonation" in f.lower() for f in lookalike["flags"])

    monkeypatch.setattr(
        scam_detector,
        "fetch_url_content",
        lambda url: (None, None, "This link returned HTTP 404 (page not found / deleted).", "not_found"),
    )
    dead_link = scam_detector.analyze_submission(url="https://www.linkedin.com/jobs/view/fake-999999999")
    assert dead_link["verdict"] == "suspicious"
    assert dead_link["trust_score"] <= 35

    monkeypatch.setattr(
        scam_detector,
        "fetch_url_content",
        lambda url: (None, None, "This site blocked automated reading (HTTP 999).", "blocked"),
    )
    blocked_link = scam_detector.analyze_submission(url="https://www.linkedin.com/jobs/view/12345")
    assert blocked_link["verdict"] == "caution"
    assert blocked_link["trust_score"] <= 58
