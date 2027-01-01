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


def test_trained_emscad_model_artifact_loaded_with_strong_metrics() -> None:
    """Verify real EMSCAD-trained weights load cleanly and meet quality thresholds."""
    info = scam_detector.get_model_info()
    assert scam_detector._MODEL.loaded is True
    assert info["model_type"] == "tfidf_logistic_regression"
    assert info["vocab_size"] >= 3000
    assert info["dataset"]["emscad_total"] == 17880
    metrics = info["metrics_heldout_emscad"]
    assert metrics["roc_auc"] >= 0.95
    assert metrics["precision"] >= 0.85
    assert metrics["f1"] >= 0.80


def test_modern_scams_and_diverse_legit_roles() -> None:
    """Verify trained model separates modern crypto/advance-fee scams from diverse real roles."""
    crypto_scam = scam_detector.analyze_job(
        title="Remote App Rating Task Worker",
        company="VIP Crypto Tasks",
        summary=(
            "Earn 300 USD daily rating apps! Deposit a small amount of USDT to unlock "
            "instant payout commission via our Telegram channel. No experience needed."
        ),
        url="https://t.me/vip_tasks_payout",
    )
    assert crypto_scam["verdict"] == "suspicious"
    assert crypto_scam["ml_probability"] >= 0.50

    legit_design = scam_detector.analyze_job(
        title="Senior Product Designer",
        company="Figma",
        summary=(
            "Partner with product managers and engineers to design workflows, maintain "
            "our design system, run usability tests, and ship accessible web experiences."
        ),
        url="https://boards.greenhouse.io/figma/jobs/554433",
        source="greenhouse",
    )
    assert legit_design["verdict"] == "verified"
    assert legit_design["ml_probability"] < 0.30


def test_real_world_subdomain_phishing_flagged() -> None:
    """Subdomain brand impersonation on .eu.cc + account restriction phishing must score suspicious."""
    res = scam_detector.analyze_job(
        title="UBA Account Alert",
        company="UBA",
        summary=(
            "UBA: We detected an unusual transaction on your account. "
            "Please verify your identity to avoid having your account restricted."
        ),
        url="https://uba.grouphelp.eu.cc/nigeria/",
    )
    assert res["verdict"] == "suspicious"
    assert res["trust_score"] <= 20
    assert any("impersonation" in f.lower() for f in res["flags"])
    assert any(".eu.cc" in f.lower() or "high-risk" in f.lower() for f in res["flags"])


