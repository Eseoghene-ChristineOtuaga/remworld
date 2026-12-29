"""Unit tests for scraper.py. No real network calls are made."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import requests

import database
import scraper


# ------------------------------------------------------------------ fixtures

REMOTEOK_PAYLOAD = [
    {"legal": "API terms notice"},
    {"id": "1139326", "position": "Junior Python Developer", "company": "Acme",
     "location": "", "tags": ["python", "backend"], "url": "https://remoteok.com/1139326"},
    {"id": "1139327", "position": "Account Executive", "company": "Sales Co",
     "location": "US Only", "tags": ["sales"], "url": "https://remoteok.com/1139327"},
    {"id": "1139328", "position": "", "company": "NoTitle", "url": "https://x"},
]

JOBICY_PAYLOAD = {"jobs": [
    {"id": 163582, "url": "https://jobicy.com/jobs/163582", "jobTitle": "Cloud Engineer",
     "companyName": "Canonical", "jobIndustry": ["Software Engineering"],
     "jobLevel": "Senior", "jobGeo": "LATAM, Canada"},
]}

OPENTRAIN_PAYLOAD = {"jobs": [
    {"id": "1739x63", "title": "Audio Transcriptionist", "companyName": "OpenTrain AI",
     "category": "audio-speech", "experienceLevel": "Entry level", "skills": [],
     "countries": ["US", "CA"], "url": "https://www.opentrain.ai/jobs/audio--1739x63/"},
]}

GREENHOUSE_PAYLOAD = {"jobs": [
    {"id": 8138044, "title": "Backend Engineer", "company_name": "Stripe",
     "location": {"name": "San Francisco, CA"},
     "departments": [{"name": "Engineering"}],
     "content": "&lt;p&gt;Build scalable payment APIs.&lt;/p&gt;",
     "absolute_url": "https://stripe.com/jobs/search?gh_jid=8138044"},
    {"id": 8138045, "title": "Account Executive", "company_name": "Stripe",
     "location": {"name": "Dublin"}, "absolute_url": "https://stripe.com/jobs/x"},
]}

MYJOBMAG_HTML = """
<ul>
 <li class="job-list-li job-featured"><ul>
  <li class="job-info"><ul>
   <li class="mag-b"><h2><a href="/job/senior-devops-engineer-troven-solution-services-ltd">
     Senior DevOps Engineer at Troven Solution Services Ltd</a></h2></li>
   <li class="job-item"><ul><li id="job-date">09 December
     <span><a href="/jobs-location/lagos">Lagos</a></span></li></ul></li>
  </ul></li>
 </ul></li>
 <li class="job-list-li"><ul>
  <li class="job-info"><ul>
   <li class="mag-b"><h2><a href="/job/head-of-it-at-scale-resort-consult">
     Head of IT at Scale at Resort Consult</a></h2></li>
  </ul></li>
 </ul></li>
 <li class="job-list-li"><p>malformed card without a heading</p></li>
</ul>
"""


@pytest.fixture()
def db_path(tmp_path: Path) -> str:
    path = str(tmp_path / "scraper_test.db")
    database.init_db(path)
    return path


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    calls: list[float] = []
    monkeypatch.setattr(scraper.time, "sleep", calls.append)
    return calls


class FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> Any:
        if self._payload is None:
            raise requests.JSONDecodeError("bad", "doc", 0)
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


# ------------------------------------------------------------------ HTTP layer

def test_http_get_uses_timeout_and_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        seen.update(kwargs)
        return FakeResponse(payload={})

    monkeypatch.setattr(scraper.requests, "get", fake_get)
    scraper.http_get("https://example.com")
    assert seen["timeout"] == 15
    assert "User-Agent" in seen["headers"]


def test_http_get_returns_none_on_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: Any, **__: Any) -> None:
        raise requests.Timeout("timed out")

    monkeypatch.setattr(scraper.requests, "get", boom)
    assert scraper.http_get("https://example.com") is None
    assert scraper.http_get_json("https://example.com") is None


def test_http_get_returns_none_on_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scraper.requests, "get", lambda *a, **k: FakeResponse(404))
    assert scraper.http_get("https://example.com") is None


def test_http_get_json_returns_none_on_bad_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scraper.requests, "get", lambda *a, **k: FakeResponse(200, None))
    assert scraper.http_get_json("https://example.com") is None


# ------------------------------------------------------------------ normalize

def test_make_job_prefixes_id_and_joins_tags() -> None:
    job = scraper.make_job("jobicy", 7, " Dev ", "Co", "", ["a", " b ", None], "https://u")
    assert job is not None
    assert job["job_id"] == "jobicy_7"
    assert job["title"] == "Dev"
    assert job["company"] == "Co"
    assert job["location"] is None
    assert job["tags"] == "a,b"
    assert job["source"] == "jobicy"
    assert job["url"] == "https://u"
    assert job["posted_at"] is None
    assert job["eligibility"] == "worldwide"
    assert job["salary"] is None
    assert job["summary"] is None
    assert isinstance(job["trust_score"], int) and 0 <= job["trust_score"] <= 100
    assert job["trust_verdict"] in ("verified", "caution", "suspicious")


@pytest.mark.parametrize("location,source,title,expected", [
    ("Lagos, Nigeria", "greenhouse", "Backend Engineer", "africa_local"),
    ("Nairobi, Kenya", "remoteok", "Python Dev", "africa_local"),
    ("Anywhere", "myjobmag", "IT Lead", "africa_local"),
    ("Nairobi", "brightermonday", "Data Engineer", "africa_local"),
    ("Worldwide", "remoteok", "Engineer", "worldwide"),
    ("Remote", "remoteok", "Engineer", "worldwide"),
    ("EMEA Remote", "greenhouse", "Engineer", "emea"),
    ("Remote", "greenhouse", "Manager, Support Engineering (EMEA)", "emea"),
    ("Remote, United Kingdom", "greenhouse", "Manager, Support Engineering (EMEA)", "restricted"),
    ("Remote, Portugal", "greenhouse", "Backend Engineer", "restricted"),
    ("US Only", "remoteok", "Engineer", "restricted"),
    ("San Francisco, CA", "greenhouse", "Engineer", "restricted"),
])
def test_classify_eligibility(location: str, source: str, title: str, expected: str) -> None:
    assert scraper.classify_eligibility(location, source, title) == expected


@pytest.mark.parametrize("field", ["raw_id", "title", "company", "url"])
def test_make_job_rejects_missing_required(field: str) -> None:
    args = {"raw_id": 1, "title": "T", "company": "C", "url": "https://u"}
    args[field] = ""
    assert scraper.make_job("remoteok", location=None, tags=None, **args) is None


# ------------------------------------------------------------------ adapters

def _patch_json(monkeypatch: pytest.MonkeyPatch, payload: Any) -> None:
    monkeypatch.setattr(scraper, "http_get_json", lambda *a, **k: payload)


def test_fetch_remoteok_skips_legal_notice_and_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_json(monkeypatch, REMOTEOK_PAYLOAD)
    jobs = scraper.fetch_remoteok()
    assert [j["job_id"] for j in jobs] == ["remoteok_1139326", "remoteok_1139327"]
    assert jobs[0]["location"] == "Remote"
    assert jobs[0]["tags"] == "python,backend"


def test_fetch_jobicy(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_json(monkeypatch, JOBICY_PAYLOAD)
    [job] = scraper.fetch_jobicy()
    assert job["job_id"] == "jobicy_163582"
    assert job["company"] == "Canonical"
    assert job["tags"] == "Software Engineering,Senior"


def test_fetch_opentrain(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_json(monkeypatch, OPENTRAIN_PAYLOAD)
    [job] = scraper.fetch_opentrain()
    assert job["job_id"] == "opentrain_1739x63"
    assert job["location"] == "US, CA"
    assert job["tags"] == "audio-speech,Entry level"


def test_fetch_greenhouse_company(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_json(monkeypatch, GREENHOUSE_PAYLOAD)
    jobs = scraper.fetch_greenhouse_company("stripe")
    assert jobs[0]["job_id"] == "greenhouse_8138044"
    assert jobs[0]["location"] == "San Francisco, CA"
    assert jobs[0]["tags"] == "Engineering"
    assert jobs[0]["summary"] == "Build scalable payment APIs."
    assert jobs[0]["url"].endswith("gh_jid=8138044")


def test_greenhouse_companies_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GREENHOUSE_COMPANIES", raising=False)
    assert scraper.greenhouse_companies() == scraper.DEFAULT_GREENHOUSE_COMPANIES
    monkeypatch.setenv("GREENHOUSE_COMPANIES", " Stripe, ,gitlab ")
    assert scraper.greenhouse_companies() == ["stripe", "gitlab"]


def test_fetch_greenhouse_isolates_bad_company(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GREENHOUSE_COMPANIES", "broken,stripe")

    def fake(company: str) -> list[dict[str, Any]]:
        if company == "broken":
            raise KeyError("unexpected payload")
        return [{"job_id": "greenhouse_1"}]

    monkeypatch.setattr(scraper, "fetch_greenhouse_company", fake)
    assert scraper.fetch_greenhouse() == [{"job_id": "greenhouse_1"}]


def test_adapters_return_empty_on_failed_request(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_json(monkeypatch, None)
    monkeypatch.setattr(scraper, "http_get", lambda *a, **k: None)
    for fetch in scraper.ADAPTERS.values():
        assert fetch() == []


def test_parse_myjobmag() -> None:
    jobs = scraper.parse_myjobmag(MYJOBMAG_HTML)
    assert len(jobs) == 2
    first, second = jobs
    assert first["job_id"] == "myjobmag_senior-devops-engineer-troven-solution-services-ltd"
    assert first["title"] == "Senior DevOps Engineer"
    assert first["company"] == "Troven Solution Services Ltd"
    assert first["location"] == "Lagos, Nigeria"
    assert first["url"].startswith("https://www.myjobmag.com/job/")
    assert first["posted_at"] is not None and first["posted_at"].endswith("-12-09")
    # splits on the LAST " at "
    assert second["title"] == "Head of IT at Scale"
    assert second["company"] == "Resort Consult"
    assert second["location"] == "Nigeria"


def test_fetch_myjobmag_uses_html(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scraper, "http_get", lambda *a, **k: FakeResponse(text=MYJOBMAG_HTML))
    assert len(scraper.fetch_myjobmag()) == 2


def test_parse_jobberman() -> None:
    html = """
    <article data-cy="listing-cards-components">
      <span role="img" aria-label="Paystack Ltd">P</span>
      <a data-cy="listing-title-link" href="https://www.jobberman.com/listings/backend-dev-abc1">Backend Developer</a>
      <span>Posted 2 days ago</span>
      <span>Lagos</span>
      <span>NGN 400,000 - 600,000</span>
      <p>- We are looking for an experienced backend developer to build APIs and distributed services for African merchants.</p>
    </article>
    """
    [job] = scraper.parse_jobberman(html, "Nigeria")
    assert job["job_id"] == "jobberman_backend-dev-abc1"
    assert job["company"] == "Paystack Ltd"
    assert job["eligibility"] == "africa_local"
    assert job["salary"] == "NGN 400,000 - 600,000"
    assert job["posted_at"] is not None
    assert "Lagos" in job["location"]


def test_parse_brightermonday_uses_own_source() -> None:
    html = """
    <article data-cy="listing-cards-components">
      <span role="img" aria-label="Safaricom">S</span>
      <a data-cy="listing-title-link" href="https://www.brightermonday.co.ke/listings/data-eng-ke1">Data Engineer</a>
      <span>Posted 1 day ago</span>
      <span>Nairobi</span>
    </article>
    """
    [job] = scraper.parse_jobberman(html, "Kenya", source="brightermonday")
    assert job["job_id"] == "brightermonday_data-eng-ke1"
    assert job["source"] == "brightermonday"
    assert job["eligibility"] == "africa_local"


def test_fetch_remotive(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"jobs": [
        {"id": 209911, "title": "Senior Python Engineer", "company_name": "Acme Remote",
         "candidate_required_location": "Worldwide", "tags": ["python", "django"],
         "category": "Software Development", "url": "https://remotive.com/remote-jobs/209911",
         "publication_date": "2026-12-20T12:00:00", "salary": "$90k - $120k",
         "description": "<p>Build distributed Python APIs.</p>"},
    ]}
    _patch_json(monkeypatch, payload)
    [job] = scraper.fetch_remotive()
    assert job["job_id"] == "remotive_209911"
    assert job["source"] == "remotive"
    assert job["eligibility"] == "worldwide"
    assert job["salary"] == "$90k - $120k"
    assert job["summary"] == "Build distributed Python APIs."


def test_deduplicate_batch_keeps_richest_record() -> None:
    thin = scraper.make_job("remoteok", "1", "Backend Engineer", "Acme Corp", "Remote", "python", "https://a")
    rich = scraper.make_job(
        "remotive", "2", "Backend Engineer!", "Acme Corp", "Remote", "python", "https://b",
        posted_at="2026-12-20T10:00:00Z", salary="$100k", summary="Full detailed role description.",
    )
    deduped = scraper.deduplicate_batch([thin, rich])
    assert len(deduped) == 1
    assert deduped[0]["job_id"] == "remotive_2"


def test_parse_globaljoblist() -> None:
    html = """
    <div class="listing-card-table">
      <div class="listing-table-cell" data-label="Title">
        <a class="opportunity-title-link" href="https://globaljoblist.com/opportunities/1550/data-engineer">Data Engineer</a>
        <a class="listing-table-organization">One Acre Fund</a>
      </div>
      <div class="listing-table-cell" data-label="Board"><a>Jobs</a></div>
      <div class="listing-table-cell" data-label="Location"><a>Kenya, Nigeria, Rwanda</a></div>
    </div>
    """
    [job] = scraper.parse_globaljoblist(html)
    assert job["job_id"] == "globaljoblist_1550"
    assert job["company"] == "One Acre Fund"
    assert job["eligibility"] == "africa_local"


def test_parse_hotnigerianjobs() -> None:
    html = """
    <div class="mycase">
      <div class="jobheader"><h1>
        <a href="https://www.hotnigerianjobs.com/hotjobs/1011024/software-engineer.html">
          Software Engineer at Acme Tech Nigeria
        </a>
      </h1></div>
      <span class="semibio">Posted on Tue 22nd Dec, 2026 -</span>
      <div class="mycase4">Acme Tech is hiring a backend engineer in Lagos State. Apply Now</div>
    </div>
    """
    [job] = scraper.parse_hotnigerianjobs(html)
    assert job["job_id"] == "hotnigerianjobs_1011024"
    assert job["title"] == "Software Engineer"
    assert job["company"] == "Acme Tech Nigeria"
    assert job["posted_at"] == "2026-12-22"
    assert job["location"] == "Lagos, Nigeria"
    assert job["eligibility"] == "africa_local"


def test_fetch_greenhouse_company_remote_only_filters_onsite(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"jobs": [
        {"id": 1, "title": "Staff Backend Engineer", "company_name": "Dropbox",
         "location": {"name": "Remote - Global"}, "departments": [{"name": "Engineering"}],
         "absolute_url": "https://boards.greenhouse.io/dropbox/jobs/1"},
        {"id": 2, "title": "Office Manager", "company_name": "Dropbox",
         "location": {"name": "San Francisco, CA"}, "departments": [{"name": "Workplace"}],
         "absolute_url": "https://boards.greenhouse.io/dropbox/jobs/2"},
    ]}
    _patch_json(monkeypatch, payload)
    jobs = scraper.fetch_greenhouse_company("dropbox", remote_only=True)
    assert [j["job_id"] for j in jobs] == ["greenhouse_1"]
    assert jobs[0]["eligibility"] == "worldwide"


def test_fetch_ashby_company_remote_only(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"jobs": [
        {"id": "ash-1", "title": "Full Stack Engineer", "department": "Engineering",
         "team": "Core", "location": "Remote", "isRemote": True, "workplaceType": "Remote",
         "publishedAt": "2026-12-25T10:00:00Z", "jobUrl": "https://jobs.ashbyhq.com/supabase/ash-1",
         "descriptionPlain": "Build open source Postgres developer tools."},
        {"id": "ash-2", "title": "Onsite Recruiter", "department": "People",
         "location": "New York, NY", "isRemote": False, "workplaceType": "OnSite",
         "jobUrl": "https://jobs.ashbyhq.com/supabase/ash-2"},
    ]}
    _patch_json(monkeypatch, payload)
    jobs = scraper.fetch_ashby_company("supabase", remote_only=True)
    assert [j["job_id"] for j in jobs] == ["ashby_supabase_ash-1"]
    assert jobs[0]["source"] == "ashby"
    assert jobs[0]["company"] == "Supabase"
    assert jobs[0]["trust_score"] >= 85


def test_parse_weworkremotely_rss() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><item>
      <title>Acme Labs: Senior Python Engineer</title>
      <link>https://weworkremotely.com/remote-jobs/acme-python</link>
      <guid>https://weworkremotely.com/remote-jobs/acme-python</guid>
      <region>Anywhere in the World</region>
      <category>Full-Stack Programming</category>
      <skills>Python, FastAPI, Postgres</skills>
      <pubDate>Fri, 25 Dec 2026 12:00:00 +0000</pubDate>
      <description>&lt;p&gt;Build distributed systems remotely.&lt;/p&gt;</description>
    </item></channel></rss>
    """
    [job] = scraper.parse_weworkremotely_rss(xml)
    assert job["source"] == "weworkremotely"
    assert job["company"] == "Acme Labs"
    assert job["title"] == "Senior Python Engineer"
    assert job["eligibility"] == "worldwide"
    assert "Python" in (job["tags"] or "")


def test_fetch_himalayas(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"jobs": [{
        "guid": "https://himalayas.app/companies/acme/jobs/backend-dev",
        "title": "Backend Developer",
        "companyName": "Acme Cloud",
        "locationRestrictions": [],
        "categories": ["software-engineering", "python"],
        "minSalary": 90000,
        "maxSalary": 120000,
        "currency": "USD",
        "applicationLink": "https://himalayas.app/companies/acme/jobs/backend-dev",
        "pubDate": 1798156800,
        "excerpt": "Build resilient cloud APIs.",
    }]}
    _patch_json(monkeypatch, payload)
    [job] = scraper.fetch_himalayas()
    assert job["source"] == "himalayas"
    assert job["location"] == "Worldwide"
    assert job["salary"] == "$90k - $120k"
    assert job["eligibility"] == "worldwide"
    assert job["posted_at"] == "2026-12-25T00:00:00+00:00"


def test_fetch_workingnomads(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = [{
        "url": "https://www.workingnomads.com/jobs/python-dev-123",
        "title": "Python Data Engineer",
        "company_name": "NomadCo",
        "location": "Anywhere",
        "tags": "python,sql,etl",
        "category_name": "Development",
        "pub_date": "2026-12-26T08:00:00Z",
        "description": "<p>Build data pipelines.</p>",
    }]
    _patch_json(monkeypatch, payload)
    [job] = scraper.fetch_workingnomads()
    assert job["source"] == "workingnomads"
    assert job["company"] == "NomadCo"
    assert "python" in (job["tags"] or "")


def test_parse_jobspresso_rss() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/"><channel><item>
      <title>Frontend Engineer</title>
      <link>https://jobspresso.co/job/frontend-engineer/</link>
      <dc:creator><![CDATA[Pelago<br>&#9906; Worldwide]]></dc:creator>
      <pubDate>Thu, 24 Dec 2026 09:00:00 +0000</pubDate>
      <description><![CDATA[<p>Build accessible web apps.</p>]]></description>
    </item></channel></rss>
    """
    [job] = scraper.parse_jobspresso_rss(xml)
    assert job["source"] == "jobspresso"
    assert job["company"] == "Pelago"
    assert job["location"] == "Worldwide"


def test_fetch_landingjobs_filters_non_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = [
        {"id": 901, "title": "DevOps Engineer", "remote": True,
         "url": "https://landing.jobs/at/acme-tech/devops-engineer",
         "tags": ["aws", "terraform"], "published_at": "2026-12-25T10:00:00Z",
         "gross_salary_low": 60000, "gross_salary_high": 80000, "currency_code": "EUR",
         "role_description": "Manage cloud infrastructure."},
        {"id": 902, "title": "Onsite Engineer", "remote": False,
         "url": "https://landing.jobs/at/acme-tech/onsite-engineer"},
    ]
    _patch_json(monkeypatch, payload)
    jobs = scraper.fetch_landingjobs()
    assert [j["job_id"] for j in jobs] == ["landingjobs_901"]
    assert jobs[0]["company"] == "Acme Tech"
    assert jobs[0]["salary"] == "€60k - €80k"


def test_parse_nodesk_rss() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><item>
      <title>Senior Security Engineer at Buffer</title>
      <link>https://nodesk.co/remote-jobs/buffer-security/</link>
      <pubDate>Fri, 25 Dec 2026 15:00:00 +0000</pubDate>
      <description>Protect cloud infrastructure.</description>
    </item></channel></rss>
    """
    [job] = scraper.parse_nodesk_rss(xml)
    assert job["source"] == "nodesk"
    assert job["title"] == "Senior Security Engineer"
    assert job["company"] == "Buffer"


def test_fetch_workable(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"jobs": [{
        "id": "wk-101",
        "title": "Senior Backend Engineer",
        "company": {"title": "Xenon7"},
        "employmentType": "Full-time",
        "department": "Engineering",
        "locations": ["TELECOMMUTE", "London, United Kingdom"],
        "created": "2026-12-28T10:00:00Z",
        "url": "https://jobs.workable.com/view/abc/remote-backend-engineer",
        "description": "<p>Build distributed APIs in Python.</p>",
    }]}
    _patch_json(monkeypatch, payload)
    jobs = scraper.fetch_workable()
    assert len(jobs) == 1  # deduplicated across WORKABLE_QUERIES
    assert jobs[0]["job_id"] == "workable_wk-101"
    assert jobs[0]["company"] == "Xenon7"
    assert jobs[0]["location"] == "Remote (London, United Kingdom)"
    assert jobs[0]["trust_score"] >= 85


def test_fetch_lever_company_remote_only(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = [
        {
            "id": "lv-1",
            "text": "Staff Data Engineer",
            "categories": {"department": "Data", "team": "Platform", "commitment": "Full-time", "location": "Remote"},
            "workplaceType": "remote",
            "createdAt": 1798156800000,
            "hostedUrl": "https://jobs.lever.co/ro/lv-1",
            "descriptionPlain": "Scale analytics pipelines.",
        },
        {
            "id": "lv-2",
            "text": "Office Coordinator",
            "categories": {"location": "New York, NY"},
            "workplaceType": "onsite",
            "hostedUrl": "https://jobs.lever.co/ro/lv-2",
        },
    ]
    _patch_json(monkeypatch, payload)
    jobs = scraper.fetch_lever_company("ro", remote_only=True)
    assert [j["job_id"] for j in jobs] == ["lever_ro_lv-1"]
    assert jobs[0]["source"] == "lever"
    assert jobs[0]["company"] == "Ro"
    assert jobs[0]["posted_at"] == "2026-12-25T00:00:00+00:00"
    assert jobs[0]["trust_score"] >= 85


# ------------------------------------------------------------------ filter

@pytest.mark.parametrize("title,expected", [
    ("Junior Python Developer", True),
    ("Senior Engineering Manager", True),
    ("Graduate Internship Programme", True),
    ("AI Researcher", True),
    ("Data Analyst", True),
    ("Product Designer", True),
    ("Senior Product Manager", True),
    ("Technical Writer", True),
    ("Growth Marketing Manager", True),
    ("Customer Success Manager", True),
    ("Finance & Operations Lead", True),
    ("Technical Recruiter", True),
    ("QA Automation Tester", True),
    ("Account Executive", False),
    ("Maintenance Technician", False),    # 'ai' must not match inside words
    ("International Sales Lead", False),  # 'intern' must not match 'international'
    ("Database Administrator", False),    # 'data' is whole-word only
])
def test_is_tech_job_keywords(title: str, expected: bool) -> None:
    job = {"title": title, "tags": None, "source": "remoteok"}
    assert scraper.is_tech_job(job) is expected


def test_is_tech_job_matches_tags() -> None:
    assert scraper.is_tech_job({"title": "Specialist", "tags": "cloud,aws", "source": "jobicy"})


def test_curated_sources_bypass_filter() -> None:
    for source in ("opentrain", "myjobmag"):
        assert scraper.is_tech_job({"title": "Audio Transcriptionist", "tags": "", "source": source})


# ------------------------------------------------------------------ ingestion

def _fake_job(
    source: str, raw_id: str, title: str = "Backend Developer", tags: str = "python"
) -> dict[str, Any]:
    return scraper.make_job(source, raw_id, title, f"Co {raw_id}", "Remote", tags, f"https://u/{raw_id}")


def test_run_ingestion_filters_and_inserts(db_path: str) -> None:
    adapters = {
        "remoteok": lambda: [_fake_job("remoteok", "1"), _fake_job("remoteok", "2", "Sales Rep", "sales")],
        "myjobmag": lambda: [_fake_job("myjobmag", "a", "Receptionist", "admin")],
    }
    assert scraper.run_ingestion(db_path, adapters) == {"remoteok": 1, "myjobmag": 1}


def test_run_ingestion_isolates_failing_adapter(db_path: str) -> None:
    def explode() -> list[dict[str, Any]]:
        raise RuntimeError("HTML layout changed")

    adapters = {
        "remoteok": explode,
        "jobicy": lambda: [_fake_job("jobicy", "1")],
        "opentrain": lambda: [_fake_job("opentrain", "x")],
    }
    results = scraper.run_ingestion(db_path, adapters)
    assert results == {"remoteok": 0, "jobicy": 1, "opentrain": 1}


def test_run_ingestion_second_run_inserts_zero(db_path: str) -> None:
    adapters = {"jobicy": lambda: [_fake_job("jobicy", "1"), _fake_job("jobicy", "2")]}
    assert scraper.run_ingestion(db_path, adapters) == {"jobicy": 2}
    assert scraper.run_ingestion(db_path, adapters) == {"jobicy": 0}


def test_run_ingestion_prunes_closed_ats_jobs_with_safety_guard(db_path: str) -> None:
    first = {"greenhouse": lambda: [_fake_job("greenhouse", "open1"), _fake_job("greenhouse", "closed2")]}
    assert scraper.run_ingestion(db_path, first) == {"greenhouse": 2}
    # Next scrape only returns open1 -> closed2 is pruned automatically
    second = {"greenhouse": lambda: [_fake_job("greenhouse", "open1")]}
    scraper.run_ingestion(db_path, second)
    remaining = [j["job_id"] for j in database.search_jobs(source="greenhouse", db_path=db_path)]
    assert remaining == ["greenhouse_open1"]
    # Empty/failed scrape must NOT wipe open1 (safety guard)
    empty = {"greenhouse": lambda: []}
    scraper.run_ingestion(db_path, empty)
    still_there = [j["job_id"] for j in database.search_jobs(source="greenhouse", db_path=db_path)]
    assert still_there == ["greenhouse_open1"]


def test_sweep_dead_links_removes_only_confirmed_dead(
    db_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.insert_jobs([
        _fake_job("remoteok", "live1"),
        _fake_job("remoteok", "dead2"),
    ], db_path)

    class Resp:
        def __init__(self, status_code: int, text: str = "", method: str = "HEAD") -> None:
            self.status_code = status_code
            self.text = text
            self.request = type("Req", (), {"method": method})()

    def fake_head(url: str, **kwargs: Any) -> Resp:
        return Resp(404 if url.endswith("/dead2") else 200)

    monkeypatch.setattr(scraper.requests, "head", fake_head)
    removed = scraper.sweep_dead_links(db_path=db_path, limit=10)
    assert removed == 1
    remaining = [j["job_id"] for j in database.search_jobs(source="remoteok", db_path=db_path)]
    assert remaining == ["remoteok_live1"]


# ------------------------------------------------------------------ telegram

def test_escape_markdown() -> None:
    assert scraper.escape_markdown("a_b*c`d[e") == r"a\_b\*c\`d\[e"


def test_format_job_card_contains_all_fields() -> None:
    job = {"title": "Data_Engineer", "company": "Paystack", "location": "Lagos",
           "tags": "python,sql", "source": "greenhouse", "url": "https://x.io/1"}
    card = scraper.format_job_card(job)
    assert r"*Data\_Engineer*" in card
    assert "Paystack" in card and "Lagos" in card
    assert "Greenhouse" in card
    assert "python, sql" in card
    assert "[Apply here](https://x.io/1)" in card


def test_send_telegram_message(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> FakeResponse:
        seen.update(kwargs, url=url)
        return FakeResponse(200, {})

    monkeypatch.setattr(scraper.requests, "post", fake_post)
    assert scraper.send_telegram_message("TOKEN", "@chan", "hi") is True
    assert seen["url"] == "https://api.telegram.org/botTOKEN/sendMessage"
    assert seen["json"]["parse_mode"] == "Markdown"
    assert seen["timeout"] == 15


def test_send_telegram_message_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scraper.requests, "post", lambda *a, **k: FakeResponse(429, {}))
    assert scraper.send_telegram_message("T", "C", "hi") is False

    def boom(*_: Any, **__: Any) -> None:
        raise requests.ConnectionError("down")

    monkeypatch.setattr(scraper.requests, "post", boom)
    assert scraper.send_telegram_message("T", "C", "hi") is False


def test_broadcast_marks_posted_only_on_success(
    db_path: str, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    database.insert_jobs([_fake_job("jobicy", str(i)) for i in range(3)], db_path)
    outcomes = iter([True, False, True])
    monkeypatch.setattr(scraper, "send_telegram_message", lambda *a: next(outcomes))

    assert scraper.broadcast_unposted("T", "C", db_path) == 2
    remaining = database.get_unposted_jobs(db_path=db_path)
    assert len(remaining) == 1
    assert no_sleep == [1.5, 1.5]  # delay between sends, not before the first


def test_broadcast_respects_limit_and_no_duplicates(
    db_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    database.insert_jobs([_fake_job("remoteok", str(i)) for i in range(12)], db_path)
    sent: list[str] = []
    monkeypatch.setattr(scraper, "send_telegram_message", lambda t, c, text: sent.append(text) or True)

    assert scraper.broadcast_unposted("T", "C", db_path) == 10
    assert scraper.broadcast_unposted("T", "C", db_path) == 2
    assert scraper.broadcast_unposted("T", "C", db_path) == 0
    assert len(sent) == 12
