"""19-source ETL ingestion + Telegram broadcaster for remWorld.

Run: `python scraper.py`
Rules (My_Agent.md): every HTTP call is wrapped in try/except RequestException
with a 15s timeout; each adapter is fault-isolated; SQL lives in database.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import hashlib
import html as html_lib
import logging
import os
import re
import time
from typing import Any, Callable
from urllib.parse import urljoin
import xml.etree.ElementTree as ET

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

import database
import scam_detector

load_dotenv()

logger = logging.getLogger("scraper")

HTTP_TIMEOUT: int = 15
TELEGRAM_DELAY_SECONDS: float = 1.5
TELEGRAM_BATCH_LIMIT: int = 10
HEADERS: dict[str, str] = {
    "User-Agent": "TechJobHub/1.0 (open-source tech job aggregator for African developers)",
}

REMOTEOK_URL = "https://remoteok.com/api"
JOBICY_URL = "https://jobicy.com/api/v2/remote-jobs"
OPENTRAIN_URL = "https://www.opentrain.ai/app/api/public/v1/jobs"
GREENHOUSE_URL = "https://boards-api.greenhouse.io/v1/boards/{company}/jobs"
MYJOBMAG_BASE = "https://www.myjobmag.com"
MYJOBMAG_URL = f"{MYJOBMAG_BASE}/jobs-by-field/information-technology"
JOBBERMAN_FEEDS: tuple[tuple[str, str], ...] = (
    ("https://www.jobberman.com/jobs/software-data", "Nigeria"),
    ("https://www.jobberman.com.gh/jobs/software-data", "Ghana"),
)
BRIGHTERMONDAY_URL = "https://www.brightermonday.co.ke/jobs/software-data"
REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
GLOBALJOBLIST_URL = "https://globaljoblist.com/"
HOTNIGERIANJOBS_URL = "https://www.hotnigerianjobs.com/"
WEWORKREMOTELY_RSS_URL = "https://weworkremotely.com/remote-jobs.rss"
HIMALAYAS_URL = "https://himalayas.app/jobs/api"
WORKINGNOMADS_URL = "https://www.workingnomads.com/api/exposed_jobs/"
JOBSPRESSO_RSS_URL = "https://jobspresso.co/feed/?post_type=job_listing"
LANDINGJOBS_URL = "https://landing.jobs/api/v1/jobs"
NODESK_RSS_URL = "https://nodesk.co/remote-jobs/index.xml"
ASHBY_URL = "https://api.ashbyhq.com/posting-api/job-board/{company}"
WORKABLE_URL = "https://jobs.workable.com/api/v1/jobs"
WORKABLE_QUERIES: tuple[str, ...] = (
    "engineer", "developer", "data", "designer",
    "product", "marketing", "support", "writer",
    "operations", "finance", "recruiter", "qa",
    "junior", "intern",
)
LEVER_URL = "https://api.lever.co/v0/postings/{company}"
TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"

DEFAULT_GREENHOUSE_COMPANIES: list[str] = [
    "gitlab", "moniepoint", "luno", "grafanalabs", "mozilla",
    "wikimedia", "figma", "stripe", "cloudflare",
    "canonical", "dropbox", "airbnb", "coinbase", "reddit", "twilio", "elastic",
]

AFRICA_LOCAL_GREENHOUSE_COMPANIES: frozenset[str] = frozenset({"moniepoint", "luno"})

DEFAULT_ASHBY_COMPANIES: list[str] = [
    "supabase", "zapier", "posthog", "oyster", "buffer",
    "webflow", "helpscout", "linear", "notion",
]

DEFAULT_LEVER_COMPANIES: list[str] = [
    "ro", "wealthfront", "binance",
]

TECH_KEYWORDS: tuple[str, ...] = (
    # Engineering & Dev
    "python", "developer", "engineer", "backend", "frontend", "fullstack", "full-stack",
    "mobile", "devops", "sre", "cloud", "security", "cybersecurity", "qa", "tester",
    "javascript", "react",
    # Data & AI
    "data", "analyst", "analytics", "scientist", "ai", "ml", "machine learning",
    # Design & Creative
    "designer", "design", "ui", "ux", "graphic", "creative", "brand", "motion",
    "video editor", "illustrator",
    # Product & Project
    "product manager", "project manager", "program manager", "scrum",
    # Marketing & Content
    "marketing", "growth", "seo", "content", "copywriter", "writer", "social media",
    "community manager",
    # Customer Support & Success
    "customer support", "customer success", "technical support", "support specialist",
    # Operations, Finance & People
    "operations", "finance", "accountant", "bookkeeper", "recruiter", "talent",
    "people ops", "hr", "virtual assistant", "executive assistant",
    # Early Career
    "junior", "entry", "entry-level", "graduate", "intern", "trainee", "associate",
)
# Whole-word match with common suffixes: engineer(s|ing), intern(s|ship), developer(s).
_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(TECH_KEYWORDS) + r")(?:s|ing|ship)?\b", re.IGNORECASE
)
# Sources where every listing already qualifies as tech.
CURATED_SOURCES: frozenset[str] = frozenset({"opentrain", "myjobmag", "jobberman", "brightermonday"})

SOURCE_BADGES: dict[str, str] = {
    "remoteok": "🌍 Remote OK",
    "jobicy": "💼 Jobicy",
    "opentrain": "🤖 OpenTrain AI",
    "greenhouse": "🌱 Greenhouse",
    "ashby": "⚡ Ashby",
    "myjobmag": "🇳🇬 MyJobMag",
    "jobberman": "🇳🇬 Jobberman",
    "brightermonday": "🇰🇪 BrighterMonday",
    "remotive": "🚀 Remotive",
    "globaljoblist": "🌐 GlobalJobList",
    "hotnigerianjobs": "🇳🇬 HotNigerianJobs",
    "weworkremotely": "💻 We Work Remotely",
    "himalayas": "🏔️ Himalayas",
    "workingnomads": "🧭 Working Nomads",
    "jobspresso": "☕ Jobspresso",
    "landingjobs": "🇪🇺 Landing.Jobs",
    "nodesk": "🌐 NoDesk",
    "workable": "🧩 Workable",
    "lever": "⚙️ Lever",
}


# --------------------------------------------------------------------------- HTTP


def http_get(url: str, params: dict[str, Any] | None = None) -> requests.Response | None:
    """GET with UA header + 15s timeout. Returns None on any request failure."""
    try:
        response = requests.get(url, params=params, headers=HEADERS, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        logger.warning("GET %s failed: %s", url, exc)
        return None


def http_get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    """GET and decode JSON. Returns None on network or decode failure."""
    response = http_get(url, params)
    if response is None:
        return None
    try:
        return response.json()
    except requests.RequestException as exc:  # requests.JSONDecodeError
        logger.warning("Invalid JSON from %s: %s", url, exc)
        return None


# --------------------------------------------------------------------- Normalize


def _join_tags(values: Any) -> str:
    """Flatten a list (or scalar) of tag values into a comma-separated string."""
    if not values:
        return ""
    if isinstance(values, str):
        values = [values]
    return ",".join(str(v).strip() for v in values if v and str(v).strip())


def _normalize_posted_at(value: Any) -> str | None:
    """Normalize an incoming timestamp (Unix seconds/ms or date string) to ISO-8601, or None."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"\d{10,13}", text):
        ts = float(text)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", text):
        return text.replace(" ", "T") + "Z"
    return text


def _parse_myjobmag_date(text: str, today: datetime | None = None) -> str | None:
    """Parse MyJobMag date snippets like '09 December' into YYYY-MM-DD."""
    match = re.search(r"\b(\d{1,2})\s+([A-Za-z]+)\b", text or "")
    if not match:
        return None
    now = today or datetime.now(timezone.utc)
    day_str, month_str = match.group(1), match.group(2)
    for fmt in ("%d %B %Y", "%d %b %Y"):
        try:
            parsed = datetime.strptime(f"{day_str} {month_str} {now.year}", fmt).replace(
                tzinfo=timezone.utc
            )
            if parsed.date() > now.date():
                parsed = parsed.replace(year=now.year - 1)
            return parsed.date().isoformat()
        except ValueError:
            continue
    return None


_AFRICA_RE = re.compile(
    r"\b(?:africa|nigeria|lagos|abuja|ibadan|kano|port harcourt|kenya|nairobi|"
    r"ghana|accra|south africa|johannesburg|cape town|egypt|cairo|rwanda|kigali|"
    r"uganda|kampala|tanzania|ethiopia|morocco|senegal|tunisia|cameroon|"
    r"ng|ke|gh|za|eg|rw|ug|tz|ma|sn)\b",
    re.IGNORECASE,
)
_WORLDWIDE_RE = re.compile(
    r"\b(?:worldwide|anywhere|global|international|all countries|work from anywhere)\b",
    re.IGNORECASE,
)
_EMEA_RE = re.compile(r"\b(?:emea|europe\s*/\s*africa|utc\s*[+-]?\s*[0-3])\b", re.IGNORECASE)
_RESTRICTED_RE = re.compile(
    r"\b(?:us\s*only|usa|u\.s\.|united states|north america|canada|latam|latin america|"
    r"apac|asia|australia|new zealand|brazil|mexico|argentina|colombia|chile|peru|"
    r"uruguay|costa rica|india|china|japan|korea|taiwan|philippines|vietnam|thailand|"
    r"indonesia|malaysia|hong kong|israel|germany|france|spain|portugal|italy|sweden|"
    r"norway|denmark|finland|austria|switzerland|belgium|czech|romania|hungary|greece|"
    r"estonia|lithuania|latvia|bulgaria|croatia|slovakia|slovenia|luxembourg|iceland|"
    r"united kingdom|uk\s*only|london|dublin|san francisco|new york|seattle|austin|"
    r"berlin|paris|toronto|singapore|sydney|bangalore|poland|netherlands|ireland)\b",
    re.IGNORECASE,
)


def classify_eligibility(
    location: str | None, source: str, title: str | None = None
) -> str:
    """Classify Africa eligibility: africa_local | worldwide | emea | restricted."""
    if source in ("myjobmag", "jobberman", "brightermonday", "hotnigerianjobs"):
        return "africa_local"
    loc = (location or "").strip()
    title_s = (title or "").strip()
    if not loc and not title_s:
        return "worldwide"
    if loc and _AFRICA_RE.search(loc):
        return "africa_local"
    if _WORLDWIDE_RE.search(loc):
        return "worldwide"
    if _EMEA_RE.search(loc):
        return "emea"
    if loc and _RESTRICTED_RE.search(loc):
        return "restricted"
    if _WORLDWIDE_RE.search(title_s):
        return "worldwide"
    if _EMEA_RE.search(title_s):
        return "emea"
    if not loc or re.fullmatch(r"remote(?:\s*[-/,]\s*remote)?", loc, re.IGNORECASE):
        return "worldwide"
    if "remote" in loc.lower():
        return "worldwide"
    return "restricted"


def _clean_summary(raw: Any, max_len: int = 900) -> str | None:
    """Unescape HTML entities, strip tags, and collapse whitespace into a clean summary."""
    if not raw:
        return None
    unescaped = html_lib.unescape(str(raw))
    text = BeautifulSoup(unescaped, "html.parser").get_text(" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    if len(text) > max_len:
        text = text[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
    return text


def _format_money(amount: Any, currency: str = "USD") -> str | None:
    try:
        num = float(amount)
    except (TypeError, ValueError):
        return None
    if num <= 0:
        return None
    sym = {"USD": "$", "EUR": "€", "GBP": "£", "NGN": "₦"}.get((currency or "USD").upper(), f"{currency} ")
    if num >= 1000:
        k = num / 1000
        return f"{sym}{k:.0f}k" if k.is_integer() else f"{sym}{k:.1f}k"
    return f"{sym}{int(num)}" if num.is_integer() else f"{sym}{num:.2f}"


def _format_salary_range(
    lo: Any, hi: Any, currency: str = "USD", suffix: str = ""
) -> str | None:
    low_s = _format_money(lo, currency)
    high_s = _format_money(hi, currency)
    if low_s and high_s and low_s != high_s:
        return f"{low_s} - {high_s}{suffix}"
    single = low_s or high_s
    return f"{single}{suffix}" if single else None


def make_job(
    source: str,
    raw_id: Any,
    title: Any,
    company: Any,
    location: Any,
    tags: Any,
    url: Any,
    posted_at: Any = None,
    salary: Any = None,
    summary: Any = None,
) -> dict[str, Any] | None:
    """Build a normalized job dict. Returns None if required fields are missing."""
    title_s = str(title or "").strip()
    company_s = str(company or "").strip()
    url_s = str(url or "").strip()
    raw_s = str(raw_id or "").strip()
    if not (raw_s and title_s and company_s and url_s):
        return None
    loc_s = str(location or "").strip() or None
    salary_s = str(salary or "").strip() or None
    summary_s = _clean_summary(summary)
    trust = scam_detector.analyze_job(
        title=title_s,
        company=company_s,
        summary=summary_s,
        url=url_s,
        source=source,
    )
    return {
        "job_id": database.make_job_id(source, raw_s),
        "title": title_s,
        "company": company_s,
        "location": loc_s,
        "tags": _join_tags(tags) or None,
        "source": source,
        "url": url_s,
        "posted_at": _normalize_posted_at(posted_at),
        "eligibility": classify_eligibility(loc_s, source, title_s),
        "salary": salary_s,
        "summary": summary_s,
        "trust_score": trust["trust_score"],
        "trust_verdict": trust["verdict"],
    }


def _compact(jobs: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
    return [job for job in jobs if job is not None]


# ---------------------------------------------------------------------- Adapters


def fetch_remoteok() -> list[dict[str, Any]]:
    """Remote OK public JSON API. First element is a legal notice and is skipped."""
    data = http_get_json(REMOTEOK_URL)
    if not isinstance(data, list):
        return []
    return _compact([
        make_job(
            "remoteok",
            item.get("id"),
            item.get("position"),
            item.get("company"),
            item.get("location") or "Remote",
            item.get("tags"),
            item.get("url"),
            item.get("date"),
            _format_salary_range(item.get("salary_min"), item.get("salary_max"), "USD", "/yr"),
            item.get("description"),
        )
        for item in data
        if isinstance(item, dict) and item.get("id")
    ])


def fetch_jobicy() -> list[dict[str, Any]]:
    """Jobicy public JSON API (v2)."""
    data = http_get_json(JOBICY_URL, params={"count": 50})
    if not isinstance(data, dict):
        return []
    jobs = []
    for item in data.get("jobs") or []:
        tags = list(item.get("jobIndustry") or [])
        if item.get("jobLevel"):
            tags.append(item["jobLevel"])
        sal = _format_salary_range(
            item.get("salaryMin") or item.get("annualSalaryMin"),
            item.get("salaryMax") or item.get("annualSalaryMax"),
            item.get("salaryCurrency") or "USD",
            "/yr",
        )
        jobs.append(make_job(
            "jobicy", item.get("id"), item.get("jobTitle"),
            item.get("companyName"), item.get("jobGeo") or "Remote",
            tags, item.get("url"), item.get("pubDate"), sal, item.get("jobExcerpt"),
        ))
    return _compact(jobs)


def _format_opentrain_pay(pay: Any) -> str | None:
    if not isinstance(pay, dict):
        return None
    cur = pay.get("currency") or "USD"
    if pay.get("hourlyRate"):
        return _format_salary_range(pay["hourlyRate"], None, cur, "/hr")
    if pay.get("hourlyMin") or pay.get("hourlyMax"):
        return _format_salary_range(pay.get("hourlyMin"), pay.get("hourlyMax"), cur, "/hr")
    if pay.get("fixedPrice"):
        return _format_salary_range(pay["fixedPrice"], None, cur, " fixed")
    return None


def fetch_opentrain() -> list[dict[str, Any]]:
    """OpenTrain AI public jobs feed (AI training / data labelling — curated)."""
    data = http_get_json(OPENTRAIN_URL, params={"limit": 50})
    if not isinstance(data, dict):
        return []
    jobs = []
    for item in data.get("jobs") or []:
        tags = [item.get("category"), item.get("experienceLevel"), *(item.get("skills") or [])]
        location = ", ".join(item.get("countries") or []) or "Remote"
        posted = item.get("updatedAt") or item.get("datePosted")
        jobs.append(make_job(
            "opentrain", item.get("id"), item.get("title"),
            item.get("companyName"), location, tags, item.get("url"),
            posted, _format_opentrain_pay(item.get("pay")),
            item.get("summary") or item.get("descriptionText"),
        ))
    return _compact(jobs)


_REMOTE_OR_GLOBAL_RE = re.compile(
    r"\b(?:remote|anywhere|worldwide|global|work\s+from\s+home|distributed|emea|africa|nigeria|kenya|ghana|south\s+africa|egypt)\b",
    re.IGNORECASE,
)


def _is_remote_or_global(location: str | None, is_remote: bool = False) -> bool:
    """True when a listing is explicitly remote, worldwide, or Africa/EMEA-friendly."""
    if is_remote:
        return True
    return bool(_REMOTE_OR_GLOBAL_RE.search(location or ""))


def fetch_greenhouse_company(company: str, *, remote_only: bool = False) -> list[dict[str, Any]]:
    """Greenhouse board API for a single company slug (with ?content=true for descriptions)."""
    data = http_get_json(GREENHOUSE_URL.format(company=company), params={"content": "true"})
    if not isinstance(data, dict):
        return []
    jobs = []
    for item in data.get("jobs") or []:
        location = (item.get("location") or {}).get("name")
        if remote_only and not _is_remote_or_global(location):
            continue
        name = item.get("company_name") or company.title()
        posted = item.get("updated_at") or item.get("first_published")
        depts = [d.get("name") for d in (item.get("departments") or []) if isinstance(d, dict) and d.get("name")]
        jobs.append(make_job(
            "greenhouse", item.get("id"), item.get("title"), name,
            location, depts, item.get("absolute_url"), posted,
            None, item.get("content"),
        ))
    return _compact(jobs)


def greenhouse_companies() -> list[str]:
    """Company slugs from GREENHOUSE_COMPANIES env var (comma-separated) or defaults."""
    raw = os.getenv("GREENHOUSE_COMPANIES", "")
    slugs = [s.strip().lower() for s in raw.split(",") if s.strip()]
    return slugs or list(DEFAULT_GREENHOUSE_COMPANIES)


def fetch_greenhouse() -> list[dict[str, Any]]:
    """Aggregate all configured Greenhouse boards; keep remote/global roles for global boards."""
    jobs: list[dict[str, Any]] = []
    for company in greenhouse_companies():
        try:
            if company in AFRICA_LOCAL_GREENHOUSE_COMPANIES:
                fetched = fetch_greenhouse_company(company)
            else:
                try:
                    fetched = fetch_greenhouse_company(company, remote_only=True)
                except TypeError:
                    # Preserves compatibility with monkeypatched 1-arg test doubles
                    fetched = fetch_greenhouse_company(company)
            jobs.extend(fetched)
        except Exception:  # noqa: BLE001 - isolate per-company parsing errors
            logger.exception("Greenhouse board %s failed", company)
    return jobs


def ashby_companies() -> list[str]:
    """Company slugs from ASHBY_COMPANIES env var (comma-separated) or defaults."""
    raw = os.getenv("ASHBY_COMPANIES", "")
    slugs = [s.strip().lower() for s in raw.split(",") if s.strip()]
    return slugs or list(DEFAULT_ASHBY_COMPANIES)


def fetch_ashby_company(company: str, *, remote_only: bool = True) -> list[dict[str, Any]]:
    """Ashby public job board JSON API for a single company slug."""
    data = http_get_json(ASHBY_URL.format(company=company))
    if not isinstance(data, dict):
        return []
    jobs = []
    for item in data.get("jobs") or []:
        location = item.get("location") or ""
        is_remote = bool(item.get("isRemote")) or str(item.get("workplaceType") or "").lower() == "remote"
        if remote_only and not _is_remote_or_global(location, is_remote=is_remote):
            continue
        if is_remote:
            if not location:
                location = "Remote"
            elif "remote" not in location.lower() and "anywhere" not in location.lower():
                location = f"Remote ({location})"
        tags = [item.get("department"), item.get("team"), item.get("employmentType")]
        url = item.get("jobUrl") or item.get("applyUrl")
        jobs.append(make_job(
            "ashby",
            f"{company}_{item.get('id')}",
            item.get("title"),
            company.title(),
            location,
            tags,
            url,
            item.get("publishedAt"),
            None,
            item.get("descriptionPlain") or item.get("descriptionHtml"),
        ))
    return _compact(jobs)


def fetch_ashby() -> list[dict[str, Any]]:
    """Aggregate all configured Ashby remote-first company boards."""
    jobs: list[dict[str, Any]] = []
    for company in ashby_companies():
        try:
            jobs.extend(fetch_ashby_company(company, remote_only=True))
        except Exception:  # noqa: BLE001
            logger.exception("Ashby board %s failed", company)
    return jobs


def _split_title_company(text: str) -> tuple[str, str]:
    """MyJobMag headings read 'Role at Company'. Split on the last ' at '."""
    title, sep, company = text.rpartition(" at ")
    return (title.strip(), company.strip()) if sep else (text.strip(), "")


def parse_myjobmag(html: str) -> list[dict[str, Any]]:
    """Parse MyJobMag listing HTML (li.job-list-li cards)."""
    soup = BeautifulSoup(html, "html.parser")
    jobs = []
    for card in soup.select("li.job-list-li"):
        link = card.select_one("h2 a[href]")
        if link is None:
            continue
        href = link["href"]
        raw_id = href.rstrip("/").rsplit("/", 1)[-1]
        title, company = _split_title_company(link.get_text(" ", strip=True))
        loc_link = card.select_one('a[href^="/jobs-location/"]')
        location = loc_link.get_text(strip=True) if loc_link else ""
        location = f"{location}, Nigeria" if location else "Nigeria"
        date_el = card.select_one("#job-date")
        posted_at = _parse_myjobmag_date(date_el.get_text(" ", strip=True)) if date_el else None
        salary_el = card.select_one(".job-salary")
        salary = salary_el.get_text(" ", strip=True) if salary_el else None
        desc_el = card.select_one(".job-desc")
        summary = desc_el.get_text(" ", strip=True) if desc_el else None
        jobs.append(make_job("myjobmag", raw_id, title, company, location,
                             ["information-technology"], urljoin(MYJOBMAG_BASE, href),
                             posted_at, salary, summary))
    return _compact(jobs)


def fetch_myjobmag() -> list[dict[str, Any]]:
    """MyJobMag Nigeria IT category listings (HTML)."""
    response = http_get(MYJOBMAG_URL)
    return parse_myjobmag(response.text) if response is not None else []


def _parse_relative_posted(text: str, now: datetime | None = None) -> str | None:
    """Convert snippets like 'Posted 3 days ago' or 'Posted 1 week ago' to ISO-8601."""
    ref = now or datetime.now(timezone.utc)
    lower = (text or "").lower()
    if "today" in lower or "just now" in lower:
        return ref.isoformat()
    match = re.search(r"(\d+)\s+(hour|day|week|month)s?\s+ago", lower)
    if not match:
        return None
    qty, unit = int(match.group(1)), match.group(2)
    delta_days = {"hour": 0, "day": qty, "week": qty * 7, "month": qty * 30}[unit]
    delta = timedelta(hours=qty) if unit == "hour" else timedelta(days=delta_days)
    return (ref - delta).isoformat()


def parse_jobberman(
    html: str, default_country: str = "Nigeria", source: str = "jobberman"
) -> list[dict[str, Any]]:
    """Parse Jobberman (NG/GH) and BrighterMonday (KE) software-data cards."""
    soup = BeautifulSoup(html, "html.parser")
    jobs = []
    for card in soup.select('[data-cy="listing-cards-components"]'):
        link = card.select_one('[data-cy="listing-title-link"]')
        if link is None or not link.get("href"):
            continue
        href = link["href"].strip()
        raw_id = href.rstrip("/").rsplit("/", 1)[-1]
        title = link.get_text(" ", strip=True)
        strings = [t.strip() for t in card.stripped_strings if t.strip()]

        company = ""
        avatar = card.select_one('[role="img"][aria-label]')
        if avatar and avatar.get("aria-label"):
            company = avatar["aria-label"].strip()
        elif title in strings and strings.index(title) + 1 < len(strings):
            company = strings[strings.index(title) + 1]
        company = company or f"Employer ({default_country})"

        posted_at = None
        salary = None
        summary = None
        location = default_country
        for piece in strings:
            low = piece.lower()
            if posted_at is None and "posted" in low and ("ago" in low or "today" in low):
                posted_at = _parse_relative_posted(piece)
            elif salary is None and re.search(r"\b(?:NGN|KES|GHS|USD|₦)\s*[\d,]+", piece):
                salary = piece
            elif summary is None and len(piece) > 85:
                summary = piece.lstrip("- ").strip()
            elif any(
                loc_kw in low
                for loc_kw in (
                    "lagos", "abuja", "nigeria", "ibadan", "kano", "rivers", "anambra",
                    "nairobi", "kenya", "mombasa", "accra", "ghana", "remote", "hybrid",
                )
            ) and len(piece) < 48 and piece != title and piece != company:
                location = piece if default_country.lower() in low or "remote" in low else f"{piece}, {default_country}"

        jobs.append(make_job(
            source, raw_id, title, company, location,
            ["software-data", default_country.lower()], href, posted_at, salary, summary,
        ))
    return _compact(jobs)


def fetch_jobberman() -> list[dict[str, Any]]:
    """Aggregate Jobberman Nigeria and Jobberman Ghana software-data listings."""
    jobs: list[dict[str, Any]] = []
    for url, country in JOBBERMAN_FEEDS:
        try:
            response = http_get(url)
            if response is not None:
                jobs.extend(parse_jobberman(response.text, country, source="jobberman"))
        except Exception:  # noqa: BLE001
            logger.exception("Jobberman feed %s failed", url)
    return jobs


def fetch_brightermonday() -> list[dict[str, Any]]:
    """BrighterMonday Kenya software-data listings (HTML)."""
    response = http_get(BRIGHTERMONDAY_URL)
    return parse_jobberman(response.text, "Kenya", source="brightermonday") if response is not None else []


def fetch_remotive() -> list[dict[str, Any]]:
    """Remotive public JSON API (worldwide & EMEA remote tech jobs)."""
    data = http_get_json(REMOTIVE_URL)
    if not isinstance(data, dict):
        return []
    jobs = []
    for item in data.get("jobs") or []:
        if not isinstance(item, dict):
            continue
        tags = list(item.get("tags") or [])
        if item.get("category"):
            tags.append(item["category"])
        location = (item.get("candidate_required_location") or "").strip() or "Worldwide"
        jobs.append(make_job(
            "remotive",
            item.get("id"),
            item.get("title"),
            item.get("company_name"),
            location,
            tags,
            item.get("url"),
            item.get("publication_date"),
            item.get("salary"),
            item.get("description"),
        ))
    return _compact(jobs)


def parse_globaljoblist(html: str) -> list[dict[str, Any]]:
    """Parse GlobalJobList opportunity rows (.listing-card-table)."""
    soup = BeautifulSoup(html, "html.parser")
    jobs = []
    seen_ids: set[str] = set()
    for row in soup.select(".listing-card-table"):
        link = row.select_one("a.opportunity-title-link[href]")
        if link is None:
            continue
        href = urljoin(GLOBALJOBLIST_URL, link["href"].strip())
        parts = [p for p in href.split("/") if p]
        raw_id = parts[-2] if len(parts) >= 2 and parts[-2].isdigit() else parts[-1]
        if raw_id in seen_ids:
            continue
        seen_ids.add(raw_id)

        title = link.get_text(" ", strip=True)
        org_el = row.select_one("a.listing-table-organization")
        company = org_el.get_text(" ", strip=True) if org_el else "Global Organization"
        loc_el = row.select_one('[data-label="Location"] a')
        location = loc_el.get_text(" ", strip=True) if loc_el else "Global"
        board_el = row.select_one('[data-label="Board"] a')
        tags = [board_el.get_text(" ", strip=True)] if board_el else ["global"]
        jobs.append(make_job("globaljoblist", raw_id, title, company, location, tags, href))
    return _compact(jobs)


def fetch_globaljoblist() -> list[dict[str, Any]]:
    """GlobalJobList international & African roles (HTML)."""
    response = http_get(GLOBALJOBLIST_URL)
    return parse_globaljoblist(response.text) if response is not None else []


def _parse_hnj_date(text: str) -> str | None:
    """Parse 'Posted on Tue 22nd Dec, 2026' into YYYY-MM-DD."""
    cleaned = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", text or "", flags=re.IGNORECASE)
    match = re.search(r"(\d{1,2})\s+([A-Za-z]{3,9}),?\s+(\d{4})", cleaned)
    if not match:
        return None
    raw = f"{match.group(1)} {match.group(2)} {match.group(3)}"
    for fmt in ("%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_hotnigerianjobs(html: str) -> list[dict[str, Any]]:
    """Parse HotNigerianJobs (.mycase) listings."""
    soup = BeautifulSoup(html, "html.parser")
    jobs = []
    for card in soup.select(".mycase"):
        link = card.select_one(".jobheader h1 a[href]")
        if link is None:
            continue
        href = urljoin(HOTNIGERIANJOBS_URL, link["href"].strip())
        match_id = re.search(r"/hotjobs/(\d+)/", href)
        raw_id = match_id.group(1) if match_id else href.rstrip("/").rsplit("/", 1)[-1]
        full_title = link.get_text(" ", strip=True)
        title, company = _split_title_company(full_title)
        if not company:
            company = "Nigerian Employer"

        bio = card.select_one(".semibio")
        posted_at = _parse_hnj_date(bio.get_text(" ", strip=True)) if bio else None
        desc_el = card.select_one(".mycase4")
        summary = None
        if desc_el:
            summary_text = desc_el.get_text(" ", strip=True)
            summary = re.sub(r"\s*Apply Now\s*$", "", summary_text, flags=re.IGNORECASE)

        location = "Nigeria"
        for state in ("Lagos", "Abuja", "Port Harcourt", "Ibadan", "Kano", "Remote"):
            if summary and state.lower() in summary.lower():
                location = "Remote, Nigeria" if state == "Remote" else f"{state}, Nigeria"
                break

        jobs.append(make_job(
            "hotnigerianjobs", raw_id, title, company, location,
            ["nigeria"], href, posted_at, None, summary,
        ))
    return _compact(jobs)


def fetch_hotnigerianjobs() -> list[dict[str, Any]]:
    """HotNigerianJobs listings (HTML, filtered for tech/graduate/analyst roles)."""
    response = http_get(HOTNIGERIANJOBS_URL)
    return parse_hotnigerianjobs(response.text) if response is not None else []


def _parse_rss_date(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError):
        return None


def _short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def parse_weworkremotely_rss(xml_text: str) -> list[dict[str, Any]]:
    """Parse We Work Remotely official RSS feed."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    jobs = []
    for item in root.findall(".//item"):
        raw_title = html_lib.unescape((item.findtext("title") or "").strip())
        if ": " in raw_title:
            company, title = raw_title.split(": ", 1)
        else:
            company, title = "We Work Remotely", raw_title
        link = (item.findtext("link") or item.findtext("guid") or "").strip()
        guid = (item.findtext("guid") or link).strip()
        region = (item.findtext("region") or "").strip() or "Worldwide"
        skills = [s.strip() for s in (item.findtext("skills") or "").split(",") if s.strip()]
        cat = (item.findtext("category") or "").strip()
        tags = ([cat] if cat else []) + skills[:6]
        posted = _parse_rss_date(item.findtext("pubDate"))
        desc = item.findtext("description") or ""
        jobs.append(make_job(
            "weworkremotely", _short_hash(guid or raw_title), title, company,
            region, tags, link, posted, None, desc,
        ))
    return _compact(jobs)


def fetch_weworkremotely() -> list[dict[str, Any]]:
    """We Work Remotely remote jobs RSS feed."""
    response = http_get(WEWORKREMOTELY_RSS_URL)
    return parse_weworkremotely_rss(response.text) if response is not None else []


def fetch_himalayas() -> list[dict[str, Any]]:
    """Himalayas public remote jobs JSON API."""
    data = http_get_json(HIMALAYAS_URL, params={"limit": 100})
    if not isinstance(data, dict):
        return []
    jobs = []
    for item in data.get("jobs") or []:
        guid = item.get("guid") or item.get("applicationLink") or item.get("title") or ""
        locs = item.get("locationRestrictions") or []
        location = ", ".join(str(x) for x in locs if x) if isinstance(locs, list) and locs else "Worldwide"
        cats = [str(c).replace("-", " ") for c in (item.get("categories") or [])[:6]]
        salary = _format_salary_range(item.get("minSalary"), item.get("maxSalary"), item.get("currency") or "USD")
        jobs.append(make_job(
            "himalayas",
            _short_hash(str(guid)),
            item.get("title"),
            item.get("companyName"),
            location,
            cats,
            item.get("applicationLink") or item.get("guid"),
            item.get("pubDate"),
            salary,
            item.get("excerpt") or item.get("description"),
        ))
    return _compact(jobs)


def fetch_workingnomads() -> list[dict[str, Any]]:
    """Working Nomads public remote jobs JSON API."""
    data = http_get_json(WORKINGNOMADS_URL)
    if not isinstance(data, list):
        return []
    jobs = []
    for item in data:
        if not isinstance(item, dict):
            continue
        url = (item.get("url") or "").strip()
        raw_tags = [t.strip() for t in str(item.get("tags") or "").split(",") if t.strip()]
        cat = (item.get("category_name") or "").strip()
        tags = ([cat] if cat else []) + raw_tags[:6]
        location = (item.get("location") or "").strip() or "Worldwide"
        jobs.append(make_job(
            "workingnomads",
            _short_hash(url or str(item.get("title"))),
            item.get("title"),
            item.get("company_name"),
            location,
            tags,
            url,
            item.get("pub_date"),
            None,
            item.get("description"),
        ))
    return _compact(jobs)


def parse_jobspresso_rss(xml_text: str) -> list[dict[str, Any]]:
    """Parse Jobspresso official RSS feed."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    dc_ns = "{http://purl.org/dc/elements/1.1/}"
    jobs = []
    for item in root.findall(".//item"):
        title = html_lib.unescape((item.findtext("title") or "").strip())
        link = (item.findtext("link") or item.findtext("guid") or "").strip()
        creator = html_lib.unescape((item.findtext(f"{dc_ns}creator") or "").strip())
        # creator looks like "Pelago<br>⚲ United States"
        parts = re.split(r"<br\s*/?>", creator, flags=re.IGNORECASE)
        company = BeautifulSoup(parts[0], "html.parser").get_text(" ", strip=True) if parts else "Jobspresso"
        location = (
            BeautifulSoup(parts[1], "html.parser").get_text(" ", strip=True).lstrip("⚲•·- ")
            if len(parts) > 1
            else "Remote"
        )
        posted = _parse_rss_date(item.findtext("pubDate"))
        desc = item.findtext("description") or ""
        jobs.append(make_job(
            "jobspresso", _short_hash(link or title), title, company or "Jobspresso",
            location or "Remote", ["remote"], link, posted, None, desc,
        ))
    return _compact(jobs)


def fetch_jobspresso() -> list[dict[str, Any]]:
    """Jobspresso hand-screened remote jobs RSS feed."""
    response = http_get(JOBSPRESSO_RSS_URL)
    return parse_jobspresso_rss(response.text) if response is not None else []


def fetch_landingjobs() -> list[dict[str, Any]]:
    """Landing.Jobs public JSON API (remote roles only)."""
    data = http_get_json(LANDINGJOBS_URL, params={"limit": 50})
    items = data if isinstance(data, list) else (data.get("jobs") if isinstance(data, dict) else [])
    if not isinstance(items, list):
        return []
    jobs = []
    for item in items:
        if not isinstance(item, dict) or not item.get("remote"):
            continue
        url = (item.get("url") or "").strip()
        company = item.get("company_name") or ""
        if not company and "/at/" in url:
            slug = url.split("/at/", 1)[1].split("/", 1)[0]
            company = slug.replace("-", " ").title()
        salary = _format_salary_range(
            item.get("gross_salary_low"),
            item.get("gross_salary_high"),
            item.get("currency_code") or "EUR",
        )
        jobs.append(make_job(
            "landingjobs",
            item.get("id") or _short_hash(url),
            item.get("title"),
            company or "Landing.Jobs",
            "Remote (Europe)",
            item.get("tags") or [],
            url,
            item.get("published_at"),
            salary,
            item.get("role_description") or item.get("main_requirements"),
        ))
    return _compact(jobs)


def parse_nodesk_rss(xml_text: str) -> list[dict[str, Any]]:
    """Parse NoDesk remote jobs RSS feed."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    jobs = []
    for item in root.findall(".//item"):
        raw_title = html_lib.unescape((item.findtext("title") or "").strip())
        title, company = _split_title_company(raw_title)
        link = (item.findtext("link") or item.findtext("guid") or "").strip()
        posted = _parse_rss_date(item.findtext("pubDate"))
        desc = item.findtext("description") or ""
        jobs.append(make_job(
            "nodesk", _short_hash(link or raw_title), title, company or "NoDesk",
            "Remote", ["remote"], link, posted, None, desc,
        ))
    return _compact(jobs)


def fetch_nodesk() -> list[dict[str, Any]]:
    """NoDesk fully remote jobs RSS feed."""
    response = http_get(NODESK_RSS_URL)
    return parse_nodesk_rss(response.text) if response is not None else []


def fetch_workable() -> list[dict[str, Any]]:
    """Workable public remote job board JSON API across tech queries."""
    seen_ids: set[str] = set()
    jobs: list[dict[str, Any]] = []
    for idx, query in enumerate(WORKABLE_QUERIES):
        if idx:
            time.sleep(0.7)
        data = http_get_json(WORKABLE_URL, params={"workplace": "remote", "query": query})
        if not isinstance(data, dict):
            continue
        for item in data.get("jobs") or []:
            if not isinstance(item, dict):
                continue
            raw_id = str(item.get("id") or "").strip()
            if not raw_id or raw_id in seen_ids:
                continue
            seen_ids.add(raw_id)
            company_obj = item.get("company")
            company = (
                company_obj.get("title")
                if isinstance(company_obj, dict)
                else str(company_obj or "")
            )
            raw_locs = [
                str(loc).strip()
                for loc in (item.get("locations") or [])
                if loc and str(loc).strip().upper() != "TELECOMMUTE"
            ]
            if raw_locs:
                loc_str = raw_locs[0]
                if "remote" not in loc_str.lower() and "anywhere" not in loc_str.lower():
                    loc_str = f"Remote ({loc_str})"
            else:
                loc_str = "Remote"
            tags = [item.get("department"), item.get("employmentType"), "remote"]
            jobs.append(make_job(
                "workable",
                raw_id,
                item.get("title"),
                company,
                loc_str,
                tags,
                item.get("url"),
                item.get("created") or item.get("updated"),
                None,
                item.get("description") or item.get("socialSharingDescription"),
            ))
    return _compact(jobs)


def lever_companies() -> list[str]:
    """Company slugs from LEVER_COMPANIES env var (comma-separated) or defaults."""
    raw = os.getenv("LEVER_COMPANIES", "")
    slugs = [s.strip().lower() for s in raw.split(",") if s.strip()]
    return slugs or list(DEFAULT_LEVER_COMPANIES)


def fetch_lever_company(company: str, *, remote_only: bool = True) -> list[dict[str, Any]]:
    """Lever public postings JSON API for a single company slug."""
    data = http_get_json(LEVER_URL.format(company=company), params={"mode": "json"})
    if not isinstance(data, list):
        return []
    jobs = []
    for item in data:
        if not isinstance(item, dict):
            continue
        cats = item.get("categories") if isinstance(item.get("categories"), dict) else {}
        location = str(cats.get("location") or "").strip()
        workplace = str(item.get("workplaceType") or "").lower()
        is_remote = workplace == "remote" or "remote" in location.lower()
        if remote_only and not _is_remote_or_global(location, is_remote=is_remote):
            continue
        if is_remote:
            if not location:
                location = "Remote"
            elif "remote" not in location.lower() and "anywhere" not in location.lower():
                location = f"Remote ({location})"
        tags = [cats.get("department"), cats.get("team"), cats.get("commitment")]
        jobs.append(make_job(
            "lever",
            f"{company}_{item.get('id')}",
            item.get("text"),
            company.title(),
            location or "Remote",
            tags,
            item.get("hostedUrl") or item.get("applyUrl"),
            item.get("createdAt"),
            None,
            item.get("descriptionPlain") or item.get("description"),
        ))
    return _compact(jobs)


def fetch_lever() -> list[dict[str, Any]]:
    """Aggregate all configured Lever remote company boards."""
    jobs: list[dict[str, Any]] = []
    for company in lever_companies():
        try:
            jobs.extend(fetch_lever_company(company, remote_only=True))
        except Exception:  # noqa: BLE001
            logger.exception("Lever board %s failed", company)
    return jobs


ADAPTERS: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "remoteok": fetch_remoteok,
    "jobicy": fetch_jobicy,
    "opentrain": fetch_opentrain,
    "greenhouse": fetch_greenhouse,
    "ashby": fetch_ashby,
    "workable": fetch_workable,
    "lever": fetch_lever,
    "myjobmag": fetch_myjobmag,
    "jobberman": fetch_jobberman,
    "brightermonday": fetch_brightermonday,
    "remotive": fetch_remotive,
    "globaljoblist": fetch_globaljoblist,
    "hotnigerianjobs": fetch_hotnigerianjobs,
    "weworkremotely": fetch_weworkremotely,
    "himalayas": fetch_himalayas,
    "workingnomads": fetch_workingnomads,
    "jobspresso": fetch_jobspresso,
    "landingjobs": fetch_landingjobs,
    "nodesk": fetch_nodesk,
}


# ------------------------------------------------------------------------ Filter


def is_tech_job(job: dict[str, Any]) -> bool:
    """Match tech keywords on title and tags, unless the source is curated."""
    if job["source"] in CURATED_SOURCES:
        return True
    haystack = f"{job.get('title') or ''} {job.get('tags') or ''}"
    return bool(_KEYWORD_RE.search(haystack))


def filter_tech_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [job for job in jobs if is_tech_job(job)]


def _norm_key_part(value: Any) -> str:
    return re.sub(r"\W+", " ", str(value or "").lower()).strip()


def _job_richness(job: dict[str, Any]) -> tuple[int, int, int, int]:
    """Score a job record so deduplication keeps the richest version."""
    summary = job.get("summary") or ""
    return (
        1 if job.get("salary") else 0,
        1 if summary else 0,
        1 if job.get("posted_at") else 0,
        len(summary),
    )


def deduplicate_batch(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse duplicate (title, company, location) entries, keeping the richest copy."""
    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for job in jobs:
        key = (
            _norm_key_part(job.get("title")),
            _norm_key_part(job.get("company")),
            _norm_key_part(job.get("location")),
        )
        existing = best.get(key)
        if existing is None or _job_richness(job) > _job_richness(existing):
            best[key] = job
    return list(best.values())


# --------------------------------------------------------------------- Ingestion


SNAPSHOT_SOURCES: frozenset[str] = frozenset({"greenhouse", "ashby", "lever"})

_CLOSED_JOB_RE = re.compile(
    r"(?:job\s+(?:is\s+)?no\s+longer\s+(?:available|open|active)|"
    r"position\s+(?:has\s+been\s+)?filled|"
    r"no\s+longer\s+accepting\s+applications|"
    r"this\s+(?:job|listing|role)\s+has\s+expired|"
    r"job\s+not\s+found)",
    re.IGNORECASE,
)


def is_listing_dead(url: str) -> bool:
    """Return True only when a job URL clearly returns 404/410 or a closed-role page."""
    if not url:
        return False
    try:
        resp = requests.head(url, headers=HEADERS, timeout=8, allow_redirects=True)
        if resp.status_code in (404, 410):
            return True
        if resp.status_code in (405, 403) or resp.status_code >= 400:
            resp = requests.get(url, headers=HEADERS, timeout=8, allow_redirects=True)
            if resp.status_code in (404, 410):
                return True
        if resp.status_code == 200 and resp.request.method == "GET":
            snippet = (resp.text or "")[:12000]
            if _CLOSED_JOB_RE.search(snippet):
                return True
    except requests.RequestException:
        return False
    return False


def sweep_dead_links(db_path: str | None = None, limit: int = 40) -> int:
    """Check a rolling batch of oldest non-ATS listings and delete confirmed dead URLs."""
    non_snapshot = [s for s in database.VALID_SOURCES if s not in SNAPSHOT_SOURCES]
    candidates = database.get_oldest_jobs_for_liveness(non_snapshot, limit=limit, db_path=db_path)
    dead_ids = [row["job_id"] for row in candidates if is_listing_dead(row["url"])]
    if not dead_ids:
        return 0
    return database.delete_jobs_by_ids(dead_ids, db_path=db_path)


def run_ingestion(
    db_path: str | None = None,
    adapters: dict[str, Callable[[], list[dict[str, Any]]]] | None = None,
) -> dict[str, int]:
    """Run every adapter in isolation, deduplicate across boards, and insert new rows."""
    results: dict[str, int] = {}
    collected: list[dict[str, Any]] = []
    snapshot_active_ids: dict[str, set[str]] = {}
    for source, fetch in (adapters or ADAPTERS).items():
        results[source] = 0
        try:
            jobs = filter_tech_jobs(fetch())
            collected.extend(jobs)
            if source in SNAPSHOT_SOURCES and jobs:
                snapshot_active_ids[source] = {j["job_id"] for j in jobs if j.get("job_id")}
            logger.info("%s: %d tech job(s) fetched", source, len(jobs))
        except Exception:  # noqa: BLE001 - fault isolation per adapter (NFR)
            logger.exception("Adapter %s failed; continuing with remaining sources", source)

    deduped = deduplicate_batch(collected)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for job in deduped:
        by_source.setdefault(job["source"], []).append(job)

    for source, jobs in by_source.items():
        results[source] = database.insert_jobs(jobs, db_path)
        logger.info("%s: %d unique, %d new", source, len(jobs), results[source])

    for source, active_ids in snapshot_active_ids.items():
        removed = database.prune_missing_source_jobs(source, active_ids, db_path)
        if removed:
            logger.info("%s: pruned %d closed job(s)", source, removed)
    return results


# ---------------------------------------------------------------------- Telegram


_MD_SPECIAL = re.compile(r"([_*`\[])")


def escape_markdown(text: str) -> str:
    """Escape Telegram legacy-Markdown control characters."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def format_job_card(job: dict[str, Any]) -> str:
    """Format a job listing for Telegram."""
    badge = SOURCE_BADGES.get(job["source"], job["source"])
    tags = ", ".join(t for t in (job.get("tags") or "").split(",") if t) or "—"
    lines = [
        f"*{escape_markdown(job['title'])}*",
        f"🏢 {escape_markdown(job['company'])}",
        f"📍 {escape_markdown(job.get('location') or 'Not specified')}",
        f"🔖 {escape_markdown(badge)}",
        f"🏷 {escape_markdown(tags)}",
        f"[Apply here]({job['url']})",
    ]
    return "\n".join(lines)


def send_telegram_message(token: str, chat_id: str, text: str) -> bool:
    """POST a Markdown message. True only on HTTP 200."""
    try:
        response = requests.post(
            TELEGRAM_URL.format(token=token),
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown",
                  "disable_web_page_preview": True},
            headers=HEADERS,
            timeout=HTTP_TIMEOUT,
        )
    except requests.RequestException as exc:
        logger.warning("Telegram send failed: %s", exc)
        return False
    if response.status_code != 200:
        logger.warning("Telegram returned %s: %s", response.status_code, response.text[:200])
        return False
    return True


_JUNIOR_RE = re.compile(r"\b(?:junior|intern|internship|graduate|entry[\s-]?level)\b", re.IGNORECASE)


def broadcast_unposted(
    token: str,
    chat_id: str,
    db_path: str | None = None,
    limit: int = TELEGRAM_BATCH_LIMIT,
    nigeria_chat_id: str | None = None,
    junior_chat_id: str | None = None,
) -> int:
    """Post up to `limit` unposted jobs to Telegram and mark each posted on HTTP 200."""
    sent = 0
    for index, job in enumerate(database.get_unposted_jobs(limit, db_path)):
        if index:
            time.sleep(TELEGRAM_DELAY_SECONDS)
        card = format_job_card(job)
        if send_telegram_message(token, chat_id, card):
            database.mark_posted(job["job_id"], db_path)
            sent += 1
            if nigeria_chat_id and job.get("eligibility") == "africa_local":
                send_telegram_message(token, nigeria_chat_id, card)
            if junior_chat_id and _JUNIOR_RE.search(f"{job.get('title') or ''} {job.get('tags') or ''}"):
                send_telegram_message(token, junior_chat_id, card)
    return sent


# -------------------------------------------------------------------------- Main


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    database.init_db()
    results = run_ingestion()
    logger.info("Ingestion complete: %s (total new: %d)", results, sum(results.values()))

    max_age_days = int(os.getenv("MAX_JOB_AGE_DAYS", "30"))
    pruned = database.prune_expired_jobs(max_age_days=max_age_days)
    if pruned:
        logger.info("Pruned %d expired job(s) older than %d days", pruned, max_age_days)

    sweep_limit = int(os.getenv("DEAD_LINK_SWEEP_LIMIT", "40"))
    dead_removed = sweep_dead_links(limit=sweep_limit)
    if dead_removed:
        logger.info("Dead-link sweep removed %d closed job(s)", dead_removed)

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHANNEL_ID")
    nigeria_chat_id = os.getenv("TELEGRAM_NIGERIA_CHANNEL_ID") or None
    junior_chat_id = os.getenv("TELEGRAM_JUNIOR_CHANNEL_ID") or None
    if token and chat_id:
        count = broadcast_unposted(
            token, chat_id,
            nigeria_chat_id=nigeria_chat_id,
            junior_chat_id=junior_chat_id,
        )
        logger.info("Telegram: %d job(s) broadcast", count)
    else:
        logger.info("Telegram credentials not set; skipping broadcast")


if __name__ == "__main__":
    main()
