"""10-source ETL ingestion + Telegram broadcaster for RemWorld.

Run: `python scraper.py`
Rules (My_Agent.md): every HTTP call is wrapped in try/except RequestException
with a 15s timeout; each adapter is fault-isolated; SQL lives in database.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import html as html_lib
import logging
import os
import re
import time
from typing import Any, Callable
from urllib.parse import urljoin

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
TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"

DEFAULT_GREENHOUSE_COMPANIES: list[str] = [
    "gitlab", "moniepoint", "luno", "grafanalabs", "mozilla",
    "wikimedia", "figma", "stripe", "cloudflare",
]

TECH_KEYWORDS: tuple[str, ...] = (
    "python", "junior", "entry", "graduate", "intern", "developer", "engineer",
    "data", "backend", "frontend", "analyst", "ai", "cloud", "security",
)
# Whole-word match with common suffixes: engineer(s|ing), intern(s|ship), developer(s).
_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(TECH_KEYWORDS) + r")(?:s|ing|ship)?\b", re.IGNORECASE
)
# Feeds where every role already qualifies as tech (FR-1.4 exception).
CURATED_SOURCES: frozenset[str] = frozenset({"opentrain", "myjobmag", "jobberman", "brightermonday"})

SOURCE_BADGES: dict[str, str] = {
    "remoteok": "🌍 Remote OK",
    "jobicy": "💼 Jobicy",
    "opentrain": "🤖 OpenTrain AI",
    "greenhouse": "🌱 Greenhouse",
    "myjobmag": "🇳🇬 MyJobMag",
    "jobberman": "🇳🇬 Jobberman",
    "brightermonday": "🇰🇪 BrighterMonday",
    "remotive": "🚀 Remotive",
    "globaljoblist": "🌐 GlobalJobList",
    "hotnigerianjobs": "🇳🇬 HotNigerianJobs",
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
    """Normalize an incoming timestamp or date string to ISO-8601, or None."""
    if not value:
        return None
    text = str(value).strip()
    if not text:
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
    """Build a normalized job dict (FR-1.2/1.3). Returns None if required data is missing."""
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


def fetch_greenhouse_company(company: str) -> list[dict[str, Any]]:
    """Greenhouse board API for a single company slug (with ?content=true for descriptions)."""
    data = http_get_json(GREENHOUSE_URL.format(company=company), params={"content": "true"})
    if not isinstance(data, dict):
        return []
    jobs = []
    for item in data.get("jobs") or []:
        location = (item.get("location") or {}).get("name")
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
    """Aggregate all configured Greenhouse boards; one bad slug never stops the rest."""
    jobs: list[dict[str, Any]] = []
    for company in greenhouse_companies():
        try:
            jobs.extend(fetch_greenhouse_company(company))
        except Exception:  # noqa: BLE001 - isolate per-company parsing errors
            logger.exception("Greenhouse board %s failed", company)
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


ADAPTERS: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "remoteok": fetch_remoteok,
    "jobicy": fetch_jobicy,
    "opentrain": fetch_opentrain,
    "greenhouse": fetch_greenhouse,
    "myjobmag": fetch_myjobmag,
    "jobberman": fetch_jobberman,
    "brightermonday": fetch_brightermonday,
    "remotive": fetch_remotive,
    "globaljoblist": fetch_globaljoblist,
    "hotnigerianjobs": fetch_hotnigerianjobs,
}


# ------------------------------------------------------------------------ Filter


def is_tech_job(job: dict[str, Any]) -> bool:
    """FR-1.4: keyword match on title + tags, unless the source is curated."""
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


def run_ingestion(
    db_path: str | None = None,
    adapters: dict[str, Callable[[], list[dict[str, Any]]]] | None = None,
) -> dict[str, int]:
    """Run every adapter in isolation, deduplicate across boards, and insert new rows."""
    results: dict[str, int] = {}
    collected: list[dict[str, Any]] = []
    for source, fetch in (adapters or ADAPTERS).items():
        results[source] = 0
        try:
            jobs = filter_tech_jobs(fetch())
            collected.extend(jobs)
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
    return results


# ---------------------------------------------------------------------- Telegram


_MD_SPECIAL = re.compile(r"([_*`\[])")


def escape_markdown(text: str) -> str:
    """Escape Telegram legacy-Markdown control characters."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def format_job_card(job: dict[str, Any]) -> str:
    """FR-2.2: Role, Company, Location, Source badge, Tags, Apply URL."""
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
    """FR-2.1/2.3: post up to `limit` unposted jobs; mark each posted on HTTP 200."""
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

    max_age_days = int(os.getenv("MAX_JOB_AGE_DAYS", "45"))
    pruned = database.prune_expired_jobs(max_age_days=max_age_days)
    if pruned:
        logger.info("Pruned %d expired job(s) older than %d days", pruned, max_age_days)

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
