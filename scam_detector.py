"""Scam & Trust Shield for RemWorld.

Combines:
1. A zero-runtime-dependency TF-IDF + L2-regularized Logistic Regression
   classifier trained via `train_scam_model.py` on the public EMSCAD dataset
   (17,880 real & fraudulent job postings) plus modern remote-tech and
   African/Nigerian advance-fee & off-platform scam patterns.
2. Explainable red-flag & positive-trust heuristics (payment/fee requests,
   WhatsApp/Telegram/Gmail recruiters, unrealistic daily earnings, URL
   shorteners/forms, verified ATS domains, brand-impersonation checks).
3. SSRF-safe URL inspection so users can paste any job link or raw text.
"""

from __future__ import annotations

from collections import Counter
import html
import ipaddress
import json
import math
from pathlib import Path
import re
import socket
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

HTTP_TIMEOUT: int = 15
HEADERS: dict[str, str] = {
    "User-Agent": "RemWorldTrustShield/1.0 (open-source tech job aggregator)",
}
MODEL_WEIGHTS_PATH = Path(__file__).parent / "scam_model_weights.json"

# ---------------------------------------------------------------------------
# 1. Trained TF-IDF + L2 Logistic Regression Model (Zero external ML deps)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]{2,}")

_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "your", "you", "are",
    "our", "will", "have", "has", "not", "all", "can", "who", "what", "when",
    "where", "how", "more", "about", "into", "over", "before", "after", "via",
    "their", "they", "them", "been", "being", "was", "were", "but", "also",
    "such", "other", "than", "then", "its", "out", "any", "each", "very",
    "most", "just", "should", "would", "could", "may", "must", "only", "both",
    "through", "during", "within", "without", "between", "under", "above",
})


def _extract_features(text: str) -> list[str]:
    """Extract clean informative unigrams and bigrams (matches train_scam_model.py)."""
    raw = html.unescape(text or "").lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(raw):
        tok = match.strip(".-")
        if len(tok) >= 3 and tok not in _STOPWORDS and not tok.isdigit():
            tokens.append(tok)
    if len(tokens) <= 1:
        return tokens
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class _TrainedLogisticScamModel:
    """Pure-Python inference for the TF-IDF + L2 Logistic Regression model."""

    def __init__(self, weights_path: Path = MODEL_WEIGHTS_PATH) -> None:
        self.features: dict[str, tuple[float, float]] = {}
        self.bias: float = -3.0
        self.threshold: float = 0.43
        self.metadata: dict[str, Any] = {}
        self.loaded: bool = False

        if weights_path.exists():
            data = json.loads(weights_path.read_text(encoding="utf-8"))
            self.bias = float(data.get("bias", -3.0))
            self.threshold = float(data.get("decision_threshold", 0.43))
            self.features = {
                term: (float(vals[0]), float(vals[1]))
                for term, vals in (data.get("features") or {}).items()
            }
            self.metadata = {
                "model_type": data.get("model_type"),
                "version": data.get("version"),
                "trained_at": data.get("trained_at"),
                "dataset": data.get("dataset"),
                "metrics_heldout_emscad": data.get("metrics_heldout_emscad"),
                "vocab_size": len(self.features),
            }
            self.loaded = True

    def predict_scam_probability(self, text: str) -> float:
        """Return calibrated scam probability in [0.0, 1.0]."""
        if not self.loaded or not (text or "").strip():
            return 0.12

        tokens = _extract_features(text)
        tf: Counter[str] = Counter()
        for tok in tokens:
            if tok in self.features:
                tf[tok] += 1

        if not tf:
            return 0.12

        norm_sq = 0.0
        tfidf_vals: list[tuple[float, float]] = []
        for tok, count in tf.items():
            idf, weight = self.features[tok]
            val = (1.0 + math.log(count)) * idf
            tfidf_vals.append((val, weight))
            norm_sq += val * val

        inv_norm = 1.0 / math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        z = self.bias + sum((val * inv_norm) * weight for val, weight in tfidf_vals)
        z = max(-20.0, min(20.0, z))
        return round(1.0 / (1.0 + math.exp(-z)), 4)


_MODEL = _TrainedLogisticScamModel()


def get_model_info() -> dict[str, Any]:
    """Return metadata and held-out EMSCAD evaluation metrics for the active model."""
    return dict(_MODEL.metadata)

# ---------------------------------------------------------------------------
# 2. Explainable Red-Flag & Positive Trust Signals
# ---------------------------------------------------------------------------

VERIFIED_ATS_HOSTS: tuple[str, ...] = (
    "greenhouse.io",
    "ashbyhq.com",
    "lever.co",
    "workable.com",
    "workdayjobs.com",
    "myworkdayjobs.com",
    "smartrecruiters.com",
    "stripe.com",
    "cloudflare.com",
    "gitlab.com",
    "mozilla.org",
    "figma.com",
    "moniepoint.com",
    "paystack.com",
    "flutterwave.com",
    "luno.com",
    "wikimedia.org",
    "grafana.com",
)

KNOWN_BOARD_HOSTS: tuple[str, ...] = (
    "remoteok.com",
    "jobicy.com",
    "remotive.com",
    "opentrain.ai",
    "weworkremotely.com",
    "himalayas.app",
    "workingnomads.com",
    "jobspresso.co",
    "landing.jobs",
    "nodesk.co",
    "myjobmag.com",
    "jobberman.com",
    "jobberman.com.gh",
    "brightermonday.co.ke",
    "globaljoblist.com",
    "hotnigerianjobs.com",
    "linkedin.com",
    "wellfound.com",
    "indeed.com",
)

SUSPICIOUS_URL_HOSTS: tuple[str, ...] = (
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "cutt.ly",
    "rb.gy",
    "is.gd",
    "forms.gle",
    "wa.me",
    "t.me",
    "telegram.me",
)

HIGH_RISK_TLDS: tuple[str, ...] = (
    ".xyz",
    ".top",
    ".click",
    ".tk",
    ".ml",
    ".ga",
    ".cf",
    ".gq",
    ".buzz",
    ".icu",
    ".work",
    ".loan",
    ".cc",
    ".eu.cc",
    ".us.kg",
    ".cfd",
    ".sbs",
)

IMPERSONATED_BRANDS: dict[str, tuple[str, ...]] = {
    "linkedin": ("linkedin.com", "lnkd.in"),
    "indeed": ("indeed.com",),
    "glassdoor": ("glassdoor.com",),
    "wellfound": ("wellfound.com",),
    "greenhouse": ("greenhouse.io",),
    "lever": ("lever.co",),
    "workday": ("myworkdayjobs.com", "workday.com"),
    "jobberman": ("jobberman.com", "jobberman.com.gh"),
    "myjobmag": ("myjobmag.com",),
    "brightermonday": ("brightermonday.co.ke", "brightermonday.co.ug"),
    "google": ("google.com", "careers.google.com"),
    "microsoft": ("microsoft.com",),
    "stripe": ("stripe.com",),
    "moniepoint": ("moniepoint.com",),
    "flutterwave": ("flutterwave.com",),
    "paystack": ("paystack.com",),
    "uba": ("ubagroup.com",),
    "gtbank": ("gtbank.com", "gtcoplc.com"),
    "zenithbank": ("zenithbank.com",),
    "accessbank": ("accessbankplc.com",),
    "firstbank": ("firstbanknigeria.com",),
    "opay": ("opayweb.com",),
    "kuda": ("kuda.com",),
}

_RED_FLAG_RULES: tuple[tuple[re.Pattern[str], int, str], ...] = (
    (
        re.compile(
            r"\b(?:registration|training|processing|screening|application|activation|onboarding)\s+fee\b"
            r"|\bpay\s+(?:a\s+)?(?:small\s+)?fee\b|\bdeposit\s+(?:funds|usdt|crypto|money)\b",
            re.IGNORECASE,
        ),
        40,
        "Requests an upfront fee or deposit — legitimate employers never charge applicants.",
    ),
    (
        re.compile(
            r"\b(?:buy|purchase)\s+(?:your\s+own\s+)?(?:laptop|equipment|software|gift\s*cards?)\b"
            r"|\b(?:cash\s*app|zelle|western\s+union|bitcoin|usdt)\b.{0,40}\b(?:pay|send|deposit|check)\b",
            re.IGNORECASE,
        ),
        35,
        "Mentions equipment purchase, gift cards, or crypto/wire payment transfers.",
    ),
    (
        re.compile(
            r"\b(?:send|provide|submit)\s+(?:your\s+)?(?:bvn|nin|ssn|bank\s+account|atm\s+pin|credit\s+card)\b",
            re.IGNORECASE,
        ),
        40,
        "Asks for sensitive banking or national ID details during application.",
    ),
    (
        re.compile(
            r"\b(?:whatsapp|wa\.me|telegram|t\.me)\b.{0,45}\b(?:apply|message|chat|dm|contact|recruiter|manager|interview)\b"
            r"|\b(?:apply|chat|message|contact)\b.{0,30}\b(?:on|via)\s+(?:whatsapp|telegram)\b",
            re.IGNORECASE,
        ),
        25,
        "Directs applicants to personal WhatsApp or Telegram chats instead of an official portal.",
    ),
    (
        re.compile(
            r"[a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|ymail|protonmail)\.com\b",
            re.IGNORECASE,
        ),
        18,
        "Uses a free personal email address (@gmail/@yahoo) instead of a company domain.",
    ),
    (
        re.compile(
            r"\b(?:earn|make)\s+(?:\$|usd|ngn|₦)?\s*\d[\d,]*\s*(?:daily|per\s+day|a\s+day|weekly)\b"
            r"|\b(?:no\s+experience\s+(?:needed|required)|no\s+interview\s+(?:needed|required)|"
            r"100%\s+guaranteed|instant\s+payout|work\s+2\s+hours\s+a\s+day)\b",
            re.IGNORECASE,
        ),
        28,
        "Contains unrealistic earnings or 'no experience / no interview / instant payout' hype.",
    ),
    (
        re.compile(
            r"\b(?:unusual\s+transaction|account\s+(?:will\s+be\s+)?(?:restricted|suspended|blocked|locked))\b"
            r".{0,80}\b(?:verify\s+your\s+identity|confirm\s+your\s+account|click\s+here)\b"
            r"|\bverify\s+your\s+identity\s+to\s+avoid\s+having\s+your\s+account\s+restricted\b",
            re.IGNORECASE,
        ),
        38,
        "Uses urgent account-restriction / identity-verification phishing language.",
    ),
)

_TECH_DETAIL_RE = re.compile(
    r"\b(?:python|javascript|typescript|react|node|sql|aws|docker|kubernetes|git|api|"
    r"backend|frontend|devops|agile|ci/cd|postgresql|linux|terraform|cloud|analytics)\b",
    re.IGNORECASE,
)


def _host_matches(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == d or host.endswith(f".{d}") for d in domains)


def analyze_job(
    title: str | None = None,
    company: str | None = None,
    summary: str | None = None,
    url: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Score a job listing and return trust_score (0-100), verdict, ML probability, and reasons."""
    title_s = (title or "").strip()
    company_s = (company or "").strip()
    summary_s = (summary or "").strip()
    url_s = (url or "").strip()
    combined_text = " ".join(p for p in (title_s, company_s, summary_s) if p)

    ml_prob = _MODEL.predict_scam_probability(combined_text)

    score = 88
    flags: list[str] = []
    positives: list[str] = []

    # 1. URL / Domain checks
    host = ""
    if url_s:
        try:
            parsed = urlparse(url_s)
            host = (parsed.hostname or "").lower()
            if parsed.scheme == "http":
                score -= 12
                flags.append("Uses unencrypted HTTP instead of HTTPS.")
            elif parsed.scheme == "https":
                positives.append("Uses encrypted HTTPS link.")

            if host:
                try:
                    ipaddress.ip_address(host)
                    score -= 30
                    flags.append("Links directly to a raw IP address instead of a domain.")
                except ValueError:
                    pass

                if _host_matches(host, VERIFIED_ATS_HOSTS):
                    score += 10
                    positives.append(f"Hosted on a verified company or enterprise ATS ({host}).")
                elif _host_matches(host, KNOWN_BOARD_HOSTS):
                    score += 4
                    positives.append(f"Listed on an established job board ({host}).")
                elif _host_matches(host, SUSPICIOUS_URL_HOSTS) or "docs.google.com/forms" in url_s.lower():
                    score -= 22
                    flags.append(f"Uses a URL shortener, chat link, or unverified form ({host}).")

                # Brand-impersonation / lookalike domain check (e.g. linkedin-jobs.xyz)
                for brand, official_domains in IMPERSONATED_BRANDS.items():
                    if brand in host and not _host_matches(host, official_domains):
                        score -= 42
                        flags.append(
                            f"Possible lookalike / impersonation domain ({host} mentions '{brand}' but is not official)."
                        )
                        break

                if any(host.endswith(tld) for tld in HIGH_RISK_TLDS):
                    score -= 22
                    flags.append(f"Uses a high-risk top-level domain ({host}).")
        except ValueError:
            score -= 15
            flags.append("Malformed application URL.")

    if source in ("greenhouse", "ashby", "workable", "lever") and not any("verified company" in p for p in positives):
        score += 8
        positives.append(f"Sourced directly from a company {source.title()} ATS board.")

    # 2. Red-flag pattern rules
    for pattern, penalty, reason in _RED_FLAG_RULES:
        if pattern.search(combined_text):
            score -= penalty
            flags.append(reason)

    # 3. Structural / content quality signals
    if not company_s or company_s.lower() in ("unknown", "confidential", "nigerian employer"):
        score -= 8
        flags.append("Employer name is missing or generic.")

    if _TECH_DETAIL_RE.search(combined_text):
        score += 4
        positives.append("Includes concrete technical skills or engineering terminology.")

    # 4. Blend trained TF-IDF + Logistic Regression text probability
    if ml_prob >= 0.72:
        score -= 26
        flags.append(f"AI text classifier flagged high scam-language similarity ({int(ml_prob * 100)}%).")
    elif ml_prob >= _MODEL.threshold:
        score -= 14
        flags.append(f"AI text classifier detected elevated promotional/scam phrasing ({int(ml_prob * 100)}%).")
    elif ml_prob <= 0.15 and len(combined_text) >= 40:
        score += 4
        positives.append("Language matches legitimate job postings.")

    trust_score = max(0, min(100, int(round(score))))
    if trust_score >= 75:
        verdict = "verified"
    elif trust_score >= 45:
        verdict = "caution"
    else:
        verdict = "suspicious"

    return {
        "trust_score": trust_score,
        "verdict": verdict,
        "ml_probability": ml_prob,
        "flags": flags,
        "positives": positives,
    }


# ---------------------------------------------------------------------------
# 3. SSRF-Safe Live URL Fetcher for User "Paste a Link" Scanner
# ---------------------------------------------------------------------------


def _is_safe_public_url(raw_url: str) -> tuple[bool, str]:
    """Validate http(s) URL and reject localhost / private / link-local IPs (SSRF guard)."""
    try:
        parsed = urlparse(raw_url.strip())
    except ValueError:
        return False, "Invalid URL format."
    if parsed.scheme not in ("http", "https"):
        return False, "Only http:// and https:// URLs are supported."
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "0.0.0.0") or host.endswith(".local"):
        return False, "Local or internal network addresses cannot be scanned."

    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        # DNS couldn't resolve (e.g. offline test or typo) — let requests handle or fail gracefully
        return True, ""

    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False, "Private or internal IP addresses cannot be scanned."
        except ValueError:
            continue
    return True, ""


def fetch_url_content(url: str) -> tuple[str | None, str | None, str | None, str]:
    """Fetch a public job page safely.

    Returns (page_title, extracted_text, note_if_failed, status_code_kind) where
    status_code_kind is one of: 'ok', 'not_found', 'unreachable', 'blocked', 'invalid'.
    """
    ok, err = _is_safe_public_url(url)
    if not ok:
        return None, None, err, "invalid"
    try:
        resp = requests.get(url.strip(), headers=HEADERS, timeout=HTTP_TIMEOUT, allow_redirects=True)
        if resp.status_code in (404, 410):
            return (
                None,
                None,
                f"This link returned HTTP {resp.status_code} (page not found / deleted). Do not trust a dead or fake job URL.",
                "not_found",
            )
        if resp.status_code in (401, 403, 429, 999):
            return (
                None,
                None,
                f"This site blocked automated reading (HTTP {resp.status_code}, e.g. login wall). Paste the job description text below so we can actually scan it.",
                "blocked",
            )
        resp.raise_for_status()
    except requests.ConnectionError:
        return (
            None,
            None,
            "Could not connect to this website (domain may not exist or is unreachable).",
            "unreachable",
        )
    except requests.RequestException as exc:
        return (
            None,
            None,
            f"Could not fetch page automatically ({type(exc).__name__}). Paste the job text below for a full scan.",
            "blocked",
        )

    content_type = (resp.headers.get("Content-Type") or "").lower()
    if "html" not in content_type and "text" not in content_type and "json" not in content_type:
        return None, None, "Link did not return readable HTML or text; only the URL was checked.", "blocked"

    soup = BeautifulSoup(resp.text[:200_000], "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()[:6000]
    return title, text or None, None, "ok"


def analyze_submission(url: str | None = None, text: str | None = None) -> dict[str, Any]:
    """Analyze a user-pasted URL and/or raw job text."""
    url_s = (url or "").strip()
    text_s = (text or "").strip()
    fetched_title: str | None = None
    fetch_note: str | None = None
    fetch_status = "none"

    combined_body = text_s
    if url_s:
        fetched_title, fetched_text, fetch_note, fetch_status = fetch_url_content(url_s)
        if fetched_text and not combined_body:
            combined_body = fetched_text
        elif fetched_text and combined_body:
            combined_body = f"{combined_body}\n{fetched_text[:2500]}"

    result = analyze_job(
        title=fetched_title,
        company=None,
        summary=combined_body,
        url=url_s or None,
    )

    # Penalize dead / unreachable / invalid URLs and never mark unverified links as 'verified'
    score = result["trust_score"]
    if fetch_status == "not_found":
        score = min(score - 45, 35)
        result["flags"].insert(0, "Job URL returned 404 / Not Found — link is fake, broken, or expired.")
    elif fetch_status == "unreachable":
        score = min(score - 45, 30)
        result["flags"].insert(0, "Website could not be reached — domain may be fake or offline.")
    elif fetch_status == "invalid":
        score = min(score - 40, 35)
        result["flags"].insert(0, fetch_note or "Invalid or unsafe URL.")
    elif fetch_status == "blocked" and not text_s:
        score = min(score, 58)
        result["flags"].insert(
            0,
            "Could not read the page (site blocked automated access or requires login) — paste the job description to verify it.",
        )

    score = max(0, min(100, int(round(score))))
    result["trust_score"] = score
    result["verdict"] = "verified" if score >= 75 else ("caution" if score >= 45 else "suspicious")
    result["fetched_title"] = fetched_title
    result["fetch_note"] = fetch_note
    return result
