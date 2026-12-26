# Software Requirements Specification (SRS)
**Project:** Tech Job Hub — 5-Source ETL Aggregator, REST API & Telegram Broadcaster  
**Version:** 1.1  
**Owner:** Lead Engineer  

## 1. System Overview
Tech Job Hub is a 3-tier automated job aggregation and distribution system. It extracts software, data, AI, and entry-level tech listings from 5 distinct public sources, deduplicates them in SQLite, broadcasts real-time alerts to a Telegram channel, and exposes a filterable REST API powering a web search interface.

## 2. Functional Requirements

### FR-1: 5-Source ETL Ingestion (`scraper.py`)
- **FR-1.1:** Extract listings from 5 isolated source adapters:
  1. **Remote OK (`remoteok`):** Public JSON API (`https://remoteok.com`).
  2. **Jobicy (`jobicy`):** Public JSON API (`https://jobicy.com`).
  3. **OpenTrain AI (`opentrain`):** Public JSON feed (`https://opentrain.ai`).
  4. **Greenhouse Direct Boards (`greenhouse`):** Public board API (`https://greenhouse.io{company}/jobs`) configured via a company slug list (e.g., `["gitlab", "moniepoint", "stripe", "cloudflare"]`).
  5. **MyJobMag Nigeria (`myjobmag`):** Public HTML listings (`https://myjobmag.com`) parsed with `BeautifulSoup`.
  6. **Jobberman (`jobberman`):** Public HTML Software & Data listings for Nigeria (`jobberman.com`) and Ghana (`jobberman.com.gh`).
  7. **BrighterMonday (`brightermonday`):** Public HTML Software & Data listings for Kenya (`brightermonday.co.ke`).
  8. **Remotive (`remotive`):** Public JSON API (`https://remotive.com/api/remote-jobs`).
  9. **GlobalJobList (`globaljoblist`):** Public HTML international & African opportunity listings (`https://globaljoblist.com`).
  10. **HotNigerianJobs (`hotnigerianjobs`):** Public HTML Nigerian job listings (`https://www.hotnigerianjobs.com`).
- **FR-1.2:** Normalize all records into a unified dictionary:
  `{"job_id", "title", "company", "location", "tags", "source", "url", "posted_at", "eligibility", "salary", "summary", "trust_score", "trust_verdict"}`.
- **FR-1.3:** Prefix every `job_id` with `{source}_` (e.g., `remoteok_10492`, `myjobmag_abc12`) to eliminate primary-key collisions across platforms.
- **FR-1.4:** Filter incoming listings against target CS/tech keywords (`python`, `junior`, `entry`, `graduate`, `intern`, `developer`, `engineer`, `data`, `backend`, `frontend`, `analyst`, `ai`, `cloud`, `security`) except curated tech-only feeds where all roles qualify.
- **FR-1.5:** Enforce idempotency using `INSERT OR IGNORE` on `job_id`.

### FR-2: Telegram Notification Worker (`scraper.py`)
- **FR-2.1:** Query SQLite for unposted rows (`WHERE posted_to_tg = 0 LIMIT 10`) per run to respect Telegram rate limits and avoid channel spam.
- **FR-2.2:** Post formatted Markdown job cards via `https://telegram.org<TOKEN>/sendMessage` displaying Role, Company, Location, Source badge, Tags, and direct Apply URL.
- **FR-2.3:** Set `posted_to_tg = 1` immediately upon receiving an HTTP 200 response from Telegram.

### FR-3: Filterable REST API (`app.py`)
- **FR-3.1:** `GET /api/jobs` — Accept optional query parameters:
  - `q` (string): Case-insensitive substring match across `title`, `company`, or `tags`.
  - `location` (string): Case-insensitive substring match against `location`.
  - `source` (string): Exact case-insensitive match against `source` (`remoteok`, `jobicy`, `opentrain`, `greenhouse`, `myjobmag`, `jobberman`, `brightermonday`, `remotive`, `globaljoblist`, `hotnigerianjobs`).
  - `eligibility` (string): Optional Africa-eligibility filter (`africa_friendly` for `africa_local` + `worldwide` + `emea`, or exact value `africa_local`, `worldwide`, `emea`, `restricted`).
- **FR-3.2:** Return HTTP 200 JSON payload:
  `{"count": <int>, "sources": ["remoteok", "jobicy", "opentrain", "greenhouse", "myjobmag", "jobberman", "brightermonday", "remotive", "globaljoblist", "hotnigerianjobs"], "jobs": [...]}`.
- **FR-3.3:** `GET /api/health` — Return `{"status": "ok"}`.
- **FR-3.4:** `POST /api/check-job` — Accept `{"url": "...", "text": "..."}` and return Scam & Trust Shield analysis (`trust_score`, `verdict`, `ml_probability`, `flags`, `positives`, `fetched_title`, `fetch_note`).
- **FR-3.5:** Auto-generate interactive Swagger documentation at `/docs`.

### FR-4: Web Search Interface (`static/index.html`)
- **FR-4.1:** Serve single-page Tailwind CSS search interface at `GET /`.
- **FR-4.2:** Provide three interactive filter controls wired to `/api/jobs`:
  1. Keyword search input (`q`) with 300ms input debounce.
  2. Location filter input (`location`).
  3. Platform dropdown selector (`source`) with `All Platforms` plus all 5 sources.
- **FR-4.3:** Render job cards showing Title, Company, Location, Source badge, Africa-eligibility badge, Salary (when available), relative posted date (e.g., `1 day ago`), Tags, Save/Track toggle, slide-over Detail Drawer, and direct external Apply link.

## 3. Non-Functional Requirements
- **Fault Isolation:** Each of the 5 adapters in `scraper.py` must run inside its own `try/except` block so network errors or HTML structure changes on one platform never halt the remaining 4 sources.
- **Security:** Load `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHANNEL_ID` strictly from `.env` via `python-dotenv`. Exclude `.env` and `jobs.db` (optional) in `.gitignore`.
- **Politeness:** Include a descriptive `User-Agent` header on all HTTP requests and `time.sleep(1.5)` between Telegram broadcasts.

## 4. Directory Structure
```text
job-hub/
├── CLAUDE.md
├── REQUIREMENTS.md
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── database.py
├── scraper.py
├── app.py
├── static/
│   └── index.html
└── tests/
    ├── test_database.py
    └── test_api.py
```

## 5. Acceptance Criteria
- [ ] `pytest` passes 100% of unit and API filter tests (`q`, `location`, `source`).
- [ ] Running `python scraper.py` ingests jobs across available sources without crashing if one source times out.
- [ ] Running `python scraper.py` a second time inserts `0` duplicate rows and sends `0` duplicate Telegram alerts.
- [ ] Filtering on `http://127.0.0.1:8000` dynamically updates results by keyword, location, and job platform.
