# remWorld

**Remote and local tech jobs for everyone** — aggregated from 19 global and regional job boards with a built-in **Scam & Trust Shield**.

Live app: **[remworld.vercel.app](https://remworld.vercel.app)**

## Features

- **19-source job aggregation** — Automated every 4 hours via GitHub Actions with cross-board deduplication, ATS closed-job sync, dead-link sweeping, and 30-day expiry pruning.
- **Scam & Trust Shield** — Built-in Naive Bayes text classifier + URL/domain rules (lookalike detection, dead-link checks, upfront-fee and phishing pattern detection) to score listings and scan user-pasted links or recruiter messages.
- **Zero-login job workspace** — Filter by role, level, recency, location, platform, or custom tags; track applications (`Saved`, `Applied`, `Interview`, `Offer`), checklists, and private notes stored locally on your device.
- **Fast & accessible UI** — Colour/Mono and Light/Dark themes, responsive single-row layout, and GZip-compressed REST API.

## Tech Stack

- **Backend:** Python, FastAPI, Pydantic, Uvicorn
- **Database:** PostgreSQL (Supabase) in production, SQLite locally
- **Frontend:** Vanilla HTML, CSS, JavaScript
- **Automation & Hosting:** Vercel (Fluid Compute) + GitHub Actions

## Local Development

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

python scraper.py          # populate local jobs.db
uvicorn app:app --reload   # http://127.0.0.1:8000
pytest                     # run test suite
```
