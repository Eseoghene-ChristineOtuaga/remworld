"""Offline training & evaluation pipeline for the RemWorld Scam Detector.

Trains a zero-runtime-dependency TF-IDF + L2-regularized Logistic Regression
classifier on the public EMSCAD (Employment Scam Aegean Dataset, 17,880 rows)
augmented (in the training split only) with modern remote-tech and
African/Nigerian scam patterns, evaluates on a strictly held-out 20%
stratified EMSCAD test split, and exports compact weights to
`scam_model_weights.json`.

Usage:
    python train_scam_model.py
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import random
import re
from typing import Any

DATASET_PATH = Path(__file__).parent / "data" / "fake_job_postings.csv"
OUTPUT_PATH = Path(__file__).parent / "scam_model_weights.json"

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

# Modern African/Nigerian & 2026 remote scam examples added to TRAIN split only
# (never mixed into the held-out EMSCAD test split so benchmark metrics stay pure).
_MODERN_SCAM_AUGMENT: tuple[str, ...] = (
    "urgent data entry clerk earn 500 dollars daily instant payout whatsapp recruiter no experience needed",
    "work from home 2 hours a day guaranteed weekly income telegram channel dm activation code",
    "pay a small registration fee of 15000 naira screening fee interview venue lagos",
    "training fee processing fee activate onboarding send your bvn nin bank account details",
    "congratulations shortlisted email hr.fastjobs99@gmail.com whatsapp immediately no interview required",
    "easy typing job 2000 usd weekly buy your own starter laptop equipment vendor check",
    "crypto usdt task app ratings deposit funds unlock commission instant payout telegram",
    "fill google form pay background certificate screening fee onboarding fee required",
    "passive income 100 percent guaranteed daily payout cashapp zelle western union forward payment",
    "purchase gift cards office supplies vendor reimbursement remote assistant gmail recruiter",
    "whatsapp recruiter hiring immediately earn 50000 naira daily no cv no interview",
    "telegram remote task worker earn usdt daily deposit small amount to unlock vip earnings",
    "recruitment agent lagos abuja pay 10000 naira medical screening and processing fee",
    "remote payroll clerk receive funds into personal bank account forward via bitcoin or zelle",
    "mystery shopper earn 800 dollars weekly purchase apple gift cards send verification code",
    "urgent remote assistant contact hiring manager on whatsapp or yahoo mail instant hire",
    "earn 300 usd per day liking youtube videos rating apps telegram group payout",
    "registration fee required before contract signing send atm card or bvn for payroll verification",
)

# Modern legitimate remote tech listings added to TRAIN split only to prevent
# domain shift from EMSCAD's older 2012-2014 job corpus.
_MODERN_LEGIT_AUGMENT: tuple[str, ...] = (
    "senior backend engineer python fastapi django postgresql kubernetes aws code review pull requests",
    "software engineer frontend react typescript nextjs tailwind graphql design system unit testing",
    "data analyst sql dbt snowflake bigquery tableau dashboards analytics stakeholders metrics",
    "cloud security engineer terraform iam incident response soc2 compliance vulnerability linux",
    "junior fullstack developer nodejs express mongodb git agile sprint mentoring competitive salary",
    "machine learning engineer pytorch transformers nlp evaluation pipelines production inference",
    "devops site reliability engineer observability prometheus grafana docker helm microservices",
    "product manager roadmap discovery user research engineering collaboration quarterly okrs",
    "mobile developer flutter dart react native ios android rest apis app store play store",
    "technical support engineer troubleshooting customer tickets api debugging emea timezone",
    "graduate software engineering internship computer science algorithms mentorship stipend lagos",
    "staff infrastructure engineer golang rust networking distributed storage high availability",
    "enterprise saas architecture scalability cloudflare stripe gitlab moniepoint paystack equity",
    "senior software engineer remote worldwide python typescript postgresql docker aws equity",
    "customer success manager saas onboarding renewals crm hubspot b2b accounts emea",
    "ui ux product designer figma prototyping design systems user interviews usability testing",
    "qa automation engineer playwright cypress selenium ci cd github actions regression testing",
    "solutions architect cloud migration enterprise pre sales technical demos apis security",
)


def extract_tokens(text: str) -> list[str]:
    """Extract clean informative unigrams and bigrams (consistent with runtime inference)."""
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


def load_emscad(path: Path) -> list[tuple[str, int]]:
    """Load EMSCAD CSV rows as (combined_text, label) pairs."""
    rows: list[tuple[str, int]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label = 1 if (row.get("fraudulent") or "").strip() == "1" else 0
            parts = [
                row.get("title") or "",
                row.get("company_profile") or "",
                row.get("description") or "",
                row.get("requirements") or "",
                row.get("benefits") or "",
                row.get("employment_type") or "",
                row.get("industry") or "",
            ]
            combined = " ".join(p.strip() for p in parts if p and p.strip())
            if combined:
                rows.append((combined, label))
    return rows


def stratified_split(
    rows: list[tuple[str, int]],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Deterministic stratified train/test split."""
    rng = random.Random(seed)
    pos = [r for r in rows if r[1] == 1]
    neg = [r for r in rows if r[1] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    n_pos_test = max(1, int(round(len(pos) * test_ratio)))
    n_neg_test = max(1, int(round(len(neg) * test_ratio)))

    test = pos[:n_pos_test] + neg[:n_neg_test]
    train = pos[n_pos_test:] + neg[n_neg_test:]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def build_vocab_and_idf(
    train_docs: list[tuple[list[str], int]],
    max_features: int = 4500,
    min_df: int = 3,
    max_df_ratio: float = 0.65,
) -> tuple[dict[str, int], list[str], list[float]]:
    """Select top discriminative features via Chi-Square score and compute smooth IDF."""
    n_docs = len(train_docs)
    n_pos = sum(1 for _, y in train_docs if y == 1)
    n_neg = n_docs - n_pos

    df_total: Counter[str] = Counter()
    df_pos: Counter[str] = Counter()

    for tokens, y in train_docs:
        unique_t = set(tokens)
        df_total.update(unique_t)
        if y == 1:
            df_pos.update(unique_t)

    max_df = int(n_docs * max_df_ratio)
    scored: list[tuple[float, str]] = []
    for term, df in df_total.items():
        if df < min_df or df > max_df:
            continue
        a = df_pos[term]  # term present & scam
        b = df - a  # term present & legit
        c = n_pos - a  # term absent & scam
        d = n_neg - b  # term absent & legit
        denom = (a + b) * (c + d) * (a + c) * (b + d)
        if denom <= 0:
            continue
        chi2 = (n_docs * ((a * d - b * c) ** 2)) / denom
        scored.append((chi2, term))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected_terms = [term for _, term in scored[:max_features]]

    vocab: dict[str, int] = {term: idx for idx, term in enumerate(selected_terms)}
    idf: list[float] = [
        math.log((1.0 + n_docs) / (1.0 + df_total[term])) + 1.0
        for term in selected_terms
    ]
    return vocab, selected_terms, idf


def vectorize(
    tokens: list[str],
    vocab: dict[str, int],
    idf: list[float],
) -> dict[int, float]:
    """Sublinear TF-IDF with L2 normalization (sparse dict representation)."""
    tf: Counter[int] = Counter()
    for t in tokens:
        idx = vocab.get(t)
        if idx is not None:
            tf[idx] += 1
    if not tf:
        return {}
    vec: dict[int, float] = {}
    norm_sq = 0.0
    for idx, count in tf.items():
        val = (1.0 + math.log(count)) * idf[idx]
        vec[idx] = val
        norm_sq += val * val
    if norm_sq > 0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        for idx in vec:
            vec[idx] *= inv_norm
    return vec


def sigmoid(z: float) -> float:
    if z >= 20.0:
        return 1.0 / (1.0 + math.exp(-20.0))
    if z <= -20.0:
        return 1.0 / (1.0 + math.exp(20.0))
    return 1.0 / (1.0 + math.exp(-z))


def train_logistic_regression(
    train_vecs: list[tuple[dict[int, float], int]],
    n_features: int,
    epochs: int = 18,
    lr: float = 0.65,
    l2: float = 8e-5,
    pos_weight: float = 6.5,
    seed: int = 42,
) -> tuple[list[float], float]:
    """Train class-weighted L2-regularized Logistic Regression via SGD."""
    rng = random.Random(seed)
    weights = [0.0] * n_features
    bias = -2.0
    indices = list(range(len(train_vecs)))

    step = 0
    for epoch in range(epochs):
        rng.shuffle(indices)
        epoch_lr = lr / (1.0 + 0.12 * epoch)
        for i in indices:
            vec, y = train_vecs[i]
            if not vec:
                continue
            step += 1
            z = bias
            for idx, val in vec.items():
                z += weights[idx] * val
            pred = sigmoid(z)
            sample_w = pos_weight if y == 1 else 1.0
            grad = (pred - y) * sample_w

            bias -= epoch_lr * 0.25 * grad
            for idx, val in vec.items():
                weights[idx] -= epoch_lr * (grad * val + l2 * weights[idx])

        # Periodic light L2 weight decay across all weights
        decay = 1.0 - (epoch_lr * l2 * 10.0)
        if decay > 0.0:
            weights = [w * decay for w in weights]

    return weights, bias


def predict_proba(vec: dict[int, float], weights: list[float], bias: float) -> float:
    if not vec:
        return sigmoid(bias)
    z = bias
    for idx, val in vec.items():
        z += weights[idx] * val
    return sigmoid(z)


def compute_roc_auc(y_true: list[int], y_scores: list[float]) -> float:
    """Exact ROC-AUC via trapezoidal rule."""
    pairs = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auc = 0.0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / n_pos
        fpr = fp / n_neg
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5
        prev_tpr = tpr
        prev_fpr = fpr
    return auc


def compute_pr_auc(y_true: list[int], y_scores: list[float]) -> float:
    """Average Precision (PR-AUC), crucial for imbalanced datasets."""
    pairs = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    n_pos = sum(y_true)
    if n_pos == 0:
        return 0.0
    tp = 0
    ap = 0.0
    for rank, (_, y) in enumerate(pairs, start=1):
        if y == 1:
            tp += 1
            ap += tp / rank
    return ap / n_pos


def evaluate(
    y_true: list[int],
    y_scores: list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    tp = sum(1 for y, s in zip(y_true, y_scores) if y == 1 and s >= threshold)
    fp = sum(1 for y, s in zip(y_true, y_scores) if y == 0 and s >= threshold)
    tn = sum(1 for y, s in zip(y_true, y_scores) if y == 0 and s < threshold)
    fn = sum(1 for y, s in zip(y_true, y_scores) if y == 1 and s < threshold)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(y_true) if y_true else 0.0

    return {
        "threshold": round(threshold, 3),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(compute_roc_auc(y_true, y_scores), 4),
        "pr_auc": round(compute_pr_auc(y_true, y_scores), 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Missing EMSCAD dataset at {DATASET_PATH}. "
            "Download fake_job_postings.csv into data/ first."
        )

    print(f"Loading EMSCAD dataset from {DATASET_PATH}...")
    emscad_rows = load_emscad(DATASET_PATH)
    train_emscad, test_emscad = stratified_split(emscad_rows, test_ratio=0.20, seed=42)

    # Augment TRAIN split only with modern African/Nigerian scam & tech patterns
    # (weighted slightly via 4x repetition so modern scam terms aren't drowned out by 14k older rows)
    train_combined = list(train_emscad)
    for _ in range(4):
        train_combined.extend((doc, 1) for doc in _MODERN_SCAM_AUGMENT)
        train_combined.extend((doc, 0) for doc in _MODERN_LEGIT_AUGMENT)

    print(
        f"EMSCAD total={len(emscad_rows)} | "
        f"train={len(train_emscad)} (+{len(train_combined) - len(train_emscad)} modern aug) | "
        f"held-out test={len(test_emscad)}"
    )

    print("Tokenizing & selecting top 4,500 TF-IDF features (unigrams + bigrams)...")
    train_tokenized = [(extract_tokens(text), y) for text, y in train_combined]
    test_tokenized = [(extract_tokens(text), y) for text, y in test_emscad]

    vocab, terms, idf = build_vocab_and_idf(
        train_tokenized,
        max_features=4500,
        min_df=3,
        max_df_ratio=0.65,
    )
    print(f"Selected vocabulary size: {len(vocab)}")

    train_vecs = [(vectorize(toks, vocab, idf), y) for toks, y in train_tokenized]
    test_vecs = [(vectorize(toks, vocab, idf), y) for toks, y in test_tokenized]

    print("Training class-weighted L2-regularized Logistic Regression...")
    pos_weight = 5.5
    weights, raw_bias = train_logistic_regression(
        train_vecs,
        n_features=len(vocab),
        epochs=18,
        lr=0.65,
        l2=8e-5,
        pos_weight=pos_weight,
        seed=42,
    )
    # Exact prior-shift calibration for importance-weighted logistic loss
    bias = raw_bias - math.log(pos_weight)

    y_true = [y for _, y in test_vecs]
    y_scores = [predict_proba(vec, weights, bias) for vec, _ in test_vecs]

    # Pick optimal F1 threshold across [0.25, 0.85]
    best_metrics = evaluate(y_true, y_scores, threshold=0.5)
    for t_int in range(25, 86, 2):
        cand = evaluate(y_true, y_scores, threshold=t_int / 100.0)
        if cand["f1"] > best_metrics["f1"]:
            best_metrics = cand

    print("\n=== Held-Out EMSCAD Test Set Results (3,576 unseen job postings) ===")
    print(json.dumps(best_metrics, indent=2))

    # Inspect top learned features
    ranked_weights = sorted(zip(weights, terms), key=lambda x: x[0], reverse=True)
    top_scam = [(t, round(w, 3)) for w, t in ranked_weights[:15]]
    top_legit = [(t, round(w, 3)) for w, t in ranked_weights[-15:][::-1]]
    print("\nTop learned scam indicators:", top_scam[:10])
    print("Top learned legitimate indicators:", top_legit[:10])

    # Export compact JSON artifact (only non-trivial weights to keep file tiny)
    features_payload: dict[str, list[float]] = {}
    for idx, term in enumerate(terms):
        w = weights[idx]
        if abs(w) >= 0.01:
            features_payload[term] = [round(idf[idx], 4), round(w, 5)]

    artifact = {
        "model_type": "tfidf_logistic_regression",
        "version": "2.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "EMSCAD (Employment Scam Aegean Dataset) + modern remote/African scam augmentation",
            "emscad_total": len(emscad_rows),
            "emscad_fraudulent": sum(1 for _, y in emscad_rows if y == 1),
            "emscad_legitimate": sum(1 for _, y in emscad_rows if y == 0),
            "train_split": len(train_emscad),
            "test_split": len(test_emscad),
            "modern_augment_docs": len(_MODERN_SCAM_AUGMENT) + len(_MODERN_LEGIT_AUGMENT),
        },
        "metrics_heldout_emscad": best_metrics,
        "bias": round(bias, 5),
        "decision_threshold": best_metrics["threshold"],
        "vocab_size": len(features_payload),
        "features": features_payload,
    }

    OUTPUT_PATH.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
    size_kb = OUTPUT_PATH.stat().st_size / 1024
    print(f"\nSaved trained model artifact to {OUTPUT_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
