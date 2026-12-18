"""Verdict aggregation for the fake news verification pipeline.

Provides :func:`aggregate_verdict`, which combines NLI-scored evidence into a
single final verdict consumed by :func:`main.run_verification_pipeline`.

Design decisions
----------------
* Weighted stance scoring: reliability * similarity_score * stance_confidence.
* Independent sources: same-domain sources are de-emphasised.
* Deterministic thresholds: verdict boundaries are configurable constants.
* All four verdicts matching app.schemas.VerdictLabel.
* No external NLP libraries: pure Python + standard library only.
"""

from __future__ import annotations

from typing import Any

MIN_TOTAL_WEIGHT = 0.15
DOMINANCE_MARGIN = 0.10
STANCE_PRESENCE_THRESHOLD = 0.05
MIN_CONFIDENCE = 0.05
MAX_CONFIDENCE = 0.99
INSUFFICIENT_CONFIDENCE = 0.30


def _domain_of(url: str) -> str:
    try:
        from urllib.parse import urlparse
        host = urlparse(url).netloc.lower()
    except Exception:
        host = (url or "").lower()
    parts = host.split(".")
    if len(parts) > 2 and parts[0] == "www":
        parts = parts[1:]
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host


def _recency_factor(published_at: str | None) -> float:
    if not published_at:
        return 0.75
    try:
        from datetime import datetime, timezone
        import math
        dt_str = published_at.replace("Z", "+00:00")
        dt = datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        age_days = (now - dt).total_seconds() / 86400.0
        return max(0.5, min(1.0, math.exp(-age_days / 90.0)))
    except Exception:
        return 0.75


def aggregate_verdict(claim: str, scored_evidence: list[dict]) -> dict:
    if not scored_evidence:
        return {
            "verdict": "Insufficient Evidence",
            "confidence": INSUFFICIENT_CONFIDENCE,
            "summary": "No evidence articles were retrieved for this claim.",
            "sources": [],
        }

    stance_weights: dict[str, float] = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
    domain_weights: dict[str, float] = {}
    source_details: list[dict] = []

    for item in scored_evidence:
        stance = str(item.get("stance", "neutral")).lower()
        if stance not in stance_weights:
            stance = "neutral"

        stance_conf = float(item.get("stance_confidence", 0.0) or 0.0)
        similarity = float(item.get("similarity_score", 0.0) or 0.0)
        reliability = float(item.get("reliability", 0.5) or 0.5)
        recency = _recency_factor(item.get("published_at"))

        domain = _domain_of(item.get("url", ""))
        domain_count = domain_weights.get(domain, 0) + 1
        domain_weights[domain] = domain_count
        diversity_penalty = 1.0 / domain_count

        weight = reliability * similarity * stance_conf * recency * diversity_penalty
        stance_weights[stance] += weight

        source_details.append(
            {
                "title": item.get("title", "Untitled"),
                "snippet": item.get("snippet", ""),
                "publisher": item.get("publisher", "Unknown"),
                "published_at": item.get("published_at"),
                "url": item.get("url", ""),
                "reliability": round(reliability, 4),
                "similarity_score": round(similarity, 4),
                "stance": stance,
                "stance_confidence": round(stance_conf, 4),
            }
        )

    total_weight = sum(stance_weights.values())

    if total_weight < MIN_TOTAL_WEIGHT:
        verdict = "Insufficient Evidence"
        confidence = min(INSUFFICIENT_CONFIDENCE, total_weight * 2 + 0.1)
        confidence = max(MIN_CONFIDENCE, min(MAX_CONFIDENCE, confidence))
        summary = (
            f"Retrieved {len(scored_evidence)} source(s), but the combined "
            "evidence weight is too weak to reach a supported or contradicted "
            "verdict."
        )
    else:
        ranked = sorted(stance_weights.items(), key=lambda x: x[1], reverse=True)
        top_stance, top_weight = ranked[0]
        second_stance, second_weight = ranked[1]

        top_share = top_weight / total_weight if total_weight > 0 else 0.0
        margin = top_weight - second_weight

        has_conflict = (
            second_weight >= STANCE_PRESENCE_THRESHOLD
            and margin < DOMINANCE_MARGIN
            and top_stance in ("entailment", "contradiction")
            and second_stance in ("entailment", "contradiction")
        )

        if has_conflict:
            verdict = "Conflicting Evidence"
            confidence = 0.5 + 0.3 * top_share
            confidence = max(MIN_CONFIDENCE, min(MAX_CONFIDENCE, confidence))
            summary = (
                f"Evidence is mixed: {len(scored_evidence)} source(s) show both "
                f"supporting ({stance_weights['entailment']:.2f} weight) and "
                f"contradicting ({stance_weights['contradiction']:.2f} weight) "
                "signals, with no clear majority."
            )
        elif top_stance == "entailment" and top_share >= 0.55:
            verdict = "Supported"
            confidence = min(MAX_CONFIDENCE, 0.5 + 0.4 * top_share)
            confidence = max(MIN_CONFIDENCE, confidence)
            summary = (
                f"{len(scored_evidence)} source(s) collectively support this "
                "claim, with the strongest agreement from reliable publishers."
            )
        elif top_stance == "contradiction" and top_share >= 0.55:
            verdict = "Contradicted"
            confidence = min(MAX_CONFIDENCE, 0.5 + 0.4 * top_share)
            confidence = max(MIN_CONFIDENCE, confidence)
            summary = (
                f"{len(scored_evidence)} source(s) collectively contradict this "
                "claim, with the strongest disagreement from reliable publishers."
            )
        else:
            verdict = "Insufficient Evidence"
            confidence = min(INSUFFICIENT_CONFIDENCE, 0.4 + 0.2 * top_share)
            confidence = max(MIN_CONFIDENCE, confidence)
            summary = (
                f"Retrieved {len(scored_evidence)} source(s), but the evidence "
                "is too weak or mixed to reach a supported or contradicted "
                "verdict."
            )

    return {
        "verdict": verdict,
        "confidence": round(confidence, 4),
        "summary": summary,
        "sources": source_details,
    }
