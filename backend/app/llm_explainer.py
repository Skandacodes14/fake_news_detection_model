"""Optional Gemini LLM integration for generating a concise evidence-grounded explanation."""

import logging
import os
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _format_sources_for_prompt(sources: list[Any], limit: int = 5) -> str:
    """Format top retrieved sources into compact bullet lines for the LLM prompt."""
    lines: list[str] = []
    for idx, src in enumerate(sources[:limit], start=1):
        if isinstance(src, dict):
            title = src.get("title", "")
            publisher = src.get("publisher", "Unknown")
            stance = src.get("stance", "neutral")
            snippet = src.get("snippet", "")
        else:
            title = getattr(src, "title", "")
            publisher = getattr(src, "publisher", "Unknown")
            stance = getattr(src, "stance", "neutral")
            stance = stance.value if hasattr(stance, "value") else str(stance)
            snippet = getattr(src, "snippet", "")
        lines.append(
            f"{idx}. [{stance}] {publisher} — {title}: {snippet[:260]}"
        )
    return "\n".join(lines) if lines else "No external articles were retrieved."


def generate_llm_analysis(
    claim: str,
    verdict: Any,
    confidence: float,
    summary: str,
    sources: list[Any],
    timeout_seconds: float = 12.0,
) -> Optional[str]:
    """Call Google Gemini API to produce a short, evidence-grounded explanation.

    Returns None when GEMINI_API_KEY is not configured or if the API call fails,
    so the core NLI verification pipeline remains resilient.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    verdict_str = verdict.value if hasattr(verdict, "value") else str(verdict)
    evidence_block = _format_sources_for_prompt(sources)

    prompt = (
        "You are a neutral fact-checking assistant. Based ONLY on the claim, "
        "the NLI pipeline verdict, and the retrieved news snippets below, write a "
        "clear, concise 2-3 sentence explanation for a general reader.\n\n"
        f"Claim: {claim}\n"
        f"Pipeline Verdict: {verdict_str} (confidence: {confidence:.0%})\n"
        f"Pipeline Summary: {summary}\n"
        f"Retrieved Evidence:\n{evidence_block}\n\n"
        "Response:"
    )

    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 220},
    }

    try:
        resp = httpx.post(
            url,
            params={"key": api_key},
            json=payload,
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts).strip()
        return text or None
    except Exception as exc:
        logger.warning("Gemini LLM analysis failed (continuing without it): %s", exc)
        return None
