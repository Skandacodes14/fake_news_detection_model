"""Text preprocessing for the fake news verification pipeline.

Provides :func:`preprocess_claim`, which normalizes a user-submitted claim into a
cleaned claim and a retrieval-optimized search query.  Both outputs are consumed
by :func:`main.run_verification_pipeline`:

    cleaned_claim = prep_result.get("cleaned_claim", claim)
    search_query  = prep_result.get("query", cleaned_claim)

The module preserves negations, dates, numbers, and the original meaning of the
claim while producing a shorter, keyword-focused query for the retrieval stage.
No external NLP libraries are required — only the Python standard library.
"""

from __future__ import annotations

import re
from typing import Any


def preprocess_claim(claim: str) -> dict:
    """Normalize a user claim for retrieval.

    Parameters
    ----------
    claim : str
        Raw user-submitted claim text.

    Returns
    -------
    dict
        Dictionary with keys ``cleaned_claim`` and ``query``.  Both values are
        strings.  ``cleaned_claim`` is whitespace-normalized and safe for
        downstream NLI.  ``query`` is a retrieval-optimized subset that keeps
        negations, dates, numbers, and key entities while dropping most
        stopwords.
    """
    if not isinstance(claim, str):
        claim = str(claim)

    # 1. Whitespace normalization + strip (same rule used by VerifyRequest validator)
    cleaned = " ".join(claim.strip().split())

    if not cleaned:
        return {"cleaned_claim": "", "query": ""}

    # 2. Build retrieval-focused query preserving meaning-critical tokens
    query = _build_search_query(cleaned)

    return {"cleaned_claim": cleaned, "query": query}


def _build_search_query(claim: str) -> str:
    """Build a retrieval-focused search query from the cleaned claim.

    Keeps negations, dates, numbers, and capitalised entities while removing
    most stopwords.  The result is capped at ~30 tokens to stay effective for
    NewsAPI / semantic retrieval.
    """
    # --- Extract meaning-critical spans before stopword filtering ----------------
    date_pattern = re.compile(
        r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b"
        r"|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"
        r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b",
        re.IGNORECASE,
    )
    dates = date_pattern.findall(claim)

    number_pattern = re.compile(
        r"\b\d+(?:\.\d+)?\s?(?:percent|%|million|billion|thousand|lakh|crore)?\b",
        re.IGNORECASE,
    )
    numbers = number_pattern.findall(claim)

    # --- Stopword removal (negations are kept) -----------------------------------
    stopwords = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "to", "of", "in", "on", "at", "by",
        "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "from", "up", "down",
        "out", "off", "over", "under", "again", "further", "then", "once",
        "here", "there", "when", "where", "why", "how", "all", "each", "few",
        "more", "most", "other", "some", "such", "nor", "only",
        "own", "same", "so", "than", "too", "very", "just", "now",
    }
    negations = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nowhere"}

    filtered_words: list[str] = []
    for word in claim.split():
        # Strip leading/trailing punctuation for stopword comparison
        core = re.sub(r"^[^\w\s]+|[^\w\s]+$", "", word).lower()
        if core in stopwords and core not in negations:
            continue
        filtered_words.append(word)

    query = " ".join(filtered_words)

    # --- Append dates and numbers if not already present -------------------------
    for date in dates:
        if date not in query:
            query = f"{query} {date}".strip()
    for number in numbers:
        if number not in query:
            query = f"{query} {number}".strip()

    # --- Cap query length for retrieval ------------------------------------------
    query_words = query.split()
    if len(query_words) > 30:
        query = " ".join(query_words[:30])

    return query.strip()


# ---------------------------------------------------------------------------
# Convenience alias for backward compatibility if needed elsewhere.
# ---------------------------------------------------------------------------
clean_claim = preprocess_claim  # noqa: F841
