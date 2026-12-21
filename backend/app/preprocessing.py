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

import html
from html.parser import HTMLParser
import re
from typing import Any
from urllib.parse import urlparse
import urllib.request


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

    # 1b. If the user submitted a news article URL, extract its headline/claim
    # without altering normal text-claim behavior.
    if _is_url(cleaned):
        cleaned = _extract_claim_from_url(cleaned)

    # 2. Build retrieval-focused query preserving meaning-critical tokens
    query = _build_search_query(cleaned)
    fallback_query = _build_fallback_query(cleaned, query)
    queries: list[str] = []
    for candidate in (query, fallback_query, cleaned):
        candidate = candidate.strip()
        if candidate and candidate not in queries:
            queries.append(candidate)

    return {
        "cleaned_claim": cleaned,
        "query": query,
        "fallback_query": fallback_query,
        "queries": queries,
    }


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


def _build_fallback_query(claim: str, primary_query: str) -> str:
    """Build a short 2-4 keyword entity query for when the primary query is too strict."""
    negations = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nowhere"}
    hyperbolic = {"forever", "always", "every", "all", "completely", "permanently", "universally"}

    tokens: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(primary_query.split()):
        core = re.sub(r"^[^\w-]+|[^\w-]+$", "", raw)
        lower = core.lower()
        if not core or lower in negations or lower in hyperbolic or lower.endswith("ly"):
            continue
        if lower in seen:
            continue
        seen.add(lower)
        is_entity = (
            (idx > 0 and any(ch.isupper() for ch in core))
            or core.isupper()
            or any(ch.isdigit() for ch in core)
        )
        tokens.append((core, is_entity))

    entities = [tok for tok, is_ent in tokens if is_ent]
    if len(entities) >= 2:
        return " ".join(entities[:4])

    # Include sentence-initial capitalized token (e.g. "Apple", "SpaceX") when paired with 1 entity
    if tokens and tokens[0][0][0].isupper() and len(entities) == 1:
        combined = [tokens[0][0]] + [e for e in entities if e != tokens[0][0]]
        if len(combined) >= 2:
            return " ".join(combined[:4])

    fallback_words = [tok for tok, _ in tokens[:3]]
    return " ".join(fallback_words)


class _HeadMetaParser(HTMLParser):
    """Extract og:title, twitter:title, and <title> from an HTML page head."""

    def __init__(self) -> None:
        super().__init__()
        self.og_title: str = ""
        self.twitter_title: str = ""
        self.page_title: str = ""
        self._in_title = False
        self._title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l == "title":
            self._in_title = True
            return
        if tag_l == "meta":
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            prop = attr_map.get("property", "").lower()
            name = attr_map.get("name", "").lower()
            content = attr_map.get("content", "").strip()
            if prop == "og:title" and content and not self.og_title:
                self.og_title = content
            elif name == "twitter:title" and content and not self.twitter_title:
                self.twitter_title = content

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title" and self._in_title:
            self._in_title = False
            self.page_title = "".join(self._title_parts).strip()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)


def _is_url(text: str) -> bool:
    """Return True if the input is a single HTTP or HTTPS URL."""
    return bool(re.match(r"^https?://\S+$", text.strip(), re.IGNORECASE))


def _clean_headline(raw_title: str) -> str:
    """Decode HTML entities and strip trailing site branding like ' | Reuters'."""
    text = " ".join(html.unescape(raw_title).split())
    text = re.sub(r"\s+(?:\||-|—|–)\s+[^|–—-]{2,40}$", "", text).strip()
    return text


def _slug_to_claim(url: str) -> str:
    """Fallback: convert readable URL path words into a searchable text string."""
    parsed = urlparse(url)
    segments = [seg for seg in parsed.path.split("/") if seg]
    words: list[str] = []
    skip = {"news", "article", "articles", "story", "world", "india", "tech", "science", "business", "politics"}
    for seg in segments:
        seg = re.sub(r"\.(?:html?|php|aspx?|ece|cms)$", "", seg, flags=re.IGNORECASE)
        for token in re.split(r"[-_]+", seg):
            low = token.lower()
            if not token or low in skip or (token.isdigit() and len(token) >= 5):
                continue
            # Skip opaque alphanumeric article IDs (e.g. 'c57427wxm38go', '11796920896963')
            if len(token) >= 8 and any(c.isdigit() for c in token) and any(c.isalpha() for c in token):
                continue
            words.append(token)
    return " ".join(words[:20]).strip() or url


def _extract_claim_from_url(url: str, timeout_seconds: float = 6.0) -> str:
    """Fetch an article URL's headline for retrieval & NLI, falling back to URL slug."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read(262_144)  # 256 KB max
            charset = resp.headers.get_content_charset() or "utf-8"
            page_html = raw_bytes.decode(charset, errors="replace")

        parser = _HeadMetaParser()
        parser.feed(page_html)
        best = parser.og_title or parser.twitter_title or parser.page_title
        cleaned = _clean_headline(best)
        if len(cleaned) >= 10:
            return cleaned
    except Exception:
        pass

    return _slug_to_claim(url)


# ---------------------------------------------------------------------------
# Convenience alias for backward compatibility if needed elsewhere.
# ---------------------------------------------------------------------------
clean_claim = preprocess_claim  # noqa: F841
