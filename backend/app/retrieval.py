from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import (
    API_TIMEOUT_SECONDS,
    BLOCKED_DOMAINS,
    DEFAULT_RELIABILITY_SCORE,
    EMBEDDING_MODEL_NAME,
    MAX_CANDIDATE_ARTICLES,
    MIN_RELEVANCE_THRESHOLD,
    MOCK_CACHE_PATH,
    NEWS_API_KEY,
    NEWS_API_URL,
    REDUNDANCY_THRESHOLD,
    SEARCH_PROVIDER,
    SERPER_API_KEY,
    SERPER_API_URL,
    SERPER_NEWS_URL,
    TOP_K_EVIDENCE,
    TRUSTED_DOMAINS,
    TRUSTED_SOURCES_ONLY,
    USE_MOCK_CACHE,
)

logger = logging.getLogger(__name__)

# Lazy-loaded singleton for sentence embeddings
_embedder: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


def _extract_host(url: str) -> str:
    """Return normalized lowercase hostname without leading 'www.'."""
    try:
        host = urlparse((url or "").strip()).netloc.lower()
    except Exception:
        return ""
    host = host.split(":")[0]
    return host.removeprefix("www.")


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def is_blocked_url(url: str) -> bool:
    """Return True for video platforms, social media, and blocked domains."""
    host = _extract_host(url)
    if any(_host_matches(host, blocked) for blocked in BLOCKED_DOMAINS):
        return True
    path = urlparse((url or "").strip()).path.lower()
    if host == "google.com" and path.startswith(("/goto", "/search", "/url")):
        return True
    return any(seg in path for seg in ("/video/", "/videos/", "/watch", "/shorts/", "/reel/"))


def is_trusted_url(url: str) -> bool:
    """Return True if URL is a trusted news outlet, Wikipedia, or official .gov/.int source."""
    host = _extract_host(url)
    if any(_host_matches(host, domain) for domain in TRUSTED_DOMAINS):
        return True
    return host.endswith((".gov", ".gov.in", ".gov.uk", ".int"))


def get_publisher_score(url: str) -> float:
    """Return a reliability score in [0.0, 1.0] based on article URL domain."""
    host = _extract_host(url)
    for domain, score in TRUSTED_DOMAINS.items():
        if _host_matches(host, domain):
            return max(0.0, min(1.0, float(score)))
    if host.endswith((".gov", ".gov.in", ".gov.uk", ".int")):
        return 0.92
    return float(DEFAULT_RELIABILITY_SCORE)


def _normalize_article(
    raw_item: dict[str, Any],
    require_trusted: bool = TRUSTED_SOURCES_ONLY,
) -> dict[str, Any] | None:
    """Convert raw NewsAPI or Serper.dev item into a clean, uniform dictionary."""
    title = (raw_item.get("title") or "").strip()
    description = (raw_item.get("description") or raw_item.get("snippet") or "").strip()
    url = (raw_item.get("url") or raw_item.get("link") or "").strip()
    if not url or is_blocked_url(url):
        return None
    if require_trusted and not is_trusted_url(url):
        return None

    raw_date = (
        raw_item.get("publishedAt")
        or raw_item.get("published_at")
        or raw_item.get("date")
    )
    published_at = str(raw_date).strip() or None if raw_date else None

    source_obj = raw_item.get("source")
    if isinstance(source_obj, dict):
        publisher = (source_obj.get("name") or "").strip()
    elif isinstance(source_obj, str):
        publisher = source_obj.strip()
    else:
        publisher = str(raw_item.get("publisher") or "").strip()

    if not publisher:
        publisher = _extract_host(url) or "Unknown"

    if any(b.split(".")[0] in publisher.lower() for b in ("youtube", "facebook", "channel 4", "channel4")):
        return None

    # Combine title + description for richer semantic and NLI context
    if title and description and description.lower() not in title.lower():
        snippet = f"{title}. {description}"
    else:
        snippet = title or description

    if len(snippet) < 20:
        return None

    return {
        "title": title or "Untitled",
        "snippet": snippet,
        "publisher": publisher or "Unknown",
        "published_at": published_at,
        "url": url,
        "reliability": get_publisher_score(url),
    }


def _post_serper(
    endpoint_url: str,
    body: dict[str, Any],
    require_trusted: bool,
) -> list[dict[str, Any]]:
    """Send a single POST request to a Serper endpoint and normalize results."""
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    try:
        response = requests.post(
            endpoint_url,
            json=body,
            headers=headers,
            timeout=API_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        logger.warning("Serper API request failed (%s): %s", endpoint_url, exc)
        return []
    except ValueError as exc:
        logger.warning("Failed to parse Serper API JSON (%s): %s", endpoint_url, exc)
        return []

    raw_articles = list(payload.get("news") or payload.get("organic") or [])

    # Include Serper's knowledgeGraph / answerBox when backed by a non-blocked URL
    kg = payload.get("knowledgeGraph")
    if isinstance(kg, dict) and kg.get("description") and kg.get("descriptionLink"):
        raw_articles.insert(
            0,
            {
                "title": kg.get("title") or "Reference Summary",
                "snippet": kg.get("description"),
                "link": kg.get("descriptionLink"),
                "source": kg.get("descriptionSource") or "",
            },
        )
    ab = payload.get("answerBox")
    if isinstance(ab, dict) and (ab.get("snippet") or ab.get("answer")) and ab.get("link"):
        raw_articles.insert(
            0,
            {
                "title": ab.get("title") or "Verified Summary",
                "snippet": ab.get("snippet") or ab.get("answer"),
                "link": ab.get("link"),
            },
        )

    articles: list[dict[str, Any]] = []
    for item in raw_articles:
        normalized = _normalize_article(item, require_trusted=require_trusted)
        if normalized:
            articles.append(normalized)
    return articles


def _fetch_from_serper(clean_query: str, max_results: int) -> list[dict[str, Any]]:
    """Fetch trusted news (/news + /search + trusted-site /search) via Serper."""
    news_body = {
        "q": clean_query,
        "num": 10,
        "gl": "us",
        "hl": "en",
    }
    web_body = {
        "q": f"{clean_query} -site:youtube.com -site:facebook.com -site:channel4.com",
        "num": 10,
        "gl": "us",
        "hl": "en",
    }
    trusted_body = {
        "q": (
            f"{clean_query} "
            "(site:reuters.com OR site:bbc.com OR site:thehindu.com "
            "OR site:apnews.com OR site:wikipedia.org)"
        ),
        "num": 10,
        "gl": "us",
        "hl": "en",
    }

    with ThreadPoolExecutor(max_workers=3) as executor:
        news_future = executor.submit(
            _post_serper, SERPER_NEWS_URL, news_body, TRUSTED_SOURCES_ONLY
        )
        web_future = executor.submit(
            _post_serper, SERPER_API_URL, web_body, TRUSTED_SOURCES_ONLY
        )
        trusted_future = executor.submit(
            _post_serper, SERPER_API_URL, trusted_body, TRUSTED_SOURCES_ONLY
        )
        combined = news_future.result() + web_future.result() + trusted_future.result()

    return deduplicate_articles(combined)


def _fetch_from_newsapi(clean_query: str, max_results: int) -> list[dict[str, Any]]:
    """Fetch candidate articles for a single search query from NewsAPI."""
    params: dict[str, Any] = {
        "q": clean_query,
        "language": "en",
        "sortBy": "relevancy",
        "pageSize": max(10, min(int(max_results), 30)),
        "apiKey": NEWS_API_KEY,
    }
    if TRUSTED_SOURCES_ONLY:
        news_domains = [d for d in TRUSTED_DOMAINS if "wikipedia" not in d]
        params["domains"] = ",".join(news_domains)

    try:
        response = requests.get(NEWS_API_URL, params=params, timeout=API_TIMEOUT_SECONDS)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        logger.warning("News API request failed for query '%s': %s", clean_query, exc)
        return []
    except ValueError as exc:
        logger.warning("Failed to parse News API JSON for query '%s': %s", clean_query, exc)
        return []

    raw_articles = payload.get("articles") or []
    articles: list[dict[str, Any]] = []
    for item in raw_articles:
        normalized = _normalize_article(item, require_trusted=TRUSTED_SOURCES_ONLY)
        if normalized:
            articles.append(normalized)

    return articles


def fetch_from_api(query: str, max_results: int = MAX_CANDIDATE_ARTICLES) -> list[dict[str, Any]]:
    """Fetch trusted articles from Serper.dev and NewsAPI in parallel when available."""
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    tasks = []
    if SEARCH_PROVIDER in ("serper", "all") and SERPER_API_KEY:
        tasks.append(("serper", _fetch_from_serper))
    if SEARCH_PROVIDER in ("newsapi", "all") and NEWS_API_KEY:
        tasks.append(("newsapi", _fetch_from_newsapi))
    elif SEARCH_PROVIDER == "serper" and NEWS_API_KEY:
        # Also pull NewsAPI in parallel when key is present to gather more trusted articles
        tasks.append(("newsapi", _fetch_from_newsapi))

    if not tasks:
        return []

    if len(tasks) == 1:
        return tasks[0][1](clean_query, max_results)

    combined: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        futures = [executor.submit(fn, clean_query, max_results) for _, fn in tasks]
        for fut in futures:
            combined.extend(fut.result())

    return deduplicate_articles(combined)


def deduplicate_articles(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate URLs and near-identical titles."""
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[dict[str, Any]] = []

    for art in articles:
        norm_url = art["url"].rstrip("/").lower()
        norm_title = " ".join(art["title"].lower().split())

        if norm_url in seen_urls:
            continue
        if norm_title and norm_title in seen_titles:
            continue

        seen_urls.add(norm_url)
        if norm_title:
            seen_titles.add(norm_title)
        unique.append(art)

    return unique


def filter_and_rank_evidence(
    claim: str,
    articles: list[dict[str, Any]],
    top_k: int = TOP_K_EVIDENCE,
    min_relevance: float = MIN_RELEVANCE_THRESHOLD,
    redundancy_threshold: float = REDUNDANCY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Filter irrelevant/redundant snippets and rank top-k evidence items by similarity."""
    clean_claim = (claim or "").strip()
    unique_articles = deduplicate_articles(articles)

    if not clean_claim or not unique_articles or top_k <= 0:
        return []

    model = get_embedder()
    claim_emb = model.encode([clean_claim], normalize_embeddings=True)
    snippets = [art["snippet"] for art in unique_articles]
    snippet_embs = model.encode(snippets, normalize_embeddings=True)

    # Cosine similarity clamped to [0.0, 1.0] to match SourceEvidence.similarity_score
    raw_scores = cosine_similarity(claim_emb, snippet_embs)[0]
    similarity_scores = np.clip(raw_scores, 0.0, 1.0)
    ranked_indices = np.argsort(similarity_scores)[::-1]

    selected: list[dict[str, Any]] = []
    selected_embs: list[np.ndarray] = []

    for idx in ranked_indices:
        sim_score = float(similarity_scores[idx])
        if sim_score < min_relevance:
            continue

        cand_emb = snippet_embs[idx].reshape(1, -1)

        # Redundancy filter: skip if too similar to an already selected snippet
        if selected_embs:
            dup_sims = cosine_similarity(cand_emb, np.vstack(selected_embs))[0]
            if float(np.max(dup_sims)) >= redundancy_threshold:
                continue

        item = dict(unique_articles[idx])
        item["similarity_score"] = round(sim_score, 4)
        selected.append(item)
        selected_embs.append(snippet_embs[idx])

        if len(selected) >= top_k:
            break

    return selected


def load_mock_evidence(claim: str, cache_path: Path = MOCK_CACHE_PATH) -> list[dict[str, Any]]:
    """Load cached articles from data/mock_retrieval.json if available."""
    if not cache_path.exists():
        return []

    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read mock cache at %s: %s", cache_path, exc)
        return []

    claim_lower = (claim or "").strip().lower()
    entries = data if isinstance(data, list) else []

    for entry in entries:
        cached_claim = str(entry.get("claim", "")).strip().lower()
        if cached_claim and (
            cached_claim == claim_lower
            or cached_claim in claim_lower
            or claim_lower in cached_claim
        ):
            raw_list = entry.get("articles") or []
            normalized = [n for n in (_normalize_article(a) for a in raw_list) if n]
            return normalized

    return []


def save_mock_snapshot(
    claim: str,
    articles: list[dict[str, Any]],
    cache_path: Path = MOCK_CACHE_PATH,
) -> None:
    """Append or update a claim's retrieved articles in mock_retrieval.json for testing."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []

    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                entries = loaded
        except (OSError, json.JSONDecodeError):
            entries = []

    claim_key = claim.strip().lower()
    entries = [e for e in entries if str(e.get("claim", "")).strip().lower() != claim_key]
    entries.append({"claim": claim.strip(), "articles": articles})
    cache_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def retrieve_evidence(
    claim: str,
    queries: list[str] | None = None,
    top_k: int = TOP_K_EVIDENCE,
) -> list[dict[str, Any]]:
    """
    Main entry point for the retrieval pipeline.
    Pass `top_k=request.max_sources` from main.py so max_sources is respected.
    """
    clean_claim = (claim or "").strip()
    if not clean_claim or top_k <= 0:
        return []

    if USE_MOCK_CACHE:
        cached = load_mock_evidence(clean_claim)
        return filter_and_rank_evidence(clean_claim, cached, top_k=top_k)

    search_queries = [q.strip() for q in (queries or [clean_claim]) if q and q.strip()]
    collected: list[dict[str, Any]] = []

    for q in search_queries:
        fetched = fetch_from_api(q)
        collected.extend(fetched)
        unique_so_far = deduplicate_articles(collected)
        if len(unique_so_far) >= min(MAX_CANDIDATE_ARTICLES, max(top_k, 3)):
            break

    if not collected:
        collected = load_mock_evidence(clean_claim)

    return filter_and_rank_evidence(clean_claim, collected, top_k=top_k)