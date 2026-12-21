from concurrent.futures import ThreadPoolExecutor
import html
from html.parser import HTMLParser
import json
import logging
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urlparse

import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import (
    API_TIMEOUT_SECONDS,
    ARTICLE_FETCH_TIMEOUT_SECONDS,
    BLOCKED_DOMAINS,
    DEFAULT_RELIABILITY_SCORE,
    EMBEDDING_MODEL_NAME,
    ENABLE_FULL_TEXT_ENRICHMENT,
    MAX_ARTICLE_BYTES,
    MAX_CANDIDATE_ARTICLES,
    MAX_PREMISE_CHARS,
    MIN_RELEVANCE_THRESHOLD,
    MOCK_CACHE_PATH,
    NEWSAPI_RETRY_ATTEMPTS,
    NEWSAPI_RETRY_BACKOFF_SECONDS,
    NEWS_API_KEY,
    NEWS_API_URL,
    OFFICIAL_DOMAINS,
    REDUNDANCY_THRESHOLD,
    SEARCH_PROVIDER,
    SERPER_API_KEY,
    SERPER_API_URL,
    SERPER_NEWS_URL,
    TOP_K_EVIDENCE,
    TOP_PASSAGES_PER_ARTICLE,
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
    }
    if TRUSTED_SOURCES_ONLY:
        news_domains = [d for d in TRUSTED_DOMAINS if "wikipedia" not in d]
        params["domains"] = ",".join(news_domains)

    headers = {"X-Api-Key": NEWS_API_KEY}
    attempts = max(1, NEWSAPI_RETRY_ATTEMPTS + 1)
    for attempt in range(attempts):
        try:
            response = requests.get(
                NEWS_API_URL,
                params=params,
                headers=headers,
                timeout=API_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            if attempt + 1 >= attempts:
                logger.warning(
                    "NewsAPI request failed after %s attempt(s) for query '%s': %s",
                    attempt + 1,
                    clean_query,
                    exc,
                )
                return []
            time.sleep(NEWSAPI_RETRY_BACKOFF_SECONDS * (2**attempt))
            continue

        if response.status_code == 401:
            try:
                error_payload = response.json()
            except ValueError:
                error_payload = {}
            logger.error(
                "NewsAPI authentication failed: code=%s message=%s. "
                "Check NEWS_API_KEY; the query was not retried.",
                error_payload.get("code", "unknown"),
                error_payload.get("message", "Unauthorized"),
            )
            return []

        if response.status_code == 429 or response.status_code >= 500:
            if attempt + 1 < attempts:
                time.sleep(NEWSAPI_RETRY_BACKOFF_SECONDS * (2**attempt))
                continue

        try:
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            logger.warning(
                "NewsAPI request failed with status %s for query '%s': %s",
                response.status_code,
                clean_query,
                exc,
            )
            return []
        except ValueError as exc:
            logger.warning(
                "Failed to parse NewsAPI JSON for query '%s': %s", clean_query, exc
            )
            return []
        break
    else:
        return []

    raw_articles = payload.get("articles") or []
    articles: list[dict[str, Any]] = []
    for item in raw_articles:
        normalized = _normalize_article(item, require_trusted=TRUSTED_SOURCES_ONLY)
        if normalized:
            articles.append(normalized)

    return articles


def _fetch_from_official_sources(
    clean_query: str, max_results: int
) -> list[dict[str, Any]]:
    """Use an available provider to search a small set of official domains."""
    official_sites = " OR ".join(f"site:{domain}" for domain in OFFICIAL_DOMAINS)
    official_query = f"{clean_query} ({official_sites})"

    if SERPER_API_KEY and SEARCH_PROVIDER in ("serper", "all"):
        body = {
            "q": official_query,
            "num": min(max(5, int(max_results)), 10),
            "gl": "us",
            "hl": "en",
        }
        return _post_serper(SERPER_API_URL, body, require_trusted=True)

    if NEWS_API_KEY and SEARCH_PROVIDER in ("newsapi", "all", "serper"):
        return _fetch_from_newsapi(official_query, max_results)

    return []


def fetch_from_api(query: str, max_results: int = MAX_CANDIDATE_ARTICLES) -> list[dict[str, Any]]:
    """Fetch articles with provider fallback and an official-source fallback."""
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    providers: list[tuple[str, Any]] = []
    if SEARCH_PROVIDER in ("serper", "all") and SERPER_API_KEY:
        providers.append(("serper", _fetch_from_serper))
    if SEARCH_PROVIDER in ("newsapi", "all") and NEWS_API_KEY:
        providers.append(("newsapi", _fetch_from_newsapi))
    elif SEARCH_PROVIDER == "serper" and NEWS_API_KEY:
        # Use NewsAPI as the ordered fallback when Serper is the primary provider.
        providers.append(("newsapi", _fetch_from_newsapi))

    if not providers:
        return []

    combined: list[dict[str, Any]] = []
    minimum_results = min(max(3, int(max_results)), 3)
    for provider_name, provider in providers:
        provider_articles = provider(clean_query, max_results)
        combined.extend(provider_articles)
        if len(deduplicate_articles(combined)) >= minimum_results:
            logger.info("Retrieved evidence from %s", provider_name)
            break

    unique = deduplicate_articles(combined)
    if len(unique) < minimum_results:
        unique.extend(_fetch_from_official_sources(clean_query, max_results))

    return deduplicate_articles(unique)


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


_SKIP_TAGS = {
    "script",
    "style",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "noscript",
    "svg",
}
_BOILERPLATE_MARKERS = (
    "all rights reserved",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "terms of use",
    "enable javascript",
    "subscribe to continue",
    "sign up for our newsletter",
    "already a subscriber",
    "create a free account",
)


class _ArticleContentParser(HTMLParser):
    """Extract clean article <p> paragraphs and schema.org ClaimReview JSON-LD."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_p = False
        self._p_parts: list[str] = []
        self._in_ld_json = False
        self._ld_parts: list[str] = []
        self.paragraphs: list[str] = []
        self.ld_json_blocks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        if tag_l == "script":
            attr_map = {k.lower(): (v or "").lower() for k, v in attrs}
            if "ld+json" in attr_map.get("type", ""):
                self._in_ld_json = True
                self._ld_parts = []
                return
        if tag_l in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and tag_l == "p":
            self._in_p = True
            self._p_parts = []

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "script" and self._in_ld_json:
            self._in_ld_json = False
            block = "".join(self._ld_parts).strip()
            if block:
                self.ld_json_blocks.append(block)
            return
        if tag_l in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if tag_l == "p" and self._in_p:
            self._in_p = False
            text = " ".join(html.unescape("".join(self._p_parts)).split()).strip()
            if _is_useful_paragraph(text):
                self.paragraphs.append(text)

    def handle_data(self, data: str) -> None:
        if self._in_ld_json:
            self._ld_parts.append(data)
        elif self._skip_depth == 0 and self._in_p:
            self._p_parts.append(data)


def _is_useful_paragraph(text: str) -> bool:
    """Filter out short UI fragments, boilerplate notices, and non-prose lines."""
    if len(text) < 55:
        return False
    lower = text.lower()
    if len(text) < 220 and any(marker in lower for marker in _BOILERPLATE_MARKERS):
        return False
    return True


def _extract_claim_review(ld_json_blocks: list[str]) -> tuple[str, str]:
    """Extract (summary_sentence, rating_label) from ClaimReview JSON-LD if present."""

    def _find_claim_review(node: Any) -> dict[str, Any] | None:
        if isinstance(node, dict):
            node_type = node.get("@type")
            types = node_type if isinstance(node_type, list) else [node_type]
            if any(str(t).lower() == "claimreview" for t in types if t):
                return node
            if "@graph" in node:
                found = _find_claim_review(node["@graph"])
                if found:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = _find_claim_review(item)
                if found:
                    return found
        return None

    for raw_block in ld_json_blocks:
        try:
            parsed = json.loads(raw_block)
        except ValueError:
            continue
        review = _find_claim_review(parsed)
        if not review:
            continue
        rating_obj = review.get("reviewRating")
        rating = ""
        if isinstance(rating_obj, dict):
            rating = str(
                rating_obj.get("alternateName") or rating_obj.get("name") or ""
            ).strip()
        if rating:
            return f"Fact-check verdict: This claim is rated {rating}.", rating
    return "", ""


def _fetch_and_extract_article(url: str) -> tuple[list[str], str, str]:
    """Fetch an article URL with strict timeout/size caps and extract paragraphs + ClaimReview."""
    if not url or not url.startswith(("http://", "https://")):
        return [], "", ""
    host = _extract_host(url)
    if host in ("example.com", "localhost", "127.0.0.1"):
        return [], "", ""

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml",
    }
    try:
        resp = requests.get(
            url,
            headers=headers,
            timeout=ARTICLE_FETCH_TIMEOUT_SECONDS,
            stream=True,
        )
        if resp.status_code != 200:
            return [], "", ""
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if content_type and "html" not in content_type and "xml" not in content_type:
            return [], "", ""

        chunks: list[bytes] = []
        total_bytes = 0
        for chunk in resp.iter_content(chunk_size=16384):
            if not chunk:
                continue
            chunks.append(chunk)
            total_bytes += len(chunk)
            if total_bytes >= MAX_ARTICLE_BYTES:
                break
        encoding = resp.encoding or "utf-8"
        page_html = b"".join(chunks).decode(encoding, errors="replace")
    except requests.RequestException as exc:
        logger.debug("Article fetch skipped for %s: %s", url, exc)
        return [], "", ""

    parser = _ArticleContentParser()
    try:
        parser.feed(page_html)
        parser.close()
    except Exception:
        pass

    claim_review_summary, claim_review_rating = _extract_claim_review(parser.ld_json_blocks)
    return parser.paragraphs, claim_review_summary, claim_review_rating


def _select_relevant_passages(
    claim: str,
    paragraphs: list[str],
    top_n: int = TOP_PASSAGES_PER_ARTICLE,
    max_chars: int = MAX_PREMISE_CHARS,
) -> tuple[str, float]:
    """Rank extracted paragraphs by similarity to the claim and build a concise passage."""
    if not paragraphs:
        return "", 0.0

    capped = paragraphs[:40]
    model = get_embedder()
    claim_emb = model.encode([claim], normalize_embeddings=True)
    para_embs = model.encode(capped, normalize_embeddings=True)
    sims = np.clip(cosine_similarity(claim_emb, para_embs)[0], 0.0, 1.0)

    ranked_indices = [int(i) for i in np.argsort(sims)[::-1]]
    chosen: list[int] = []
    if float(sims[0]) >= 0.25:
        chosen.append(0)
    for idx in ranked_indices:
        if idx not in chosen:
            chosen.append(idx)
        if len(chosen) >= max(1, top_n):
            break

    chosen.sort()
    parts: list[str] = []
    total_len = 0
    for idx in chosen:
        para = capped[idx]
        sep = 1 if parts else 0
        if total_len + sep + len(para) <= max_chars:
            parts.append(para)
            total_len += sep + len(para)
        elif not parts:
            parts.append(para[:max_chars].rsplit(" ", 1)[0])
            break

    best_sim = float(np.max(sims[chosen])) if chosen else float(np.max(sims))
    return " ".join(parts).strip(), round(best_sim, 4)


def enrich_articles_with_context(
    claim: str,
    articles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fetch full article paragraphs for ranked winners and attach higher-context evidence_text."""
    if not articles or not ENABLE_FULL_TEXT_ENRICHMENT:
        return articles

    urls = [str(art.get("url") or "") for art in articles]
    with ThreadPoolExecutor(max_workers=min(len(articles), 5)) as executor:
        extracted = list(executor.map(_fetch_and_extract_article, urls))

    enriched: list[dict[str, Any]] = []
    for art, (paragraphs, review_summary, review_rating) in zip(articles, extracted):
        item = dict(art)
        passages, passage_sim = _select_relevant_passages(claim, paragraphs)
        snippet = str(item.get("snippet") or "").strip()

        # Keep the search engine's query-matched snippet alongside extracted paragraphs
        if passages and snippet and snippet.lower() not in passages.lower():
            combined_context = f"{snippet} {passages}"
        else:
            combined_context = passages or snippet

        if review_summary and combined_context:
            item["evidence_text"] = f"{review_summary} {combined_context}"[:MAX_PREMISE_CHARS].strip()
            item["has_full_text"] = bool(passages)
        elif passages:
            item["evidence_text"] = combined_context[:MAX_PREMISE_CHARS].strip()
            item["has_full_text"] = True
        else:
            item["has_full_text"] = False

        if review_rating:
            item["claim_review_rating"] = review_rating

        if passage_sim > float(item.get("similarity_score") or 0.0):
            item["similarity_score"] = passage_sim

        enriched.append(item)

    return enriched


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

    ranked = filter_and_rank_evidence(clean_claim, collected, top_k=top_k)
    return enrich_articles_with_context(clean_claim, ranked)
