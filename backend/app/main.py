"""FastAPI backend exposing /, /health, /verify, and /cache endpoints."""

from collections import OrderedDict
import logging
import os
import threading
import time
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import config as _config  # noqa: F401 - loads backend/.env
from .llm_explainer import generate_llm_analysis
from .schemas import (
    ErrorResponse,
    HealthResponse,
    SourceEvidence,
    StanceLabel,
    VerifyRequest,
    VerifyResponse,
)

logger = logging.getLogger(__name__)

API_VERSION = "1.0.0"
CACHE_TTL_SECONDS = 600  # 10 minutes
CACHE_MAX_SIZE = 256


class TTLCache:
    """Thread-safe in-memory LRU cache with per-entry time-to-live expiration."""

    def __init__(
        self,
        max_size: int = CACHE_MAX_SIZE,
        ttl_seconds: int = CACHE_TTL_SECONDS,
    ) -> None:
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, VerifyResponse]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _normalize_key(claim: str, max_sources: int) -> str:
        """Build a case-insensitive, whitespace-normalized cache key."""
        normalized_claim = " ".join(claim.lower().split())
        return f"{normalized_claim}::max_sources={max_sources}"

    def get(self, claim: str, max_sources: int) -> Optional[VerifyResponse]:
        """Return cached VerifyResponse if present and not expired; otherwise None."""
        key = self._normalize_key(claim, max_sources)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, claim: str, max_sources: int, value: VerifyResponse) -> None:
        """Store a response in the cache and evict the oldest entry if full."""
        key = self._normalize_key(claim, max_sources)
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def clear(self) -> int:
        """Remove all cached entries and return how many were cleared."""
        with self._lock:
            count = len(self._store)
            self._store.clear()
            return count

    def size(self) -> int:
        """Prune expired entries and return the number of active cached items."""
        now = time.monotonic()
        with self._lock:
            expired_keys = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired_keys:
                del self._store[k]
            return len(self._store)


class PipelineNotReadyError(RuntimeError):
    """Raised when Member 1 or Member 2 pipeline modules are not yet implemented."""


def _is_mock_mode() -> bool:
    """Return True when MOCK_PIPELINE=1 is set for local UI/API testing."""
    return os.getenv("MOCK_PIPELINE", "0") == "1"


def _load_pipeline_callables() -> tuple[Any, Any, Any, Any]:
    """Import the 4-stage pipeline functions owned by Members 1 and 2.

    Expected module contracts:
      - preprocessing.preprocess_claim(claim: str) -> dict
      - retrieval.retrieve_evidence(query: str, max_results: int = ...) -> list[dict]
      - nli_engine.score_evidence(claim: str, candidates: list[dict]) -> list[dict]
      - aggregator.aggregate_verdict(claim: str, scored_evidence: list[dict]) -> dict
    """
    try:
        from . import aggregator, nli_engine, preprocessing, retrieval
    except ImportError as exc:
        raise PipelineNotReadyError(f"Failed to import pipeline modules: {exc}") from exc

    required = [
        (preprocessing, "preprocess_claim"),
        (retrieval, "retrieve_evidence"),
        (nli_engine, "score_evidence"),
        (aggregator, "aggregate_verdict"),
    ]
    missing = [f"{mod.__name__}.{fn}" for mod, fn in required if not hasattr(mod, fn)]
    if missing:
        raise PipelineNotReadyError(
            "Pipeline modules are missing required functions: " + ", ".join(missing)
        )

    return (
        preprocessing.preprocess_claim,
        retrieval.retrieve_evidence,
        nli_engine.score_evidence,
        aggregator.aggregate_verdict,
    )


def _run_mock_pipeline(claim: str, max_sources: int) -> dict[str, Any]:
    """Return sample structured output for testing before Members 1 & 2 finish."""
    sample_sources = [
        SourceEvidence(
            title="Official agency briefing confirms key details",
            snippet=f"Reporting related to: {claim}",
            publisher="Example News",
            published_at="2026-12-01",
            url="https://example.com/article-1",
            reliability=0.9,
            similarity_score=0.88,
            stance=StanceLabel.ENTAILMENT,
            stance_confidence=0.91,
        ),
        SourceEvidence(
            title="Independent analysis reviews public statements",
            snippet="Additional context aligns with the primary report.",
            publisher="Global Wire",
            published_at="2026-12-02",
            url="https://example.com/article-2",
            reliability=0.85,
            similarity_score=0.79,
            stance=StanceLabel.NEUTRAL,
            stance_confidence=0.74,
        ),
    ]
    return {
        "claim": claim,
        "verdict": "Supported",
        "confidence": 0.86,
        "summary": "Mock mode: sample sources corroborate this claim for UI/API testing.",
        "sources": sample_sources[:max_sources],
    }


def run_verification_pipeline(claim: str, max_sources: int = 5) -> dict[str, Any]:
    """Execute preprocessing -> retrieval -> NLI scoring -> verdict aggregation."""
    if _is_mock_mode():
        return _run_mock_pipeline(claim, max_sources)

    preprocess_claim, retrieve_evidence, score_evidence, aggregate_verdict = (
        _load_pipeline_callables()
    )

    prep_result = preprocess_claim(claim)
    if isinstance(prep_result, dict):
        cleaned_claim = prep_result.get("cleaned_claim", claim)
        search_query = prep_result.get("query", cleaned_claim)
        search_queries = prep_result.get("queries") or [search_query]
    else:
        cleaned_claim = claim
        search_queries = [str(prep_result)]

    candidates = retrieve_evidence(
        claim=cleaned_claim,
        queries=search_queries,
        top_k=max_sources,
    )
    scored_evidence = score_evidence(cleaned_claim, candidates)
    aggregated = aggregate_verdict(cleaned_claim, scored_evidence)

    raw_sources = aggregated.get("sources", scored_evidence)[:max_sources]
    sources = [
        src if isinstance(src, SourceEvidence) else SourceEvidence(**src)
        for src in raw_sources
    ]

    return {
        "claim": cleaned_claim,
        "verdict": aggregated["verdict"],
        "confidence": float(aggregated["confidence"]),
        "summary": aggregated["summary"],
        "sources": sources,
    }


app = FastAPI(
    title="Fake News Verification API",
    description="Hybrid retrieval + NLI + rule-based fact-checking backend.",
    version=API_VERSION,
)

# Allow Member 4's local web UI and browser extension to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

response_cache = TTLCache()


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON instead of raw tracebacks on unexpected errors."""
    logger.exception("Unhandled error during request: %s", exc)
    payload = ErrorResponse(
        detail="An unexpected internal server error occurred.",
        error_code="INTERNAL_ERROR",
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=payload.model_dump(),
    )


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    """Friendly landing endpoint pointing users to /docs and /health."""
    return {
        "service": "Fake News Verification API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Report service readiness and live cache size."""
    if _is_mock_mode():
        ready = True
    else:
        try:
            _load_pipeline_callables()
            ready = True
        except PipelineNotReadyError:
            logger.exception("NLP pipeline initialization failed")
            ready = False

    return HealthResponse(
        status="ok" if ready else "degraded",
        version=API_VERSION,
        pipeline_ready=ready,
        cache_size=response_cache.size(),
    )


@app.post(
    "/verify",
    response_model=VerifyResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid claim value"},
        422: {"model": ErrorResponse, "description": "Schema validation error"},
        502: {"model": ErrorResponse, "description": "Upstream news retrieval failure"},
        503: {"model": ErrorResponse, "description": "Pipeline modules not ready"},
        504: {"model": ErrorResponse, "description": "Upstream retrieval timed out"},
    },
    tags=["Verification"],
)
def verify_claim(request: VerifyRequest) -> VerifyResponse:
    """Verify a news claim using cached results or the live NLP pipeline."""
    start_time = time.perf_counter()

    if request.use_cache:
        cached_result = response_cache.get(request.claim, request.max_sources)
        if cached_result is not None:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return cached_result.model_copy(
                update={"cached": True, "latency_ms": elapsed_ms}
            )

    try:
        result = run_verification_pipeline(
            claim=request.claim,
            max_sources=request.max_sources,
        )
    except PipelineNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="News retrieval timed out. Please try again.",
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to reach news retrieval service: {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    llm_analysis = (
        None
        if _is_mock_mode()
        else generate_llm_analysis(
            claim=result["claim"],
            verdict=result["verdict"],
            confidence=result["confidence"],
            summary=result["summary"],
            sources=result["sources"],
        )
    )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    response = VerifyResponse(
        claim=result["claim"],
        verdict=result["verdict"],
        confidence=result["confidence"],
        summary=result["summary"],
        llm_analysis=llm_analysis,
        sources=result["sources"],
        cached=False,
        latency_ms=elapsed_ms,
    )

    if request.use_cache:
        response_cache.set(request.claim, request.max_sources, response)

    return response


@app.delete("/cache", tags=["System"])
def clear_cache() -> dict[str, int]:
    """Clear all cached verification responses (useful during testing/demos)."""
    cleared = response_cache.clear()
    return {"cleared_entries": cleared}
