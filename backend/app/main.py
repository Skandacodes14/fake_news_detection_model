"""FastAPI backend exposing /health and /verify endpoints for claim verification."""

import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    HealthResponse,
    SourceEvidence,
    VerifyRequest,
    VerifyResponse,
)

API_VERSION = "1.0.0"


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
            stance="entailment",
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
            stance="neutral",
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
    else:
        cleaned_claim = claim
        search_query = str(prep_result)

    candidates = retrieve_evidence(search_query, max_results=max_sources * 2)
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


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Report service readiness for the frontend and monitoring."""
    if _is_mock_mode():
        ready = True
    else:
        try:
            _load_pipeline_callables()
            ready = True
        except PipelineNotReadyError:
            ready = False

    return HealthResponse(
        status="ok" if ready else "degraded",
        version=API_VERSION,
        pipeline_ready=ready,
        cache_size=0,  # Caching will be added in Phase 3.
    )


@app.post("/verify", response_model=VerifyResponse, tags=["Verification"])
def verify_claim(request: VerifyRequest) -> VerifyResponse:
    """Verify a news claim by running the 4-stage NLP and retrieval pipeline."""
    start_time = time.perf_counter()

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

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return VerifyResponse(
        claim=result["claim"],
        verdict=result["verdict"],
        confidence=result["confidence"],
        summary=result["summary"],
        sources=result["sources"],
        cached=False,
        latency_ms=elapsed_ms,
    )
