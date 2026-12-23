"""Automated unit and integration tests for Member 3's API and evaluation pipeline."""

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.main as main_mod
from app.schemas import SourceEvidence, StanceLabel
from evaluation import evaluation_pipeline


@pytest.fixture(autouse=True)
def clean_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset the in-memory cache and MOCK_PIPELINE env var before each test."""
    main_mod.response_cache.clear()
    monkeypatch.delenv("MOCK_PIPELINE", raising=False)


def _sample_pipeline_output(claim: str, max_sources: int = 5) -> dict:
    return {
        "claim": claim,
        "verdict": "Supported",
        "confidence": 0.9,
        "summary": "Multiple reliable outlets corroborate this claim.",
        "sources": [
            SourceEvidence(
                title="Article title",
                snippet="Relevant article text",
                publisher="Example News",
                published_at="2026-12-01",
                url="https://example.com/article",
                reliability=0.9,
                similarity_score=0.88,
                stance=StanceLabel.ENTAILMENT,
                stance_confidence=0.92,
            )
        ][:max_sources],
    }


def test_root_endpoint() -> None:
    client = TestClient(main_mod.app)
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["docs"] == "/docs"
    assert body["health"] == "/health"


def test_health_degraded_when_pipeline_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_not_ready():
        raise main_mod.PipelineNotReadyError("missing modules")

    monkeypatch.setattr(main_mod, "_load_pipeline_callables", raise_not_ready)
    client = TestClient(main_mod.app)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "degraded",
        "version": main_mod.API_VERSION,
        "pipeline_ready": False,
        "cache_size": 0,
    }


def test_health_ok_in_mock_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_PIPELINE", "1")
    client = TestClient(main_mod.app)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["pipeline_ready"] is True


@pytest.mark.parametrize("bad_claim", ["hi", "    ", ""])
def test_verify_validation_rejects_invalid_claim(bad_claim: str) -> None:
    client = TestClient(main_mod.app)
    resp = client.post("/verify", json={"claim": bad_claim})
    assert resp.status_code == 422


def test_verify_returns_503_when_pipeline_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_not_ready():
        raise main_mod.PipelineNotReadyError("Pipeline modules missing")

    monkeypatch.setattr(main_mod, "_load_pipeline_callables", raise_not_ready)
    client = TestClient(main_mod.app)

    resp = client.post("/verify", json={"claim": "WHO declared a health emergency"})
    assert resp.status_code == 503
    assert "Pipeline modules missing" in resp.json()["detail"]


def test_verify_caching_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = 0

    def fake_pipeline(claim: str, max_sources: int = 5) -> dict:
        nonlocal call_count
        call_count += 1
        return _sample_pipeline_output(claim, max_sources)

    monkeypatch.setattr(main_mod, "run_verification_pipeline", fake_pipeline)
    client = TestClient(main_mod.app)

    # First call: cache miss
    r1 = client.post("/verify", json={"claim": "NASA found water on Mars"})
    assert r1.status_code == 200
    assert r1.json()["cached"] is False
    assert call_count == 1
    assert client.get("/health").json()["cache_size"] == 1

    # Second call with different casing/spaces: cache hit (pipeline NOT called again)
    r2 = client.post("/verify", json={"claim": "  nasa   found WATER on mars  "})
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert call_count == 1

    # Bypass cache explicitly
    r3 = client.post(
        "/verify", json={"claim": "NASA found water on Mars", "use_cache": False}
    )
    assert r3.status_code == 200
    assert r3.json()["cached"] is False
    assert call_count == 2

    # Clear cache
    r_del = client.delete("/cache")
    assert r_del.status_code == 200
    assert r_del.json() == {"cleared_entries": 1}
    assert client.get("/health").json()["cache_size"] == 0


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (TimeoutError("upstream slow"), 504),
        (ConnectionError("no network"), 502),
        (ValueError("bad query"), 400),
        (RuntimeError("unexpected failure"), 500),
    ],
)
def test_verify_error_mappings(
    monkeypatch: pytest.MonkeyPatch, exc: Exception, expected_status: int
) -> None:
    def failing_pipeline(claim: str, max_sources: int = 5) -> dict:
        raise exc

    monkeypatch.setattr(main_mod, "run_verification_pipeline", failing_pipeline)
    client = TestClient(main_mod.app, raise_server_exceptions=False)

    resp = client.post(
        "/verify", json={"claim": "Valid claim for error mapping test", "use_cache": False}
    )
    assert resp.status_code == expected_status
    if expected_status == 500:
        assert resp.json()["error_code"] == "INTERNAL_ERROR"


def test_source_evidence_reliability_default() -> None:
    src_missing = SourceEvidence(
        title="Title",
        snippet="Snippet",
        publisher="Unknown Outlet",
        url="https://example.com",
        similarity_score=0.7,
        stance=StanceLabel.NEUTRAL,
        stance_confidence=0.6,
    )
    src_none = SourceEvidence(
        title="Title",
        snippet="Snippet",
        publisher="Unknown Outlet",
        url="https://example.com",
        reliability=0.5,
        similarity_score=0.7,
        stance=StanceLabel.NEUTRAL,
        stance_confidence=0.6,
    )
    assert src_missing.reliability == 0.5
    assert src_none.reliability == 0.5


def test_evaluation_metrics_calculation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = [
        {"claim": "Claim 1", "expected_verdict": "Supported"},
        {"claim": "Claim 2", "expected_verdict": "Contradicted"},
        {"claim": "Claim 3", "expected_verdict": "Conflicting Evidence"},
        {"claim": "Claim 4", "expected_verdict": "Insufficient Evidence"},
    ]
    dataset_file = tmp_path / "test_claims.json"
    dataset_file.write_text(json.dumps(dataset), encoding="utf-8")

    predictions = {
        "Claim 1": "Supported",
        "Claim 2": "Contradicted",
        "Claim 3": "Conflicting Evidence",
        "Claim 4": "Supported",  # 1 intentional mismatch -> 3/4 = 0.75 accuracy
    }

    def fake_pipeline(claim: str, max_sources: int = 5) -> dict:
        return {
            "claim": claim,
            "verdict": predictions[claim],
            "confidence": 0.85,
            "summary": "Test summary",
            "sources": [],
        }

    monkeypatch.setattr(main_mod, "run_verification_pipeline", fake_pipeline)
    report = evaluation_pipeline.evaluate(dataset_path=dataset_file, mode="direct")

    assert report["total_samples"] == 4
    assert report["evaluated_samples"] == 4
    assert report["failed_samples"] == 0
    assert report["accuracy"] == 0.75
    assert set(report["latency"].keys()) == {
        "mean_ms",
        "median_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
    }
    assert report["category_metrics"]["uncategorized"]["samples"] == 4


def test_dataset_loader_validates_split_verdict_and_evidence_url(tmp_path: Path) -> None:
    dataset_file = tmp_path / "claims.json"
    dataset_file.write_text(
        json.dumps(
            [{
                "claim": "A sourced benchmark claim",
                "expected_verdict": "Supported",
                "category": "science",
                "split": "test",
                "evidence": [{"url": "https://example.org/evidence"}],
            }]
        ),
        encoding="utf-8",
    )
    loaded = evaluation_pipeline.load_dataset(dataset_file)
    assert loaded[0]["split"] == "test"
    assert loaded[0]["evidence"][0]["url"] == "https://example.org/evidence"

    dataset_file.write_text(
        json.dumps([{"claim": "A sourced benchmark claim", "expected_verdict": "Maybe"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown verdict"):
        evaluation_pipeline.load_dataset(dataset_file)


def test_evaluation_can_select_development_or_locked_test_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_file = tmp_path / "split_claims.json"
    dataset_file.write_text(
        json.dumps(
            [
                {"claim": "Development claim", "expected_verdict": "Supported", "split": "development"},
                {"claim": "Locked test claim", "expected_verdict": "Contradicted", "split": "test"},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        evaluation_pipeline,
        "predict_direct",
        lambda claim, max_sources=5: (
            "Supported" if claim == "Development claim" else "Contradicted",
            1.0,
        ),
    )
    report = evaluation_pipeline.evaluate(dataset_path=dataset_file, split="test")
    assert report["split"] == "test"
    assert report["total_samples"] == 1
    assert report["accuracy"] == 1.0


def test_pipeline_passes_exact_max_sources_to_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.aggregator as agg_mod
    import app.nli_engine as nli_mod
    import app.preprocessing as prep_mod
    import app.retrieval as ret_mod

    captured: dict[str, int] = {}

    monkeypatch.setattr(
        prep_mod,
        "preprocess_claim",
        lambda c: {"cleaned_claim": c, "query": c, "queries": [c]},
    )

    def fake_retrieve(claim: str, queries: list[str] | None = None, top_k: int = 5) -> list[dict]:
        captured["top_k"] = top_k
        return [
            {
                "title": "Sample",
                "snippet": "Sample text confirming details.",
                "publisher": "Reuters",
                "url": "https://reuters.com/sample",
                "reliability": 1.0,
                "similarity_score": 0.85,
            }
        ]

    monkeypatch.setattr(ret_mod, "retrieve_evidence", fake_retrieve)
    monkeypatch.setattr(
        nli_mod,
        "score_evidence",
        lambda claim, cands: [{**c, "stance": "entailment", "stance_confidence": 0.92} for c in cands],
    )
    monkeypatch.setattr(
        main_mod,
        "_load_pipeline_callables",
        lambda: (
            prep_mod.preprocess_claim,
            ret_mod.retrieve_evidence,
            nli_mod.score_evidence,
            agg_mod.aggregate_verdict,
        ),
    )

    result = main_mod.run_verification_pipeline("Test claim for top_k check", max_sources=4)
    assert captured["top_k"] == 4
    assert result["verdict"] == "Supported"


def test_article_parser_extracts_paragraphs_and_claim_review() -> None:
    from app.retrieval import _ArticleContentParser, _extract_claim_review

    sample_html = """
    <html>
      <head>
        <script type="application/ld+json">
          {"@type": "ClaimReview", "claimReviewed": "FIFA moved 2026 matches.", "reviewRating": {"alternateName": "False"}}
        </script>
      </head>
      <body>
        <nav><p>Home News Sports Weather</p></nav>
        <article>
          <p>Short</p>
          <p>Subscribe to continue reading this article and unlock unlimited access.</p>
          <p>FIFA confirmed on Monday that all 78 matches scheduled in the United States remain unchanged for the 2026 World Cup.</p>
        </article>
      </body>
    </html>
    """
    parser = _ArticleContentParser()
    parser.feed(sample_html)
    parser.close()

    assert len(parser.paragraphs) == 1
    assert "78 matches scheduled in the United States" in parser.paragraphs[0]
    summary, rating = _extract_claim_review(parser.ld_json_blocks)
    assert rating == "False"
    assert "Fact-check verdict: This claim is rated False." in summary


def test_nli_question_headline_and_claim_review_handling() -> None:
    from app.nli_engine import _build_premise, _resolve_candidate_stance

    q_candidate = {
        "title": "Was the US capture of Venezuela's president legal?",
        "snippet": "Was the US capture of Venezuela's president legal?. Experts debate international law after US forces captured Maduro in January 2026.",
        "evidence_text": "US forces captured Venezuelan President Nicolas Maduro in a January 2026 operation.",
        "has_full_text": True,
    }
    premise = _build_premise(q_candidate)
    assert not premise.startswith("Was the US capture")

    # Snippet-only question headline without refutation cues should not trigger false contradiction
    snippet_only_q = {
        "title": "Was the US capture of Venezuela's president legal?",
        "snippet": "Legal experts debate the operation.",
        "has_full_text": False,
    }
    stance, _ = _resolve_candidate_stance(
        snippet_only_q,
        "Was the US capture of Venezuela's president legal?. Legal experts debate the operation.",
        ["Was the US capture of Venezuela's president legal?. Legal experts debate the operation."],
        [{"entailment": 0.02, "contradiction": 0.96, "neutral": 0.02}],
    )
    assert stance == "neutral"

    # Explicit ClaimReview False rating preserves contradiction
    fc_candidate = {
        "title": "Taylor Swift Lost $125M in Brand Deals",
        "claim_review_rating": "False",
        "has_full_text": True,
    }
    fc_stance, fc_conf = _resolve_candidate_stance(
        fc_candidate,
        'Fact-check rating: False. Claim reviewed: "Taylor Swift lost $125M".',
        ['Fact-check rating: False. Claim reviewed: "Taylor Swift lost $125M".'],
        [{"entailment": 0.10, "contradiction": 0.65, "neutral": 0.25}],
    )
    assert fc_stance == "contradiction"
    assert fc_conf >= 0.85


def test_aggregator_ignores_low_similarity_directional_noise() -> None:
    from app.aggregator import aggregate_verdict

    scored = [
        {
            "title": "Trump wins 2024 election",
            "snippet": "Donald Trump won the 2024 US presidential election.",
            "publisher": "BBC",
            "url": "https://bbc.com/news/election",
            "reliability": 0.95,
            "similarity_score": 0.82,
            "stance": "entailment",
            "stance_confidence": 0.98,
        },
        {
            "title": "Unrelated political news",
            "snippet": "Democrats win seats in 2026 House race.",
            "publisher": "Al Jazeera",
            "url": "https://aljazeera.com/news/house",
            "reliability": 0.85,
            "similarity_score": 0.37,
            "stance": "contradiction",
            "stance_confidence": 0.98,
        },
    ]
    verdict = aggregate_verdict("Donald Trump won the 2024 United States presidential election.", scored)
    assert verdict["verdict"] == "Supported"


def test_newsapi_uses_header_and_does_not_retry_401(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.retrieval as retrieval_mod

    calls: list[dict] = []

    class FakeResponse:
        status_code = 401

        def json(self) -> dict:
            return {"code": "apiKeyInvalid", "message": "invalid key"}

        def raise_for_status(self) -> None:
            raise RuntimeError("should not be called for 401")

    def fake_get(url: str, **kwargs: object) -> FakeResponse:
        calls.append({"url": url, **kwargs})
        return FakeResponse()

    monkeypatch.setattr(retrieval_mod.requests, "get", fake_get)
    monkeypatch.setattr(retrieval_mod, "NEWS_API_KEY", "test-key")
    monkeypatch.setattr(retrieval_mod, "NEWSAPI_RETRY_ATTEMPTS", 2)

    assert retrieval_mod._fetch_from_newsapi("test query", 5) == []
    assert len(calls) == 1
    assert calls[0]["headers"] == {"X-Api-Key": "test-key"}
    assert "apiKey" not in calls[0]["params"]


def test_newsapi_retries_temporary_failure_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.retrieval as retrieval_mod

    statuses = [503, 200]

    class FakeResponse:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

        def json(self) -> dict:
            return {
                "articles": [
                    {
                        "title": "Official report confirms the event occurred",
                        "description": "A sufficiently long article description for testing.",
                        "url": "https://reuters.com/test",
                        "source": {"name": "Reuters"},
                    }
                ]
            }

        def raise_for_status(self) -> None:
            if self.status_code != 200:
                raise RuntimeError("temporary failure")

    def fake_get(url: str, **kwargs: object) -> FakeResponse:
        return FakeResponse(statuses.pop(0))

    monkeypatch.setattr(retrieval_mod.requests, "get", fake_get)
    monkeypatch.setattr(retrieval_mod, "NEWS_API_KEY", "test-key")
    monkeypatch.setattr(retrieval_mod, "NEWSAPI_RETRY_ATTEMPTS", 1)
    monkeypatch.setattr(retrieval_mod, "NEWSAPI_RETRY_BACKOFF_SECONDS", 0)

    results = retrieval_mod._fetch_from_newsapi("test query", 5)
    assert len(results) == 1
    assert results[0]["publisher"] == "Reuters"


def test_provider_fallback_reaches_official_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.retrieval as retrieval_mod

    monkeypatch.setattr(retrieval_mod, "SEARCH_PROVIDER", "serper")
    monkeypatch.setattr(retrieval_mod, "SERPER_API_KEY", "serper-key")
    monkeypatch.setattr(retrieval_mod, "NEWS_API_KEY", "")
    monkeypatch.setattr(retrieval_mod, "_fetch_from_serper", lambda query, max_results: [])
    monkeypatch.setattr(
        retrieval_mod,
        "_fetch_from_official_sources",
        lambda query, max_results: [
            {
                "title": "Official statement confirms the reported event",
                "snippet": "An official source provides enough detail for testing.",
                "publisher": "Official Agency",
                "url": "https://who.int/test",
                "reliability": 0.98,
            }
        ],
    )

    results = retrieval_mod.fetch_from_api("test query", max_results=3)
    assert len(results) == 1
    assert results[0]["publisher"] == "Official Agency"


def test_llm_explainer_without_key_and_with_mocked_response(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.llm_explainer as llm_mod

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert llm_mod.generate_llm_analysis("Test claim", "Supported", 0.9, "Summary", []) is None

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "Gemini summary based on evidence."}]}}
                ]
            }

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setattr(llm_mod.httpx, "post", lambda *args, **kwargs: FakeResp())
    out = llm_mod.generate_llm_analysis("Test claim", "Supported", 0.9, "Summary", [])
    assert out == "Gemini summary based on evidence."
