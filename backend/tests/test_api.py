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
from app.schemas import SourceEvidence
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
                stance="entailment",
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
        stance="neutral",
        stance_confidence=0.6,
    )
    src_none = SourceEvidence(
        title="Title",
        snippet="Snippet",
        publisher="Unknown Outlet",
        url="https://example.com",
        reliability=None,
        similarity_score=0.7,
        stance="neutral",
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
