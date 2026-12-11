"""Pydantic request and response schemas for the Fake News Verification API."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class VerdictLabel(str, Enum):
    """The four target verdicts produced by the verification pipeline."""

    SUPPORTED = "Supported"
    CONTRADICTED = "Contradicted"
    CONFLICTING = "Conflicting Evidence"
    INSUFFICIENT = "Insufficient Evidence"


class StanceLabel(str, Enum):
    """NLI stance classification for a single retrieved evidence snippet."""

    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"


class VerifyRequest(BaseModel):
    """Incoming JSON payload for POST /verify."""

    claim: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description="Headline, statement, or short article excerpt to fact-check.",
        examples=["WHO declared a new global health emergency in 2024."],
    )
    max_sources: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of ranked evidence sources to return.",
    )
    use_cache: bool = Field(
        default=True,
        description="Whether to return a cached verdict if this claim was recently checked.",
    )

    @field_validator("claim")
    @classmethod
    def strip_and_validate_claim(cls, value: str) -> str:
        """Collapse extra whitespace and ensure at least 5 real characters remain."""
        cleaned = " ".join(value.split())
        if len(cleaned) < 5:
            raise ValueError("Claim must contain at least 5 non-whitespace characters.")
        return cleaned


class SourceEvidence(BaseModel):
    """A single retrieved and NLI-scored news evidence item."""

    title: str = Field(..., description="Headline of the retrieved article.")
    snippet: str = Field(..., description="Relevant excerpt or summary from the article.")
    publisher: str = Field(..., description="Name of the publishing outlet.")
    published_at: Optional[str] = Field(
        default=None,
        description="Publication date string (e.g., '2026-12-01'), if available.",
    )
    url: str = Field(..., description="Direct link to the source article.")
    reliability: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Publisher reliability score in [0.0, 1.0]; defaults to 0.5 if missing.",
    )
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Cosine similarity between the claim and this snippet.",
    )
    stance: StanceLabel = Field(
        ...,
        description="NLI stance label of this snippet relative to the claim.",
    )
    stance_confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence score for the predicted NLI stance.",
    )

    @field_validator("reliability", mode="before")
    @classmethod
    def default_reliability_if_none(cls, value: Optional[float]) -> float:
        """Fallback to 0.5 when reliability is explicitly passed as None."""
        return 0.5 if value is None else value


class VerifyResponse(BaseModel):
    """Structured fact-check result returned by POST /verify."""

    claim: str = Field(..., description="Normalized claim that was verified.")
    verdict: VerdictLabel = Field(..., description="Final aggregated verdict.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Overall confidence score for the final verdict.",
    )
    summary: str = Field(
        ...,
        description="Human-readable explanation of why the verdict was reached.",
    )
    sources: list[SourceEvidence] = Field(
        default_factory=list,
        description="Top evidence sources supporting or contradicting the claim.",
    )
    cached: bool = Field(
        default=False,
        description="True if the response was served from the in-memory cache.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="End-to-end processing time in milliseconds.",
    )


class HealthResponse(BaseModel):
    """Service health check payload returned by GET /health."""

    status: str = Field(
        ...,
        description="'ok' when ready, 'degraded' if pipeline modules are missing.",
    )
    version: str = Field(..., description="API version string.")
    pipeline_ready: bool = Field(
        ...,
        description="Whether all NLP and retrieval pipeline modules are available.",
    )
    cache_size: int = Field(
        ...,
        ge=0,
        description="Number of valid entries currently stored in the response cache.",
    )


class ErrorResponse(BaseModel):
    """Standard error payload returned for handled API errors."""

    detail: str = Field(..., description="Human-readable error message.")
    error_code: str = Field(..., description="Machine-readable error identifier.")
