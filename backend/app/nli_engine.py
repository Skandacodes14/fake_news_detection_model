"""NLI scoring engine for the fake news verification pipeline.

Provides :func:`score_evidence`, which scores each retrieved article against the
user claim using a cross-encoder NLI model and a sentence-embedding similarity
model.  Both outputs are consumed by :func:`main.run_verification_pipeline`:

    scored_evidence = score_evidence(cleaned_claim, candidates)

Design decisions
----------------
* **Lazy singletons**: models are loaded on first use and reused across calls,
  mirroring the pattern used by :mod:`app.retrieval` for its embedder.
* **Premise = evidence snippet, Hypothesis = claim**: the NLI model receives
  (snippet, claim) pairs and returns one of ``entailment``, ``contradiction``,
  or ``neutral``.
* **Label mapping is verified at runtime**: the model's ``id2label`` /
  ``label2id`` configuration is inspected instead of assuming label indices,
  so the code works regardless of how the specific cross-encoder orders its
  classes.
* **Graceful degradation**: if ``transformers`` or ``sentence-transformers``
  are not installed, the module still imports and ``score_evidence`` returns
  every candidate with ``stance="neutral"`` and ``stance_confidence=0.0``,
  while ``similarity_score`` is preserved from retrieval output.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------
_nli_model: Any = None          # cross-encoder model
_nli_tokenizer: Any = None
_nli_id2label: dict[int, str] = {}
_embedder: Any = None           # SentenceTransformer instance
_similarity_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
_nli_model_name: str = os.getenv(
    "NLI_MODEL_NAME", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
).strip()


def _load_nli() -> tuple[Any, Any, dict[int, str]]:
    """Lazy-load the cross-encoder NLI model and return (model, tokenizer, id2label).

    Returns ``(None, None, {})`` if ``transformers`` is not installed or the
    model cannot be loaded.
    """
    global _nli_model, _nli_tokenizer, _nli_id2label

    if _nli_model is not None:
        return _nli_model, _nli_tokenizer, _nli_id2label

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore
    except ImportError:
        logger.warning(
            "transformers is not installed; NLI scoring will degrade to neutral."
        )
        return None, None, {}

    try:
        tokenizer = AutoTokenizer.from_pretrained(_nli_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(_nli_model_name)
        model.eval()

        # Inspect the model's actual label configuration instead of assuming indices.
        id2label: dict[int, str] = {}
        if getattr(model.config, "id2label", None):
            id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
        elif getattr(model.config, "label2id", None):
            id2label = {int(v): str(k) for k, v in model.config.label2id.items()}

        _nli_model = model
        _nli_tokenizer = tokenizer
        _nli_id2label = id2label

        logger.info(
            "Loaded NLI model %s with labels %s", _nli_model_name, id2label
        )
        return model, tokenizer, id2label
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load NLI model %s: %s", _nli_model_name, exc)
        return None, None, {}


def _load_embedder() -> Any:
    """Lazy-load the sentence-embedding model for similarity computation.

    Returns ``None`` if ``sentence-transformers`` is not installed or the model
    cannot be loaded.
    """
    global _embedder

    if _embedder is not None:
        return _embedder

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError:
        logger.warning(
            "sentence-transformers is not installed; similarity scoring will "
            "fall back to retrieval-provided similarity_score."
        )
        return None

    try:
        _embedder = SentenceTransformer(_similarity_model_name)
        logger.info("Loaded embedding model %s", _similarity_model_name)
        return _embedder
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to load embedding model %s: %s", _similarity_model_name, exc
        )
        return None


def _compute_similarity(claim: str, snippets: list[str]) -> list[float]:
    """Compute cosine similarity between a claim and a list of snippets.

    Returns a list of floats in [0.0, 1.0].  Falls back to zeros if the
    embedding model is unavailable.
    """
    if not snippets:
        return []

    embedder = _load_embedder()
    if embedder is None:
        return [0.0] * len(snippets)

    try:
        import numpy as np  # type: ignore
        from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

        claim_emb = embedder.encode([claim], normalize_embeddings=True)
        snippet_embs = embedder.encode(snippets, normalize_embeddings=True)
        raw = cosine_similarity(claim_emb, snippet_embs)[0]
        return [float(max(0.0, min(1.0, s))) for s in raw]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Similarity computation failed: %s", exc)
        return [0.0] * len(snippets)


def _nli_predict(
    claim: str, snippets: list[str]
) -> list[tuple[str, float]]:
    """Run NLI inference over (snippet=premise, claim=hypothesis) pairs.

    Returns a list of ``(stance_label, confidence)`` tuples where
    ``stance_label`` is one of ``"entailment"``, ``"contradiction"``,
    ``"neutral"`` and ``confidence`` is in [0.0, 1.0].

    Falls back to ``("neutral", 0.0)`` per item if the NLI model is unavailable.
    """
    if not snippets:
        return []

    model, tokenizer, id2label = _load_nli()
    if model is None or tokenizer is None or not id2label:
        return [("neutral", 0.0)] * len(snippets)

    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        results: list[tuple[str, float]] = []
        batch_size = 8

        for i in range(0, len(snippets), batch_size):
            batch_snippets = snippets[i : i + batch_size]
            # Premise = evidence snippet, Hypothesis = claim
            inputs = tokenizer(
                batch_snippets,
                [claim] * len(batch_snippets),
                truncation=True,
                padding=True,
                return_tensors="pt",
                max_length=512,
            )

            with torch.no_grad():
                logits = model(**inputs).logits
                probs = F.softmax(logits, dim=-1)

            for prob in probs:
                idx = int(prob.argmax().item())
                label = id2label.get(idx, "neutral").lower()
                # Normalise label to the schema's StanceLabel values
                if label in ("entailment",):
                    label = "entailment"
                elif label in ("contradiction",):
                    label = "contradiction"
                else:
                    label = "neutral"
                confidence = float(max(0.0, min(1.0, prob[idx].item())))
                # Guard against truncated-snippet false contradictions when confidence is low
                if label == "contradiction" and confidence < 0.72:
                    label = "neutral"
                    confidence = float(max(0.0, min(1.0, prob[idx].item())))
                results.append((label, confidence))

        return results
    except Exception as exc:  # noqa: BLE001
        logger.warning("NLI inference failed: %s", exc)
        return [("neutral", 0.0)] * len(snippets)


def _build_premise(candidate: dict) -> str:
    """Combine article title and snippet without duplicating the title."""
    title = str(candidate.get("title", "") or "").strip()
    snippet = str(candidate.get("snippet", "") or "").strip()
    if title and snippet:
        if title.lower() in snippet.lower():
            return snippet
        return f"{title}. {snippet}"
    return snippet or title


def score_evidence(claim: str, candidates: list[dict]) -> list[dict]:
    """Score each retrieved article against the claim using NLI + similarity.

    Parameters
    ----------
    claim : str
        The cleaned claim (hypothesis for NLI).
    candidates : list[dict]
        Retrieval article dicts from :func:`app.retrieval.retrieve_evidence`.
        Each dict must contain at least ``title`` and ``snippet``; optional
        fields ``publisher``, ``published_at``, ``url``, ``reliability``,
        ``similarity_score`` are preserved.

    Returns
    -------
    list[dict]
        One dict per candidate, preserving all original retrieval metadata and
        adding/overwriting:

        * ``stance``          -- ``"entailment"``, ``"contradiction"``, or
          ``"neutral"`` (matches :class:`app.schemas.StanceLabel`).
        * ``stance_confidence`` -- float in [0.0, 1.0].
        * ``similarity_score`` -- float in [0.0, 1.0] (recomputed via
          sentence-embeddings when available; otherwise preserved from input).
    """
    if not candidates:
        return []

    premises = [_build_premise(c) for c in candidates]

    # NLI: premise = title + snippet, hypothesis = claim
    nli_results = _nli_predict(claim, premises)

    # Semantic similarity
    sim_scores = _compute_similarity(claim, premises)

    scored: list[dict] = []
    for idx, candidate in enumerate(candidates):
        item = dict(candidate)  # shallow copy; preserve all original metadata

        stance, stance_conf = nli_results[idx] if idx < len(nli_results) else ("neutral", 0.0)

        # Prefer freshly computed similarity; fall back to retrieval value
        if idx < len(sim_scores) and sim_scores[idx] > 0.0:
            item["similarity_score"] = round(sim_scores[idx], 4)
        elif "similarity_score" not in item or item["similarity_score"] is None:
            item["similarity_score"] = 0.0

        item["stance"] = stance
        item["stance_confidence"] = round(stance_conf, 4)

        scored.append(item)

    return scored
