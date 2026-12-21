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
import re
from typing import Any

try:
    from . import config as _app_config
except ImportError:  # pragma: no cover - standalone import fallback
    _app_config = None

logger = logging.getLogger(__name__)

_NLI_CONTRADICTION_THRESHOLD = float(
    getattr(_app_config, "NLI_CONTRADICTION_THRESHOLD", 0.82)
)
_NLI_SNIPPET_CONTRADICTION_THRESHOLD = float(
    getattr(_app_config, "NLI_SNIPPET_CONTRADICTION_THRESHOLD", 0.90)
)
_NLI_CONTRADICTION_MARGIN = float(
    getattr(_app_config, "NLI_CONTRADICTION_MARGIN", 0.25)
)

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


_QUESTION_OR_LABEL_RE = re.compile(
    r"^(?:was|is|are|were|did|does|do|can|could|should|will|would|why|how|what|when|who)\b",
    re.IGNORECASE,
)
_REFUTATION_CUES = (
    "fact-check rating: false",
    "fact check rating: false",
    "pants on fire",
    "mostly false",
    "did not",
    "didn't",
    "not find",
    "not true",
    "no evidence",
    "no such",
    "no plans",
    "debunk",
    "hoax",
    "fabricated",
    "satire",
    "denied",
    "falsely claimed",
    "false claim",
    "is false",
    "are false",
    "was false",
    "baseless",
    "unfounded",
    "rumor",
    "rumour",
    "myth",
    "refut",
    "rejected",
    "declined",
    "remain unchanged",
    "remains unchanged",
    "never ",
)


def _is_question_or_label_headline(title: str) -> bool:
    """Return True if a headline is interrogative or a fact-check prefix rather than an assertion."""
    cleaned = (title or "").strip()
    if not cleaned:
        return False
    return cleaned.endswith("?") or bool(_QUESTION_OR_LABEL_RE.match(cleaned))


def _has_explicit_refutation_cue(text: str) -> bool:
    """Return True when text contains clear lexical negation/debunking cues."""
    lower = (text or "").lower()
    return any(cue in lower for cue in _REFUTATION_CUES)


def _extract_rating_polarity(rating: str) -> str:
    """Map ClaimReview rating strings to 'contradiction', 'entailment', or ''."""
    lower = (rating or "").strip().lower()
    if not lower:
        return ""
    false_tokens = (
        "false",
        "pants on fire",
        "fake",
        "fabricated",
        "incorrect",
        "misleading",
        "hoax",
        "satire",
        "scam",
        "altered",
        "miscaptioned",
        "unproven",
        "legend",
        "misattributed",
    )
    if any(tok in lower for tok in false_tokens) and "mostly true" not in lower:
        return "contradiction"
    if ("true" in lower or "correct" in lower) and "false" not in lower:
        return "entailment"
    return ""


def _split_into_chunks(text: str, max_chunks: int = 4) -> list[str]:
    """Split multi-sentence premises into short 1-2 sentence chunks for NLI."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= 240:
        return [cleaned]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if len(sentences) <= 1:
        return [cleaned]

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) < 110 and len(current) + 1 + len(sent) <= 320:
            current = f"{current} {sent}"
        else:
            chunks.append(current)
            current = sent
        if len(chunks) >= max_chunks:
            break
    if current and len(chunks) < max_chunks:
        chunks.append(current)
    return chunks or [cleaned]


def _nli_predict_probs(
    claim: str, premises: list[str]
) -> list[dict[str, float]]:
    """Run batched NLI inference and return full class probability dicts per premise."""
    if not premises:
        return []

    model, tokenizer, id2label = _load_nli()
    if model is None or tokenizer is None or not id2label:
        return [{"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0}] * len(premises)

    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        results: list[dict[str, float]] = []
        batch_size = 1

        for i in range(0, len(premises), batch_size):
            batch_premises = premises[i : i + batch_size]
            inputs = tokenizer(
                batch_premises,
                [claim] * len(batch_premises),
                truncation=True,
                padding=True,
                return_tensors="pt",
                max_length=512,
            )

            with torch.inference_mode():
                logits = model(**inputs).logits
                probs = F.softmax(logits, dim=-1)

            for prob in probs:
                dist = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
                for idx, val in enumerate(prob):
                    raw_label = id2label.get(idx, "neutral").lower()
                    float(val.item())
                    if raw_label == "entailment":
                        dist["entailment"] += float(val.item())
                    elif raw_label == "contradiction":
                        dist["contradiction"] += float(val.item())
                    else:
                        dist["neutral"] += float(val.item())
                results.append(dist)

        return results
    except Exception as exc:  # noqa: BLE001
        logger.warning("NLI inference failed: %s", exc)
        return [{"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0}] * len(premises)


def nli_predict(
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

    dists = _nli_predict_probs(claim, snippets)
    results: list[tuple[str, float]] = []
    for dist in dists:
        label = max(dist, key=lambda key: dist[key])
        conf = float(max(0.0, min(1.0, dist[label])))
        if label == "contradiction" and (
            conf < _NLI_CONTRADICTION_THRESHOLD
            or (conf - max(dist["entailment"], dist["neutral"])) < _NLI_CONTRADICTION_MARGIN
        ):
            label = "neutral"
        results.append((label, conf))
    return results


def _resolve_candidate_stance(
    candidate: dict,
    premise: str,
    chunk_texts: list[str],
    chunk_dists: list[dict[str, float]],
) -> tuple[str, float]:
    """Combine chunk-level NLI probabilities with headline and ClaimReview safeguards."""
    if not chunk_dists:
        return "neutral", 0.0

    title = str(candidate.get("title", "") or "").strip()
    has_full_text = bool(candidate.get("has_full_text"))
    is_question = _is_question_or_label_headline(title)
    rating_polarity = _extract_rating_polarity(str(candidate.get("claim_review_rating") or ""))

    best_ent = max(d["entailment"] for d in chunk_dists)
    best_neu = max(d["neutral"] for d in chunk_dists)

    if rating_polarity == "contradiction":
        raw_max_con = max(d["contradiction"] for d in chunk_dists)
        return "contradiction", float(max(0.90, raw_max_con))
    if rating_polarity == "entailment":
        return "entailment", float(max(0.88, best_ent))

    valid_cons: list[tuple[int, float, bool]] = []
    for chunk_idx, (c_text, d) in enumerate(zip(chunk_texts, chunk_dists)):
        p_con = d["contradiction"]
        margin = p_con - max(d["entailment"], d["neutral"])
        has_cue = _has_explicit_refutation_cue(c_text)

        if is_question and not has_full_text and not has_cue:
            continue

        if has_cue:
            threshold = _NLI_CONTRADICTION_THRESHOLD
            req_margin = 0.15
        else:
            # Without explicit negation/debunking cues, require very high certainty
            # so missing dates or different story angles don't trigger false contradictions.
            threshold = 0.975 if has_full_text else max(_NLI_SNIPPET_CONTRADICTION_THRESHOLD, 0.95)
            req_margin = 0.60

        if p_con >= threshold and margin >= req_margin:
            valid_cons.append((chunk_idx, p_con, has_cue))

    # Avoid letting a single tangential tail paragraph trigger a false contradiction
    confirmed_cons = [
        p_con
        for chunk_idx, p_con, has_cue in valid_cons
        if has_cue or chunk_idx == 0 or len(valid_cons) >= 2
    ]
    best_con = max(confirmed_cons) if confirmed_cons else 0.0
    if not any(has_cue for _, _, has_cue in valid_cons) and best_ent >= 0.30:
        best_con = 0.0

    if best_ent >= 0.50 and best_ent >= best_con:
        return "entailment", float(min(1.0, best_ent))
    if best_con > 0.0 and best_con > best_ent:
        return "contradiction", float(min(1.0, best_con))

    return "neutral", float(min(1.0, best_neu))


def _build_premise(candidate: dict) -> str:
    """Combine evidence_text or article title/snippet while avoiding misleading question titles."""
    title = str(candidate.get("title", "") or "").strip()
    evidence_text = str(candidate.get("evidence_text", "") or "").strip()
    snippet = str(candidate.get("snippet", "") or "").strip()
    is_question = _is_question_or_label_headline(title)

    if evidence_text:
        if not title or is_question or title.lower() in evidence_text.lower():
            return evidence_text
        return f"{title}. {evidence_text}"

    if title and snippet:
        if is_question and snippet.lower().startswith(title.lower()):
            remainder = snippet[len(title) :].lstrip(" .:-–—")
            if len(remainder) >= 30:
                return remainder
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
    model, tokenizer, id2label = _load_nli()

    if model is None or tokenizer is None or not id2label:
        nli_results = [("neutral", 0.0)] * len(candidates)
    else:
        flat_chunks: list[str] = []
        chunk_spans: list[tuple[int, int]] = []
        for premise in premises:
            chunks = _split_into_chunks(premise)
            start = len(flat_chunks)
            flat_chunks.extend(chunks)
            chunk_spans.append((start, len(flat_chunks)))

        flat_dists = _nli_predict_probs(claim, flat_chunks)
        nli_results = []
        for candidate, premise, (start, end) in zip(candidates, premises, chunk_spans):
            c_texts = flat_chunks[start:end]
            c_dists = flat_dists[start:end]
            nli_results.append(_resolve_candidate_stance(candidate, premise, c_texts, c_dists))

    # Semantic similarity
    sim_scores = _compute_similarity(claim, premises)

    scored: list[dict] = []
    for idx, candidate in enumerate(candidates):
        item = dict(candidate)  # shallow copy; preserve all original metadata

        stance, stance_conf = nli_results[idx] if idx < len(nli_results) else ("neutral", 0.0)

        # Prefer freshly computed similarity; for full-text enriched items keep the higher match
        existing_sim = float(item.get("similarity_score") or 0.0)
        if idx < len(sim_scores) and sim_scores[idx] > 0.0:
            if item.get("has_full_text"):
                item["similarity_score"] = round(max(existing_sim, sim_scores[idx]), 4)
            else:
                item["similarity_score"] = round(sim_scores[idx], 4)
        elif "similarity_score" not in item or item["similarity_score"] is None:
            item["similarity_score"] = 0.0

        item["stance"] = stance
        item["stance_confidence"] = round(stance_conf, 4)

        scored.append(item)

    return scored
