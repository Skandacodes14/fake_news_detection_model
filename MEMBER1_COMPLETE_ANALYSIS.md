# Member 1 Complete Implementation Analysis — Fake News Detection Using NLP

**Repository root:** `C:\Users\Skanda Datta H\Downloads\fake_news_detection_model-main\fake_news_detection_model-main`

**Modules owned by Member 1:** `preprocessing.py`, `nli_engine.py`, `aggregator.py`

**Status:** Analysis only (Phase 1 + Phase 2). No project files were created, edited, deleted, renamed, or overwritten (other than this analysis document itself). No packages installed. No git commands run.

---

## Repository Overview

| Path | Status | Owner | Notes |
|------|--------|-------|-------|
| `backend/app/preprocessing.py` | **EMPTY (0 bytes)** — placeholder | Member 1 (you) | Implement `preprocess_claim` |
| `backend/app/nli_engine.py` | **EMPTY (0 bytes)** — placeholder | Member 1 (you) | Implement `score_evidence` |
| `backend/app/aggregator.py` | **EMPTY (0 bytes)** — placeholder | Member 1 (you) | Implement `aggregate_verdict` |
| `backend/app/main.py` | Implemented | Member 3 | FastAPI app, `/verify`, `/health`, `/cache`, `run_verification_pipeline` — do not modify |
| `backend/app/schemas.py` | Implemented | Member 3 | Pydantic schemas — follow exactly |
| `backend/app/config.py` | Implemented | Member 3 | Env config, `TRUSTED_DOMAINS`, model names |
## How the Application Accepts a User Claim

### Frontend (`frontend/app.js`, `requestVerification`)
- Submits `POST http://127.0.0.1:8000/verify` with JSON body:
  ```json
  { "claim": "<text>", "max_sources": 10, "use_cache": true }
  ```
- Text tab reads `<textarea id="claim-input">` (client-side validation: min 5 chars, max 2000).
- URL tab submits a URL; your modules only ever receive the `claim` string. URL handling is the frontend / Member 3 concern.

### Backend (`backend/app/main.py`, `POST /verify`)
- Pydantic `VerifyRequest.claim: str` with `min_length=5`, `max_length=2000`.
- Claim is whitespace-collapsed via the `strip_and_validate_claim` field validator (`" ".join(value.split())`).
- Returns a `VerifyResponse`.

## End-to-End Data Flow

`main.py:run_verification_pipeline(claim, max_sources)` orchestrates the 4 stages exactly like this:

```python
prep_result = preprocess_claim(claim)                          # YOUR module
if isinstance(prep_result, dict):
    cleaned_claim = prep_result.get("cleaned_claim", claim)
    search_query = prep_result.get("query", cleaned_claim)
else:
    cleaned_claim = claim
    search_query = str(prep_result)

candidates = retrieve_evidence(search_query, max_results=max_sources * 2)   # Member 2's module
scored_evidence = score_evidence(cleaned_claim, candidates)                 # YOUR module
aggregated = aggregate_verdict(cleaned_claim, scored_evidence)              # YOUR module

raw_sources = aggregated.get("sources", scored_evidence)[:max_sources]
sources = [src if isinstance(src, SourceEvidence) else SourceEvidence(**src) for src in raw_sources]

return {
## Retrieval Interface (Phase 2 Detailed Analysis)

### Exact function signature (`backend/app/retrieval.py`, lines 241–245)

```python
def retrieve_evidence(
    claim: str,
    queries: list[str] | None = None,
    top_k: int = TOP_K_EVIDENCE,
) -> list[dict[str, Any]]:
```

### Parameter details

| Parameter | Type | Default | Meaning |
|-----------|------|---------|---------|
| `claim` | `str` | required | The search claim (whitespace-stripped internally) |
| `queries` | `Optional[list[str]]` | `None` | Optional alternative search queries; if `None`, defaults to `[clean_claim]` |
| `top_k` | `int` | `TOP_K_EVIDENCE` (config default `5`) | Maximum number of ranked results returned |

### The `max_results` vs `top_k` mismatch (confirmed blocker)

`backend/app/main.py` line 186:
```python
candidates = retrieve_evidence(search_query, max_results=max_sources * 2)
```

`retrieve_evidence` has **no** `max_results` parameter. Passing `max_results=` as a keyword argument will raise:
`TypeError: retrieve_evidence() got an unexpected keyword argument 'max_results'`

### Can main.py be adapted without changing retrieval.py?
## Exact Structure of Retrieved News Articles

`retrieval.py` `_normalize_article` (lines 48–78) produces each candidate as:

| Key | Type | Source / Notes |
|-----|------|----------------|
| `title` | `str` | raw `title`, fallback `"Untitled"` |
| `snippet` | `str` | `title + ". " + description` (combined), fallback title or description |
| `publisher` | `str` | raw `source.name`, fallback `"Unknown"` |
| `published_at` | `Optional[str]` | raw `publishedAt`/`published_at` ISO string, or `None` |
| `url` | `str` | raw `url` |
| `reliability` | `float` [0,1] | `get_publisher_score(url)` from `TRUSTED_DOMAINS`, default `DEFAULT_RELIABILITY_SCORE=0.50` |
| `similarity_score` | `float` [0,1] | added by `filter_and_rank_evidence` (cosine similarity, clamped) |

`retrieve_evidence()` returns `list[dict]` of the above.

### Mock cache note
`backend/.env.example` sets `USE_MOCK_CACHE=true`. With that, `retrieval.load_mock_evidence` reads `data/mock_retrieval.json`, which has shape:

```json
[
  {
    "claim": "...",
    "articles": [
      { "title": "...", "description": "...", "url": "...", "publishedAt": "...", "source": { "name": "..." } }
    ]
  }
]
```

## How Publisher, Date, URL, Article Text, and Reliability Are Represented

These map to the `SourceEvidence` schema (`backend/app/schemas.py`):

| Concept | Schema field | Type | Notes |
|---------|-------------|------|-------|
| Publisher | `publisher` | `str` | from retrieval |
| Date | `published_at` | `Optional[str]` | ISO string, may be `None` |
| URL | `url` | `str` | direct link |
| Article text | `snippet` | `str` | combined title + description (retrieval) |
| Reliability | `reliability` | `float` | [0.0, 1.0], defaults to 0.5 if missing/None |

`SourceEvidence` adds NLI-specific fields your modules must populate:
- `similarity_score: float` [0,1] (from retrieval)
- `stance: StanceLabel` — `"entailment"`, `"contradiction"`, or `"neutral"` (your nli_engine)
- `stance_confidence: float` [0,1] (your nli_engine)


**Yes.** The smallest compatible fix is a one-word change on `main.py` line 186:

```python
# BEFORE (broken):
candidates = retrieve_evidence(search_query, max_results=max_sources * 2)

# AFTER (fixed):
candidates = retrieve_evidence(search_query, top_k=max_sources * 2)
```

This requires no change to `retrieval.py`. However, `main.py` is Member 3's code and per the rules must be preserved — so this change requires team coordination/approval.

    "claim": cleaned_claim,
    "verdict": aggregated["verdict"],
    "confidence": float(aggregated["confidence"]),
    "summary": aggregated["summary"],
    "sources": sources,
}
```

This is the exact contract your three modules must satisfy. `main.py` is Member 3's code — do not modify it.

| `backend/app/retrieval.py` | Implemented | Member 2 | `retrieve_evidence`, `filter_and_rank_evidence`, `get_publisher_score` — do not modify |
| `backend/app/__init__.py` | Implemented | — | Package docstring only |
| `backend/evaluation/` | Implemented | Member 3 | `evaluate_pipeline.py`, `evaluation_pipeline.py`, `_evaluation_helper.py` |
| `backend/tests/test_api.py` | Implemented | Member 3 | Tests API + evaluation; mocks `run_verification_pipeline` |
| `frontend/` | Implemented | Member 4 | `index.html`, `app.js` — consumes `/verify` |
| `backend/requirements.txt`, `.env.example` | Implemented | Member 3 | `USE_MOCK_CACHE=true` default |
