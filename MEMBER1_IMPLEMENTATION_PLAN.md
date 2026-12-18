# Member 1 Implementation Plan — Fake News Detection Using NLP

**Repository root:** `C:\Users\Skanda Datta H\Downloads\fake_news_detection_model-main\fake_news_detection_model-main`

**Modules owned by Member 1:** `preprocessing.py`, `nli_engine.py`, `aggregator.py`

**Status:** Analysis only. No project files were created, edited, deleted, renamed, or overwritten (other than this analysis document itself, which is a new standalone file). No packages installed. No git commands run.

---

## 1. How the application accepts a user claim

### Frontend (`frontend/app.js`, `requestVerification`)
- Submits `POST http://127.0.0.1:8000/verify` with JSON body:
  ```json
  { "claim": "<text>", "max_sources": 10, "use_cache": true }
  ```
- Text tab reads `<textarea id="claim-input">` (client-side validation: min 5 chars, max 2000).
- URL tab submits a URL; your modules only ever receive the `claim` string. URL handling is the frontend / Member 3 concern.

### Backend (`backend/app/main.py`, `POST /verify`)
- Pydantic `VerifyRequest.claim: str` with `min_length=5`, `max_length=2000`.
- Claim is whitespace-collapsed via the `strip_and_validate_claim` field validator.
- Returns a `VerifyResponse` (see section 7).

## 2. End-to-end data flow (preprocessing → retrieval → NLI → aggregator → main)

`main.py:run_verification_pipeline(claim, max_sources)` orchestrates the 4 stages exactly like this:

```python
prep_result = preprocess_claim(claim)                          # YOUR module
if isinstance(prep_result, dict):
    cleaned_claim = prep_result.get("cleaned_claim", claim)
    search_query  = prep_result.get("query", cleaned_claim)
else:
    cleaned_claim = claim
    search_query  = str(prep_result)

candidates = retrieve_evidence(search_query, max_results=max_sources * 2)   # Member 2's module
scored_evidence = score_evidence(cleaned_claim, candidates)                 # YOUR module
## 3. Exact structure of retrieved news articles (retrieval output)

`retrieval.py` (Member 2, already implemented) `_normalize_article` produces each candidate as:

| Key | Type | Source / Notes |
|-----|------|----------------|
| `title` | `str` | raw `title`, fallback `"Untitled"` |
| `snippet` | `str` | `title + ". " + description` (combined), fallback title or description |
| `publisher` | `str` | raw `source.name`, fallback `"Unknown"` |
| `published_at` | `Optional[str]` | raw `publishedAt`/`published_at` ISO string, or `None` |
| `url` | `str` | raw `url` |
| `reliability` | `float` [0,1] | `get_publisher_score(url)` from `TRUSTED_DOMAINS`, default `DEFAULT_RELIABILITY_SCORE=0.50` |
| `similarity_score` | `float` [0,1] | added by `filter_and_rank_evidence` (cosine similarity, clamped) |

`retrieve_evidence(claim, queries=None, top_k=TOP_K_EVIDENCE)` returns `list[dict]` of the above.

**Mock cache note:** `backend/.env.example` sets `USE_MOCK_CACHE=true`. With that, `retrieval.load_mock_evidence` reads `data/mock_retrieval.json`, which has shape:

```json
[
  {
    "claim": "...",
    "articles": [
## 4. How publisher, date, URL, article text, and reliability are represented

These map to the `SourceEvidence` schema (`backend/app/schemas.py`):

| Concept | Schema field | Type | Notes |
|---------|-------------|------|-------|
| Publisher | `publisher` | `str` | from retrieval |
| Date | `published_at` | `Optional[str]` | ISO string, may be `None` |
| URL | `url` | `str` | direct link |
| Article text | `snippet` | `str` | combined title + description (retrieval) |
| Reliability | `reliability` | `float` | [0.0, 1.0], defaults to 0.5 if missing/None |

`SourceEvidence` adds NLI-specific fields your modules must populate:
## 5. How nli_engine.py should receive the claim and articles

Per `main.py` line 187:

```python
scored_evidence = score_evidence(cleaned_claim, candidates)
```

**Required signature:**

```python
def score_evidence(claim: str, candidates: list[dict]) -> list[dict]:
```

- `claim` — the cleaned claim string (from preprocessing)
- `candidates` — list of retrieval article dicts (each has `title`, `snippet`, `publisher`, `published_at`, `url`, `reliability`, `similarity_score`)
- Returns a list of dicts, one per candidate, each **SourceEvidence-compatible**: all retrieval fields plus `stance` and `stance_confidence`

**Per-item NLI output example:**

```python
{
    "title": "ISRO confirmed the Vikram lander made a soft landing...",
    "snippet": "ISRO confirmed the Vikram lander made a soft landing near the moon's south pole region.",
    "publisher": "The Hindu",
    "published_at": "2023-08-23T12:40:00Z",
    "url": "https://www.thehindu.com/...",
## 6. How aggregator.py should receive NLI results

Per `main.py` lines 188–202:

```python
aggregated = aggregate_verdict(cleaned_claim, scored_evidence)
raw_sources = aggregated.get("sources", scored_evidence)[:max_sources]
...
return {
    "claim": cleaned_claim,
    "verdict": aggregated["verdict"],
    "confidence": float(aggregated["confidence"]),
    "summary": aggregated["summary"],
    "sources": sources,
}
```

**Required signature:**

```python
def aggregate_verdict(claim: str, scored_evidence: list[dict]) -> dict:
```

- `claim` — cleaned claim string
- `scored_evidence` — list of dicts from `nli_engine.score_evidence` (each with `stance`, `stance_confidence`, `similarity_score`, `reliability`, plus `title/snippet/publisher/url/published_at`)
- Returns a dict with keys:
## 7. How main.py expects the final verdict

`VerifyResponse` (`backend/app/schemas.py`):

```json
{
  "claim": "WHO declared a new global health emergency in 2024.",
  "verdict": "Supported",
  "confidence": 0.86,
  "summary": "Multiple reliable outlets corroborate this claim.",
  "sources": [
    {
      "title": "...",
      "snippet": "...",
      "publisher": "Reuters",
      "published_at": "2026-12-01",
      "url": "https://reuters.com/...",
      "reliability": 1.0,
      "similarity_score": 0.88,
      "stance": "entailment",
      "stance_confidence": 0.91
    }
  ],
  "cached": false,
  "latency_ms": 123.4
}
```

`verdict` must be exactly one of `VerdictLabel`:
- `"Supported"`
- `"Contradicted"`
- `"Conflicting Evidence"`
## 8. Existing schemas that must be followed

All in `backend/app/schemas.py`:

| Schema | Role | Fields your module must respect |
|--------|------|---------------------------------|
| `VerifyRequest` | API input | `claim` (str, 5–2000), `max_sources` (1–20), `use_cache` (bool) |
| `VerdictLabel` (enum) | Final verdict | `Supported` \| `Contradicted` \| `Conflicting Evidence` \| `Insufficient Evidence` |
| `StanceLabel` (enum) | Per-source NLI label | `entailment` \| `contradiction` \| `neutral` |
| `SourceEvidence` | Per-source output | `title`, `snippet`, `publisher`, `published_at` (opt), `url`, `reliability` (default 0.5), `similarity_score`, `stance`, `stance_confidence` |
## 9. Dependencies — installed vs. required

### Already installed (via `py -m pip list`)
`fastapi 0.136.3`, `uvicorn 0.55.0`, `pydantic 2.13.5`, `scikit-learn 1.9.0`, `numpy 2.4.6`, `pandas 3.0.6`, `requests 2.34.2`, `python-dotenv 1.0.1`, `pytest 8.3.3`, `torch 2.13.0`, `huggingface_hub 1.33.0`

### NOT installed (blockers for your intended models)
- `sentence-transformers` — required by `retrieval.py` (`SentenceTransformer`) **and** the natural way to load `cross-encoder/nli-deberta-v3-small`
- `transformers` — alternative way to load the cross-encoder
- `nltk` — commented out in `requirements.txt`, not installed
## 10. Placeholders vs. already implemented

| File | Status | Owner | Notes |
|------|--------|-------|-------|
| `backend/app/preprocessing.py` | **EMPTY (0 bytes)** — placeholder | Member 1 (you) | Implement `preprocess_claim` |
| `backend/app/nli_engine.py` | **EMPTY (0 bytes)** — placeholder | Member 1 (you) | Implement `score_evidence` |
| `backend/app/aggregator.py` | **EMPTY (0 bytes)** — placeholder | Member 1 (you) | Implement `aggregate_verdict` |
| `backend/app/main.py` | Implemented | Member 3 | FastAPI app, `/verify`, `/health`, `/cache`, `run_verification_pipeline` — do not modify |
| `backend/app/schemas.py` | Implemented | Member 3 | Pydantic schemas — follow exactly |
| `backend/app/config.py` | Implemented | Member 3 | Env config, `TRUSTED_DOMAINS`, model names |
| `backend/app/retrieval.py` | Implemented | Member 2 | `retrieve_evidence`, `filter_and_rank_evidence`, `get_publisher_score` — do not modify |
| `backend/app/__init__.py` | Implemented | — | Package docstring only |
| `backend/evaluation/` | Implemented | Member 3 | `evaluate_pipeline.py`, `evaluation_pipeline.py`, `_evaluation_helper.py` |
| `backend/tests/test_api.py` | Implemented | Member 3 | Tests API + evaluation; mocks `run_verification_pipeline` |
| `frontend/` | Implemented | Member 4 | `index.html`, `app.js` — consumes `/verify` |
## Integration points summary (your 3 modules)

| Module | Function | Called by | Input | Output |
|--------|----------|-----------|-------|--------|
| `preprocessing.py` | `preprocess_claim(claim: str) -> dict` | `main.py` | raw claim string | `{"cleaned_claim": str, "query": str}` |
| `nli_engine.py` | `score_evidence(claim: str, candidates: list[dict]) -> list[dict]` | `main.py` | cleaned claim + retrieval article dicts | list of SourceEvidence-compatible dicts + `stance` + `stance_confidence` |
## Proposed function signatures with input/output examples

### preprocessing.py

```python
def preprocess_claim(claim: str) -> dict:
    """Normalize a user claim for retrieval.

    Returns a dict that main.py reads as:
      cleaned_claim = result.get("cleaned_claim", claim)
      search_query  = result.get("query", cleaned_claim)
    """
    cleaned = " ".join((claim or "").strip().split())
    return {"cleaned_claim": cleaned, "query": cleaned}
### nli_engine.py

```python
def score_evidence(claim: str, candidates: list[dict]) -> list[dict]:
    """Score each retrieved article against the claim using NLI.

    Each output dict mirrors the input retrieval dict and adds:
      stance:        "entailment" | "contradiction" | "neutral"
      stance_confidence: float in [0.0, 1.0]
    """
    ...
```

**Input:**
```python
claim = "ISRO successfully launched its Chandrayaan-3 mission to the lunar south pole."
candidates = [{
    "title": "Chandrayaan-3 lander touches down near lunar south pole",
    "snippet": "ISRO confirmed the Vikram lander made a soft landing near the moon's south pole region.",
    "publisher": "The Hindu",
    "published_at": "2023-08-23T12:40:00Z",
    "url": "https://www.thehindu.com/...",
    "reliability": 0.95,
    "similarity_score": 0.91,
}]
```

**Output:**
```python
[{
    "title": "Chandrayaan-3 lander touches down near lunar south pole",
    "snippet": "ISRO confirmed the Vikram lander made a soft landing near the moon's south pole region.",
    "publisher": "The Hindu",
    "published_at": "2023-08-23T12:40:00Z",
    "url": "https://www.thehindu.com/...",
    "reliability": 0.95,
    "similarity_score": 0.91,
    "stance": "entailment",
### aggregator.py

```python
def aggregate_verdict(claim: str, scored_evidence: list[dict]) -> dict:
    """Combine NLI stances into a single final verdict.

    Returns dict with keys: verdict, confidence, summary, sources.
    """
    ...
```

**Suggested verdict logic (rule-based, deterministic — no extra model):**
- No sources → `"Insufficient Evidence"`, low confidence
- Weight each source by `reliability * similarity_score * stance_confidence`
- Sum weights per stance (`entailment`, `contradiction`, `neutral`)
- If entailment weight dominates clearly → `"Supported"`
- If contradiction weight dominates clearly → `"Contradicted"`
- If both entailment and contradiction have substantial weight → `"Conflicting Evidence"`
- Otherwise (mostly neutral / weak) → `"Insufficient Evidence"`
- `confidence` = normalized margin between top two stance weights, clamped [0,1]
- `summary` = human-readable string explaining the aggregation
- `sources` = the scored_evidence list (main.py slices to `max_sources`)

**Output example:**
```python
{
    "verdict": "Supported",
    "confidence": 0.82,
## Interface mismatches / clarifications needing team approval

1. **`retrieve_evidence` keyword mismatch (blocking for end-to-end run):**
   - `main.py` calls `retrieve_evidence(search_query, max_results=max_sources * 2)` (line 186)
   - `retrieval.py` defines `retrieve_evidence(claim, queries=None, top_k=TOP_K_EVIDENCE)` — there is **no** `max_results` parameter → this will raise `TypeError` when the live pipeline runs.
   - This is a Member 2 / Member 3 interface mismatch, not yours to fix (teammate code must be preserved). Flag it: either `main.py` must pass `top_k=` instead of `max_results=`, or `retrieval.py` must accept `max_results`. Needs team clarification before the pipeline can run end-to-end.

2. **Missing NLP dependencies (blocker):**
   - `sentence-transformers`, `transformers`, and `nltk` are **not installed**. `retrieval.py` already imports `SentenceTransformer`, and your intended `cross-encoder/nli-deberta-v3-small` requires one of these. The environment cannot run the pipeline as-is. Package installation is deferred per your rules — needs environment setup before you can implement/test `nli_engine` meaningfully.

3. **News API key:**
   - Live retrieval needs `NEWS_API_KEY`; `.env.example` has a placeholder. With `USE_MOCK_CACHE=true` (the default), retrieval falls back to `data/mock_retrieval.json`, which only contains articles for the Chandrayaan-3 claim. Other claims yield empty results unless mock cache is populated or a real API key is configured.

## Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| `sentence-transformers` / `transformers` not installed | nli_engine and retrieval cannot load models | Defer install per rules; document as environment prerequisite |
| `max_results` vs `top_k` mismatch between main.py and retrieval.py | Live pipeline raises TypeError | Flag to team; do not modify teammate code |
| No NEWS_API_KEY + mock cache only has one claim | Most claims return no sources → Insufficient Evidence | Populate `data/mock_retrieval.json` with more claims, or configure API key |
| NLI model download at runtime (no network) | Cold-start failure | Consider lazy-loading with try/except and graceful degradation |
| `StanceLabel` / `VerdictLabel` case-sensitivity | 422 validation errors from Pydantic | Emit enum values exactly as defined |

## Deliverable status

This is **analysis only**, as requested. No files have been created, edited, deleted, renamed, or overwritten (other than this analysis document itself, which is a new standalone file). No packages installed. No git commands run.

**I am stopping here and waiting for your approval** before implementing `preprocessing.py`, `nli_engine.py`, and `aggregator.py`. Once you approve, I will:

1. Confirm the `max_results` / `top_k` mismatch is resolved (or decide how to handle it within my modules without touching teammate code).
2. Confirm the environment has `sentence-transformers` / `transformers` available (or plan a graceful degradation).
3. Implement the three modules with the exact signatures above, following `schemas.py` strictly.

Please reply with your approval or any clarifications (especially on items 1 and 2).

4. **Aggregator verdict confidence range:**
   - `VerifyResponse.confidence` is validated `ge=0.0, le=1.0`. Your aggregator must clamp to [0,1] and cast to `float` (main.py does `float(aggregated["confidence"])` already).

5. **`central_claim` in history:**
   - Frontend history reads `result.central_claim || result.claim`. Your aggregator output lacks `central_claim`, but main.py returns `claim` so the frontend falls back correctly. No action needed, but worth noting.

    "summary": "Two reliable publishers (The Hindu, Reuters) entail the claim with high similarity; no contradicting sources found.",
    "sources": [ {...stance: entailment...}, {...stance: entailment...} ],
}
```

    "stance_confidence": 0.87,
}]
```

Your intended model: `cross-encoder/nli-deberta-v3-small` (claim ↔ snippet pairs → entailment/contradiction/neutral + score).

```

**Input:** `"  WHO   declared a global health emergency in 2024.  "`  
**Output:** `{"cleaned_claim": "WHO declared a global health emergency in 2024.", "query": "WHO declared a global health emergency in 2024."}`

| `aggregator.py` | `aggregate_verdict(claim: str, scored_evidence: list[dict]) -> dict` | `main.py` | cleaned claim + NLI-scored evidence | `{"verdict": str, "confidence": float, "summary": str, "sources": list[dict]}` |

| `backend/requirements.txt`, `.env.example` | Implemented | Member 3 | `USE_MOCK_CACHE=true` default |


`backend/requirements.txt` has `nltk`, `pandas`, `numpy`, `transformers`, `sentence-transformers`, `torch`, `requests` all **commented out** (not pinned), so they're not declared as hard dependencies. `config.py` defaults `EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2`, which `retrieval.py` loads via `SentenceTransformer(...)`.

**Consequence:** Even `retrieval.py` cannot run in the current environment without `sentence-transformers`. Your nli_engine using `cross-encoder/nli-deberta-v3-small` has the same blocker. Per the rules, packages are not installed during this analysis phase — this must be flagged as a blocker requiring environment setup before implementation/testing.

| `VerifyResponse` | API output | `claim`, `verdict`, `confidence`, `summary`, `sources`, `cached`, `latency_ms` |

Your aggregator's `verdict` string must match `VerdictLabel` exactly (case-sensitive), and each source dict's `stance` must match `StanceLabel` exactly.

- `"Insufficient Evidence"`

`confidence` must be `float` in `[0.0, 1.0]`. `summary` is a non-empty `str`. `sources` is a list of `SourceEvidence` objects (main.py coerces plain dicts via `SourceEvidence(**src)`, so your dict keys must match exactly).

The frontend (`frontend/app.js`) maps these verdicts case-insensitively via `resolveAssessment`: `"supported"`, `"contradicted"`, `"conflicting evidence"`, `"insufficient evidence"`. It also reads `data.central_claim || data.claim` for history display — your aggregator output does not include `central_claim`, but main.py returns `claim` which the frontend falls back to, so this is fine.

  - `verdict`: one of `"Supported"`, `"Contradicted"`, `"Conflicting Evidence"`, `"Insufficient Evidence"` (must match `VerdictLabel` enum values exactly)
  - `confidence`: `float` in [0.0, 1.0]
  - `summary`: `str` human-readable explanation
  - `sources`: `list[dict]` where each dict is `SourceEvidence`-compatible (all 9 fields)

main.py slices `sources` to `max_sources` and coerces each into `SourceEvidence(**src)` if it isn't already one.

    "reliability": 0.95,
    "similarity_score": 0.91,
    "stance": "entailment",        # StanceLabel
    "stance_confidence": 0.87      # float 0-1
}
```

Your intended model: `cross-encoder/nli-deberta-v3-small` (claim ↔ snippet pairs → entailment/contradiction/neutral + score).

- `similarity_score: float` [0,1] (from retrieval)
- `stance: StanceLabel` — `"entailment"`, `"contradiction"`, or `"neutral"` (your nli_engine)
- `stance_confidence: float` [0,1] (your nli_engine)

      { "title": "...", "description": "...", "url": "...", "publishedAt": "...", "source": { "name": "..." } }
    ]
  }
]
```

aggregated = aggregate_verdict(cleaned_claim, scored_evidence)              # YOUR module

raw_sources = aggregated.get("sources", scored_evidence)[:max_sources]
sources = [src if isinstance(src, SourceEvidence) else SourceEvidence(**src) for src in raw_sources]

return {
    "claim": cleaned_claim,
    "verdict": aggregated["verdict"],
    "confidence": float(aggregated["confidence"]),
    "summary": aggregated["summary"],
    "sources": sources,
}
```

This is the exact contract your three modules must satisfy. `main.py` is Member 3's code — do not modify it.
