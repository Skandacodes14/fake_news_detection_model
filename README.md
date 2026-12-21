# Fake News Detection Using NLP

A hybrid **Evidence Retrieval + Natural Language Inference (NLI) + Rule-Based Aggregation** fact-checking system that classifies claims into four verdicts:
* **Supported**
* **Contradicted**
* **Conflicting Evidence**
* **Insufficient Evidence**

---

## Project Structure

```text
fake_news_detection_model/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI routes (/, /health, /verify, /cache), CORS, TTLCache
│   │   ├── schemas.py           # Pydantic request/response models
│   │   ├── preprocessing.py     # Claim cleaning & query extraction (Member 1)
│   │   ├── nli_engine.py        # Sentence embeddings & NLI stance scoring (Member 1)
│   │   ├── aggregator.py        # Rule-based verdict & summary builder (Member 1)
│   │   ├── retrieval.py         # News/search API client & deduplication (Member 2)
│   │   └── config.py            # API keys, thresholds, publisher reliability map (Member 2)
│   ├── evaluation/
│   │   └── evaluation_pipeline.py  # Accuracy, Precision, Recall, F1 & latency benchmark
│   ├── tests/
│   │   └── test_api.py          # Automated FastAPI & evaluation tests
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── data/
    └── sample_claims.json         # Labeled evaluation claims
```

---

## Setup (macOS / Linux)

1. Create and activate a Python 3.10+ virtual environment (Python 3.11 recommended):
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```

---

## Running the Backend API

Start the FastAPI server from the repository root:

```bash
uvicorn app.main:app --app-dir backend --reload
```

To test the API and frontend UI **before** the NLP/retrieval modules are connected, enable mock mode:

```bash
MOCK_PIPELINE=1 uvicorn app.main:app --app-dir backend --reload
```

### Available Endpoints
* `GET /` — API welcome info and links
* `GET /health` — Service readiness (`status`, `pipeline_ready`, `cache_size`)
* `POST /verify` — Fact-check a claim (`{"claim": "...", "max_sources": 5, "use_cache": true}`)
* `DELETE /cache` — Clear all cached verification results
* `GET /docs` — Interactive Swagger UI

---

## Pipeline Contracts (For Members 1 & 2)

`backend/app/main.py` expects these four functions:

1. `preprocessing.preprocess_claim(claim: str) -> dict` returning `{"cleaned_claim": str, "query": str}`
2. `retrieval.retrieve_evidence(query: str, max_results: int = 10) -> list[dict]` returning items in this format:
   ```json
   {
     "title": "Article title",
     "snippet": "Relevant article text",
     "publisher": "Example News",
     "published_at": "2026-12-01",
     "url": "https://example.com/article",
     "reliability": 0.9
   }
   ```
3. `nli_engine.score_evidence(claim: str, candidates: list[dict]) -> list[dict]` adding `similarity_score`, `stance` (`entailment` / `contradiction` / `neutral`), and `stance_confidence`
4. `aggregator.aggregate_verdict(claim: str, scored_evidence: list[dict]) -> dict` returning `{"verdict": str, "confidence": float, "summary": str, "sources": list[dict]}`

---

## Running Evaluation Benchmarks

The evaluation dataset format, evidence-provenance fields, annotation checklist,
and split guidance are documented in [data/README.md](data/README.md). The
existing `data/sample_claims.json` is a small starter set, not a reviewed
benchmark; do not treat its scores as representative model accuracy until each
claim has been source-reviewed. Category metrics are included in the JSON
evaluation report. Use `--split development` while tuning and reserve
`--split test` for final checks.

Evaluate directly in Python:
```bash
python backend/evaluation/evaluation_pipeline.py --mode direct
```

Evaluate only the development split:
```bash
python backend/evaluation/evaluation_pipeline.py --mode direct --split development
```

Evaluate the locked test split:
```bash
python backend/evaluation/evaluation_pipeline.py --mode direct --split test
```

Evaluate against a running server (`http://127.0.0.1:8000/verify`) and save a JSON report:
```bash
python backend/evaluation/evaluation_pipeline.py --mode api --output eval_report.json
```

---

## Running Automated Tests

```bash
pytest backend/tests/test_api.py -v
```
