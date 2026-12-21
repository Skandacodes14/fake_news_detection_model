# Building the labeled evaluation dataset

## Current status

`sample_claims.json` currently contains 12 starter claims. Treat these as
unreviewed examples until an annotator records and checks their evidence. They
are not a sufficiently large or provenance-backed benchmark. This repository
does not automatically fetch labels or establish that a claim's current label
is correct.

## Record format

Keep the existing required keys and add the following fields to reviewed
records:

```json
{
  "id": "claim-0001",
  "claim": "A short, atomic, checkable factual statement.",
  "expected_verdict": "Supported",
  "category": "public_health",
  "split": "development",
  "review_status": "verified",
  "annotated_at": "2026-12-21",
  "evidence": [
    {
      "url": "https://authoritative.example/source",
      "publisher": "Publisher or organization",
      "published_at": "2026-12-01",
      "stance": "supports",
      "note": "Briefly state what this source establishes."
    }
  ]
}
```

Allowed verdicts are `Supported`, `Contradicted`, `Conflicting Evidence`, and
`Insufficient Evidence`. Use `split` values `development` or `test`. Keep the
test split locked: do not use it to tune prompts, thresholds, retrieval, or
models. Assign related paraphrases and claims about the same event to one split
to avoid leakage. `review_status` should be `verified` only after the evidence
and verdict have been checked; use `needs_review` while work is incomplete.

For each record:

1. Phrase one atomic claim and retain relevant dates/numbers in the text.
2. Find evidence independent of the model being evaluated; prefer primary
   records and authoritative sources.
3. Add source URLs, publication dates where available, and a concise rationale.
4. Apply the label definitions consistently. `Insufficient Evidence` means
   evidence is not adequate either way, not that a search happened to fail.
   `Conflicting Evidence` requires credible sources that actually disagree.
5. Have a second reviewer independently check ambiguous records and resolve
   disagreements before marking them `verified`.
6. Balance labels and categories, and include realistic difficult claims rather
   than only easy or obviously fabricated examples.

Aim first for roughly 200–400 verified development claims and about 100
verified locked test claims. These are project targets, not a guarantee of
statistical precision. Track class counts and macro-F1 alongside accuracy.

## Evaluation behavior

`backend/evaluation/evaluation_pipeline.py` accepts the existing list format
and the optional metadata above. Older records without a `split` are treated
as development; those without a category are reported as `uncategorized`.
Reports include per-category sample count, accuracy, and macro-F1. Select a
split with `--split development` or `--split test`; `--split all` evaluates
everything (the default). Dataset rows are validated for verdict, split,
category, and evidence URL shape, but the code cannot validate whether a source
truly supports its label.
