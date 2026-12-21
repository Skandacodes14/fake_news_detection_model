"""Benchmark evaluation script for the Fake News Verification pipeline.

Computes Accuracy, Precision, Recall, F1-score (macro & weighted), per-class
metrics, and end-to-end latency statistics against a labeled JSON dataset.
"""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any
import urllib.error
import urllib.request

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)

VERDICT_LABELS = [
    "Supported",
    "Contradicted",
    "Conflicting Evidence",
    "Insufficient Evidence",
]

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "sample_claims.json"
)


def load_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    """Load labeled claims from a JSON file.

    Supports either a top-level list of objects or {"claims": [...]}.
    Each item must contain 'claim' and 'expected_verdict' (or 'label').
    """
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    records = raw["claims"] if isinstance(raw, dict) and "claims" in raw else raw

    if not isinstance(records, list) or not records:
        raise ValueError("Dataset must be a non-empty JSON list of labeled claims.")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"Record at index {idx} must be a JSON object.")
        claim = item.get("claim")
        expected = item.get("expected_verdict") or item.get("label")
        if not claim or not expected:
            raise ValueError(
                f"Record at index {idx} is missing 'claim' or 'expected_verdict'."
            )
        if not isinstance(claim, str) or not isinstance(expected, str):
            raise ValueError(f"Record at index {idx} claim and verdict must be strings.")
        if expected not in VERDICT_LABELS:
            raise ValueError(
                f"Record at index {idx} has unknown verdict {expected!r}; "
                f"expected one of {VERDICT_LABELS}."
            )
        split = item.get("split", "development")
        if split not in ("development", "test"):
            raise ValueError(
                f"Record at index {idx} has invalid split {split!r}; "
                "use 'development' or 'test'."
            )
        category = item.get("category", "uncategorized")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Record at index {idx} category must be a non-empty string.")
        evidence = item.get("evidence", [])
        if not isinstance(evidence, list):
            raise ValueError(f"Record at index {idx} evidence must be a list.")
        for evidence_idx, source in enumerate(evidence):
            if not isinstance(source, dict) or not source.get("url"):
                raise ValueError(
                    f"Record at index {idx} evidence item {evidence_idx} "
                    "must be an object with a source URL."
                )
        normalized.append(
            {
                **item,
                "claim": claim.strip(),
                "expected_verdict": expected,
                "category": category.strip(),
                "split": split,
            }
        )

    return normalized


def predict_via_api(
    claim: str,
    api_url: str,
    max_sources: int = 5,
    timeout_seconds: float = 30.0,
) -> tuple[str, float]:
    """Call POST /verify on a running backend server and return (verdict, latency_ms)."""
    payload = json.dumps(
        {"claim": claim, "max_sources": max_sources, "use_cache": False}
    ).encode("utf-8")

    req = urllib.request.Request(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API HTTP {exc.code}: {error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to connect to {api_url}: {exc.reason}") from exc

    elapsed_ms = (time.perf_counter() - start) * 1000
    return body["verdict"], round(elapsed_ms, 2)


def predict_direct(claim: str, max_sources: int = 5) -> tuple[str, float]:
    """Import and invoke the backend pipeline directly without HTTP overhead."""
    backend_dir = Path(__file__).resolve().parents[1]
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    from app.main import run_verification_pipeline

    start = time.perf_counter()
    result = run_verification_pipeline(claim=claim, max_sources=max_sources)
    elapsed_ms = (time.perf_counter() - start) * 1000

    verdict = result["verdict"]
    verdict_str = verdict.value if hasattr(verdict, "value") else str(verdict)
    return verdict_str, round(elapsed_ms, 2)


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute summary latency statistics in milliseconds."""
    if not latencies_ms:
        return {
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }

    sorted_vals = sorted(latencies_ms)
    p95_index = min(len(sorted_vals) - 1, int(0.95 * (len(sorted_vals) - 1)))
    return {
        "mean_ms": round(statistics.mean(sorted_vals), 2),
        "median_ms": round(statistics.median(sorted_vals), 2),
        "p95_ms": round(sorted_vals[p95_index], 2),
        "min_ms": round(sorted_vals[0], 2),
        "max_ms": round(sorted_vals[-1], 2),
    }


def evaluate(
    dataset_path: Path,
    mode: str = "direct",
    api_url: str = "http://127.0.0.1:8000/verify",
    max_sources: int = 5,
    split: str = "all",
) -> dict[str, Any]:
    """Run the full evaluation benchmark and return structured metrics."""
    records = load_dataset(dataset_path)
    if split not in ("all", "development", "test"):
        raise ValueError("split must be 'all', 'development', or 'test'.")
    if split != "all":
        records = [record for record in records if record["split"] == split]
    if not records:
        raise ValueError(f"No records found for split {split!r} in {dataset_path}.")

    y_true: list[str] = []
    y_pred: list[str] = []
    latencies_ms: list[float] = []
    errors: list[dict[str, str]] = []
    categories: list[str] = []

    for idx, record in enumerate(records, start=1):
        claim = record["claim"]
        expected = record["expected_verdict"]
        try:
            if mode == "api":
                predicted, latency_ms = predict_via_api(
                    claim=claim, api_url=api_url, max_sources=max_sources
                )
            else:
                predicted, latency_ms = predict_direct(
                    claim=claim, max_sources=max_sources
                )
            y_true.append(expected)
            y_pred.append(predicted)
            latencies_ms.append(latency_ms)
            categories.append(record["category"])
            print(
                f"[{idx}/{len(records)}] expected={expected!r} "
                f"predicted={predicted!r} ({latency_ms} ms)"
            )
        except Exception as exc:
            errors.append({"claim": claim, "error": str(exc)})
            print(f"[{idx}/{len(records)}] ERROR: {exc}", file=sys.stderr)

    if not y_true:
        raise RuntimeError("All evaluation samples failed; no metrics could be computed.")

    accuracy = round(float(accuracy_score(y_true, y_pred)), 4)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    present_labels = [lbl for lbl in VERDICT_LABELS if lbl in set(y_true) | set(y_pred)]
    per_class_report = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        zero_division=0,
        output_dict=True,
    )
    category_report: dict[str, dict[str, Any]] = {}
    for category in sorted(set(categories)):
        indices = [i for i, value in enumerate(categories) if value == category]
        category_true = [y_true[i] for i in indices]
        category_pred = [y_pred[i] for i in indices]
        category_report[category] = {
            "samples": len(indices),
            "accuracy": round(float(accuracy_score(category_true, category_pred)), 4),
            "macro_f1": round(
                float(
                    precision_recall_fscore_support(
                        category_true,
                        category_pred,
                        labels=VERDICT_LABELS,
                        average="macro",
                        zero_division=0,
                    )[2]
                ),
                4,
            ),
        }

    return {
        "total_samples": len(records),
        "split": split,
        "category_metrics": category_report,
        "evaluated_samples": len(y_true),
        "failed_samples": len(errors),
        "accuracy": accuracy,
        "macro_metrics": {
            "precision": round(float(macro_p), 4),
            "recall": round(float(macro_r), 4),
            "f1": round(float(macro_f1), 4),
        },
        "weighted_metrics": {
            "precision": round(float(weighted_p), 4),
            "recall": round(float(weighted_r), 4),
            "f1": round(float(weighted_f1), 4),
        },
        "per_class": per_class_report,
        "latency": compute_latency_stats(latencies_ms),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Fake News Verification pipeline on labeled claims."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to labeled JSON dataset (default: data/sample_claims.json).",
    )
    parser.add_argument(
        "--mode",
        choices=["direct", "api"],
        default="direct",
        help="Evaluate directly via Python import or against a live /verify HTTP endpoint.",
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000/verify",
        help="Target /verify URL when --mode=api.",
    )
    parser.add_argument(
        "--max-sources",
        type=int,
        default=5,
        help="Maximum sources per claim.",
    )
    parser.add_argument(
        "--split",
        choices=["all", "development", "test"],
        default="all",
        help="Evaluate all records or only the development/locked test split.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the JSON evaluation report.",
    )
    args = parser.parse_args()

    results = evaluate(
        dataset_path=args.dataset,
        mode=args.mode,
        api_url=args.api_url,
        max_sources=args.max_sources,
        split=args.split,
    )

    print("\n=== Evaluation Summary ===")
    print(f"Evaluated: {results['evaluated_samples']}/{results['total_samples']} claims")
    print(f"Accuracy : {results['accuracy']:.4f}")
    print(
        "Macro    : "
        f"P={results['macro_metrics']['precision']:.4f}  "
        f"R={results['macro_metrics']['recall']:.4f}  "
        f"F1={results['macro_metrics']['f1']:.4f}"
    )
    print(
        "Weighted : "
        f"P={results['weighted_metrics']['precision']:.4f}  "
        f"R={results['weighted_metrics']['recall']:.4f}  "
        f"F1={results['weighted_metrics']['f1']:.4f}"
    )
    print(f"Latency  : {results['latency']}")

    if args.output:
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
