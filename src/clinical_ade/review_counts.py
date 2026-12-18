"""Compare review queues from reports/metrics.json without downloading model artifacts.

Run from the repository root with python -m clinical_ade.review_counts.
Each model uses its own saved threshold. Counts refer to sentences, not events.
"""

import json
from pathlib import Path


def review_counts(models):
    """Yield flagged, false positive, true positive and missed counts per model."""
    totals = None
    for name, model in models.items():
        test = model["test"]
        (tn, fp), (fn, tp) = test["confusion_matrix"]
        counts = (tn, fp, fn, tp)
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError(f"{name} has invalid confusion matrix counts")
        observed = (sum(counts), fn + tp)
        if observed != (test["n"], test["positive"]):
            raise ValueError(f"{name} counts disagree with test totals")
        if totals is not None and observed != totals:
            raise ValueError(f"{name} has different test totals")
        totals = observed
        yield name, fp + tp, fp, tp, fn


def main():
    report = json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))
    rows = list(review_counts(report["models"]))
    print("| Model | Flagged | False positives | True positives | Missed positives |")
    print("|---|---:|---:|---:|---:|")
    for name, flagged, fp, tp, fn in rows:
        print(f"| {name} | {flagged:,} | {fp:,} | {tp:,} | {fn:,} |")


if __name__ == "__main__":
    main()
