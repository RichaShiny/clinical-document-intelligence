"""Compare two saved review policies on paired sentences from the same run."""
import argparse
import json
from math import isfinite
from pathlib import Path


def probability(value):
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a probability in [0, 1]")
    return value


def compare(rows, report, first, second, examples=0):
    if first == second or examples < 0 or not rows:
        raise ValueError("Use distinct models, nonempty predictions and a nonnegative example limit")
    models = [report["models"][name] for name in (first, second)]
    cutoffs = [probability(m["policy"]["threshold"]) for m in models]
    counts = {name: {"positive": 0, "negative": 0}
              for name in ("both", "first_only", "second_only", "neither")}
    matrices = [[[0, 0], [0, 0]] for _ in models]
    offsets = {"first_only": [], "second_only": []}
    seen = set()
    for index, row in enumerate(rows):
        if row["id"] in seen or row["label"] not in (0, 1):
            raise ValueError("Duplicate sentence ID or invalid label")
        seen.add(row["id"])
        label = int(row["label"])
        a, b = [probability(row["predictions"][name]) >= cutoff
                for name, cutoff in zip((first, second), cutoffs)]
        for matrix, flag in zip(matrices, (a, b)):
            matrix[label][int(flag)] += 1
        bucket = ("both" if b else "first_only") if a else ("second_only" if b else "neither")
        counts[bucket]["positive" if label else "negative"] += 1
        if label and bucket in offsets and len(offsets[bucket]) < examples:
            offsets[bucket].append(index)
    for matrix, model in zip(matrices, models):
        if matrix != model["test"]["confusion_matrix"]:
            raise ValueError("Prediction counts disagree with the saved test report")
    result = dict(first=first, second=second, thresholds=cutoffs, sentences=len(rows), counts=counts)
    if examples:
        result["positive_offsets"] = offsets
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", help="Defaults to the selected model")
    parser.add_argument("--second", default="tfidf_logistic")
    parser.add_argument("--examples", type=int, default=0,
                        help="Include up to N local evaluation offsets per positive disagreement direction")
    parser.add_argument("--metrics", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--predictions", type=Path, default=Path("runtime/test_predictions.json"))
    args = parser.parse_args()
    report = json.loads(args.metrics.read_text())
    rows = json.loads(args.predictions.read_text())
    first = args.first or report["selected_model"]
    try:
        result = compare(rows, report, first, args.second, args.examples)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
