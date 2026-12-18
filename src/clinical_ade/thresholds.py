"""Descriptive test-set sweep. Never update the saved review policy."""
from bisect import bisect_left
from math import isfinite


def probability(value):
    if type(value) not in (float, int) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid probability")
    return value


def sweep(rows, report):
    name = report["selected_model"]
    model = report["models"][name]
    saved = probability(model["policy"]["threshold"])
    negative, positive = [], []
    for row in rows:
        if row["label"] not in (0, 1):
            raise ValueError("Invalid label")
        group = positive if row["label"] else negative
        group.append(probability(row["predictions"][name]))
    positive.sort()
    negative.sort()
    if not rows:
        raise ValueError("Empty predictions")

    points = []
    for threshold in sorted({i / 100 for i in range(101)} | {saved}):
        # Scores equal to the threshold enter the queue.
        fn = bisect_left(positive, threshold)
        tn = bisect_left(negative, threshold)
        tp, fp = len(positive) - fn, len(negative) - tn
        if threshold == saved and [[tn, fp], [fn, tp]] != model["test"]["confusion_matrix"]:
            raise ValueError("Saved policy counts disagree with predictions")
        points.append(dict(threshold=threshold, flagged=tp + fp, missed=fn,
                           recall=tp / len(positive) if positive else None,
                           precision=tp / (tp + fp) if tp + fp else None))
    return dict(model=name, saved=saved, total=len(rows), points=points)
