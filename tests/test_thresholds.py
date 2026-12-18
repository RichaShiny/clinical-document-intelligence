import copy

import pytest

from clinical_ade.thresholds import sweep


ROWS = [{"label": y, "predictions": {"m": p}, "text": "private"}
        for y, p in [(1, .305), (0, .305), (1, .1), (0, .2)]]
REPORT = {"selected_model": "m", "models": {"m": {
    "policy": {"threshold": .305}, "test": {"confusion_matrix": [[1, 1], [1, 1]]}}}}


def test_saved_point_ties_endpoints_and_privacy():
    result = sweep(ROWS, REPORT)
    assert "private" not in str(result)
    points = {p["threshold"]: p for p in result["points"]}
    assert len(points) == 102
    assert points[0]["flagged"] == 4
    assert points[.305] == dict(threshold=.305, flagged=2, missed=1, precision=.5, recall=.5)
    assert points[1]["precision"] is None


def test_mismatch_and_invalid_scores():
    with pytest.raises(ValueError):
        sweep(ROWS[:-1], REPORT)
    rows = copy.deepcopy(ROWS)
    rows[0]["predictions"]["m"] = float("nan")
    with pytest.raises(ValueError):
        sweep(rows, REPORT)
