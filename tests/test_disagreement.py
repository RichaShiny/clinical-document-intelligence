from copy import deepcopy

import pytest

from clinical_ade.disagreement import compare


ROWS = [dict(id=i, label=y, text="sensitive", predictions={"a": a, "b": b})
        for i, (y, a, b) in enumerate([(1, .3, .8), (1, .2, .8), (1, .3, .6),
                                       (1, .1, .1), (0, .4, .6), (0, .1, .9)])]
REPORT = {"models": {key: {"policy": {"threshold": threshold},
                            "test": {"confusion_matrix": [[1, 1], [2, 2]]}}
                     for key, threshold in [("a", .3), ("b", .8)]}}


def test_equal_recall_can_hide_different_misses():
    result = compare(ROWS, REPORT, "a", "b")
    assert "positive_offsets" not in result and "sensitive" not in str(result)
    assert [v["positive"] for v in result["counts"].values()] == [1, 1, 1, 1]
    assert [v["negative"] for v in result["counts"].values()] == [0, 1, 1, 0]
    assert compare(ROWS, REPORT, "a", "b", 1)["positive_offsets"] == {
        "first_only": [2], "second_only": [1]}


def test_reject_inconsistent_inputs():
    bad = deepcopy(ROWS)
    bad[0]["predictions"]["b"] = float("nan")
    for rows in (ROWS[:-1], ROWS + ROWS, bad):
        with pytest.raises(ValueError):
            compare(rows, REPORT, "a", "b")
