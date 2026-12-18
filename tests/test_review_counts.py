import unittest

from clinical_ade.review_counts import review_counts


def model(matrix, n=10, positive=4):
    return {"test": {"confusion_matrix": matrix, "n": n, "positive": positive}}


class ReviewCountsTest(unittest.TestCase):
    def test_counts_at_saved_threshold(self):
        models = {"a": model([[4, 2], [1, 3]]), "b": model([[6, 0], [4, 0]])}
        self.assertEqual(list(review_counts(models)), [("a", 5, 2, 3, 1), ("b", 0, 0, 0, 4)])

    def test_invalid_counts(self):
        for matrix in ([[7, -1], [1, 3]], [[4, 1], [1, 3]], [[4, 1], [2, 3]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                list(review_counts({"a": model(matrix)}))

    def test_incomparable_totals(self):
        models = {"a": model([[4, 2], [1, 3]]), "b": model([[4, 1], [2, 3]], positive=5)}
        with self.assertRaisesRegex(ValueError, "different test totals"):
            list(review_counts(models))
