import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from study_data import USER, SCALES, map_count, validate_counts
from study_statistics import adjust, account_table, dunn, object_tests
from study_metrics import measure, parse_objects


class StudyTests(unittest.TestCase):
    def test_multiple_corrections(self):
        p = [.01, .04, .03, .002]
        np.testing.assert_allclose(adjust(p, "holm"), [.03, .06, .06, .008])
        np.testing.assert_allclose(adjust(p, "bh"), [.02, .04, .04, .008])
        with self.assertRaises(ValueError):
            adjust([-.2])

    def test_metrics_and_missing(self):
        metrics = measure(pd.Series([1., 0, 2, 0, np.nan]),
                          pd.Series([2, 1, 0, 0, 1]))
        self.assertEqual(metrics["n"], 4)
        self.assertEqual([metrics[k] for k in ("TP", "FP", "FN", "TN")], [1, 1, 1, 1])
        self.assertEqual(metrics["F1"], .5)
        self.assertEqual(metrics["exact"], .25)

    def test_map_missing_is_not_zero(self):
        self.assertTrue(np.isnan(map_count({"person": 2}, "cat")))
        self.assertEqual(map_count({"person": 0}, "person"), 0)

    def test_count_validation(self):
        for value in [-1, 1.5, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                validate_counts(pd.DataFrame({"n": [value]}), ["n"])

    def test_account_mean(self):
        frame = pd.DataFrame({USER: ["a", "a", "b"], "count": [0, 2, 3],
                              **{s: [10, 10, 20] for s in SCALES}})
        result = account_table(frame, "count")
        self.assertEqual(len(result), 2)
        np.testing.assert_equal(result["count"].to_numpy(), [1., 3.])

    def test_dunn_ties(self):
        groups = {"a": np.array([1, 1, 2]), "b": np.array([2, 3, 3])}
        a, b, z, p = next(dunn(groups))
        self.assertEqual((a, b), ("a", "b"))
        self.assertLess(z, 0)
        self.assertTrue(0 < p < 1)

    def test_detection_parser(self):
        self.assertEqual(parse_objects("['person (0.50)', 'cat (0.31)']"),
                         [("person", .5), ("cat", .31)])
        with self.assertRaises(ValueError):
            parse_objects("['cat (1.2)']")


if __name__ == "__main__":
    unittest.main()
