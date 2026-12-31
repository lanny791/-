import unittest
from types import SimpleNamespace

import numpy as np

from analysis.diagnostics import regression, summarize
from rehab.paired import holm


class DiagnosticTests(unittest.TestCase):
    def test_residual_direction_and_strict_magnitude(self):
        y = np.ones(5)
        x = np.array([2, 0, 0, 1, 2])
        z = np.array([3, -1, 2, 2, 2])
        self.assertEqual(regression(y, x, z), 2 / 5)

    def test_masking_and_tree_comparisons(self):
        a = SimpleNamespace(c=2, y=np.array([0, 1]), train=[[]],
                            test=np.array([[True, True]]))
        neural = {("t", 0): np.array([[4., 0., 10.], [0., 4., 10.]])}
        wide = {("t", 0): np.eye(2)}
        local = {("t", 0): np.array([[.6, .4], [.6, .4]])}
        row = summarize({"t": a}, {("shared", 0): neural}, wide, local)["t"]
        self.assertEqual(row["dataset_acc"], 1)
        self.assertEqual(row["task_acc"], .5)
        self.assertEqual(row["task_class0_fraction"], 1)
        self.assertEqual(row["normalized_task_acc"], 1)

    def test_holm_with_tied_second_rank(self):
        raw = 2 * (1 + 25 + 300) / 2**25
        rows = [dict(family="acc", p=p) for p in [1e-6, raw, raw] + [.2] * 6]
        holm(rows, "p", "adjusted")
        for row in rows[1:3]:
            self.assertAlmostEqual(row["adjusted"], 8 * raw)
