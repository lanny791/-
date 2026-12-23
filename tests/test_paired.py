import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
from rehab import paired
from rehab.supplement import heads, report
from rehab.metrics import softmax, auc_multi


class HeadTests(unittest.TestCase):
    def test_allocations(self):
        tasks = {}
        for i, width in enumerate([1] * 3 + [2] * 7 + [4, 5]):
            for j in range(5):
                c = 4 if width == 5 and j else width
                tasks[f"db{i}_type_{j}"] = SimpleNamespace(c=c)
        assignments, widths = heads.routing(tasks)
        self.assertEqual(sum(widths.values()), 26)
        self.assertEqual(assignments, heads.routing(tasks)[0])
        for arm in "ABC":
            self.assertEqual(
                Counter(assignments[arm].values()),
                Counter(assignments["group"].values()),
            )
            spec = heads.spec(tasks, arm)
            self.assertEqual(sum(x.width == 5 for x in spec.values()), 5)
            self.assertTrue(all(spec[t].width >= tasks[t].c for t in tasks))
        self.assertEqual(len(set(heads.jobs())), 88)
        self.assertNotIn(("task", 0, 0), heads.jobs())
        self.assertEqual({s for arm, s, k in heads.jobs() if arm == "task"}, {2, 4})

    def test_full_softmax_before_selection(self):
        y = np.array([0, 1, 2, 3])
        t = SimpleNamespace(y=y, c=4, test=[np.ones(4, dtype=bool)])
        z = np.column_stack((np.eye(4) * 2, [10, 0, 0, 0]))
        import torch
        from rehab.train import eval_fold

        actual = report.metric(t, 0, neural=z)
        task = SimpleNamespace(y=y, clf=True, n_classes=4)
        fold = eval_fold(task, np.arange(4), torch.from_numpy(z), [])
        self.assertEqual(actual["auc"], fold["auc"])
        self.assertEqual(actual["acc"], 1.0)
        self.assertEqual(actual["auc"], auc_multi(y, softmax(z)[:, :4]))
        self.assertLess(actual["auc"], auc_multi(y, softmax(z[:, :4])))


class PairedTests(unittest.TestCase):
    def test_cluster_counts(self):
        for n in range(2, 8):
            freq, weight = paired.freq(n)
            self.assertEqual(weight.sum(), n**n)
            self.assertTrue(np.all(freq.sum(1) == n))
        self.assertEqual(paired.test(np.ones(5)), 0.0625)

    def test_cluster_weighting(self):
        lo, hi = paired.boot(np.array([1.0, 4.0]), np.array([1.0, 2.0]))
        self.assertEqual((lo, hi), (1.0, 2.0))

    def test_families(self):
        rows = [
            dict(family=g, p=p)
            for g, p in [("a", 0.01), ("b", 0.01), ("a", 0.012), ("a", 0.9)]
        ]
        paired.holm(rows, "p", "adj")
        np.testing.assert_allclose([r["adj"] for r in rows], [0.03, 0.01, 0.03, 0.9])
