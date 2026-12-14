import unittest
from types import SimpleNamespace

import numpy as np
import torch

from rehab import train
from rehab.__main__ import aggregate, score
from rehab.gates.run import ARMS, network
from rehab.metrics import auc_bin, auc_multi, bal_acc
from rehab.supplement.protocol import LIBS
from rehab.supplement.report import ensemble


class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        self.assertTrue(np.isnan(auc_bin([1, 1], [0.1, 0.9])))
        self.assertEqual(auc_bin([0, 1], [0.2, 0.2]), 0.5)
        self.assertEqual(auc_multi(np.array([0, 1, 2]), np.eye(3)), 1)
        self.assertEqual(bal_acc(np.array([0, 0, 0, 1]), np.zeros(4)), 0.5)

    def test_task_means(self):
        a = SimpleNamespace(
            lib="sample",
            c=2,
            y=np.array([0, 1, 0, 0, 1]),
            test=np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 1]], dtype=bool),
        )
        bank = {
            ("A", 0): np.array([[2, 1], [1, 2]]),
            ("A", 1): np.array([[1, 2], [1, 2], [2, 1]]),
        }
        self.assertEqual(score({"A": a}, bank)["A"]["acc"], 0.5)
        with self.assertRaises(ValueError):
            score({"A": a}, {("A", 0): bank["A", 0]})
        with self.assertRaises(ValueError):
            ensemble([bank] * 5, list(bank))
        rows = aggregate({"EHE_exercise": {"mae": 2}, "KIMORE_exercise": {"mae": 6}})
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["scope"] for r in rows}, {"EHE", "KIMORE"})

    def test_subject_union(self):
        def task(lib, test):
            return SimpleNamespace(
                lib=lib,
                n_folds=1,
                test=np.array([test], bool),
                subj=np.array(["a", "b", "c", "d"]),
                y=np.zeros(4),
            )

        tr, te = train.split_fold(
            {
                "a": task("one", [1, 0, 0, 0]),
                "b": task("one", [0, 1, 0, 0]),
                "c": task("two", [0, 0, 1, 0]),
            },
            0,
        )
        np.testing.assert_array_equal(tr["a"], [2, 3])
        np.testing.assert_array_equal(tr["b"], [2, 3])
        np.testing.assert_array_equal(tr["c"], [0, 1, 3])
        np.testing.assert_array_equal(te["a"], [0])


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.x = torch.randn(3, 5, 10, 16)
        self.A = train.adjacency(5, [(0, 1), (1, 2), (2, 3), (3, 4)])

    def test_encoders(self):
        for encoder in ("gcn", "set"):
            m = train.MotionNetwork([2, 1], cin=10, w=48, dz=48, enc=encoder, n_dom=2)
            self.assertEqual(m(self.x, 0, self.A, 0).shape, (3, 2))
            self.assertEqual(m(self.x, 1, self.A, 1).shape, (3, 1))

    def test_joint_axis_and_gates(self):
        groups = [name + "_clf_bn" for name in LIBS] + [
            name + "_reg" for name in LIBS[:4]
        ]
        for arm in ARMS:
            cls = network(arm, groups, [])
            model = cls([2] * 12, cin=10, w=48, dz=48, enc="gcn", n_dom=12)
            y = model(self.x, 0, self.A, 0)
            y.sum().backward()
            if arm in ("J0", "J1", "C_gate"):
                self.assertGreater(model.gate.weight.grad.abs().sum().item(), 0)
            with torch.no_grad():
                model.eval()
                output = model(self.x, 0, self.A, 0)
                self.assertEqual(output.shape, (3, 2))
                if arm.startswith("J"):
                    _, weights, aux, joints = model.trace[0]
                    self.assertEqual(joints, 5)
                    self.assertEqual(weights.shape, (3, 5 if arm == "J1" else 1, 48))
                    np.testing.assert_allclose(aux, output.numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
