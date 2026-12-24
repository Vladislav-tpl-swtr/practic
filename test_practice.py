import unittest
import numpy as np
from scipy.sparse import csr_matrix
import practice as p
from reporting import summarize


class PracticeTests(unittest.TestCase):
    def test_protocol(self):
        x = csr_matrix(np.random.default_rng(42).random((48, 8)))
        y = np.arange(48) % 3
        for method in p.plan("all"):
            a, b, c = list(p.trajectory(x, y, 44, method, [12, 20, 40], (1, 1, 1)))
            self.assertEqual(a, np.random.default_rng(44).permutation(48).tolist()[:12])
            self.assertEqual(c[:20], b)
            self.assertEqual(len(set(c)), 40)
            altered = y.copy()
            altered[np.setdiff1d(np.arange(48), a)] = 0
            self.assertEqual(
                b, list(p.trajectory(x, altered, 44, method, [12, 20], (1, 1, 1)))[1]
            )

    def test_single_class(self):
        x = csr_matrix(np.eye(24))
        for method in p.plan("all"):
            self.assertEqual(
                len(
                    list(
                        p.trajectory(x, np.zeros(24), 45, method, [12, 20], p.GRID[0])
                    )[-1]
                ),
                20,
            )

    def test_efficiency(self):
        rows = []
        for strategy, scores in [
            ("Full", [1]),
            ("Random", [0.4, 0.91]),
            ("Hybrid", [0.92, 0.94]),
            ("Margin", [0.1, 0.2]),
        ]:
            for b, v in zip([20, 40], scores):
                rows.append(
                    dict(
                        strategy=strategy,
                        task="S",
                        model="LR",
                        seed=44,
                        budget=b,
                        accuracy=v,
                        recall=v,
                        precision=v,
                        macro_f1=v,
                    )
                )
        _, eff = summarize(rows)
        self.assertAlmostEqual(eff[1]["aulc"], 0.93)
        self.assertEqual(eff[1]["saving_pct"], 50)
        self.assertEqual(eff[2]["saving_pct"], "")

    def test_vocabulary(self):
        rows = [
            ("1", "don't! good", 0),
            ("2", "don't! good", 1),
            ("3", "secret", 0),
            ("4", "secret", 0),
        ]
        x = p.features(rows, 2)
        self.assertEqual(x[-1].nnz, 0)
        self.assertEqual(x[0].nnz, 5)

    def test_dedup(self):
        records = [
            dict(
                text=" A ",
                airline_sentiment="negative",
                negativereason="Bad Flight",
                tweet_id="1",
            ),
            dict(
                text="a", airline_sentiment="neutral", negativereason="", tweet_id="2"
            ),
        ]
        for t in p.lab.TASKS:
            self.assertEqual(p.lab.prepare(records, t), [])
