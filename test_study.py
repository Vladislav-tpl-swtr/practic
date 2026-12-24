import study as s
import study_report as report
import representations as rep
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
from pathlib import Path
from scipy.sparse import csr_matrix


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.x = s.normalize(np.random.default_rng(42).random((48, 8)))
        self.y = np.arange(48) % 3

    def test_select_unseen(self):
        for x in [self.x, csr_matrix(self.x)]:
            idx = np.arange(12)
            known = self.y[idx]
            lr = s.fit("LR", x[idx], known)
            for method in s.settings("final")["methods"][1:]:
                a = s.select(method, x, idx, known, lr, 8, s.density(x))
                self.assertEqual(len(set(a) - set(idx)), 8)

    def test_trajectories(self):
        for method in s.settings("final")["methods"]:
            args = (self.x[:40], self.y[:40], self.x[40:])
            a, idx = s.trajectory(
                *args,
                self.y[40:],
                s.density(args[0]),
                method,
                44,
                [12, 20, 30],
                "t",
                "MiniLM"
            )
            _, other = s.trajectory(
                *args,
                np.zeros(8),
                s.density(args[0]),
                method,
                44,
                [12, 20, 30],
                "t",
                "MiniLM"
            )
            self.assertEqual(idx, other)
            self.assertEqual(
                idx[:12], np.random.default_rng(44).permutation(40).tolist()[:12]
            )
            self.assertEqual(len(set(idx)), 30)

    def test_splits(self):
        texts = ["client message " + str(i) for i in range(10)] + ["ZZZZZZ", "ZZZZZZ"]
        for kind in ["BoW", "Word", "Char", "Word+Char"]:
            self.assertEqual(rep.features(kind, texts, 10)[-1].nnz, 0)

    def test_cache(self):
        with TemporaryDirectory() as d, patch.object(rep, "CACHE", Path(d)):
            import hashlib, json

            key = hashlib.sha256(
                json.dumps([rep.REV, "mean-128-v1", ["a"]]).encode()
            ).hexdigest()
            np.save(Path(d) / (key + ".npy"), np.ones((1, 384)))
            with patch.object(rep, "asset", side_effect=AssertionError):
                self.assertEqual(rep.vectors(["a"]).shape, (1, 384))

    def test_85(self):
        rows = [
            dict(
                task="BANKING77",
                seed=44,
                model="MiniLM",
                strategy=name,
                budget=b,
                macro_f1=f,
            )
            for name, b, f in [
                ("Random", 100, 0.7),
                ("Random", 200, 0.85),
                ("Hybrid", 100, 0.89),
                ("Entropy", 100, 0.65),
            ]
        ]
        self.assertEqual(
            [r["saving_pct"] for r in report.threshold_rows(rows)], [0, 50, ""]
        )

    def test_resume(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            cfg = s.settings("quick")
            s.p.dump(out / "settings.json", cfg)
            args = (
                "BANKING77",
                (["x"] * 48, self.y[:40], self.y[40:]),
                out,
                "MiniLM",
                [44],
                [12, 20],
                ["Random", "Hybrid"],
            )
            with patch.object(s, "features", return_value=self.x):
                s.active(*args)
                with patch.object(s, "trajectory", side_effect=AssertionError):
                    s.active(*args)
            report.build(out)
            self.assertEqual(len(report.read(out / "metrics.csv")), 5)
            self.assertTrue((out / "report.html").exists())

    def test_paired(self):
        eff = [
            dict(task="t", model="LR", seed=i, strategy=name, aulc=v)
            for i, name, v in [
                (44, "Random", 0.4),
                (45, "Random", 0.6),
                (45, "Margin", 0.7),
                (44, "Margin", 0.5),
            ]
        ]
        self.assertAlmostEqual(report.paired_results(eff)[2]["delta_aulc"], 0.1)

    def test_coverage(self):
        self.assertEqual(len(s.settings("final")["methods"]), 11)
        self.assertEqual(s.settings("bank")["methods"], s.p.METHODS)
        self.assertEqual(
            s.settings("hybrid")["methods"],
            ["Random", "Hybrid", "No U", "No D", "No B", "No R"],
        )
