import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import compare_datasets as c


class DatasetTests(unittest.TestCase):
    def test_dedup(self):
        raw = [
            ("Order 1", "a", "test"),
            (" ORDER  1", "a", "train"),
            ("B", "b", "train"),
            ("b", "c", "test"),
            ("OK", "a", "train"),
        ]
        train, test, stats = c.clean(raw, True)
        self.assertEqual(train, [("OK", "a")])
        self.assertEqual(test, [("Order 1", "a")])
        self.assertEqual(stats["conflicts"], 1)
        self.assertEqual(stats["duplicates"], 2)

    def test_split(self):
        raw = [(str(i), str(i % 2), "") for i in range(100)]
        train, test, _ = c.clean(raw, False)
        self.assertEqual(len(train), 80)
        self.assertEqual(len(test), 20)
        self.assertFalse(set(test) & set(train))
        self.assertEqual(c.clean(raw, False)[0], train)

    def test_features(self):
        data = [
            dict(
                instruction=f"Where is my order {i}",
                intent=str(i % 4),
                category=str(i % 2),
                response="SECRET",
            )
            for i in range(100)
        ]
        with patch.object(c, "read_csv", return_value=data):
            variants = list(c.load("Bitext", None))
            self.assertEqual(len(variants), 2)
            for _, tr, te, _ in variants:
                self.assertTrue(all("SECRET" not in x for x, y in tr + te))

    def test_hash(self):
        with TemporaryDirectory() as t, patch.object(c, "CACHE", Path(t)):
            (Path(t) / "ru.csv").write_text("broken")
            with self.assertRaises(ValueError):
                c.fetch("ru.csv")

    def test_templates(self):
        self.assertEqual(
            c.fingerprint("Order {{Order Number}}!"), c.fingerprint("order 12345")
        )

    def test_end_to_end(self):
        import csv
        from collections import Counter

        with TemporaryDirectory() as root:
            out = Path(root)
            train = [("good service " + str(i), "yes") for i in range(10)] + [
                ("bad service " + str(i), "no") for i in range(10)
            ]
            test = [("good", "yes"), ("bad", "no")]
            c.evaluate("BANKING77", train, test, Counter(), out, [], [], [])
            c.p.dump(out / "run.json", dict(seconds=2, errors={}))
            c.report(out)
            self.assertIn("BANKING77", (out / "report.html").read_text(encoding="utf8"))
            for name, count in [("metrics", 4), ("random1000", 3), ("classes", 8)]:
                with (out / (name + ".csv")).open(encoding="utf-8-sig") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), count)
