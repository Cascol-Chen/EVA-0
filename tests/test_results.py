import unittest
from unittest.mock import patch

from scripts.check_noise import check, check_reports, NOISE


class ResultTests(unittest.TestCase):
    def setUp(self):
        args = dict(
            method="eva-0",
            arch="vit_base",
            setting="single",
            level=5,
            seed=2020,
            batch_size=64,
            max_batches=None,
        )
        rows = {
            name: dict(samples=50000, correct=n, top1=n / 500)
            for name, n in zip(NOISE, [30903, 31516, 31901])
        }
        self.report = dict(args=args, results=rows)

    @patch("builtins.print")
    def test_check_paper_rounding_and_mismatch(self, _):
        self.assertTrue(check(self.report))
        self.report["results"]["shot_noise"].update(correct=31535, top1=63.07)
        self.assertFalse(check(self.report))

    def test_rejects_partial_reports(self):
        self.report["args"]["max_batches"] = 6
        with self.assertRaises(ValueError):
            check(self.report)
        self.report["args"]["max_batches"] = None
        del self.report["results"]["shot_noise"]
        with self.assertRaises(ValueError):
            check(self.report)

    def test_complete_run_needs_four_unique_reports(self):
        with self.assertRaises(ValueError):
            check_reports([self.report], require_all=True)
        with self.assertRaises(ValueError):
            check_reports([self.report, self.report])

    def test_rejects_dropped_tail_or_inconsistent_metrics(self):
        row = self.report["results"]["gaussian_noise"]
        for change in (dict(samples=49984), dict(top1=61.8), dict(top1=float("nan"))):
            with self.subTest(change=change):
                row.update(samples=50000, top1=61.806)
                row.update(change)
                with self.assertRaises(ValueError):
                    check(self.report)
