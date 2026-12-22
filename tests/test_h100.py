"""Offline checks for cross-device comparison and denominator sensitivity."""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import compare_h100 as bench


class BenchmarkComparison(unittest.TestCase):
    def test_mfu_and_speed_are_distinct(self):
        result = bench.ratios(200, 100, 100, 400, 1_000_000_000_000)
        self.assertEqual(result["relative_speed"], 50.0)
        self.assertEqual(result["relative_mfu"], 200.0)
        with self.assertRaises(ValueError):
            bench.ratios(0, 100, 100, 400, 1)

    def test_reject_misaligned_or_incomplete_runs(self):
        source = bench.read_csv("h100.csv")
        precision = source[0]["precision"]
        rows = [r for r in source if r["world_size"] == "1" and r["frames_per_rank"] == "4864"]
        keys = {(1, 4864)}
        self.assertEqual(len(bench.group_windows(rows, keys, precision)[1, 4864]), 3)
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                bench.group_windows(invalid, keys, precision)
        for key, value in {
            "frames_per_rank": "8504",
            "world_size": "2",
            "window_s": "NaN",
            "step_ms": "inf",
            "precision": "BF16",
            "updates_per_rank": "149",
            "identical_final_parameters": "0",
            "finite_checks": "0",
        }.items():
            invalid = [dict(rows[0], **{key: value}), *rows[1:]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.group_windows(invalid, keys, precision)

    def test_verified_readme(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        rows = bench.compare()
        self.assertEqual((rows[0]["world"], rows[0]["frames"]), (1, 4864))
        for r in rows:
            self.assertEqual(len(r["h100_observations"]), 3)
            self.assertTrue(
                math.isclose(r["relative_speed"], 100 * r["ascend_fps"] / r["h100_fps"])
            )
            self.assertAlmostEqual(
                r["relative_mfu"],
                r["relative_speed"] * r["h100_peak"] / r["ascend_peak"],
            )
            expected = (
                f"| {r['world']} | {r['frames']:,} | {r['total_atoms']:,} | "
                f"{r['ascend_mfu']:.3f}% | {r['h100_mfu']:.3f}% | "
                f"**{r['relative_mfu']:.2f}%** | {r['relative_speed']:.2f}% |"
            )
            self.assertEqual(text.splitlines().count(expected), 1)
        self.assertIn(f"**{rows[0]['gemm_ratios']['relative_mfu']:.2f}%**", text)

    def test_malformed_calibration(self):
        table = bench.read_csv("gemm.csv")
        modes = {r["platform"]: r["precision"] for r in table}
        with self.assertRaises(ValueError):
            bench.measured_peaks(table[:-1], modes["Ascend"], modes["H100"])
        with self.assertRaises(ValueError):
            bench.measured_peaks(table + [table[0]], modes["Ascend"], modes["H100"])


if __name__ == "__main__":
    unittest.main()
