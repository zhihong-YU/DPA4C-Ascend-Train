"""Portable regression checks for the published tables and timeline accounting."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import matmul
import profile_window
import update_analysis
import verify


class ProfileAccounting(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        path = self.root / "runtime/profile/fixture_ascend_pt"
        self.folder = path / "ASCEND_PROFILER_OUTPUT"
        self.folder.mkdir(parents=True)
        info = {"config": {"experimental_config": {"_profiler_level": "Level1"}}}
        (path / "profiler_info.json").write_text(json.dumps(info), encoding="utf-8")
        self.write(
            "step_trace_time", ["Computing", "Free", "Stage", "Preparing"], [[100, 20, 120, 1]] * 3
        )

    def write(self, name, columns, rows):
        with (self.folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow(columns)
            w.writerows(rows)

    def test_time_union_and_three_way_overlap(self):
        # A nested table launch and a simultaneous gate both overlap the GEMM.
        # The total span is 60 us, of which 30 us overlaps. Time sums to 105 us.
        self.write(
            "kernel_details",
            ["Type", "Start Time(us)", "Duration(us)"],
            [
                ["MatMulV2", 0, 45],
                ["gp_exact_gate_17_0", 15, 30],
                ["sf_dot_8", 18, 15],
                ["dpa4c_pick", 45, 15],
            ],
        )
        got = profile_window.profile_window(self.root, "runtime")
        for key, val in {
            "kernel_ms": 0.035,
            "union_ms": 0.02,
            "overlap_ms": 0.01,
            "matmul_gate_overlap_ms": 0.01,
            "matmul_table_overlap_ms": 0.005,
            "matmul_only_ms": 0.005,
            "gate_only_ms": 0,
            "index_only_ms": 0.005,
        }.items():
            self.assertAlmostEqual(got[key], val, msg=key)

    def test_matrix_shape_and_interval_subtraction(self):
        # K,N of the right matrix are stored in transposed order.
        matrix = {
            "Type": "MatMulV2",
            "Start Time(us)": "5.001",
            "Duration(us)": "15",
            "Input Shapes": '"5,3;8,3"',
            "Output Shapes": '"5,8"',
            "HF32 Eligible": "YES",
        }

        def span(start, duration):
            return {"Type": "Other", "Start Time(us)": str(start), "Duration(us)": str(duration)}

        rows = [span(0, 6), span(9, 4), matrix, span(10, 2), span(18, 7)]
        by_shape = matmul.summarize(rows)
        # Available intervals are [6,9) and [13,18), i.e. eight microseconds.
        self.assertEqual(by_shape, {(5, 3, 8): [1, 15000, 8000, 1]})
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            matmul.shape(dict(matrix, **{"Output Shapes": "5,9"}))

    def test_matrix_task_fully_overlapped(self):
        intervals = [(0, 7, 2), (1, 10, 0), (7, 11, 1)]
        self.assertEqual(matmul.exclusive(1, 10, 0, intervals), 0)

    def test_incomplete_sample(self):
        self.write(
            "step_trace_time", ["Computing", "Free", "Stage", "Preparing"], [[100, 20, 120, 1]] * 2
        )
        with self.assertRaisesRegex(ValueError, "three steps"):
            profile_window.profile_window(self.root, "runtime")


class UpdateAttribution(unittest.TestCase):
    def test_largest_error_share(self):
        def term(error, norm):
            return dict(error2=error, norm2=norm, shape=[2, 3], abs_max=1, changed=2, sign_flips=0)

        a = {"net.fitting_net.w": term(4, 9), "other": term(1, 16)}
        b = {"net.fitting_net.w": term(3, 4), "other": term(2, 16)}
        result = update_analysis.summary(a, b)
        self.assertEqual(result["largest_parameter"], "net.fitting_net.w")
        self.assertAlmostEqual(result["layer_share"], 0.6)
        self.assertAlmostEqual(result["fitting_share"], 0.6)
        self.assertAlmostEqual(result["gradient_l2"], (5 / 25) ** 0.5)
        self.assertAlmostEqual(result["update_l2"], 0.5)
        self.assertAlmostEqual(result["gradient"]["l2"], 2 / 3)

    def test_exact_match_has_no_dominant_parameter(self):
        a = {"w": dict(error2=0, norm2=0)}
        r = update_analysis.summary(a, a)
        self.assertIsNone(r["largest_parameter"])
        self.assertEqual(r["update_l2"], 0)


class PublishedResults(unittest.TestCase):
    def test_release_tables(self):
        runs, acc, calls, execution, pairs = verify.verify()
        self.assertEqual(set(runs), set(execution))
        self.assertEqual(set(calls), set(acc))
        self.assertEqual(len(pairs), 5 * len(verify.DEVICES))

    def test_modified_summaries_are_rejected(self):
        # Edit a copy of a single row in memory. Never touch the recorded files.
        original = verify.rows

        def change(name):
            touched = False
            for row in original(name):
                if (
                    name == target
                    and not touched
                    and ("version" not in row or row["version"].startswith("B"))
                ):
                    row[field] = value
                    touched = True
                yield row

        for target, field, value in (
            ("performance", "mfu_pct", 99.9),
            ("accuracy", "final_energy", 1.0),
            ("comparisons", "max_gradient_norm_ratio", 7.0),
            ("verification", "code_sha256", "0" * 64),
            ("operators", "hits", 10**7),
            ("profile", "overlap_ms", 10**6),
            ("sweep", "jobs", 0),
            ("updates", "fitting_share", 1.1),
            ("optimizer_replay", "update_changed", 1),
            ("matmul", "exclusive_ns", 10**15),
        ):
            with self.subTest(table=target, field=field):
                with patch.object(verify, "rows", change):
                    with self.assertRaises(ValueError):
                        verify.verify()

    def test_median_time_normalization(self):
        rows = {(0, "B1"): {"step_ms": 200}, (0, "B2"): {"step_ms": 500}, (1, "A1"): {"step_ms": 1}}
        step, mfu, rate = verify.median_result(rows, "B", [0, 1])
        self.assertEqual(step, 350)
        self.assertAlmostEqual(
            mfu, 100 * (verify.BENCH["logical_flops"] / 1e12) / (0.35 * verify.BENCH["peak_tflops"])
        )
        self.assertAlmostEqual(rate, verify.TRAIN["batch"] / 0.35)


if __name__ == "__main__":
    unittest.main()
