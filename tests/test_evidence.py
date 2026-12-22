"""Validate negative cases without an Ascend installation."""

from pathlib import Path
import csv
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src/common"))
from evidence import REPLAY_ELEMENTS, histogram, verify_core
from policy import coverage


def comparison():
    records = [
        dict(name=k, elements=v, relative_l2=1e-7, abs_max=2e-7) for k, v in REPLAY_ELEMENTS.items()
    ]
    return dict(
        inputs=7,
        output_seeds=[2, 3],
        parameters=23,
        active_grads=24,
        forward=122,
        backward=122,
        copies={"inputs": 847, "seeds": 242},
        bounds=10,
        forward_guards=1,
        backward_guards=1,
        eager_reference_step=44,
        live_vs_eager=records,
    )


class LiveReplay(unittest.TestCase):
    def test_compare_at_current_weights(self):
        self.assertEqual(verify_core(comparison())["verified_elements"], 5875783)
        for k, v in [
            ("inputs", 6),
            ("backward", 121),
            ("output_seeds", [2]),
            ("bounds", 0),
            ("eager_reference_step", 1),
            ("active_grads", 23),
            ("forward_guards", 0),
            ("copies", dict(inputs=847, seeds=240)),
        ]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                verify_core({**comparison(), k: v})

    def test_incomplete_or_inaccurate_derivatives(self):
        for k, v in [
            ("relative_l2", 1e-5),
            ("abs_max", float("nan")),
            ("relative_l2", float("inf")),
            ("name", "derivative_0"),
            ("elements", 7),
        ]:
            x = comparison()
            x["live_vs_eager"][-1][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                verify_core(x)
        x = comparison()
        x["live_vs_eager"][4].update(relative_l2=0.2, abs_max=1e-10)
        self.assertIn("updates", verify_core(x))

    def test_need_level1_trace_and_valid_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            profile = root / "runtime/profile/task_ascend_pt"
            out = profile / "ASCEND_PROFILER_OUTPUT"
            out.mkdir(parents=True)
            cfg = dict(
                experimental_config={"_profiler_level": "Level1"},
                common_config={"activities": ["ProfilerActivity.CPU", "ProfilerActivity.NPU"]},
            )
            info = profile / "profiler_info.json"
            info.write_text(json.dumps(dict(config=cfg)))
            for name in ("trace_view.json", "ascend_pytorch_profiler.db"):
                (out / name).write_bytes(b"{}")
            (out / "kernel_details.csv").write_text("Type\ngp_exact_gate_3_0\ngp_exact_gate_1\n")
            step = out / "step_trace_time.csv"
            with step.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Computing", "Stage"])
                writer.writerows([[10, 12]] * 3)
            self.assertEqual(histogram(root, "runtime"), {"gp_exact_gate": 2})
            cfg["experimental_config"]["_profiler_level"] = "Level0"
            info.write_text(json.dumps(dict(config=cfg)))
            with self.assertRaises(ValueError):
                histogram(root, "runtime")
            cfg["experimental_config"]["_profiler_level"] = "Level1"
            info.write_text(json.dumps(dict(config=cfg)))
            step.write_text("Computing,Stage\n13,12\n10,12\n10,12\n")
            with self.assertRaises(ValueError):
                histogram(root, "runtime")


class CoverageLedger(unittest.TestCase):
    def test_cap_extra_calls_and_report_partial_types(self):
        events = dict(clip_replay=146, score_replay=146, head_replay=145, head_eager=1)
        audit = {
            "operators": {"a": [990, 990], "b": [10, 1], "c": [1, 0]},
            "calls": 1001,
            "fg": 991,
        }
        with patch("policy.config", return_value={"a": [9, 9], "b": [10, 1]}):
            result = coverage(audit, events)
            self.assertFalse(result["passes"])
            self.assertEqual(result["counts_hits_then_total"]["same_name_capped"], [10, 19])
            self.assertEqual(
                result["counts_hits_then_total"]["replay_adjusted_estimate"], [1555, 1799]
            )
            self.assertEqual((result["types_any"], result["types_all"], result["types"]), (2, 1, 3))
            with self.assertRaises(ValueError):
                coverage({**audit, "calls": 1000}, events)
            with self.assertRaises(ValueError):
                coverage(audit, dict(events, head_eager=0))


if __name__ == "__main__":
    unittest.main()
