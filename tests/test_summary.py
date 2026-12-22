"""Verify summaries and reject mixed precision or failed reports."""

import sys
import tempfile
from pathlib import Path
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src/common"))
from contract import TRAIN, metrics, save
from summarize import aggregate


def summary(seconds):
    return dict(
        training=metrics(seconds),
        optimizer_updates=150,
        anomaly_guard_pass=True,
        strict_cpu_pass=not TRAIN["matmul_hf32"],
        precision="HF32" if TRAIN["matmul_hf32"] else "FP32",
        accuracy={
            k: 0.0
            for k in (
                "initial_energy",
                "final_energy",
                "initial_force",
                "final_force",
                "gradient_relative_l2",
                "clip_relative",
                "outside",
            )
        },
        passes=True,
        comparison={"passes": True},
        coverage=dict(
            percent=dict(measured=85, same_name_capped=82, replay_adjusted_estimate=83),
            runtime_sensitivity=dict(percent=82),
        ),
    )


class Aggregation(unittest.TestCase):
    def test_calculate_mfu_from_median_step_time(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = (Path(t) / f"report{i}.json" for i in range(2))
            save(a, summary(22))
            save(b, summary(32))
            data = aggregate([a, b], paired=True)
            self.assertEqual(data["runs"], 2)
            self.assertEqual(data["median_step_ms"], 270.0)
            self.assertEqual(
                data["median_time_mfu_pct"], metrics(27)["logical_reference_mfu_percent"]
            )
            with self.assertRaises(ValueError):
                aggregate([a, a])

    def test_reject_noncomparable_data(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "result.json"
            for k, v in [
                ("optimizer_updates", 149),
                ("precision", "unknown"),
                ("passes", False),
                ("comparison", None),
                ("anomaly_guard_pass", False),
            ]:
                save(path, {**summary(32), k: v})
                with self.assertRaises(ValueError):
                    aggregate([path], paired=True)
            q = summary(32)
            q["training"]["step_ms"] = 10
            save(path, q)
            with self.assertRaises(ValueError):
                aggregate([path])
