"""Regression tests for admission and diagnostic thresholds, using synthetic values."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/common"))
from policy import compare_steps, guard, pair_passes, strict


def healthy():
    return dict(
        initial_energy=1e-7,
        final_energy=1e-7,
        initial_force=4e-7,
        final_force=3e-7,
        gradient_relative_l2=1e-7,
        outside=0,
        clip_relative=1e-7,
        start_loss=12.0,
        end_loss=10.0,
        max_loss=12.0,
        start_grad_norm=220.0,
        max_grad_norm=220.0,
    )


def pair():
    return dict(
        loss_relative_l2=0.001,
        max_loss_ratio=1.001,
        max_gradient_norm_ratio=1.001,
        optimizer=1e-6,
        ema=1e-6,
        first_loss_delta=1e-6,
        **{"gradient-step001": 1e-6, "updates-step001": 0.002},
    )


class NumericalPolicy(unittest.TestCase):
    def test_strict_bounds(self):
        self.assertTrue(strict(healthy()))
        for k, v in [
            ("initial_energy", 1e-5),
            ("final_energy", 1e-5),
            ("initial_force", 1e-4),
            ("final_force", 1e-4),
            ("outside", 1),
            ("gradient_relative_l2", 1e-4),
            ("clip_relative", 1e-5),
        ]:
            with self.subTest(field=k):
                self.assertFalse(strict({**healthy(), k: v}))

    def test_guard_distinguishes_rounding_from_divergence(self):
        data = dict(
            healthy(), final_energy=3e-4, final_force=6e-5, gradient_relative_l2=1.2e-4, outside=100
        )
        self.assertFalse(strict(data))
        self.assertTrue(guard(data))
        for k, v in [
            ("max_loss", 30.0),
            ("end_loss", 30.0),
            ("max_grad_norm", 800.0),
            ("final_energy", 1.0),
            ("final_force", 1.0),
            ("gradient_relative_l2", 0.1),
            ("clip_relative", 0.01),
        ]:
            self.assertFalse(guard({**data, k: v}))
        for k in data:
            self.assertFalse(guard({**data, k: float("nan")}))
        self.assertFalse(guard(dict(data, unrelated={"series": [1.0, float("inf")]})))

    def test_pair_gate(self):
        for hf in (True, False):
            self.assertTrue(pair_passes(pair(), hf))
            for k, v in [
                ("loss_relative_l2", 0.01),
                ("max_loss_ratio", 1.05),
                ("max_gradient_norm_ratio", 2),
                ("optimizer", 0.0001),
                ("ema", 0.0001),
                ("gradient-step001", 0.0001),
                ("first_loss_delta", 0.001),
            ]:
                self.assertFalse(pair_passes({**pair(), k: v}, hf), k)
        loose = {**pair(), "first_loss_delta": 2e-5, "updates-step001": 0.06}
        self.assertTrue(pair_passes(loose, True))
        self.assertFalse(pair_passes(loose, False))
        self.assertFalse(pair_passes({**loose, "updates-step001": 0.15}, True))

    def test_matched_trajectory(self):
        rows = [
            dict(step=i + 1, loss=10.0 + 1 / (i + 1), lr=0.0002, grad_norm=3.0) for i in range(150)
        ]
        self.assertEqual(compare_steps(rows, rows)["loss_relative_l2"], 0.0)
        scaled = [dict(x, loss=x["loss"] * 1.001) for x in rows]
        self.assertAlmostEqual(compare_steps(scaled, rows)["loss_relative_l2"], 0.001)
        for bad in [
            rows[:-1],
            list(reversed(rows)),
            [dict(rows[0], lr=0.1)] + rows[1:],
            [dict(rows[0], grad_norm=float("inf"))] + rows[1:],
        ]:
            with self.assertRaises(ValueError):
                compare_steps(bad, rows)


if __name__ == "__main__":
    unittest.main()
