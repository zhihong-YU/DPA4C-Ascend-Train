"""Portable checks for the benchmark contract. No Ascend installation required."""

from pathlib import Path
import ast
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src/common"))
import contract
from contract import BENCH, TRAIN, digest, metrics, training_mfu, training_reference


class TrainingContract(unittest.TestCase):
    def test_workload(self):
        self.assertEqual(
            (TRAIN["model"], TRAIN["batch"], TRAIN["atoms_per_frame"]), ("DPA4C", 4864, 16)
        )
        self.assertEqual(
            (TRAIN["optimizer"], TRAIN["max_norm"], TRAIN["ema"]), ("HybridMuon", 5, 0.999)
        )
        self.assertEqual((BENCH["warmup_steps"], BENCH["measured_steps"]), (50, 100))
        self.assertEqual(
            (BENCH["profile_steps"], BENCH["clean_profile_steps"]), ([7, 8, 9], [23, 24, 25])
        )
        plan = ast.parse((REPO / "src/common/math_mode.py").read_text())
        switches = [
            ast.literal_eval(n.value)
            for n in plan.body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MATMUL_HF32"
        ]
        self.assertEqual(switches, [TRAIN["matmul_hf32"]])
        peak = 158.37064143186365 if TRAIN["matmul_hf32"] else 88.4736
        self.assertEqual(BENCH["peak_tflops"], peak)
        self.assertEqual(BENCH["logical_flops"], 4_858_283_032_336)

    def test_window_accounting(self):
        result = metrics(32.0)
        self.assertEqual(result["cards"], 1)
        self.assertEqual(result["step_ms"], 320.0)
        self.assertAlmostEqual(result["achieved_logical_tflops"], 4.858283032336 / 0.32)
        self.assertAlmostEqual(
            result["logical_reference_mfu_percent"],
            100 * 4.858283032336 / 0.32 / BENCH["peak_tflops"],
        )
        self.assertEqual(metrics(64.0)["step_ms"], result["step_ms"] * 2)
        for value in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                metrics(value)
        with self.assertRaises(ValueError):
            metrics(1.0, 150)
        with self.assertRaises(ValueError):
            training_reference("DPA4C", "large", 32)
        with self.assertRaises(ValueError):
            training_mfu("DPA4C", "large", None, 4864, 100, 32.0, cards=2)

    def test_flop_receipt(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"DPA4_DATA_ROOT": tmp}),
        ):
            ref = Path(tmp) / "reference"
            ref.mkdir()
            proof = ref / "logical-flops-native-cpu.json"
            for value, unknown in [(1, []), (BENCH["logical_flops"], ["new_op"])]:
                contract.save(proof, dict(batch=4864, summary=dict(flops=value, unknown=unknown)))
                with self.assertRaises(ValueError):
                    training_mfu("DPA4C", "large", None, 4864, 100, 32.0)
            contract.save(
                proof, dict(batch=4864, summary=dict(flops=BENCH["logical_flops"], unknown=[]))
            )
            result = training_mfu("DPA4C", "large", None, 4864, 100, 32.0)
            self.assertEqual(result["flops_source_sha256"], digest(proof))

    def test_input_manifest(self):
        manifest = contract.config("inputs")
        self.assertTrue(
            {"init.pt", "cpu-batch.pt", "reference/gradients-step001-global.pt"} <= set(manifest)
        )
        for group in [manifest, contract.config("flaggems")]:
            for relative, sha in group.items():
                self.assertFalse(Path(relative).is_absolute())
                self.assertNotIn("..", Path(relative).parts)
                self.assertRegex(sha, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
