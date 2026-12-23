"""The archived reference and the new training source have independent checks."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/common"), str(ROOT / "benchmarks")]
from evidence import fingerprint
from training_update import verify_training_update


class TrainingRevision(unittest.TestCase):
    def test_reject_incomplete_windows_and_inaccurate_coverage(self):
        original = (ROOT / "benchmarks/training_update.json").read_text()
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder) / "incorrect.json"
            for key, value in {
                "groups": -1,
                "hits": 1,
                "guard_pass": 0,
                "device": 13,
                "max_loss_ratio": 5,
                "paired_grad": 0.35,
                "pinned": 0,
                "final_energy": 0.01,
            }.items():
                with self.subTest(field=key):
                    obj = json.loads(original)
                    obj["observations"][0][key] = value
                    tmp.write_text(json.dumps(obj))
                    with self.assertRaises(ValueError):
                        verify_training_update(
                            {obj["published_sha256"]}, obj["training_sha256"], tmp
                        )

    def test_reject_mismatched_summaries_and_source(self):
        path = ROOT / "benchmarks/training_update.json"
        obj = json.loads(path.read_text())
        old = {obj["published_sha256"]}
        live = hashlib.sha256(
            json.dumps(fingerprint(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        report = verify_training_update(old, live)
        self.assertGreater(report["step_ms"], 0)
        with self.assertRaises(ValueError):
            verify_training_update({"bad"}, live)
        with self.assertRaises(ValueError):
            verify_training_update(old, "changed")
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder) / "copy.json"
            obj["observations"][0]["step_ms"] += 2
            tmp.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                verify_training_update(old, live, tmp)
