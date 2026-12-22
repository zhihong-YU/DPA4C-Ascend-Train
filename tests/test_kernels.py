"""Operator audit tests and optional on-device checks against CPU autograd."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src/common"))
from policy import coverage
from contract import TRAIN

EVENTS = dict(clip_replay=146, score_replay=146, head_replay=145, head_eager=1)


class OperatorAudit(unittest.TestCase):
    def test_caps_distinct_from_live_coverage(self):
        fixture = dict(
            calls=2003, fg=2001, operators={"mul": [2000, 2000], "mm": [2, 0], "cos": [1, 1]}
        )
        result = coverage(fixture, EVENTS)
        self.assertEqual((result["types"], result["types_any"], result["types_all"]), (3, 2, 2))
        raw = result["counts_hits_then_total"]
        self.assertEqual(raw["measured"], [2001, 2003])
        self.assertEqual(raw["same_name_capped"], [2000, 2003])
        self.assertEqual(raw["replay_adjusted_estimate"], [2565, 2801])
        self.assertTrue(result["passes"])

    def test_replay_and_names_fail_closed(self):
        fixture = dict(calls=1000, fg=1000, operators={"mul": [1000, 1000]})
        for field in EVENTS:
            with self.assertRaises(ValueError):
                coverage(fixture, {**EVENTS, field: 0})
        for change in [
            dict(fg=1001),
            dict(calls=999),
            dict(operators={"extra": [1000, 1000]}),
            dict(operators={"mul": [1000, 1001]}),
        ]:
            with self.assertRaises(ValueError):
                coverage({**fixture, **change}, EVENTS)
        adjusted = coverage(dict(calls=10, fg=10, operators={"mul": [10, 10]}), EVENTS)
        self.assertFalse(adjusted["passes"])
        capped = coverage(
            dict(
                calls=10000,
                fg=9300,
                operators={"mul": [100, 100], "extra": [9200, 9200], "mm": [700, 0]},
            ),
            EVENTS,
        )
        self.assertGreater(capped["percent"]["measured"], 90.0)
        self.assertFalse(capped["passes"])


@unittest.skipUnless(os.environ.get("DPA4_TEST_NPU") == "1", "enable with scripts/test.sh --device")
class AscendKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch
        import torch_npu

        sys.path.insert(0, str(Path(os.environ["DPA4_FLAGGEMS_ROOT"]) / "src"))
        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format = False
        torch.npu.matmul.allow_hf32 = TRAIN["matmul_hf32"]
        torch.npu.conv.allow_hf32 = False
        torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
        torch.manual_seed(2301)

    def test_strided_fit_gradients_and_unused_branch(self):
        # Regression for column-major, four-wide gradients.
        from types import SimpleNamespace
        from fitparts import grad, WIDTHS

        rows = 77824
        inputs = [torch.randn(w, rows).T for w in WIDTHS]
        inputs[3].zero_()
        device_parts = [v.T.contiguous().npu().T for v in inputs]
        self.assertEqual(device_parts[6].stride(), (1, rows))
        device_parts[3] = None
        got = grad(SimpleNamespace(reference=torch.device("npu:0")), *device_parts)
        self.assertTrue(torch.equal(got.cpu(), torch.cat(inputs, dim=1)))

    def test_periodic_indices_and_geometry(self):
        import extra_gems

        n = extra_gems.EDGES
        limits = torch.iinfo(torch.int64)
        edge = torch.tensor(
            [
                limits.min,
                limits.min + 1,
                -(1 << 48) - 1,
                -77825,
                -77824,
                -1,
                0,
                1,
                77823,
                77824,
                77825,
                1 << 40,
                limits.max - 1,
                limits.max,
            ]
        )
        x = edge.repeat(n // len(edge) + 1)[:n].clone()
        self.assertTrue(
            torch.equal(
                x.remainder(77824), extra_gems.extra("remainder.Scalar", (x.npu(), 77824), {}).cpu()
            )
        )
        delta = torch.zeros((4864, 16, 16, 3))
        delta[0, 0, 0] = torch.tensor([3.0, -4.0, 0.0])
        delta[-1, 15, 15] = torch.tensor([0.0, 0.0, -6.0])
        a = delta.npu()
        got = extra_gems.possible("linalg_vector_norm", (a, 2, [-1]), {})
        self.assertTrue(torch.equal(got.cpu(), torch.linalg.vector_norm(delta, dim=-1)))
        self.assertIsNone(extra_gems.possible("linalg_vector_norm", (a, 2, [1]), {}))
        self.assertIsNone(extra_gems.possible("linalg_vector_norm", (a[:1], 2, [-1]), {}))

    def test_mixed_derivatives_with_partial_last_tile(self):
        from gateptr import gc_exact, gp_exact_gate
        from pool_gems import cores

        n, h = 257, 344
        x = torch.randn(n, 2 * h, requires_grad=True)
        u = torch.randn(n, h, requires_grad=True)
        d = torch.randn_like(u)
        g = torch.randn_like(x)
        a, b = x.chunk(2, 1)
        y = (a * a.sigmoid()) * b
        (force,) = torch.autograd.grad(y, x, u, create_graph=True)
        dx, du = torch.autograd.grad((force * g).sum() + (y * d).sum(), (x, u))
        xn, un, dn, gn = [v.detach().npu() for v in (x, u, d, g)]

        def check(v, ref):
            torch.testing.assert_close(v.cpu(), ref.detach(), atol=4e-6, rtol=1e-5)

        for chain, ref in [(False, y), (True, force)]:
            out = torch.empty_like(xn if chain else un)
            gc_exact[(cores,)](
                xn, un, out, n, h, 8, 512, chain, num_stages=1, enable_fp_fusion=False
            )
            check(out, ref)
        for final, ref in [(False, du), (True, dx)]:
            for simple in (True, False):
                out = torch.empty_like(xn if final else un)
                gp_exact_gate[(cores,)](
                    xn,
                    un,
                    gn,
                    dn,
                    out,
                    n,
                    h,
                    h,
                    2 * h,
                    1,
                    h,
                    1,
                    6 if final else 10,
                    512,
                    final,
                    simple,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
                check(out, ref)

    def test_mask_endpoints_and_nonfinite_values(self):
        import extra_gems

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            values = torch.tensor(
                [0.0, -1.0, float("nan"), float("inf"), -float("inf")], device="npu"
            )
            with extra_gems.install(path):
                for n in (4864, 77824):
                    mask = torch.ones(n, dtype=torch.bool, device="npu")
                    self.assertTrue(mask.all().item())
                    mask[-1] = False
                    self.assertFalse(mask.all().item())
                self.assertEqual(
                    [bool(v.isfinite()) for v in values], [True, True, False, False, False]
                )
                ramp = torch.arange(16, device="npu")
                self.assertTrue(
                    torch.equal(
                        (ramp[:, None] != ramp[None, :]).cpu(), ~torch.eye(16, dtype=torch.bool)
                    )
                )
            audit = json.loads((path / "extra-gems.json").read_text())
            for op in ("all", "ne.Tensor", "isfinite"):
                self.assertTrue(audit["same"][op])


if __name__ == "__main__":
    unittest.main()
