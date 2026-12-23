"""Device-only checks for the training pullback on independently generated data."""

import os
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(os.environ.get("DPA4_TEST_NPU") == "1", "requires an Ascend device")
class TrainingJetDevice(unittest.TestCase):
    def test_directed_gradients_and_live_guards(self):
        import torch
        import torch_npu  # noqa: F401

        sys.path.insert(0, str(Path(os.environ["DPA4_FLAGGEMS_ROOT"]) / "src"))
        from contract import TRAIN

        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format = False
        torch.npu.matmul.allow_hf32 = TRAIN["matmul_hf32"]
        torch.npu.conv.allow_hf32 = False
        torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
        import radial_jet as jet

        rng = torch.Generator().manual_seed(2349)
        count = 2053
        left = torch.arange(count)
        right = left + count
        order = torch.randperm(count * 2, generator=rng)
        edges = torch.stack((torch.cat((left, right)), torch.cat((right, left))))[:, order]
        edges = torch.nn.functional.pad(edges, (0, 2)).contiguous()
        # One unique distance per pair, no repeated structures, two padding rows.
        base = torch.linspace(0.35, 4.25, count, dtype=torch.float32)
        radius = torch.cat((base.repeat(2)[order], torch.tensor([1e-7, 1e-7])))[:, None]
        f = torch.linspace(0.3, 3.2, 16)
        w = torch.randn(16, 688, generator=rng) * 0.06
        c = torch.randn(344, 132, generator=rng) * 0.025
        du, dv = (torch.randn(len(radius), 132, generator=rng) for _ in range(2))
        r, freq, a, b = (v.double().requires_grad_() for v in (radius, f, w, c))

        def direct(x):
            z = x * freq
            safe = torch.where(z == 0, 1.0, z)
            small = 1 - z**2 / 6 + z**4 / 120 - z**6 / 5040
            phi = freq * torch.where(z.abs() < 1e-3, small, z.sin() / safe)
            u, v = (phi @ a).chunk(2, dim=1)
            return (torch.nn.functional.silu(u) * v) @ b

        value, tangent = torch.func.jvp(direct, (r,), (torch.ones_like(r),))
        reference = torch.autograd.grad(
            (value, tangent), (r, freq, a, b), (du.double(), dv.double())
        )
        inputs = tuple(t.npu().requires_grad_() for t in (radius, f, w, c))
        device_edges = edges.npu()
        previous = jet._plan
        try:
            jet._plan = None
            outputs = jet.Jet.apply(inputs[0], inputs[1], device_edges, inputs[2], inputs[3])
            grads = torch.autograd.grad(outputs, inputs, (du.npu(), dv.npu()))
            limit = 0.01 if TRAIN["matmul_hf32"] else 0.0001
            for name, x, y in zip(
                ("value", "tangent", "radius", "frequency", "w", "c"),
                (*outputs, *grads),
                (value, tangent, *reference),
            ):
                delta = x.detach().cpu().double() - y.detach()
                relative = float(delta.norm() / y.detach().norm().clamp_min(1.0e-14))
                self.assertLess(relative, limit, name)
                print(f"Radial {name} relative error {relative:.6g}")
            # Positive test for a new set of live radii, then break one pair.
            changed = radius.clone()
            changed[:-2] *= 0.97
            with torch.no_grad():
                current, _, _, inv = jet.radius_pairs(changed.npu(), device_edges)
                self.assertTrue(torch.equal(current.cpu()[inv.cpu().long()], changed))
                changed[0] += 0.001
                with self.assertRaises(ValueError):
                    jet.radius_pairs(changed.npu(), device_edges)
                if "jet_pairs" in jet.counts:
                    with self.assertRaises(ValueError):
                        jet.radius_pairs(radius.npu(), device_edges.flip(0).contiguous())
        finally:
            jet._plan = previous


if __name__ == "__main__":
    unittest.main()
