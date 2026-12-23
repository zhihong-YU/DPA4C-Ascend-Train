"""Numerical checks for radial training, including the force loss pullback."""

import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/kernels"))


@unittest.skipIf(torch is None, "requires torch and NumPy")
class RadialTraining(unittest.TestCase):
    def test_reordered_directed_pairs(self):
        from radial_plan import reverse_plan

        edges = np.array([[3, 1, 7, 2, 8, 6, 0, 0], [1, 3, 2, 7, 6, 8, 0, 0]], dtype="i8")
        left, right, idx = reverse_plan(edges)
        np.testing.assert_array_equal(left, [1, 3, 5, 6])
        np.testing.assert_array_equal(right, [0, 2, 4, 7])
        np.testing.assert_array_equal(idx, np.repeat(np.arange(4), 2))
        bad = edges.copy()
        bad[0, 1] = 10
        with self.assertRaises(ValueError):
            reverse_plan(bad)
        bad = edges.copy()
        bad[:, 2:4] = edges[:, :2]
        with self.assertRaises(ValueError):
            reverse_plan(bad)

    def test_exact_float_groups(self):
        from radial_plan import equal_plan

        one = np.float32(1)
        up = np.nextafter(one, np.float32(2))
        r = np.array([0.0, one, up, one, up, 0.0, 5.0], dtype="f4")
        head, order, ptr, inv = equal_plan(r)
        self.assertEqual(len(head), 4)
        np.testing.assert_array_equal(r[head][inv], r)
        for gid, (lo, hi) in enumerate(zip(ptr[:-1], ptr[1:])):
            np.testing.assert_array_equal(order[lo:hi], np.flatnonzero(inv == gid))
        for bad in [-0.1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                equal_plan(np.array([1.0, bad], dtype="f4"))

    def test_tangent_and_parameter_pullbacks(self):
        from radial_plan import equal_plan

        # Include the small-radius limit, two arbitrary repeated values, and
        # unequal upstream derivatives for every directed row.
        radii = np.array([0, 1e-7, 1.41, 1.2, 1.41, 1.2, 1.41, 0, 2.8], dtype="f4")
        head, _, _, inv = equal_plan(radii)
        inv = torch.tensor(inv, dtype=torch.long)
        rand = torch.Generator().manual_seed(39031)

        def values(*shape):
            return torch.randn(*shape, generator=rand, dtype=torch.float64) * 0.2

        r = torch.from_numpy(radii).double().view(-1, 1).requires_grad_()
        f = torch.linspace(0.16, 2.9, 6, dtype=r.dtype).requires_grad_()
        w = values(6, 22).requires_grad_()
        c = values(11, 7).requires_grad_()
        u, v = values(len(r), 7), values(len(r), 7)

        def direct(radius):
            z = radius * f
            safe = torch.where(z == 0, 1.0, z)
            series = 1 - z.square() / 6 + z.pow(4) / 120 - z.pow(6) / 5040
            phi = f * torch.where(z.abs() < 0.001, series, z.sin() / safe)
            a, b = (phi @ w).chunk(2, 1)
            return (torch.nn.functional.silu(a) * b) @ c

        y = direct(r)
        force = torch.autograd.grad(y, r, v, create_graph=True)[0]
        expected = torch.autograd.grad((y * u).sum() + force.sum(), (r, f, w, c))

        # Independent analytic value, first derivative and curvature. Only
        # parameter rows are reduced. Each input gradient retains its own seed.
        t = r.detach()[head].reshape(-1, 1)
        z = t * f
        d = torch.where(z == 0, 1.0, z)
        small = z.abs() < 0.001
        phi = torch.where(small, 1 - z**2 / 6 + z**4 / 120 - z**6 / 5040, z.sin() / d)
        first = torch.where(small, -z / 3 + z**3 / 30 - z**5 / 840, (z.cos() - phi) / d)
        second = torch.where(small, -1 / 3 + z**2 / 10 - z**4 / 168, -phi - 2 * first / d)
        basis = torch.cat([phi * f, first * f**2, second * f**3])
        x, dx, xx = (basis @ w).chunk(3)
        a, b = x.chunk(2, 1)
        j, k = dx.chunk(2, 1)
        m, n = xx.chunk(2, 1)
        s = a.sigmoid()
        g = s * a
        ds = (1 - s) * s
        dg = s + a * ds
        gg = ds * (2 + a * (1 - 2 * s))
        val = g * b
        tang = g * k + dg * j * b
        curve = g * n + 2 * dg * j * k + (dg * m + gg * j.square()) * b
        z0, z1, z2 = torch.cat((val, tang, curve)).mm(c).chunk(3)
        torch.testing.assert_close(z0[inv], y, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close((z1[inv] * v).sum(1, True), force, atol=1e-11, rtol=1e-11)
        dr = (u * z1[inv] + v * z2[inv]).sum(1, True)
        p, q = [torch.zeros_like(z0).index_add_(0, inv, data) for data in (u, v)]
        dc = torch.cat((val, tang)).T @ torch.cat((p, q))
        h, e = (torch.cat((p, q)) @ c.T).chunk(2)
        da = (h * b + e * k) * dg + e * b * gg * j
        db = h * g + e * dg * j
        dx0 = torch.cat((da, db), 1)
        dx1 = torch.cat((e * b * dg, e * g), 1)
        dual = torch.cat((z.cos(), -f * z.sin()))
        grad = torch.cat((dx0, dx1))
        dw = basis[: len(grad)].T @ grad
        df = ((dual.T @ grad) * w).sum(1)
        for actual, wanted in zip((dr, df, dw, dc), expected):
            torch.testing.assert_close(actual, wanted, atol=2e-11, rtol=2e-11)
        self.assertGreater(abs((dr[2] - dr[4]).item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
