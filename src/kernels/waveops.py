"""FlagGems radial basis. Exact analytic mixed derivative for trainable frequencies."""

import triton
import torch
import math
import triton.language as tl
from gp_gems import cores, opts, counts, torch_device_fn


@triton.jit
def gp_waves(
    R,
    F,
    Y,
    K,
    U,
    V,
    DR,
    DF,
    N,
    H: tl.constexpr,
    B: tl.constexpr,
    REV: tl.constexpr,
    DRAD: tl.constexpr,
):
    j = tl.arange(0, H)
    f = tl.load(F + j)
    for p in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        i = p * B + tl.arange(0, B)
        ix = i[:, None] * H + j[None, :]
        good = i[:, None] < N
        r = tl.load(R + i, i < N, other=0.0)
        z = r[:, None] * f[None, :]
        zero = z == 0.0
        w = tl.where(zero, 1.0, z)
        s = tl.sin(z)
        c = tl.cos(z)
        if REV:
            u = tl.load(U + ix, good, other=0.0)
            v = tl.load(V + ix, good, other=0.0)
            df = u * c - v * (s * f[None, :])
            tl.store(DF + p * H + j, tl.sum(df, axis=0))
            if DRAD:
                a = tl.where(zero, 1.0, s / w)
                b = (c - a) / w
                h = -a - 2.0 * b / w
                zz = z * z
                h = tl.where(tl.abs(z) < 1.0e-3, -1.0 / 3.0 + zz * (0.1 - zz / 168.0), h)
                b = tl.where(tl.abs(z)<1.e-3,z*(-1./3.+zz*(1./30.-zz/840.)),b)
                dr = ((u * b + v * (h * f[None, :])) * f[None, :]) * f[None, :]
                tl.store(DR + i, tl.sum(dr, axis=1), i < N)
        else:
            a = tl.where(zero, 1.0, s / w)
            # The self-edge guards are near zero. The subtraction c - sinc(z)
            # would lose all significant digits in FP32.
            z2 = z*z
            near = z*(-1.0/3.0 + z2*(1.0/30.0 - z2/840.0))
            b = tl.where(tl.abs(z) < 1.e-3, near, (c-a)/w)
            tl.store(Y + ix, f[None, :] * a, good)
            tl.store(K + ix, (f[None, :] * b) * f[None, :], good)


def basis(r, f):
    n, h = r.size(0), f.numel()
    assert r.is_contiguous() and f.is_contiguous() and f.device == r.device
    assert f.dtype == r.dtype == torch.float32 and n * h < 2**30 and h == 16 and n > 0
    y = r.new_empty((n, h))
    k = torch.empty_like(y)
    with torch_device_fn.device(r.device):
        gp_waves[(cores,)](r, f, y, k, y, y, r, f, n, h, 128, False, False, **opts)
    return y, k


def pull(r, f, u, v, need):
    n, h = r.size(0), f.numel()
    assert u.shape == v.shape == (n, h) and u.device == v.device == r.device
    assert u.dtype == v.dtype == r.dtype
    b = 64 if need else 128
    df = r.new_empty((triton.cdiv(n, b), h))
    dr = torch.empty_like(r) if need else r
    with torch_device_fn.device(r.device):
        gp_waves[(cores,)](
            r, f, r, r, u.contiguous(), v.contiguous(), dr, df, n, h, b, True, need, **opts
        )
    return dr if need else None, df.sum(0).view_as(f)


def validate(r, f, u, v, need, ans, reference):
    r0 = r[:4096].contiguous()
    u0 = u[:4096].contiguous()
    v0 = v[:4096].contiguous()
    small = pull(r0, f, u0, v0, need)
    gold = reference(
        r0.cpu().double(), f.cpu().double(), u0.cpu().double(), v0.cpu().double(), need
    )
    for k, x, y in zip(("r", "f"), small, gold):
        if x is None and y is None:
            continue
        err = (x.cpu().double() - y).abs().max().item()
        rel = err / max(float(y.abs().max()), 1.0e-10)
        assert math.isfinite(err) and (rel < 0.002 or err < 1e-5), (k, err, rel)
        counts["wave_" + k + "_rev"] = rel
    counts["wave_needs_r"] = int(need)
    counts["wave_tested"] = len(r0)
