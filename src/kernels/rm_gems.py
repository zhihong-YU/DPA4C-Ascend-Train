"""Private FlagGems operations for the fitting-network force and its VJP."""

import torch
import triton
import triton.language as tl
from gp_gems import counts, cores, torch_device_fn, opts


@triton.jit
def rm_fit(X, U, G, Y, Z, N, B: tl.constexpr, REV: tl.constexpr):
    for a in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        j = a * B + tl.arange(0, B)
        x = tl.load(X + j, j < N, other=0.0)
        u = tl.load(U + j, j < N, other=0.0)
        s = 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))
        r = 1.0 - s
        if REV:
            g = tl.load(G + j, j < N, other=0.0)
            v = (g * u) * (s * r) * (2.0 + x * (1.0 - 2.0 * s))
            tl.store(Z + j, (g * s) * (1.0 + x * r), j < N)
        else:
            v = (u * s) * (1.0 + x * r)
        tl.store(Y + j, v, j < N)


def activate(x, u, width, g=None):
    assert x.shape == u.shape and x.dtype == u.dtype == torch.float32 and x.device == u.device
    assert g is None or (g.shape == x.shape and g.dtype == x.dtype and g.device == x.device)
    n = x.numel()
    assert 0 < n < 2**31
    x = x.contiguous()
    u = u.contiguous()
    y = torch.empty_like(x)
    z = torch.empty_like(x) if g is not None else y
    with torch_device_fn.device(x.device):
        rm_fit[(min(cores, triton.cdiv(n, width)),)](
            x, u, x if g is None else g.contiguous(), y, z, n, width, g is not None, **opts
        )
    counts["fit_vjp" if g is not None else "fit"] += 1
    return (y, z) if g is not None else y
