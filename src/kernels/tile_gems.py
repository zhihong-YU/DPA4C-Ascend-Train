"""Vector-core contraction. Tile over independent groups, no expanded operand storage."""

import torch
import triton
import triton.language as tl
from gp_gems import counts, cores, torch_device_fn, opts


@triton.jit
def rm_contract(
    A,
    V,
    D,
    U,
    W,
    Y,
    X,
    Z,
    N,
    M: tl.constexpr,
    K: tl.constexpr,
    J: tl.constexpr,
    R: tl.constexpr,
    H: tl.constexpr,
    L: tl.constexpr,
    C: tl.constexpr,
    MODE: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        n = t * R + tl.arange(0, R)
        m = tl.arange(0, H)
        k = tl.arange(0, L)
        j = tl.arange(0, C)
        ax = (n[:, None, None] * M + m[None, :, None]) * J + j[None, None, :]
        vx = (n[:, None, None] * K + k[None, :, None]) * J + j[None, None, :]
        yx = (n[:, None, None] * M + m[None, :, None]) * K + k[None, None, :]
        am = (n[:, None, None] < N) & (m[None, :, None] < M) & (j[None, None, :] < J)
        vm = (n[:, None, None] < N) & (k[None, :, None] < K) & (j[None, None, :] < J)
        ym = (n[:, None, None] < N) & (m[None, :, None] < M) & (k[None, None, :] < K)
        a = tl.load(A + ax, am, other=0.0)
        v = tl.load(V + vx, vm, other=0.0)
        if MODE == 0:
            y = tl.sum(a[:, :, None, :] * v[:, None, :, :], 3)
            tl.store(Y + yx, y, ym)
        else:
            d = tl.load(D + yx, ym, other=0.0)
            if MODE == 2:
                u = tl.load(U + vx, vm, other=0.0)
                w = tl.load(W + ax, am, other=0.0)
                g = tl.sum(a[:, :, None, :] * u[:, None, :, :], 3) + tl.sum(
                    w[:, :, None, :] * v[:, None, :, :], 3
                )
                tl.store(Y + yx, g, ym)
                a = w
                v = u
            z = tl.sum(d[:, :, :, None] * v[:, None, :, :], 2)
            x = tl.sum(d[:, :, :, None] * a[:, :, None, :], 1)
            tl.store(Z + ax, z, am)
            tl.store(X + vx, x, vm)


def run(a, v, d=None, u=None, w=None):
    n, p, i, j = a.shape
    m = p * i
    k = v.size(1)
    assert (
        v.shape == (n, k, j)
        and min(n, m, k, j) > 0
        and max(n * m * j, n * k * j, n * m * k) < 2**31
    )
    assert all(
        z.device == a.device and z.dtype == torch.float32 for z in (a, v, d, u, w) if z is not None
    )
    assert d is None or d.shape == (n, p, k, i)
    assert u is None or (u.shape == v.shape and w.shape == a.shape)
    h, l, c = [triton.next_power_of_2(q) for q in (m, k, j)]
    assert h * l * c <= 2048
    mode = 0 if d is None else 1 if u is None else 2
    r = min(32, (2048 if mode == 2 else 4096) // (h * l * c))
    a, v = a.contiguous(), v.contiguous()
    if mode:
        d = d.transpose(2, 3).contiguous()
    if mode == 2:
        u, w = u.contiguous(), w.contiguous()
    y = a.new_empty(n, p, i, k) if mode != 1 else a
    x, z = (torch.empty_like(v), torch.empty_like(a)) if mode else (a, v)
    with torch_device_fn.device(a.device):
        if (n, m, k, j) == (77824, 6, 8, 3):
            import rmlane

            grid = (min(cores, triton.cdiv(n, r)),)
            args = (a, v, d if mode else a, u if mode == 2 else a, w if mode == 2 else a)
            rmlane.run(*args, y, x, z, mode, cores)
            counts["rm_calls_" + str(mode)] += 1
            key = "rm_validated_" + str(mode)
            if counts[key] == 0:
                temp = [torch.empty_like(t) for t in (y, x, z)]
                rm_contract[grid](*args, *temp, n, m, k, j, r, h, l, c, mode, **opts)
                for t in [0] if mode == 0 else [1, 2] if mode == 1 else [0, 1, 2]:
                    with torch._C.DisableTorchFunction():
                        actual = (y, x, z)[t].detach().cpu()
                        expect = temp[t].detach().cpu()
                        torch.testing.assert_close(actual, expect, rtol=1e-5, atol=1e-6)
                        counts[key + "_err_" + str(t)] = float((actual - expect).abs().max())
                counts[key] += 1
        else:
            rm_contract[(min(cores, triton.cdiv(n, r)),)](
                a,
                v,
                d if mode else a,
                u if mode == 2 else a,
                w if mode == 2 else a,
                y,
                x,
                z,
                n,
                m,
                k,
                j,
                r,
                h,
                l,
                c,
                mode,
                **opts,
            )
    counts["tile_" + str(mode)] += 1
    if mode == 1:
        return x, z
    y = y.transpose(2, 3)
    return y if not mode else (z, x, y)
