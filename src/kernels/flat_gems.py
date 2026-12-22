"""Use a single row gather for the full atom gradient, then fuse both angular VJPs."""

import torch
import triton
import triton.language as tl
from gp_gems import check, counts, opts, torch_device_fn


@triton.jit
def gp_flat(
    D,
    T,
    A,
    B,
    W,
    GA,
    GB,
    DS,
    X,
    Y,
    Z,
    N,
    L: tl.constexpr,
    SD: tl.constexpr,
    ST: tl.constexpr,
    R: tl.constexpr,
    M: tl.constexpr,
):
    for k in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = k * R + tl.arange(0, R)
        j = tl.arange(0, M)
        mask = (i[:, None] < N) & (j[None, :] < L)
        off = i[:, None] * L + j[None, :]
        a = tl.load(A + off, mask, other=0.0)
        b = tl.load(B + off, mask, other=0.0)
        w = tl.load(W + i, i < N, other=0.0)
        d = tl.load(D + i[:, None] * SD + j[None, :], mask, other=0.0)
        t = tl.load(T + i[:, None] * ST + j[None, :], mask, other=0.0)
        ga = tl.load(GA + off, mask, other=0.0)
        gb = tl.load(GB + off, mask, other=0.0)
        ds = tl.load(DS + i, i < N, other=0.0)
        q = d * w[:, None] + t * ds[:, None]
        v = t * w[:, None]
        tl.store(X + off, q * b + v * ga, mask)
        tl.store(Y + off, q * a + v * gb, mask)
        tl.store(Z + i, tl.sum((ga * a + gb * b) * t, 1) + tl.sum(d * (a * b), 1), i < N)


def adj(d, i, t, a, b, w, ga, gb, ds, budget):
    n, l, m, r, grid = check(a, b, w, budget)
    h = d.size(1) - l - 2
    assert h > 0 and i.shape == (n,) and i.dtype == torch.long and d.device == i.device
    assert t.shape == a.shape == ga.shape == gb.shape and ds.shape == w.shape
    assert all(v.device == a.device and v.dtype == torch.float32 for v in (t, d, ga, gb, ds))
    if t.stride(1) != 1:
        t = t.contiguous()
    assert max(t.stride(0), d.size(1)) * n < 2**31
    from atom225 import read

    u, v, e, last = read(d.contiguous(), i)
    assert last.stride(1) == 1
    out = [torch.empty_like(z) for z in (a, b, w)]
    with torch_device_fn.device(a.device):
        import angle95 as ang
        from gp_gems import cores

        size = ang.sizes[2]
        if size > 0 and n == 1108994 and l == 95:
            ga, gb, ds = ga.contiguous(), gb.contiguous(), ds.contiguous()
            ang.fast(2, last, t, a, b, w, ga, gb, ds, *out, cores, size)
            if not counts["ang95_2"]:
                ref = [torch.empty_like(z) for z in out]
                gp_flat[grid](
                    last,
                    t,
                    a,
                    b,
                    w,
                    ga,
                    gb,
                    ds,
                    *ref,
                    n,
                    l,
                    last.stride(0),
                    t.stride(0),
                    r,
                    m,
                    **opts,
                )
                ang.compare(2, out, ref, counts)
            counts["ang95_2"] += 1
        else:
            gp_flat[grid](
                last,
                t,
                a,
                b,
                w,
                ga.contiguous(),
                gb.contiguous(),
                ds.contiguous(),
                *out,
                n,
                l,
                last.stride(0),
                t.stride(0),
                r,
                m,
                **opts,
            )
    counts["gp_flat"] += 1
    return u, v, e, *out


def activate():
    import gp_gems

    gp_gems.adj = adj
