"""Fuse the direction/radius pullback and both destination gathers in parameter backward."""

import torch
import triton
import triton.language as tl
from gp_gems import counts, cores, torch_device_fn, opts


@triton.jit
def tl8_radial(
    X,
    R,
    M,
    U,
    Q,
    Y,
    G,
    L,
    H,
    E,
    DU,
    DQ,
    DX,
    DR,
    N,
    C: tl.constexpr,
    B: tl.constexpr,
    W: tl.constexpr,
    REV: tl.constexpr,
    PAIR: tl.constexpr,
    EXTRA: tl.constexpr,
):
    for k in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        i = k * B + tl.arange(0, B)
        j = tl.arange(0, W)
        off = i[:, None] * C + j[None, :]
        mask = (i[:, None] < N) & (j[None, :] < C)
        x = tl.load(X + off, mask, other=0.0)
        r = tl.load(R + i, i < N, other=1.0)
        m = tl.load(M + i, i < N, other=0.0)
        h = (x / r[:, None]) / r[:, None]
        if REV:
            if PAIR:
                a = tl.load(L + i, i < N, other=0).to(tl.int32)
                b = tl.load(H + i, i < N, other=0).to(tl.int32)
                ga = tl.load(G + a[:, None] * C + j[None, :], mask, other=0.0)
                gb = tl.load(G + b[:, None] * C + j[None, :], mask, other=0.0)
                grad = ga - gb
                if EXTRA:
                    grad = grad + tl.load(E + off, mask, other=0.0)
            else:
                grad = tl.load(G + off, mask, other=0.0)
            grad = grad * m[:, None]
            v = grad * x
            dq = tl.sum(v + v, 1) / (r * 2.0)
            du = grad / r[:, None] - dq[:, None] * h
            u = tl.load(U + off, mask, other=0.0)
            q = tl.load(Q + i, i < N, other=0.0)
            delta = (q + tl.sum((-u) * h, 1)) / (r * 2.0)
            cross = (-u) * dq[:, None]
            z = grad * delta[:, None]
            dx = (z + z) + (cross / r[:, None]) / r[:, None]
            dr = (
                tl.sum(
                    -grad * ((u / r[:, None]) / r[:, None])
                    + cross * (-h / r[:, None])
                    + (cross / r[:, None]) * (-h),
                    1,
                )
                - 2.0 * dq * delta
            )
            tl.store(DX + off, dx, mask)
            tl.store(DR + i, dr, i < N)
            tl.store(DU + off, du, mask)
            tl.store(DQ + i, dq, i < N)
        else:
            u = tl.load(U + off, mask, other=0.0)
            q = tl.load(Q + i, i < N, other=0.0)
            delta = (q + tl.sum((-u) * h, 1)) / (r * 2.0)
            y = x * delta[:, None]
            tl.store(Y + off, ((u / r[:, None] + y) + y) * m[:, None], mask)


def run(x, r, m, u, q, g=None, lo=None, hi=None, extra=None, budget=2048):
    import marks

    if marks.active and g is not None:
        marks.mark("radial")
    n, c = x.shape
    assert all(t.device == x.device and t.dtype == torch.float32 for t in (x, r, m, u, q))
    assert (
        0 < c <= 32
        and n > 0
        and (n + 4096) * c < 2**31
        and u.shape == x.shape
        and m.shape == r.shape == q.shape == (n, 1)
    )
    rev = g is not None
    pair = lo is not None
    if pair:
        assert all(
            t.device == x.device and t.dtype in (torch.int32, torch.int64) and t.shape == (n,)
            for t in (lo, hi)
        )
    if rev:
        assert g.device == x.device and g.dtype == x.dtype and g.size(1) == c and g.numel() < 2**31

    def dense(t):
        return t.contiguous() if t is not None else x

    w = triton.next_power_of_2(c)
    b = min(256 if w <= 2 else 512, budget // w)
    y = x.new_empty(x.shape)
    dq = x.new_empty(q.shape) if rev else x
    dx, dr = (torch.empty_like(y), torch.empty_like(dq)) if rev else (x, x)
    with torch_device_fn.device(x.device):
        grid = (min(cores, triton.cdiv(n, b)),)
        a = dense(x), dense(r), dense(m), dense(u), dense(q)
        bwd = dense(g), dense(lo), dense(hi), dense(extra)
        tail = n, c, b, w, rev, pair, extra is not None
        if c == 3:
            import radxyz

            radxyz.tl8_path[grid](*a, y, *bwd, y, dq, dx, dr, *tail, **opts)
            label = "path_" + str(int(rev))
            if counts[label] == 0:
                check = torch.empty_like(y)
                dt, xt, rt = (
                    (torch.empty_like(dq), torch.empty_like(dx), torch.empty_like(dr))
                    if rev
                    else (x, x, x)
                )
                tl8_radial[grid](*a, check, *bwd, check, dt, xt, rt, *tail, **opts)
                with torch._C.DisableTorchFunction():
                    for j, (u0, u1) in enumerate(
                        zip((y, dq, dx, dr) if rev else (y,), (check, dt, xt, rt))
                    ):
                        ref = u1.detach().cpu()
                        got = u0.detach().cpu()
                        counts[label + "_diff" + str(j)] = float((ref - got).abs().max())
                        torch.testing.assert_close(got, ref, rtol=5.0e-6, atol=2.0e-6)
                counts[label + "_checked"] = n
            counts[label] += 1
        else:
            tl8_radial[grid](*a, y, *bwd, y, dq, dx, dr, *tail, **opts)
    counts["tl8_radial_" + str(int(rev))] += 1
    return (dx, dr, y, dq) if rev else y
