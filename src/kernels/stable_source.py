"""Compute one source-table row per owner, retaining stable segment order and FP32 products."""

import torch
import triton
import triton.language as tl
from pool_gems import cores

R = 8
state = None


@triton.jit
def dpa4c_source_rows(
    U,
    B,
    C,
    V,
    Y,
    L,
    O,
    DG,
    DA,
    ORDER,
    P,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    T: tl.constexpr,
    SU: tl.constexpr,
    SV: tl.constexpr,
    SY: tl.constexpr,
    SL: tl.constexpr,
):
    h = tl.arange(0, H)
    j = tl.arange(0, K)
    for t in range(tl.program_id(0), N, tl.num_programs(0)):
        lo = tl.load(P + t)
        hi = tl.load(P + t + 1)
        z = tl.full((K, H), 0.0, tl.float32)
        a = tl.full((H,), 0.0, tl.float32)
        gain = tl.full((H,), 0.0, tl.float32)
        for chunk in range(lo, hi, T):
            r = chunk + tl.arange(0, T)
            ix = tl.load(ORDER + r, r < hi, other=0)
            ok = r[:, None] < hi
            off = ix[:, None] * H + h[None, :]
            b = tl.load(B + off, ok, other=0.0)
            c = tl.load(C + off, ok, other=0.0)
            u = tl.load(U + ix[:, None] * SU + j[None, :], ok, other=0.0)
            v = tl.load(V + ix[:, None] * SV + j[None, :], ok, other=0.0)
            z = z + tl.sum(u[:, :, None] * b[:, None, :] + v[:, :, None] * c[:, None, :], 0)
            y = tl.load(Y + ix[:, None] * SY + h[None, :], ok, other=0.0)
            l = tl.load(L + ix[:, None] * SL + h[None, :], ok, other=0.0)
            gain = gain + tl.sum(y * c + l * b, 0)
            a = a + tl.sum(c, 0)
        tl.store(O + (t * K + j[:, None]) * H + h[None, :], z)
        tl.store(DG + t * H + h, gain)
        tl.store(DA + t * H + h, a)


def gather(idx, s, g, order, u, b, c, v, y, l):
    global state
    from edge_rules import counts

    assert s.shape == (70376, 512) and g.shape == (70376, 128) and order.dtype == torch.int32
    assert idx.shape == order.shape == (1108994,) and b.is_contiguous() and c.is_contiguous()
    assert u.shape[1] == v.shape[1] == 4
    if state is None or idx is not state[0]:
        import numpy as np

        labels = idx.cpu().numpy()
        lengths = np.bincount(labels, minlength=len(s))
        assert lengths.sum() == len(idx) and len(lengths) == len(s)
        assert np.array_equal(np.argsort(labels, kind="stable"), order.cpu().numpy())
        ptr = np.r_[0, lengths.cumsum()].astype("int32")
        state = idx, torch.from_numpy(ptr).to(s.device)
        counts["source_max"] = int(lengths.max())
        counts["source_build"] += 1
    ds, dg, da = [torch.empty_like(x) for x in (s, g, g)]
    dpa4c_source_rows[(cores,)](
        u,
        b,
        c,
        v,
        y,
        l,
        ds,
        dg,
        da,
        order,
        state[1],
        len(s),
        128,
        4,
        R,
        u.stride(0),
        v.stride(0),
        y.stride(0),
        l.stride(0),
        num_stages=1,
        enable_fp_fusion=False,
    )
    counts["source_direct"] += 1
    return ds, dg, da
