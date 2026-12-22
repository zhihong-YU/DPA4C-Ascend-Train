import torch
import triton
import triton.language as tl


@triton.jit
def read225(T, lo, p, N, S: tl.constexpr, R: tl.constexpr):
    if S == 95:
        j = lo * 95 + p
        return tl.load(T + j, (p < R * 95) & (j < N * 95), other=0.0)
    else:
        a = tl.arange(0, R * 256)
        j = lo * S + a
        x = tl.load(T + j, (a < (R - 1) * S + 95) & (j < (N - 1) * S + 95), other=0.0)
        return tl.gather(x, tl.where(p < R * 95, (p // 95) * S + (p % 95), 0), axis=0)


@triton.jit
def gp_strip(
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
    SD: tl.constexpr,
    ST: tl.constexpr,
    R: tl.constexpr,
    MODE: tl.constexpr,
):
    p = tl.arange(0, 128 * R)
    grp = tl.where(p < 95 * R, p // 95, 0)
    unpack = tl.where(p % 128 < 95, (p // 128) * 95 + p % 128, 95 * R)
    for k in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        lo = k * R
        i = lo + tl.arange(0, R)
        j = lo * 95 + p
        ok = (j < N * 95) & (p < 95 * R)
        a = tl.load(A + j, ok, other=0.0)
        b = tl.load(B + j, ok, other=0.0)
        w = tl.gather(tl.load(W + i, i < N, other=0.0), grp, axis=0)
        t = read225(T, lo, p, N, ST, R)
        v = t * w
        if MODE == 0:
            tl.store(X + j, v * a, ok)
            tl.store(Y + j, v * b, ok)
            q = tl.gather(t * (a * b), unpack, axis=0)
            tl.store(Z + i, tl.sum(tl.reshape(q, (R, 128)), 1), i < N)
        else:
            d = read225(D, lo, p, N, SD, R)
            ga = tl.load(GA + j, ok, other=0.0)
            gb = tl.load(GB + j, ok, other=0.0)
            ds = tl.gather(tl.load(DS + i, i < N, other=0.0), grp, axis=0)
            q = d * w + t * ds
            tl.store(X + j, q * b + v * ga, ok)
            tl.store(Y + j, q * a + v * gb, ok)
            y1 = tl.gather((ga * a + gb * b) * t, unpack, axis=0)
            y2 = tl.gather(d * (a * b), unpack, axis=0)
            res = tl.sum(tl.reshape(y1, (R, 128)), 1) + tl.sum(tl.reshape(y2, (R, 128)), 1)
            tl.store(Z + i, res, i < N)


def fast(mode, d, t, a, b, w, ga, gb, ds, x, y, z, cores, r):
    n, h = a.shape
    assert (
        mode in (0, 2)
        and n == 1108994
        and h == 95
        and all(u.is_contiguous() for u in (a, b, w, ga, gb, ds, x, y, z))
    )
    assert t.stride(1) == 1 and t.stride(0) in (95, 225)
    assert mode == 0 or d.stride(1) == 1 and d.stride(0) in (95, 225)
    gp_strip[(cores,)](
        d,
        t,
        a,
        b,
        w,
        ga,
        gb,
        ds,
        x,
        y,
        z,
        n,
        d.stride(0),
        t.stride(0),
        r,
        mode,
        num_stages=1,
        enable_fp_fusion=False,
    )


@triton.jit
def gp_span95(A, B, W, GA, GB, DS, X, N, R: tl.constexpr):
    ind = tl.arange(0, 128 * R)
    grp = tl.where(ind < 95 * R, ind // 95, 0)
    for k in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = k * R + tl.arange(0, R)
        p = k * (R * 95) + ind
        ok = (p < N * 95) & (ind < R * 95)
        a = tl.load(A + p, ok, other=0.0)
        b = tl.load(B + p, ok, other=0.0)
        w = tl.gather(tl.load(W + i, i < N, other=0.0), grp, axis=0)
        ga = tl.load(GA + p, ok, other=0.0)
        gb = tl.load(GB + p, ok, other=0.0)
        ds = tl.gather(tl.load(DS + i, i < N, other=0.0), grp, axis=0)
        tl.store(X + p, ds * (a * b) + w * (ga * a + gb * b), ok)


def span(a, b, w, ga, gb, ds, x, cores, r):
    assert all(u.is_contiguous() for u in (a, b, w, ga, gb, ds, x))
    gp_span95[(cores,)](a, b, w, ga, gb, ds, x, a.shape[0], r, num_stages=1, enable_fp_fusion=False)


def compare(mode, actual, expected, count):
    with torch.no_grad(), torch._C.DisableTorchFunction():
        err = 0.0
        mx = 0.0
        for a, b in zip(actual, expected):
            assert a.shape == b.shape and a.dtype == b.dtype
            d = (a - b).abs()
            e = float((d.norm() / b.norm().clamp_min(1.0e-25)).cpu())
            m = float(d.max().cpu())
            import math

            assert math.isfinite(m) and e < 3.0e-6, (mode, m, e)
            mx = max(m, mx)
            err = max(e, err)
        count["ang_elements_" + str(mode)] = sum(x.numel() for x in actual)
        count["ang_l2_" + str(mode)] = err
        count["ang_max_" + str(mode)] = mx


sizes = (32, -32, 16)
