from xf2_plane import same as xf2_same_ids

"""Private FlagGems backend for force products and the matching pool VJP."""
import torch
import triton
import triton.language as tl
from pool_gems import cores, torch_device_fn
from edge_rules import counts

opts = dict(num_stages=1, enable_fp_fusion=False)


@triton.jit
def gp_gate(
    X,
    U,
    G,
    D,
    O,
    N,
    H: tl.constexpr,
    SU,
    SG,
    CG,
    SD,
    CD,
    R: tl.constexpr,
    M: tl.constexpr,
    FINAL: tl.constexpr,
    SIMPLE: tl.constexpr,
):
    for k in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = k * R + tl.arange(0, R)[:, None]
        j = tl.arange(0, M)[None, :]
        mask = (i < N) & (j < H)
        off = i * (2 * H) + j
        a = tl.load(X + off, mask, other=0.0)
        b = tl.load(X + off + H, mask, other=0.0)
        q = tl.load(G + i * SG + j * CG, mask, other=0.0)
        p = tl.load(G + i * SG + (j + H) * CG, mask, other=0.0)
        s = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
        t = a * s
        ds = (1.0 - s) * s
        fp = s + a * ds
        if SIMPLE:
            z = q * fp
        else:
            z = q * s + q * ds * a
        if FINAL:
            u = tl.load(U + i * SU + j, mask, other=0.0)
            d = tl.load(D + i * SD + j * CD, mask, other=0.0)
            if SIMPLE:
                fpp = ds * (2.0 + a * (1.0 - 2.0 * s))
                da = (p * u + d * b) * fp + (q * (u * b)) * fpp
            else:
                tmp = u * b
                f = q * tmp + q * (tmp * a) * (1.0 - 2.0 * s)
                v = p * u + d * b
                da = (q * ds) * tmp + (v * s + (f + v * a) * ds)
            tl.store(O + off, da, mask)
            tl.store(O + off + H, z * u + d * t, mask)
        else:
            tl.store(O + i * H + j, p * t + z * b, mask)


def gate(x, s, t, u, g, dy, mode, budget, simple, outbuf=None):
    n, h = u.shape
    d = u if dy is None else dy
    assert mode == 2 and x.shape == g.shape == (n, 2 * h) and d.shape == (n, h)
    assert x.is_contiguous() and u.stride(1) == 1 and 0 < h <= 1024 and 0 < n
    assert all(
        z.device == x.device
        and z.dtype == torch.float32
        and sum(a * b for a, b in zip(z.shape, z.stride())) < 2**31
        for z in (u, x, g, d)
    )
    m = triton.next_power_of_2(h)
    r = min(32, budget // m)
    wider = min(32, 4096 // m, r * 2)
    if (
        dy is None
        and wider > r
        and n >= wider * cores
        and h % 8 == 0
        and x.stride(1) == 1
        and u.stride(1) == 1
    ):
        r = wider
        counts["gate_wider"] += 1
    if outbuf is None:
        out = x.new_empty(x.shape if dy is not None else u.shape)
    else:
        assert dy is not None and outbuf.shape == x.shape and outbuf.is_contiguous()
        assert outbuf.device == x.device and outbuf.dtype == x.dtype
        out = outbuf
    with torch_device_fn.device(x.device):
        if (
            h == 344
            and g.stride(1) == d.stride(1) == 1
            and min(u.stride(0), g.stride(0), d.stride(0)) > 0
        ):
            from gateptr import gp_exact_gate

            r = 6 if dy is not None else 10
            gp_exact_gate[(min(cores, triton.cdiv(n, r)),)](
                x,
                u,
                g,
                d,
                out,
                n,
                h,
                u.stride(0),
                *g.stride(),
                *d.stride(),
                r,
                m,
                dy is not None,
                simple,
                **opts,
            )
            counts["pointer_gate"] += 1
        else:
            gp_gate[(min(cores, triton.cdiv(n, r)),)](
                x,
                u,
                g,
                d,
                out,
                n,
                h,
                u.stride(0),
                *g.stride(),
                *d.stride(),
                r,
                m,
                dy is not None,
                simple,
                **opts,
            )
    counts["gp_gate"] += 1
    return out


@triton.jit
def gp_chain(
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
    P,
    N,
    H: tl.constexpr,
    ST: tl.constexpr,
    R: tl.constexpr,
    M: tl.constexpr,
    REV: tl.constexpr,
    PAIR: tl.constexpr,
):
    for k in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = k * R + tl.arange(0, R)
        j = tl.arange(0, M)
        mask = (i[:, None] < N) & (j[None, :] < H)
        off = i[:, None] * H + j[None, :]
        a = tl.load(A + off, mask, other=0.0)
        b = tl.load(B + off, mask, other=0.0)
        w = tl.load(W + i, i < N, other=0.0)
        if REV:
            ga = tl.load(GA + off, mask, other=0.0)
            gb = tl.load(GB + off, mask, other=0.0)
            ds = tl.load(DS + i, i < N, other=0.0)
            z = ga * a + gb * b
            tl.store(X + off, ds[:, None] * (a * b) + w[:, None] * z, mask)
            if not PAIR:
                t = tl.load(T + i[:, None] * ST + j[None, :], mask, other=0.0)
                v = t * w[:, None]
                q = t * ds[:, None]
                tl.store(Y + off, q * b + v * ga, mask)
                tl.store(Z + off, q * a + v * gb, mask)
                tl.store(P + i, tl.sum(z * t, 1), i < N)
        else:
            t = tl.load(T + i[:, None] * ST + j[None, :], mask, other=0.0)
            v = t * w[:, None]
            tl.store(X + off, v * a, mask)
            tl.store(Y + off, v * b, mask)
            tl.store(Z + i, tl.sum(t * (a * b), 1), i < N)


def check(a, b, w, budget):
    n, h = a.shape
    assert n > 0 and 0 < h <= 512 and b.shape == a.shape and w.shape == (n, 1)
    assert all(
        v.is_contiguous() and v.dtype == torch.float32 and v.device == a.device for v in (a, b, w)
    )
    assert (n + 64) * (h + 1024) < 2**31
    m = triton.next_power_of_2(h)
    r = min(32, budget // m)
    return n, h, m, r, (min(cores, triton.cdiv(n, r)),)


def chain(t, a, b, w, budget, grads=None, pair=False):
    n, h, m, r, grid = check(a, b, w, budget)
    assert t.shape == a.shape and t.dtype == a.dtype and t.device == a.device
    if t.stride(1) != 1:
        t = t.contiguous()
    assert t.stride(0) * n < 2**31
    rev = grads is not None
    ga, gb, ds = (v.contiguous() for v in grads) if rev else (a, b, w)
    assert ga.shape == gb.shape == a.shape and ds.shape == w.shape
    x = torch.empty_like(a)
    y, z, p = (
        (a, b, w)
        if pair and rev
        else (torch.empty_like(b), torch.empty_like(a if rev else w), torch.empty_like(w))
    )
    with torch_device_fn.device(a.device):
        import angle95 as ang

        mode = int(rev)
        size = ang.sizes[mode]
        if size and n == 1108994 and h == 95 and (not rev or pair) and x.is_contiguous():
            if size < 0:
                assert rev and pair
                ang.span(a, b, w, ga, gb, ds, x, cores, -size)
            else:
                ang.fast(mode, t, t, a, b, w, ga, gb, ds, x, y, z, cores, size)
            if not counts["ang95_" + str(mode)]:
                tx = torch.empty_like(x)
                ty, tz = (y, z) if rev else (torch.empty_like(y), torch.empty_like(z))
                gp_chain[grid](
                    t,
                    a,
                    b,
                    w,
                    ga,
                    gb,
                    ds,
                    tx,
                    ty,
                    tz,
                    p,
                    n,
                    h,
                    t.stride(0),
                    r,
                    m,
                    rev,
                    pair,
                    **opts,
                )
                ang.compare(
                    mode, (x,) if rev else (x, y, z), (tx,) if rev else (tx, ty, tz), counts
                )
            counts["ang95_" + str(mode)] += 1
        else:
            gp_chain[grid](
                t, a, b, w, ga, gb, ds, x, y, z, p, n, h, t.stride(0), r, m, rev, pair, **opts
            )
    counts["gp_reverse" if rev else "gp_force"] += 1
    if not rev:
        return x, y, z
    return (x, None, None, None, t, ga, gb, ds) if pair else (x, y, z, p)


@triton.jit
def gp_grad(
    D,
    I,
    T,
    A,
    B,
    W,
    GA,
    GB,
    DS,
    U,
    V,
    E,
    X,
    Y,
    Z,
    N,
    H: tl.constexpr,
    L: tl.constexpr,
    ST: tl.constexpr,
    R: tl.constexpr,
    M: tl.constexpr,
    SPAN: tl.constexpr,
):
    for k in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = k * R + tl.arange(0, R)
        j = tl.arange(0, M)
        idx = tl.load(I + i, i < N, other=0).to(tl.int32)
        head = idx * (2 + H + L)
        tl.store(U + i, tl.load(D + head, i < N, other=0.0), i < N)
        tl.store(V + i, tl.load(D + head + 1, i < N, other=0.0), i < N)
        live = (i[:, None] < N) & (j[None, :] < H)
        e = tl.load(D + head[:, None] + 2 + j[None, :], live, other=0.0)
        tl.store(E + i[:, None] * H + j[None, :], e, live)
        mask = (i[:, None] < N) & (j[None, :] < L)
        off = i[:, None] * L + j[None, :]
        a = tl.load(A + off, mask, other=0.0)
        b = tl.load(B + off, mask, other=0.0)
        w = tl.load(W + i, i < N, other=0.0)
        d = tl.load(D + head[:, None] + 2 + H + j[None, :], mask, other=0.0)
        if SPAN:
            t = tl.load(T + head[:, None] + 2 + H + j[None, :], mask, other=0.0)
        else:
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
    n, l, _, _, _ = check(a, b, w, budget)
    h = d.size(1) - l - 2
    assert 0 < h <= 512 and d.numel() < 2**31 and i.shape == (n,) and i.dtype == torch.long
    span = t.shape == d.shape
    assert (
        (span or t.shape == a.shape)
        and a.shape == b.shape == ga.shape == gb.shape
        and ds.shape == (n, 1)
    )
    assert all(v.device == d.device and v.dtype == torch.float32 for v in (a, d, ga, gb, t, ds))
    if t.stride(1) != 1 or span:
        t = t.contiguous()
    assert t.stride(0) * len(t) < 2**31
    m = triton.next_power_of_2(max(l, h))
    r = min(32, budget // m)
    outs = [a.new_empty((n, u)) for u in (1, 1, h, l, l, 1)]
    with torch_device_fn.device(a.device):
        gp_grad[(min(cores, triton.cdiv(n, r)),)](
            d.contiguous(),
            i.contiguous(),
            t,
            a,
            b,
            w,
            ga.contiguous(),
            gb.contiguous(),
            ds.contiguous(),
            *outs,
            n,
            h,
            l,
            t.stride(0),
            r,
            m,
            span,
            **opts,
        )
    counts["gp_grad"] += 1
    return tuple(outs)


@triton.jit
def gp_segment(
    O, I, U, V, X, C, B, W, P, S, H: tl.constexpr, L: tl.constexpr, R: tl.constexpr, M: tl.constexpr
):
    j = tl.arange(0, M)
    for ri in range(tl.program_id(0), S, tl.num_programs(0)):
        start = tl.load(P + ri)
        end = tl.load(P + ri + 1)
        dest = tl.load(I + start).to(tl.int32) * (2 + H + L)
        r = start + tl.arange(0, R)
        live = r < end
        w = tl.load(W + r, live, other=0.0)
        u = tl.load(U + r, live, other=0.0)
        v = tl.load(V + r, live, other=0.0)
        x = tl.load(X + r[:, None] * H + j[None, :], live[:, None] & (j[None, :] < H), other=0.0)
        c = tl.load(C + r[:, None] * L + j[None, :], live[:, None] & (j[None, :] < L), other=0.0)
        coeff = tl.load(
            B + r[:, None] * L + j[None, :], live[:, None] & (j[None, :] < L), other=0.0
        )
        a = tl.sum(x, 0)
        b = tl.sum((c * coeff) * w[:, None], 0)
        head = tl.where(j == 0, tl.sum(u, 0), tl.sum(v, 0))
        tl.atomic_add(O + dest + j, head, mask=j < 2, sem="relaxed")
        tl.atomic_add(O + dest + 2 + j, a, mask=j < H, sem="relaxed")
        tl.atomic_add(O + dest + 2 + H + j, b, mask=j < L, sem="relaxed")


_cache = {}


def segment(base, i, u, v, x, c, b, w):
    import numpy as np

    n, h = x.shape
    l = c.size(1)
    m = triton.next_power_of_2(max(h, l, 2))
    check(c, b, w, 2048)
    assert (
        h > 0
        and m <= 512
        and x.shape == (len(c), h)
        and base.size(1) == h + 2 + l
        and base.numel() < 2**31
    )
    assert (
        i.device == x.device
        and i.dtype == torch.long
        and i.shape == (n,)
        and u.shape == v.shape == (n, 1)
    )
    assert all(
        t.dtype == torch.float32 and t.is_contiguous() and t.device == c.device
        for t in (x, u, v, base)
    )
    key = (i.device, i.dtype, len(base), m)
    prev = _cache.get(key)
    if prev is None or not xf2_same_ids(i, prev[0]):
        ids = i.contiguous().clone()
        a = ids.detach().cpu().numpy()
        if a.min() < 0 or a.max() >= len(base):
            raise IndexError("invalid atom index")
        marks = np.r_[True, a[1:] != a[:-1]]
        pos = np.arange(n)
        limit = min(32, 4096 // m)
        starts = np.flatnonzero((pos - np.maximum.accumulate(pos * marks)) % limit == 0)
        ptr = np.r_[starts, n].astype(np.int32)
        block = triton.next_power_of_2(max(2, int(np.diff(ptr).max())))
        prev = (ids, torch.from_numpy(ptr).to(i.device), block)
        _cache[key] = prev
    ids, p, r = prev
    out = base.clone()
    with torch_device_fn.device(x.device):
        gp_segment[(min(cores, len(p) - 1),)](
            out,
            ids,
            u,
            v,
            x,
            c,
            b,
            w,
            p,
            len(p) - 1,
            h,
            l,
            r,
            m,
            num_stages=1,
            enable_fp_fusion=False,
        )
    counts["gp_segment"] += 1
    return out
