from xf2_plane import same as xf2_same_ids

"""FlagGems private backend for gate gradients, force products and grouped outer products."""
import torch
import triton
import triton.language as tl
from pool_gems import cores, torch_device_fn


@triton.jit
def gc_gate(
    X,
    S,
    T,
    U,
    G,
    D,
    O,
    N,
    W: tl.constexpr,
    SU,
    SG,
    CG,
    SD,
    CD,
    R: tl.constexpr,
    M: tl.constexpr,
    MODE: tl.constexpr,
    FINISH: tl.constexpr,
):
    for i in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        r = (i * R + tl.arange(0, R))[:, None]
        j = tl.arange(0, M)[None, :]
        ok = (r < N) & (j < W)
        off = r * (2 * W) + j
        zoff = r * W + j
        a = tl.load(X + off, ok, other=0.0)
        b = tl.load(X + off + W, ok, other=0.0)
        if MODE == 2:
            s = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
        else:
            s = tl.load(S + zoff, ok, other=0.0)
        if MODE > 0:
            t = a * s
        else:
            t = tl.load(T + zoff, ok, other=0.0)
        q = tl.load(G + r * SG + j * CG, ok, other=0.0)
        p = tl.load(G + r * SG + (j + W) * CG, ok, other=0.0)
        sig = (1.0 - s) * s
        dk = q * sig
        dz = q * s + dk * a
        if FINISH:
            u = tl.load(U + r * SU + j, ok, other=0.0)
            dy = tl.load(D + r * SD + j * CD, ok, other=0.0)
            z = u * b
            ds = q * z + (q * (z * a)) * (1.0 - 2.0 * s)
            v = p * u + dy * b
            da = dk * z + (v * s + (ds + v * a) * sig)
            db = dz * u + dy * t
            tl.store(O + off, da, ok)
            tl.store(O + off + W, db, ok)
        else:
            tl.store(O + zoff, p * t + dz * b, ok)


def gate_vjp(x, s, t, u, g, dy, mode):
    n, w = s.shape
    finish = dy is not None
    assert x.shape == g.shape == (n, 2 * w) and u.shape == t.shape == s.shape and u.stride(1) == 1
    d = dy if finish else s
    assert (
        x.is_contiguous()
        and (mode == 2 or (s.is_contiguous() and t.is_contiguous()))
        and d.shape == s.shape
    )
    assert 0 < w <= 1024 and 0 < n and (n + 32) * 2 * w < 2**31
    assert all(
        a.dtype == torch.float32
        and a.device == x.device
        and sum((z - 1) * k for z, k in zip(a.shape, a.stride())) < 2**31 - 1
        for a in (x, s, t, u, g, d)
    )
    m = triton.next_power_of_2(w)
    r = min(16, 2048 // m)
    out = x.new_empty(x.shape if finish else s.shape)
    with torch_device_fn.device(x.device):
        gc_gate[(min(cores, triton.cdiv(n, r)),)](
            x,
            x if mode == 2 else s,
            x if mode == 2 else t,
            u,
            g,
            d if finish else x,
            out,
            n,
            w,
            u.stride(0),
            *g.stride(),
            *d.stride(),
            r,
            m,
            mode,
            finish,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def gc_join(
    B,
    G,
    V,
    O,
    A,
    T,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    BS,
    GS,
    VS,
    R: tl.constexpr,
    M: tl.constexpr,
    J: tl.constexpr,
    REV: tl.constexpr,
):
    for i in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        r = (i * R + tl.arange(0, R))[:, None]
        j = tl.arange(0, M)[None, :]
        k = tl.arange(0, J)[None, :]
        ok = (r < N) & (j < H)
        vk = (r < N) & (k < K)
        b = tl.load(B + r * BS + j, ok, other=0.0)
        g = tl.load(G + r * GS + j, ok, other=0.0)
        if REV:
            dy = tl.load(V + r * VS + j, ok, other=0.0)
            dv = tl.load(V + r * VS + H + k, vk, other=0.0)
            tl.store(O + r * H + j, dy * g, ok)
            tl.store(A + r * H + j, dy * b, ok)
            tl.store(T + r * K + k, dv, vk)
        else:
            v = tl.load(V + r * VS + k, vk, other=0.0)
            tl.store(O + r * (H + K) + j, b * g, ok)
            tl.store(O + r * (H + K) + H + k, v, vk)


def row_join(b, gain, v, rev=False):
    n, h = b.shape
    k = v.size(1) - (h if rev else 0)
    assert 0 < h <= 1024 and 0 < k <= 256 and v.size(0) == n and b.shape == gain.shape
    b, gain, v = [t.contiguous() if t.stride(1) != 1 else t for t in (b, gain, v)]
    assert all(
        t.device == b.device and t.dtype == torch.float32 and (n + 64) * t.stride(0) + 2048 < 2**31
        for t in (b, gain, v)
    )
    assert (n + 64) * (h + k) < 2**31
    m, j = triton.next_power_of_2(h), triton.next_power_of_2(k)
    r = min(32, 4096 // max(m, j))
    o = b.new_empty((n, h if rev else h + k))
    a, t = (torch.empty_like(o), b.new_empty((n, k))) if rev else (o, o)
    with torch_device_fn.device(b.device):
        gc_join[(min(cores, triton.cdiv(n, r)),)](
            b,
            gain,
            v,
            o,
            a,
            t,
            n,
            h,
            k,
            b.stride(0),
            gain.stride(0),
            v.stride(0),
            r,
            m,
            j,
            rev,
            num_stages=1,
        )
    return (o, a, t) if rev else o


@triton.jit
def gc_link(
    X,
    Y,
    Q,
    W,
    D,
    A,
    B,
    S,
    N,
    H: tl.constexpr,
    SX,
    SY,
    R: tl.constexpr,
    M: tl.constexpr,
    XT: tl.constexpr,
    YT: tl.constexpr,
    REV: tl.constexpr,
):
    for i in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        r = i * R + tl.arange(0, R)
        j = tl.arange(0, M)
        off = r[:, None] * H + j[None, :]
        ok = (r[:, None] < N) & (j[None, :] < H)
        other = (j[:, None] < H) & (r[None, :] < N)
        if XT:
            x = tl.trans(tl.load(X + j[:, None] * SX + r[None, :], other, other=0.0))
        else:
            x = tl.load(X + r[:, None] * SX + j[None, :], ok, other=0.0)
        if YT:
            y = tl.trans(tl.load(Y + j[:, None] * SY + r[None, :], other, other=0.0))
        else:
            y = tl.load(Y + r[:, None] * SY + j[None, :], ok, other=0.0)
        q = tl.load(Q + off, ok, other=0.0)
        w = tl.load(W + r, r < N, other=0.0)
        if REV:
            d = tl.load(D + r, r < N, other=0.0)
            a = y * w[:, None] + d[:, None] * q
            b = x * d[:, None]
            s = tl.sum(x * y, 1)
        else:
            a = x + y
            b = a * w[:, None]
            s = tl.sum(a * q, 1)
        tl.store(A + off, a, ok)
        tl.store(B + off, b, ok)
        tl.store(S + r, s, r < N)


def pair(x, y, q, w, ds=None):
    n, h = q.shape
    assert (
        0 < h <= 1024
        and 0 < n
        and (n + 32) * h < 2**31
        and x.shape == y.shape == q.shape
        and w.shape == (n, 1)
    )
    d = w if ds is None else ds
    assert d.shape == w.shape and q.is_contiguous()
    assert all(t.device == q.device and t.dtype == torch.float32 for t in (x, y, q, w, d))

    def fmt(t):
        if t.stride(1) == 1:
            return t, t.stride(0), False
        if t.stride(0) == 1:
            return t, t.stride(1), True
        return t.contiguous(), h, False

    x, sx, xt = fmt(x)
    y, sy, yt = fmt(y)
    assert all(sum((z - 1) * k for z, k in zip(t.shape, t.stride())) < 2**31 - 1 for t in (x, y))
    m = triton.next_power_of_2(h)
    r = min(32, 4096 // m)
    a, b, s = torch.empty_like(q), torch.empty_like(q), q.new_empty((n, 1))
    with torch_device_fn.device(q.device):
        gc_link[(min(cores, triton.cdiv(n, r)),)](
            x,
            y,
            q,
            w.contiguous(),
            d.contiguous(),
            a,
            b,
            s,
            n,
            h,
            sx,
            sy,
            r,
            m,
            xt,
            yt,
            ds is not None,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return a, b, s


@triton.jit
def gc_atomic(
    U, B, C, V, I, Y, N, H: tl.constexpr, K: tl.constexpr, M: tl.constexpr, J: tl.constexpr
):
    h = tl.arange(0, M)
    j = tl.arange(0, J)
    for row in range(tl.program_id(0), N, tl.num_programs(0)):
        dest = tl.load(I + row).to(tl.int32)
        b = tl.load(B + row * H + h, h < H, other=0.0)
        c = tl.load(C + row * H + h, h < H, other=0.0)
        u = tl.load(U + row * K + j, j < K, other=0.0)
        v = tl.load(V + row * K + j, j < K, other=0.0)
        z = u[:, None] * b[None, :] + v[:, None] * c[None, :]
        off = (dest * K + j[:, None]) * H + h[None, :]
        tl.atomic_add(Y + off, z, mask=(j[:, None] < K) & (h[None, :] < H), sem="relaxed")


@triton.jit
def gc_group(
    U,
    B,
    C,
    V,
    I,
    Y,
    ORDER,
    P,
    TILES,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    J: tl.constexpr,
    R: tl.constexpr,
):
    h = tl.arange(0, M)
    j = tl.arange(0, J)
    for t in range(tl.program_id(0), TILES, tl.num_programs(0)):
        start = tl.load(P + t)
        end = tl.load(P + t + 1)
        dest = tl.load(I + tl.load(ORDER + start)).to(tl.int32)
        r = start + tl.arange(0, R)
        ix = tl.load(ORDER + r, r < end, other=0)
        wide = ix[:, None] * H + h[None, :]
        small = ix[:, None] * K + j[None, :]
        ok = (r[:, None] < end) & (h[None, :] < H)
        sk = (r[:, None] < end) & (j[None, :] < K)
        b = tl.load(B + wide, ok, other=0.0)
        c = tl.load(C + wide, ok, other=0.0)
        u = tl.load(U + small, sk, other=0.0)
        v = tl.load(V + small, sk, other=0.0)
        z = tl.sum(u[:, :, None] * b[:, None, :] + v[:, :, None] * c[:, None, :], 0)
        off = (dest * K + j[:, None]) * H + h[None, :]
        tl.atomic_add(Y + off, z, mask=(j[:, None] < K) & (h[None, :] < H), sem="relaxed")


plans = {}


def gradient_plan(ids, groups, block):
    import numpy as np
    from edge_rules import counts

    key = (ids.device, groups, block)
    prior = plans.get(key)
    if prior is not None and xf2_same_ids(ids, prior[0]):
        counts["grad_reuse"] += 1
        return prior
    i = ids.contiguous().clone()
    a = i.cpu().numpy()
    assert a.min() >= 0 and a.max() < groups
    order = ptr = None
    if block > 1:
        perm = np.argsort(a, kind="stable")
        z = a[perm]
        changes = np.r_[True, z[1:] != z[:-1]]
        pos = np.arange(len(a))
        starts = (pos - np.maximum.accumulate(pos * changes)) % block == 0
        order, ptr = [
            torch.from_numpy(v.astype(np.int32)).to(ids.device)
            for v in (perm, np.r_[pos[starts], len(a)])
        ]
        counts["grad_tiles"] = len(ptr) - 1
    counts["grad_build"] += 1
    plans[key] = (i, order, ptr)
    return plans[key]


def grouped_outer(u, b, c, v, ids, groups, mode):
    n, k = u.shape
    h = c.shape[1]
    assert (
        u.shape == v.shape
        and b.shape == c.shape == (n, h)
        and ids.shape == (n,)
        and ids.dtype == torch.long
    )
    assert (
        min(n, h, k, groups) > 0
        and (max(n, groups) + 32) * h * k < 2**31
        and ids.device == u.device
    )
    assert all(t.device == u.device and t.dtype == torch.float32 for t in (u, b, c, v))
    m, j = triton.next_power_of_2(h), triton.next_power_of_2(k)
    block = min(mode, 8192 // (m * j))
    assert block and m <= 512 and j <= 8
    i, order, ptr = gradient_plan(ids, groups, block)
    out = u.new_zeros((groups, k * h))
    us, bs, cs, vs = [t.contiguous() for t in (u, b, c, v)]
    with torch_device_fn.device(u.device):
        if block == 1:
            gc_atomic[(min(cores, n),)](
                us, bs, cs, vs, i, out, n, h, k, m, j, num_stages=1, enable_fp_fusion=False
            )
        else:
            gc_group[(min(cores, len(ptr) - 1),)](
                us,
                bs,
                cs,
                vs,
                i,
                out,
                order,
                ptr,
                len(ptr) - 1,
                h,
                k,
                m,
                j,
                block,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return out


@triton.jit
def gc_compact(X, U, O, N, W: tl.constexpr, R: tl.constexpr, M: tl.constexpr, CHAIN: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        r = (i * R + tl.arange(0, R))[:, None]
        j = tl.arange(0, M)[None, :]
        ok = (r < N) & (j < W)
        off = r * 2 * W + j
        a = tl.load(X + off, ok, other=0.0)
        b = tl.load(X + off + W, ok, other=0.0)
        s = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
        t = a * s
        if CHAIN:
            u = tl.load(U + r * W + j, ok, other=0.0)
            z = u * b
            tl.store(O + off, z * s + ((z * a) * (1.0 - s)) * s, ok)
            tl.store(O + off + W, u * t, ok)
        else:
            tl.store(O + r * W + j, t * b, ok)


def compact(x, u=None, outbuf=None):
    n, t = x.shape
    w = t // 2
    assert t == 2 * w and x.is_contiguous() and x.dtype == torch.float32
    assert 0 < w <= 1024 and 0 < n and (n + 32) * t < 2**31
    if u is not None:
        assert (
            u.is_contiguous() and u.shape == (n, w) and u.dtype == x.dtype and u.device == x.device
        )
    out = x.new_empty((n, t if u is not None else w)) if outbuf is None else outbuf
    assert (
        out.is_contiguous()
        and out.shape == (n, t if u is not None else w)
        and out.dtype == x.dtype
        and out.device == x.device
    )
    m = triton.next_power_of_2(w)
    r = min(16, 4096 // m)
    with torch_device_fn.device(x.device):
        if w == 344:
            from gateptr import gc_exact

            r = 10
            gc_exact[(min(cores, triton.cdiv(n, r)),)](
                x,
                x if u is None else u,
                out,
                n,
                w,
                r,
                m,
                u is not None,
                num_stages=1,
                enable_fp_fusion=False,
            )
        else:
            gc_compact[(min(cores, triton.cdiv(n, r)),)](
                x,
                x if u is None else u,
                out,
                n,
                w,
                r,
                m,
                u is not None,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return out
