"""Ascend FlagGems kernels. Prefer contiguous loads and vector atomics."""

import torch
import triton
import triton.language as tl
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config

cores = get_codegen_config().max_grid_size[0]


@triton.jit
def pool_accumulate(
    O, I, U, V, X, C, W, N, H: tl.constexpr, L: tl.constexpr, T: tl.constexpr, SPLIT: tl.constexpr
):
    pid = tl.program_id(0)
    workers = tl.num_programs(0) - 1
    if pid > 0:
        j = tl.arange(0, T)
        span = tl.cdiv(N, workers)
        start = (pid - 1) * span
        for row in range(start, tl.minimum(start + span, N)):
            dest = tl.load(I + row).to(tl.int32) * (2 + H + L)
            w = tl.load(W + row)
            u = tl.load(U + row)
            v = tl.load(V + row)
            head = tl.where(j == 0, u, v)
            if SPLIT:
                x = tl.load(X + row * H + j, j < H, other=0.0)
                c = tl.load(C + row * L + j, j < L, other=0.0)
                tl.atomic_add(O + dest + j, head, mask=j < 2, sem="relaxed")
                tl.atomic_add(O + dest + 2 + j, x, mask=j < H, sem="relaxed")
                tl.atomic_add(O + dest + 2 + H + j, c * w, mask=j < L, sem="relaxed")
            else:
                x = tl.load(X + row * H + j - 2, (j >= 2) & (j < 2 + H), other=0.0)
                c = tl.load(C + row * L + j - (H + 2), (j >= 2 + H) & (j < 2 + H + L), other=0.0)
                block = tl.where(j < 2, head, tl.where(j < 2 + H, x, c * w))
                tl.atomic_add(O + dest + j, block, mask=j < 2 + H + L, sem="relaxed")


def pool(base, i, u, v, x, c, w, split):
    n, h = x.shape
    l = c.size(1)
    assert (
        n > 0
        and h > 0
        and l > 0
        and h + l + 2 <= 2048
        and c.shape == (n, l)
        and base.shape[1] == 2 + h + l
    )
    assert (
        u.shape == v.shape == w.shape == (n, 1)
        and i.shape == (n,)
        and i.dtype in (torch.int32, torch.int64)
    )
    assert all(
        q.is_contiguous() and q.dtype == torch.float32 and q.device == x.device
        for q in (base, u, v, x, c, w)
    )
    assert i.device == x.device and max(n + 1, 1 + len(base)) * (h + l + 2) < 2**31
    if not split:
        return segment(base, i, u, v, x, c, w)
    lo, hi = torch.aminmax(i)
    if lo.item() < 0 or hi.item() >= len(base):
        raise IndexError("invalid atom index")
    out = base.clone()
    t = triton.next_power_of_2(max(h, l, 2) if split else h + l + 2)
    with torch_device_fn.device(x.device):
        pool_accumulate[(min(cores, n + 1),)](
            out, i.contiguous(), u, v, x, c, w, n, h, l, t, split, num_stages=1
        )
    return out


@triton.jit
def pool_basis(D, O, N, B: tl.constexpr):
    for t in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        a = t * B + tl.arange(0, B)
        x = tl.load(D + a, a < N, other=0.0)
        y = tl.load(D + N + a, a < N, other=0.0)
        z = tl.load(D + 2 * N + a, a < N, other=0.0)
        tl.store(O + a, (x * 1.7320508075688772) * y, a < N)
        tl.store(O + N + a, (y * 1.7320508075688772) * z, a < N)
        tl.store(O + 2 * N + a, ((z * 3.0) * z - ((x * x + y * y) + z * z)) * 0.5, a < N)
        tl.store(O + 3 * N + a, (x * 1.7320508075688772) * z, a < N)
        tl.store(O + 4 * N + a, (x * x - y * y) * 0.8660254037844386, a < N)


def xyz(d):
    n = len(d)
    assert d.shape == (n, 3) and 0 < n and d.dtype == torch.float32 and (n + 2048) * 5 < 2**31
    dt = d.T.contiguous()
    o = d.new_empty((5, n))
    with torch_device_fn.device(d.device):
        pool_basis[(min(cores, triton.cdiv(n, 1024)),)](
            dt, o, n, 1024, num_stages=1, enable_fp_fusion=False
        )
    return dt[0].clone(), dt[1].clone(), dt[2].clone(), o.T.contiguous()


@triton.jit
def pool_dot(
    X,
    V,
    Y,
    G,
    A,
    W,
    Q,
    E,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    JOINT: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        r = t * R + tl.arange(0, R)
        h = tl.arange(0, M)
        off = r[:, None] * H + h[None, :]
        mask = (r[:, None] < N) & (h[None, :] < H)
        s = tl.full((R, M), 0.0, tl.float32)
        for k in tl.static_range(K):
            x = tl.load(X + (r[:, None] * K + k) * H + h[None, :], mask, other=0.0)
            v = tl.load(V + r * K + k, r < N, other=0.0)
            s = s + x * v[:, None]
        if JOINT:
            y = tl.load(Y + off, mask, other=0.0)
            g = tl.load(G + off, mask, other=0.0)
            a = tl.load(A + off, mask, other=0.0)
            w = tl.load(W + r, r < N, other=0.0)
            s = (y * g + a) + s
            tl.store(E + off, s * w[:, None], mask)
        tl.store(Q + off, s, mask)


def dot(x, v, inputs=(), budget=1024):
    n, h, k = x.shape
    assert v.shape == (n, k) and 0 < h <= 512 and 0 < k <= 8 and 0 < n and (n + 32) * h * k < 2**31
    assert x.transpose(1, 2).is_contiguous()
    assert all(o.dtype == torch.float32 and o.device == x.device for o in (x, v, *inputs))
    m = triton.next_power_of_2(h)
    r = min(32, budget // m)
    q = x.new_empty((n, h))
    if inputs:
        y, g, a, w = inputs
        assert y.shape == g.shape == a.shape == q.shape and w.shape == (n, 1)
        assert all(o.is_contiguous() for o in inputs)
        e = torch.empty_like(q)
    else:
        y = g = a = w = e = q
    with torch_device_fn.device(x.device):
        pool_dot[(min(cores, triton.cdiv(n, r)),)](
            x.transpose(1, 2),
            v.contiguous(),
            y,
            g,
            a,
            w,
            q,
            e,
            n,
            h,
            k,
            m,
            r,
            bool(inputs),
            num_stages=1,
            enable_fp_fusion=False,
        )
    return q, e


@triton.jit
def pool_segment(
    O, I, U, V, X, C, W, P, S, H: tl.constexpr, L: tl.constexpr, R: tl.constexpr, M: tl.constexpr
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
        a = tl.sum(x, 0)
        b = tl.sum(c * w[:, None], 0)
        head = tl.where(j == 0, tl.sum(u, 0), tl.sum(v, 0))
        tl.atomic_add(O + dest + j, head, mask=j < 2, sem="relaxed")
        tl.atomic_add(O + dest + 2 + j, a, mask=j < H, sem="relaxed")
        tl.atomic_add(O + dest + 2 + H + j, b, mask=j < L, sem="relaxed")


_cache = {}


def segment(base, i, u, v, x, c, w):
    import numpy as np

    n, h = x.shape
    l = c.size(1)
    m = triton.next_power_of_2(max(h, l, 2))
    if m > 512:
        return pool(base, i, u, v, x, c, w, True)
    key = (i.device, i.dtype, len(base), m)
    prev = _cache.get(key)
    if prev is None or not torch.equal(i, prev[0]):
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
        pool_segment[(min(cores, len(p) - 1),)](
            out, ids, u, v, x, c, w, p, len(p) - 1, h, l, r, m, num_stages=1, enable_fp_fusion=False
        )
    return out


@triton.jit
def pool_adjoint(
    U,
    B,
    C,
    V,
    O,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    J: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    CT: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(N, R) * tl.cdiv(H, M), tl.num_programs(0)):
        r = t // tl.cdiv(H, M) * R + tl.arange(0, R)
        h = t % tl.cdiv(H, M) * M + tl.arange(0, M)
        j = tl.arange(0, J)
        hh = (h[:, None] < H) & (r[None, :] < N)
        if BT:
            b = tl.trans(tl.load(B + h[:, None] * N + r[None, :], hh, other=0.0))
        else:
            b = tl.load(
                B + r[:, None] * H + h[None, :], (r[:, None] < N) & (h[None, :] < H), other=0.0
            )
        if CT:
            c = tl.trans(tl.load(C + h[:, None] * N + r[None, :], hh, other=0.0))
        else:
            c = tl.load(
                C + r[:, None] * H + h[None, :], (r[:, None] < N) & (h[None, :] < H), other=0.0
            )
        ok = (r[:, None] < N) & (j[None, :] < K)
        u = tl.load(U + r[:, None] * K + j[None, :], ok, other=0.0)
        v = tl.load(V + r[:, None] * K + j[None, :], ok, other=0.0)
        z = u[:, :, None] * b[:, None, :] + v[:, :, None] * c[:, None, :]
        dst = (r[:, None, None] * K + j[None, :, None]) * H + h[None, None, :]
        tl.store(O + dst, z, ok[:, :, None] & (h[None, None, :] < H))


def adjoint(u, b, c, v, mode):
    n, k = u.shape
    h = b.size(1)
    assert 0 < n and 0 < k <= 8 and 0 < h <= 512 and (n + 128) * h * k < 2**31
    assert b.shape == c.shape == (n, h) and u.shape == v.shape
    assert all(z.device == u.device and z.dtype == torch.float32 for z in (u, b, c, v))

    def layout(z):
        if mode == 2 or not z.T.is_contiguous():
            return z.contiguous(), False
        return z, True

    b, bt = layout(b)
    c, ct = layout(c)
    m = min(triton.next_power_of_2(h), 64 if mode == 3 else 32)
    j = triton.next_power_of_2(k)
    r = min(128, 8192 // (m * j))
    out = u.new_empty((n, k, h))
    with torch_device_fn.device(u.device):
        pool_adjoint[(min(cores, triton.cdiv(n, r) * triton.cdiv(h, m)),)](
            u.contiguous(),
            b,
            c,
            v.contiguous(),
            out,
            n,
            h,
            k,
            m,
            j,
            r,
            bt,
            ct,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out.transpose(1, 2)


@triton.jit
def pool_columns(
    X,
    Z,
    I,
    J,
    A,
    B,
    C,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
):
    for tile in range(tl.program_id(0), tl.cdiv(N, R) * tl.cdiv(L, M), tl.num_programs(0)):
        r = tile // tl.cdiv(L, M) * R + tl.arange(0, R)
        j = tile % tl.cdiv(L, M) * M + tl.arange(0, M)
        ix = tl.load(I + j, j < L, other=0).to(tl.int32)
        iz = tl.load(J + j, j < L, other=0).to(tl.int32)
        ok = (j[:, None] < L) & (r[None, :] < N)
        a = tl.load(X + ix[:, None] * N + r[None, :], ok, other=0.0)
        b = tl.load(Z + iz[:, None] * N + r[None, :], ok, other=0.0)
        off = r[:, None] * L + j[None, :]
        mask = (j[None, :] < L) & (r[:, None] < N)
        va = tl.trans(a)
        vb = tl.trans(b)
        tl.store(A + off, va, mask)
        tl.store(B + off, vb, mask)
        tl.store(C + off, va * vb, mask)


def columns(x, z, i, j):
    h, n = x.shape
    d = z.size(0)
    l = i.numel()
    assert (
        z.shape == (d, n)
        and 0 < l
        and i.shape == j.shape == (l,)
        and i.dtype == j.dtype == torch.long
    )
    assert all(t.device == x.device and t.is_contiguous() for t in (x, z, i, j))
    assert x.dtype == z.dtype == torch.float32 and (n + 128) * max(h, d, l + 32) < 2**31
    for idx, bound in [(i, h), (j, d)]:
        lo, hi = torch.aminmax(idx)
        if lo.item() < 0 or hi.item() >= bound:
            raise IndexError("column index")
    a, b, c = [x.new_empty((n, l)) for _ in range(3)]
    r, m = 128, 32
    with torch_device_fn.device(x.device):
        pool_columns[(min(cores, triton.cdiv(n, r) * triton.cdiv(l, m)),)](
            x, z, i, j, a, b, c, n, h, d, l, m, r, num_stages=1
        )
    return a, b, c
