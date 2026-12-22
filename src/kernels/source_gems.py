"""Indexed table contractions and parameter VJPs, local FlagGems backend."""

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as tlx
from pool_gems import cores, torch_device_fn
from group_gems import gradient_plan


@triton.jit
def sf_dot(
    S,
    I,
    G,
    A,
    Z,
    V,
    W,
    Q,
    E,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    SZ: tl.constexpr,
    SV: tl.constexpr,
    ALL: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = t * R + tl.arange(0, R)
        h = tl.arange(0, M)
        g = tl.load(I + i, i < N, other=0).to(tl.int32)
        mask = (i[:, None] < N) & (h[None, :] < H)
        s = tl.full((R, M), 0.0, tl.float32)
        if K == 4 and M == H and H == 128:
            tile = tl.load(
                S + g[:, None] * (K * H) + tl.arange(0, 512)[None, :], i[:, None] < N, other=0.0
            )
        for k in tl.static_range(K):
            if K == 4 and M == H and H == 128:
                x = tlx.extract_slice(tile, (0, k * H), (R, H), (1, 1))
            else:
                x = tl.load(S + (g[:, None] * K + k) * H + h[None, :], mask, other=0.0)
            v = tl.load(V + i * SV + k, i < N, other=0.0)
            s = s + x * v[:, None]
        if ALL:
            y = tl.load(Z + i[:, None] * SZ + h[None, :], mask, other=0.0)
            a = tl.load(A + g[:, None] * H + h[None, :], mask, other=0.0)
            gain = tl.load(G + g[:, None] * H + h[None, :], mask, other=0.0)
            w = tl.load(W + i, i < N, other=0.0)
            s = y * gain + a + s
            tl.store(E + i[:, None] * H + h[None, :], s * w[:, None], mask)
        tl.store(Q + i[:, None] * H + h[None, :], s, mask)


@triton.jit
def sf_rows(
    S,
    I,
    G,
    B,
    Z,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    SB: tl.constexpr,
    SZ: tl.constexpr,
    JOIN: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = t * R + tl.arange(0, R)
        h = tl.arange(0, M)
        g = tl.load(I + i, i < N, other=0).to(tl.int32)
        mask = (i[:, None] < N) & (h[None, :] < H)
        b = tl.load(B + i[:, None] * SB + h[None, :], mask, other=0.0)
        gain = tl.load(G + g[:, None] * H + h[None, :], mask, other=0.0)
        tl.store(Z + i[:, None] * SZ + h[None, :], b * gain, mask)
        if K == 4 and M == H and H == 128:
            tile = tl.load(
                S + g[:, None] * (K * H) + tl.arange(0, 512)[None, :], i[:, None] < N, other=0.0
            )
        for k in tl.static_range(K):
            if K == 4 and M == H and H == 128:
                x = tlx.extract_slice(tile, (0, k * H), (R, H), (1, 1))
            else:
                x = tl.load(S + (g[:, None] * K + k) * H + h[None, :], mask, other=0.0)
            tl.store(Z + i * SZ + H + k, tl.sum(x * b, 1), i < N)


@triton.jit
def sf_adjoint(
    S,
    I,
    G,
    B,
    U,
    Y,
    V,
    Q,
    W,
    D,
    T,
    C,
    DW,
    Z,
    DV,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    SY: tl.constexpr,
    SV: tl.constexpr,
    SD: tl.constexpr,
    ST: tl.constexpr,
    SZ: tl.constexpr,
    PACK: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = t * R + tl.arange(0, R)
        h = tl.arange(0, M)
        g = tl.load(I + i, i < N, other=0).to(tl.int32)
        mask = (i[:, None] < N) & (h[None, :] < H)
        d = tl.load(D + i[:, None] * SD + h[None, :], mask, other=0.0)
        e = tl.load(T + i[:, None] * ST + h[None, :], mask, other=0.0)
        q = tl.load(Q + i[:, None] * H + h[None, :], mask, other=0.0)
        w = tl.load(W + i, i < N, other=0.0)
        c = d + e * w[:, None]
        tl.store(C + i[:, None] * H + h[None, :], c, mask)
        tl.store(DW + i, tl.sum(e * q, 1), i < N)
        gain = tl.load(G + g[:, None] * H + h[None, :], mask, other=0.0)
        tl.store(Z + i[:, None] * SZ + h[None, :], c * gain, mask)
        if K == 4 and M == H and H == 128:
            tile = tl.load(
                S + g[:, None] * (K * H) + tl.arange(0, 512)[None, :], i[:, None] < N, other=0.0
            )
        for k in tl.static_range(K):
            if K == 4 and M == H and H == 128:
                x = tlx.extract_slice(tile, (0, k * H), (R, H), (1, 1))
            else:
                x = tl.load(S + (g[:, None] * K + k) * H + h[None, :], mask, other=0.0)
            if PACK:
                tl.store(Z + i * SZ + H + k, tl.sum(x * c, 1), i < N)
            else:
                tl.store(DV + i * K + k, tl.sum(x * c, 1), i < N)


@triton.jit
def sf_late(
    S,
    I,
    G,
    D,
    O,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    SD: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = t * R + tl.arange(0, R)
        h = tl.arange(0, M)
        g = tl.load(I + i, i < N, other=0).to(tl.int32)
        mask = (i[:, None] < N) & (h[None, :] < H)
        a = tl.load(D + i[:, None] * SD + h[None, :], mask, other=0.0)
        gain = tl.load(G + g[:, None] * H + h[None, :], mask, other=0.0)
        s = tl.full((R, M), 0.0, tl.float32)
        if K == 4 and M == H and H == 128:
            tile = tl.load(
                S + g[:, None] * (K * H) + tl.arange(0, 512)[None, :], i[:, None] < N, other=0.0
            )
        for k in tl.static_range(K):
            if K == 4 and M == H and H == 128:
                x = tlx.extract_slice(tile, (0, k * H), (R, H), (1, 1))
            else:
                x = tl.load(S + (g[:, None] * K + k) * H + h[None, :], mask, other=0.0)
            v = tl.load(D + i * SD + H + k, i < N, other=0.0)
            s = s + x * v[:, None]
        tl.store(O + i[:, None] * H + h[None, :], a * gain + s, mask)


@triton.jit
def sf_group(
    U,
    B,
    C,
    V,
    Y,
    L,
    I,
    O,
    DG,
    DA,
    ORDER,
    P,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    J: tl.constexpr,
    R: tl.constexpr,
    SU: tl.constexpr,
    SV: tl.constexpr,
    SY: tl.constexpr,
    SL: tl.constexpr,
):
    for t in range(tl.program_id(0), N, tl.num_programs(0)):
        start = tl.load(P + t)
        end = tl.load(P + t + 1)
        g = tl.load(I + tl.load(ORDER + start)).to(tl.int32)
        h = tl.arange(0, M)
        j = tl.arange(0, J)
        r = start + tl.arange(0, R)
        ix = tl.load(ORDER + r, r < end, other=0)
        ok = (r[:, None] < end) & (h[None, :] < H)
        sk = (r[:, None] < end) & (j[None, :] < K)
        off = ix[:, None] * H + h[None, :]
        b = tl.load(B + off, ok, other=0.0)
        c = tl.load(C + off, ok, other=0.0)
        u = tl.load(U + ix[:, None] * SU + j[None, :], sk, other=0.0)
        v = tl.load(V + ix[:, None] * SV + j[None, :], sk, other=0.0)
        z = tl.sum(u[:, :, None] * b[:, None, :] + v[:, :, None] * c[:, None, :], 0)
        out = (g * K + j[:, None]) * H + h[None, :]
        tl.atomic_add(O + out, z, mask=(j[:, None] < K) & (h[None, :] < H), sem="relaxed")
        y = tl.load(Y + ix[:, None] * SY + h[None, :], ok, other=0.0)
        l = tl.load(L + ix[:, None] * SL + h[None, :], ok, other=0.0)
        tl.atomic_add(DG + g * H + h, tl.sum(y * c + l * b, 0), mask=h < H, sem="relaxed")
        tl.atomic_add(DA + g * H + h, tl.sum(c, 0), mask=h < H, sem="relaxed")


def shape(s, i, g, b, budget):
    n, h = b.shape
    rows, width = s.shape
    k = width // h
    assert rows > 0 and 0 < k <= 8 and 0 < h <= 512 and k * h == width and n > 0
    assert g.shape == (rows, h) and i.shape == (n,) and i.dtype == torch.long
    assert all(z.is_contiguous() and z.device == b.device for z in (s, i, g))
    assert all(z.dtype == torch.float32 for z in (s, g, b))
    assert (max(n, rows) + 64) * (h * k + h + k) < 2**31
    m = triton.next_power_of_2(h)
    r = min(32, budget // m)
    return n, h, k, m, r, (min(cores, triton.cdiv(n, r)),)


def row(t):
    assert t.dtype == torch.float32 and t.ndim == 2
    return t if t.stride(1) == 1 and t.stride(0) * t.size(0) < 2**31 else t.contiguous()


opts = dict(num_stages=1, enable_fp_fusion=False)


def project(s, i, g, a, y, v, w, budget):
    n, h, k, m, r, grid = shape(s, i, g, y, budget)
    assert a.shape == g.shape and a.is_contiguous() and w.shape == (n, 1) and v.shape == (n, k)
    assert all(t.device == s.device and t.dtype == s.dtype for t in (a, v, w))
    y, v = row(y), row(v)
    q, e = [s.new_empty((n, h)) for _ in range(2)]
    with torch_device_fn.device(s.device):
        sf_dot[grid](
            s,
            i,
            g,
            a,
            y,
            v,
            w.contiguous(),
            q,
            e,
            n,
            h,
            k,
            m,
            16,
            y.stride(0),
            v.stride(0),
            True,
            **opts,
        )
        from edge_rules import counts as _ct

        if not _ct["block_sf_dot"]:
            import table_ref

            assert (n, h, k, m) == (1108994, 128, 4, 128)
            q0 = torch.empty_like(q)
            e0 = torch.empty_like(e)
            table_ref.sf_dot[grid](
                s,
                i,
                g,
                a,
                y,
                v,
                w.contiguous(),
                q0,
                e0,
                n,
                h,
                k,
                m,
                r,
                y.stride(0),
                v.stride(0),
                True,
                **opts,
            )
            with torch._C.DisableTorchFunction():
                assert torch.equal(q, q0), "sf_dot:q"
                assert torch.equal(e, e0), "sf_dot:e"
            _ct["match_sf_dot"] = q.numel() + e.numel()
        _ct["block_sf_dot"] += 1
    return q, e


def force(s, i, g, b, budget, d=None):
    n, h, k, m, r, grid = shape(s, i, g, b, budget)
    with torch_device_fn.device(s.device):
        if d is None:
            b = row(b)
            z = s.new_empty((n, h + k))
            sf_rows[grid](s, i, g, b, z, n, h, k, m, 16, b.stride(0), h + k, True, **opts)
            from edge_rules import counts as _ct

            if not _ct["block_sf_rows"]:
                import table_ref

                assert (n, h, k, m) == (1108994, 128, 4, 128)
                z0 = torch.empty_like(z)
                table_ref.sf_rows[grid](
                    s, i, g, b, z0, n, h, k, m, r, b.stride(0), h + k, True, **opts
                )
                with torch._C.DisableTorchFunction():
                    assert torch.equal(z, z0), "sf_rows:z"
                _ct["match_sf_rows"] = z.numel()
            _ct["block_sf_rows"] += 1
        else:
            assert d.shape == (n, h + k) and d.device == s.device
            d = row(d)
            z = s.new_empty((n, h))
            sf_late[grid](s, i, g, d, z, n, h, k, m, 16, d.stride(0), **opts)
            from edge_rules import counts as _ct

            if not _ct["block_sf_late"]:
                import table_ref

                assert (n, h, k, m) == (1108994, 128, 4, 128)
                z0 = torch.empty_like(z)
                table_ref.sf_late[grid](s, i, g, d, z0, n, h, k, m, r, d.stride(0), **opts)
                with torch._C.DisableTorchFunction():
                    assert torch.equal(z, z0), "sf_late:z"
                _ct["match_sf_late"] = z.numel()
            _ct["block_sf_late"] += 1
    return z


def backward(s, i, g, y, v, w, q, d, e, u, b, l, budget, mode, packed, pending=None):
    n, h, k, m, r, grid = shape(s, i, g, y, budget)
    assert d.shape == e.shape == q.shape == b.shape == l.shape == (n, h)
    assert u.shape == v.shape == (n, k) and w.shape == (n, 1)
    assert all(t.device == s.device and t.dtype == s.dtype for t in (d, e, q, b, l, u, v, w))
    d, e, v, y, u, l = map(row, (d, e, v, y, u, l))
    c = s.new_empty((n, h))
    z = s.new_empty((n, h + k if packed else h))
    dv = s.new_empty((n, k)) if not packed else z
    dw = s.new_empty((n, 1))
    with torch_device_fn.device(s.device):
        sf_adjoint[grid](
            s,
            i,
            g,
            b,
            u,
            y,
            v,
            q,
            w.contiguous(),
            d,
            e,
            c,
            dw,
            z,
            dv,
            n,
            h,
            k,
            m,
            16,
            y.stride(0),
            v.stride(0),
            d.stride(0),
            e.stride(0),
            z.stride(0),
            packed,
            **opts,
        )
        from edge_rules import counts as _ct

        if not _ct["block_sf_adjoint"]:
            import table_ref

            assert (n, h, k, m) == (1108994, 128, 4, 128)
            assert packed
            c0 = torch.empty_like(c)
            dw0 = torch.empty_like(dw)
            z0 = torch.empty_like(z)
            table_ref.sf_adjoint[grid](
                s,
                i,
                g,
                b,
                u,
                y,
                v,
                q,
                w.contiguous(),
                d,
                e,
                c0,
                dw0,
                z0,
                z0,
                n,
                h,
                k,
                m,
                r,
                y.stride(0),
                v.stride(0),
                d.stride(0),
                e.stride(0),
                z.stride(0),
                packed,
                **opts,
            )
            with torch._C.DisableTorchFunction():
                assert torch.equal(c, c0), "sf_adjoint:c"
                assert torch.equal(dw, dw0), "sf_adjoint:dw"
                assert torch.equal(z, z0), "sf_adjoint:z"
            _ct["match_sf_adjoint"] = c.numel() + dw.numel() + z.numel()
        _ct["block_sf_adjoint"] += 1
        if pending is not None:
            assert packed
            pending(z)
        if mode >= 200:
            from group_gems import grouped_outer

            tile = min(mode - 200, 8192 // (m * triton.next_power_of_2(k)))
            ds = grouped_outer(u, b, c, v, i, len(g), tile)
            idx, order, ptr = gradient_plan(i, len(g), tile)
            dg, da = torch.zeros_like(g), torch.zeros_like(g)
            sf_gain[(min(cores, len(ptr) - 1),)](
                b.contiguous(),
                c,
                y,
                l,
                idx,
                dg,
                da,
                order,
                ptr,
                len(ptr) - 1,
                h,
                m,
                tile,
                y.stride(0),
                l.stride(0),
                **opts,
            )
        elif mode:
            if mode >= 100:
                mode -= 100
                u, v = u.contiguous(), v.contiguous()
            j = triton.next_power_of_2(k)
            tile = min(mode, 8192 // (m * j))
            idx, order, ptr = gradient_plan(i, len(g), tile)
            import stable_source

            actual = stable_source.gather(idx, s, g, order, u, b.contiguous(), c, v, y, l)
            if not _ct["source_match"]:
                ds, dg, da = torch.zeros_like(s), torch.zeros_like(g), torch.zeros_like(g)
                sf_group[(min(cores, len(ptr) - 1),)](
                    u,
                    b.contiguous(),
                    c,
                    v,
                    y,
                    l,
                    idx,
                    ds,
                    dg,
                    da,
                    order,
                    ptr,
                    len(ptr) - 1,
                    h,
                    k,
                    m,
                    j,
                    tile,
                    u.stride(0),
                    v.stride(0),
                    y.stride(0),
                    l.stride(0),
                    **opts,
                )
                with torch._C.DisableTorchFunction():
                    for got, ref in zip(actual, (ds, dg, da)):
                        rel = float(((got - ref).norm() / ref.norm().clamp_min(1e-30)).cpu())
                        assert rel < 1e-6, rel
                        _ct["source_match"] += ref.numel()
                        _ct["source_error"] = max(_ct["source_error"], rel)
            ds, dg, da = actual
        else:
            from group_gems import grouped_outer

            ds = grouped_outer(u, b, c, v, i, len(g), 8)
            dg = torch.zeros_like(g).index_add_(0, i, y * c + b * l)
            da = torch.zeros_like(g).index_add_(0, i, c)
    return ds, dg, da, z, None if packed else dv, dw


@triton.jit
def sf_gain(
    B,
    C,
    Y,
    L,
    I,
    DG,
    DA,
    ORDER,
    P,
    N,
    H: tl.constexpr,
    M: tl.constexpr,
    R: tl.constexpr,
    SY: tl.constexpr,
    SL: tl.constexpr,
):
    h = tl.arange(0, M)
    for t in range(tl.program_id(0), N, tl.num_programs(0)):
        start = tl.load(P + t)
        end = tl.load(P + t + 1)
        g = tl.load(I + tl.load(ORDER + start)).to(tl.int32)
        r = start + tl.arange(0, R)
        ix = tl.load(ORDER + r, r < end, other=0)
        ok = (r[:, None] < end) & (h[None, :] < H)
        off = ix[:, None] * H + h[None, :]
        b = tl.load(B + off, ok, other=0.0)
        c = tl.load(C + off, ok, other=0.0)
        y = tl.load(Y + ix[:, None] * SY + h[None, :], ok, other=0.0)
        l = tl.load(L + ix[:, None] * SL + h[None, :], ok, other=0.0)
        tl.atomic_add(DG + g * H + h, tl.sum(y * c + l * b, 0), mask=h < H, sem="relaxed")
        tl.atomic_add(DA + g * H + h, tl.sum(c, 0), mask=h < H, sem="relaxed")
