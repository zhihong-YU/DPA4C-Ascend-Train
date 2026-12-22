import triton
import triton.language as tl


@triton.jit
def load3(X, k, N, B: tl.constexpr):
    j = k * 3 * B + tl.arange(0, 4 * B)
    d = tl.load(X + j, j < 3 * N, other=0.0)
    l = tl.arange(0, B) * 3
    return tl.gather(d, l, axis=0), tl.gather(d, l + 1, axis=0), tl.gather(d, l + 2, axis=0)


@triton.jit
def save3(Y, X, V, Z, t, N, B: tl.constexpr):
    p = tl.arange(0, 4 * B)
    i = tl.where(p < 3 * B, p // 3, 0)
    a = tl.gather(X, i, axis=0)
    b = tl.gather(V, i, axis=0)
    c = tl.gather(Z, i, axis=0)
    vals = tl.where(p % 3 == 0, a, tl.where(p % 3 == 1, b, c))
    j = t * 3 * B + p
    tl.store(Y + j, vals, (p < 3 * B) & (j < 3 * N))


@triton.jit
def tl8_path(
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
        ok = i < N
        x0, x1, x2 = load3(X, k, N, B)
        u0, u1, u2 = load3(U, k, N, B)
        r = tl.load(R + i, ok, other=1.0)
        m = tl.load(M + i, ok, other=0.0)
        q = tl.load(Q + i, ok, other=0.0)
        h0 = (x0 / r) / r
        h1 = (x1 / r) / r
        h2 = (x2 / r) / r
        delta = (q + ((-u0) * h0 + (-u1) * h1 + (-u2) * h2)) / (r * 2.0)
        if REV:
            if PAIR:
                a = tl.load(L + i, ok, other=0).to(tl.int32)
                b = tl.load(H + i, ok, other=0).to(tl.int32)
                g0 = tl.load(G + a * 3, ok, other=0.0) - tl.load(G + b * 3, ok, other=0.0)
                g1 = tl.load(G + a * 3 + 1, ok, other=0.0) - tl.load(G + b * 3 + 1, ok, other=0.0)
                g2 = tl.load(G + a * 3 + 2, ok, other=0.0) - tl.load(G + b * 3 + 2, ok, other=0.0)
                if EXTRA:
                    e0, e1, e2 = load3(E, k, N, B)
                    g0 = g0 + e0
                    g1 = g1 + e1
                    g2 = g2 + e2
            else:
                g0, g1, g2 = load3(G, k, N, B)
            g0 = g0 * m
            g1 = g1 * m
            g2 = g2 * m
            v0 = g0 * x0
            v1 = g1 * x1
            v2 = g2 * x2
            dq = ((v0 + v0) + (v1 + v1) + (v2 + v2)) / (r * 2.0)
            tl.store(DQ + i, dq, ok)
            z0 = g0 * delta
            c0 = (-u0) * dq
            dr0 = -g0 * ((u0 / r) / r) + c0 * (-h0 / r) + (c0 / r) * (-h0)
            du0 = g0 / r - dq * h0
            dx0 = (z0 + z0) + (c0 / r) / r
            z1 = g1 * delta
            c1 = (-u1) * dq
            dr1 = -g1 * ((u1 / r) / r) + c1 * (-h1 / r) + (c1 / r) * (-h1)
            du1 = g1 / r - dq * h1
            dx1 = (z1 + z1) + (c1 / r) / r
            z2 = g2 * delta
            c2 = (-u2) * dq
            dr2 = -g2 * ((u2 / r) / r) + c2 * (-h2 / r) + (c2 / r) * (-h2)
            du2 = g2 / r - dq * h2
            dx2 = (z2 + z2) + (c2 / r) / r
            save3(DU, du0, du1, du2, k, N, B)
            save3(DX, dx0, dx1, dx2, k, N, B)
            tl.store(DR + i, dr0 + dr1 + dr2 - 2.0 * dq * delta, ok)
        else:
            y0 = x0 * delta
            y1 = x1 * delta
            y2 = x2 * delta
            save3(
                Y,
                ((u0 / r + y0) + y0) * m,
                ((u1 / r + y1) + y1) * m,
                ((u2 / r + y2) + y2) * m,
                k,
                N,
                B,
            )
