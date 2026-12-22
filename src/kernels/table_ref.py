"""Indexed table contractions and parameter VJPs, local FlagGems backend."""

import torch
import triton
import triton.language as tl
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
        for k in tl.static_range(K):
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
        for k in tl.static_range(K):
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
        for k in tl.static_range(K):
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
        for k in tl.static_range(K):
            x = tl.load(S + (g[:, None] * K + k) * H + h[None, :], mask, other=0.0)
            v = tl.load(D + i * SD + H + k, i < N, other=0.0)
            s = s + x * v[:, None]
        tl.store(O + i[:, None] * H + h[None, :], a * gain + s, mask)
