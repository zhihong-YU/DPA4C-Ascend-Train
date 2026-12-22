"""Index whole contiguous 1D UB blocks for small unaligned products."""

import triton
import torch
import triton.language as tl


@triton.jit
def lane_read(P, t, C, L: tl.constexpr):
    return tl.load(
        tl.make_block_ptr(
            base=P, shape=(C * L,), strides=(1,), offsets=(t * L,), block_shape=(L,), order=(0,)
        )
    )


@triton.jit
def rm_lane(
    A,
    B,
    C,
    D,
    I,
    J,
    Y,
    N,
    M: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    L: tl.constexpr,
    PAIR: tl.constexpr,
):
    off = tl.arange(0, L)
    for t in range(tl.program_id(0), N // R, tl.num_programs(0)):
        a = lane_read(A, t, N // R, R * M * K)
        b = lane_read(B, t, N // R, R * K * W)
        if K == 8:
            # Same 4,2,1 stride order as the native padded axis reduction.
            u0 = tl.gather(a, tl.load(I + 0 * L + off), axis=0) * tl.gather(
                b, tl.load(J + 0 * L + off), axis=0
            )
            u1 = tl.gather(a, tl.load(I + 1 * L + off), axis=0) * tl.gather(
                b, tl.load(J + 1 * L + off), axis=0
            )
            u2 = tl.gather(a, tl.load(I + 2 * L + off), axis=0) * tl.gather(
                b, tl.load(J + 2 * L + off), axis=0
            )
            u3 = tl.gather(a, tl.load(I + 3 * L + off), axis=0) * tl.gather(
                b, tl.load(J + 3 * L + off), axis=0
            )
            u4 = tl.gather(a, tl.load(I + 4 * L + off), axis=0) * tl.gather(
                b, tl.load(J + 4 * L + off), axis=0
            )
            u5 = tl.gather(a, tl.load(I + 5 * L + off), axis=0) * tl.gather(
                b, tl.load(J + 5 * L + off), axis=0
            )
            u6 = tl.gather(a, tl.load(I + 6 * L + off), axis=0) * tl.gather(
                b, tl.load(J + 6 * L + off), axis=0
            )
            u7 = tl.gather(a, tl.load(I + 7 * L + off), axis=0) * tl.gather(
                b, tl.load(J + 7 * L + off), axis=0
            )
            z = ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7))
        else:
            z = tl.full((L,), 0.0, tl.float32)
            if PAIR:
                c = lane_read(C, t, N // R, R * M * K)
                d = lane_read(D, t, N // R, R * K * W)
                v = tl.full((L,), 0.0, tl.float32)
            for k in tl.static_range(K):
                ia = tl.load(I + k * L + off)
                ib = tl.load(J + k * L + off)
                z = z + tl.gather(a, ia, axis=0) * tl.gather(b, ib, axis=0)
                if PAIR:
                    v = v + tl.gather(c, ia, axis=0) * tl.gather(d, ib, axis=0)
            if PAIR:
                z = z + v
        tl.store(Y + t * (R * M * W) + off, z, off < R * M * W)


def plan(device, m, k, w, ta, tb, r):
    length = triton.next_power_of_2(r * m * w)
    assert 77824 % r == 0 and r * m * k % 8 == 0 and r * k * w % 8 == 0
    i = torch.arange(length, dtype=torch.int32).remainder(r * m * w)[None, :]
    s = i // (m * w)
    a = i // w % m
    b = i % w
    h = torch.arange(k, dtype=torch.int32)[:, None]
    ai = s * (m * k) + (h * m + a if ta else a * k + h)
    bi = s * (k * w) + (b * k + h if tb else h * w + b)
    assert ai.max() < r * m * k and bi.max() < r * k * w
    return ai.contiguous().to(device), bi.contiguous().to(device), length


INDEX = {}


def call(a, b, y, cores, m, k, w, ta, tb, r, c=None, d=None):
    n = a.shape[0]
    assert a.is_contiguous() and b.is_contiguous() and y.is_contiguous()
    assert (
        n == 77824 and a.numel() == n * m * k and b.numel() == n * k * w and y.numel() == n * m * w
    )
    pair = c is not None
    if pair:
        assert d is not None and c.is_contiguous() and d.is_contiguous()
        assert c.numel() == a.numel() and d.numel() == b.numel()
    tag = (a.device, m, k, w, ta, tb, r)
    if tag not in INDEX:
        with torch._C.DisableTorchFunction():
            INDEX[tag] = plan(*tag)
    i, j, l = INDEX[tag]
    rm_lane[(cores,)](
        a,
        b,
        c if pair else a,
        d if pair else b,
        i,
        j,
        y,
        n,
        m,
        k,
        w,
        r,
        l,
        pair,
        num_stages=1,
        enable_fp_fusion=False,
    )


def run(a, v, d, u, w, y, x, z, mode, cores, ry=32, rx=32, rz=32):
    if mode == 0:
        call(a, v, y, cores, 6, 3, 8, False, True, ry)
    if mode == 2:
        call(a, u, y, cores, 6, 3, 8, False, True, ry, w, v)
        a = w
        v = u
    if mode:
        call(d, a, x, cores, 8, 6, 3, True, False, rx)
        call(d, v, z, cores, 6, 8, 3, False, False, rz)
