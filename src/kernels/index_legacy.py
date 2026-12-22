"""GN4 integer and wide-row kernels, no registry side effects."""

import torch
import triton
import importlib
import triton.language as tl

core = importlib.import_module("_ascend.ops.cv8")


@triton.jit(do_not_specialize=["N", "M", "LIMIT"])
def gn4_int_scatter(V, I, Y, BAD, N, M, LIMIT, B: tl.constexpr):
    # Never address an unchecked row. Reject the private result on any failure.
    p = tl.program_id(0)
    if p > 0:
        errors = tl.full((B,), 0, tl.int32)
        for t in range(p - 1, tl.cdiv(N, B), tl.num_programs(0) - 1):
            j = t * B + tl.arange(0, B)
            idx = tl.load(I + j, j < N, other=0)
            val = tl.load(Y + j, j < N, other=0)
            ok = (idx >= 0) & (idx < M) & (val >= -LIMIT) & (val <= LIMIT)
            errors = errors | (~ok).to(tl.int32)
            address = tl.where(ok, idx, 0).to(tl.int32)
            # Offsets may repeat inside a tile. Use atomic scatter for all lanes.
            tl.atomic_add(
                V + address,
                tl.where(ok, val, 0).to(tl.int32),
                mask=j < N,
                sem="relaxed",
            )
        tl.store(BAD + p - 1, tl.max(errors, axis=0))


@triton.jit(do_not_specialize=["M"])
def gn4_int_finish(X, V, O, M, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(V + pos, pos < M, other=0)
    base = tl.load(X + pos, pos < M, other=0)
    tl.store(O + pos, base + v.to(tl.int64), pos < M)


@triton.jit(do_not_specialize=["M"])
def gn4_int_groups(X, I, Y, O, BAD, M, R: tl.constexpr, B: tl.constexpr):
    # Verify every lane, including the original INT64 ids. Only valid sums escape.
    row = tl.program_id(0) * B + tl.arange(0, B)
    j = row[:, None] * R + tl.arange(0, R)[None, :]
    ids = tl.load(I + j, j < M * R, other=0)
    y = tl.load(Y + j, j < M * R, other=0)
    lim = 2147483647 // R
    ok = (ids == row[:, None]) & (y <= lim) & (y >= -lim)
    bad = tl.max(((~ok) & (j < M * R)).to(tl.int32), axis=1)
    s = tl.sum(tl.where(ok, y, 0).to(tl.int32), axis=1)
    b = tl.load(X + row, row < M, other=0)
    tl.store(O + row, b + s.to(tl.int64), row < M)
    tl.store(BAD + tl.program_id(0), tl.max(bad, axis=0))


def integer(mode, x, i, y):
    n = i.numel()
    m = x.numel()
    if x.ndim != 1 or not y.is_contiguous() or n >= 2**28 or m >= 2**26:
        return
    r = n // m
    out = x.new_empty(x.shape)
    if "a" in mode and r * m == n and 2 <= r <= 128 and not r & (r - 1):
        b = min(128, 2048 // r)
        groups = triton.cdiv(m, b)
        bad = x.new_empty((groups,), dtype=torch.int32)
        gn4_int_groups[(groups,)](x, i, y, out, bad, m, r, b, num_stages=1)
        if not bad.cpu().any().item():
            return out
    if "c" in mode:
        # With this bound, the sum of absolute values fits INT32 in any order.
        blocks = min(48, triton.cdiv(n, 512))
        bad = x.new_empty((blocks,), dtype=torch.int32)
        vals = x.new_zeros((m,), dtype=torch.int32)
        gn4_int_scatter[(blocks + 1,)](vals, i, y, bad, n, m, 2147483647 // n, 512, num_stages=1)
        if not bad.cpu().any().item():
            gn4_int_finish[(triton.cdiv(m, 256),)](x, vals, out, m, 256, num_stages=1)
            return out
    # Explicit bounds validation even on fallback, including invalid large integers.
    core.mod("cv8lgx_index_add")._assert_index_in_bounds(i, m)


@triton.jit(do_not_specialize=["N"])
def gn4_wide(O, I, Y, N, W: tl.constexpr, B: tl.constexpr, U: tl.constexpr, PAIR: tl.constexpr):
    # Use contiguous 1-D transfers. Both destination and source offsets are guarded.
    pid = tl.program_id(0)
    if pid > 0:
        tiles = tl.cdiv(W, B)
        for q in range(pid - 1, tl.cdiv(N, U) * tiles, tl.num_programs(0) - 1):
            j = q % tiles * B + tl.arange(0, B)
            row = q // tiles * U
            a = tl.load(I + row).to(tl.int32)
            v = tl.load(Y + row * W + j, j < W, other=0.0)
            if PAIR:
                if row + 1 < N:
                    b = tl.load(I + row + 1).to(tl.int32)
                    w = tl.load(Y + (row + 1) * W + j, j < W, other=0.0)
                    if a == b:
                        v = v + w
                    else:
                        tl.atomic_add(O + b * W + j, w, mask=j < W, sem="relaxed")
            tl.atomic_add(O + a * W + j, v, mask=j < W, sem="relaxed")


@triton.jit(do_not_specialize=["N", "W", "S"])
def gn4_direct(O, I, Y, N, W, S, B: tl.constexpr):
    pid = tl.program_id(0)
    if pid > 0:
        tiles = tl.cdiv(W, B)
        for t in range(pid - 1, N * tiles, tl.num_programs(0) - 1):
            row = t // tiles
            j = t % tiles * B + tl.arange(0, B)
            dst = tl.load(I + row).to(tl.int32)
            v = tl.load(Y + j * S + row, j < W, other=0.0)
            tl.atomic_add(O + dst * W + j, v, mask=j < W, sem="relaxed")


@triton.jit(do_not_specialize=["N", "W", "S"])
def gn4_block(O, I, Y, N, W, S, B: tl.constexpr, R: tl.constexpr):
    # Partition by columns, read a block of adjacent rows, then exchange axes locally.
    p = tl.program_id(0)
    if p > 0:
        for col in range(p - 1, tl.cdiv(W, B), tl.num_programs(0) - 1):
            j = col * B + tl.arange(0, B)
            for row in range(0, tl.cdiv(N, R)):
                i = row * R + tl.arange(0, R)
                dst = tl.load(I + i, i < N, other=0).to(tl.int32)
                v = tl.load(
                    Y + j[:, None] * S + i[None, :],
                    (j[:, None] < W) & (i[None, :] < N),
                    other=0.0,
                )
                tl.atomic_add(
                    O + dst[:, None] * W + j[None, :],
                    tl.trans(v),
                    mask=(i[:, None] < N) & (j[None, :] < W),
                    sem="relaxed",
                )


def run(mode, x, dim, i, y, *, alpha=1):
    if (
        x.device.type != "npu"
        or not x.ndim
        or dim not in (0, -x.ndim)
        or x.device != i.device
        or x.device != y.device
        or x.dtype != y.dtype
        or x.layout != torch.strided
        or y.layout != torch.strided
        or i.layout != torch.strided
        or not x.is_contiguous()
        or not i.is_contiguous()
        or i.ndim != 1
        or i.dtype not in (torch.int64, torch.int32)
        or not 0 < x.numel() < 2**30
        or not 0 < i.numel() < 2**30
        or y.shape != (i.numel(), *x.shape[1:])
        or torch.are_deterministic_algorithms_enabled()
        or type(alpha) != int
        or alpha != 1
        or y.is_neg()
        or x.is_neg()
        or i.is_neg()
    ):
        return
    if x.dtype == torch.int64 and ("a" in mode or "c" in mode):
        return integer(mode, x, i, y)
    if x.dtype != torch.float32 or y.numel() >= 2**31 - 8192:
        return
    w = x.numel() // x.size(0)
    n = i.numel()
    wide = y.is_contiguous() and 1024 < w <= 8192 and any(t in mode for t in "efg")
    trans = (
        y.ndim == 2
        and y.stride(0) == 1
        and y.stride(1) >= n
        and 2 <= n
        and w > 1024
        and (w - 1) * y.stride(1) + n < 2**31 - 8192
        and any(t in mode for t in "hij")
    )
    if not wide and not trans:
        return
    core.mod("cv8lgx_index_add")._assert_index_in_bounds(i, x.size(0))
    out = x.clone()
    if wide:
        b = 1024 if "g" in mode else min(4096, triton.next_power_of_2(w))
        pair = "f" in mode
        gn4_wide[(49,)](out, i, y, n, w, b, 2 if pair else 1, pair, num_stages=1)
    elif "j" in mode:
        gn4_direct[(49,)](out, i, y, n, w, y.stride(1), 1024, num_stages=1)
    else:
        b, r = (256, 32) if "h" in mode else (128, 64)
        gn4_block[(49,)](out, i, y, n, w, y.stride(1), b, r, num_stages=1)
    return out
