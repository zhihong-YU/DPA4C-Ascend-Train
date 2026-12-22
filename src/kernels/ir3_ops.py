"""Scoped FlagGems Mul/Add kernels. No activation, result or index data cached."""

import torch
import triton
import triton.language as tl
from collections import Counter, OrderedDict

MODE = "Base"
HITS = Counter()
RUN = OrderedDict()
BIND = {}


@triton.jit(do_not_specialize=["N"])
def ir3_flat(A, B, O, N, ADD: tl.constexpr, T: tl.constexpr, SPLIT: tl.constexpr):
    p = tl.program_id(0)
    q = tl.num_programs(0)
    j = tl.arange(0, T)
    if SPLIT:
        for k in range(p, N // T, q):
            i = k * T + j
            a = tl.load(A + i)
            b = tl.load(B + i)
            if ADD:
                v = a + b
            else:
                v = a * b
            tl.store(O + i, v)
        if p == 0:
            i = N // T * T + j
            a = tl.load(A + i, i < N, other=0.0)
            b = tl.load(B + i, i < N, other=0.0)
            if ADD:
                v = a + b
            else:
                v = a * b
            tl.store(O + i, v, i < N)
    else:
        for k in range(p, tl.cdiv(N, T), q):
            i = k * T + j
            a = tl.load(A + i, i < N, other=0.0)
            b = tl.load(B + i, i < N, other=0.0)
            if ADD:
                v = a + b
            else:
                v = a * b
            tl.store(O + i, v, i < N)


@triton.jit(do_not_specialize=["N"])
def ir3_outer(A, B, O, N, U: tl.constexpr, V: tl.constexpr, T: tl.constexpr):
    # Every output block has an integral number of outer products.
    j = tl.arange(0, T)
    r: tl.constexpr = T // (U * V)
    ia = tl.where(j < r * U * V, j // V, 0)
    ib = tl.where(j < r * U * V, j // (U * V) * V + j % V, 0)
    for k in range(tl.program_id(0), tl.cdiv(N, r), tl.num_programs(0)):
        a = k * r * U + j
        b = k * r * V + j
        o = k * r * U * V + j
        x = tl.load(A + a, a < N * U, other=0.0)
        y = tl.load(B + b, b < N * V, other=0.0)
        z = tl.gather(x, ia, axis=0) * tl.gather(y, ib, axis=0)
        tl.store(O + o, z, (j < r * U * V) & (o < N * U * V))


@triton.jit(do_not_specialize=["N"])
def ir3_step(A, B, O, N, S: tl.constexpr, ADD: tl.constexpr, T: tl.constexpr):
    j = tl.arange(0, T)
    for k in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        i = k * T + j
        x = tl.load(A + tl.where(i < N, i * S, 0), i < N, other=0.0)
        y = tl.load(B + i, i < N, other=0.0)
        if ADD:
            v = x + y
        else:
            v = x * y
        tl.store(O + i, v, i < N)


@triton.jit(do_not_specialize=["N"])
def ir3_words(A, B, O, N, OP: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
    # Two adjacent unsigned words per signed INT64, low word first.
    j = tl.arange(0, T)
    odd = (j & 1) == 1
    ix = j ^ 1
    for k in range(tl.program_id(0), tl.cdiv(N * 2, T), tl.num_programs(0)):
        i = k * T + j
        x = tl.load(A + i, i < 2 * N, other=0).to(tl.uint32)
        if OP == 2:
            # Some devices sign-extend right shifts. Mask off every bit outside C.
            top = (x.to(tl.int32) >> (32 - C)) & ((1 << C) - 1)
            low16 = tl.gather((top & 65535).to(tl.float32), ix, axis=0).to(tl.int32)
            if C > 16:
                high16 = tl.gather((top >> 16).to(tl.float32), ix, axis=0).to(tl.int32)
                low16 = low16 | (high16 << 16)
            shifted = low16.to(tl.uint32)
            val = (x << C) | tl.where(odd, shifted, 0).to(tl.uint32)
        else:
            if OP == 1:
                y = tl.where(odd, 0, C).to(tl.uint32)
            else:
                y = tl.load(B + i, i < 2 * N, other=0).to(tl.uint32)
            low = (x + y).to(tl.uint32)
            carry = (((x & y) | ((x | y) & (~low))) >> 31).to(tl.int32) & 1
            prev = tl.gather(carry.to(tl.float32), ix, axis=0).to(tl.int32)
            val = low + tl.where(odd, prev, 0).to(tl.uint32)
        tl.store(O + i, val.to(tl.int32), i < 2 * N)


def launch(fn, x, y, z, n, blocks, *params):
    grid = min(48, blocks)
    key = (
        fn,
        x.device,
        x.dtype,
        grid,
        n,
        params,
        x.data_ptr() % 32,
        y.data_ptr() % 32,
        z.data_ptr() % 32,
    )
    run = RUN.get(key)
    if run is None:
        if fn not in BIND:
            from flag_gems.utils import libentry

            BIND[fn] = libentry(cache_binding=True)(fn)
        run, _ = BIND[fn][(grid,)](x, y, z, n, *params, num_stages=1)
        RUN[key] = run
        if len(RUN) > 192:
            RUN.popitem(last=False)
    else:
        run[(grid, 1, 1)](x, y, z, n, *params)


def words(mode, a, b, add, out):
    if out is not None or a.ndim != 1 or not a.is_contiguous() or not 8192 <= a.numel() < 2**28:
        return
    if type(b) == int and 0 <= b < 2**31:
        if add:
            op, c = 1, b
        elif b > 1 and b & (b - 1) == 0:
            op, c = 2, b.bit_length() - 1
        else:
            return
        b = a
    elif (
        add
        and torch.is_tensor(b)
        and a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and b.layout == torch.strided
        and b.is_contiguous()
        and not b.is_neg()
    ):
        op, c = 0, 0
    else:
        return
    z = torch.empty_like(a)
    t = 2048 if "V" in mode else 4096
    launch(
        ir3_words,
        a.view(torch.int32),
        b.view(torch.int32),
        z.view(torch.int32),
        a.numel(),
        triton.cdiv(a.numel() * 2, t),
        op,
        c,
        t,
    )
    HITS["word" + str(op)] += 1
    return z


def apply(mode, a, b, add=False, alpha=1, out=None):
    if (
        type(alpha) not in (int, float)
        or alpha != 1
        or not isinstance(a, torch.Tensor)
        or a.device.type != "npu"
    ):
        return
    if a.layout != torch.strided or a.is_neg():
        return
    if a.dtype == torch.int64 and ("W" in mode or "V" in mode):
        return words(mode, a, b, add, out)
    if (
        a.dtype != torch.float32
        or not isinstance(b, torch.Tensor)
        or b.dtype != a.dtype
        or a.device != b.device
        or b.layout != torch.strided
        or b.is_neg()
    ):
        return
    n = a.numel()
    if not 8192 <= n < 2**29:
        return
    if out is not None and (out is not a or not a.is_contiguous() or torch._C._overlaps(a, b)):
        return
    if a.shape == b.shape:
        if mode[0] in "ABCD" and a.is_contiguous() and b.is_contiguous():
            if mode[0] == "D" and n >= 2**23:
                return
            if out is not None and "I" not in mode:
                return
            z = (
                torch.empty_strided(a.shape, a.stride(), device=a.device, dtype=a.dtype)
                if out is None
                else a
            )
            t = 4096 if mode[0] == "B" else 8192
            launch(ir3_flat, a, b, z, n, triton.cdiv(n, t), add, t, mode[0] == "C")
            HITS[("inplace." if out is not None else "pair.") + ("add" if add else "mul")] += 1
            return z
        if "P" in mode and add and out is a and a.ndim >= 3 and b.stride(-1) > 1:
            u, v = a.shape[-2:]
            if min(u, v) < 2 or u * v > 512 or max(u, v) > 64 or b.stride()[-2:] != (1, u):
                return
            if any(
                s != t and m != 1 for m, s, t in zip(a.shape[:-2], a.stride()[:-2], b.stride()[:-2])
            ):
                return
            import basic

            basic.bk2_point[(48,)](
                b, a, a, basic.permutation(a, u, v, 4096), n, u * v, 4096, True, False, num_stages=1
            )
            HITS["tile.add_"] += 1
            return a
        if "S" in mode and a.ndim == 1 and out is None:
            if a.stride(0) == 1:
                a, b = b, a
            s = a.stride(0)
            if not (16 < s <= 2048 and s * n < 2**30 and b.is_contiguous()):
                return
            z = torch.empty_like(b)
            launch(ir3_step, a, b, z, n, triton.cdiv(n, 1024), s, add, 1024)
            HITS["step"] += 1
            return z
    elif "O" in mode and not add and out is None and a.ndim == b.ndim == 3:
        m, u, _ = a.shape
        v = b.size(2)
        if (
            a.size(2) != 1
            or b.size(1) != 1
            or b.size(0) != m
            or not a.is_contiguous()
            or not b.is_contiguous()
            or min(u, v) < 2
            or max(u, v) > 32
            or u * v > 256
            or m * u * v >= 2**29
        ):
            return
        t = 2048 if "L" in mode else 4096
        z = torch.empty((m, u, v), device=a.device, dtype=a.dtype)
        launch(ir3_outer, a, b, z, m, triton.cdiv(m, t // (u * v)), u, v, t)
        HITS["outer"] += 1
        return z
