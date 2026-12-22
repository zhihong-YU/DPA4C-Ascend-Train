"""Opt-in basic operator implementations, scoped to one FlagGems worker."""

import torch
import triton
import math
import triton.language as tl
from collections import Counter

HITS = Counter()


@triton.jit(do_not_specialize=["N"])
def bk2_lanes(
    A, B, O, N, S: tl.constexpr, T: tl.constexpr, PLUS: tl.constexpr, SCALAR: tl.constexpr
):
    for p in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        j = p * T + tl.arange(0, T)
        a = tl.load(A + j * S, j < N, other=0.0)
        if SCALAR:
            b = tl.load(B)
        else:
            b = tl.load(B + j, j < N, other=0.0)
        if PLUS:
            v = a + b
        else:
            v = a * b
        tl.store(O + j, v, j < N)


@triton.jit(do_not_specialize=["N"])
def bk2_block(
    A, B, O, N, W: tl.constexpr, S: tl.constexpr, H: tl.constexpr, K: tl.constexpr, T: tl.constexpr
):
    # Physical order of dense input is (..., group, repeat, channel).
    j = tl.arange(0, T)
    row = j // W
    col = j % W
    q = (col // (H * K)) * K + col % K
    for p in range(tl.program_id(0), tl.cdiv(N, T // W), tl.num_programs(0)):
        i = p * (T // W) + row
        ok = (j < (T // W) * W) & (i < N)
        a = tl.load(A + i * S + q, ok, other=0.0)
        b = tl.load(B + i * W + col, ok, other=0.0)
        tl.store(O + i * W + col, a * b, ok)


def pair(name, a, b, add, alpha, out):
    if (
        out is not None
        or type(alpha) not in (int, float)
        or alpha != 1
        or not torch.is_tensor(a)
        or not torch.is_tensor(b)
        or a.device.type != "npu"
        or a.device != b.device
        or a.dtype != torch.float32
        or b.dtype != a.dtype
        or a.layout != torch.strided
        or b.layout != torch.strided
        or a.is_neg()
        or b.is_neg()
    ):
        return
    if "Step" in name and (a.ndim == 1 or b.ndim == 1):
        if b.ndim == 1 and b.stride(0) > 1:
            a, b = b, a
        if not (
            a.ndim == 1
            and 1 < a.stride(0) <= 16
            and a.numel() >= 8192
            and a.numel() * a.stride(0) < 2**29
            and b.is_contiguous()
            and (a.shape == b.shape or not b.ndim)
        ):
            return
        z = torch.empty(a.shape, dtype=a.dtype, device=a.device)
        if "Hop" in name:
            bk2_hop[(48,)](a, b, z, a.numel(), a.stride(0), 8192, add, not b.ndim, num_stages=1)
        else:
            bk2_lanes[(48,)](a, b, z, a.numel(), a.stride(0), 2048, add, not b.ndim, num_stages=1)
        HITS["step"] += 1
        return z
    if (
        "Planes" in name
        and a.ndim == 3
        and a.shape == b.shape
        and a.stride(0) == 1
        and b.stride(0) == 1
    ):
        return planes(name, a, b, add)
    if "Point" in name and a.ndim >= 3 and a.ndim == b.ndim and a.stride(-1) and b.stride(-1):
        return point(a, b, add)
    if "Block" in name and not add and a.ndim == 4 and a.shape == b.shape:
        if not b.stride(-1):
            a, b = b, a
        n, g, k, h = b.shape
        w = g * k * h
        if not (
            n >= 1024
            and 1 < h
            and 1 < k
            and 0 < w <= 512
            and a.stride() == (a.stride(0), k, 1, 0)
            and b.stride() == (w, h * k, 1, k)
            and g * k <= a.stride(0)
            and n * max(w, a.stride(0)) < 2**29
        ):
            return
        if "Panel" in name:
            return panel(a, b, n, g, k, h)
        if "Mix" in name:
            z = torch.empty(b.shape, dtype=b.dtype, device=b.device)
            bk2_mix[(48,)](a, b, z, n, a.stride(0), g, k, h, 2048, num_stages=1)
            HITS["mix"] += 1
            return z
        z = torch.empty_strided(b.shape, b.stride(), device=b.device, dtype=b.dtype)
        bk2_block[(48,)](a, b, z, n, w, a.stride(0), h, k, 2048, num_stages=1)
        HITS["block"] += 1
        return z


@triton.jit(do_not_specialize=["N"])
def bk2_weave(A, O, N, U: tl.constexpr, V: tl.constexpr, T: tl.constexpr):
    # Dense batch of U by V matrices, last axes swapped; static in-tile map.
    lane = tl.arange(0, T)
    w = U * V
    j = lane % w
    r = (T // w) * w
    ix = tl.where(lane < r, (lane // w) * w + (j % V) * U + j // V, 0).to(tl.int32)
    for p in range(tl.program_id(0), tl.cdiv(N, r), tl.num_programs(0)):
        off = p * r + lane
        raw = tl.load(A + off, off < N, other=0.0)
        v = tl.gather(raw, ix, axis=0)
        tl.store(O + off, v, (lane < r) & (off < N))


@triton.jit(do_not_specialize=["N", "M"])
def bk2_slab(A, O, N, M, R: tl.constexpr, C: tl.constexpr):
    coltiles = tl.cdiv(M, C)
    for p in range(tl.program_id(0), tl.cdiv(N, R) * coltiles, tl.num_programs(0)):
        i = p // coltiles * R + tl.arange(0, R)
        j = p % coltiles * C + tl.arange(0, C)
        a = tl.load(A + j[:, None] * N + i[None, :], (i[None, :] < N) & (j[:, None] < M), other=0.0)
        tl.store(O + i[:, None] * M + j[None, :], tl.trans(a), (i[:, None] < N) & (j[None, :] < M))


def copy(name, x, y, non_blocking=False):
    if (
        non_blocking
        or not torch.is_tensor(y)
        or x.device.type != "npu"
        or x.device != y.device
        or x.dtype != torch.float32
        or x.dtype != y.dtype
        or x.layout != torch.strided
        or y.layout != torch.strided
        or x.is_neg()
        or y.is_neg()
        or x.shape != y.shape
        or not x.is_contiguous()
        or not 2**16 <= x.numel() < 2**29
        or torch._C._overlaps(x, y)
    ):
        return
    if "Weave" in name and 3 <= x.ndim <= 6:
        u, v = x.shape[-2:]
        if not (
            min(u, v) > 1
            and u * v <= 512
            and max(u, v) <= 64
            and y.stride()[:-2] == x.stride()[:-2]
            and y.stride()[-2:] == (1, u)
        ):
            return
        t = 4096 if "Half" in name else 8192
        if "Lut" in name:
            if "Fast" in name:
                fast_lut(y, x, permutation(x, u, v, t), x.numel(), u * v, t)
            else:
                bk2_lut[(48,)](y, x, permutation(x, u, v, t), x.numel(), u * v, t, num_stages=1)
        else:
            bk2_weave[(48,)](y, x, x.numel(), u, v, 4096, num_stages=1)
        HITS["weave"] += 1
        return x
    if "Slab" in name and x.ndim == 2:
        n, m = x.shape
        if not (y.stride() == (1, n) and min(n, m) >= 8 and max(n, m) >= 8192):
            return
        small = 32 if "Thin" in name else 64
        big = 128
        r, c = (big, small) if n > m else (small, big)
        if "Tall" in name:
            r, c = 128, 64
        if "Long" in name:
            r, c = 256, 32
        r, c = min(r, triton.next_power_of_2(n)), min(c, triton.next_power_of_2(m))
        if "Sweep" in name:
            return sweep(name, x, y, n, m, r, c)
        bk2_slab[(min(48, triton.cdiv(n, r) * triton.cdiv(m, c)),)](y, x, n, m, r, c, num_stages=1)
        HITS["slab"] += 1
        return x


@triton.jit(do_not_specialize=["N"])
def bk2_hop(A, B, O, N, S: tl.constexpr, T: tl.constexpr, PLUS: tl.constexpr, SCALAR: tl.constexpr):
    lane = tl.arange(0, T)
    r = T // S
    ix = tl.where(lane < r, lane * S, 0).to(tl.int32)
    for p in range(tl.program_id(0), tl.cdiv(N, r), tl.num_programs(0)):
        addr = p * (r * S) + lane
        base = tl.load(A + addr, addr < (N - 1) * S + 1, other=0.0)
        a = tl.gather(base, ix, axis=0)
        j = p * r + lane
        ok = (j < N) & (lane < r)
        if SCALAR:
            b = tl.load(B)
        else:
            b = tl.load(B + j, ok, other=0.0)
        if PLUS:
            v = a + b
        else:
            v = a * b
        tl.store(O + j, v, ok)


from collections import OrderedDict
import numpy as np

PERMS = OrderedDict()


def permutation(x, u, v, t):
    key = x.device, torch.npu.current_stream(x.device).npu_stream, u, v, t
    if key not in PERMS:
        # Build once per layout, never cache input data or pointers.
        a = np.arange(t, dtype=np.int32)
        w = u * v
        lut = (a // w) * w + (a % v) * u + (a % w) // v
        lut[t // w * w :] = 0
        assert lut.min() >= 0 and lut.max() < t
        PERMS[key] = torch.from_numpy(lut).to(x.device)
        if len(PERMS) > 96:
            PERMS.popitem(last=False)
    return PERMS[key]


@triton.jit(do_not_specialize=["N"])
def bk2_lut(A, O, PERM, N, W: tl.constexpr, T: tl.constexpr):
    lane = tl.arange(0, T)
    r = (T // W) * W
    ix = tl.load(PERM + lane)
    for p in range(tl.program_id(0), tl.cdiv(N, r), tl.num_programs(0)):
        j = p * r + lane
        v = tl.load(A + j, j < N, other=0.0)
        y = tl.gather(v, ix, axis=0)
        tl.store(O + j, y, (lane < r) & (j < N))


@triton.jit(do_not_specialize=["N"])
def bk2_mix(
    A, B, O, N, S: tl.constexpr, G: tl.constexpr, K: tl.constexpr, H: tl.constexpr, T: tl.constexpr
):
    # A has one dense row of G*K factors per leading item and a zero last stride.
    # B contains transposed (H,K) groups. Store standard contiguous (K,H).
    j = tl.arange(0, T)
    w = G * K * H
    rows = T // w
    ix = tl.where(j < rows * w, (j // (K * H)) * (K * H) + (j % H) * K + (j // H) % K, 0).to(
        tl.int32
    )
    ia = tl.where(j < rows * w, j // H, 0).to(tl.int32)
    for p in range(tl.program_id(0), tl.cdiv(N, rows), tl.num_programs(0)):
        row = p * rows + j // (G * K)
        a = tl.load(A + row * S + j % (G * K), (j < rows * G * K) & (row < N), other=0.0)
        i = p * rows * w + j
        b = tl.load(B + i, i < N * w, other=0.0)
        v = tl.gather(a, ia, axis=0) * tl.gather(b, ix, axis=0)
        tl.store(O + i, v, (j < rows * w) & (i < N * w))


@triton.jit(do_not_specialize=["N"])
def bk2_panel(
    A, B, O, IDX, REPEAT, N, S: tl.constexpr, P: tl.constexpr, H: tl.constexpr, T: tl.constexpr
):
    # Read the padded coefficients as a true 2D DMA tile with contiguous columns.
    lane = tl.arange(0, T)
    rows = T // (P * H)
    ia = tl.load(REPEAT + lane)
    ib = tl.load(IDX + lane)
    for q in range(tl.program_id(0), tl.cdiv(N, rows), tl.num_programs(0)):
        i = q * rows + tl.arange(0, T // P)
        j = tl.arange(0, P)
        x = tl.load(
            A + i[:, None] * S + j[None, :],
            (i[:, None] < N) & (i[:, None] < q * rows + rows),
            other=0.0,
        )
        off = q * (rows * P * H) + lane
        b = tl.load(B + off, off < N * P * H, other=0.0)
        val = tl.gather(tl.reshape(x, (T,)), ia, axis=0) * tl.gather(b, ib, axis=0)
        tl.store(O + off, val, (lane < rows * P * H) & (off < N * P * H))


def panel(a, b, n, g, k, h):
    t = 4096
    p = g * k
    if p & (p - 1) or p * h > 512:
        return
    key = "expand", a.device, torch.npu.current_stream(a.device).npu_stream, h, t
    if key not in PERMS:
        PERMS[key] = torch.from_numpy(np.arange(t, dtype=np.int32) // h).to(a.device)
        if len(PERMS) > 96:
            PERMS.popitem(last=False)
    repeat = PERMS[key]
    idx = permutation(b, k, h, t)
    z = torch.empty(b.shape, device=b.device, dtype=b.dtype)
    bk2_panel[(48,)](a, b, z, idx, repeat, n, a.stride(0), p, h, t, num_stages=1)
    HITS["panel"] += 1
    return z


@triton.jit(do_not_specialize=["N"])
def bk2_point(
    A, B, O, IDX, N, W: tl.constexpr, T: tl.constexpr, PLUS: tl.constexpr, SAME: tl.constexpr
):
    lane = tl.arange(0, T)
    r = (T // W) * W
    ix = tl.load(IDX + lane)
    for p in range(tl.program_id(0), tl.cdiv(N, r), tl.num_programs(0)):
        j = p * r + lane
        a = tl.load(A + j, j < N, other=0.0)
        b = tl.load(B + j, j < N, other=0.0)
        if SAME:
            if PLUS:
                c = a + b
            else:
                c = a * b
            val = tl.gather(c, ix, axis=0)
        else:
            u = tl.gather(a, ix, axis=0)
            if PLUS:
                val = u + b
            else:
                val = u * b
        tl.store(O + j, val, (lane < r) & (j < N))


def point(a, b, plus):
    if a.shape != b.shape or not 3 <= a.ndim <= 5 or not 2**16 <= a.numel() < 2**29:
        return
    u, v = a.shape[-2:]
    if min(u, v) < 2 or u * v > 512 or max(u, v) > 64:
        return
    if a.is_contiguous():
        a, b = b, a
    if a.stride()[-2:] != (1, u):
        return
    stride = u * v
    for n, s in zip(a.shape[:-2][::-1], a.stride()[:-2][::-1]):
        if s != stride:
            return
        stride *= n
    same = a.stride() == b.stride()
    if not same and not b.is_contiguous():
        return
    z = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    bk2_point[(48,)](
        a, b, z, permutation(a, u, v, 4096), a.numel(), u * v, 4096, plus, same, num_stages=1
    )
    HITS["point"] += 1
    return z


@triton.jit(do_not_specialize=["N"])
def bk2_planes(
    A,
    B,
    O,
    N,
    U: tl.constexpr,
    V: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    PLUS: tl.constexpr,
):
    # Inputs are (N,U,V) with N physically contiguous and different plane order.
    tiles = tl.cdiv(U * V, C)
    for p in range(tl.program_id(0), tl.cdiv(N, R) * tiles, tl.num_programs(0)):
        i = p // tiles * R + tl.arange(0, R)
        j = p % tiles * C + tl.arange(0, C)
        other = (j % V) * U + j // V
        good = (j[:, None] < U * V) & (i[None, :] < N)
        a = tl.load(A + j[:, None] * N + i[None, :], good, other=0.0)
        b = tl.load(B + other[:, None] * N + i[None, :], good, other=0.0)
        if PLUS:
            z = a + b
        else:
            z = a * b
        tl.store(
            O + i[:, None] * (U * V) + j[None, :],
            tl.trans(z),
            (i[:, None] < N) & (j[None, :] < U * V),
        )


def planes(name, a, b, add):
    n, u, v = a.shape
    if not (n >= 1024 and min(u, v) > 1 and 8 <= u * v <= 1024 and a.numel() < 2**29):
        return
    if b.stride() == (1, n * v, n):
        a, b = b, a
    if a.stride() != (1, n * v, n) or b.stride() != (1, n, n * u):
        return
    z = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    c = min(32 if "Thin" in name else 64, triton.next_power_of_2(u * v))
    r = 8192 // c
    bk2_planes[(min(48, triton.cdiv(n, r) * triton.cdiv(u * v, c)),)](
        a, b, z, n, u, v, r, c, add, num_stages=1
    )
    HITS["planes"] += 1
    return z


bound_lut = None
LAUNCH = OrderedDict()


def fast_lut(y, x, idx, n, w, t):
    global bound_lut
    if bound_lut is None:
        from flag_gems.utils import libentry

        bound_lut = libentry(cache_binding=True)(bk2_lut)
    key = (x.device, n, w, t, x.data_ptr() % 32, y.data_ptr() % 32, idx.data_ptr() % 32)
    compiled = LAUNCH.get(key)
    if compiled is None:
        compiled, _ = bound_lut[(48,)](y, x, idx, n, w, t, num_stages=1)
        LAUNCH[key] = compiled
        if len(LAUNCH) > 128:
            LAUNCH.popitem(last=False)
    else:
        compiled[(48, 1, 1)](y, x, idx, n, w, t)


# Group adjacent tiles on a core. Compile out one or both boundary masks
# where the problem divides exactly, independent of the training shapes.
@triton.jit
def bk3_sweep(A, O, N: tl.constexpr, M: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    cols: tl.constexpr = tl.cdiv(M, C)
    tiles: tl.constexpr = tl.cdiv(N, R) * cols
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    for p in range(pid * tiles // cores, (pid + 1) * tiles // cores):
        i = (p // cols) * R + tl.arange(0, R)
        j = (p % cols) * C + tl.arange(0, C)
        src = A + j[:, None] * N + i[None, :]
        dst = O + i[:, None] * M + j[None, :]
        if N % R == 0 and M % C == 0:
            a = tl.load(src)
            tl.store(dst, tl.trans(a))
        elif N % R == 0:
            a = tl.load(src, j[:, None] < M, other=0.0)
            tl.store(dst, tl.trans(a), j[None, :] < M)
        elif M % C == 0:
            a = tl.load(src, i[None, :] < N, other=0.0)
            tl.store(dst, tl.trans(a), i[:, None] < N)
        else:
            a = tl.load(src, (j[:, None] < M) & (i[None, :] < N), other=0.0)
            tl.store(dst, tl.trans(a), (j[None, :] < M) & (i[:, None] < N))


BOUND = {}


def sweep(name, x, y, n, m, r, c):
    if "Auto" in name:
        name += "Bind" if 64 < m < 128 and n > m and n % 128 else "Band"
    if "Band" in name:
        if n <= 64:
            r = triton.next_power_of_2(n)
            c = min(512, 8192 // r, triton.next_power_of_2(m))
        elif m <= 64:
            c = triton.next_power_of_2(m)
            r = min(512, 8192 // c, triton.next_power_of_2(n))
        elif 64 < m < 128 and n > m:
            r, c = 64, 128
    if "Line" in name and min(n, m) <= 32:
        if n <= 32:
            c = min(512, 8192 // r, triton.next_power_of_2(m))
        else:
            r = min(512, 8192 // c, triton.next_power_of_2(n))
    kernel = bk2_slab if "Bind" in name else bk3_sweep
    grid = min(48, triton.cdiv(n, r) * triton.cdiv(m, c))
    key = (kernel, x.device, n, m, r, c, y.data_ptr() % 32, x.data_ptr() % 32)
    run = LAUNCH.get(key)
    if run is None:
        if kernel not in BOUND:
            from flag_gems.utils import libentry

            BOUND[kernel] = libentry(cache_binding=True)(kernel)
        run, _ = BOUND[kernel][(grid,)](y, x, n, m, r, c, num_stages=1)
        LAUNCH[key] = run
        if len(LAUNCH) > 128:
            LAUNCH.popitem(last=False)
    else:
        run[(grid, 1, 1)](y, x, n, m, r, c)
    HITS["sweep"] += 1
    return x
