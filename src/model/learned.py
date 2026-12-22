"""Worker-local FlagGems extensions for FP32. No shared library patches."""

import torch
import triton
import math
import time
import triton.language as tl
from collections import OrderedDict, Counter
import numpy as np

PLANS = OrderedDict()
STATS = Counter()


@triton.jit(do_not_specialize=["N"])
def cs1_compare(I, REF, BAD, N, B: tl.constexpr):
    p = tl.program_id(0)
    state = tl.full((B,), 0, tl.int32)
    for q in range(p, tl.cdiv(N, B), tl.num_programs(0)):
        a = q * B + tl.arange(0, B)
        x = tl.load(I + a, a < N, other=0)
        y = tl.load(REF + a, a < N, other=0)
        state = state | ((x != y).to(tl.int32))
    tl.store(BAD + p, tl.max(state, axis=0))


def identical(x, y):
    # Compare both halves of int64 IDs. No sampled signatures or pointer identity.
    a, b = x.view(torch.int32), y.view(torch.int32)
    blocks = min(48, triton.cdiv(a.numel(), 4096))
    bad = a.new_empty((blocks,))
    cs1_compare[(blocks,)](a, b, bad, a.numel(), 4096, num_stages=1)
    import rollcheck

    return rollcheck.watch(bad, "slot_equal")


def plan(i, m, w, local, two=False, linear=False, rotate=False, window=0):
    key = (
        i.storage_offset(),
        i.device,
        torch.npu.current_stream(i.device).npu_stream,
        i.dtype,
        i.numel(),
        m,
        w,
        local,
        linear,
        rotate,
        window,
    )
    prev = PLANS.get(key)
    if prev is not None and identical(i, prev[0]):
        if two and rotate and ("alt", key) in PLANS:
            PLANS[key], PLANS[("alt", key)] = PLANS[("alt", key)], prev
        STATS["reuse"] += 1
        return prev[1]
    alt = ("alt", key)
    spare = PLANS.get(alt) if two else None
    if spare is not None and identical(i, spare[0]):
        STATS["alt_reuse"] += 1
        return spare[1]
    t_begin = time.perf_counter()
    snap = i.clone()
    z = snap.cpu().numpy()
    if z.min() < 0 or z.max() >= m:
        raise IndexError("IndexAdd index out of bounds")
    cnt = np.bincount(z, minlength=m)
    h = int(cnt.max())
    order = np.argsort(z, kind="stable")

    def device(a):
        return torch.from_numpy(a.astype(np.int32)).to(i.device)

    result = None
    # Compact inverse map, including missing rows. Bounded temporary storage.
    r = triton.next_power_of_2(h)
    if r <= 32 and m * r <= min(4 * z.size, 2**23):
        slots = np.full(m * r, -1, np.int32)
        first = cnt.cumsum() - cnt
        rows = z[order]
        slots[rows * r + np.arange(z.size) - first[rows]] = order
        if linear and w <= 16 and (1 < r or (r == 1 and window == -4096)) and m * w * r <= 2**24:
            positions = slots.reshape(m, 1, r) * w + np.arange(w, dtype=np.int32)[None, :, None]
            if window == -4096 and w > 4:
                # Whole rows per block avoid crossing neighborhoods at odd widths.
                nrows = 1 << ((4096 // (w * r)).bit_length() - 1)
                stride = nrows * w * r
                result = try_window(positions.reshape(-1), z.size * w, r, 4096, device, stride)
            elif window:
                result = windows(positions.reshape(-1), z.size * w, r, window, device)
            if result is None:
                result = ("linear", device(positions.reshape(-1)), r)
        else:
            result = ("inverse", device(slots), r)
        t = triton.next_power_of_2(w)
        if local and r * t <= 512:
            b = 512 // (r * t)
            packed = np.pad(slots, (0, (-len(slots)) % (b * r)), constant_values=-1).reshape(
                -1, b * r
            )
            start = np.where(packed < 0, z.size, packed).min(1)
            end = packed.max(1)
            start[(end < 0) | ((end - start + 1) * w > 512)] = -1
            result = ("local", result[1], r, device(start))
            STATS["far_tiles"] += int((start < 0).sum())
    elif h >= 64 and 32 <= w <= 256:
        # Divide very long reductions into equal chunks and a second merge.
        r = 32
        chunks = (cnt + r - 1) // r
        ids = np.flatnonzero(chunks)
        q = int(chunks.sum())
        if q * r <= min(8 * z.size, 2**22) and q * w <= 2**24:
            origin = chunks.cumsum() - chunks
            first = cnt.cumsum() - cnt
            rows = z[order]
            slots = np.full(q * r, -1, np.int32)
            slots[origin[rows] * r + np.arange(z.size) - first[rows]] = order
            result = ("chunks", device(slots), r, device(ids), device(np.r_[origin[ids], q]))
    if two and prev is not None:
        PLANS[alt] = prev
        PLANS.move_to_end(alt)
    PLANS[key] = (snap, result)
    PLANS.move_to_end(key)
    while len(PLANS) > 10:
        PLANS.popitem(last=False)
    STATS["build"] += 1
    STATS["build_ms"] += 1e3 * (time.perf_counter() - t_begin)
    return result


@triton.jit(do_not_specialize=["M"])
def cs1_fold(
    X,
    Y,
    MAP,
    O,
    M,
    W: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    FIRST: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(M, B), tl.num_programs(0)):
        a = t * B + tl.arange(0, B)
        r = tl.arange(0, R)
        c = tl.arange(0, T)
        src = tl.load(MAP + a[:, None] * R + r[None, :], a[:, None] < M, other=-1)
        v = tl.load(
            Y + tl.maximum(src, 0)[:, :, None] * W + c[None, None, :],
            (src[:, :, None] >= 0) & (c[None, None, :] < W),
            other=0.0,
        )
        s = tl.sum(v, axis=1)
        p = a[:, None] * W + c[None, :]
        good = (a[:, None] < M) & (c[None, :] < W)
        if FIRST:
            tl.store(O + p, s, good)
        else:
            x = tl.load(X + p, good, other=0.0)
            tl.store(O + p, x + s, good)


@triton.jit(do_not_specialize=["N"])
def cs1_merge(X, TMP, KEYS, PTR, O, N, W: tl.constexpr, T: tl.constexpr, R: tl.constexpr):
    for a in range(tl.program_id(0), N, tl.num_programs(0)):
        dst = tl.load(KEYS + a)
        lo = tl.load(PTR + a)
        hi = tl.load(PTR + a + 1)
        c = tl.arange(0, T)
        acc = tl.full((T,), 0.0, tl.float32)
        for p in range(lo, hi, R):
            i = p + tl.arange(0, R)
            v = tl.load(
                TMP + i[:, None] * W + c[None, :], (i[:, None] < hi) & (c[None, :] < W), other=0.0
            )
            acc += tl.sum(v, axis=0)
        x = tl.load(X + dst * W + c, c < W, other=0.0)
        tl.store(O + dst * W + c, acc + x, c < W)


@triton.jit(do_not_specialize=["N"])
def cs1_unique(X, Y, MAP, O, N, W: tl.constexpr, B: tl.constexpr):
    for p in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        j = p * B + tl.arange(0, B)
        src = tl.load(MAP + j // W, j < N, other=-1)
        y = tl.load(Y + tl.maximum(src, 0) * W + j % W, (j < N) & (src >= 0), other=0.0)
        base = tl.load(X + j, j < N, other=0.0)
        tl.store(O + j, base + y, j < N)


def valid(x, dim, i):
    return (
        dim == 0
        and x.ndim > 0
        and x.device.type == "npu"
        and x.device == i.device
        and x.dtype == torch.float32
        and i.dtype in (torch.int64, torch.int32)
        and i.ndim == 1
        and all(
            t.layout == torch.strided
            and t.is_contiguous()
            and not t.is_neg()
            and 0 < t.numel() < 2**29
            for t in (i, x)
        )
    )


def fold(name, x, dim, i, y, *, alpha=1):
    if not valid(x, dim, i) or not (
        y.device == x.device
        and y.dtype == x.dtype
        and y.layout == torch.strided
        and y.is_contiguous()
        and not y.is_neg()
        and y.shape == (i.numel(), *x.shape[1:])
        and 0 < y.numel() < 2**29
        and type(alpha) == int
        and alpha == 1
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return
    m = x.size(0)
    w = x.numel() // m
    n = i.numel()
    if not (8192 <= n <= 2**22 and m <= 2**22 and 1 <= w <= 256):
        return
    if not (
        ("Nine" in name and 4 < w <= 16 and n >= 8 * m)
        or ("Tiny" in name and w <= 4 and n >= 8 * m)
        or ("Slim" in name and w <= 16)
        or ("Solo" in name and 2 <= w <= 4 and m >= n)
        or ("Wide" in name and w > 16 and n >= 8 * m)
        or ("Hot" in name and w >= 32 and n < 8 * m)
    ):
        return
    if ("VecOnly" in name or "Multi" in name) and w == 1:
        return
    if "Tile" in name:
        raise ValueError("Disabled local gather trial after UB fault")
    window = (4096 if "Deep" in name else 2048) if "Window" in name else 0
    if "Flex" in name:
        window = -window
    if "Nine" in name and 4 < w <= 16:
        window = 4096 if "Flat" in name else -4096
    if "Solo" in name and m >= n and w <= 4:
        window = -4096
    if "Ahead" in name:
        result = deferred(i, m, w, window)
    else:
        result = plan(i, m, w, False, "Dual" in name, "Map" in name, "Swap" in name, window)
    if result is None:
        return
    kind, slots, r, *extra = result
    t = triton.next_power_of_2(w)
    if r * t > 4096 or (w <= 16 and "Tiny" not in name and "Slim" not in name and r != 1):
        return
    STATS[f"{kind}.{w}.{r}"] += 1
    if kind == "window":
        start, size, count, far, alt, stride = extra
        b = size // r
        step = stride // r
        o = torch.empty_like(x)
        bk3_window[(min(48, triton.cdiv(x.numel(), step)),)](
            x, y, slots, start, o, x.numel(), b, r, step, num_stages=1
        )
        if count:
            bk3_patch[(count,)](x, y, alt, far, o, x.numel(), b, r, step, num_stages=1)
    elif kind == "linear":
        o = torch.empty_like(x)
        b = (4096 if "Big" in name else 2048) // r
        bk2_linear[(min(48, triton.cdiv(x.numel(), b)),)](
            x, y, slots, o, x.numel(), b, r, num_stages=1
        )
    elif kind == "local":
        b = 512 // (r * t)
        o = torch.empty_like(x)
        cs1_local[(min(48, triton.cdiv(m, b)),)](
            x, y, slots, extra[0], o, m, n, w, r, t, b, 512, num_stages=1
        )
    elif kind == "inverse":
        o = torch.empty_like(x)
        if "Dense" in name and 16 < w <= 256 and r * t <= 4096:
            ir1_dense[(min(48, m),)](x, y, slots, o, m, w, r, t, num_stages=1)
            STATS["dense"] += 1
        elif "Last" in name and 1 < r <= 32 and w <= 16:
            b = 2048 // r
            cs1_inner[(min(48, triton.cdiv(x.numel(), b)),)](
                x, y, slots, o, x.numel(), w, r, b, num_stages=1
            )
            STATS["inner"] += 1
        elif r == 1:
            cs1_unique[(48,)](x, y, slots, o, x.numel(), w, 2048, num_stages=1)
        else:
            b = max(1, min(64, 4096 // (r * t)))
            cs1_fold[(min(48, triton.cdiv(m, b)),)](
                x, y, slots, o, m, w, r, t, b, False, num_stages=1
            )
    else:
        ids, ptr = extra
        q = slots.numel() // r
        tmp = x.new_empty((q, w))
        o = x.clone()
        cs1_fold[(min(48, q),)](x, y, slots, tmp, q, w, r, t, 1, True, num_stages=1)
        cs1_merge[(min(48, ids.numel()),)](x, tmp, ids, ptr, o, ids.numel(), w, t, 16, num_stages=1)
    return o


@triton.jit(do_not_specialize=["N", "M"])
def cs1_take(X, I, O, ERR, N, M, W: tl.constexpr, T: tl.constexpr, R: tl.constexpr):
    p = tl.program_id(0)
    bad = tl.full((R,), 0, tl.int32)
    for k in range(p, tl.cdiv(N, R), tl.num_programs(0)):
        i = k * R + tl.arange(0, R)
        j = tl.arange(0, T)
        raw = tl.load(I + i, i < N, other=0)
        ok = (raw >= 0) & (raw < M)
        bad = bad | (~ok).to(tl.int32)
        row = tl.where(ok, raw, 0).to(tl.int32)
        mask = (i[:, None] < N) & (j[None, :] < W)
        data = tl.load(X + row[:, None] * W + j[None, :], mask, other=0.0)
        tl.store(O + i[:, None] * W + j[None, :], data, mask)
    tl.store(ERR + p, tl.max(bad, axis=0))


def take(name, x, dim, i):
    if not valid(x, dim, i):
        return
    n = i.numel()
    w = x.numel() // x.size(0)
    if not (n >= 8192 and 1 < w <= 256 and n * w < (2**28 if "Huge" in name else 2**24)):
        return
    if "Pick" in name and w <= 16:
        result = span_pick(x, i)
        if result is not None:
            return result
    if "Mid" in name and w < 32:
        return
    t = triton.next_power_of_2(w)
    r = min(512, (4096 if ("Deep" in name or "Bulk" in name) else 1024) // t)
    out = x.new_empty((n, *x.shape[1:]))
    blocks = min(48, triton.cdiv(n, r))
    bad = i.new_empty((blocks,), dtype=torch.int32)
    if "Bits" in name and i.dtype == torch.int64:
        cs1_words[(blocks,)](x, i.view(torch.int32), out, bad, n, x.size(0), w, t, r, num_stages=1)
    else:
        cs1_take[(blocks,)](x, i, out, bad, n, x.size(0), w, t, r, num_stages=1)
    import rollcheck

    if not rollcheck.watch(bad, "take_bounds"):
        raise IndexError("index_select out of bounds")
    STATS["take." + str(w)] += 1
    return out


@triton.jit(do_not_specialize=["N"])
def cs1_span(X, O, N, S: tl.constexpr, W: tl.constexpr, R: tl.constexpr, T: tl.constexpr):
    # Read only the valid storage interval ending at the last source column.
    lane = tl.arange(0, T)
    idx = tl.where(lane < R * W, (lane // W) * S + lane % W, 0).to(tl.int32)
    for p in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        row = p * R
        pos = row * S + lane
        x = tl.load(X + pos, (pos < (N - 1) * S + W) & (lane < (R - 1) * S + W), other=0.0)
        v = tl.gather(x, idx, axis=0)
        j = row * W + lane
        tl.store(O + j, v, (lane < R * W) & (j < N * W))


@triton.jit(do_not_specialize=["N"])
def cs1_lane(X, O, N, S: tl.constexpr, W: tl.constexpr, T: tl.constexpr):
    i = tl.arange(0, T)
    for p in range(tl.program_id(0), tl.cdiv(N * W, T), tl.num_programs(0)):
        j = p * T + i
        x = tl.load(X + (j // W) * S + j % W, j < N * W, other=0.0)
        tl.store(O + j, x, j < N * W)


def pack(name, x, y, non_blocking=False):
    if (
        non_blocking
        or not torch.is_tensor(y)
        or x.device.type != "npu"
        or x.device != y.device
        or x.dtype != torch.float32
        or x.dtype != y.dtype
        or x.layout != torch.strided
        or y.layout != torch.strided
        or x.shape != y.shape
        or x.ndim < 2
        or not x.is_contiguous()
        or x.numel() <= 0
        or x.is_neg()
        or y.is_neg()
        or torch._C._overlaps(x, y)
    ):
        return
    n = x.size(0)
    w = x.numel() // n
    s = y.stride(0)
    if not (
        n >= 4096
        and 1 < w <= 16
        and w < s <= 512
        and n * s < 2**28
        and all(d == 1 or u == v for d, u, v in zip(x.shape[1:], x.stride()[1:], y.stride()[1:]))
    ):
        return
    if "Span" in name:
        cs1_span[(48,)](y, x, n, s, w, 8192 // s, 8192, num_stages=1)
    else:
        cs1_lane[(48,)](y, x, n, s, w, 2048, num_stages=1)
    STATS["pack." + str(w)] += 1
    return x


# Cache only the compiled executable for the same device, launch metadata and
# pointer alignment. Every call supplies current tensors, including its fresh output.
PAIRS = OrderedDict()


def fire(kernel, a, b, z, n, plus, t):
    grid = (min(48, triton.cdiv(n, t)),)
    key = (a.device, n, plus, t, tuple(x.data_ptr() % 32 for x in (a, b, z)))
    cached = PAIRS.get(key)
    if cached is None:
        compiled, _ = kernel[grid](a, b, z, n, plus, t, num_stages=1)
        PAIRS[key] = compiled
        if len(PAIRS) > 128:
            PAIRS.popitem(last=False)
    else:
        cached[(grid[0], 1, 1)](a, b, z, n, plus, t)


@triton.jit(do_not_specialize=["M", "N"])
def cs1_local(
    X,
    Y,
    MAP,
    START,
    O,
    M,
    N,
    W: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    B: tl.constexpr,
    L: tl.constexpr,
):
    lane = tl.arange(0, L)
    for p in range(tl.program_id(0), tl.cdiv(M, B), tl.num_programs(0)):
        first = tl.load(START + p)
        row = p * B + lane // (T * R)
        col = lane % T
        slot = tl.load(MAP + p * (B * R) + lane // T, row < M, other=-1)
        ok = (row < M) & (slot >= 0) & (col < W)
        if first >= 0:
            # Span proof includes all mapped valid lanes. Mask end-of-storage padding.
            addr = first * W + lane
            v = tl.load(Y + addr, addr < N * W, other=0.0)
            take = tl.where(ok, (slot - first) * W + col, 0).to(tl.int32)
            val = tl.where(ok, tl.gather(v, take, axis=0), 0.0)
        else:
            val = tl.load(Y + tl.where(ok, slot * W + col, 0), ok, other=0.0)
        total = tl.sum(tl.reshape(val, (B, R, T)), axis=1)
        i = p * B + tl.arange(0, B)
        j = tl.arange(0, T)
        idx = i[:, None] * W + j[None, :]
        mask = (i[:, None] < M) & (j[None, :] < W)
        base = tl.load(X + idx, mask, other=0.0)
        tl.store(O + idx, base + total, mask)


@triton.jit(do_not_specialize=["N", "M"])
def cs1_words(X, I, O, ERR, N, M, W: tl.constexpr, T: tl.constexpr, R: tl.constexpr):
    p = tl.program_id(0)
    bad = tl.full((R,), 0, tl.int32)
    for k in range(p, tl.cdiv(N, R), tl.num_programs(0)):
        i = k * R + tl.arange(0, R)
        j = tl.arange(0, T)
        lo = tl.load(I + 2 * i, i < N, other=0)
        hi = tl.load(I + 2 * i + 1, i < N, other=0)
        ok = (lo >= 0) & (lo < M) & (hi == 0)
        bad = bad | (~ok).to(tl.int32)
        row = tl.where(ok, lo, 0)
        mask = (i[:, None] < N) & (j[None, :] < W)
        data = tl.load(X + row[:, None] * W + j[None, :], mask, other=0.0)
        tl.store(O + i[:, None] * W + j[None, :], data, mask)
    tl.store(ERR + p, tl.max(bad, axis=0))


@triton.jit(do_not_specialize=["N"])
def cs1_inner(X, Y, MAP, O, N, W: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
    for bid in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        z = bid * B + tl.arange(0, B)
        k = tl.arange(0, R)
        src = tl.load(MAP + (z[:, None] // W) * R + k[None, :], z[:, None] < N, other=-1)
        idx = tl.maximum(src, 0) * W + z[:, None] % W
        value = tl.load(Y + idx, src >= 0, other=0.0)
        total = tl.sum(value, axis=1)
        base = tl.load(X + z, z < N, other=0.0)
        tl.store(O + z, base + total, z < N)


@triton.jit(do_not_specialize=["N"])
def bk2_linear(X, Y, ADDR, O, N, B: tl.constexpr, R: tl.constexpr):
    # Each destination owns R padded source addresses, contiguous in the map.
    a = tl.arange(0, B * R)
    for p in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        j = p * (B * R) + a
        idx = tl.load(ADDR + j, j < N * R, other=-1)
        source = tl.load(Y + tl.maximum(idx, 0), idx >= 0, other=0.0)
        v = tl.sum(tl.reshape(source, (B, R)), axis=1)
        k = p * B + tl.arange(0, B)
        x = tl.load(X + k, k < N, other=0.0)
        tl.store(O + k, x + v, k < N)


# A flat scalar table, built once per verified index pattern. Every entry
# passed to gather, including padding, is in [0,T). No address arithmetic
# inside the local permutation. Outlying tiles use a separate global kernel.
def windows(addr, n, r, t, device):
    plan = try_window(addr, n, r, abs(t), device, abs(t))
    if plan is None and t < 0 and addr.size <= 2**23:
        # A contiguous tile of scalar outputs may straddle two groups.
        # Halve the number of destination slots, keep the source window.
        plan = try_window(addr, n, r, -t, device, (-t) // 2)
    return plan


def try_window(addr, n, r, t, device, stride):
    if n < t:
        return
    size = addr.size
    a = np.pad(addr, (0, (-size) % stride), constant_values=-1).reshape(-1, stride)
    if stride < t:
        a = np.pad(a, ((0, 0), (0, t - stride)), constant_values=-1)
    lo = np.where(a < 0, n, a).min(axis=1)
    start = np.minimum(lo, n - t)
    far = np.flatnonzero(a.max(axis=1) - start >= t - 1)
    if far.size > max(2, len(a) // 10):
        return
    rel = np.where(a < 0, t - 1, a - start[:, None])
    rel[far] = t - 1
    assert 0 <= start.min() and start.max() + t <= n
    assert rel.min() >= 0 and rel.max() < t and a.max() < n
    alt = a[far].copy()
    alt[alt < 0] = -1
    STATS["far"] += len(far)
    STATS["tiles"] += len(a)
    return (
        "window",
        device(rel.reshape(-1)),
        r,
        device(start),
        t,
        len(far),
        device(far) if len(far) else None,
        device(alt.reshape(-1)) if len(far) else None,
        stride,
    )


@triton.jit(do_not_specialize=["N"])
def bk3_window(X, Y, MAP, START, O, N, B: tl.constexpr, R: tl.constexpr, STEP: tl.constexpr):
    a = tl.arange(0, B * R)
    for p in range(tl.program_id(0), tl.cdiv(N, STEP), tl.num_programs(0)):
        off = tl.load(START + p)
        idx = tl.load(MAP + p * (B * R) + a)
        values = tl.load(Y + off + a)
        v = tl.gather(values, idx, axis=0)
        val = tl.where(idx < B * R - 1, v, 0.0)
        if R == 1:
            total = val
        else:
            total = tl.sum(tl.reshape(val, (B, R)), axis=1)
        i = p * STEP + tl.arange(0, B)
        ok = (i < N) & (tl.arange(0, B) < STEP)
        base = tl.load(X + i, ok, other=0.0)
        tl.store(O + i, base + total, ok)


@triton.jit(do_not_specialize=["N"])
def bk3_patch(X, Y, MAP, IDS, O, N, B: tl.constexpr, R: tl.constexpr, STEP: tl.constexpr):
    p = tl.program_id(0)
    tile = tl.load(IDS + p)
    a = tl.arange(0, B * R)
    idx = tl.load(MAP + p * (B * R) + a)
    values = tl.load(Y + tl.maximum(idx, 0), idx >= 0, other=0.0)
    if R == 1:
        total = values
    else:
        total = tl.sum(tl.reshape(values, (B, R)), axis=1)
    i = tile * STEP + tl.arange(0, B)
    ok = (i < N) & (tl.arange(0, B) < STEP)
    base = tl.load(X + i, ok, other=0.0)
    tl.store(O + i, base + total, ok)


# Restricted to the FX-owned, newly materialized remainder results. Each
# has only read-only consumers. The ordinary operator always validates i.
PENDING = {}
ACTIVE = {}


def context(i):
    return i.device, torch.npu.current_stream(i.device).npu_stream, i.dtype, i.numel()


def enqueue(i, site):
    if i.ndim != 1 or not i.is_contiguous() or i.dtype not in (torch.int32, torch.int64):
        return
    key = context(i) + (site,)
    ref = ACTIVE.get(key)
    check = None
    if ref is not None:
        src = i.view(torch.int32)
        blocks = min(48, triton.cdiv(src.numel(), 4096))
        bad = src.new_empty((blocks,))
        cs1_compare[(blocks,)](src, ref[0].view(torch.int32), bad, src.numel(), 4096, num_stages=1)
        import rollcheck

        if rollcheck.active is not None:
            check = (None, None, bad)
            PENDING[key] = (i, i._version, ref, check)
            STATS["enqueued"] += 1
            return
        cpu = bad.to("cpu", non_blocking=True)
        done = torch.npu.Event()
        done.record(torch.npu.current_stream(i.device))
        check = (done, cpu, bad)
        STATS["enqueued"] += 1
    PENDING[key] = (i, i._version, ref, check)


def deferred(i, m, w, window):
    for site in range(2):
        key = context(i) + (site,)
        record = PENDING.get(key)
        if record is None or record[0] is not i:
            continue
        _, version, ref, check = PENDING.pop(key)
        if check is not None and ref[2:] == (m, w, window) and version == i._version:
            done, cpu, bad = check
            if done is None:
                import rollcheck

                assert rollcheck.active is not None
                rollcheck.watch(bad, "pending_equal")
                STATS["prefetched"] += 1
                return ref[1]
            if done.query():
                STATS["ready"] += 1
            done.synchronize()
            if not any(cpu.tolist()):
                STATS["prefetched"] += 1
                return ref[1]
        # New pattern, mutated tensor, or new destination shape.
        snap = i.clone()
        result = plan(snap, m, w, False, True, True, True, window)
        ACTIVE[key] = (snap, result, m, w, window)
        STATS["refresh"] += 1
        return result
    STATS["ordinary"] += 1
    return plan(i, m, w, False, True, True, True, window)


@triton.jit(do_not_specialize=["M"])
def ir1_dense(X, Y, MAP, O, M, W: tl.constexpr, R: tl.constexpr, T: tl.constexpr):
    # One destination row per reduction. No padded column is read or written.
    j = tl.arange(0, T)
    k = tl.arange(0, R)
    for row in range(tl.program_id(0), M, tl.num_programs(0)):
        src = tl.load(MAP + row * R + k)
        y = tl.load(
            Y + tl.maximum(0, src)[:, None] * W + j[None, :],
            (src[:, None] >= 0) & (j[None, :] < W),
            other=0.0,
        )
        q = row * W + j
        base = tl.load(X + q, j < W, other=0.0)
        tl.store(O + q, base + tl.sum(y, axis=0), j < W)


# Indexed reads with locally ordered, possibly non-unique positions.
# Independent cache from IndexAdd. Verify every index word before table reuse.
TAKES = OrderedDict()


def span_pick(x, i):
    n = i.numel()
    m = x.size(0)
    w = x.numel() // m
    if not (1 < w <= 16 and 8192 <= n and n * w <= 2**23 and x.numel() >= 4096):
        return
    key = context(i) + (m, w)
    cached = TAKES.get(key)
    if cached is None or not identical(i, cached[0]):
        snap = i.clone()
        ids = snap.cpu().numpy()
        if ids.min() < 0 or ids.max() >= m:
            raise IndexError("IndexSelect index out of bounds")
        a = (ids.astype(np.int32)[:, None] * w + np.arange(w, dtype=np.int32)).reshape(-1)

        def dev(v):
            return torch.from_numpy(v.astype(np.int32)).to(i.device)

        # A valid position at the end of a window requires no sentinel as
        # there is no reduction. Reuse the stricter shared planner anyway.
        meta = try_window(a, x.numel(), 1, 4096, dev, 2048)
        TAKES[key] = (snap, meta)
        TAKES.move_to_end(key)
        while len(TAKES) > 2:
            TAKES.popitem(last=False)
        STATS["pick_build"] += 1
    else:
        meta = cached[1]
        STATS["pick_hit"] += 1
    if meta is None:
        return
    _, rel, _, starts, t, count, far, alt, step = meta
    out = x.new_empty((n, *x.shape[1:]))
    ir1_pick[(min(48, triton.cdiv(n * w, step)),)](
        x, rel, starts, out, n * w, t, step, num_stages=1
    )
    if count:
        ir1_far[(count,)](x, alt, far, out, n * w, t, step, num_stages=1)
    STATS["pick." + str(w)] += 1
    return out


@triton.jit(do_not_specialize=["N"])
def ir1_pick(X, I, S, O, N, T: tl.constexpr, STEP: tl.constexpr):
    j = tl.arange(0, T)
    for p in range(tl.program_id(0), tl.cdiv(N, STEP), tl.num_programs(0)):
        start = tl.load(S + p)
        src = tl.load(X + start + j)
        idx = tl.load(I + p * T + j)
        v = tl.gather(src, idx, axis=0)
        tl.store(O + p * STEP + j, v, (j < STEP) & (p * STEP + j < N))


@triton.jit(do_not_specialize=["N"])
def ir1_far(X, I, F, O, N, T: tl.constexpr, STEP: tl.constexpr):
    p = tl.program_id(0)
    tile = tl.load(F + p)
    j = tl.arange(0, STEP)
    idx = tl.load(I + p * T + j)
    ok = tile * STEP + j < N
    tl.store(O + tile * STEP + j, tl.load(X + tl.maximum(0, idx), ok, other=0.0), ok)
