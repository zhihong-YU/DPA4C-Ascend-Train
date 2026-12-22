from collections import Counter

HITS = Counter()
import triton
import torch
import ir3_ops as prev
import triton.language as tl
from collections import OrderedDict

MODE = "Base"
RUN = OrderedDict()


@triton.jit(do_not_specialize=["N"])
def ir4_rows(
    A,
    B,
    O,
    N,
    W: tl.constexpr,
    S: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    TRANS: tl.constexpr,
):
    j = tl.arange(0, C)
    for p in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = p * R + tl.arange(0, R)
        ok = (i[:, None] < N) & (j[None, :] < W)
        if TRANS:
            x = tl.trans(
                tl.load(
                    A + j[:, None] * S + i[None, :], (j[:, None] < W) & (i[None, :] < N), other=0.0
                )
            )
        else:
            x = tl.load(A + i[:, None] * S + j[None, :], ok, other=0.0)
        y = tl.load(B + i, i < N, other=0.0)
        tl.store(O + i[:, None] * W + j[None, :], x * y[:, None], ok)


@triton.jit(do_not_specialize=["N"])
def ir4_matrix(
    A, B, O, N, W: tl.constexpr, S: tl.constexpr, L: tl.constexpr, R: tl.constexpr, C: tl.constexpr
):
    tiles = tl.cdiv(W, C)
    for p in range(tl.program_id(0), tl.cdiv(N, R) * tiles, tl.num_programs(0)):
        j = p % tiles * C + tl.arange(0, C)
        i = p // tiles * R + tl.arange(0, R)
        ok = (i[:, None] < N) & (j[None, :] < W)
        x = tl.load(A + i[:, None] * S + j[None, :], ok, other=0.0)
        y = tl.load(B + j[:, None] * L + i[None, :], (j[:, None] < W) & (i[None, :] < N), other=0.0)
        tl.store(O + i[:, None] * W + j[None, :], x + tl.trans(y), ok)


def dense(a, b, add, out, n, split):
    if out is not None and (out is not a or torch._C._overlaps(a, b)):
        return
    z = a if out is a else torch.empty_like(a)
    t = 8192
    grid = min(48, (n + t - 1) // t)
    key = (a.device, n, add, split, a.data_ptr() % 32, b.data_ptr() % 32, z.data_ptr() % 32)
    run = RUN.get(key)
    if run is None:
        fn = prev.ir3_flat
        if fn not in prev.BIND:
            from flag_gems.utils import libentry

            prev.BIND[fn] = libentry(cache_binding=True)(fn)
        kernel, _ = prev.BIND[fn][(grid,)](a, b, z, n, add, t, split, num_stages=1)
        RUN[key] = kernel[(grid, 1, 1)]
        if len(RUN) > 192:
            RUN.popitem(last=False)
    else:
        run(a, b, z, n, add, t, split)
    HITS["flat.add" if add else "flat.mul"] += 1
    return z


def apply(mode, a, b, add=False, alpha=1, out=None):
    if (
        type(alpha) not in (int, float)
        or alpha != 1
        or not isinstance(a, torch.Tensor)
        or a.dtype != torch.float32
        or not isinstance(b, torch.Tensor)
        or b.dtype != torch.float32
        or a.device.type != "npu"
        or a.device != b.device
        or a.layout != torch.strided
        or b.layout != torch.strided
        or a.is_neg()
        or b.is_neg()
    ):
        return
    n = a.numel()
    if (
        ("F" in mode or "U" in mode)
        and 8192 <= n < 2**29
        and a.is_contiguous()
        and b.is_contiguous()
        and a.shape == b.shape
    ):
        return dense(a, b, add, out, n, "F" in mode)
    if out is not None or a.ndim != b.ndim:
        return
    if "G" in mode and a.ndim == 1 and a.shape == b.shape and 8192 <= n < 2**29:
        if a.is_contiguous():
            a, b = b, a
        s = a.stride(0)
        if not (2 <= s <= 16 and n * s < 2**30 and b.is_contiguous()):
            return
        import basic

        z = torch.empty_like(b)
        prev.launch(basic.bk2_hop, a, b, z, n, triton.cdiv(n, 8192 // s), s, 8192, add, False)
        HITS["gather"] += 1
        return z
    if a.ndim != 2 or a.size(0) != b.size(0) or a.size(0) < 4096:
        return
    if not add and a.size(1) == 1:
        a, b = b, a
    if add and a.stride(0) == 1:
        a, b = b, a
    m, w = a.shape
    s, l = a.stride()
    if not (2 <= w <= 1024 and m * w < 2**29):
        return
    if add:
        if not (
            a.shape == b.shape
            and l == 1
            and s >= w
            and b.stride(0) == 1
            and b.stride(1) >= m
            and m * s < 2**30
            and w * b.stride(1) < 2**30
        ):
            return
        r, c = (128, 32) if "M" in mode else (64, 64)
        z = torch.empty_like(a, memory_format=torch.contiguous_format)
        prev.launch(
            ir4_matrix, a, b, z, m, triton.cdiv(m, r) * triton.cdiv(w, c), w, s, b.stride(1), r, c
        )
        HITS["matrix"] += 1
    else:
        if b.size(1) != 1 or not b.is_contiguous() or w > 64:
            return
        trans = s == 1 and l >= m and l * w < 2**30
        if not (trans or (s >= w and l == 1 and s * m < 2**30 and "B" in mode)):
            return
        c = triton.next_power_of_2(w)
        r = (8192 if "M" in mode else 4096) // c
        z = torch.empty_like(a, memory_format=torch.contiguous_format)
        prev.launch(ir4_rows, a, b, z, m, triton.cdiv(m, r), w, l if trans else s, r, c, trans)
        HITS["column" if trans else "rows"] += 1
    return z
