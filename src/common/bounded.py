"""Worker-local FlagGems op9 extension. Check all row indices before dereferencing,
sanitize invalid index words before gathering and raise at the end of this read-only
gather region, before delivering any outputs. No device-derived index cache."""

import torch
import triton
import importlib
import json
import threading
import triton.language as tl
from contextlib import contextmanager
from collections import Counter
from pathlib import Path


@triton.jit(do_not_specialize=["N", "LIMIT"])
def op9_clean_ids(I, O, BAD, N, LIMIT, PAIR: tl.constexpr, R: tl.constexpr):
    pid = tl.program_id(0)
    err = tl.full((R,), 0, tl.int32)
    lane = tl.arange(0, R)
    if PAIR:
        limit = tl.where(lane % 2 == 0, LIMIT, 1)
    else:
        limit = LIMIT + lane * 0
    for p in range(pid, tl.cdiv(N, R), tl.num_programs(0)):
        j = p * R + lane
        raw = tl.load(I + j, j < N, other=0)
        ok = (raw >= 0) & (raw < limit)
        err = err | ((~ok).to(tl.int32))
        tl.store(O + j, tl.where(ok, raw, 0), j < N)
    tl.store(BAD + pid, tl.max(err, axis=0))


def test(device):
    checked = {}
    for dtype in (torch.int64, torch.int32):
        groups = [[0, 2, 3, 3, 1], [0, -1, 2], [0, 4]]
        if dtype == torch.int64:
            groups.extend([[2**32 + 1], [-(2**32) + 2], [2**63 - 1]])
        for k, values in enumerate(groups):
            x = torch.tensor(values, device=device, dtype=dtype)
            y = torch.empty_like(x)
            pair = dtype == torch.int64
            bad = torch.empty(48, device=device, dtype=torch.int32)
            a, b = (x.view(torch.int32), y.view(torch.int32)) if pair else (x, y)
            op9_clean_ids[(48,)](a, b, bad, a.numel(), 4, pair, 2048, num_stages=1)
            v = y.cpu().tolist()
            assert bool(any(bad.cpu().tolist())) == (k != 0)
            assert all(0 <= z < 4 for z in v) and (k != 0 or v == values)
        checked[str(dtype)] = len(groups)
    return checked


state = threading.local()
counts = Counter()


def gather(x, dim, i):
    if (
        dim != 0
        or not x.ndim
        or x.device.type != "npu"
        or i.device != x.device
        or x.layout != torch.strided
        or i.layout != torch.strided
        or i.ndim != 1
        or not x.is_contiguous()
        or not i.is_contiguous()
        or not 0 < x.numel() < 2**30
        or not i.numel()
        or x.is_neg()
        or i.is_neg()
        or x.dtype not in (torch.float32, torch.int32, torch.int64)
        or i.dtype not in (torch.int32, torch.int64)
    ):
        return
    n, w = i.numel(), x.numel() // x.size(0)
    if (w > 1 and n * w >= 2**24) or (4 < w < 32) or w > 2048 or n * w >= 2**30:
        return
    buf, pos = state.active
    if pos >= buf.shape[0] or buf.device != x.device:
        return
    out = x.new_empty((n, *x.shape[1:]))
    t = triton.next_power_of_2(w)

    pair = i.dtype == torch.int64
    if pair and (n >= 2**29 or i.stride(0) != 1):
        return
    words = i.view(torch.int32) if pair else i
    op = importlib.import_module("_ascend.ops.op9")
    valid = torch.empty_like(i)
    clean = valid.view(torch.int32) if pair else valid
    op9_clean_ids[(48,)](words, clean, buf[pos], words.numel(), x.size(0), pair, 2048, num_stages=1)
    if w >= 32:
        op.op9_select_rows[(min(48, n),)](x, valid, out, n, w, t, num_stages=1)
    else:
        op.op9_select_cols[(min(48, triton.cdiv(n, 1024)),)](
            x, valid, out, n, w, 1024, num_stages=1
        )
    state.active = (buf, pos + 1)
    counts[n, w, str(x.dtype)] += 1
    return out


@contextmanager
def region(anchor):
    prev = getattr(state, "active", None)
    if not hasattr(state, "tests"):
        with torch._C.DisableTorchFunction():
            state.tests = test(anchor.device)
            import w4

            (w4.out / "bounds-check.json").write_text(json.dumps(state.tests))
    with torch._C.DisableTorchFunction():
        state.active = (anchor.new_empty((64, 48), dtype=torch.int32), 0)
    try:
        yield
        buf, pos = state.active
        if pos:
            with torch._C.DisableTorchFunction():
                if buf[:pos].cpu().numpy().any():
                    raise IndexError("index_select: index out of range")
    finally:
        state.active = prev


@contextmanager
def install(out):
    op = importlib.import_module("_ascend.ops.op9")
    import rollcheck

    old = op.indexed
    orig = rollcheck.guard_gather(old)

    def indexed(g, x, dim, i, *args, **kw):
        if g == "S" and not args and not kw and getattr(state, "active", None) is not None:
            ans = gather(x, dim, i)
            if ans is not None:
                return ans
        return orig(g, x, dim, i, *args, **kw)

    try:
        op.indexed = indexed
        yield
    finally:
        op.indexed = old
        (Path(out) / "bounded.json").write_text(json.dumps({str(k): v for k, v in counts.items()}))
