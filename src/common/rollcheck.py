"""End-of-region index validation for the fixed-input training workload.
Report changes before using a loss or committing updates. No input-derived plan is silently trusted.
"""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import torch
import json
import inspect
import importlib

active = None
totals = Counter()


def watch(bad, tag):
    if active is None:
        return not any(bad.cpu().tolist())
    assert (
        bad.ndim == 1 and bad.is_contiguous() and bad.dtype == torch.int32 and 0 < bad.numel() <= 48
    )
    active.append((bad, tag))
    return True


def check(items):
    if not items:
        return
    with torch._C.DisableTorchFunction(), torch.no_grad():
        flat = torch.cat([x for x, k in items], 0)
        v = flat.cpu().numpy()
        if v.any():
            pos = 0
            for i, (x, k) in enumerate(items):
                if v[pos : pos + x.numel()].any():
                    raise IndexError("fixed-input validation failed at " + str((k, i)))
                pos += x.numel()
            raise RuntimeError("malformed index status")
    totals.update(k for x, k in items)
    totals["regions"] += 1


@contextmanager
def region():
    global active
    assert active is None
    group = []
    try:
        active = group
        yield group
    finally:
        active = None
    check(group)


def clean(i, m):
    import bounded

    assert (
        i.ndim == 1
        and i.dtype in (torch.int32, torch.int64)
        and i.is_contiguous()
        and i.stride(0) == 1
    )
    assert 0 < m < 2**30 and 0 < i.numel() < 2**29 and not i.is_neg()
    pair = i.dtype == torch.int64
    src = i.view(torch.int32) if pair else i
    valid = torch.empty_like(i)
    out = valid.view(torch.int32) if pair else valid
    bad = src.new_empty((48,), dtype=torch.int32)
    bounded.op9_clean_ids[(48,)](src, out, bad, src.numel(), m, pair, 2048, num_stages=1)
    if not watch(bad, "scatter_bounds"):
        raise IndexError("index_add outside bounds")
    return valid


@contextmanager
def install(out):
    # Worker-local driver. Keep the current FG implementation, replace only pre-launch checking
    # with the full-width integer cleaner. Invalid rows cannot reach a Triton pointer.
    mod = importlib.import_module("_ascend.ops.gn2i")
    raw = mod.index
    s = inspect.getsource(raw)
    t = "m._assert_index_in_bounds(i, x.size(0))"
    assert s.count(t) == 1
    ns = dict(raw.__globals__, _roll=clean)
    exec(s.replace(t, "i=_roll(i,x.size(0))"), ns)
    deferred = ns["index"]

    def guarded(*a, **kw):
        return (deferred if active is not None else raw)(*a, **kw)

    try:
        cv8x = importlib.import_module("_ascend.ops.cv8x")
        final = cv8x.original
        text = inspect.getsource(final)
        check = "m._assert_index_in_bounds(idx,x.shape[0])"
        assert final.__name__ == "route" and text.count(check) == 2
        scope = dict(final.__globals__, _clean=clean)
        exec(text.replace(check, "idx=_clean(idx,x.shape[0])"), scope)
        late = scope["route"]

        def fixed(*a, **kw):
            return (late if active is not None else final)(*a, **kw)

        cv8x.original = fixed
        mod.index = guarded
        yield
    finally:
        mod.index = raw
        cv8x.original = final
        Path(out, "end-checks.json").write_text(json.dumps(dict(totals), indent=2))


def guard_gather(raw):
    s = inspect.getsource(raw)
    t = "m._assert_index_in_bounds(idx, x.size(0))"
    assert s.count(t) == 2
    ns = dict(raw.__globals__, _roll=clean)
    exec(s.replace(t, "idx=_roll(idx,x.size(0))"), ns)
    deferred = ns["indexed"]

    def wrapper(*a, **kw):
        return (deferred if active is not None else raw)(*a, **kw)

    return wrapper
