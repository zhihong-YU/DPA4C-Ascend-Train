"""Scoped extensions for the FlagGems Ascend dispatcher. Rebind inputs on every call."""

import torch
import triton
import importlib
import os
import json
import triton.language as tl
from flag_gems.utils import libentry
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import index_legacy


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["N"])
def bp9_pair(X, Y, O, N, PLUS: tl.constexpr, T: tl.constexpr):
    for p in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        i = p * T + tl.arange(0, T)
        x = tl.load(X + i, i < N, other=0.0)
        y = tl.load(Y + i, i < N, other=0.0)
        z = x + y if PLUS else x * y
        tl.store(O + i, z, i < N)


@triton.jit(do_not_specialize=["N", "M"])
def bp9_rows(X, I, Y, BAD, N, M, W: tl.constexpr, B: tl.constexpr, R: tl.constexpr):
    pid = tl.program_id(0)
    if pid > 0:
        err = tl.full((R,), 0, tl.int32)
        for p in range(pid - 1, tl.cdiv(N, R), tl.num_programs(0) - 1):
            row = p * R + tl.arange(0, R)
            col = tl.arange(0, B)
            raw = tl.load(I + row, row < N, other=0)
            ok = (raw >= 0) & (raw < M)
            err = err | (~ok).to(tl.int32)
            dst = tl.where(ok, raw, 0).to(tl.int32)
            mask = (row[:, None] < N) & (col[None, :] < W)
            val = tl.load(Y + row[:, None] * W + col[None, :], mask, other=0.0)
            tl.atomic_add(X + dst[:, None] * W + col[None, :], val, mask=mask, sem="relaxed")
        tl.store(BAD + pid - 1, tl.max(err, axis=0))


def index(name, x, dim, i, y, *, alpha=1):
    if (
        x.device.type != "npu"
        or x.device != i.device
        or x.device != y.device
        or not x.ndim
        or dim != 0
    ):
        return
    if x.dtype != y.dtype or i.dtype not in (torch.int32, torch.int64) or i.ndim != 1:
        return
    if not (
        0 < i.numel() < 2**29
        and 0 < x.numel() < 2**29
        and 0 < y.numel() < 2**29
        and y.shape == (i.numel(), *x.shape[1:])
    ):
        return
    if torch.are_deterministic_algorithms_enabled() or type(alpha) != int or alpha != 1:
        return
    if any(t.layout != torch.strided or t.is_neg() for t in (x, y, i)) or not (
        x.is_contiguous() and i.is_contiguous()
    ):
        return
    if "Int" in name and x.dtype == torch.int64 and x.ndim == 1 and i.numel() >= 8192:
        return index_legacy.run("ac", x, dim, i, y)
    if x.dtype != torch.float32:
        return
    n = i.numel()
    w = x.numel() // x.size(0)
    if (
        "Flip" in name
        and y.ndim == 2
        and y.stride(0) == 1
        and (x.shape[0] >= n or "Both" in name)
        and y.numel() >= 2**26
    ):
        return index_legacy.run("i" if "Alt" in name else "h", x, dim, i, y)
    if not y.is_contiguous() or w > 1024:
        return
    # The independent narrow-row filter must not enable the old atomic fallback.
    if "Vec" in name and "VecOnly" not in name and w <= 32:
        b = triton.next_power_of_2(w)
        r = min(256, 2048 // b)
        blocks = min(48, triton.cdiv(n, r))
        bad = i.new_empty((blocks,), dtype=torch.int32)
        out = x.clone()
        bp9_rows[(blocks + 1,)](out, i, y, bad, n, x.size(0), w, b, r, num_stages=1)
        if any(bad.cpu().tolist()):
            raise IndexError("index outside first dimension")
        return out
    if "Ids" in name:
        ids = importlib.import_module("_ascend.ops.gn3").checked(i, x.size(0))
        out = x.clone()
        mod = importlib.import_module("_ascend.ops.gn2i")
        mod.gn2_stripes[(min(48, n) + 1,)](
            out, ids, y, n, alpha, w, triton.next_power_of_2(w), 4, num_stages=1
        )
        return out


@contextmanager
def install(name, outdir, record):
    import flag_gems

    name, _, mode = name.partition("ZZ")
    import ir3_ops as ext
    import ir4_ops as four

    if mode.startswith("Suite"):
        mode = four.MODE
    extra = mode
    mode = "CIOLPW"
    active = mode not in ("Base", "Unit", "")
    cv = importlib.import_module("_ascend.ops.cv8")
    route = cv.route
    mods = [
        importlib.import_module("_ascend.ops.dpa4c_mul"),
        importlib.import_module(flag_gems.FULL_CONFIG_BY_FUNC["add"][0][1].__module__),
    ]
    original = [m._binary for m in mods]
    hits = Counter()
    step = "Step" in name
    block = "Block" in name
    point = "Point" in name
    import direct

    def binary(a, b, add=False, alpha=1, out=None):
        if direct.enabled:
            z = direct.dense(a, b, add, alpha, out)
            if z is not None:
                return z
        if extra != "Base":
            ans = four.apply(extra, a, b, add, alpha, out)
            if ans is not None:
                return ans
        if active:
            ans = ext.apply(mode, a, b, add, alpha, out)
            if ans is not None:
                return ans
        if (
            out is None
            and isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and (
                (step and ((a.ndim == 1 and a.stride(0) > 1) or (b.ndim == 1 and b.stride(0) > 1)))
                or (
                    point
                    and a.ndim >= 3
                    and a.ndim == b.ndim
                    and (a.stride(-1) > 1 or b.stride(-1) > 1)
                )
                or (
                    block
                    and not add
                    and a.ndim == 4
                    and b.ndim == 4
                    and (not a.stride(3) or not b.stride(3))
                )
            )
        ):
            ans = basic.pair(name, a, b, add, alpha, out)
            if ans is not None:
                return ans
        if "Duo" in name and (
            out is None
            and type(alpha) in (int, float)
            and alpha == 1
            and isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.dtype == b.dtype == torch.float32
            and a.device.type == "npu"
            and a.device == b.device
            and a.layout == b.layout == torch.strided
            and a.is_contiguous()
            and b.is_contiguous()
            and a.shape == b.shape
            and not a.is_neg()
            and not b.is_neg()
            and 0 < a.numel() < 2**30
        ):
            z = torch.empty_strided(a.shape, a.stride(), device=a.device, dtype=a.dtype)
            t = 4096 if "Mini" in name or a.numel() < 262144 else 8192
            if "Bind" in name:
                learned.fire(bp9_pair, a, b, z, a.numel(), add, t)
            else:
                bp9_pair[(min(48, triton.cdiv(a.numel(), t)),)](
                    a, b, z, a.numel(), add, t, num_stages=1
                )
            if record:
                hits["add" if add else "mul"] += 1
            return z
        return original[1 if add else 0](a, b, add=add, alpha=alpha, out=out)

    import learned
    import basic

    def dispatch(g, k, x, *a, **kw):
        if k == "index_add" and x.ndim == 2 and x.stride() == (0, 0):
            import moments

            z = moments.apply(x, *a, **kw)
            if z is not None:
                return z
        if k in ("neg", "div.Tensor"):
            import shifted

            ans = shifted.run(k, x, a, kw, record)
            if ans is not None:
                return ans
        if k == "sum.dim_IntList" and g == "6":
            import sumxyz

            special = sumxyz.apply(x, a, kw, record)
            if special is not None:
                return special
        if k == "index_add" and any(t in name for t in ("Tiny", "Slim", "Solo", "Wide", "Hot")):
            if record:
                hits[
                    "arg "
                    + str(
                        (
                            x.dtype,
                            tuple(x.shape),
                            a[0],
                            a[1].storage_offset(),
                            a[1].dtype,
                            a[1].numel(),
                            a[2].stride(),
                            kw,
                            torch.are_deterministic_algorithms_enabled(),
                        )
                    )
                ] += 1
            v = learned.fold(name, x, *a, **kw)
            if v is not None:
                return v
        if k == "index_select" and "Take" in name:
            v = learned.take(name, x, *a, **kw)
            if v is not None:
                return v
        if k == "copy_" and ("Weave" in name or "Slab" in name):
            v = basic.copy(name, x, *a, **kw)
            if v is not None:
                return v
        if k == "copy_" and ("Span" in name or "Lane" in name):
            v = learned.pack(name, x, *a, **kw)
            if v is not None:
                return v
        if k == "copy_" and "Move" in name:
            value = move(name, x, *a, **kw)
            if value is not None:
                if record:
                    hits["copy " + str(tuple(x.shape)) + " " + str(a[0].stride())] += 1
                return value
        if k == "index_add":
            value = index(name, x, *a, **kw)
            if value is not None:
                if record:
                    hits["idx " + str(x.dtype) + " " + str(tuple(x.shape))] += 1
                return value
        return route(g, k, x, *a, **kw)

    try:
        if any(z in name for z in ("Duo", "Step", "Block", "Point")):
            for m in mods:
                m._binary = binary
        cv.route = dispatch
        import bounded
        import launchcache
        import rollcheck

        with rollcheck.install(outdir), bounded.install(outdir), launchcache.scope(outdir):
            yield
    finally:
        cv.route = route
        for m, f in zip(mods, original):
            m._binary = f
        (Path(outdir) / "fast-hits.json").write_text(
            json.dumps(
                dict(
                    name=name,
                    choice=extra,
                    ir4=four.HITS,
                    hits=hits,
                    learned=learned.STATS,
                    basic=basic.HITS,
                    ir3=ext.HITS,
                )
            )
        )


@triton.jit(do_not_specialize=["N"])
def bp9_repeat_words(X, O, N, P: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    # Preserve both words of each INT64 value. Single varying axis, all other strides zero.
    lane = tl.arange(0, B)
    pos = (lane // (2 * D) % P) * 2 + lane % 2
    expanded = tl.load(X + pos)
    for p in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        j = p * B + lane
        tl.store(O + j, expanded, j < N)


@triton.jit(do_not_specialize=["N", "S"])
def bp9_pack(X, O, N, S, W: tl.constexpr, T: tl.constexpr, R: tl.constexpr):
    for p in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        i = p * R + tl.arange(0, R)
        j = tl.arange(0, T)
        mask = (i[:, None] < N) & (j[None, :] < W)
        v = tl.load(X + i[:, None] * S + j[None, :], mask, other=0.0)
        tl.store(O + i[:, None] * W + j[None, :], v, mask)


def move(name, x, y, non_blocking=False):
    if (
        non_blocking
        or not torch.is_tensor(y)
        or x.device.type != "npu"
        or x.device != y.device
        or x.dtype != y.dtype
        or x.layout != torch.strided
        or y.layout != torch.strided
        or x.shape != y.shape
        or x.ndim < 2
        or not x.is_contiguous()
        or not 0 < x.numel() < 2**29
        or x.is_neg()
        or y.is_neg()
        or torch._C._overlaps(x, y)
    ):
        return
    n = x.numel()
    if y.is_contiguous():
        if x.ndim == 3 and x.dtype in (torch.float32, torch.int32, torch.int64):
            cv = importlib.import_module("_ascend.ops.cv8")
            cv.cv8_flat[(min(48, triton.cdiv(n, 4096)),)](y, x, n, 4096, num_stages=1)
            return x
        return
    if x.dtype == torch.int64:
        axes = [d for d, s in enumerate(y.stride()) if s and y.shape[d] > 1]
        if len(axes) != 1 or y.stride(axes[0]) != 1:
            return
        d = axes[0]
        period = x.size(d)
        inner = x.stride(d)
        if 4096 % (2 * period * inner):
            return
        src = y.as_strided((period,), (1,)).view(torch.int32)
        dst = x.view(-1).view(torch.int32)
        bp9_repeat_words[(min(48, triton.cdiv(2 * n, 4096)),)](
            src, dst, n * 2, period, inner, 4096, num_stages=1
        )
        return x
    if x.dtype == torch.float32 and "Gap" in name:
        w = n // x.size(0)
        s = y.stride(0)
        if not (
            1 < w <= 256
            and s > w
            and s * x.size(0) < 2**29
            and all(
                d == 1 or u == v for d, u, v in zip(x.shape[1:], x.stride()[1:], y.stride()[1:])
            )
        ):
            return
        t = triton.next_power_of_2(w)
        r = min(256, 4096 // t)
        bp9_pack[(min(48, triton.cdiv(x.size(0), r)),)](y, x, x.size(0), s, w, t, r, num_stages=1)
        return x
