"""Bind only compiled kernels. The caller still supplies every pointer, scalar and current stream."""

import torch
import triton
import collections
import json
from pathlib import Path
from contextlib import contextmanager
from triton.runtime.jit import JITFunction

_ALLOWED = {"num_stages", "enable_fp_fusion", "num_warps"}
_PREFIX = (
    "ir3_",
    "cv8_",
    "dpa4c_",
    "bk2_",
    "op9_",
    "bk3_",
    "gn3_",
    "bp9_",
    "gp_exact_",
    "gc_exact",
    "pool_angular_",
    "sf_",
    "rm_",
    "tl8_",
    "gp_chain",
    "gp_flat",
    "gp_waves",
)


@contextmanager
def scope(out):
    cache = {}
    hits = collections.Counter()
    prev = JITFunction.run

    def run(fn, *args, grid, warmup, **kw):
        if (
            warmup
            or type(grid) != tuple
            or not 1 <= len(grid) <= 3
            or fn.pre_run_hooks
            or not fn.__name__.startswith(_PREFIX)
            or len(args) != len(fn.arg_names)
            or not _ALLOWED.issuperset(kw)
            or not args
            or type(args[0]) is not torch.Tensor
        ):
            return prev(fn, *args, grid=grid, warmup=warmup, **kw)
        sig = []
        for v in args:
            t = type(v)
            if t is torch.Tensor:
                sig.append((v.dtype, v.device, v.data_ptr() % 512))
            elif t in (int, bool):
                sig.append((t, v))
            elif t is float:
                sig.append((t, v.hex()))
            else:
                return prev(fn, *args, grid=grid, warmup=warmup, **kw)
        key = (fn, grid, tuple(sig), tuple(kw.items()))
        item = cache.get(key)
        if item is None:
            compiled = prev(fn, *args, grid=grid, warmup=warmup, **kw)
            if len(cache) < 4096 and compiled is not None and hasattr(compiled, "run"):
                cache[key] = (compiled, compiled[(grid + (1, 1))[:3]])
            return compiled
        kernel, runner = item
        runner(*args)
        hits[fn.__name__] += 1
        return kernel

    try:
        JITFunction.run = run
        yield
    finally:
        JITFunction.run = prev
        (Path(out) / "launchcache.json").write_text(json.dumps(dict(size=len(cache), hits=hits)))
