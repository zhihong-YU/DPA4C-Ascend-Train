"""Vectorize contiguous three-coordinate reductions in the private cv8 backend."""

import triton
import torch
import importlib
import triton.language as tl
from edge_rules import counts


@triton.jit
def cv8_xyzsum(X, Y, N, B: tl.constexpr):
    for t in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        i = t * B + tl.arange(0, B)
        j = t * 3 * B + tl.arange(0, 4 * B)
        data = tl.load(X + j, j < 3 * N, other=0.0)
        lane = 3 * tl.arange(0, B)
        x = tl.gather(data, lane, axis=0)
        y = tl.gather(data, lane + 1, axis=0)
        z = tl.gather(data, lane + 2, axis=0)
        tl.store(Y + i, (x + y) + z, i < N)


def apply(x, args, kw, record):
    if (
        not args
        or len(args) > 2
        or set(kw) - {"keepdim", "dtype"}
        or kw.get("dtype") not in (None, torch.float32)
    ):
        return
    axis = args[0]
    if not axis or len(axis) != 1 or not x.ndim or axis[0] not in (-1, x.ndim - 1):
        return
    if (
        x.device.type != "npu"
        or x.layout != torch.strided
        or x.is_neg()
        or not x.is_contiguous()
        or x.dtype != torch.float32
        or x.size(-1) != 3
        or not 6144 <= x.numel() < 2**30
    ):
        return
    keep = args[1] if len(args) > 1 else kw.get("keepdim", False)
    n = x.numel() // 3
    y = x.new_empty((*x.shape[:-1], 1) if keep else x.shape[:-1])
    from pool_gems import cores

    with torch.npu.device(x.device):
        cv8_xyzsum[(min(cores, triton.cdiv(n, 1024)),)](
            x, y, n, 1024, num_stages=1, enable_fp_fusion=False
        )
        if record:
            key = "xyzsum_" + str(n)
            if not counts[key]:
                with torch._C.DisableTorchFunction():
                    cv = importlib.import_module("_ascend.ops.cv8")
                    out = torch.empty_like(y)
                    cv.cv8_rowsum[(min(48, triton.cdiv(n, 128)),)](
                        x, out, n, 3, 4, 128, num_stages=1
                    )
                    ref, got = out.cpu(), y.cpu()
                    counts[key + "_max"] = float((ref - got).abs().max())
                    counts[key + "_ne_count"] = int((ref != got).sum())
                    assert torch.isfinite(got).all()
                    tol = x.cpu().abs().sum(-1).reshape_as(ref) * 1e-6 + 1e-15
                    assert bool(((ref - got).abs() <= tol).all())
            counts[key] += 1
    return y
