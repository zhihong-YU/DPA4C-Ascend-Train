"""Specialize the dense FP32 path only while the optimizer is executing.
Keep the original FlagGems kernel, launch geometry, current operands and alpha.
"""

import importlib
import torch
import triton

enabled = False
ops = None
hits = 0


def dense(a, b, add, alpha, out):
    global ops, hits
    if (
        not isinstance(a, torch.Tensor)
        or a.device.type != "npu"
        or a.dtype != torch.float32
        or not a.is_contiguous()
        or a.is_neg()
        or a.ndim == 0
        or a.requires_grad
        and torch.is_grad_enabled()
        or type(alpha) not in (int, float)
        or (out is not None and out is not a)
    ):
        return
    n = a.numel()
    if not 1 < n < 2147483647:
        return
    if ops is None:
        ops = importlib.import_module("_ascend.ops.dpa4c_mul")
    if isinstance(b, torch.Tensor):
        if (
            b.device != a.device
            or b.dtype != a.dtype
            or b.is_neg()
            or not b.is_contiguous()
            or (b.ndim != 0 and b.shape != a.shape)
        ):
            return
        if out is not None and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr():
            return
    elif type(b) in (int, float):
        b = ops._scalar(a, b)
        if b.dtype != a.dtype:
            return
    else:
        return
    if out is None:
        out = torch.empty_strided(a.shape, a.stride(), dtype=a.dtype, device=a.device)
    ops._record(a, b, out, add, "physical")
    block = 8192 if n >= 262144 else 4096
    ops.dpa4c_binary_physical[(min(ops._CORES, triton.cdiv(n, block)),)](
        a, b, out, n, add, alpha, True, False, b.numel() == 1, False, block
    )
    hits += 1
    return out
