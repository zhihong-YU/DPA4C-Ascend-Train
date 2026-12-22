"""FlagGems Ascend pointwise kernel for the combined SiLU first and force gradient."""

import torch
import triton
import triton.language as tl
from pool_gems import cores, torch_device_fn


@triton.jit
def cd1_silu_vjp(Z, X, S, B, O, N, T: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        j = i * T + tl.arange(0, T)
        z = tl.load(Z + j, j < N, other=0.0)
        x = tl.load(X + j, j < N, other=0.0)
        s = tl.load(S + j, j < N, other=0.0)
        b = tl.load(B + j, j < N, other=0.0)
        tl.store(O + j, ((1.0 - s) * s) * (z * x) + (b + z * s), j < N)


def combine(z, x, s, b):
    if not 0 < x.numel() < 2**31 - 2048 or any(
        t.dtype != torch.float32
        or t.device != x.device
        or t.shape != x.shape
        or not t.is_contiguous()
        for t in (z, x, s, b)
    ):
        return None
    out = torch.empty_like(x)
    with torch_device_fn.device(x.device):
        cd1_silu_vjp[(min(cores, triton.cdiv(x.numel(), 2048)),)](
            z, x, s, b, out, x.numel(), 2048, enable_fp_fusion=False, num_stages=1
        )
    return out
