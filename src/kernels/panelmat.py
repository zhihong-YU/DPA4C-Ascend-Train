"""Batch-first packing for contiguous N-axis matrices. Bound every input by logical strides."""

import torch
import triton
import triton.language as tl


@triton.jit
def dpa4c_batchfirst(
    X, Y, N, K: tl.constexpr, M: tl.constexpr, SA: tl.constexpr, SB: tl.constexpr, T: tl.constexpr
):
    plane = tl.arange(0, K * M)
    word = (plane // M) * SA + (plane % M) * SB
    for i in range(tl.program_id(0), N // T, tl.num_programs(0)):
        row = i * T + tl.arange(0, T)
        v = tl.load(X + word[:, None] + row[None, :])
        tl.store(Y + row[:, None] * (K * M) + plane[None, :], tl.trans(v))


def dense(x):
    if x.is_contiguous():
        return x
    if (
        x.ndim == 3
        and x.stride(0) == 1
        and x.size(0) == 77824
        and x.size(1) * x.size(2) in (8, 16, 64, 256)
        and x.layout == torch.strided
        and x.dtype == torch.float32
        and not x.is_neg()
    ):
        n, k, m = x.shape
        if all(0 <= s <= 2**22 for s in x.stride()):
            from pool_gems import cores

            with torch.npu.device(x.device):
                t = {256: 32, 64: 128}.get(k * m, 256)
                assert n % t == 0
                y = x.new_empty(x.shape)
                dpa4c_batchfirst[(cores,)](
                    x, y, n, k, m, x.stride(1), x.stride(2), t, num_stages=1, enable_fp_fusion=False
                )
                return y
    return x.contiguous()
