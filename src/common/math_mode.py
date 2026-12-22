"""Numeric contract for the matrix engine."""

import torch
import triton
import triton.language as tl


@triton.jit
def hfword(x):
    u = x.to(tl.int32, bitcast=True)
    v = (u + 2048) & (-4096)
    q = tl.where((u & 2139095040) == 2139095040, u, v)
    return q.to(tl.float32, bitcast=True)


def ref_hf(x):
    u = x.float().contiguous().view(torch.int32)
    v = (u + 2048) & (-4096)
    return torch.where((u & 2139095040) == 2139095040, u, v).view(torch.float32).double()


MATMUL_HF32 = True
