"""Decode the fresh nonzero positions in frame-major, dst-major, src-major order."""

import torch
import triton
import triton.language as tl


@triton.jit
def gp_edgeids(I, X, Y, N, B: tl.constexpr):
    for t in range(tl.program_id(0), tl.cdiv(N + 2, B), tl.num_programs(0)):
        lane = t * B + tl.arange(0, B)
        word = tl.load(I + lane, lane < N, other=0).to(tl.int32)
        dst = word >> 4
        src = ((word >> 8) << 4) + (word & 15)
        tl.store(X + lane, src.to(tl.int64), lane < N + 2)
        tl.store(X + (N + 2) + lane, dst.to(tl.int64), lane < N + 2)
        tl.store(Y + lane, lane < N, lane < N + 2)


def fresh(keep):
    import edge_rules

    size = keep.numel()
    assert keep.dtype == torch.int64 and keep.is_contiguous() and size < 2**29
    idx = keep.new_empty((2, size + 2))
    mask = keep.new_empty((size + 2,), dtype=torch.bool)
    with torch.npu.device(keep.device):
        gp_edgeids[(48,)](keep, idx, mask, size, 2048, num_stages=1)
    edge_rules.counts["fresh_edges"] += 1
    return idx, mask
