"""Batch the independent square orthogonalizations in a single compiled call."""

import torch
from npu_compile import suspend_modes

callable_ns = None
optimized = None


def replace(src):
    anchor = "        for (rows, cols, _device, _dtype), bucket_entries in square_buckets.items():"
    assert src.count(anchor) == 1
    body = src.index(anchor)
    end = src.index("    return loss", body)
    # Keep the original square update on steps 0-3 for numerical cross-checks.
    import textwrap

    return (
        src[:body]
        + """        if _worker.step>=4:
            batch_square.run(square_buckets,lr,lr_adjust,lr_adjust_coeff,magma_scales_map)
        else:
"""
        + textwrap.indent(src[body:end], "    ")
        + src[end:]
    )


def run(buckets, lr, adjust, coeff, scores):
    import w4
    import math
    import deepmd.pt.optimizer.hybrid_muon as h

    global optimized
    assert not torch.is_grad_enabled()
    inputs = []
    plans = []
    for (r, c, device, dtype), entries in buckets.items():
        assert r == c and device.type == "npu"
        scale = coeff * math.sqrt(float(r)) if adjust <= 0 else 1.0
        blocks = []
        slices = []
        for i, (e, u, _, _) in enumerate(entries):
            assert e["batch_size"] == 1
            blocks.append(h._reshape_update_to_matrix_batch(u, 1, r, c))
            slices.append((i, 1))
        same = len(blocks) == 1 and blocks[0].is_contiguous() and blocks[0].storage_offset() == 0
        inputs.append(blocks[0] if same else torch.cat(blocks, 0))
        plans.append((entries, slices, scale))
    assert len(inputs) == 3
    if optimized is None:

        def body(*args):
            return tuple(callable_ns(v) for v in args)

        optimized = torch.compile(body, backend="npugraph_ex", fullgraph=True, dynamic=False)
    with suspend_modes():
        outputs = optimized(*inputs)
    if w4.step in (4, 5, 26, 48):
        for v, block in zip(inputs, outputs, strict=True):
            baseline = h._batched_newton_schulz_orth(v)
            assert torch.equal(baseline, block)
            w4.counts["square_group_elements"] += v.numel()
    for block, (entries, slices, scale) in zip(outputs, plans, strict=True):
        block.mul_(scale)
        for e, (start, num) in zip(entries, slices, strict=True):
            p = e[0]["param"]
            adj = scores[id(p)].view(num, 1, 1).to(block)
            delta = block[start : start + num] * adj
            p.add_(delta.reshape_as(p), alpha=-lr)
    w4.counts["square_group"] += 1
