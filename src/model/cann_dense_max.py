"""Exact row-segment amax using unique slots and a regular dense amax.

The width E handles every possible row occupancy, including duplicate indices.
The initial tensor is an extra slot, retaining empty-row and tie semantics.
This correctness-first variant uses O(N*E*C) temporary memory.
"""

import torch


def scatter_max_dense(base, dim, index, src, reduce, *, include_self=True):
    assert index.shape[1] == 1 or index.stride(1) == 0
    assert (
        dim == 0
        and reduce == "amax"
        and include_self
        and base.ndim == 2
        and src.shape == index.shape
    )
    n, c = base.shape
    e = src.shape[0]
    if e == 0:
        return base.clone()
    rows = index[:, 0].long()
    order = torch.argsort(rows)
    ones = torch.ones(e, device=src.device, dtype=torch.int32)
    counts = torch.zeros(n, device=src.device, dtype=torch.int32).index_add(0, rows, ones)
    starts = counts.cumsum(0, dtype=torch.int32) - counts
    sorted_rows = rows.index_select(0, order)
    sorted_positions = torch.arange(e, device=src.device, dtype=torch.int32) - starts.index_select(
        0, sorted_rows
    )
    positions = torch.zeros(e, device=src.device, dtype=torch.int32).index_add(
        0, order, sorted_positions
    )
    linear = rows * e + positions.long()
    dense = torch.zeros((n * e, c), device=src.device, dtype=src.dtype).index_add(0, linear, src)
    valid = torch.zeros(n * e, device=src.device, dtype=torch.int32).index_add(0, linear, ones) > 0
    dense = torch.where(valid[:, None], dense, torch.full_like(dense, float("-inf"))).reshape(
        n, e, c
    )
    return torch.cat((dense, base[:, None, :]), dim=1).amax(dim=1)


def decompositions():
    from cann_graph_primitives import decompositions as common

    table = common()
    table[torch.ops.aten.scatter_reduce.two] = scatter_max_dense
    return table
