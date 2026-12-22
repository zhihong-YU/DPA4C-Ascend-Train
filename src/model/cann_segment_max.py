"""Model-scoped GE converter for row-uniform axis-0 scatter amax.

The FX installer asserts the index is broadcast with stride(1)==0. The original
ATen operator and its autograd formula are retained for force/weight derivatives.
TensorScatterMax includes the initial tensor and preserves empty destinations.
"""

import torch

_REGISTERED = False


def register_segment_max():
    global _REGISTERED
    if _REGISTERED:
        return
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge import DataType

    @register_fx_node_ge_converter(torch.ops.aten.scatter_reduce.two)
    def converter(self, dim, index, src, reduce, *, include_self=True, meta_outputs=None):
        assert dim == 0 and reduce == "amax" and include_self
        # index is E x C, broadcasting one row index over all C channels.
        rows = ge.GatherV2(
            index, ge.Const(0, dtype=DataType.DT_INT64), ge.Const(1, dtype=DataType.DT_INT64)
        )
        rows = ge.Unsqueeze(rows, axes=[1])
        return ge.TensorScatterMax(self, rows, src)

    @register_fx_node_ge_converter(torch.ops.aten.amax.default)
    def amax_converter(self, dim=(), keepdim=False, meta_outputs=None):
        axes = list(dim) if dim else list(range(self.rank))
        return ge.ReduceMax(self, axes, keep_dims=keepdim)

    _REGISTERED = True
