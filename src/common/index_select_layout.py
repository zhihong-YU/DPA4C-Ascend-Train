"""CANN diagnostic: keep channel index_select's backward reduction on axis zero."""

from collections import Counter
import torch
from torch.overrides import TorchFunctionMode


class IndexSelectLayout(TorchFunctionMode):
    def __init__(self, variant="native"):
        self.variant = variant
        self.record = False
        self.cases = {}
        self.calls = Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if getattr(func, "__name__", "") == "index_select":
            x = args[0] if args else kw.get("input")
            dim = args[1] if len(args) > 1 else kw.get("dim")
            idx = args[2] if len(args) > 2 else kw.get("index")
            if (
                isinstance(x, torch.Tensor)
                and x.device.type == "npu"
                and x.ndim == 2
                and dim in [1, -1]
                and x.dtype == torch.float32
                and kw.get("out") is None
            ):
                self.calls[self.variant] += 1
                if self.record:
                    key = str((tuple(x.shape), tuple(x.stride()), tuple(idx.shape)))
                    if key not in self.cases:
                        self.cases[key] = dict(
                            input_shape=list(x.shape),
                            input_stride=list(x.stride()),
                            indices=idx.detach().cpu().tolist(),
                            index_dtype=str(idx.dtype),
                        )
                if self.variant == "axis0":
                    return (
                        x.transpose(0, 1)
                        .contiguous()
                        .index_select(0, idx)
                        .transpose(0, 1)
                        .contiguous()
                    )
                if self.variant == "int32":
                    return x.index_select(dim, idx.to(torch.int32))
        return func(*args, **kw)
