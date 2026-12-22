"""Accumulate half-input baddbmm in FP32 and restore its original output dtype.
Used only around HybridMuon; network and optimizer state dtypes remain unchanged.
"""

import torch
from torch.overrides import TorchFunctionMode


class OptimizerCompatibility(TorchFunctionMode):
    def __init__(self):
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if (
            getattr(func, "__name__", "") == "baddbmm"
            and args[0].device.type == "npu"
            and args[0].dtype in (torch.float16, torch.bfloat16)
        ):
            assert "out" not in kw
            self.calls += 1
            return func(*(x.float() for x in args[:3]), **kw).to(args[0].dtype)
        return func(*args, **kw)
