"""Explicit, autograd-visible CPU FP64 compatibility bridge; no dtype relaxation.

This bring-up mode includes Python routing and CPU/device transfers in timings.
It is not an all-NPU implementation. Unsupported FP32 operations fail normally.
"""

from collections import Counter
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map, tree_flatten


class PrecisionBridge(TorchFunctionMode):
    def __init__(self, device="npu:0"):
        self.device = torch.device(device)
        self.counts = Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        name = getattr(func, "__name__", str(func))
        # Do not rewrite autograd endpoints or explicit host/output operations.
        if name in {
            "grad",
            "backward",
            "cpu",
            "numpy",
            "__get__",
            "__repr__",
            "__str__",
            "item",
            "tolist",
            "size",
            "dim",
            "numel",
            "is_floating_point",
        }:
            return func(*args, **kwargs)
        ts = [v for v in tree_flatten((args, kwargs))[0] if isinstance(v, torch.Tensor)]
        if name == "double" and ts:
            self.counts["double_to_cpu"] += 1
            return args[0].cpu().double(**kwargs)
        if name == "to" and args and isinstance(args[0], torch.Tensor):
            x = args[0]
            dtype = kwargs.get("dtype")
            device = kwargs.get("device")
            for v in args[1:]:
                if isinstance(v, torch.dtype):
                    dtype = v
                elif isinstance(v, (str, torch.device)):
                    device = v
                elif isinstance(v, torch.Tensor):
                    dtype, device = v.dtype, v.device
            dtype = dtype or x.dtype
            if dtype == torch.float64:
                self.counts["fp64_cast_cpu"] += 1
                return x.to(device="cpu", dtype=dtype, copy=kwargs.get("copy", False))
            if x.dtype == torch.float64 and dtype == torch.float32 and device is None:
                self.counts["fp64_to_fp32_npu"] += 1
                return x.to(dtype=dtype).to(self.device)
            return func(*args, **kwargs)
        if name == "searchsorted" and "side" in kwargs:
            # torch_npu 2.10/CANN9.0 ignores side='right'; equivalent right=True works.
            side = kwargs.pop("side")
            if kwargs.get("right", False) and side == "left":
                raise ValueError("inconsistent right=True and side=left")
            kwargs["right"] = side == "right"
            self.counts["searchsorted_side_to_right"] += 1
        double = kwargs.get("dtype") == torch.float64 or any(t.dtype == torch.float64 for t in ts)
        if double:
            self.counts["cpu_fp64:" + name] += 1

            def host(v):
                return v.cpu() if isinstance(v, torch.Tensor) else v

            args = tree_map(host, args)
            kwargs = tree_map(host, kwargs)
            if "device" in kwargs:
                kwargs["device"] = "cpu"
        elif any(t.device.type == "npu" for t in ts):

            def npu(v):
                if isinstance(v, torch.Tensor) and v.device.type == "cpu":
                    self.counts["mixed_to_npu"] += 1
                    return v.to(self.device)
                return v

            args = tree_map(npu, args)
            kwargs = tree_map(npu, kwargs)
        return func(*args, **kwargs)


def move_model(model, device="npu:0"):
    # Module._apply preserves parameters and buffers; FP64 buffers stay exact on CPU.
    return model._apply(lambda x: x.cpu() if x.dtype == torch.float64 else x.to(device))
