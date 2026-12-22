"""Keep both innermost strides explicit on gapped destinations."""

import torch


def register(core):
    core.KEYS["M"] = core.KEYS["Y"]
    delegate = core.route

    def dispatch(g, k, x, *args, **kwargs):
        if g != "M":
            return delegate(g, k, x, *args, **kwargs)
        if x.ndim < 2 or x.size(-1) <= 1 or x.stride(-1) == 1:
            return delegate("Y", k, x, *args, **kwargs)
        y = args[0]
        if (
            not torch.is_tensor(y)
            or (args[1] if len(args) > 1 else kwargs.get("non_blocking", False))
            or x.device.type != "npu"
            or x.device != y.device
            or x.dtype not in (torch.float32, torch.int32, torch.int64)
            or y.dtype != x.dtype
            or x.layout != torch.strided
            or y.layout != torch.strided
            or not 0 < x.numel() < 2**30
            or x.ndim > 6
            or x.shape != y.shape
            or torch._C._overlaps(x, y)
        ):
            return None
        span = 1
        for size, stride in sorted(zip(x.shape, x.stride()), key=lambda z: z[1]):
            if size > 1:
                if stride < span:
                    return None
                span += stride * (size - 1)
        top = max(span, 1 + sum((n - 1) * d for n, d in zip(y.shape, y.stride())))
        if top >= 2**30 or min(y.stride()) < 0:
            return None
        cp = core.mod("cv8copy")
        cp.strided_copy[cp.grid(x.numel(), x.device)](
            y,
            x,
            x.numel(),
            tuple(x.shape),
            tuple(y.stride()),
            tuple(x.stride()),
            x.ndim,
            0,
            max(top, x.numel() + 1024) >= 2**24,
            False,
            False,
            1024,
            num_warps=4,
            num_stages=1,
        )
        return x

    core.route = dispatch
