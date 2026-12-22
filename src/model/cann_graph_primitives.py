"""ATen-equivalent slice/select gradients using contiguous concatenation.

TorchAir 26.0's select/slice backward lowers to AI CPU ScatterElements. These
pure ATen decompositions retain first and second derivatives on AI Vector.
"""

import torch


def slice_backward(grad, input_sizes, dim, start, end, step):
    dim %= len(input_sizes)
    size = input_sizes[dim]
    start = min(size, max(0, start if start >= 0 else size + start))
    end = min(size, max(0, end if end >= 0 else size + end))
    assert step == 1, ("unsupported_strided_slice", step)
    prefix = list(input_sizes)
    prefix[dim] = start
    suffix = list(input_sizes)
    suffix[dim] = size - end
    return torch.cat((grad.new_zeros(prefix), grad, grad.new_zeros(suffix)), dim=dim)


def select_backward(grad, input_sizes, dim, index):
    dim %= len(input_sizes)
    size = input_sizes[dim]
    index = index if index >= 0 else size + index
    prefix = list(input_sizes)
    prefix[dim] = index
    suffix = list(input_sizes)
    suffix[dim] = size - index - 1
    return torch.cat((grad.new_zeros(prefix), grad.unsqueeze(dim), grad.new_zeros(suffix)), dim=dim)


def slice_scatter(x, src, dim=0, start=None, end=None, step=1):
    dim %= x.ndim
    size = x.shape[dim]
    start = 0 if start is None else start
    end = size if end is None else end
    start = min(size, max(0, start if start >= 0 else size + start))
    end = min(size, max(0, end if end >= 0 else size + end))
    assert step == 1
    return torch.cat((x.narrow(dim, 0, start), src, x.narrow(dim, end, size - end)), dim=dim)


def select_scatter(x, src, dim, index):
    dim %= x.ndim
    size = x.shape[dim]
    index = index if index >= 0 else size + index
    return torch.cat(
        (x.narrow(dim, 0, index), src.unsqueeze(dim), x.narrow(dim, index + 1, size - index - 1)),
        dim=dim,
    )


def decompositions():
    from torch._decomp import get_decompositions

    table = get_decompositions(
        [
            torch.ops.aten.silu.default,
            torch.ops.aten.silu_backward.default,
            torch.ops.aten.sinc.default,
            torch.ops.aten.softplus.default,
            torch.ops.aten.softplus_backward.default,
        ]
    )
    table.update(
        {
            torch.ops.aten.slice_backward.default: slice_backward,
            torch.ops.aten.select_backward.default: select_backward,
            torch.ops.aten.slice_scatter.default: slice_scatter,
            torch.ops.aten.select_scatter.default: select_scatter,
        }
    )
    return table
