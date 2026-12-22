"""Use NT storage for a small live right factor. Preserve the algorithm and shape."""

import torch
from edge_rules import counts


def right(a, w, section):
    if a.device.type != "npu" or torch.is_grad_enabled():
        return torch.mm(a, w)
    assert a.ndim == w.ndim == 2 and a.device == w.device
    assert a.dtype == w.dtype == torch.float32 and (not torch.npu.matmul.allow_hf32)
    assert a.size(0) == 1108994 and w.shape in ((344, 132), (132, 344), (688, 16))
    rhs = w.t().contiguous().t()
    v = torch.mm(a, rhs)
    k = "right_" + section
    if not counts[k]:
        with torch._C.DisableTorchFunction(), torch.no_grad():
            true = torch.mm(a, w)
            for x, y in zip(true.chunk(32), v.chunk(32)):
                assert torch.equal(x, y), section
            counts["right_verified_" + section] = v.numel()
            counts["right_initial_" + section] = w.stride(0)
    counts[k] += 1
    return v
