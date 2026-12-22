"""Save the 11 disjoint fit blocks and concatenate their live higher-order cotangents."""

import torch
from gp_rules import register, ops
from partition_fit import WIDTHS
from edge_rules import counts


def views(x):
    assert x.shape == (77824, sum(WIDTHS))
    start = 0
    outputs = []
    for w in WIDTHS:
        outputs.append(x.narrow(1, start, w))
        start += w
    return tuple(outputs)


def save(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.reference = inputs[0].device


def grad(ctx, *deltas):
    assert len(deltas) == len(WIDTHS)
    live = []
    for d, w in zip(deltas, WIDTHS, strict=True):
        if d is None:
            d = torch.zeros((77824, w), device=ctx.reference, dtype=torch.float32)
        assert d.shape == (77824, w) and d.dtype == torch.float32
        live.append(d)
    # In this backend, concatenating a transposed 4-column block directly
    # can corrupt its gradient. Check the complete adjoint against CPU once.
    out = torch.cat([z.contiguous() for z in live], 1)
    if not counts["fit_join"]:
        with torch._C.DisableTorchFunction(), torch.no_grad():
            expected = torch.cat([v.cpu() for v in live], dim=1)
            got = out.cpu()
            for p, (q, r) in enumerate(zip(views(got), views(expected), strict=True)):
                if not torch.equal(q, r):
                    raise RuntimeError((p, live[p].stride(), (q - r).abs().max().item()))
            counts["fit_join_checked"] = out.numel()
    counts["fit_join"] += 1
    return out


register("pieces(Tensor x)->(" + ",".join("Tensor" for _ in WIDTHS) + ")", views, save, grad)
