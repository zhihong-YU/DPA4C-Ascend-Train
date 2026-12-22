"""Contractions for shared-vector groups. Compute both adjoints within each program."""

import torch
from gp_rules import register


def f(a, v):
    if a.device.type == "npu":
        import tile_gems

        return tile_gems.run(a, v)
    return torch.einsum("npij,nkj->npki", a, v)


def b(a, v, d):
    if a.device.type == "npu":
        import tile_gems

        return tile_gems.run(a, v, d)
    return torch.einsum("npij,npki->nkj", a, d), torch.einsum("npki,nkj->npij", d, v)


def setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def df(ctx, d):
    a, v = ctx.saved_tensors
    dv, da = b(a, v, d)
    return da, dv


def db(ctx, u, w):
    a, v, d = ctx.saved_tensors
    if a.device.type == "npu" and not torch.is_grad_enabled():
        import tile_gems

        return tile_gems.run(a, v, d, u, w)
    dv, da = b(w, u, d)
    return da, dv, f(a, u) + f(w, v)


register("dot(Tensor a,Tensor v) -> Tensor", f, setup, df)
register("dot_force(Tensor a,Tensor v,Tensor d) -> (Tensor,Tensor)", b, setup, db)
