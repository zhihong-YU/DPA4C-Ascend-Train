"""Fitting layers with a contiguous 384-column bias, SiLU, optional residual and paired force VJP."""

import torch
import triton
import operator
import triton.language as tl
from edge_rules import counts
from gp_rules import register, ops
from pool_gems import cores
from gateptr import load_2d, store_2d

TILE = 8


@triton.jit
def dpa4c_fit_value(U, B, R, X, Y, N, H: tl.constexpr, M: tl.constexpr, RES: tl.constexpr):
    bias = load_2d(B, 1, 0, 1, H, H)
    for t in range(tl.program_id(0), tl.cdiv(N, M), tl.num_programs(0)):
        x = load_2d(U, N, t * M, M, H, H) + bias
        s = 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))
        y = x * s
        if RES:
            y = y + load_2d(R, N, t * M, M, H, H)
        store_2d(X, x, N, t * M, M, H, H)
        store_2d(Y, y, N, t * M, M, H, H)


@triton.jit
def dpa4c_fit_grad(X, Z, B, O, N, T: tl.constexpr):
    for t in range(tl.program_id(0), N // T, tl.num_programs(0)):
        off = t * T + tl.arange(0, T)
        x = tl.load(X + off)
        b = tl.load(B + off)
        z = tl.load(Z + off)
        s = 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))
        tl.store(O + off, ((1.0 - s) * s) * (z * x) + (b + z * s))


def plain(x, r):
    s = x.sigmoid()
    return x * s if r is None else x * s + r


def value(u, b, r):
    if u.device.type != "npu":
        x = u + b
        return x, plain(x, r), x.new_empty(()).expand_as(x)
    assert u.shape == (77824, 1, 384) and b.numel() == 384 and b.shape[-1] == 384
    assert r is None or r.shape == u.shape
    assert all(
        t.dtype == torch.float32 and t.device == u.device and t.is_contiguous()
        for t in (u, b, r)
        if t is not None
    )
    x, y = torch.empty_like(u), torch.empty_like(u)
    dpa4c_fit_value[(cores,)](
        u,
        b,
        u if r is None else r,
        x,
        y,
        77824,
        384,
        TILE,
        r is not None,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if counts["fit_384"] < 3:
        with torch.no_grad(), torch._C.DisableTorchFunction():
            reference = u + b
            assert torch.equal(x, reference)
            expected = plain(reference, r)
            eq = torch.equal(y, expected)
            if not eq:
                err = float((y - expected).abs().max().cpu())
                assert err < 1e-6, err
                counts["fit_abs_nano"] = max(counts["fit_abs_nano"], round(err * 1e9))
            counts["fit_verify"] += y.numel()
    counts["fit_384"] += 1
    return x, y, x.new_empty(()).expand_as(x)


def setup(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(output[0])
    ctx.bias = inputs[1].shape
    ctx.residual = inputs[2] is not None


def adjoint(ctx, dx, z, b):
    (x,) = ctx.saved_tensors

    def full():
        if z is None:
            return b
        s = x.sigmoid()
        base = z * s
        return ((1.0 - s) * s) * (z * x) + (base if b is None else b + base)

    if z is not None and b is not None and x.device.type == "npu" and not torch.is_grad_enabled():
        assert (
            x.dtype == z.dtype == b.dtype == torch.float32
            and x.shape == z.shape == b.shape
            and x.numel() % 4096 == 0
        )
        v = torch.empty_like(x)
        dpa4c_fit_grad[(cores,)](
            x,
            z.contiguous(),
            b.contiguous(),
            v,
            x.numel(),
            4096,
            num_stages=1,
            enable_fp_fusion=False,
        )
        if counts["fit_384_grad"] < 3:
            with torch._C.DisableTorchFunction():
                err = float((v - full()).abs().max().cpu())
                assert err < 1e-6, err
                counts["fit_grad_abs_nano"] = max(counts["fit_grad_abs_nano"], round(err * 1e9))
        counts["fit_384_grad"] += 1
    else:
        v = full()
    if dx is not None:
        v = dx if v is None else v + dx
    return v, None if v is None else v.sum_to_size(ctx.bias), z if ctx.residual else None


register("fit384(Tensor u, Tensor b, Tensor? r) -> (Tensor,Tensor,Tensor)", value, setup, adjoint)


def lower(gm):
    g = gm.graph
    at = torch.ops.aten
    nodes = [n for n in g.nodes if n.target == ops.cd_silu.default]
    assert len(nodes) == 3
    for old in nodes:
        x, s, r = old.args
        assert x.target == at.add.Tensor and len(x.args) == 2 and not x.kwargs
        assert s.target == at.sigmoid.default and len(s.users) == 1
        (force,) = [q for q in x.users if q.target == ops.cd_force.default]
        assert set(x.users) == {force, old, s}
        a = {q.args[1]: q for q in old.users}
        assert set(a) == {0, 1} and force.args[2] is a[1]
        with g.inserting_before(old):
            pack = g.call_function(ops.fit384.default, (*x.args, r))
            for i, src in enumerate((x, a[0], a[1])):
                v = g.call_function(operator.getitem, (pack, i))
                v.meta.update(src.meta)
                if i == 0:
                    force.replace_input_with(src, v)
                else:
                    src.replace_all_uses_with(v)
        for dead in (a[0], a[1], old, s, x):
            g.erase_node(dead)
    g.lint()
    gm.recompile()
