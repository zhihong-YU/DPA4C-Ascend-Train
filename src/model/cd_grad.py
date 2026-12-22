"""Pair a SiLU and its force Jacobian in FX; the side output carries this step's adjoint."""

import torch
import operator
import json
from collections import Counter
from pathlib import Path
from gp_rules import ops, register
import rm_rules

hits = Counter()


def silu(x, s, residual):
    if residual is None:
        y = x * s
    elif x.device.type == "npu":
        y = torch.ops.dpa4c_fusion6.mul_add.default(x, s, residual)
    else:
        y = x * s + residual
    return y, x.new_empty(()).expand_as(x)


def setup(ctx, inputs, output):
    x, s, res = inputs
    ctx.save_for_backward(x, s)
    ctx.enabled = res is not None
    ctx.set_materialize_grads(False)


def backward(ctx, z, b):
    x, s = ctx.saved_tensors
    if z is None:
        return b, None, None
    dx = None
    if x.device.type == "npu" and b is not None and not torch.is_grad_enabled():
        from cd_gems import combine

        dx = combine(z, x, s, b)
    if dx is None:
        hits["fallback"] += 1
        v = z * s
        dx = ((1.0 - s) * s) * (z * x) + (v if b is None else b + v)
    else:
        hits["fused"] += 1
    # s=sigmoid(x) is private to this expression. Its derivative is already in dx.
    return dx, None, z if ctx.enabled else None


def force(x, u, adjoint, width):
    return rm_rules.act(x, u, width)


def setup_force(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2])
    ctx.width = inputs[3]
    ctx.set_materialize_grads(False)


def backward_force(ctx, g):
    if g is None:
        return None, None, None, None
    dx, du, _ = rm_rules.act_grad(ctx, g)
    if torch.is_grad_enabled() or not ctx.needs_input_grad[2]:
        return dx, du, None, None
    return None, du, dx, None


register("cd_silu(Tensor x, Tensor s, Tensor? residual) -> (Tensor, Tensor)", silu, setup, backward)
register(
    "cd_force(Tensor x, Tensor u, Tensor adjoint, int width) -> Tensor",
    force,
    setup_force,
    backward_force,
)


def lower(gm, outdir):
    g = gm.graph
    matches = []
    for fit in list(g.nodes):
        if fit.target != ops.fit.default or fit.kwargs:
            continue
        x, u, width = fit.args
        sigs = [n for n in x.users if n.target == torch.ops.aten.sigmoid.default and n.args == (x,)]
        if len(sigs) != 1:
            continue
        s = sigs[0]
        if len(s.users) != 1:
            continue
        y = next(iter(s.users))
        if y.args[:2] != (x, s) or y.kwargs or set(x.users) != {s, y, fit}:
            continue
        if y.target == torch.ops.aten.mul.Tensor and len(y.args) == 2:
            res = None
        elif y.target == torch.ops.dpa4c_fusion6.mul_add.default and len(y.args) == 3:
            res = y.args[2]
        else:
            continue
        if not y < fit:
            continue
        with g.inserting_before(y):
            pair = g.call_function(ops.cd_silu.default, (x, s, res))
            act = g.call_function(operator.getitem, (pair, 0))
            act.meta.update(y.meta)
            adj = g.call_function(operator.getitem, (pair, 1))
            y.replace_all_uses_with(act)
        with g.inserting_before(fit):
            new = g.call_function(ops.cd_force.default, (x, u, adj, width))
            new.meta.update(fit.meta)
            fit.replace_all_uses_with(new)
        matches.append([x.name, y.name, fit.name])
        g.erase_node(fit)
        g.erase_node(y)
    g.lint()
    gm.recompile()
    (Path(outdir) / "candidate-sites.json").write_text(json.dumps(matches))
    if not matches:
        raise RuntimeError("expected a matched SiLU force branch")
