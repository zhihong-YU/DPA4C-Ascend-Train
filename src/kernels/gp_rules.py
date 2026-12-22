"""A matched pair for the angular projection, force product and atom adjoint."""

import torch
import operator
import json
from pathlib import Path
from edge_rules import at, isop, items, erase_dead, swap, counts, find
from functools import partial

lib = torch.library.Library("fg_gp", "DEF")
ops = torch.ops.fg_gp


def register(schema, fn, setup, grad):
    lib.define(schema)
    name = schema.split("(")[0]
    for key in ("CPU", "PrivateUse1", "Meta"):
        lib.impl(name, fn, key)
    torch.library.register_autograd("fg_gp::" + name, grad, setup_context=setup)


def aggregate(base, i, u, v, e, a, b, w, budget):
    if e.device.type == "npu":
        from gp_gems import segment

        out = segment(base, i, u, v, e, a, b, w)
    else:
        out = base.index_add(0, i, torch.cat((u, v, e, (a * b) * w), 1))
    return (out,) + tuple(
        t.new_empty(()).expand_as(t) for t in (base if budget < 0 else a, a, b, w)
    )


def setup(ctx, inputs, output):
    base, i, u, v, e, a, b, w, ctx.budget = inputs
    ctx.save_for_backward(i, a, b, w)
    ctx.set_materialize_grads(False)


def grad(ctx, d, t, ga, gb, ds):
    i, a, b, w = ctx.saved_tensors
    if t is not None:
        import gp_gems

        assert not torch.is_grad_enabled() and d is not None
        return (d, None, *gp_gems.adj(d, i, t, a, b, w, ga, gb, ds, abs(ctx.budget)), None)
    if d is None:
        return (None,) * 9
    u, v, e, f = d.index_select(0, i).split([1, 1, d.size(1) - a.size(1) - 2, a.size(1)], 1)
    return d, None, u, v, e, f * w * b, f * w * a, (f * (a * b)).sum(1, True), None


register(
    "aggregate(Tensor base, Tensor i, Tensor u, Tensor v, Tensor e, Tensor a, Tensor b, Tensor w, int budget) -> (Tensor,Tensor,Tensor,Tensor,Tensor)",
    aggregate,
    setup,
    grad,
)


def force(t, a, b, w, kt, ka, kb, ks, budget):
    if a.device.type == "npu":
        import gp_gems

        return gp_gems.chain(t, a, b, w, budget)
    return t * w * a, t * w * b, (t * (a * b)).sum(1, True)


def setup_force(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])
    ctx.budget = inputs[-1]
    ctx.pair = inputs[4] is not None


def force_grad(ctx, ga, gb, ds):
    t, a, b, w = ctx.saved_tensors
    if t.device.type == "npu" and not torch.is_grad_enabled():
        import gp_gems

        vals = gp_gems.chain(t, a, b, w, ctx.budget, (ga, gb, ds), ctx.pair)
        if ctx.pair:
            return (*vals, None)
    else:
        z = ga * a + gb * b
        vals = (
            ds * (a * b) + w * z,
            ds * t * b + (t * w) * ga,
            ds * t * a + (t * w) * gb,
            (t * z).sum(1, True),
        )
    return (*vals, None, None, None, None, None)


register(
    "force(Tensor t, Tensor a, Tensor b, Tensor w, Tensor? kt, Tensor? ka, Tensor? kb, Tensor? ks, int budget) -> (Tensor,Tensor,Tensor)",
    force,
    setup_force,
    force_grad,
)


def lower(gm, outdir, variant):
    g = gm.graph
    gate = "Gate" in variant
    pair = "Pool" in variant
    chain = pair or "Act" in variant
    width = 4096 if "Wide" in variant else 1024 if "Low" in variant else 2048
    budget = 4096 if "Plus" in variant else 8192 if "Max" in variant else 2048
    meta = dict(variant=variant, gate=gate, pair=pair, chain=chain, width=width, budget=budget)
    dead = []
    if gate:
        import group_gems
        import gp_gems

        # One graph variant per isolated worker. Only the private thin gate uses mode 2.
        group_gems.gate_vjp = partial(gp_gems.gate, budget=budget, simple="Exact" not in variant)
    if chain:
        (pool,) = [n for n in g.nodes if isop(n, torch.ops.fg_pool.aggregate.default)]
        base, i, u, v, e, prod, w, split = pool.args
        assert not split and isop(prod, at.mul.Tensor) and len(prod.users) == 2
        a, b = prod.args
        mul = find(prod, at.mul.Tensor)
        t = mul.args[0]
        assert mul.args[1] is prod and isop(t, operator.getitem) and t.args[1] == 3
        assert isop(t.args[0], torch.ops.fg_partition.parts.default) and len(t.users) == 2
        (tw,) = [n for n in t.users if n is not mul]
        assert isop(tw, at.mul.Tensor) and tuple(tw.args) == (t, w) and len(tw.users) == 2
        sm = find(mul, at.sum.dim_IntList)
        assert list(sm.args[1]) == [1] and sm.args[2] and not sm.kwargs
        aa, bb = [
            [n for n in tw.users if isop(n, at.mul.Tensor) and tuple(n.args) == (tw, q)][0]
            for q in (a, b)
        ]
        factors = [None] * 4
        if pair:
            assert (
                isop(e, operator.getitem)
                and e.args[1] == 1
                and isop(e.args[0], torch.ops.fg_source.early.default)
            )
            with g.inserting_before(pool):
                new = g.call_function(
                    ops.aggregate.default,
                    (base, i, u, v, e, a, b, w, -width if "Span" in variant else width),
                )
                agg, *factors = [g.call_function(operator.getitem, (new, k)) for k in range(5)]
                agg.meta.update(pool.meta)
                pool.replace_all_uses_with(agg)
            dead.extend([pool, prod])
        with g.inserting_before(mul):
            new = g.call_function(ops.force.default, (t, a, b, w, *factors, width))
            swap(g, [aa, bb, sm], new)
        dead.extend([sm, aa, bb, mul, tw])
        erase_dead(g, dead)
    if "Lean" in variant:
        (node,) = [n for n in g.nodes if isop(n, torch.ops.fg_gc.link.default)]
        node.target = torch.ops.fg_gc.slim.default
    assert gate or chain
    g.lint()
    gm.recompile()
    meta["removed"] = [q.name for q in dead]
    Path(outdir, "gp.json").write_text(json.dumps(meta, indent=2))
