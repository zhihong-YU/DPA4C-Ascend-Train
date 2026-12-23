"""Joint indexed projections. No per-edge coefficient tables in the device path."""

import torch
import operator
import json
from pathlib import Path
import batch_ops as bo
import paired_vjp as pv
from edge_rules import at, isop, items, find, counts, erase_dead, swap

lib = torch.library.Library("fg_source", "DEF")
ops = torch.ops.fg_source


def register(schema, fn, setup, grad):
    lib.define(schema)
    name = schema.split("(")[0]
    for key in ("CPU", "PrivateUse1", "Meta"):
        lib.impl(name, fn, key)
    torch.library.register_autograd("fg_source::" + name, grad, setup_context=setup)


def split(g, z, v, pack):
    return (z[:, : g.size(1)], z[:, g.size(1) :]) if pack else (z, v)


def unpack(s, g, i):
    return s.index_select(0, i).reshape(len(i), -1, g.size(1)), g.index_select(0, i)


def early(s, g, a, i, z, v, w, pack, tile, budget):
    import radial_jet
    radial_jet.finish_jet(z)
    y, t = split(g, z, v, pack)
    if s.device.type == "npu":
        import source_gems as sg

        q, e = sg.project(s, i, g, a, y, t, w, budget)
        counts["sf_project"] += 1
    else:
        x, gg = unpack(s, g, i)
        q = y * gg + a.index_select(0, i) + (x * t[:, :, None]).sum(1)
        e = q * w
    return (
        q,
        e,
        t.new_empty(()).expand_as(t),
        q.new_empty(()).expand_as(q),
        q.new_empty(()).expand_as(q),
    )


def setup(ctx, inputs, output):
    s, g, a, i, z, v, w, ctx.pack, ctx.tile, ctx.budget = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(s, g, i, z, v, w, output[0])


def adjoint(ctx, d, e, u, b, l):
    s, g, i, z, v, w, q = ctx.saved_tensors
    y, t = split(g, z, v, ctx.pack)
    if s.device.type == "npu" and not torch.is_grad_enabled() and u is not None:
        import source_gems as sg

        assert all(k is not None for k in (d, e, b, l))
        ds, dg, da, dz, dv, dw = sg.backward(
            s, i, g, y, t, w, q, d, e, u, b, l, ctx.budget, ctx.tile, ctx.pack
        )
        counts["sf_adjoint"] += 1
        pv.COUNTS["source"] = pv.COUNTS.get("source", 0) + 1
    else:
        assert u is b is l is None
        x, gg = unpack(s, g, i)
        c = torch.zeros_like(q) if d is None else d
        if e is not None:
            c = c + e * w
        dw = None if e is None else (e * q).sum(1, True)
        ds = torch.zeros_like(s).index_add(0, i, (t[:, :, None] * c[:, None, :]).flatten(1))
        dg = torch.zeros_like(g).index_add(0, i, c * y)
        da = torch.zeros_like(g).index_add(0, i, c)
        dz, dv = c * gg, (x * c[:, None, :]).sum(2)
        if ctx.pack:
            dz, dv = torch.cat((dz, dv), 1), None
    return ds, dg, da, None, dz, dv, dw, None, None, None


def late(s, g, i, b, ku, kb, kl, budget):
    if s.device.type == "npu":
        import source_gems as sg

        z = sg.force(s, i, g, b, budget)
        counts["sf_force"] += 1
        bo.hit("F1")
        return z
    x, gg = unpack(s, g, i)
    return torch.cat((b * gg, (x * b[:, None, :]).sum(2)), 1)


def setup_late(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.budget = inputs[-1]
    ctx.save_for_backward(*inputs[:4])


def late_vjp(ctx, d):
    s, g, i, b = ctx.saved_tensors
    h = g.size(1)
    l, u = d[:, :h], d[:, h:]
    if d.device.type == "npu" and not torch.is_grad_enabled():
        import source_gems as sg

        db = sg.force(s, i, g, b, ctx.budget, d)
        counts["sf_late"] += 1
        return None, None, None, db, u, b, l, None
    x, gg = unpack(s, g, i)
    ds = torch.zeros_like(s).index_add(0, i, (b[:, None, :] * u[:, :, None]).flatten(1))
    dg = torch.zeros_like(g).index_add(0, i, l * b)
    return ds, dg, None, l * gg + (x * u[:, :, None]).sum(1), None, None, None, None


register(
    "early(Tensor s, Tensor g, Tensor a, Tensor i, Tensor z, Tensor v, Tensor w, bool pack, int tile, int budget) -> (Tensor,Tensor,Tensor,Tensor,Tensor)",
    early,
    setup,
    adjoint,
)
register(
    "late(Tensor s, Tensor g, Tensor i, Tensor b, Tensor ku, Tensor kb, Tensor kl, int budget) -> Tensor",
    late,
    setup_late,
    late_vjp,
)


def lower(gm, outdir, variant):
    graph = gm.graph
    pack = "Pack" in variant
    tile = 0 if "Split" in variant else 4 if "Small" in variant else 16 if "Big" in variant else 8
    if "Zip" in variant:
        tile += 100
    if "Dual" in variant:
        tile += 200
    if "Lean" in variant:
        (chain,) = [n for n in graph.nodes if isop(n, torch.ops.fg_gc.link.default)]
        chain.target = torch.ops.fg_gc.slim.default
    budget = 4096 if "Wide" in variant else 1024 if "Low" in variant else 2048
    (early0,) = [n for n in graph.nodes if isop(n, torch.ops.fg_gc.grouped.default)]
    x, v, y, gain, bias, w, _, _, s, i, _ = early0.args
    q, e, ku, kb, p = items(early0, 5)
    late0 = find(x, torch.ops.fg_pair_vjp.late.default)
    b = late0.args[1]
    assert tuple(late0.args) == (x, b, ku, kb, p)
    join = find(late0, torch.ops.fg_gc.join.default)
    assert tuple(join.args) == (b, gain, late0)
    view = x.args[0]
    data = view.args[0]
    assert isop(data, at.index_select.default) and tuple(data.args) == (s, 0, i)
    assert all(isop(n, at.index_select.default) and n.args[1:] == (0, i) for n in (gain, bias))
    g, a = gain.args[0], bias.args[0]
    dead = [early0, late0, join, q, e, ku, kb, p, x, view, data, gain, bias]
    z, t = y, v
    if pack:
        assert isop(y, at.clone.default) and isop(v, at.clone.default)
        left, right = y.args[0], v.args[0]
        assert isop(left, at.slice.Tensor) and isop(right, at.slice.Tensor)
        z = left.args[0]
        assert z is right.args[0] and isop(z, at.mm.default) and set(z.users) == {left, right}
        assert left.args[1:3] == (1, 0) and right.args[1] == 1 and left.args[3] == right.args[2]
        assert right.args[3] == sum(int(r.meta["val"].size(1)) for r in z.args[1].args[0])
        t = w
        dead.extend([left, right, y, v])
    with graph.inserting_before(early0):
        new = graph.call_function(ops.early.default, (s, g, a, i, z, t, w, pack, tile, budget))
        swap(graph, [q, e, ku, kb, p], new)
    with graph.inserting_before(join):
        joined = graph.call_function(ops.late.default, (s, g, i, b, *late0.args[2:], budget))
        joined.meta.update(join.meta)
        join.replace_all_uses_with(joined)
    removed = [n.name for n in dead]
    erase_dead(graph, dead)
    graph.lint()
    gm.recompile()
    Path(outdir, "source.json").write_text(
        json.dumps(
            dict(variant=variant, pack=pack, tile=tile, budget=budget, removed=removed), indent=2
        )
    )
