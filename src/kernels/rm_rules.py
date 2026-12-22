"""FX transforms after the frozen GatePoolFlatWide pipeline."""

from pathlib import Path
import json
import operator
import torch
from edge_rules import at, isop, find, erase_dead, counts
from gp_rules import ops, register


def contract(g, layout):
    if layout == "Tile":
        import tile_rm

    # A [n,p,i,j] and V [n,k,j], contraction over j without repeating either input.
    def unwrap(x):
        names = [at.reshape.default, at.clone.default, at.expand.default, at.unsqueeze.default]
        chain = []
        for op in names:
            if not isop(x, op):
                return
            chain.append(x)
            x = x.args[0]
        return chain

    def pick(node):
        if not isop(node, at.bmm.default):
            return
        x, y = map(unwrap, node.args)
        if not x or not y:
            return
        w, t = x[2].args[1], y[2].args[1]
        if len(w) != 5 or list(t) != list(w[:3]) + [w[4], 1]:
            return
        if x[3].args[1] != 2 or y[3].args[1] != 4:
            return
        z = y[3].args[0]
        if not isop(z, at.unsqueeze.default) or z.args[1] != 1:
            return
        return node, x, y, z

    ((mm, x, y, z),) = [v for t in g.nodes if (v := pick(t))]
    n, p, k, i, j = map(int, x[2].args[1])
    a = x[3].args[0]
    v = z.args[0]
    assert list(x[0].args[1]) == [n * p * k, i, j] and list(y[0].args[1]) == [n * p * k, j, 1]
    first = find(mm, at.reshape.default)
    assert list(first.args[1]) == [n, p, k, i, 1]
    tx, ty = [find(t[0], at.transpose.int) for t in (x, y)]
    assert tuple(tx.args[1:]) == tuple(ty.args[1:]) == (1, 2)
    b, c = [find(t, at.bmm.default) for t in (tx, ty)]
    d = b.args[1]
    assert b.args[0] is tx and c.args == (d, ty)
    vb, vc = [find(t, at.reshape.default) for t in (b, c)]
    sb, sc = [find(t, at.sum.dim_IntList) for t in (vb, vc)]
    assert list(sb.args[1]) == [1] and list(sc.args[1]) == [2] and sb.args[2] and sc.args[2]
    assert list(vb.args[1]) == [n, p, k, j, 1] and list(vc.args[1]) == [n, p, k, i, j]
    assert isop(d, at.reshape.default) and list(d.args[1]) == [n * p * k, i, 1]

    def call(op, *args):
        return g.call_function(op, args)

    def view(t, *shape):
        return call(at.reshape.default, t, list(shape))

    def tr(t):
        return call(at.transpose.int, t, 1, 2)

    def mul(x, y):
        return call(at.bmm.default, x, y)

    def mat(t):
        return view(call(at.permute.default, view(t, n, p, k, i), [0, 1, 3, 2]), n, p * i, k)

    dead = [mm, first, tx, ty, b, c, vb, vc, sb, sc, d, z, *x, *y]
    with g.inserting_before(mm):
        if layout == "Tile":
            o = call(ops.dot.default, a, v)
        else:
            aa = view(a, n, p * i, j)
            if layout == "Flip":
                tmp = tr(mul(v, tr(aa)))
            else:
                tmp = mul(aa, tr(v))
            o = call(at.permute.default, view(tmp, n, p, i, k), [0, 1, 3, 2])
        out = view(o, n, p, k, i, 1)
        out.meta.update(first.meta)
        first.replace_all_uses_with(out)
    with g.inserting_before(d):
        if layout == "Tile":
            pair = call(ops.dot_force.default, a, v, view(d.args[0], n, p, k, i))
            dv = call(operator.getitem, pair, 0)
            da = call(operator.getitem, pair, 1)
        else:
            delta = mat(d.args[0])
            dv = mul(tr(delta), aa)
            da = mul(delta, v)
        for prev, new in [(sb, view(dv, n, 1, k, j, 1)), (sc, view(da, n, p, 1, i, j))]:
            new.meta.update(prev.meta)
            prev.replace_all_uses_with(new)
    erase_dead(g, dead)
    return [n, p, k, i, j]


def act(x, u, width):
    if x.device.type == "npu":
        import rm_gems

        return rm_gems.activate(x, u, width)
    s = x.sigmoid()
    return (u * s) * (1 + x * (1 - s))


def act_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2])
    ctx.width = inputs[2]


def act_grad(ctx, g):
    x, u = ctx.saved_tensors
    if x.device.type == "npu" and not torch.is_grad_enabled():
        import rm_gems

        return (*rm_gems.activate(x, u, ctx.width, g), None)
    s = x.sigmoid()
    return g * u * s * (1 - s) * (2 + x * (1 - 2 * s)), g * s * (1 + x * (1 - s)), None


register("fit(Tensor x, Tensor u, int width) -> Tensor", act, act_setup, act_grad)


def fitting(g, width):
    hits = []
    for sig in list(g.nodes):
        if not isop(sig, at.sigmoid.default):
            continue
        if not any(isop(t, at.empty_like.default) for t in sig.users):
            continue
        x = sig.args[0]
        e = find(sig, at.empty_like.default)
        fill = find(e, at.fill_.Scalar)
        sub = find(fill, at.sub_.Tensor)
        m = find(sig, at.mul.Tensor)
        v = find(sub, at.mul.Tensor)
        p = find(v, at.add.Scalar)
        last = find(p, at.mul.Tensor)
        assert fill.args[1] == p.args[1] == 1 and sub.args[1] is sig and v.args == (x, sub)
        assert (
            m.args[1] is sig
            and last.args == (m, p)
            and sub.kwargs.get("alpha", 1) == p.kwargs.get("alpha", 1) == 1
        )
        with g.inserting_before(last):
            out = g.call_function(ops.fit.default, (x, m.args[0], width))
            out.meta.update(last.meta)
            last.replace_all_uses_with(out)
        hits.append(last.name)
        erase_dead(g, [sig, e, fill, sub, m, v, p, last])
    assert hits
    return hits


def lower(gm, outdir, variant):
    g = gm.graph
    layout = next((q for q in ["Fold", "Flip", "Tile"] if q in variant), None)
    changes = {"variant": variant}
    if layout:
        changes["geometry"] = contract(g, layout)
    if "Fit" in variant:
        changes["fit"] = fitting(g, 2048 if "Low" in variant else 4096)
    assert len(changes) > 1
    g.lint()
    gm.recompile()
    Path(outdir, "matrix.json").write_text(json.dumps(changes, indent=2))
