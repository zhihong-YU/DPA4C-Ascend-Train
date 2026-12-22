from xf2_plane import same as xf2_same_ids

"""Fuse the projection at an FX dataflow boundary. No shape-specific layer or sample ID."""

import json
import operator
import torch
from pathlib import Path
from collections import Counter
import paired_vjp as pv
import batch_ops as bo
import partition

counts = Counter()
lib = torch.library.Library("fg_mega", "DEF")
lib.define(
    "project(Tensor z, Tensor y, Tensor t, Tensor i, Tensor v, Tensor w, float scale, int budget, bool pack) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
)


def project(z, y, t, i, v, w, scale, budget, pack):
    h = y.size(1)
    a, b, x = (z * scale).tanh().split([h, h, h * v.size(1)], 1)
    x = x.reshape(*y.shape, v.size(1))
    g = a + 1
    q = y * g + (t.index_select(0, i) + b) + (x * v[:, None, :]).sum(-1)
    e = q * w
    p = x.transpose(1, 2).contiguous()
    return (
        a,
        b,
        x,
        p,
        g,
        q,
        e,
        v.new_empty(()).expand_as(v),
        y.new_empty(()).expand_as(y),
    )


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("project", project, key)


def setup(ctx, inputs, output):
    z, y, t, i, v, w, scale, _, _ = inputs
    a, b, x, p, g, q, e, _, _ = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(p)
    ctx.scale = scale
    ctx.rows = t.size(0)
    ctx.save_for_backward(y, i, v, w, a, b, x, p, g, q)


def grad(ctx, da, db, dx, _, dg, dq, de, u, beta):
    y, i, v, w, a, b, x, p, g, q = ctx.saved_tensors

    def plus(x, y):
        if x is None:
            return y
        if y is None:
            return x
        return x + y

    c = plus(dq, None if de is None else de * w)
    if c is None:
        c = torch.zeros_like(q)
    dy = c * g
    dw = None if de is None else (q * de).sum(1, True)
    dt = c.new_zeros((ctx.rows, c.size(1))).index_add(0, i, c)
    dv = bo.dv(x, c, p)
    ga = plus(da, plus(dg, c * y)) * (1 - a * a)
    gb = plus(db, c) * (1 - b * b)
    assert (u is None) == (beta is None)
    if not torch.is_grad_enabled() and y.device.type == "npu" and dx is None and u is not None:
        from _ascend.ops.dual_outer import dual_outer, stitch

        gx = dual_outer(u, beta, c, v, x)
        assert gx is not None
        pv.COUNTS["fused"] += 1
        dz = stitch([ga, gb, gx.flatten(1)], ctx.scale)
        assert dz is not None
        partition.COUNTS["direct"] += 1
        bo.HITS["4"] += 1
        counts["projection_vjp"] += 1
    else:
        gx = plus(dx, c[:, :, None] * v[:, None, :])
        if u is not None:
            gx = gx + u[:, None, :] * beta[:, :, None]
        dz = torch.cat([ga, gb, (gx * (1 - x * x)).flatten(1)], 1) * ctx.scale
    return dz, dy, dt, None, dv, dw, None, None, None


torch.library.register_autograd("fg_mega::project", grad, setup_context=setup)

at = torch.ops.aten


def isop(n, op):
    return isinstance(n, torch.fx.Node) and n.op == "call_function" and n.target == op


def find(n, op):
    found = [q for q in n.users if isop(q, op)]
    assert len(found) == 1, (n, op, found)
    return found[0]


def items(n, k):
    out = sorted(n.users, key=lambda t: t.args[1])
    assert [q.args[1] for q in out] == list(range(k)) and all(
        isop(q, operator.getitem) for q in out
    )
    return out


def swap(g, old, new):
    for i, o in enumerate(old):
        if o is not None:
            t = g.call_function(operator.getitem, (new, i))
            t.meta.update(o.meta)
            o.replace_all_uses_with(t)


def lower_project(g, variant):
    (s,) = [
        n for n in g.nodes if isop(n, torch.ops.fg_partition.scaled.default) and len(n.args[1]) == 3
    ]
    z, (h, h2, wid), scale = s.args
    assert h == h2 and wid % h == 0 and h > 0
    a, b, tx = [find(q, at.tanh.default) for q in items(s, 3)]
    gain = find(a, at.add.Tensor)
    assert gain.args[1] == 1.0
    bias = find(b, at.add.Tensor)
    lookup = bias.args[0]
    assert isop(lookup, at.index_select.default) and lookup.args[1] == 0
    t, _, i = lookup.args
    f = find(bias, torch.ops.dpa4c_fusion6.mul_add.default)
    y = f.args[0]
    assert f.args[1:] == (gain, bias) and isop(y, at.mul.Tensor) and y.args[1] == 1.0
    x = find(tx, at.reshape.default)
    assert list(x.args[1][1:]) == [h, wid // h]
    early = find(x, torch.ops.fg_pair_vjp.early.default)
    dot, u, beta, p = items(early, 4)
    q = find(dot, at.add.Tensor)
    assert q.args == (f, dot)
    (e,) = [n for n in q.users if isop(n, at.mul.Tensor) and n.args[0] == q]
    w = e.args[1]
    v = early.args[1]
    budget = 2048 if "Wide" in variant else (512 if "Tiny" in variant else 1024)
    with g.inserting_before(e):
        new = g.call_function(
            torch.ops.fg_mega.project.default,
            (z, y.args[0], t, i, v, w, float(scale), budget, "Split" not in variant),
        )
        swap(g, [None, None, x, p, gain, q, None, u, beta], new)
        feat = g.call_function(operator.getitem, (new, 6))
        feat.meta.update(e.meta)
        e.replace_all_uses_with(feat)
    # Ensure no earlier nodes keep uses of new outputs through dead branches.
    g.erase_node(e)
    widths = list(s.args[1])
    erase_dead(
        g,
        [
            q,
            dot,
            u,
            beta,
            p,
            early,
            f,
            bias,
            gain,
            lookup,
            y,
            x,
            tx,
            b,
            a,
            *items(s, 3),
            s,
        ],
    )
    return dict(widths=widths, budget=budget)


def erase_dead(g, group):
    for n in reversed(list(g.nodes)):
        if n in group:
            assert not n.users, (n, list(n.users))
            g.erase_node(n)


def lower(gm, outdir, variant):
    g = gm.graph
    before = {n.name: str(n.target) for n in g.nodes}
    meta = {}
    if "Mix" in variant:
        meta["mix"] = lower_project(g, variant)
    if "Map" in variant:
        meta["map"] = lower_map(g, variant)
    if "Pipe" in variant:
        meta["pipe"] = lower_residual(g)
    if "Same" in variant:
        meta["shared"] = lower_share(g, variant)
    g.lint()
    gm.recompile()
    meta.update(
        variant=variant,
        removed={k: v for k, v in before.items() if k not in {q.name for q in g.nodes}},
    )
    assert meta["removed"] or "shared" in meta
    Path(outdir, "region.json").write_text(json.dumps(meta, indent=2))


lib.define(
    "edge_map(Tensor x, Tensor z, Tensor u, Tensor v, Tensor w, Tensor i, Tensor j, bool pack, int budget) -> (Tensor, Tensor, Tensor, Tensor)"
)


def edge_map(x, z, u, v, w, i, j, pack, budget):
    a = x.index_select(1, i)
    b = z.index_select(1, j)
    c = a * b
    return a, b, c, torch.cat((u, v, x, c * w), 1)


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("edge_map", edge_map, key)


def map_setup(ctx, inputs, output):
    x, z, u, v, w, i, j, _, _ = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(w, i, j, *output[:3])
    ctx.h = x.size(1)
    ctx.d = z.size(1)


def map_grad(ctx, da, db, dc, dy):
    w, i, j, a, b, c = ctx.saved_tensors

    def add(x, y):
        return y if x is None else x + y

    dx = du = dv = dw = None
    if dy is not None:
        du, dv, dx, tail = dy.split([1, 1, ctx.h, i.numel()], 1)
        dw = (tail * c).sum(1, True)
        dc = add(dc, tail * w)
    if dc is not None:
        da = add(da, dc * b)
        db = add(db, dc * a)

    def scatter(g, ix, dim):
        return at.index_select_backward.default(g.T.contiguous(), [dim, g.size(0)], 0, ix).T

    if da is not None:
        dx = add(dx, scatter(da, i, ctx.h))
    dz = None if db is None else scatter(db, j, ctx.d)
    counts["map_vjp"] += 1
    return dx, dz, du, dv, dw, None, None, None, None


torch.library.register_autograd("fg_mega::edge_map", map_grad, setup_context=map_setup)


def lower_map(g, variant):
    candidates = [
        n
        for n in g.nodes
        if isop(n, at.cat.default)
        and len(n.args[0]) == 4
        and n.args[1] == 1
        and isop(n.args[0][-1], at.mul.Tensor)
        and isop(n.args[0][-1].args[0], at.mul.Tensor)
        and all(isop(k, at.clone.default) for k in n.args[0][-1].args[0].args)
    ]
    (cat,) = candidates
    u, v, x, d = cat.args[0]
    c, w = d.args
    a, b = c.args
    dead = [cat, d, c]

    def parse(q):
        p = q.args[0]
        s = p.args[0]
        assert isop(s, at.index_select.default) and s.args[1] == 0
        cp, _, ix = s.args
        assert isop(cp, at.clone.default)
        t = cp.args[0]
        assert all(isop(k, at.permute.default) and list(k.args[1]) == [1, 0] for k in (p, t))
        dead.extend([q, p, s, cp, t])
        return t.args[0], ix

    src, i = parse(a)
    z, j = parse(b)
    assert x is src
    pack = "Pack" in variant
    budget = 4096 if "Big" in variant else 1024
    with g.inserting_before(cat):
        new = g.call_function(
            torch.ops.fg_mega.edge_map.default, (x, z, u, v, w, i, j, pack, budget)
        )
        swap(g, [a, b, c, cat], new)
    erase_dead(g, dead)
    return dict(pack=pack, budget=budget)


# Common subexpressions across edges: share only inputs to the type/context MLP.
# The edge-dependent vector and radial factors stay downstream of expansion.
lib.define("plan(Tensor i, Tensor j, int limit, bool cache) -> (Tensor, Tensor, Tensor)")
last = {}


def plan(i, j, limit, cache):
    assert (
        i.dtype == j.dtype == torch.int64
        and i.shape == j.shape
        and i.ndim == 1
        and i.device == j.device
    )
    if limit < 0:
        # Radix = number of rows of the first table. Both indices are validated
        # by the original graph, never reuse a mapping across steps.
        radix = -limit
        unique, inv = torch.unique(j * radix + i, sorted=True, return_inverse=True)
        counts["plan_build"] += 1
        counts["edges"] = i.numel()
        counts["groups"] = unique.numel()
        return (
            torch.remainder(unique, radix),
            torch.div(unique, radix, rounding_mode="floor"),
            inv.long(),
        )
    key = (i.device, limit)
    saved = last.get(key) if cache else None
    if saved and xf2_same_ids(i, saved[0]) and xf2_same_ids(j, saved[1]):
        counts["plan_reuse"] += 1
        return saved[2]
    import numpy as np

    x = i.detach().cpu().numpy()
    y = j.detach().cpu().numpy()
    assert x.size and x.min() >= 0 and y.min() >= 0
    radix = int(x.max()) + 1
    assert (int(y.max()) + 1) * radix <= 2**63 - 1
    packed = y * radix + x
    order = packed.argsort(kind="stable")
    keys = packed[order]
    idx = np.arange(x.size)
    starts = np.r_[True, keys[1:] != keys[:-1]]
    if limit:
        starts |= (idx - np.maximum.accumulate(idx * starts)) % limit == 0
    reps = order[starts]
    inv = np.empty_like(order)
    inv[order] = np.cumsum(starts) - 1
    assert np.array_equal(x[reps][inv], x) and np.array_equal(y[reps][inv], y)
    result = tuple(torch.from_numpy(z).to(i.device) for z in (x[reps], y[reps], inv))
    counts["plan_build"] += 1
    counts["edges"] = len(x)
    counts["groups"] = len(reps)
    if cache:
        last[key] = (i.clone(), j.clone(), result)
    return result


for key in ("CPU", "PrivateUse1"):
    lib.impl("plan", plan, key)


def lower_share(g, variant):
    (lookup,) = [n for n in g.nodes if isop(n, torch.ops.dpa4_batch.lookup.default)]
    a, i, b, j = lookup.args
    (y,) = items(lookup, 1)
    mm = find(y, at.mm.default)
    assert len(y.users) == 1 and len(mm.users) == 1
    s = find(mm, torch.ops.fg_partition.scaled.default)
    limit = 8 if "Cap" in variant else 0
    if "Dev" in variant:
        assert "val" in a.meta and a.meta["val"].shape[0] * b.meta["val"].shape[0] < 2**63
        limit = -int(a.meta["val"].shape[0])
    cache = "Live" not in variant and limit >= 0
    with g.inserting_before(lookup):
        pack = g.call_function(torch.ops.fg_mega.plan.default, (i, j, limit, cache))
        ii, jj, inv = [g.call_function(operator.getitem, (pack, k)) for k in range(3)]
        lookup.args = (a, ii, b, jj)

    def expand(node):
        with g.inserting_after(node):
            out = g.call_function(at.index_select.default, (node, 0, inv))
        node.replace_all_uses_with(out)
        out.args = (node, 0, inv)

    if "Fold" in variant:
        ta, tb, tx = [find(q, at.tanh.default) for q in items(s, 3)]
        gain = find(ta, at.add.Tensor)
        bias = find(tb, at.add.Tensor)
        table = bias.args[0]
        assert (
            isop(table, at.index_select.default)
            and table.args[1:] == (0, i)
            and len(table.users) == 1
        )
        assert all(len(t.users) == 1 for t in (ta, tb))
        table.args = (table.args[0], 0, ii)
        lookup.prepend(table)
        for n in (gain, bias, tx):
            expand(n)
    else:
        expand(mm)
    return dict(limit=limit, cache=cache, depth="tanh" if "Fold" in variant else "mm")


lib.define("residual(Tensor y, Tensor g, Tensor b, Tensor s, Tensor w) -> (Tensor, Tensor)")


def residual(y, g, b, s, w):
    q = (y * g + b) + s
    return q, q * w


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("residual", residual, key)


def res_setup(ctx, inputs, output):
    y, g, b, s, w = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(y, g, w, output[0])


def res_grad(ctx, dq, de):
    y, g, w, q = ctx.saved_tensors
    counts["residual_vjp"] += 1
    dw = None
    if de is not None:
        dw = (q * de).sum(1, True)
        dq = de * w if dq is None else dq + de * w
    return dq * g, dq * y, dq, dq, dw


torch.library.register_autograd("fg_mega::residual", res_grad, setup_context=res_setup)


def lower_residual(g):
    (early,) = [n for n in g.nodes if isop(n, torch.ops.fg_pair_vjp.early.default)]
    dot = items(early, 4)[0]
    q = find(dot, at.add.Tensor)
    f = q.args[0]
    assert isop(f, torch.ops.dpa4c_fusion6.mul_add.default) and q.args == (f, dot)
    a, gain, bias = f.args
    assert isop(a, at.mul.Tensor) and a.args[1] == 1.0
    (e,) = [n for n in q.users if isop(n, at.mul.Tensor) and n.args[0] == q]
    with g.inserting_before(e):
        new = g.call_function(
            torch.ops.fg_mega.residual.default, (a.args[0], gain, bias, dot, e.args[1])
        )
        swap(g, [q, e], new)
    erase_dead(g, [a, f, q, e])
    return True
