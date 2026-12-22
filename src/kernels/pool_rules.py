"""Second round. Match live FX data dependencies after SameFoldPipe."""

import torch
import operator
import json
from pathlib import Path
import batch_ops as bo
from edge_rules import at, isop, find, swap, erase_dead, counts

lib = torch.library.Library("fg_pool", "DEF")
lib.define(
    "aggregate(Tensor base, Tensor i, Tensor u, Tensor v, Tensor x, Tensor c, Tensor w, bool split) -> Tensor"
)
lib.define("basis(Tensor d) -> (Tensor,Tensor,Tensor,Tensor)")


def aggregate(base, i, u, v, x, c, w, split):
    if x.device.type == "npu":
        import pool_gems

        out = pool_gems.pool(base, i, u, v, x, c, w, split)
        counts["pool"] += 1
        return out
    return base.index_add(0, i, torch.cat((u, v, x, c * w), 1))


def setup_pool(ctx, inputs, output):
    base, i, u, v, x, c, w, split = inputs
    ctx.save_for_backward(i, c, w)
    ctx.h = x.size(1)


def pool_grad(ctx, dy):
    i, c, w = ctx.saved_tensors
    z = dy.index_select(0, i)
    a, b, x, t = z.split([1, 1, ctx.h, c.size(1)], 1)
    counts["pool_vjp"] += 1
    return dy, None, a, b, x, t * w, (t * c).sum(1, True), None


def basis(d):
    if d.device.type == "npu":
        import pool_gems

        out = pool_gems.xyz(d)
        counts["basis"] += 1
        bo.hit("F6")
        return out
    return bo.xyz(d)


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("aggregate", aggregate, key)
    lib.impl("basis", basis, key)
torch.library.register_autograd("fg_pool::aggregate", pool_grad, setup_context=setup_pool)
torch.library.register_autograd("fg_pool::basis", bo.grad_xyz, setup_context=bo.setup_xyz)


def lower_pool(g, variant):
    (z,) = [
        n
        for n in g.nodes
        if isop(n, at.index_add.default)
        and isop(n.args[3], at.cat.default)
        and len(n.args[3].args[0]) == 4
    ]
    base, dim, i, cat = z.args
    assert not z.kwargs and dim == 0 and cat.args[1] == 1 and len(cat.users) == 1
    u, v, x, t = cat.args[0]
    assert (
        isop(t, at.mul.Tensor)
        and len(t.users) == 1
        and isop(x, operator.getitem)
        and x.args[1] == 1
        and isop(
            x.args[0],
            torch.ops.fg_pool.joint.default
            if "Joint" in variant
            else torch.ops.fg_mega.residual.default,
        )
    )
    c, w = t.args
    assert isop(c, at.mul.Tensor) and isop(w, at.unsqueeze.default)
    with g.inserting_before(z):
        new = g.call_function(
            torch.ops.fg_pool.aggregate.default, (base, i, u, v, x, c, w, "Split" in variant)
        )
        new.meta.update(z.meta)
        z.replace_all_uses_with(new)
    erase_dead(g, [t, cat, z])


def lower_pair(g, variant):
    (res,) = [n for n in g.nodes if isop(n, torch.ops.fg_mega.residual.default)]
    (early,) = [n for n in g.nodes if isop(n, torch.ops.fg_pair_vjp.early.default)]
    a, b = res.args[0], early.args[1]
    assert isop(a, at.mm.default) and isop(b, at.mm.default) and a.args[0] is b.args[0]
    h, k = [int(q.meta["val"].size(1)) for q in (a, b)]
    gate = a.args[0]
    pad = (-(h + k)) % 32 if "Pad" in variant else 0
    assert not a.kwargs and not b.kwargs and a.next is not None
    with g.inserting_before(b):
        weights = [a.args[1], b.args[1]]
        if pad:
            weights.append(
                g.call_function(
                    at.new_zeros.default, (weights[1], [int(b.args[1].meta["val"].size(0)), pad])
                )
            )
        w = g.call_function(at.cat.default, (weights, 1))
        y = g.call_function(at.mm.default, (gate, w))
        for node, lo, hi in [(a, 0, h), (b, h, h + k)]:
            part = g.call_function(at.slice.Tensor, (y, 1, lo, hi))
            out = g.call_function(
                at.clone.default, (part,), dict(memory_format=torch.contiguous_format)
            )
            out.meta.update(node.meta)
            node.replace_all_uses_with(out)
    if "Fuse" in variant:
        fold_force(g, a, b, w, pad)
    erase_dead(g, [a, b])
    return [h, k, pad]


def lower(gm, outdir, variant):
    if variant == "Base":
        return
    g = gm.graph
    orig = {n.name: str(n.target) for n in g.nodes}
    meta = {"variant": variant}
    if "Pair" in variant or "Twin" in variant:
        meta["twin"] = lower_pair(g, variant)
    if "Joint" in variant or "Lane" in variant:
        meta["dot"] = lower_dot(g, variant)
    if "Ylm" in variant:
        import angle

        meta["ylm"] = angle.lower(g)
    if "Axis" in variant:
        (xyz,) = [n for n in g.nodes if isop(n, torch.ops.dpa4_batch.xyz.default)]
        xyz.target = torch.ops.fg_pool.basis.default
        meta["axis"] = True
    if "Pool" in variant or "Runs" in variant:
        assert "Split" in variant or "Runs" in variant, "Disabled unaligned one-vector prototype"
        lower_pool(g, variant)
        meta["pool"] = True
    if "Cols" in variant:
        lower_columns(g)
        meta["columns"] = True
    assert len(meta) > 1
    g.lint()
    gm.recompile()
    alive = {n.name for n in g.nodes}
    meta["removed"] = {k: v for k, v in orig.items() if k not in alive}
    Path(outdir, "pool.json").write_text(json.dumps(meta, indent=2))


import paired_vjp as pv

lib.define("lane(Tensor x, Tensor v) -> (Tensor, Tensor, Tensor, Tensor)")
lib.define(
    "joint(Tensor x, Tensor v, Tensor y, Tensor gain, Tensor bias, Tensor w, int budget, int layout) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
)


def lane(x, v):
    if x.device.type == "npu":
        from pool_gems import dot

        z, _ = dot(x, v)
        counts["dot"] += 1
    else:
        z = (x * v[:, None, :]).sum(-1)
    return z, v.new_empty(()).expand_as(v), z.new_empty(()).expand_as(z), x.transpose(1, 2)


def joint(x, v, y, gain, bias, w, budget, layout=0):
    if x.device.type == "npu":
        from pool_gems import dot

        q, e = dot(x, v, (y, gain, bias, w), budget)
        counts["joint"] += 1
    else:
        q = (y * gain + bias) + (x * v[:, None, :]).sum(-1)
        e = q * w
    return q, e, v.new_empty(()).expand_as(v), y.new_empty(()).expand_as(y), x.transpose(1, 2)


def setup_joint(ctx, inputs, output):
    x, v, y, gain, bias, w, budget, ctx.layout = inputs
    ctx.save_for_backward(x, v, y, gain, w, output[0], output[4])
    ctx.mark_non_differentiable(output[4])
    ctx.set_materialize_grads(False)


def grad_joint(ctx, dq, de, u, beta, _):
    x, v, y, gain, w, q, p = ctx.saved_tensors
    c = dq
    if de is not None:
        c = de * w if c is None else c + de * w
    if c is None:
        c = torch.zeros_like(q)
    dw = None if de is None else (de * q).sum(1, True)
    dv = bo.dv(x, c, p)
    assert (u is None) == (beta is None)
    if ctx.layout and u is not None and x.device.type == "npu" and not torch.is_grad_enabled():
        from pool_gems import adjoint

        dx = adjoint(u, beta, c, v, ctx.layout)
        counts["zip"] += 1
        pv.COUNTS["packed"] = pv.COUNTS.get("packed", 0) + 1
    else:
        dx = pv.combine(u, beta, c, v) if u is not None else c[:, :, None] * v[:, None, :]
    counts["joint_vjp"] += 1
    return dx, dv, c * gain, c * y, c, dw, None, None


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("lane", lane, key)
    lib.impl("joint", joint, key)
torch.library.register_autograd("fg_pool::lane", pv.early_vjp, setup_context=pv.setup_early)
torch.library.register_autograd("fg_pool::joint", grad_joint, setup_context=setup_joint)


def lower_dot(g, variant):
    from edge_rules import items

    (early,) = [n for n in g.nodes if isop(n, torch.ops.fg_pair_vjp.early.default)]
    x, v = early.args
    data, shape = x.args
    assert isop(x, at.reshape.default) and isop(data, at.index_select.default) and data.args[1] == 0
    assert len(data.users) == 1 and len(shape) == 3 and shape[0] == -1
    h, k = shape[1:]
    with g.inserting_before(data):
        small = g.call_function(at.reshape.default, (data.args[0], [-1, h, k]))
        tx = g.call_function(at.permute.default, (small, [0, 2, 1]))
        flat = g.call_function(at.reshape.default, (tx, [-1, k * h]))
    data.args = (flat, 0, data.args[-1])
    x.args = (data, [-1, k, h])
    with g.inserting_after(x):
        xv = g.call_function(at.permute.default, (x, [0, 2, 1]))
    x.replace_all_uses_with(xv)
    xv.args = (x, [0, 2, 1])
    if "Joint" in variant:
        dot, u, b, p = items(early, 4)
        res = find(dot, torch.ops.fg_mega.residual.default)
        a, beta, gama, check, w = res.args
        assert check is dot
        o, e = items(res, 2)
        with g.inserting_before(res):
            layout = (
                3
                if "ZipBig" in variant
                else 2
                if "ZipFlat" in variant
                else 1
                if "Zip" in variant
                else 0
            )
            new = g.call_function(
                torch.ops.fg_pool.joint.default,
                (xv, v, a, beta, gama, w, 2048 if "Wide" in variant else 1024, layout),
            )
            swap(g, [o, e, u, b, p], new)
        erase_dead(g, [early, dot, u, b, p, res, o, e])
    else:
        early.target = torch.ops.fg_pool.lane.default
    return [h, k]


def inspect_indices(tensors, outdir):
    import numpy as np

    # One-time scan while checking the compiled graph, never used as model inputs.
    src = tensors[3]
    if src.ndim != 2 or src.size(0) != 2:
        return
    a = src[1].detach().cpu().numpy()
    hist = np.bincount(a)
    z = dict(
        edges=len(a),
        runs=int(1 + (a[1:] != a[:-1]).sum()),
        ordered=bool((a[1:] >= a[:-1]).all()),
        largest=int(hist.max()),
        occupied=int((hist > 0).sum()),
    )
    Path(outdir, "destinations.json").write_text(json.dumps(z))


def fold_force(g, a, b, w, pad):
    # Reuse the live concatenated projection for the transpose action in the force graph.
    (late,) = [n for n in g.nodes if isop(n, torch.ops.fg_pair_vjp.late.default)]
    bs = find(late, at.mm.default)
    add = find(bs, at.add.Tensor)
    left, right = add.args
    assert left is bs and not add.kwargs and len(bs.users) == len(right.users) == 1
    assert isop(right, at.mm.default) and len(add.users) == 1
    for src, adj in ((a, right), (b, left)):
        t = adj.args[1]
        assert isop(t, at.t.default) and len(t.users) == 1
        assert (
            t.args[0].op == src.args[1].op == "get_attr" and t.args[0].target == src.args[1].target
        )
    v = right.args[0]
    assert isop(v, at.mul.Tensor) and v.args[1] == 1.0 and len(v.users) == 1
    with g.inserting_before(add):
        pieces = [v.args[0], late]
        if pad:
            n = int(a.meta["val"].size(0))
            pieces.append(g.call_function(at.new_zeros.default, (late, [n, pad])))
        joined = g.call_function(at.cat.default, (pieces, 1))
        wt = g.call_function(at.t.default, (w,))
        y = g.call_function(at.mm.default, (joined, wt))
        y.meta.update(add.meta)
        add.replace_all_uses_with(y)
    erase_dead(g, [add, left, right, v, right.args[1], left.args[1]])


lib.define("columns(Tensor x, Tensor z, Tensor i, Tensor j) -> (Tensor, Tensor, Tensor)")


def columns(x, z, i, j):
    if x.device.type == "npu":
        from pool_gems import columns as kernel

        result = kernel(x, z, i, j)
        counts["columns"] += 1
        return result
    a, b = x.index_select(0, i).T.contiguous(), z.index_select(0, j).T.contiguous()
    return a, b, a * b


def setup_columns(ctx, inputs, output):
    x, z, i, j = inputs
    ctx.save_for_backward(i, j, output[0], output[1])
    ctx.shapes = (x.shape, z.shape)
    ctx.set_materialize_grads(False)


def grad_columns(ctx, da, db, dc):
    i, j, a, b = ctx.saved_tensors

    def scatter(v, other, idx, shape):
        if dc is not None:
            v = dc * other if v is None else v + dc * other
        return (
            None
            if v is None
            else at.index_select_backward.default(v.T.contiguous(), list(shape), 0, idx)
        )

    counts["columns_vjp"] += 1
    return scatter(da, b, i, ctx.shapes[0]), scatter(db, a, j, ctx.shapes[1]), None, None


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("columns", columns, key)
torch.library.register_autograd("fg_pool::columns", grad_columns, setup_context=setup_columns)


def lower_columns(g):
    (agg,) = [q for q in g.nodes if isop(q, torch.ops.fg_pool.aggregate.default)]
    product = agg.args[5]
    assert isop(product, at.mul.Tensor)
    a, b = product.args
    dead = [product]

    def parse(n):
        t = n.args[0]
        src = t.args[0]
        assert (
            isop(n, at.clone.default) and isop(t, at.permute.default) and list(t.args[1]) == [1, 0]
        )
        assert isop(src, at.index_select.default) and src.args[1] == 0
        assert len(t.users) == len(src.users) == 1
        dead.extend([n, t, src])
        return src.args[0], src.args[2]

    x, i = parse(a)
    z, j = parse(b)
    with g.inserting_before(product):
        new = g.call_function(torch.ops.fg_pool.columns.default, (x, z, i, j))
        swap(g, [a, b, product], new)
    erase_dead(g, dead)
