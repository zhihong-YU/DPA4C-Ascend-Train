"""Training-specific rewrites after the frozen projection/aggregate passes."""

import torch
import operator
import json
from pathlib import Path
import batch_ops as bo
import paired_vjp as pv
import pool_rules as pr
from edge_rules import counts, at, isop, find, items, erase_dead, swap

lib = torch.library.Library("fg_gc", "DEF")
ops = torch.ops.fg_gc


def register(signature, fn, setup, grad):
    lib.define(signature)
    name = signature.split("(")[0]
    for key in ("CPU", "PrivateUse1", "Meta"):
        lib.impl(name, fn, key)
    torch.library.register_autograd("fg_gc::" + name, grad, setup_context=setup)


def early(x, mode):
    a, b = x.chunk(2, 1)
    s, t, y = bo.gate(a, b)
    return s, t, y, x.new_empty(()).expand_as(a), x.new_empty(()).expand_as(x)


def setup_early(ctx, inputs, output):
    x, ctx.mode = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, *output[:2])


def gate_grad(ctx, ds, dt, dy, u, g):
    x, s, t = ctx.saved_tensors
    assert (u is None) == (g is None)
    if u is not None:
        assert ds is None and dt is None and dy is not None
        from group_gems import gate_vjp

        result = gate_vjp(x, s, t, u, g, dy, ctx.mode)
        counts["gate_finish"] += 1
        return result, None
    a, b = x.chunk(2, 1)
    q = (0 if dt is None else dt) + (0 if dy is None else dy * b)
    da = q * s + ((0 if ds is None else ds) + q * a) * ((1 - s) * s)
    return torch.cat((da, torch.zeros_like(b) if dy is None else dy * t), 1), None


def late(x, s, t, u, ku, kg, mode):
    return bo.chain(u, *x.chunk(2, 1), s, t)


def setup_late(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4])
    ctx.mode = inputs[-1]
    ctx.set_materialize_grads(False)


def late_grad(ctx, g):
    x, s, t, u = ctx.saved_tensors
    if x.device.type == "npu" and not torch.is_grad_enabled():
        from group_gems import gate_vjp

        du = gate_vjp(x, s, t, u, g, None, ctx.mode)
        counts["gate_du"] += 1
        return None, None, None, du, u, g, None
    a, b = x.chunk(2, 1)
    q, p = g.chunk(2, 1)
    z = u * b
    dk = q * ((1 - s) * s)
    dz = q * s + dk * a
    return (
        torch.cat((dk * z, dz * u), 1),
        q * z + q * (z * a) * (1 - 2 * s),
        p * u,
        p * t + dz * b,
        None,
        None,
        None,
    )


register(
    "early(Tensor x,int mode)->(Tensor,Tensor,Tensor,Tensor,Tensor)", early, setup_early, gate_grad
)
register(
    "late(Tensor x,Tensor s,Tensor t,Tensor u,Tensor ku,Tensor kg,int mode)->Tensor",
    late,
    setup_late,
    late_grad,
)


def lower_gate(g, variant):
    (gate,) = [q for q in g.nodes if isop(q, torch.ops.dpa4_batch.gate.default)]
    a, b = gate.args
    parts = a.args[0]
    assert isop(parts, torch.ops.fg_partition.parts.default) and items(parts, 2) == [a, b]
    widths = parts.args[1]
    assert len(widths) == 2 and widths[0] == widths[1]
    x = parts.args[0]
    s, t, y = items(gate, 3)
    chain = find(s, torch.ops.dpa4_batch.chain.default)
    u = chain.args[0]
    assert tuple(chain.args[1:]) == (a, b, s, t)
    assert all(set(z.users) == {gate, chain} for z in (a, b))
    assert all(set(z.users) == {chain} for z in (s, t)) and len(y.users) == 1
    mode = 2 if "GateQ" in variant else 1 if "GateR" in variant else 0
    with g.inserting_before(gate):
        if "Thin" in variant:
            new = g.call_function(ops.thin.default, (x,))
            yy, ku, kg = [g.call_function(operator.getitem, (new, i)) for i in range(3)]
        else:
            new = g.call_function(ops.early.default, (x, mode))
            ss, tt, yy, ku, kg = [g.call_function(operator.getitem, (new, i)) for i in range(5)]
        yy.meta.update(y.meta)
        y.replace_all_uses_with(yy)
    with g.inserting_before(chain):
        if "Thin" in variant:
            out = g.call_function(ops.thin_force.default, (x, u, ku, kg))
        else:
            out = g.call_function(ops.late.default, (x, ss, tt, u, ku, kg, mode))
        out.meta.update(chain.meta)
        chain.replace_all_uses_with(out)
    erase_dead(g, [parts, a, b, gate, s, t, y, chain])
    return mode


def lower(gm, outdir, variant):
    g = gm.graph
    old = {q.name: str(q.target) for q in g.nodes}
    meta = {"variant": variant}
    if "Gate" in variant:
        meta["gate"] = lower_gate(g, variant)
    if "Link" in variant:
        meta["link"] = lower_link(g, variant)
    if "Sum" in variant:
        meta["sum"] = lower_sum(g, variant)
    assert len(meta) > 1
    g.lint()
    gm.recompile()
    names = {q.name for q in g.nodes}
    meta["removed"] = {k: v for k, v in old.items() if k not in names}
    Path(outdir, "gc.json").write_text(json.dumps(meta, indent=2))


def join(b, gain, v):
    if b.device.type == "npu":
        from group_gems import row_join

        counts["join"] += 1
        return row_join(b, gain, v)
    return torch.cat((b * gain, v), 1)


def setup_join(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2])


def grad_join(ctx, g):
    b, gain = ctx.saved_tensors
    if g.device.type == "npu" and not torch.is_grad_enabled():
        from group_gems import row_join

        counts["unjoin"] += 1
        return row_join(b, gain, g, True)
    a, v = g.split([b.size(1), g.size(1) - b.size(1)], 1)
    return a * gain, a * b, v


register("join(Tensor b,Tensor gain,Tensor v)->Tensor", join, setup_join, grad_join)


def link(x, y, q, w):
    if x.device.type == "npu":
        from group_gems import pair

        counts["link"] += 1
        return pair(x, y, q, w)
    a = x + y
    return a, a * w, (a * q).sum(1, True)


def setup_link(ctx, inputs, output):
    ctx.save_for_backward(output[0], *inputs)
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[0])


def grad_link(ctx, _, db, ds):
    a, x, y, q, w = ctx.saved_tensors
    if torch.is_grad_enabled():
        a = x + y
    if db is not None and ds is not None and a.device.type == "npu" and not torch.is_grad_enabled():
        from group_gems import pair

        da, dq, dw = pair(a, db, q, w, ds)
        counts["link_vjp"] += 1
    else:
        db = torch.zeros_like(a) if db is None else db
        ds = torch.zeros_like(w) if ds is None else ds
        da, dq, dw = db * w + ds * q, ds * a, (db * a).sum(1, True)
    return da, da, dq, dw


register(
    "link(Tensor x,Tensor y,Tensor q,Tensor w)->(Tensor,Tensor,Tensor)", link, setup_link, grad_link
)


def lower_link(g, variant):
    (t,) = [n for n in g.nodes if isop(n, torch.ops.fg_pair_vjp.late.default)]
    cat = find(t, at.cat.default)
    left, tail = cat.args[0]
    assert tail is t and cat.args[1] == 1 and isop(left, at.mul.Tensor) and len(left.users) == 1
    b, gain = left.args
    assert t.args[1] is b and isop(b, at.mul.Tensor)
    with g.inserting_before(cat):
        out = g.call_function(ops.join.default, (b, gain, t))
        out.meta.update(cat.meta)
        cat.replace_all_uses_with(out)
    erase_dead(g, [left, cat])
    if "LinkAll" not in variant:
        return 1
    a, w = b.args
    assert isop(a, at.add.Tensor) and not a.kwargs and len(a.users) == 2
    x, y = a.args
    (prod,) = [q for q in a.users if q is not b]
    assert isop(prod, at.mul.Tensor) and prod.args[0] is a and len(prod.users) == 1
    sm = find(prod, at.sum.dim_IntList)
    assert list(sm.args[1]) == [1] and sm.args[2] and not sm.kwargs
    with g.inserting_before(prod):
        pair = g.call_function(
            ops.slim.default if "Lean" in variant else ops.link.default, (x, y, prod.args[1], w)
        )
        swap(g, [None, b, sm], pair)
    erase_dead(g, [a, prod, b, sm])
    return 2


def grouped(x, v, y, gain, bias, w, budget, layout, src, ids, mode):
    return pr.joint(x, v, y, gain, bias, w, budget, layout)


def setup_group(ctx, inputs, output):
    x, v, y, gain, bias, w, budget, layout, src, ids, ctx.mode = inputs
    ctx.groups = src.size(0)
    if ctx.mode > 100:
        ctx.mode -= 100
        ctx.save_for_backward(x, v, y, gain, w, output[0], output[4], ids)
    else:
        ctx.save_for_backward(x, v, y, gain, w, output[0], output[4], ids, src)
    ctx.mark_non_differentiable(output[4])
    ctx.set_materialize_grads(False)


def grad_group(ctx, dq, de, u, beta, _):
    x, v, y, gain, w, q, p, ids, *rest = ctx.saved_tensors
    c = dq
    if de is not None:
        c = de * w if c is None else c + de * w
    if c is None:
        c = torch.zeros_like(q)
    dw = None if de is None else (de * q).sum(1, True)
    dv = bo.dv(x, c, p)
    assert (u is None) == (beta is None)
    dx = ds = None
    if u is not None and not torch.is_grad_enabled() and x.device.type == "npu":
        from group_gems import grouped_outer

        ds = grouped_outer(u, beta, c, v, ids, ctx.groups, ctx.mode)
        counts["grouped"] += 1
        pv.COUNTS["grouped"] = pv.COUNTS.get("grouped", 0) + 1
    else:
        dx = c[:, :, None] * v[:, None, :]
        if u is not None:
            dx = dx + beta[:, :, None] * u[:, None, :]
    counts["joint_vjp"] += 1
    return dx, dv, c * gain, c * y, c, dw, None, None, ds, None, None


register(
    "grouped(Tensor x,Tensor v,Tensor y,Tensor gain,Tensor bias,Tensor w,int budget,int layout,Tensor src,Tensor ids,int mode)->(Tensor,Tensor,Tensor,Tensor,Tensor)",
    grouped,
    setup_group,
    grad_group,
)


def lower_sum(g, variant):
    (joint,) = [n for n in g.nodes if isop(n, torch.ops.fg_pool.joint.default)]
    x = joint.args[0]
    assert isop(x, at.permute.default) and list(x.args[1]) == [0, 2, 1]
    view = x.args[0]
    assert isop(view, at.reshape.default) and view.args[1][0] == -1
    data = view.args[0]
    assert isop(data, at.index_select.default) and data.args[1] == 0
    src, _, ids = data.args
    assert len(data.users) == len(view.users) == 1
    late = find(x, torch.ops.fg_pair_vjp.late.default)
    assert set(x.users) == {joint, late} and late.args[0] is x
    assert (
        isop(ids, operator.getitem)
        and ids.args[1] == 2
        and isop(ids.args[0], torch.ops.fg_mega.plan.default)
    )
    mode = 16 if "SumBig" in variant else 8 if "SumTile" in variant else 1
    if "Lean" in variant:
        mode += 100
    joint.target = ops.grouped.default
    joint.args = (*joint.args, src, ids, mode)
    return mode


def thin(x):
    a, b = x.chunk(2, 1)
    if x.device.type == "npu":
        from group_gems import compact

        y = compact(x)
        counts["thin"] += 1
        bo.hit("F5")
    else:
        y = (a * a.sigmoid()) * b
    return y, x.new_empty(()).expand_as(a), x.new_empty(()).expand_as(x)


def setup_thin(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs)


def thin_grad(ctx, dy, u, g):
    (x,) = ctx.saved_tensors
    a, b = x.chunk(2, 1)
    if u is not None:
        from group_gems import gate_vjp

        assert g is not None and dy is not None
        dummy = x.new_empty(()).expand_as(a)
        result = gate_vjp(x, dummy, dummy, u, g, dy, 2)
        counts["gate_finish"] += 1
        return result
    s = a.sigmoid()
    v = dy * b
    return torch.cat((v * s + (v * a) * ((1 - s) * s), dy * (a * s)), 1)


def thin_force(x, u, ku, kg):
    if x.device.type == "npu":
        from group_gems import compact

        result = compact(x, u)
        counts["thin_force"] += 1
        return result
    a, b = x.chunk(2, 1)
    s = a.sigmoid()
    z = u * b
    return torch.cat((z * s + ((z * a) * (1 - s)) * s, u * (a * s)), 1)


def setup_tf(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs[:2])


def thin_force_grad(ctx, g):
    x, u = ctx.saved_tensors
    a, b = x.chunk(2, 1)
    if x.device.type == "npu" and not torch.is_grad_enabled():
        from group_gems import gate_vjp

        dummy = x.new_empty(()).expand_as(a)
        du = gate_vjp(x, dummy, dummy, u, g, None, 2)
        counts["gate_du"] += 1
        return None, du, u, g
    s = a.sigmoid()
    k = (1 - s) * s
    t = a * s
    q, p = g.chunk(2, 1)
    z = u * b
    dz = q * s + q * k * a
    ds = q * z + (q * (z * a)) * (1 - 2 * s)
    dt = p * u
    da = q * k * z + dt * s + (ds + dt * a) * k
    return torch.cat((da, dz * u), 1), p * t + dz * b, None, None


register("thin(Tensor x)->(Tensor,Tensor,Tensor)", thin, setup_thin, thin_grad)
register(
    "thin_force(Tensor x,Tensor u,Tensor ku,Tensor kg)->Tensor",
    thin_force,
    setup_tf,
    thin_force_grad,
)


def setup_slim(ctx, inputs, output):
    # Output a is a differentiable auxiliary. Saving it avoids retaining both
    # parents of x+y, while a higher order VJP can still traverse this edge.
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(output[0], inputs[2], inputs[3])


def grad_slim(ctx, extra, db, ds):
    a, q, w = ctx.saved_tensors
    if db is not None and ds is not None and a.device.type == "npu" and not torch.is_grad_enabled():
        from group_gems import pair

        da, dq, dw = pair(a, db, q, w, ds)
        counts["link_vjp"] += 1
        counts["lean"] += 1
    else:
        db = torch.zeros_like(a) if db is None else db
        ds = torch.zeros_like(w) if ds is None else ds
        da, dq, dw = db * w + ds * q, ds * a, (db * a).sum(1, True)
    if extra is not None:
        da = da + extra
    return da, da, dq, dw


register(
    "slim(Tensor x,Tensor y,Tensor q,Tensor w)->(Tensor,Tensor,Tensor)", link, setup_slim, grad_slim
)
