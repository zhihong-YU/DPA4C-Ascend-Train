"""Private paired contraction boundary for an already expanded force graph.

The first and second contractions can depend on each other through the model.
Two private autograd edges transport factors, never activation data across steps.
Only the composite is exposed by the graph pass. No hooks or global tensor cache.
"""

import json
import operator
import batch_ops as bo
from pathlib import Path

import torch

lib = torch.library.Library("fg_pair_vjp", "DEF")
lib.define("early(Tensor x, Tensor v) -> (Tensor, Tensor, Tensor, Tensor)")
lib.define("late(Tensor x, Tensor b, Tensor ku, Tensor hb, Tensor packed) -> Tensor")
ops = torch.ops.fg_pair_vjp
COUNTS = {"fused": 0, "fallback": 0}


def early(x, v):
    if x.device.type == "npu" and (bo.on("F2") or bo.on("F3")):
        from _ascend.ops.dual_outer import early_sum

        y, p = early_sum(x, v, bo.on("F3"))
        bo.hit("F3" if bo.on("F3") else "F2")
    else:
        y = (x * v[:, None, :]).sum(-1)
        p = x.transpose(1, 2).contiguous()
    return y, v.new_empty(()).expand_as(v), y.new_empty(()).expand_as(y), p


def late(x, b, ku, hb, packed):
    if x.device.type == "npu" and bo.on("F1"):
        from _ascend.ops.dual_outer import reduce_rows

        y = reduce_rows(packed, b, 14)
        if y is None:
            raise ValueError("unsupported late contraction")
        bo.hit("F1")
        return y
    return (b[:, :, None].expand_as(x) * x).sum(1, keepdim=True).squeeze(1)


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("early", early, key)
    lib.impl("late", late, key)


def setup(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs[:2])


def setup_early(ctx, inputs, output):
    x, v = inputs
    ctx.set_materialize_grads(False)
    # Retain the original version check and graph for double backward.
    if bo.enabled(14) and ctx.needs_input_grad[1]:
        ctx.save_for_backward(x, v, output[3])
        ctx.mark_non_differentiable(output[3])
    else:
        ctx.save_for_backward(x, v)


def late_vjp(ctx, u):
    if u is None:
        return None, None, None, None, None
    x, b = ctx.saved_tensors
    if ctx.needs_input_grad[1] and x.device.type == "npu" and not torch.is_grad_enabled():
        from pool_gems import dot
        from edge_rules import counts

        u = u.contiguous()
        db = dot(x, u)[0]
        counts["dot_backward"] += 1
    else:
        db = (x * u[:, None, :]).sum(2) if ctx.needs_input_grad[1] else None
    if not ctx.needs_input_grad[0]:
        return None, db, None, None, None
    if torch.is_grad_enabled():
        # Differentiating through the VJP needs the ordinary individual edges.
        return u[:, None, :] * b[:, :, None], db, None, None, None
    # Both factors are live only within this autograd invocation. The first
    # contraction waits for both edges even when its own output is unused.
    return None, db, u, b, None


def early_vjp(ctx, c, u, b, unused):
    x, v, *packed = ctx.saved_tensors
    dv = bo.dv(x, c, *packed) if c is not None and ctx.needs_input_grad[1] else None
    dx = None
    if ctx.needs_input_grad[0]:
        if (u is None) != (b is None):
            raise RuntimeError("Incomplete paired VJP")
        if u is None:
            if c is not None:
                dx = c[:, :, None] * v[:, None, :]
        elif c is None:
            dx = u[:, None, :] * b[:, :, None]
        else:
            dx = combine(u, b, c, v)
    return dx, dv


def combine(u, b, c, v):
    if v.device.type == "npu":
        from _ascend.ops.dual_outer import dual_outer

        if not COUNTS["fused"]:
            print(
                "DUAL_LAYOUT",
                [(tuple(t.shape), t.stride()) for t in (u, b, c, v)],
                flush=True,
            )
        out = dual_outer(u, b, c, v)
        if out is not None:
            COUNTS["fused"] += 1
            return out
        COUNTS["fallback"] += 1
    return u[:, None, :] * b[:, :, None] + c[:, :, None] * v[:, None, :]


torch.library.register_autograd("fg_pair_vjp::early", early_vjp, setup_context=setup_early)
torch.library.register_autograd("fg_pair_vjp::late", late_vjp, setup_context=setup)


def paired(x, v, fn):
    y, ku, hb, packed = ops.early.default(x, v)
    b = fn(y)
    return y, ops.late.default(x, b, ku, hb, packed)


lib.define("activated(Tensor a, Tensor v, int h, int k) -> (Tensor, Tensor, Tensor, Tensor)")


def activated(a, v, h, k):
    x = torch.tanh(a).reshape(-1, h, k)
    return (*early(x, v), x)


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("activated", activated, key)


def save_act(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(output[3], inputs[1])


def act_vjp(ctx, c, u, b, extra):
    x, v, *packed = ctx.saved_tensors
    dv = bo.dv(x, c, *packed) if c is not None and ctx.needs_input_grad[1] else None
    if not ctx.needs_input_grad[0]:
        return None, dv, None, None
    if (u is None) != (b is None):
        raise RuntimeError("Incomplete activation VJP")
    if (
        x.device.type == "npu"
        and not torch.is_grad_enabled()
        and extra is None
        and u is not None
        and c is not None
    ):
        from _ascend.ops.dual_outer import dual_outer

        out = dual_outer(u, b, c, v, x)
        if out is not None:
            COUNTS["fused"] += 1
            return out.flatten(1), dv, None, None
        COUNTS["fallback"] += 1
    dx = extra
    if u is not None:
        term = u[:, None, :] * b[:, :, None]
        dx = term if dx is None else dx + term
    if c is not None:
        term = c[:, :, None] * v[:, None, :]
        dx = term if dx is None else dx + term
    da = None if dx is None else (dx * (1 - x * x)).flatten(1)
    return da, dv, None, None


torch.library.register_autograd("fg_pair_vjp::activated", act_vjp, setup_context=save_act)


def lower(gm, outdir):
    at = torch.ops.aten
    graph = gm.graph
    rows = []

    def isop(n, t):
        return isinstance(n, torch.fx.Node) and n.op == "call_function" and n.target == t

    def single(n, t):
        if len(n.users) == 1:
            u = next(iter(n.users))
            if isop(u, t):
                return u

    def branch(x, m):
        if not isop(m, at.mul.Tensor):
            return
        z = single(m, at.sum.dim_IntList)
        if z is None or len(z.args[1]) != 1 or z.kwargs:
            return
        axis = z.args[1][0] % 3
        keep = len(z.args) > 2 and z.args[2]
        w = m.args[1] if m.args[0] is x else m.args[0]
        chain = [m]
        if axis == 1 and keep:
            s = single(z, at.squeeze.dim)
            if s is None or s.args[1] % 3 != 1 or not isop(w, at.expand.default):
                return
            if list(w.args[1]) != list(x.meta["val"].shape):
                return
            chain.extend([z, w])
            w = w.args[0]
        elif axis == 2 and not keep:
            s = z
        else:
            return
        if not isop(w, at.unsqueeze.default) or w.args[1] % 3 != 3 - axis:
            return
        a = w.args[0]
        av = a.meta.get("val")
        xm = x.meta["val"]
        if av is None or av.dtype != xm.dtype or tuple(av.shape) != (xm.size(0), xm.size(axis)):
            return
        return axis, s, a, chain + [w]

    pos = {n: i for i, n in enumerate(graph.nodes)}
    for x in list(graph.nodes):
        xm = x.meta.get("val")
        if (
            not isinstance(xm, torch.Tensor)
            or xm.ndim != 3
            or xm.dtype != torch.float32
            or not xm.is_contiguous()
            or len(x.users) != 2
        ):
            continue
        branches = [branch(x, m) for m in x.users]
        if not all(branches) or {r[0] for r in branches} != {1, 2}:
            continue
        (_, z, b, tail), (_, y, v, head) = sorted(branches, key=lambda r: r[0])
        if pos[y] >= pos[z]:
            continue
        # Never move a product across a dispatcher write. The graph is
        # functional here. Version counters guard mutations outside the graph.
        if any(
            getattr(getattr(n.target, "_schema", None), "is_mutable", False)
            for n in pos
            if pos[head[0]] < pos[n] < pos[y] or pos[tail[0]] < pos[n] < pos[z]
        ):
            continue
        act = x.args[0] if x.target in (at.reshape.default, at.view.default) else None
        use_act = bo.enabled(8) and (
            isop(act, at.tanh.default)
            and len(act.users) == 1
            and tuple(act.meta["val"].shape) == (xm.shape[0], xm.shape[1] * xm.shape[2])
        )
        if use_act and any(
            getattr(getattr(n.target, "_schema", None), "is_mutable", False)
            for n in pos
            if pos[act] < pos[n] < pos[y]
        ):
            continue
        with graph.inserting_before(y):
            if use_act:
                bundle = graph.call_function(
                    ops.activated.default, (act.args[0], v, xm.size(1), xm.size(2))
                )
                shared = graph.call_function(operator.getitem, (bundle, 3))
                shared.meta = x.meta.copy()
            else:
                bundle = graph.call_function(ops.early.default, (x, v))
                shared = x
            yy, ku, hb, packed = [
                graph.call_function(operator.getitem, (bundle, i)) for i in range(4)
            ]
        with graph.inserting_before(z):
            zz = graph.call_function(ops.late.default, (shared, b, ku, hb, packed))
        yy.meta = y.meta.copy()
        zz.meta = z.meta.copy()
        rows.append(
            dict(
                shared=x.name,
                activated=use_act,
                v=v.name,
                b=b.name,
                first=y.name,
                second=z.name,
                shape=list(xm.shape),
            )
        )
        y.replace_all_uses_with(yy)
        z.replace_all_uses_with(zz)
        for n in [z, y, *reversed(tail[:2]), *tail[2:], *head]:
            if not n.users:
                graph.erase_node(n)
        if use_act:
            assert not x.users
            graph.erase_node(x)
            graph.erase_node(act)
    import partition

    groups = partition.lower(gm)
    bo.lower(gm, outdir)
    Path(outdir, "parts.json").write_text(json.dumps(groups, indent=2))
    graph.lint()
    gm.recompile()
    Path(outdir, "paired-vjp.json").write_text(json.dumps(rows, indent=2))
    if len(rows) != 1:
        raise RuntimeError(f"Expected one verified pair, got {rows}")
    return rows
