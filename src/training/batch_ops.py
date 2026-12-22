"""Opt-in DPA4C graph rules, identified by dataflow and metadata."""

import json
import os
import operator
from pathlib import Path
import torch

BRANCH = os.getenv("DPA4_BRANCH", "")


def enabled(i):
    return i in (4, 5) or (i >= 9 and f"{i:02d}" in BRANCH.split("_"))


HITS = {str(i): 0 for i in (4, 5, 9, 10, 11, 12, 13, 14)}
lib = torch.library.Library("dpa4_batch", "DEF")
lib.define("gate(Tensor a, Tensor b) -> (Tensor, Tensor, Tensor)")


def dv(x, c, packed=None):
    if x.device.type == "npu" and not torch.is_grad_enabled():
        for mode in (9, 10, 14):
            if enabled(mode):
                from _ascend.ops.dual_outer import reduce_rows

                val = reduce_rows(packed if mode == 14 else x, c, mode)
                if val is not None:
                    HITS[str(mode)] += 1
                    return val
    return (c[:, :, None] * x).sum(1)


def gate(a, b):
    if on("F5") and a.device.type == "npu":
        from _ascend.ops.dual_outer import gate_three

        hit("F5")
        return gate_three(a, b)
    s = a.sigmoid()
    t = a * s
    return s, t, t * b


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("gate", gate, key)


def setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs, *output[: 1 if enabled(11) else 2])


def gate_grad(ctx, ds, dt, dy):
    a, b, s, *saved = ctx.saved_tensors
    t = saved[0] if saved else a
    if a.device.type == "npu" and not torch.is_grad_enabled():
        from _ascend.ops.dual_outer import gate_adj

        val = gate_adj(a, b, s, t, ds, dt, dy, recompute=not saved)
        if val is not None:
            HITS["5"] += 1
            if not saved:
                HITS["11"] += 1
            return val
    if not saved:
        t = a * s
    q = dt + dy * b
    return q * s + (ds + q * a) * ((1 - s) * s), dy * t


torch.library.register_autograd("dpa4_batch::gate", gate_grad, setup_context=setup)


def lower(gm, outdir):
    graph = gm.graph
    at = torch.ops.aten
    rewrites = []
    if enabled(5):
        for s in list(graph.nodes):
            if s.target != at.sigmoid.default:
                continue
            a = s.args[0]
            if (
                a.target != operator.getitem
                or a.args[0].target != torch.ops.fg_partition.parts.default
            ):
                continue
            ts = [t for t in s.users if t.target == at.mul.Tensor and tuple(t.args) == (a, s)]
            if len(ts) != 1:
                continue
            t = ts[0]
            ys = [
                y
                for y in t.users
                if y.target == at.mul.Tensor
                and y.args[0] is t
                and getattr(y.args[1], "target", None) == operator.getitem
                and y.args[1].args[0] is a.args[0]
            ]
            if len(ys) != 1:
                continue
            y = ys[0]
            b = y.args[1]
            pos = {n: i for i, n in enumerate(graph.nodes)}
            if (
                a.meta["val"].shape != b.meta["val"].shape
                or pos[b] >= pos[s]
                or any(
                    getattr(getattr(n.target, "_schema", None), "is_mutable", False)
                    for n in pos
                    if pos[s] < pos[n] < pos[y]
                )
            ):
                continue
            with graph.inserting_before(s):
                out = graph.call_function(torch.ops.dpa4_batch.gate.default, (a, b))
                for j, old in enumerate((s, t, y)):
                    new = graph.call_function(operator.getitem, (out, j))
                    new.meta = old.meta.copy()
                    old.replace_all_uses_with(new)
            for old in (y, t, s):
                graph.erase_node(old)
            rewrites.append(dict(kind="gate", source=a.name, shape=list(a.meta["val"].shape)))
        assert len(rewrites) == 1, rewrites
    if enabled(12) or enabled(13):
        rewrites.append(lower_chain(graph))
    if on("F4") or on("F4a"):
        rewrites.append(lower_lookup(graph))
    if on("F6"):
        rewrites.append(lower_xyz(graph))
    Path(outdir, "batch-rules.json").write_text(
        json.dumps(dict(branch=BRANCH, rewrites=rewrites), indent=2)
    )


lib.define("chain(Tensor u, Tensor a, Tensor b, Tensor s, Tensor t) -> Tensor")


def chain(u, a, b, s, t):
    if enabled(12) and u.device.type == "npu":
        from _ascend.ops.dual_outer import gate_chain

        val = gate_chain(u, a, b, s, t)
        if val is not None:
            return val
        raise RuntimeError("Unvalidated gate layout")
    z = u * b
    right = u * t
    ds = torch.ops.aten.sigmoid_backward.default(z * a, s)
    left = (
        torch.ops.dpa4c_fusion6.mul_add.default(z, s, ds) if u.device.type == "npu" else z * s + ds
    )
    return torch.cat([torch.zeros_like(right), right], 1) + torch.cat(
        [left, torch.zeros_like(left)], 1
    )


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("chain", chain, key)


def setup_chain(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def chain_grad(ctx, g):
    u, a, b, s, t = ctx.saved_tensors
    if enabled(12) and u.device.type == "npu":
        HITS["12"] += 1
    if enabled(13) and u.device.type == "npu" and not torch.is_grad_enabled():
        from _ascend.ops.dual_outer import gate_chain

        val = gate_chain(u, a, b, s, t, g)
        if val is not None:
            HITS["13"] += 1
            return val
    q, p = g.chunk(2, 1)
    z = u * b
    k = z * a
    dk = torch.ops.aten.sigmoid_backward.default(q, s)
    dz = q * s + dk * a
    return p * t + dz * b, dk * z, dz * u, q * z + q * k * (1 - 2 * s), p * u


torch.library.register_autograd("dpa4_batch::chain", chain_grad, setup_context=setup_chain)


def lower_chain(graph):
    at = torch.ops.aten

    def unique(node, target, idx=0):
        vals = [n for n in node.users if n.target == target and n.args[idx] is node]
        assert len(vals) == 1, (node, target, vals)
        return vals[0]

    (gate_node,) = [n for n in graph.nodes if n.target == torch.ops.dpa4_batch.gate.default]
    a, b = gate_node.args
    views = {n.args[1]: n for n in gate_node.users if n.target == operator.getitem}
    s, t = views[0], views[1]
    right = unique(t, at.mul.Tensor, 1)
    u = right.args[0]
    z = unique(b, at.mul.Tensor, 1)
    k = unique(a, at.mul.Tensor, 1)
    ds = unique(k, at.sigmoid_backward.default)
    left = unique(ds, torch.ops.dpa4c_fusion6.mul_add.default, 2)
    assert z.args == (u, b) and k.args == (z, a) and ds.args == (k, s) and left.args == (z, s, ds)
    shape = a.meta["val"].shape
    assert len(shape) == 2 and all(
        n.meta["val"].shape == shape and n.meta["val"].dtype == torch.float32
        for n in (a, b, s, t, right, z, k, ds)
    )
    removed = {right, z, k, ds, left}
    cats = []
    for which, out in enumerate([right, left]):
        (cat,) = [n for n in out.users if n.target == at.cat.default]
        args, dim = cat.args
        assert len(args) == 3 and dim == 1 and args[1] is out
        for j in (0, 2):
            zero = args[j]
            assert (
                zero.target == at.new_zeros.default
                and zero.args[0] is out
                and list(zero.args[1]) == [shape[0], shape[1] if j == 2 * which else 0]
            )
            removed.add(zero)
        cats.append(cat)
        removed.add(cat)
    add = unique(cats[0], at.add.Tensor)
    assert list(add.args) == cats and add.kwargs.get("alpha", 1) == 1
    pos = {n: i for i, n in enumerate(graph.nodes)}
    assert all(set(n.users) <= removed | {add} for n in removed)
    assert all(
        not getattr(getattr(n.target, "_schema", None), "is_mutable", False)
        for n in pos
        if pos[right] <= pos[n] < pos[add]
    )
    with graph.inserting_before(add):
        new = graph.call_function(torch.ops.dpa4_batch.chain.default, (u, a, b, s, t))
        new.meta = add.meta.copy()
    add.replace_all_uses_with(new)
    for node in sorted(removed | {add}, key=pos.get, reverse=True):
        graph.erase_node(node)
    return dict(
        kind="chain",
        shape=list(shape),
        replaced=[n.name for n in sorted(removed | {add}, key=pos.get)],
    )


FHITS = {}
TOTALS = {}
FIRST = {}


def on(flag):
    return flag in BRANCH.split("_")


def hit(flag):
    FHITS[flag] = FHITS.get(flag, 0) + 1


def finish_step(i):
    wanted = {f for f in BRANCH.split("_") if f.startswith("F")}
    assert set(FHITS) == wanted and all(v >= 1 if not i else v == 1 for v in FHITS.values()), (
        i,
        BRANCH,
        FHITS,
    )
    if i == 0:
        FIRST.update(FHITS)
    for f in FHITS:
        TOTALS[f] = TOTALS.get(f, 0) + 1


lib.define("lookup(Tensor a, Tensor i, Tensor b, Tensor j) -> (Tensor, Tensor)")
lib.define("xyz(Tensor d) -> (Tensor, Tensor, Tensor, Tensor)")


def lookup(a, i, b, j):
    if a.device.type == "npu":
        from _ascend.ops.dual_outer import table_gate

        if on("F4a"):
            hit("F4a")
            b = b.index_select(0, j)
            j = torch.arange(j.numel(), dtype=torch.long, device=j.device)
        else:
            hit("F4")
        return table_gate(a, i, b, j)
    z = a.index_select(0, i) + b.index_select(0, j)
    x, y = z.chunk(2, 1)
    return (x * x.sigmoid()) * y, z


def setup_lookup(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs, output[1])
    ctx.mark_non_differentiable(output[1])


def grad_lookup(ctx, g, _):
    a, i, b, j, z = ctx.saved_tensors
    if g is None:
        return (None,) * 4
    if a.device.type == "npu" and not torch.is_grad_enabled():
        dz = torch.ops.dpa4c_fusion6.packed_backward.default(z, g)
    else:
        z = a.index_select(0, i) + b.index_select(0, j)
        x, y = z.chunk(2, 1)
        s = x.sigmoid()
        dz = torch.cat(((g * y) * (s + x * s * (1 - s)), g * (x * s)), 1)

    def scatter(t, idx):
        return torch.ops.aten.index_select_backward.default(dz, list(t.shape), 0, idx)

    return (
        scatter(a, i) if ctx.needs_input_grad[0] else None,
        None,
        scatter(b, j) if ctx.needs_input_grad[2] else None,
        None,
    )


def xyz(d):
    if d.device.type == "npu":
        from xf2_plane import xyz_second

        hit("F6")
        return xyz_second(d)
    x, y, z = d.unbind(1)
    c = 3**0.5
    return (
        x.clone(),
        y.clone(),
        z.clone(),
        torch.stack(
            (
                (x * c) * y,
                (y * c) * z,
                ((z * 3) * z - (x * x + y * y + z * z)) * 0.5,
                (x * c) * z,
                (x * x - y * y) * (c * 0.5),
            ),
            1,
        ),
    )


def setup_xyz(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def grad_xyz(ctx, gx, gy, gz, g):
    (d,) = ctx.saved_tensors
    x, y, z = d.unbind(1)
    c = 3**0.5
    a, b, h, e, f = g.unbind(1)
    return torch.stack(
        (
            gx + (a * y + e * z + f * x) * c - h * x,
            gy + (a * x + b * z - f * y) * c - h * y,
            gz + (b * y + e * x) * c + 2 * h * z,
        ),
        1,
    )


for key in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("lookup", lookup, key)
    lib.impl("xyz", xyz, key)
torch.library.register_autograd("dpa4_batch::lookup", grad_lookup, setup_context=setup_lookup)
torch.library.register_autograd("dpa4_batch::xyz", grad_xyz, setup_context=setup_xyz)


def lower_lookup(graph):
    at = torch.ops.aten
    matches = []
    for n in graph.nodes:
        if n.target != torch.ops.dpa4c_fusion6.packed.default:
            continue
        add = n.args[0]
        if add.target != at.add.Tensor or len(add.users) != 1 or add.kwargs.get("alpha", 1) != 1:
            continue
        if not all(
            x.target == at.index_select.default and x.args[1] == 0 and len(x.users) == 1
            for x in add.args
        ):
            continue
        u, v = add.args
        a, _, i = u.args
        b, _, j = v.args
        av, bv, iv, jv = [x.meta["val"] for x in (a, b, i, j)]
        if not (
            av.ndim == bv.ndim == 2
            and av.size(1) == bv.size(1)
            and av.size(1) % 2 == 0
            and av.dtype == bv.dtype == torch.float32
            and iv.shape == jv.shape
            and iv.ndim == 1
            and iv.dtype == jv.dtype == torch.int64
        ):
            continue
        pos = {node: k for k, node in enumerate(graph.nodes)}
        assert not any(
            getattr(getattr(node.target, "_schema", None), "is_mutable", False)
            for node in pos
            if min(pos[u], pos[v]) < pos[node] < pos[n]
        )
        matches.append((n, add, u, v, a, i, b, j))
    ((n, add, u, v, a, i, b, j),) = matches
    with graph.inserting_before(n):
        result = graph.call_function(torch.ops.dpa4_batch.lookup.default, (a, i, b, j))
        out = graph.call_function(operator.getitem, (result, 0))
        out.meta = n.meta.copy()
    n.replace_all_uses_with(out)
    for node in [n, add, u, v]:
        graph.erase_node(node)
    return dict(
        kind="lookup",
        sources=[x.name for x in (a, i, b, j)],
        removed=[x.name for x in (u, v, add, n)],
    )


def lower_xyz(graph):
    at = torch.ops.aten
    stacks = [n for n in graph.nodes if n.target == at.stack.default and n.args[1] == -1]
    matches = []
    for stack in stacks:
        sels = stack.args[0]
        if len(sels) != 3 or not all(
            x.target == at.select.int and x.args[1:] == (1, i) for i, x in enumerate(sels)
        ):
            continue
        d = sels[0].args[0]
        if not all(x.args[0] is d for x in sels) or d.meta["val"].shape[1:] != (3,):
            continue
        x, y, z = sels

        def tree(n):
            if n in sels:
                return ["x", "y", "z"][sels.index(n)]
            if isinstance(n, (int, float)):
                return n
            if n.target not in (at.mul.Tensor, at.add.Tensor, at.sub.Tensor) or n.kwargs:
                return None
            return (n.target, *map(tree, n.args))

        m, p, s = at.mul.Tensor, at.add.Tensor, at.sub.Tensor
        c = 3**0.5
        norm = (p, (p, (m, "x", "x"), (m, "y", "y")), (m, "z", "z"))
        expected = [
            (m, (m, "x", c), "y"),
            (m, (m, "y", c), "z"),
            (m, (s, (m, (m, "z", 3.0), "z"), norm), 0.5),
            (m, (m, "x", c), "z"),
            (m, (s, (m, "x", "x"), (m, "y", "y")), c * 0.5),
        ]
        for quad in stacks:
            if len(quad.args[0]) == 5 and [tree(a) for a in quad.args[0]] == expected:
                matches.append((d, x, y, z, quad))
    ((d, x, y, z, quad),) = matches
    pos = {node: i for i, node in enumerate(graph.nodes)}
    # A fresh div result with exactly three select views cannot be reached by
    # writes to unrelated tensors if every consumer is a pure non-aliasing op.
    private = (
        d.target == at.div.Tensor
        and set(d.users) == {x, y, z}
        and all(
            u.target in (at.mul.Tensor, at.ones_like.default, at.stack.default)
            for a in (x, y, z)
            for u in a.users
        )
    )
    assert private or not any(
        getattr(getattr(node.target, "_schema", None), "is_mutable", False)
        for node in pos
        if min(pos[x], pos[y], pos[z])
        <= pos[node]
        <= max(pos[u] for a in (x, y, z) for u in a.users)
    )
    with graph.inserting_before(min((x, y, z), key=pos.get)):
        out = graph.call_function(torch.ops.dpa4_batch.xyz.default, (d,))
        for j, n in enumerate((x, y, z, quad)):
            new = graph.call_function(operator.getitem, (out, j))
            new.meta = n.meta.copy()
            n.replace_all_uses_with(new)

    def prune(n):
        if n.users or n.target not in (
            at.mul.Tensor,
            at.add.Tensor,
            at.sub.Tensor,
            at.stack.default,
            at.select.int,
        ):
            return
        parents = list(n.all_input_nodes)
        graph.erase_node(n)
        for a in parents:
            prune(a)

    for n in (quad, x, y, z):
        prune(n)
    return dict(kind="xyz", source=d.name, shape=list(d.meta["val"].shape))
