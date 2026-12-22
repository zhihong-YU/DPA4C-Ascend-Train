"""Autograd and guarded graph matching; kernel hosts contain no torch arithmetic."""

import json
from pathlib import Path

import torch

LIB = torch.library.Library("dpa4c_fusion6", "DEF")
for schema in [
    "packed(Tensor z) -> Tensor",
    "packed_backward(Tensor z, Tensor g) -> Tensor",
    "packed_double_backward(Tensor z, Tensor g, Tensor u) -> (Tensor, Tensor)",
    "contract(Tensor x, Tensor v, int axis) -> Tensor",
    "contract_backward(Tensor x, Tensor v, Tensor g, int axis) -> (Tensor, Tensor)",
]:
    LIB.define(schema)


def parts(z):
    return z.chunk(2, dim=1)


def packed_ref(z):
    x, y = parts(z)
    return (x * torch.sigmoid(x)) * y


def packed_bwd_ref(z, g):
    x, y = parts(z)
    s = torch.sigmoid(x)
    p = x * s
    d = s + p * (1 - s)
    return torch.cat(((g * y) * d, g * p), 1)


def packed_dd_ref(z, g, u):
    x, y = parts(z)
    a, b = parts(u)
    s = torch.sigmoid(x)
    p = x * s
    d = s + p * (1 - s)
    q = s * (1 - s) * (2 + x * (1 - 2 * s))
    return (
        torch.cat(((a * g * y) * q + (b * g) * d, (a * g) * d), 1),
        (a * y) * d + b * p,
    )


def shape(x, v, axis):
    h, k = (
        (x.shape[1] // v.shape[1], v.shape[1])
        if axis == 2
        else (v.shape[1], x.shape[1] // v.shape[1])
    )
    return x.shape[0], h, k


def broad(v, axis):
    return v.unsqueeze(1 if axis == 2 else 2)


def contract_ref(x, v, axis):
    return (torch.tanh(x.reshape(shape(x, v, axis))) * broad(v, axis)).sum(axis)


def contract_bwd_ref(x, v, g, axis):
    t = torch.tanh(x.reshape(shape(x, v, axis)))
    gb = broad(g, 3 - axis)
    vb = broad(v, axis)
    return (gb * vb * (1 - t * t)).reshape(x.shape), (t * gb).sum(3 - axis)


def npu(name):
    def run(*args):
        from flag_gems.fused import dpa4c_fusion6

        return getattr(dpa4c_fusion6, name)(*args)

    return run


refs = {
    "packed": packed_ref,
    "packed_backward": packed_bwd_ref,
    "packed_double_backward": packed_dd_ref,
    "contract": contract_ref,
    "contract_backward": contract_bwd_ref,
}
for op, fn in refs.items():
    LIB.impl(op, fn, "CPU")
for op, name in [
    ("packed", "packed_swiglu"),
    ("packed_backward", "packed_swiglu_backward"),
    ("packed_double_backward", "packed_swiglu_double_backward"),
    ("contract", "tanh_contract"),
    ("contract_backward", "tanh_contract_backward"),
]:
    LIB.impl(op, npu(name), "PrivateUse1")
LIB.impl(
    "packed",
    lambda z: torch.empty((z.shape[0], z.shape[1] // 2), device=z.device, dtype=z.dtype),
    "Meta",
)
LIB.impl(
    "packed_backward",
    lambda z, g: torch.empty(z.shape, device=z.device, dtype=z.dtype),
    "Meta",
)
LIB.impl(
    "packed_double_backward",
    lambda z, g, u: (
        torch.empty(z.shape, device=z.device, dtype=z.dtype),
        torch.empty(g.shape, device=g.device, dtype=g.dtype),
    ),
    "Meta",
)
LIB.impl(
    "contract",
    lambda x, v, axis: torch.empty(
        (x.shape[0], shape(x, v, axis)[1 if axis == 2 else 2]),
        device=x.device,
        dtype=x.dtype,
    ),
    "Meta",
)
LIB.impl(
    "contract_backward",
    lambda x, v, g, axis: (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(v.shape, device=v.device, dtype=v.dtype),
    ),
    "Meta",
)


def setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def pack_bwd(ctx, g):
    return torch.ops.dpa4c_fusion6.packed_backward.default(ctx.saved_tensors[0], g)


def pack_dd(ctx, u):
    return torch.ops.dpa4c_fusion6.packed_double_backward.default(*ctx.saved_tensors, u)


def pack_ddd(ctx, p, r):
    z, g, u = ctx.saved_tensors
    x, y = parts(z)
    a, b = parts(u)
    if p is None:
        p = torch.zeros_like(z)
    if r is None:
        r = torch.zeros_like(g)
    px, py = parts(p)
    s = torch.sigmoid(x)
    t = s * (1 - s)
    v = 1 - 2 * s
    f = x * s
    d = s + f * (1 - s)
    q = t * (2 + x * v)
    w = t * v * (3 + x * v) - 2 * x * t * t
    dx = px * (a * g * y * w + b * g * q) + py * a * g * q + r * (a * y * q + b * d)
    dy = px * a * g * q + r * a * d
    dg = px * (a * y * q + b * d) + py * a * d
    da = px * g * y * q + py * g * d + r * y * d
    db = px * g * d + r * f
    return torch.cat((dx, dy), 1), dg, torch.cat((da, db), 1)


for op, fn in [
    ("packed", pack_bwd),
    ("packed_backward", pack_dd),
    ("packed_double_backward", pack_ddd),
]:
    torch.library.register_autograd("dpa4c_fusion6::" + op, fn, setup_context=setup)


def contract_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-1])
    ctx.axis = inputs[-1]


def contract_bwd(ctx, g):
    return (
        *torch.ops.dpa4c_fusion6.contract_backward.default(*ctx.saved_tensors, g, ctx.axis),
        None,
    )


def contract_dd(ctx, a, b):
    x, v, g = ctx.saved_tensors
    axis = ctx.axis
    t = torch.tanh(x.reshape(shape(x, v, axis)))
    d = 1 - t * t
    if a is None:
        a = torch.zeros_like(x)
    if b is None:
        b = torch.zeros_like(v)
    aa = a.reshape(t.shape)
    gb = broad(g, 3 - axis)
    vb = broad(v, axis)
    bb = broad(b, axis)
    dx = aa * gb * vb * (-2 * t * d) + bb * gb * d
    dv = (aa * d * gb).sum(3 - axis)
    dg = (aa * d * vb + t * bb).sum(axis)
    return dx.reshape(x.shape), dv, dg, None


torch.library.register_autograd(
    "dpa4c_fusion6::contract", contract_bwd, setup_context=contract_setup
)
torch.library.register_autograd(
    "dpa4c_fusion6::contract_backward", contract_dd, setup_context=contract_setup
)


def val(n):
    return n.meta.get("val") if isinstance(n, torch.fx.Node) else None


def target(n, t):
    return isinstance(n, torch.fx.Node) and n.op == "call_function" and n.target == t


def prune(gm, nodes):
    for n in nodes:
        if n in gm.graph.nodes and not n.users and n.op == "call_function":
            gm.graph.erase_node(n)


def lower_fusion6(gm, out, enable_contract=False):
    rows = []
    for z in list(gm.graph.nodes):
        if not target(z, torch.ops.dpa4c_fused.swiglu.default):
            continue
        a, b = z.args
        x = a.args[0] if target(a, torch.ops.aten.slice.Tensor) else None
        if not target(b, torch.ops.aten.slice.Tensor) or b.args[0] is not x:
            continue
        xm = val(x)
        if xm is None or xm.ndim != 2 or xm.dtype != torch.float32 or xm.shape[1] % 2:
            continue
        h = xm.shape[1] // 2
        if (
            tuple(a.args[1:]) not in ((1, 0, h), (1, 0, h, 1))
            or b.args[1] != 1
            or b.args[2] != h
            or b.args[3] < 2 * h
            or (len(b.args) > 4 and b.args[4] != 1)
        ):
            continue
        if val(a).shape != (xm.shape[0], h) or val(b).shape != val(a).shape:
            continue
        if len(a.users) != 1 or len(b.users) != 1:
            continue
        with gm.graph.inserting_before(z):
            new = gm.graph.call_function(torch.ops.dpa4c_fusion6.packed.default, (x,))
        new.meta = z.meta
        z.replace_all_uses_with(new)
        gm.graph.erase_node(z)
        prune(gm, [a, b])
        rows.append(
            dict(
                kind="packed_gate",
                input=x.name,
                shape=list(xm.shape),
                stride=list(xm.stride()),
            )
        )
    for s in list(gm.graph.nodes) if enable_contract else []:
        if not target(s, torch.ops.aten.sum.dim_IntList) or len(s.args) < 2 or len(s.args[1]) != 1:
            continue
        axis = int(s.args[1][0])
        axis = axis % 3
        if axis not in (1, 2):
            continue
        m = s.args[0]
        if not target(m, torch.ops.aten.mul.Tensor) or len(m.users) != 1:
            continue
        found = None
        for tv, v in (m.args, tuple(reversed(m.args))):
            if not (
                isinstance(tv, torch.fx.Node)
                and tv.target
                in (
                    torch.ops.aten.reshape.default,
                    torch.ops.aten.view.default,
                    torch.ops.aten._unsafe_view.default,
                )
            ):
                continue
            t = tv.args[0]
            if not target(t, torch.ops.aten.tanh.default):
                continue
            x = t.args[0]
            xm = val(x)
            tm = val(tv)
            vm = val(v)
            if (
                xm is None
                or tm is None
                or vm is None
                or tm.ndim != 3
                or xm.ndim != 2
                or xm.dtype != torch.float32
            ):
                continue
            n, h, k = tm.shape
            if xm.shape != (n, h * k) or not (0 < h <= 256 and 0 < k <= 64):
                continue
            compact = v
            chain = []
            while isinstance(compact, torch.fx.Node) and compact.target in (
                torch.ops.aten.expand.default,
                torch.ops.aten.unsqueeze.default,
            ):
                chain.append(compact)
                compact = compact.args[0]
            cm = val(compact)
            if cm is None or cm.dtype != torch.float32 or cm.shape != (n, k if axis == 2 else h):
                continue
            # Broadcasting must be along the unreduced output axis, never infer from element count alone.
            if axis == 2 and not (
                vm.shape in ((n, 1, k), (n, h, k)) and (vm.shape[1] == 1 or vm.stride(1) == 0)
            ):
                continue
            if axis == 1 and not (
                vm.shape in ((n, h, 1), (n, h, k)) and (vm.shape[2] == 1 or vm.stride(2) == 0)
            ):
                continue
            found = (x, t, tv, compact, chain)
            break
        if found is None:
            continue
        x, t, tv, compact, chain = found
        keep = bool(s.args[2]) if len(s.args) > 2 else bool(s.kwargs.get("keepdim", False))
        with gm.graph.inserting_before(s):
            new = gm.graph.call_function(
                torch.ops.dpa4c_fusion6.contract.default, (x, compact, axis)
            )
            if keep:
                new = gm.graph.call_function(torch.ops.aten.unsqueeze.default, (new, axis))
        new.meta = s.meta
        s.replace_all_uses_with(new)
        gm.graph.erase_node(s)
        prune(gm, [m, *chain, tv, t])
        rows.append(
            dict(
                kind="tanh_broadcast_mul_sum",
                input=x.name,
                vector=compact.name,
                axis=axis,
                keepdim=keep,
                shape=list(val(tv).shape),
                stride=list(val(x).stride()),
            )
        )
    rows.extend(lower_mul_add(gm, out))
    gm.graph.lint()
    gm.recompile()
    Path(out, "fusion6-rewrites.json").write_text(json.dumps(rows, indent=2) + "\n")
    assert sum(r["kind"] == "packed_gate" for r in rows) == 2, rows
    assert sum(r["kind"] == "tanh_broadcast_mul_sum" for r in rows) == (
        2 if enable_contract else 0
    ), rows
    return rows


LIB.define("mul_add(Tensor a, Tensor b, Tensor c) -> Tensor")
LIB.impl("mul_add", lambda a, b, c: (a * b) + c, "CPU")
LIB.impl("mul_add", npu("mul_add"), "PrivateUse1")
LIB.impl(
    "mul_add",
    lambda a, b, c: torch.empty(
        torch.broadcast_shapes(a.shape, b.shape, c.shape),
        dtype=a.dtype,
        device=a.device,
    ),
    "Meta",
)


def fma_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2])
    ctx.shapes = [t.shape for t in inputs]


def fma_backward(ctx, g):
    a, b = ctx.saved_tensors
    return (
        (g * b).sum_to_size(ctx.shapes[0]) if ctx.needs_input_grad[0] else None,
        (g * a).sum_to_size(ctx.shapes[1]) if ctx.needs_input_grad[1] else None,
        g.sum_to_size(ctx.shapes[2]) if ctx.needs_input_grad[2] else None,
    )


torch.library.register_autograd("dpa4c_fusion6::mul_add", fma_backward, setup_context=fma_setup)


def lower_mul_add(gm, out, min_elements=32768, device="npu"):
    import math

    rows = []
    for z in list(gm.graph.nodes):
        if not target(z, torch.ops.aten.add.Tensor) or z.kwargs.get("alpha", 1) != 1:
            continue
        zm = val(z)
        if (
            zm is None
            or zm.dtype != torch.float32
            or zm.numel() < min_elements
            or not zm.is_contiguous()
        ):
            continue
        found = None
        for i, m in enumerate(z.args[:2]):
            if (
                not (target(m, torch.ops.aten.mul.Tensor) or target(m, torch.ops.aten.mul.Scalar))
                or len(m.users) != 1
            ):
                continue
            operands = [*m.args[:2], z.args[1 - i]]
            ok = True
            for a in operands:
                am = val(a)
                if isinstance(a, torch.fx.Node):
                    if (
                        am is None
                        or am.dtype != torch.float32
                        or (am.ndim != 0 and (am.shape != zm.shape or am.stride() != zm.stride()))
                    ):
                        ok = False
                elif not isinstance(a, (float, int)) or not math.isfinite(a) or abs(a) > 3e38:
                    ok = False
            if ok:
                found = (m, operands)
                break
        if found is None:
            continue
        m, operands = found
        args = []
        with gm.graph.inserting_before(z):
            for i, a in enumerate(operands):
                if isinstance(a, torch.fx.Node):
                    args.append(a)
                else:
                    name = "_fusion6_scalar_" + z.name + "_" + str(i)
                    t = torch.tensor(float(a), dtype=torch.float32, device=device)
                    gm.register_buffer(name, t)
                    node = gm.graph.get_attr(name)
                    node.meta = {"val": torch.tensor(float(a), dtype=torch.float32)}
                    args.append(node)
            new = gm.graph.call_function(torch.ops.dpa4c_fusion6.mul_add.default, tuple(args))
        new.meta = z.meta
        z.replace_all_uses_with(new)
        gm.graph.erase_node(z)
        gm.graph.erase_node(m)
        rows.append(
            dict(
                kind="mul_add",
                mul=m.name,
                add=z.name,
                shape=list(zm.shape),
                stride=list(zm.stride()),
                operands=[a.name if isinstance(a, torch.fx.Node) else a for a in operands],
                qualification="Unshared product; same physical tensor layout or scalar; FP32 arithmetic; all other users retained.",
            )
        )
    gm.graph.lint()
    gm.recompile()
    Path(out, "mul-add-rewrites.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows
