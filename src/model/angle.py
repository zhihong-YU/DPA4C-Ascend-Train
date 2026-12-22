"""Fuse the complete real l=0..3 basis and its explicit force pullback."""

import torch
import operator
import math
from edge_rules import at, isop, find, erase_dead, counts
import batch_ops as bo

lib = torch.library.Library("fg_angular", "DEF")
lib.define("feature(Tensor d, Tensor mask) -> Tensor")
lib.define("pull(Tensor d, Tensor mask, Tensor g) -> Tensor")


def reference(d, m):
    x, y, z = d.unbind(1)
    a = math.sqrt(3)
    r = x * x + y * y + z * z
    return (
        torch.stack(
            [
                torch.ones_like(x),
                x,
                y,
                z,
                (a * x) * y,
                (a * y) * z,
                (3 * z * z - r) * 0.5,
                a * x * z,
                (a * 0.5) * (x * x - y * y),
                math.sqrt(5 / 8) * y * (3 * x * x - y * y),
                math.sqrt(15) * x * y * z,
                math.sqrt(3 / 8) * y * (5 * z * z - r),
                0.5 * z * (5 * z * z - 3 * r),
                math.sqrt(3 / 8) * x * (5 * z * z - r),
                math.sqrt(15) / 2 * z * (x * x - y * y),
                math.sqrt(5 / 8) * x * (x * x - 3 * y * y),
            ],
            1,
        )
        * m
    )


def cpu_pull(d, m, g):
    x, y, z = d.unbind(1)
    r = x * x + y * y + z * z
    return (
        torch.stack(
            [
                g[:, 1] * (1.0)
                + g[:, 4] * (y * 1.7320508075688772)
                + g[:, 6] * (-x)
                + g[:, 7] * (z * 1.7320508075688772)
                + g[:, 8] * (x * 1.7320508075688772)
                + g[:, 9] * ((6.0 * 0.7905694150420949) * x * y)
                + g[:, 10] * (3.872983346207417 * y * z)
                + g[:, 11] * (-2.0 * 0.6123724356957945 * x * y)
                + g[:, 12] * (-3.0 * x * z)
                + g[:, 13] * (0.6123724356957945 * (5.0 * z * z - r - 2.0 * x * x))
                + g[:, 14] * (3.872983346207417 * x * z)
                + g[:, 15] * ((3.0 * 0.7905694150420949) * (x * x - y * y)),
                g[:, 2] * (1.0)
                + g[:, 4] * (x * 1.7320508075688772)
                + g[:, 5] * (z * 1.7320508075688772)
                + g[:, 6] * (-y)
                + g[:, 8] * (-y * 1.7320508075688772)
                + g[:, 9] * ((3.0 * 0.7905694150420949) * (x * x - y * y))
                + g[:, 10] * (3.872983346207417 * x * z)
                + g[:, 11] * (0.6123724356957945 * (5.0 * z * z - r - 2.0 * y * y))
                + g[:, 12] * (-3.0 * y * z)
                + g[:, 13] * (-2.0 * 0.6123724356957945 * x * y)
                + g[:, 14] * (-3.872983346207417 * y * z)
                + g[:, 15] * ((-6.0 * 0.7905694150420949) * x * y),
                g[:, 3] * (1.0)
                + g[:, 5] * (y * 1.7320508075688772)
                + g[:, 6] * (z * 2.0)
                + g[:, 7] * (x * 1.7320508075688772)
                + g[:, 10] * (3.872983346207417 * x * y)
                + g[:, 11] * (8.0 * 0.6123724356957945 * y * z)
                + g[:, 12] * (4.5 * z * z - 1.5 * r)
                + g[:, 13] * (8.0 * 0.6123724356957945 * x * z)
                + g[:, 14] * (1.9364916731037085 * (x * x - y * y)),
            ],
            1,
        )
        * m
    )


def feature(d, m):
    if d.device.type != "npu":
        return reference(d, m)
    from angular_gems import angular

    out = angular(d, m, d, 0)
    counts["harm"] += 1
    bo.hit("F6")
    return out


def pull(d, m, g):
    if d.device.type != "npu":
        return cpu_pull(d, m, g)
    from angular_gems import angular

    counts["pull"] += 1
    return angular(d, m, g, 1)


def setup(ctx, inputs, output):
    assert not inputs[1].requires_grad
    ctx.save_for_backward(*inputs)


def grad_feat(ctx, grad):
    d, m = ctx.saved_tensors
    return torch.ops.fg_angular.pull.default(d, m, grad), None


def grad_pull(ctx, grad):
    d, m, g = ctx.saved_tensors
    if g.device.type == "npu" and not torch.is_grad_enabled():
        from angular_gems import angular

        counts["jvp"] += 1
        from angular_gems import hessian_vec

        dx = None
        if ctx.needs_input_grad[0]:
            dx = hessian_vec(d, m, g, grad)
            counts["hvp"] += 1
        return dx, None, angular(d, m, grad, 2)
    counts["differentiable_pull"] += 1
    need_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        x = d.clone().requires_grad_(True)
        y = g.clone().requires_grad_(True)
        dx, dg = torch.autograd.grad(cpu_pull(x, m, y), (x, y), grad, create_graph=need_graph)
    return dx, None, dg


for key in ("CPU", "PrivateUse1"):
    lib.impl("feature", feature, key)
    lib.impl("pull", pull, key)
torch.library.register_autograd("fg_angular::feature", grad_feat, setup_context=setup)
torch.library.register_autograd("fg_angular::pull", grad_pull, setup_context=setup)


def lower(g):
    # Only rewrite a closed parameter-free degree-3 angular branch. Match both consumers.
    (xyz,) = [n for n in g.nodes if isop(n, torch.ops.dpa4_batch.xyz.default)]
    d = xyz.args[0]
    (second,) = [q for q in xyz.users if q.args[1] == 3]
    cat = find(second, at.cat.default)
    cols = cat.args[0]
    assert len(cols) == 4 and cols[2] is second and isop(cols[0], at.unsqueeze.default)
    assert [len(x.args[0]) for x in [cols[1], cols[3]] if isop(x, at.stack.default)] == [3, 7]
    feat = find(cat, at.mul.Tensor)
    m = feat.args[1]
    (first,) = [
        q
        for q in m.users
        if isop(q, at.mul.Tensor)
        and isop(q.args[0], at.permute.default)
        and len([z for z in q.users if isop(z, at.slice.Tensor)]) == 4
    ]
    assert sorted((q.args[2], q.args[3]) for q in first.users) == [(0, 1), (1, 4), (4, 9), (9, 16)]
    v = first.args[0]
    valid = set([d, m, v])
    dead = set()
    for n in list(g.nodes):
        if n in valid:
            continue
        if n.op == "get_attr" and str(n.target).startswith("_fusion6_scalar_"):
            valid.add(n)
            continue
        if (
            n is xyz
            or n is first
            or (
                any(q in dead for q in n.all_input_nodes)
                and all(q in valid for q in n.all_input_nodes)
            )
        ):
            if n is not feat and any(q is feat for q in n.all_input_nodes):
                continue
            dead.add(n)
            valid.add(n)
    # The pullback enters the normalized-vector derivative via both negation and division.
    (end,) = [
        q
        for q in dead
        if isop(q, at.add.Tensor)
        and any(isop(t, at.neg.default) for t in q.users)
        and any(isop(t, at.div.Tensor) for t in q.users)
    ]
    needed = set()

    def rec(n):
        if n in needed or n not in dead:
            return
        needed.add(n)
        for a in n.all_input_nodes:
            rec(a)

    rec(feat)
    rec(end)
    needed.update(q for q in first.users if not q.users and isop(q, at.slice.Tensor))
    assert first in needed and xyz in needed and len(needed) > 100
    assert all(n in (feat, end) or all(q in needed for q in n.users) for n in needed)
    for old, op, args in [(end, torch.ops.fg_angular.pull.default, (d, m, v))]:
        with g.inserting_before(old):
            new = g.call_function(op, args)
            new.meta.update(old.meta)
            old.replace_all_uses_with(new)
    removed = 0
    for n in reversed(list(g.nodes)):
        if n in needed and not n.users:
            g.erase_node(n)
            removed += 1
    assert xyz in g.nodes and feat in g.nodes and end not in g.nodes and removed > 65
    return removed
