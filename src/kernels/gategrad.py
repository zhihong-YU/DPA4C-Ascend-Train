"""Overlap the weight adjoint with the independent reverse gate operation."""

import torch
import operator
import group_rules
from edge_rules import counts, isop
from gp_rules import register, ops
from projected import _streams


def execute(x, a, r, k, l, t):
    import gatepipe

    if gatepipe.ready(a):
        return gatepipe.run(a, r, x, t)
    from rightmm import right

    u = right(a, r, "force")
    z = group_rules.thin_force(x, u, k, l)
    return right(z, t, "projection"), u, z


def save(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs[:3], inputs[-1], output[1], output[2])


def grad(ctx, dv, extra_u, extra_z):
    assert extra_u is extra_z is None
    x, a, r, t, u, z = ctx.saved_tensors
    g = torch.mm(dv, t.t())
    active = x.device.type == "npu" and not torch.is_grad_enabled()
    if active:
        cur = torch.npu.current_stream()
        if x.device not in _streams:
            _streams[x.device] = torch.npu.Stream(device=x.device)
        lane = _streams[x.device]
        assert lane != cur
        lane.wait_stream(cur)
        with torch.npu.stream(lane):
            dt = torch.mm(z.t(), dv)
    else:
        dt = torch.mm(z.t(), dv)
    from types import SimpleNamespace

    dx, du, dk, dl = group_rules.thin_force_grad(SimpleNamespace(saved_tensors=(x, u)), g)
    if active:
        cur.wait_stream(lane)
        dt.record_stream(cur)
        if not counts["chain_backward"]:
            with torch._C.DisableTorchFunction():
                diff = float((dt - torch.mm(z.t(), dv)).abs().max().cpu())
                assert diff < 1.0e-5
                counts["reverse_weight_diff"] = diff
        counts["chain_backward"] += 1
    from rightmm import right

    if not hasattr(ctx, "client"):
        return dx, right(du, r.t(), "adjoint"), torch.mm(a.t(), du), dk, dl, dt
    assert active
    da = right(du, r.t(), "adjoint")
    lane.wait_stream(cur)
    with torch.npu.stream(lane):
        dr = torch.mm(a.t(), du)
    try:
        ctx.client(da)
    finally:
        cur.wait_stream(lane)
        dr.record_stream(cur)
    if not counts["paired_weight"]:
        with torch._C.DisableTorchFunction():
            assert torch.equal(dr, torch.mm(a.t(), du))
            counts["paired_weight"] = dr.numel()
    return dx, da, dr, dk, dl, dt


register(
    "tiled_force(Tensor x, Tensor a, Tensor r, Tensor k, Tensor l, Tensor t)->(Tensor,Tensor,Tensor)",
    execute,
    save,
    grad,
)


def lower(gm):
    g = gm.graph
    (node,) = [n for n in g.nodes if isop(n, torch.ops.fg_gc.thin_force.default)]
    x, mm, k, l = node.args
    (end,) = node.users
    assert isop(mm, torch.ops.aten.mm.default) and len(mm.users) == 1
    assert isop(end, torch.ops.aten.mm.default) and end.args[0] is node
    with g.inserting_before(end):
        triple = g.call_function(ops.tiled_force.default, (x, *mm.args, k, l, end.args[1]))
        val = g.call_function(operator.getitem, (triple, 0))
        val.meta.update(end.meta)
    end.replace_all_uses_with(val)
    for q in (end, node, mm):
        g.erase_node(q)
    g.lint()
    gm.recompile()
