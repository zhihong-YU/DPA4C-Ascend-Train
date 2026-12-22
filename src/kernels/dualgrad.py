"""Launch both independent projection gradients concurrently with the indexed reduction."""

import torch
import operator
from types import SimpleNamespace
from gp_rules import register, ops
from edge_rules import counts, isop
import source_rules as src

_aux = {}


def run(s, g, a, i, y, c, w, tile, budget, wait):
    if not wait and y.device.type == "npu" and not torch.is_grad_enabled():
        import tablepipe

        return tablepipe.project(s, g, a, i, y, c, w, budget)
    if wait:
        import projected

        z = projected.wait_mm(y, c)
    else:
        from rightmm import right

        z = right(y, c, "dot")
    ans = src.early(s, g, a, i, z, w, w, True, tile, budget)
    counts["joint_project"] += 1
    return (*ans, z)


def save(ctx, inputs, output):
    s, g, a, i, y, c, w, ctx.tile, ctx.budget, ctx.wait = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(s, g, i, y, c, w, output[0], output[-1])


def grad(ctx, d, e, u, b, l, extra):
    s, g, i, y, c, w, q, z = ctx.saved_tensors
    assert extra is None
    if u is None or xcpu(s) or torch.is_grad_enabled():
        small = SimpleNamespace(
            pack=True, tile=ctx.tile, budget=ctx.budget, saved_tensors=(s, g, i, z, w, w, q)
        )
        ds, dg, da, _, dz, dv, dw, *unused = src.adjoint(small, d, e, u, b, l)
        return ds, dg, da, None, torch.mm(dz, c.t()), torch.mm(y.t(), dz), dw, None, None, None
    import source_gems as sg
    import paired_vjp

    assert all(t is not None for t in (d, e, b, l))
    if s.device not in _aux:
        _aux[s.device] = torch.npu.Stream(device=s.device)
    mat = _aux[s.device]
    cur = torch.npu.current_stream()
    assert mat != cur
    outputs = []

    def launch(dz):
        assert not outputs
        mat.wait_stream(cur)
        with torch.npu.stream(mat):
            outputs.extend((torch.mm(dz, c.t()), torch.mm(y.t(), dz)))

    yy, t = src.split(g, z, w, True)
    ds, dg, da, dz, dv, dw = sg.backward(
        s, i, g, yy, t, w, q, d, e, u, b, l, ctx.budget, ctx.tile, True, pending=launch
    )
    assert dv is None and len(outputs) == 2
    cur.wait_stream(mat)
    dy, dc = outputs
    dy.record_stream(cur)
    dc.record_stream(cur)
    if not counts["mm_validated"]:
        with torch._C.DisableTorchFunction():
            for label, got, orig in [
                ("dy", dy, torch.mm(dz, c.t())),
                ("dc", dc, torch.mm(y.t(), dz)),
            ]:
                err = max(
                    float((p - r).abs().max().cpu()) for p, r in zip(got.chunk(8), orig.chunk(8))
                )
                counts["joint_diff_" + label] = err
                assert err < 1e-5
        counts["mm_validated"] += 1
    counts["sf_adjoint"] += 1
    counts["mm_adj"] += 1
    paired_vjp.COUNTS["source"] = paired_vjp.COUNTS.get("source", 0) + 1
    if ctx.wait:
        counts["early_grad"] += 1
    return ds, dg, da, None, dy, dc, dw, None, None, None


def xcpu(s):
    return s.device.type != "npu"


register(
    "project_table(Tensor s,Tensor g,Tensor a,Tensor i,Tensor y,Tensor c,Tensor w,int tile,int budget,bool wait)->(Tensor,Tensor,Tensor,Tensor,Tensor,Tensor)",
    run,
    save,
    grad,
)


def lower(gm):
    g = gm.graph
    (early,) = [n for n in g.nodes if isop(n, torch.ops.fg_source.early.default)]
    s, gain, a, i, mm, v, w, pack, tile, budget = early.args
    assert pack and v is w and len(mm.users) == 1
    assert all(isop(x, operator.getitem) and x.args[1] < 5 for x in early.users)
    wait = str(mm.target) == "fg_gp.wait_mm.default"
    assert wait or isop(mm, torch.ops.aten.mm.default)
    early.target = ops.project_table.default
    early.args = (s, gain, a, i, *mm.args, w, tile, budget, wait)
    g.erase_node(mm)
    g.lint()
    gm.recompile()
