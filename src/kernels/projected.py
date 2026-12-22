"""Gate projection VJP with bounded, double-buffered FP32 gradient tiles.

Only match the paired thin/thin_force rewrite. The two synthetic cotangents
u and g come from the same forward call. Never cache a live input by address.
"""

import operator
import torch
from edge_rules import counts, isop
from gp_rules import register, ops
import group_rules

_streams = {}
CHUNKS = 6
PARALLEL = True


def forward(a, w):
    import gatepipe

    if gatepipe.ready(a):
        return gatepipe.run(a, w)
    x = torch.mm(a, w)
    y, k, v = group_rules.thin(x)
    return x, y, k, v


def setup(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs, output[0])


def tiled(a, w, x, dy, u, g):
    from group_gems import gate_vjp

    n, h = u.shape
    assert x.shape == g.shape == (n, h * 2) and dy.shape == u.shape
    assert a.ndim == w.ndim == 2 and a.size(0) == n and w.shape == (a.size(1), 2 * h)
    assert all(t.device == x.device and t.dtype == torch.float32 for t in [a, w, x, u, g, dy])
    # Align the row boundary, not the feature dimension. Keep a short tail.
    height = ((n + CHUNKS * 256 - 1) // (CHUNKS * 256)) * 256
    depth = 2 if PARALLEL else 1
    temp = x.new_empty((depth, height, h * 2))
    da = a.new_empty(a.shape)
    current = torch.npu.current_stream()
    if PARALLEL and x.device not in _streams:
        _streams[x.device] = torch.npu.Stream(device=x.device)
    mat = _streams[x.device] if PARALLEL else current
    events = [None] * depth
    dw = None
    # Allocate source, scratch and input-gradient storage on current.
    # Matrix stream consumes each tile only after its producer event.
    for k, lo in enumerate(range(0, n, height)):
        slot = k % depth
        hi = min(n, lo + height)
        if events[slot] is not None:
            current.wait_event(events[slot])
        q = temp[slot, : hi - lo]
        z = gate_vjp(x[lo:hi], None, None, u[lo:hi], g[lo:hi], dy[lo:hi], 2, outbuf=q)
        if PARALLEL:
            mat.wait_stream(current)
        with torch.npu.stream(mat):
            torch.mm(z, w.t(), out=da[lo:hi])
            partial = torch.mm(z.t(), a[lo:hi]).t().contiguous()
            if not counts["project_backward"]:
                original = torch.mm(a[lo:hi].t(), z)
                assert torch.equal(partial, original)
                counts["tile_reversed_exact"] += 1
            if dw is None:
                dw = partial
            else:
                dw.add_(partial)
            if PARALLEL:
                ev = torch.npu.Event()
                ev.record(mat)
                events[slot] = ev
        counts["project_tile"] += 1
    if PARALLEL:
        current.wait_stream(mat)
        dw.record_stream(current)
    # Same activations on the first warmup iteration. The extra full
    # reference runs outside timed and profiled windows and is not reused.
    if counts["project_backward"] == 0:
        import json
        import math
        from pathlib import Path

        full = gate_vjp(x, None, None, u, g, dy, 2)
        checks = {}
        for key, actual, reference in (
            ("da", da, torch.mm(full, w.t())),
            ("dw", dw, torch.mm(a.t(), full)),
        ):
            err = (actual - reference).abs()
            checks[key] = dict(
                max_abs=float(err.max().cpu()),
                rel=float((err.norm() / reference.norm().clamp_min(1e-30)).cpu()),
            )
        assert all(math.isfinite(v) for t in checks.values() for v in t.values())
        Path("tile-reference.json").write_text(json.dumps(checks))
    counts["project_backward"] += 1
    counts["scratch_peak_bytes"] = max(
        counts["scratch_peak_bytes"], temp.numel() * temp.element_size()
    )
    counts["full_gate_bytes"] = x.numel() * x.element_size()
    return da, dw


def backward(ctx, extra, dy, u, g):
    a, w, x = ctx.saved_tensors
    if (
        extra is None
        and dy is not None
        and u is not None
        and g is not None
        and not torch.is_grad_enabled()
        and x.device.type == "npu"
        and x.is_contiguous()
        and x.size(0) >= CHUNKS * 1024
        and u.stride(1) == 1
        and x.numel() < 2**31
    ):
        with torch._C.DisableTorchFunction():
            da, dw = tiled(a, w, x, dy, u, g)
        counts["gate_finish"] += 1
        return da, dw
    # Preserve a differentiable fallback for other cotangent patterns.
    counts["project_native"] += 1
    a0, b = x.chunk(2, 1)
    s = a0.sigmoid()
    ds = s * (1 - s)
    fp = s + a0 * ds
    d = 0.0 if dy is None else dy
    left, right = d * b * fp, d * a0 * s
    if u is not None:
        q, p = g.chunk(2, 1)
        left = left + p * u * fp + q * u * b * ds * (2 + a0 * (1 - 2 * s))
        right = right + q * fp * u
    z = torch.cat([left, right], 1)
    if extra is not None:
        z = z + extra
    return torch.mm(z, w.t()), torch.mm(a.t(), z)


register(
    "project_vjp(Tensor a, Tensor w) -> (Tensor, Tensor, Tensor, Tensor)", forward, setup, backward
)


def lower(gm):
    graph = gm.graph
    (gate,) = [v for v in graph.nodes if isop(v, torch.ops.fg_gc.thin.default)]
    (proj,) = gate.args
    assert isop(proj, torch.ops.aten.mm.default) and len(proj.users) == 2
    (force,) = [v for v in proj.users if v != gate]
    assert isop(force, torch.ops.fg_gc.thin_force.default)
    old = sorted(gate.users, key=lambda t: t.args[1])
    assert len(old) == 3 and all(
        isop(v, operator.getitem) and v.args == (gate, k) for k, v in enumerate(old)
    )
    assert force.args[0] is proj and tuple(force.args[2:]) == tuple(old[1:])
    with graph.inserting_before(proj):
        packed = graph.call_function(ops.project_vjp.default, tuple(proj.args))
        for k, node in enumerate([proj] + old):
            value = graph.call_function(operator.getitem, (packed, k))
            value.meta.update(node.meta)
            node.replace_all_uses_with(value)
    for node in old + [gate, proj]:
        graph.erase_node(node)
    graph.lint()
    gm.recompile()
