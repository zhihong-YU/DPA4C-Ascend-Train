"""Overlap contiguous projection tiles with the indexed table contraction."""

import torch
from edge_rules import counts
import source_gems as sg
from gatepipe import check
from pool_gems import cores

SPLIT = 4


def project(s, g, a, idx, y, c, w, budget):
    from projected import _streams
    import triton

    n = len(y)
    assert y.shape == (1108994, 344) and c.shape == (344, 132)
    assert y.dtype == c.dtype == s.dtype == torch.float32 and y.device == c.device == s.device
    assert y.is_contiguous() and not torch.is_grad_enabled()
    z = y.new_empty((n, 132))
    q = y.new_empty((n, 128))
    e = torch.empty_like(q)
    w = w.contiguous()
    assert sg.shape(s, idx, g, q, budget)[:4] == (n, 128, 4, 128)
    assert w.shape == (n, 1) and a.shape == g.shape and a.is_contiguous()
    assert a.device == w.device == s.device and a.dtype == w.dtype == s.dtype
    cur = torch.npu.current_stream()
    if y.device not in _streams:
        _streams[y.device] = torch.npu.Stream(device=y.device)
    lane = _streams[y.device]
    assert lane != cur
    rhs = c.t().contiguous().t()
    part = 256 * ((n + SPLIT * 256 - 1) // (SPLIT * 256))
    pending = []
    lane.wait_stream(cur)
    with torch.npu.stream(lane):
        for lo in range(0, n, part):
            sl = slice(lo, min(n, lo + part))
            torch.mm(y[sl], rhs, out=z[sl])
            ev = torch.npu.Event()
            ev.record(lane)
            pending.append((sl, ev))
    for sl, ev in pending:
        size = sl.stop - sl.start
        cur.wait_event(ev)
        sg.sf_dot[(min(cores, triton.cdiv(size, 16)),)](
            s,
            idx[sl],
            g,
            a,
            z[sl, :128],
            z[sl, 128:],
            w[sl],
            q[sl],
            e[sl],
            size,
            128,
            4,
            128,
            16,
            132,
            132,
            True,
            **sg.opts,
        )
    cur.wait_stream(lane)
    if not counts["table_pipe"]:
        with torch._C.DisableTorchFunction():
            check("table_mm", z, torch.mm(y, c))
            qr, er = sg.project(s, idx, g, a, z[:, :128], z[:, 128:], w, budget)
            check("table_q", q, qr)
            check("table_e", e, er)
    counts["table_pipe"] += 1
    counts["sf_project"] += 1
    counts["joint_project"] += 1
    t = z[:, 128:]
    return (
        q,
        e,
        t.new_empty(()).expand_as(t),
        q.new_empty(()).expand_as(q),
        q.new_empty(()).expand_as(q),
        z,
    )
