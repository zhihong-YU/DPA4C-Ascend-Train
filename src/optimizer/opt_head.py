REPLAY = True
"""Replay the head of HybridMuon on the bound, freshly clipped gradient slots.
State: Adam beta powers advance in the host loop. The entire bias-correction
and decay schedule is passed as FP32 *data* on every step. Gram, square
Newton-Schulz, Magma, final Muon updates and EMA retain the baseline path.
"""
import torch
import math
import importlib
from types import SimpleNamespace
import deepmd.pt.optimizer.hybrid_muon as h

plans = {}


def meta(t):
    return (t.data_ptr(), t.device, t.dtype, tuple(t.shape), t.stride())


def run(opt, idx, group, route):
    import w4
    import score_graph

    step = w4.step
    b1, b2 = group["adam_betas"]
    lr, wd = group["lr"], group["weight_decay"]
    adjust = group["lr_adjust"]
    adam_lr = lr if adjust <= 0 else lr / adjust
    momentum = group["momentum"]
    device = torch.npu.current_device()
    assert step >= 4 and not torch.is_grad_enabled()
    assert b1 > 0 and b2 > 0 and wd >= 0
    active = []
    slots = []
    mut = []
    adams = []
    coeff = [1.0 - adam_lr * wd, 1.0 - lr * wd]
    for name in ["adam_no_decay", "adam_decay"]:
        group_data = []
        for entry in route.get(name, []):
            p = entry["param"]
            g = p.grad
            if g is None:
                continue
            s = opt.state[p]
            assert g.dtype == p.dtype == torch.float32 and g.device == p.device
            m = s["exp_avg"]
            v = s["exp_avg_sq"]
            assert m.dtype == v.dtype == torch.float32
            k = len(coeff)
            s["beta1_pow"] *= b1
            s["beta2_pow"] *= b2
            coeff.extend([1.0 - s["beta2_pow"], -adam_lr / (1.0 - s["beta1_pow"])])
            slots.append(g)
            mut.extend([p, m, v])
            group_data.append((p, g, m, v, k))
        adams.append(group_data)
    mu = []
    bufs = []
    grads = []
    for entry in route["muon_params"]:
        p = entry["param"]
        g = p.grad
        if g is None:
            continue
        buf = opt.state[p]["momentum_buffer"]
        assert buf.dtype == g.dtype == p.dtype == torch.float32
        active.append((entry, g))
        mu.append(p)
        bufs.append(buf)
        grads.append(g)
        slots.append(g)
        mut.append(buf)
        if wd > 0:
            mut.append(p)
    assert mu and slots and all(math.isfinite(x) for x in coeff)
    assert len({t.data_ptr() for t in slots + mut}) == len(slots) + len(mut)
    for g in slots:
        seen, when = score_graph._slots[g.data_ptr()]
        assert when == step and seen is g
    sig = (
        id(opt),
        idx,
        tuple(meta(t) for t in slots + mut),
        len(adams[0]),
        len(adams[1]),
        len(coeff),
        device,
        torch.npu.current_stream().npu_stream,
        b1,
        b2,
        wd > 0,
        momentum,
        opt._use_foreach,
    )
    host = torch.tensor(coeff, dtype=torch.float32, device="cpu")
    entry = plans.get(idx)
    if entry is None:
        target = torch.empty_like(host, device=slots[0].device)
        entry = plans[idx] = SimpleNamespace(key=sig, target=target, refs=slots + mut, graph=None)
    assert sig == entry.key, "optimizer replay binding changed"
    target = entry.target
    target.copy_(host)

    def body(native=False):
        vals = coeff if native else target
        for group_idx, rows in enumerate(adams):
            if not rows:
                continue
            if group_idx and wd > 0:
                if native:
                    opt._weight_decay_inplace([r[0] for r in rows], vals[0])
                else:
                    for p, *_ in rows:
                        p.mul_(vals[0])
            opt._adam_update_moments(
                [r[2] for r in rows], [r[3] for r in rows], [r[1] for r in rows], b1, b2
            )
            for p, g, m, v, k in rows:
                denom = (v / vals[k]).sqrt().add_(h.ADAM_EPS)
                quotient = m / denom
                delta = vals[k + 1] * quotient if native else quotient * vals[k + 1]
                p.add_(delta.to(p.dtype))
        if wd > 0:
            if native:
                opt._weight_decay_inplace(mu, vals[1])
            else:
                for p in mu:
                    p.mul_(vals[1])
        return h._compute_muon_nesterov_updates(
            gradients=grads, momentum_buffers=bufs, momentum=momentum, use_foreach=opt._use_foreach
        )

    testing = step in (4, 5, 26, 48)

    def restore():
        for t, v in zip(mut, before):
            t.copy_(v)

    if testing:
        before = [t.clone() for t in mut]
        ref = body(native=True)
        expected = [t.clone() for t in mut + list(ref)]
        restore()
    if REPLAY and step >= 5:
        if entry.graph is None:
            assert step == 5
            cache = importlib.import_module("_ascend.ops.dpa4c_mul")._SCALARS
            entry.pins = list(cache.values())
            graph = torch.npu.NPUGraph()
            torch.npu.synchronize()
            with torch.npu.graph(graph):
                entry.updates = body()
            entry.graph = graph
            entry.pins.extend(cache.values())
            restore()
        entry.graph.replay()
        torch.autograd.graph.increment_version(mut)
        updates = entry.updates
        w4.counts["head_replay"] += 1
    else:
        updates = body()
        w4.counts["head_eager"] += 1
    if testing:
        errors = [(u - v).abs().max() for u, v in zip(mut + list(updates), expected)]
        value = float(torch.stack(errors).max().cpu())
        assert math.isfinite(value)
        w4.counts["head_error_" + str(step)] = value
        w4.counts["head_slots"] = len(slots)
        w4.counts["head_updated_states"] = len(mut)
        w4.counts["head_schedule_values"] = len(coeff)
    return active, updates, grads, bufs
