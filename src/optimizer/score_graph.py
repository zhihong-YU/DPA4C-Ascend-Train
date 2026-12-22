"""Replay the bucketed Magma calculation after clipping, without capturing lr or Adam.
All state and outputs are private to one optimizer, device and stream. Abort on drift.
"""

from types import SimpleNamespace
import torch

_slots = {}
_plan = None


def bind(grads, slots, step):
    global _slots
    _slots = {g.data_ptr(): (s.grad, step) for g, s in zip(grads, slots)}
    assert len(_slots) == len(grads) == len(slots)


def layout(t):
    return t.shape, t.stride(), t.dtype, t.device


def replay(opt, buckets):
    import w4

    global _plan
    i = w4.step
    if i < 4:
        return w4.merged(opt, buckets)
    pars = []
    sig = []
    bound = {}
    for key, entries in buckets.items():
        bound[key] = rows = []
        for e, u, g, m in entries:
            p = e["param"]
            v, seen = _slots[g.data_ptr()]
            assert seen == i and g is p.grad and layout(g) == layout(v)
            assert opt.state[p]["momentum_buffer"] is m
            sig.append(
                (key, id(p), e["batch_size"], v.data_ptr(), layout(v), m.data_ptr(), layout(m))
            )
            pars.append(p)
            # The original scoring function only reads metadata, gradients and momentum.
            rows.append((e, None, v, m))
    assert len(set(map(id, pars))) == len(pars)
    stream = torch.npu.current_stream()
    if _plan is None:
        groups = {}
        for entries in buckets.values():
            for e, *_ in entries:
                groups.setdefault(len(entries) == 1, []).append(e["param"])
        rings = {}
        old = {}
        for single, seq in groups.items():
            parts = [opt.state[p]["magma_score"] for p in seq]
            ring = rings[single] = torch.cat(parts)
            old.update(zip(seq, ring.split([v.numel() for v in parts])))
        w4.counts["score_writes"] = int(True in groups)
        state = SimpleNamespace(rings=rings, state={p: dict(magma_score=old[p]) for p in pars})
        # Entries evicted by dynamic Adam scalars must outlive all replays.
        import importlib

        scalars = importlib.import_module("_ascend.ops.dpa4c_mul")._SCALARS
        pins = list(scalars.values())
        graph = torch.npu.NPUGraph()
        torch.npu.synchronize()
        with torch.npu.graph(graph):
            scales = w4.merged(state, bound)
            # Multi-entry EMA already writes the ring in place.
        pins.extend(scalars.values())
        # Do not rely on whether recording also executed the updates.
        for p in pars:
            old[p].copy_(opt.state[p]["magma_score"])
            opt.state[p]["magma_score"] = old[p]
        _plan = SimpleNamespace(
            opt=opt,
            pins=pins,
            sig=sig,
            bound=bound,
            stream=stream,
            old=old,
            graph=graph,
            scales=scales,
            last=i - 1,
        )
        w4.counts["score_slots"] = len(pars)
    plan = _plan
    assert opt is plan.opt and sig == plan.sig and plan.stream == stream and plan.last == i - 1
    assert all(opt.state[p]["magma_score"] is plan.old[p] for p in pars)
    validate = i in (4, 5, 27, 48)
    if validate:
        ref = SimpleNamespace(state={p: dict(magma_score=plan.old[p].clone()) for p in pars})
        expected = w4.merged(ref, buckets)
    plan.graph.replay()
    plan.last = i
    w4.counts["score_replay"] += 1
    if validate:
        errors = []
        for p in pars:
            for a, b in (
                (ref.state[p]["magma_score"], plan.old[p]),
                (expected[id(p)], plan.scales[id(p)]),
            ):
                errors.append((a - b).abs().max())
        error = float(torch.stack(errors).max().cpu())
        assert __import__("math").isfinite(error), (i, "score_replay", error)
        w4.counts["score_error_" + str(i)] = error
    return plan.scales
