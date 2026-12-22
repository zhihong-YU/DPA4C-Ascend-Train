"""Round-two dispatch changes. No snapshots of live gradients, labels or learning rates."""

import torch
import inspect
import textwrap
from collections import defaultdict
from types import SimpleNamespace


def model_ema(ema, model, counters):
    original = ema.update

    @torch.no_grad()
    def update(current):
        pairs = ema._named_model_parameters(current)
        groups = defaultdict(list)
        for name, p in pairs:
            q = ema.shadow_params[name]
            if (
                p.shape != q.shape
                or p.dtype != q.dtype
                or p.device != q.device
                or not p.is_contiguous()
                or not q.is_contiguous()
            ):
                counters["ema_fallback"] += 1
                return original(current)
            groups[(p.device, p.dtype)].append((q, p.detach()))
        for group in groups.values():
            a, b = zip(*group)
            torch._foreach_lerp_(list(a), list(b), 1.0 - ema.decay)
        counters["model_ema"] += 1

    ema.update = update


def scores(self, records, raw, h, result, counters):
    # Homogeneous groups keep single-entry and multi-entry rounding distinct.
    groups = defaultdict(list)
    off = 0
    for param, size, old, single in records:
        groups[single].append((param, size, old, off))
        off += size
    assert off == raw.numel()
    for single, g in groups.items():
        if hasattr(self, "rings"):
            old = self.rings[single]
            off0 = 0
            for param, size, view, _ in g:
                assert view.data_ptr() == old[off0 : off0 + size].data_ptr()
                off0 += size
            assert off0 == old.numel()
        else:
            old = torch.cat([e[2] for e in g])
        chunks = [raw[i : i + n] for _, n, _, i in g]
        x = raw if len(g) == len(records) else torch.cat(chunks)
        decay = h.MAGMA_EMA_DECAY
        q = decay * old + (1 - decay) * x if single else old.mul_(decay).add_(x, alpha=1 - decay)
        if single and hasattr(self, "rings"):
            old.copy_(q)
        scale = h.MAGMA_MIN_SCALE + (1.0 - h.MAGMA_MIN_SCALE) * q
        sizes = [n for _, n, _, _ in g]
        for (param, n, _, _), value, s in zip(g, q.split(sizes), scale.split(sizes)):
            self.state[param]["magma_score"] = value
            result[id(param)] = s
    counters["scores"] += 1


def early_slots(model):
    # Allocate before the first forward. Preserve noncontiguous layouts and check again on bind.
    with torch.no_grad(), torch._C.DisableTorchFunction():
        return [
            SimpleNamespace(grad=torch.empty_like(p)) for p in model.parameters() if p.requires_grad
        ]


def bind(grads, slots, counters):
    if (
        slots
        and len(slots) == len(grads)
        and all(
            q.grad.shape == g.shape
            and q.grad.stride() == g.stride()
            and q.grad.device == g.device
            and q.grad.dtype == g.dtype
            for q, g in zip(slots, grads)
        )
    ):
        counters["early_bind"] += 1
        for q, g in zip(slots, grads):
            q.grad.copy_(g)
        return slots
    counters["dynamic_bind"] += 1
    return [SimpleNamespace(grad=g.clone()) for g in grads]


def patch_scale(cls, counters):
    # Move both multiplies ahead of slicing when all entries share the first factor.
    # The order of the two multiplications and the dtype are unchanged.
    fn = cls._process_merged_gram_buckets
    s = textwrap.dedent(inspect.getsource(fn))
    needle = "stacked = torch.cat(all_wide, dim=0)"
    assert s.count(needle) == 1
    s = s.replace(
        needle,
        "stacked = all_wide[0] if len(all_wide)==1 and all_wide[0].is_contiguous() and all_wide[0].storage_offset()==0 else torch.cat(all_wide, dim=0)\n        counts2['single_stack']+=int(stacked is all_wide[0])",
    )
    index = s.index("        # Split back, unpad")
    s = (
        s[:index]
        + """        packed = __import__('w4').step<4 and len(all_meta)>1 and all(id(e['param']) in magma_scales_map for e,*_ in all_meta)
        if packed:
            factors=[lr_adjust_coeff * math.sqrt(float(max(e['rows'],e['cols']))) if lr_adjust<=0 else max(1.,e['rows']/e['cols'])**.5 for e,*_ in all_meta]
            if min(factors)==max(factors):
                factor=factors[0]
            else:
                # Python floats are converted to the output dtype once, keyed by shape AND current hyperparameters.
                key=(orthogonalized.device,orthogonalized.dtype,tuple((n,f) for (_,n,_,_),f in zip(all_meta,factors)))
                if key not in scale_cache:
                    if len(scale_cache)>=64:scale_cache.clear()
                    scale_cache[key]=torch.tensor([f for n,f in key[2] for _ in range(n)],device=key[0],dtype=key[1]).view(-1,1,1)
                factor=scale_cache[key]
            scales=torch.cat([magma_scales_map[id(e['param'])] for e,*_ in all_meta]).to(orthogonalized).view(-1,1,1)
            orthogonalized=(orthogonalized*factor)*scales
            counts2['scale_groups']+=1
"""
        + s[index:]
    )
    a = s.index("            # Per-entry scale")
    b = s.index("            delta = orth_slice", a)
    s = s[:a] + "            if not packed:\n" + textwrap.indent(s[a:b], "    ") + s[b:]
    import opt_tail

    t = "                orth_slice = orth_slice * scale"
    assert s.count(t) == 1
    s = s.replace(
        t,
        '                if post.update(entry["param"],orth_slice,magma_scales_map.get(id(entry["param"])),scale,lr):continue\n'
        + t,
    )
    import multi_gram

    s = multi_gram.patch(s)
    ns = dict(
        fn.__globals__, counts2=counters, scale_cache={}, post=opt_tail, multi_gram=multi_gram
    )
    exec(
        compile(
            s,
            "<packed-gram-scale>",
            "exec",
            flags=__import__("__future__").annotations.compiler_flag,
        ),
        ns,
    )
    cls._process_merged_gram_buckets = ns[fn.__name__]


def bind_layout(grads, slots, counters):
    # A slot has no sample data. Match each at most once by storage requirements.
    pool = defaultdict(list)

    def key(x):
        return (x.device, x.dtype, x.numel())

    for q in slots:
        if q.grad.is_contiguous():
            pool[key(q.grad)].append(q.grad)
    output = []
    for g in grads:
        # Only dense layouts fitting a private, flat allocation may be rebound.
        span = 1 + sum((d - 1) * s for d, s in zip(g.shape, g.stride()))
        if (
            g.numel()
            and pool[key(g)]
            and span == g.numel()
            and all(s >= 0 for s in g.stride())
            and torch._debug_has_internal_overlap(g) == 0
        ):
            raw = pool[key(g)].pop()
            counters["reinterpreted"] += int(raw.shape != g.shape or raw.stride() != g.stride())
            slot = raw.as_strided(g.shape, g.stride(), 0)
            counters["private_slot"] += 1
        else:
            slot = torch.empty_like(g)
            counters["new_slot"] += 1
        slot.copy_(g)
        output.append(SimpleNamespace(grad=slot))
    counters["slot_total"] += len(grads)
    return output
