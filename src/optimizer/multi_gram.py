"""One synchronous compiled call for independent Gram buckets of distinct shapes."""

import torch
from npu_compile import suspend_modes
from types import SimpleNamespace

plans = {}
BACKEND = "npu"


def pack(orth, metas):
    import w4

    inputs = tuple(v[0] for v in metas)
    assert len(inputs) > 1 and not torch.is_grad_enabled()
    assert all(
        t.device == inputs[0].device
        and t.dtype == torch.float32
        and t.ndim == 3
        and t.size(-2) <= t.size(-1)
        for t in inputs
    )
    key = (id(orth), tuple((t.device, tuple(t.shape), t.stride(), t.dtype) for t in inputs))
    if key not in plans:

        def grouped(*values):
            return tuple(orth._orthogonalize_impl(x) for x in values)

        assert len(plans) < 4
        plans[key] = SimpleNamespace(
            call=torch.compile(grouped, backend=BACKEND, fullgraph=True, dynamic=False), tested=0
        )
    p = plans[key]
    with suspend_modes():
        outputs = p.call(*inputs)
        assert len(outputs) == len(inputs)
        if p.tested < 2 or w4.step in (4, 26, 48):
            # Use these same live gradients for independent baseline executions.
            original = [orth(x) for x in inputs]
            for idx, (a, b) in enumerate(zip(original, outputs)):
                if not torch.equal(a, b):
                    err = float((a - b).norm().cpu() / a.norm().cpu().clamp_min(1e-20))
                    raise ValueError(("Gram group differs", idx, a.shape, err))
                w4.counts["grouped_gram_verified"] += a.numel()
            p.tested += 1
    w4.counts["grouped_gram_calls"] += 1
    w4.counts["grouped_gram_inputs"] += len(inputs)
    return outputs


def patch(s):
    anchor = "    gram_orth = self._get_gram_orthogonalizer()"
    call = "        orthogonalized = gram_orth(stacked)"
    assert s.count(anchor) == s.count(call) == 1
    return s.replace(anchor, anchor + "\n    pending=[]").replace(
        call,
        """        pending.append((stacked,all_meta,padded_max_dim))
    results=multi_gram.pack(gram_orth,pending)
    for (_,all_meta,padded_max_dim),orthogonalized in zip(pending,results,strict=True):""",
    )
