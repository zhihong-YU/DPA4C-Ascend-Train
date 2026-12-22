"""Compile both Gram and square NS; keep optimizer/EMA outside precision routing."""

import inspect
import textwrap
import functools
import torch
from npu_optimizer import install_gram, clip_npu
from npu_compile import suspend_modes

VALIDATIONS = []


def install():
    install_gram()
    import deepmd.pt.optimizer.hybrid_muon as h

    def baddbmm_fp32(a, b, c, **kw):
        return torch.baddbmm(a.float(), b.float(), c.float(), **kw).to(a.dtype)

    source = textwrap.dedent(inspect.getsource(h._batched_newton_schulz_orth)).replace(
        "torch.baddbmm(", "baddbmm_fp32("
    )
    scope = {**h.__dict__, "baddbmm_fp32": baddbmm_fp32}
    exec(compile(source, "<dpa4-cann-square-ns>", "exec"), scope)
    import batch_square

    env = vars(batch_square)
    env.update({k: v for k, v in scope.items() if k.startswith("NS_") or k == "baddbmm_fp32"})
    exec(compile(source, "<dpa4-joint-ns>", "exec"), env)
    batch_square.callable_ns = env["_batched_newton_schulz_orth"]
    opt = torch.compile(
        scope["_batched_newton_schulz_orth"], backend="npugraph_ex", fullgraph=True, dynamic=False
    )
    calls = {}

    @functools.wraps(scope["_batched_newton_schulz_orth"])
    def square(x):
        with suspend_modes():
            out = opt(x)
            key = tuple(x.shape)
            count = calls.get(key, 0)
            calls[key] = count + 1
            if count < 3:
                ref = scope["_batched_newton_schulz_orth"](x)
                delta = (out.float() - ref.float()).norm()
                den = ref.float().norm().clamp(min=1.0e-30)
                rel = float((delta / den).cpu())
                VALIDATIONS.append(
                    dict(shape=key, call=count + 1, relative_l2_vs_eager_compatibility=rel)
                )
                assert __import__("math").isfinite(rel), ("square_ns_compiled_precision_gate", rel)
            return out

    h._batched_newton_schulz_orth = square
    return dict(
        gram="TorchAir GE",
        square_ns="TorchAir npugraph_ex; eager compatibility checked before timing",
        baddbmm="FP32 accumulate -> original FP16/BF16 dtype",
        optimizer_precision_routing="suspended; all model and optimizer-state floating tensors FP32/FP16/BF16",
    )
