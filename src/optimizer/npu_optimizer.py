"""Frozen HybridMuon math with TorchAir Gram and device-resident stable clipping."""

import inspect
import textwrap
import torch


def install_gram(backend="npu"):
    from deepmd.pt.optimizer.hybrid_muon import _GramNewtonSchulzOrthogonalizer as Gram

    source = (
        textwrap.dedent(inspect.getsource(Gram._gram_newton_schulz))
        .replace("torch.baddbmm(", "baddbmm_fp32(")
        .replace("torch.eye(", "eye_supported(")
    )

    def baddbmm_fp32(a, b, c, **kw):
        return torch.baddbmm(a.float(), b.float(), c.float(), **kw).to(a.dtype)

    def eye_supported(n, device=None, dtype=None):
        ids = torch.arange(n, device=device)
        return (ids[:, None] == ids[None, :]).to(dtype)

    scope = {"torch": torch, "baddbmm_fp32": baddbmm_fp32, "eye_supported": eye_supported}
    exec(compile(source, "<dpa4-cann-gram>", "exec"), scope)
    Gram._gram_newton_schulz = scope["_gram_newton_schulz"]
    old_init = Gram.__init__

    def init(self):
        old_init(self)
        self._compiled_call = torch.compile(
            self._orthogonalize_impl, backend=backend, fullgraph=True, dynamic=False
        )

    def call(self, x):
        from npu_compile import suspend_modes

        with suspend_modes():
            return self._compiled_call(x)

    Gram.__init__ = init
    Gram.__call__ = call


def clip_npu(parameters, max_norm=5.0):
    grads = [p.grad for p in parameters if p.grad is not None]
    with torch._C.DisableTorchFunction(), torch.no_grad():
        scale = torch.stack(torch._foreach_norm(grads, float("inf"))).max()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        partial = torch.stack(torch._foreach_norm(torch._foreach_div(grads, scale), 2.0))
        norm = scale * torch.linalg.vector_norm(partial)
        factor = (max_norm / (norm + 1.0e-6)).clamp(max=1.0)
        torch._foreach_mul_(grads, factor)
    return norm
