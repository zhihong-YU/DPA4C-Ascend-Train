"""FlagGems Gram update for the optimizer. No caching of any dynamic values."""

import triton
import torch
import math
import triton.language as tl

lib = torch.library.Library("fg_gram", "DEF")
lib.define("add_(Tensor(a!) p, Tensor x, Tensor scores, float s, float eta)-> ()")


@triton.jit(do_not_specialize=["S", "ETA"])
def gp_gram_delta(
    P,
    X,
    F,
    S,
    ETA,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    B: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    T: tl.constexpr,
):
    for pid in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        i = pid * T + tl.arange(0, T)
        valid = i < N
        b = i // (H * W)
        j = i // W % H
        k = i % W
        x = tl.load(X + b * B + j * M + k * K, valid, other=0.0)
        if N == H * W:
            scale = tl.load(F)
        else:
            scale = tl.load(F + b, valid, other=0.0)
        p = tl.load(P + i, valid, other=0.0)
        y = p + ((x * S) * scale) * ETA
        tl.store(P + i, y, valid)


def add(p, x, f, s, eta):
    from gp_gems import cores, opts, torch_device_fn

    n = p.numel()
    bs, h, w = x.shape
    with torch_device_fn.device(p.device):
        gp_gram_delta[(min(cores, triton.cdiv(n, 1024)),)](
            p, x, f, s, eta, n, h, w, *x.stride(), 1024, **opts
        )


lib.impl("add_", add, "PrivateUse1")


def update(p, x, f, s, lr):
    import w4

    c = w4.counts
    if w4.step < 4 or f is None or torch.is_grad_enabled() or x.ndim != 3:
        return False
    if (
        p.device.type != "npu"
        or not p.is_contiguous()
        or not f.is_contiguous()
        or x.size(0) != f.numel()
        or x.numel() != p.numel()
    ):
        return False
    if not all(
        t.device == x.device
        and t.dtype == torch.float32
        and t.layout == torch.strided
        and not t.is_neg()
        and 0 < t.numel() < 2**30
        and all(k >= 0 for k in t.stride())
        and sum(u * v for u, v in zip(t.shape, t.stride())) < 2**30
        for t in (p, x, f)
    ):
        return False
    assert len({z.untyped_storage().data_ptr() for z in (p, x, f)}) == 3
    verify = w4.step in (4, 5, 26, 48)
    if verify:
        q = p.detach().clone()
        d = (x * s) * f.view(-1, 1, 1).to(x)
        q.add_(d.reshape(q.shape), alpha=-lr)
    torch.ops.fg_gram.add_.default(p, x, f, float(s), -float(lr))
    torch.autograd.graph.increment_version(p)
    if verify:
        err = float((q - p).abs().max().cpu())
        assert math.isfinite(err) and err < 1e-5
        c["gram_error"] = max(err, c["gram_error"])
        c["gram_tested"] += 1
    c["gram_updates"] += 1
    return True
