"""Specialize only the validated degree-8 distance envelope and its pullback.
Use current r and mask on every invocation. Keep paths for differentiating both outputs."""

import torch
import triton
import operator
import math
import triton.language as tl
from gp_gems import counts, cores, torch_device_fn, opts

lib = torch.library.Library("fg_cut", "DEF")
lib.define("shape(Tensor r, Tensor m, float b)-> (Tensor,Tensor)")


@triton.jit
def fg_cut_pair(R, M, Y, D, N, B: tl.constexpr, T: tl.constexpr):
    for p in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        i = p * T + tl.arange(0, T)
        r = tl.load(R + i, i < N, other=0.0)
        mask = tl.load(M + i, i < N, other=0.0)
        x = (B - r) / B
        z = tl.minimum(1.0, tl.maximum(0.0, x))
        t = 1.0 - z
        a = t * 35.0 + 20.0
        b = t * a + 10.0
        c = t * b + 4.0
        h = t * c + 1.0
        z2 = z * z
        z4 = z2 * z2
        y = (z4 * h) * mask
        t1 = mask * z4
        t2 = t1 * t
        t3 = t2 * t
        t4 = t3 * t
        d = t1 * c + t2 * b
        d = t3 * a + d
        d = t4 * 35.0 + d
        grad = ((mask * h) * (4.0 * (z2 * z))) - d
        der = tl.where((x >= 0.0) & (x <= 1.0), -grad / B, 0.0)
        tl.store(Y + i, y, i < N)
        tl.store(D + i, der, i < N)


def ref(r, m, cut):
    x = (cut - r) / cut
    z = x.clamp(0.0, 1.0)
    t = 1.0 - z
    a = t * 35.0 + 20.0
    b = t * a + 10.0
    c = t * b + 4.0
    h = t * c + 1.0
    z4 = z.pow(4)
    t1 = m * z4
    t2 = t1 * t
    t3 = t2 * t
    t4 = t3 * t
    d = t1 * c + t2 * b
    d = t3 * a + d
    d = t4 * 35.0 + d
    dr = (m * h) * (z.pow(3.0) * 4.0) - d
    return (z4 * h) * m, -torch.where((x >= 0) & (x <= 1), dr, 0.0) / cut


def forward(r, m, cut):
    if r.device.type != "npu":
        return ref(r, m, cut)
    assert r.shape == m.shape and r.is_contiguous() and m.is_contiguous()
    assert r.device == m.device and r.dtype == m.dtype == torch.float32 and 0 < r.numel() < 2**30
    n = r.numel()
    a = torch.empty_like(r)
    b = torch.empty_like(r)
    with torch_device_fn.device(r.device):
        fg_cut_pair[(min(cores, triton.cdiv(n, 2048)),)](r, m, a, b, n, cut, 2048, **opts)
    if counts["cut_npu"] == 0:
        p, q = ref(r.cpu(), m.cpu(), cut)
        for k, u, v in [("value", a, p), ("derivative", b, q)]:
            err = float((u.cpu() - v).abs().max())
            assert math.isfinite(err) and err < 2e-4
            counts["cut_" + k + "_max"] = err
        counts["cut_r_grad"] = int(r.requires_grad)
    counts["cut_npu"] += 1
    return a, b


def setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:2])
    ctx.cut = inputs[2]


def backward(ctx, dy, dd):
    enabled = torch.is_grad_enabled()
    r, m = ctx.saved_tensors
    active = [x for x in (r, m) if x.requires_grad]
    with torch.enable_grad():
        parts = iter(
            torch.autograd.grad(ref(r, m, ctx.cut), active, (dy, dd), create_graph=enabled)
        )
        return (
            next(parts) if r.requires_grad else None,
            next(parts) if m.requires_grad else None,
            None,
        )


for key in ("CPU", "PrivateUse1"):
    lib.impl("shape", forward, key)
torch.library.register_autograd("fg_cut::shape", backward, setup_context=setup)


def lower(gm):
    g = gm.graph
    q = {a.name: a for a in g.nodes}
    at = torch.ops.aten

    def node(k, op=None):
        p = q[k]
        if op is not None:
            assert p.target == op, k
        return p

    r = node("sqrt", at.sqrt.default)
    m = node("_to_copy_10", at._to_copy.default)
    assert node("rsub").args == (r, 6.0) and node("div_1").args == (q["rsub"], 6.0)
    assert node("rsub_1").args == (q["clamp"], 1.0) and node("pow_1").args == (q["clamp"], 4)
    assert node("mul_10").args == (q["mul_9"], m) and node("mul_222").args == (q["add_140"], m)
    assert node("add_149").args == (q["sum_17"], q["neg_17"])
    for arg, num in [
        ("8_1", 35.0),
        ("8_2", 20.0),
        ("9_2", 10.0),
        ("10_2", 4.0),
        ("11_2", 1.0),
        ("147_1", 35.0),
    ]:
        k = "_fusion6_scalar_add_" + arg
        v = getattr(gm, k)
        assert (
            node(k).op == "get_attr"
            and v.numel() == 1
            and not v.requires_grad
            and float(v.cpu()) == num
        )
    remove = set()

    def ancestors(n):
        if n in (m, r, q["add_140"]) or n in remove:
            return
        assert n.op in ("call_function", "get_attr"), n
        remove.add(n)
        for x in n.all_input_nodes:
            ancestors(x)

    for k in ("mul_10", "neg_17"):
        ancestors(q[k])
    with g.inserting_before(q["mul_10"]):
        out = g.call_function(torch.ops.fg_cut.shape.default, (r, m, 6.0))
        y, d = [g.call_function(operator.getitem, (out, j)) for j in (0, 1)]
        q["mul_10"].replace_all_uses_with(y)
    with g.inserting_before(q["neg_17"]):
        z = g.call_function(at.mul.Tensor, (q["add_140"], d))
        q["neg_17"].replace_all_uses_with(z)
    for n in reversed(list(g.nodes)):
        if n in remove and not n.users:
            g.erase_node(n)
    g.lint()
    gm.recompile()
