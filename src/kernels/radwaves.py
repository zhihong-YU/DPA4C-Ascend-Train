"""Current radial basis values and radial derivatives for force matching.
The frequency remains a live parameter. No trigonometric data survives a training step.
"""

import operator
import math
import torch
from gp_gems import counts

lib = torch.library.Library("fg_wave", "DEF")
lib.define("both(Tensor r, Tensor f)->(Tensor,Tensor)")


def trig(r, f):
    t = (r * f) / math.pi
    z = t * math.pi
    return z, z.sin(), z.cos()


def direct(r, f):
    z, s, c = trig(r, f)
    zero = z == 0.0
    w = torch.where(zero, 1.0, z)
    a = torch.where(zero, 1.0, s / w)
    b = torch.where(zero, 0.0, c / w - a / w)
    z2 = z.square()
    near = z.abs() < 1.0e-3
    a = torch.where(near, 1.0+z2*(-1.0/6.0+z2*(1.0/120.0-z2/5040.0)), a)
    b = torch.where(near, z*(-1.0/3.0+z2*(1.0/30.0-z2/840.0)), b)
    return f * a, (f * b) * f


def partials(r, f, gy, gk, need_r):
    # d[f sinc(r f)]/df = cos(r f)
    # d/dr d/df = -f sin(r f)
    z, s, c = trig(r, f)
    df = (gy * c - gk * (s * f)).sum(0).view_as(f)
    if not need_r:
        return None, df
    w = torch.where(z == 0.0, 1.0, z)
    a = torch.where(z == 0.0, 1.0, s / w)
    b = (c - a) / w
    h = -a - (2.0 * b) / w
    z2 = z * z
    h = torch.where(z.abs() < 1.0e-3, (-1.0 / 3.0) + z2 * (0.1 - z2 / 168.0), h)
    b = torch.where(z.abs()<1.e-3,z*(-1.0/3.0+z2*(1.0/30.0-z2/840.0)),b)
    dr = ((gy * b + gk * (h * f)) * f * f).sum(1, keepdim=True)
    return dr, df


def validate(r, f, y, k):
    # Independent CPU forward, first derivative and mixed partial test on the live frequencies.
    p = r[:2048].detach().cpu().double().requires_grad_()
    q = f.detach().cpu().double().requires_grad_()
    with torch.enable_grad():
        t = (p * q) / math.pi
        w = torch.where(t == 0, 1.0, t * math.pi)
        z2 = (p*q).square()
        # Independent differentiable FP64 series through degree ten for the
        # near-zero guards. Subtracting two O(1/z^2) terms is ill-conditioned.
        series = 1. + z2*(-1./6.+z2*(1./120.+z2*(-1./5040.+z2*(1./362880.-z2/39916800.))))
        val = q * torch.where(z2 < 1.e-4, series, w.sin() / w)
        a = torch.linspace(-1.0, 1.0, val.numel(), device="cpu", dtype=torch.float64).reshape(
            val.shape
        )
        b = torch.cos(a * 7.0)
        (grad,) = torch.autograd.grad(val, p, b, create_graph=True)
        target = torch.autograd.grad((val * a).sum() + grad.sum(), (p, q))
        got = partials(p, q, a, b, True)
        mixed = max(float((t - u).abs().max().detach()) for t, u in zip(target, got))
        ref = direct(p, q)
        for label, actual, gold in [("phi", y, ref[0]), ("vjp", k, ref[1])]:
            err = float((actual[: len(p)].cpu().double() - gold).abs().max().detach())
            assert math.isfinite(err) and err < 0.01, (label, err)
            counts["wave_" + label] = err
        assert math.isfinite(mixed) and mixed < 1.0e-6, mixed
        counts["wave_mixed_grad"] = mixed


def run(r, f):
    assert r.dim() == 2 and r.size(1) == 1 and f.numel() == 16 and f.ndim in (1, 2)
    import waveops

    y, k = waveops.basis(r, f) if r.device.type == "npu" else direct(r, f)
    if r.device.type == "npu":
        if not counts["wave_forward"]:
            global sample
            sample = (
                r[:2048].detach().cpu(),
                f.detach().cpu(),
                y[:2048].detach().cpu(),
                k[:2048].detach().cpu(),
            )
        counts["wave_forward"] += 1
    return y, k


def setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def back(ctx, gy, gk):
    r, f = ctx.saved_tensors
    if r.device.type == "npu":
        counts["wave_backward"] += 1
    need = ctx.needs_input_grad[0]
    if r.device.type == "npu" and not torch.is_grad_enabled():
        import waveops

        ans = waveops.pull(r, f, gy, gk, need)
        if not counts["wave_tested"]:
            waveops.validate(r, f, gy, gk, need, ans, partials)
        return ans
    return partials(r, f, gy, gk, need)


for key in ("CPU", "PrivateUse1"):
    lib.impl("both", run, key)
torch.library.register_autograd("fg_wave::both", back, setup_context=setup)


def lower(gm):
    g = gm.graph
    q = {a.name: a for a in g.nodes}
    at = torch.ops.aten
    r, f, m = [q[n] for n in ("sqrt", "alias_3", "mm_25")]
    assert q["mul_11"].args == (r, f) and q["mul_13"].args == (f, q["where_6"])
    assert q["mul_217"].args == (m, f) and q["mul_221"].args == (q["div_18"], f)
    assert q["sum_17"].args == (q["mul_221"], [1], True)
    assert q["div_2"].args == (q["mul_11"], math.pi) and q["mul_12"].args == (q["div_2"], math.pi)
    dead = set()

    def ancestors(n):
        if n in (r, f, m) or n in dead:
            return
        assert n.op == "call_function", n
        dead.add(n)
        for t in n.all_input_nodes:
            ancestors(t)

    for n in ("mul_13", "sum_17"):
        ancestors(q[n])
    with g.inserting_before(q["mul_13"]):
        yz = g.call_function(torch.ops.fg_wave.both.default, (r, f))
        y, k = [g.call_function(operator.getitem, (yz, j)) for j in (0, 1)]
        q["mul_13"].replace_all_uses_with(y)
    with g.inserting_before(q["sum_17"]):
        x = g.call_function(at.mul.Tensor, (m, k))
        z = g.call_function(at.sum.dim_IntList, (x, [1], True))
        q["sum_17"].replace_all_uses_with(z)
    for n in reversed(list(g.nodes)):
        if n in dead and not n.users:
            g.erase_node(n)
    assert not any(n in dead for n in g.nodes)
    g.lint()
    gm.recompile()
