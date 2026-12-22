"""Exact CPU force-norm loss for the current MAE contract. No FP32 shortening or label substitution."""

import torch
import math


class NormLoss(torch.autograd.Function):
    """Masked CPU vector MAE. Keep the FP64 reduction and the zero subgradient."""

    @staticmethod
    def forward(ctx, pred, target, mask):
        assert not target.requires_grad and not mask.requires_grad
        assert target.dtype == torch.float64 and mask.dtype == torch.float64
        diff = target - pred
        norm = torch.linalg.vector_norm(diff, dim=1)
        total = (norm * mask).sum()
        dof = mask.sum().clamp_min(1)
        ctx.save_for_backward(diff, norm, mask, dof)
        return total / dof

    @staticmethod
    def backward(ctx, grad):
        diff, norm, mask, dof = ctx.saved_tensors
        denom = norm.masked_fill(norm == 0, 1.0)
        unit = diff / denom[:, None]
        result = unit * ((-grad / dof) * mask)[:, None]
        return result, None, None


def calculate(self, lr, s, l):
    assert self.has_f and self.has_e and self.loss_func == "mae" and self.f_use_norm
    m = s["mask"].reshape(-1).to(dtype=s["energy"].dtype)
    n = s["n_node"].long().reshape(-1)
    z = n.numel()
    size = torch.segment_reduce(m, "sum", lengths=n)
    inv = torch.where(size > 0, 1.0 / size.clamp_min(1), torch.zeros_like(size))
    err = (s["energy"].reshape(z, -1) - l["energy"].reshape(z, -1)).abs()
    mae_e = (err.mean(1) * inv).mean()
    force = s["force"].reshape(-1, 3)
    target = l["force"].reshape(-1, 3)
    assert force.device == target.device == torch.device("cpu")
    mae_f = NormLoss.apply(force, target, m)
    ratio = lr / self.starter_learning_rate
    pe = l["find_energy"] * (self.limit_pref_e + (self.start_pref_e - self.limit_pref_e) * ratio)
    pf = l["find_force"] * (self.limit_pref_f + (self.start_pref_f - self.limit_pref_f) * ratio)
    val = pe * mae_e + pf * mae_f
    other = {
        "mae_e": self.display_if_exist(mae_e, l["find_energy"]),
        "mae_f": self.display_if_exist(mae_f, l["find_force"]),
        "rmse": val.sqrt(),
    }
    return val, other


def run(native, self, lr, natoms, s, l):
    import w4

    if w4.step in (0, 26, 48):
        with torch.enable_grad():
            x, y = [s[k].detach().clone().requires_grad_(True) for k in ("energy", "force")]
            sample = dict(s, energy=x, force=y)
            r, info = native(self, lr, natoms, sample, l, False)
            ry, aux = calculate(self, lr, sample, l)
            assert info.keys() == aux.keys(), (info.keys(), aux.keys())
            diff = [(r - ry).abs(), *((info[k] - aux[k]).abs() for k in aux)]
            diff.extend(
                (a - b).abs().max()
                for a, b in zip(torch.autograd.grad(r, (x, y)), torch.autograd.grad(ry, (x, y)))
            )
            mx = max(float(t.max().detach()) for t in diff)
            assert math.isfinite(mx) and mx < 1e-10, mx
            w4.counts["cpu_loss_check_" + str(w4.step)] = mx
    v, more = calculate(self, lr, s, l)
    self.l2_l = v
    self.l2_more = more
    w4.counts["cpu_loss_short"] += 1
    return v, more
