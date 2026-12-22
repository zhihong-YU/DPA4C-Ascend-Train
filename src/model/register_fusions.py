"""Dispatcher, differentiable double-backward and safe FX integration, outside kernel hosts."""

from pathlib import Path
import json
import torch


def dpa4c_swiglu(x, y):
    from flag_gems.fused.dpa4c_swiglu import dpa4c_swiglu as run

    return run(x, y)


def dpa4c_swiglu_backward(x, y, g):
    from flag_gems.fused.dpa4c_swiglu import dpa4c_swiglu_backward as run

    return run(x, y, g)


LIB = torch.library.Library("dpa4c_fused", "DEF")
LIB.define("swiglu(Tensor x, Tensor y) -> Tensor")
LIB.define("swiglu_backward(Tensor x, Tensor y, Tensor g) -> (Tensor, Tensor)")
LIB.impl("swiglu", dpa4c_swiglu, "PrivateUse1")
LIB.impl("swiglu_backward", dpa4c_swiglu_backward, "PrivateUse1")
LIB.impl("swiglu", lambda x, y: (x * torch.sigmoid(x)) * y, "CPU")


def cpu_bwd(x, y, g):
    s = torch.sigmoid(x)
    return (g * y) * (s + (x * s) * (1 - s)), g * (x * s)


LIB.impl("swiglu_backward", cpu_bwd, "CPU")
LIB.impl("swiglu", lambda x, y: torch.empty(x.shape, device=x.device, dtype=x.dtype), "Meta")
LIB.impl(
    "swiglu_backward",
    lambda x, y, g: (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(y.shape, device=y.device, dtype=y.dtype),
    ),
    "Meta",
)


def setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def backward(ctx, g):
    x, y = ctx.saved_tensors
    return torch.ops.dpa4c_fused.swiglu_backward.default(x, y, g)


def double_backward(ctx, a, b):
    x, y, g = ctx.saved_tensors
    if a is None:
        a = torch.zeros_like(x)
    if b is None:
        b = torch.zeros_like(y)
    s = torch.sigmoid(x)
    p = x * s
    d = s + p * (1 - s)
    q = s * (1 - s) * (2 + x * (1 - 2 * s))
    return (a * g * y) * q + (b * g) * d, (a * g) * d, (a * y) * d + b * p


torch.library.register_autograd("dpa4c_fused::swiglu", backward, setup_context=setup)
torch.library.register_autograd(
    "dpa4c_fused::swiglu_backward", double_backward, setup_context=setup
)


def lower_swiglu(gm, out):
    rows = []
    for node in list(gm.graph.nodes):
        if (
            node.op != "call_function"
            or node.target != torch.ops.aten.sigmoid.default
            or len(node.users) != 1
        ):
            continue
        x = node.args[0]
        p = next(iter(node.users))
        if p.target != torch.ops.aten.mul.Tensor or len(p.users) != 1 or x not in p.args:
            continue
        z = next(iter(p.users))
        if z.target != torch.ops.aten.mul.Tensor:
            continue
        y = z.args[1] if z.args[0] is p else z.args[0]
        if not isinstance(y, torch.fx.Node):
            continue
        xm = x.meta.get("val")
        ym = y.meta.get("val")
        if (
            xm is None
            or ym is None
            or xm.dtype != torch.float32
            or ym.dtype != torch.float32
            or xm.shape != ym.shape
        ):
            continue
        if xm.numel() < 1000000:
            continue
        with gm.graph.inserting_before(z):
            v = gm.graph.call_function(torch.ops.dpa4c_fused.swiglu.default, (x, y))
        v.meta = z.meta
        z.replace_all_uses_with(v)
        gm.graph.erase_node(z)
        gm.graph.erase_node(p)
        gm.graph.erase_node(node)
        rows.append(
            dict(
                sigmoid=node.name,
                shape=list(xm.shape),
                x=x.name,
                y=y.name,
                qualification="Only unshared sigmoid and first-product nodes eliminated; inputs/slices and all external users preserved.",
            )
        )
    gm.graph.lint()
    gm.recompile()
    (Path(out) / "fusion-rewrites.json").write_text(json.dumps(rows, indent=2) + "\n")
    assert rows, "No safe SwiGLU rewrite found"
    return rows
