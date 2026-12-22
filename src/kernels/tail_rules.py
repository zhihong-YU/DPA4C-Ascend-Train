import operator
import torch
from gp_rules import register, ops
from edge_rules import at, isop


def formula(x, r, m, u, q):
    h = (x / r) / r
    t = (q + ((-u) * h).sum(1, keepdim=True)) / (2 * r)
    y = t * x
    return ((u / r + y) + y) * m


def forward(x, r, m, u, q, lo, hi, za, zb, budget):
    if x.device.type == "npu":
        import tail_gems

        y = tail_gems.run(x, r, m, u, q, budget=abs(budget))
    else:
        y = formula(x, r, m, u, q)
    if budget > 0:
        return y, torch.index_add(za, 0, lo, y) - torch.index_add(zb, 0, hi, y)
    return y, x.new_empty(())


def setup(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.budget = inputs[-1]
    ctx.save_for_backward(*inputs[:7])


def grad(ctx, e, g):
    x, r, m, u, q, lo, hi = ctx.saved_tensors
    if x.device.type == "npu" and not torch.is_grad_enabled() and not ctx.needs_input_grad[2]:
        import tail_gems

        if g is None:
            dx, dr, du, dq = tail_gems.run(x, r, m, u, q, e, budget=abs(ctx.budget))
        else:
            dx, dr, du, dq = tail_gems.run(x, r, m, u, q, g, lo, hi, e, abs(ctx.budget))
        return dx, dr, None, du, dq, None, None, g, None if g is None else -g, None
    t = e
    if g is not None:
        diff = g.index_select(0, lo) - g.index_select(0, hi)
        t = diff if t is None else diff + t
    h = (x / r) / r
    v = u / r
    b = (q + ((-u) * h).sum(1, True)) / (2 * r)
    w = t * m
    j = w * x
    dq = (j + j).sum(1, True) / (2 * r)
    du = w / r - dq * h
    dx = w * b + w * b + ((-u * dq) / r) / r
    dr = (-w * (v / r) + (-u * dq) * (-h / r) + ((-u * dq) / r) * (-h)).sum(1, True) - 2 * dq * b
    dm = (t * ((v + b * x) + b * x)).sum(1, True)
    return dx, dr, dm, du, dq, None, None, g, None if g is None else -g, None


register(
    "radial(Tensor x,Tensor r,Tensor m,Tensor u,Tensor q,Tensor? lo,Tensor? hi,Tensor? za,Tensor? zb,int budget) -> (Tensor,Tensor)",
    forward,
    setup,
    grad,
)


def lower(g, variant):
    def match(y, op):
        assert isop(y, op), (y, op)
        return y.args

    def add(y):
        assert y.kwargs.get("alpha", 1) == 1
        return match(y, at.add.Tensor)

    def mul(y):
        return match(y, at.mul.Tensor)

    def div(y):
        return match(y, at.div.Tensor)

    (sub,) = [
        n
        for n in g.nodes
        if isop(n, at.sub.Tensor) and all(isop(z, at.index_add.default) for z in n.args)
    ]
    a, b = sub.args
    assert len(a.users) == len(b.users) == 1 and sub.kwargs.get("alpha", 1) == 1
    assert (
        a.args[1] == b.args[1] == 0
        and a.args[3] is b.args[3]
        and all(n.kwargs.get("alpha", 1) == 1 for n in (a, b))
    )
    y = a.args[3]
    end, m = mul(y)
    left, v = add(end)
    d, w = add(left)
    u, r = div(d)
    exp, x = mul(v)
    assert mul(w) == (exp, x)
    delta = match(exp, at.expand.default)[0]
    tot, scale = div(delta)
    assert match(scale, at.mul.Scalar) == (r, 2)
    q, sm = add(tot)
    assert match(sm, at.sum.dim_IntList)[1:] == ([1], True) or (
        list(sm.args[1]) == [1] and sm.args[2]
    )
    neg, h = mul(sm.args[0])
    assert match(neg, at.neg.default) == (u,) and div(h)[1] == r and div(div(h)[0]) == (x, r)
    assert (
        isop(m, at._to_copy.default)
        and isop(m.args[0], at.unsqueeze.default)
        and m.args[0].args[1] == 1
    )
    joint = "Twin" in variant
    budget = 4096 if "Big" in variant else 1024 if "Mini" in variant else 2048
    # lo/hi and zero buffers are created after the old edge value but before the first scatter.
    args = (a.args[2], b.args[2], a.args[0], b.args[0]) if joint else (None,) * 4
    with g.inserting_before(sub if joint else y):
        pair = g.call_function(
            ops.radial.default, (x, r, m, u, q, *args, budget if joint else -budget)
        )
        value = g.call_function(operator.getitem, (pair, 0))
        value.meta.update(y.meta)
        if joint:
            node = g.call_function(operator.getitem, (pair, 1))
            node.meta.update(sub.meta)
            sub.replace_all_uses_with(node)
            g.erase_node(sub)
            g.erase_node(a)
            g.erase_node(b)
        y.replace_all_uses_with(value)
    return dict(gather=joint, budget=budget)
