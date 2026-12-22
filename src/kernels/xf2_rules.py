"""Closed FX matches for a padded sum and an orthonormal rank-two basis, with its adjoint."""

from pathlib import Path
import torch
import json
import operator
import math
from gp_rules import register, ops

T = torch.ops.aten
s = 1 / math.sqrt(2)
t = 1 / math.sqrt(6)


def native_lift(a):
    xy, yz, u, xz, v = a.unbind(1)
    xy, yz, xz, c = xy * s, yz * s, xz * s, v * s
    return torch.stack((-u * t + c, xy, xz, xy, -u * t - c, yz, xz, yz, (u * 2) * t), -1).reshape(
        *u.shape, 3, 3
    )


def native_fold(a):
    x, y, z = a.unbind(-2)
    return torch.stack(
        (
            (y[..., 0] + x[..., 1]) * s,
            (z[..., 1] + y[..., 2]) * s,
            (z[..., 2] * t * 2 - y[..., 1] * t) - x[..., 0] * t,
            (z[..., 0] + x[..., 2]) * s,
            -y[..., 1] * s + x[..., 0] * s,
        ),
        1,
    )


def eligible(a, *rest):
    return (
        a.device.type == "npu"
        and 0 < a.numel() < 2**30
        and all(
            x.device == a.device
            and x.dtype == torch.float32
            and x.layout == torch.strided
            and sum((d - 1) * r for d, r in zip(x.shape, x.stride())) < 2**31 - 1
            for x in (a, *rest)
            if x is not None
        )
    )


def lift(a):
    assert a.dim() == 3 and a.shape[1] == 5
    return native_lift(a)


def fold(a, r):
    assert a.dim() == 4 and a.shape[2:] == (3, 3)
    assert r is None or r.shape == (a.size(0), 5, a.size(1))
    v = native_fold(a)
    return v if r is None else r + v


def setup(ctx, inputs, output):
    ctx.skip = len(inputs) > 1 and inputs[1] is not None


def dl(ctx, g):
    return ops.xf2_fold.default(g, None)


def df(ctx, g):
    return ops.xf2_lift.default(g), g if ctx.skip else None


register("xf2_lift(Tensor a) -> Tensor", lift, setup, dl)
register("xf2_fold(Tensor a, Tensor? residual) -> Tensor", fold, setup, df)


def isop(n, k):
    return isinstance(n, torch.fx.Node) and n.op == "call_function" and n.target == k


def unpack_sum(root):
    # Sum of disjoint zero-padded singleton columns along the last axis.
    parts = {}
    shape = None

    def visit(n):
        nonlocal shape
        if not isinstance(n, torch.fx.Node) or n.kwargs:
            return False
        if isop(n, T.add.Tensor) and len(n.args) == 2:
            return visit(n.args[0]) and visit(n.args[1])
        if not isop(n, T.cat.default) or len(n.args) != 2 or n.args[1] != 2 or len(n.args[0]) != 3:
            return False
        left, v, right = n.args[0]
        if not isop(v, T.unsqueeze.default) or v.args[1] != 2:
            return False
        value = v.args[0]
        for a in (left, right):
            if not isop(a, T.new_zeros.default) or a.args[0] is not value or len(a.args[1]) != 3:
                return False
            if a.kwargs and dict(a.kwargs) != {"pin_memory": False}:
                return False
        a, b = left.args[1], right.args[1]
        if a[:2] != b[:2] or min(a[2], b[2]) < 0 or a[2] in parts:
            return False
        cur = tuple(a[:2]) + (a[2] + b[2] + 1,)
        if shape is not None and cur != shape:
            return False
        shape = cur
        parts[a[2]] = value
        return True

    if visit(root) and shape and len(parts) == shape[2] and len(parts) > 1:
        return [parts[k] for k in range(len(parts))]


def closed(gm, outputs, source, reverse):
    # The interpreter only accepts linear operations. Test every independent
    # basis vector, including off-diagonal antisymmetric inputs to the adjoint.
    base = (
        torch.eye(9, dtype=torch.double).view(9, 1, 3, 3)
        if reverse
        else torch.eye(5, dtype=torch.double).view(5, 5, 1)
    )
    known = {source: base}

    def calc(n):
        if isinstance(n, (float, int)):
            return float(n)
        if n in known:
            return known[n]
        if n.kwargs:
            raise ValueError()
        if n.op == "get_attr" and str(n.target).startswith("_fusion6_scalar_"):
            a = getattr(gm, n.target)
            if a.numel() != 1 or a.requires_grad:
                raise ValueError()
            z = float(a.item())
        elif isop(n, T.select.int):
            x, dim, i = n.args
            q = calc(x)
            if dim % q.dim() < 2:
                raise ValueError()
            z = q.select(dim, i)
        elif isop(n, T.permute.default) and list(n.args[1]) == [0, 2, 1]:
            z = calc(n.args[0]).transpose(1, 2)
        elif isop(n, T.neg.default):
            z = -calc(n.args[0])
        elif isop(n, T.stack.default):
            if n.args[1] not in (-1, -2):
                raise ValueError()
            z = torch.stack([calc(x) for x in n.args[0]], n.args[1])
        elif n.target in (T.add.Tensor, T.sub.Tensor) and len(n.args) == 2:
            x, y = map(calc, n.args)
            if not (torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape):
                raise ValueError()
            z = x + y if n.target == T.add.Tensor else x - y
        elif n.target in (T.mul.Tensor, torch.ops.dpa4c_fusion6.mul_add.default):
            x, y = map(calc, n.args[:2])
            if torch.is_tensor(x) == torch.is_tensor(y):
                raise ValueError()
            z = x * y
            if len(n.args) == 3:
                more = calc(n.args[2])
                if not torch.is_tensor(more) or more.shape != z.shape:
                    raise ValueError()
                z = z + more
        else:
            raise ValueError()
        known[n] = z
        return z

    try:
        got = torch.stack([calc(x) for x in outputs], 1) if reverse else calc(outputs)
        ref = native_fold(base) if reverse else native_lift(base)
        return ref.shape == got.shape and torch.allclose(ref, got, rtol=8e-8, atol=1e-12)
    except (IndexError, ValueError, RuntimeError, TypeError, AttributeError):
        return False


def lower(gm, outdir, variant):
    g = gm.graph
    before = len(list(g.nodes))
    info = {"variant": variant, "before": before}
    if variant in ("Pack", "Sym", "Joint", "Fast"):
        (dot,) = [n for n in g.nodes if isop(n, ops.dot.default)]
        (force,) = [n for n in g.nodes if isop(n, ops.dot_force.default) and n.args[:2] == dot.args]
        a = dot.args[0]
        assert set(a.users) == {dot, force}

        def ancestors(n, stop):
            if n in stop:
                return set()
            result = set()
            pending = [n]
            while pending:
                v = pending.pop()
                if v not in stop and v not in result:
                    result.add(v)
                    pending.extend(v.all_input_nodes)
            return result

        # Locate the force contribution through its data dependency, not node IDs.
        def only(n, target):
            (q,) = [v for v in n.users if isop(v, target)]
            return q

        (pair,) = [n for n in force.users if n.target == operator.getitem and n.args[1] == 1]
        da = only(only(pair, T.reshape.default), T.squeeze.dim)
        candidates = []
        for n in g.nodes:
            if not isop(n, T.permute.default) or list(n.args[1]) != [0, 2, 1] or not da < n:
                continue
            parts = unpack_sum(n.args[0])
            if not parts or not all(da in ancestors(q, {force}) for q in parts):
                continue
            candidates.append((n, parts))
        perm, values = candidates[0] if len(candidates) == 1 else (None, None)
        if perm is None:
            raise RuntimeError("no unique padded column sum")
        if variant == "Pack":
            with g.inserting_before(perm):
                new = g.call_function(T.stack.default, (values, 1))
            new.meta.update(perm.meta)
            perm.replace_all_uses_with(new)
        else:
            # A permutation of the last two axes starts the basis construction.
            stack = a.args[0][0]
            q = stack.args[0][1]
            select = q.args[0]
            pv = select.args[0]
            assert isop(pv, T.permute.default) and list(pv.args[1]) == [0, 2, 1]
            raw = pv.args[0]
            if not closed(gm, a, raw, False) or not closed(gm, values, da, True):
                raise RuntimeError("basis differs from registered transform")
            end = only(perm, T.add.Tensor)
            assert (
                len(perm.users) == 1
                and end.args[1] is perm
                and not end.kwargs
                and len(end.args) == 2
            )
            for old, target, args in [
                (a, ops.xf2_lift.default, (raw,)),
                (end, ops.xf2_fold.default, (da, end.args[0])),
            ]:
                with g.inserting_before(old):
                    new = g.call_function(target, args)
                # Fold writes a contiguous result even when the skip is transposed.
                if old is a:
                    new.meta.update(old.meta)
                old.replace_all_uses_with(new)
        info.update(columns=len(values), dot=dot.name, force=force.name)
        g.eliminate_dead_code()
        g.lint()
        gm.recompile()
    info["after"] = len(list(g.nodes))
    (Path(outdir) / "xf2.json").write_text(json.dumps(info, indent=2))
