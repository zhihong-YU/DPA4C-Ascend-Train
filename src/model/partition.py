"""Group disjoint full partitions. Preserve view aliases and input version checks."""

import os
import operator
import torch
import batch_ops as bo

lib = torch.library.Library("fg_partition", "DEF")
lib.define("parts(Tensor(a) x, int[] widths) -> Tensor(a)[]")
lib.define("scaled(Tensor x, int[] widths, float scale) -> Tensor[]")
COUNTS = {"groups": 0, "direct": 0, "other": 0}


class Partition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, widths, scale):
        ctx.scale = scale
        if scale != 1.0:
            x = x * scale
        ctx.set_materialize_grads(False)
        ctx.widths = widths

        return torch.split(x, widths, dim=1)

    @staticmethod
    def backward(ctx, *gs):
        x = next((g for g in gs if g is not None), None)
        if x is None:
            return None, None, None
        if (
            not torch.is_grad_enabled()
            and x.device.type == "npu"
            and all(g is not None for g in gs)
        ):
            from _ascend.ops.dual_outer import stitch

            out = stitch(gs, ctx.scale)
            if out is not None:
                COUNTS["direct"] += 1
                if ctx.scale != 1.0:
                    bo.HITS["4"] += 1
                return out, None, None
        COUNTS["other"] += 1
        return (
            torch.cat(
                [
                    g if g is not None else x.new_zeros((x.size(0), w))
                    for g, w in zip(gs, ctx.widths)
                ],
                1,
            )
            * ctx.scale,
            None,
            None,
        )


def parts(x, widths):
    return list(Partition.apply(x, tuple(widths), 1.0))


lib.impl("parts", parts, "Autograd")
lib.impl("parts", lambda x, widths: list(x.split(widths, 1)), "CompositeExplicitAutograd")


def scaled(x, widths, scale):
    return list(Partition.apply(x, tuple(widths), scale))


lib.impl("scaled", scaled, "Autograd")
lib.impl(
    "scaled",
    lambda x, widths, scale: list((x * scale).split(widths, 1)),
    "CompositeExplicitAutograd",
)


def lower(gm):
    graph = gm.graph
    rows = []
    if os.getenv("DPA4_PARTS", "1") == "0":
        return rows
    for x in list(graph.nodes):
        t = x.meta.get("val")
        if (
            not isinstance(t, torch.Tensor)
            or t.ndim != 2
            or t.dtype != torch.float32
            or not 2 <= len(x.users) <= 4
        ):
            continue
        # Only large complete partitions in a functional graph.
        if t.numel() < (2**24 if bo.enabled(6) else 2**27) or t.size(1) > 2048:
            continue
        slices = []
        for s in x.users:
            if (
                s.target != torch.ops.aten.slice.Tensor
                or s.kwargs
                or len(s.args) not in (4, 5)
                or s.args[1] != 1
                or (len(s.args) > 4 and s.args[4] != 1)
            ):
                break
            if not all(isinstance(k, int) and k >= 0 for k in s.args[2:4]):
                break
            a, b = s.args[2:4]
            slices.append((a, min(b, t.size(1)), s))
        if len(slices) != len(x.users) or any(not s.users for _, _, s in slices):
            continue
        slices.sort(key=lambda v: v[0])
        if (
            slices[0][0] != 0
            or slices[-1][1] != t.size(1)
            or any(q[1] != p[0] for q, p in zip(slices, slices[1:]))
        ):
            continue
        widths = [b - a for a, b, _ in slices]
        if min(widths) < 1 or max(widths) > 1024:
            continue
        pos = {node: i for i, node in enumerate(graph.nodes)}
        lo, hi = min(pos[s] for s in x.users), max(pos[s] for s in x.users)
        # Moving views across writes or escaping to mutating consumers is unsafe.
        seen = set()
        pending = [x]
        while pending:
            a = pending.pop()
            if a in seen:
                continue
            seen.add(a)
            for user in a.users:
                schema = getattr(user.target, "_schema", None)
                if schema and any(arg.alias_info for arg in schema.returns):
                    pending.append(user)
        if any(
            getattr(getattr(u.target, "_schema", None), "is_mutable", False)
            for a in seen
            for u in a.users
        ):
            continue
        if any(
            getattr(getattr(n.target, "_schema", None), "is_mutable", False)
            for n in pos
            if lo < pos[n] < hi
        ):
            continue
        scale = None
        if (
            bo.enabled(4)
            and x.target == torch.ops.aten.mul.Tensor
            and len(x.args) == 2
            and isinstance(x.args[1], float)
            and x.args[1] != 1.0
            and len(widths) == 3
            and t.numel() >= 2**27
            and not any(
                getattr(getattr(n.target, "_schema", None), "is_mutable", False)
                for n in pos
                if pos[x] < pos[n] < lo
            )
        ):
            scale = x.args[1]
        with graph.inserting_before(next(n for n in graph.nodes if n in x.users)):
            out = (
                graph.call_function(torch.ops.fg_partition.parts.default, (x, widths))
                if scale is None
                else graph.call_function(
                    torch.ops.fg_partition.scaled.default, (x.args[0], widths, scale)
                )
            )
            for i, (_, _, s) in enumerate(slices):
                z = graph.call_function(operator.getitem, (out, i))
                z.meta = s.meta.copy()
                s.replace_all_uses_with(z)
        rows.append(dict(source=x.name, scale=scale, widths=widths, rows=t.size(0)))
        for _, _, s in slices:
            graph.erase_node(s)
        if scale is not None:
            graph.erase_node(x)
    COUNTS["groups"] = len(rows)
    return rows
