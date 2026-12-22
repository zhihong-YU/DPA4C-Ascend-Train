"""Fold disjoint zero-padded sums and remove transpose-gather-transpose copies."""

import torch
from edge_rules import isop, at


def stitch(g):
    def leaf(n):
        if not isop(n, at.cat.default) or n.args[1:] != (1,) or len(n.args[0]) != 3:
            return
        l, x, r = n.args[0]
        if not all(
            isop(v, at.new_zeros.default) and v.args[0] == x and len(v.args[1]) == 2 for v in (l, r)
        ):
            return
        if not all(v.meta.get("val") is not None for v in (x, n)):
            return
        z = x.meta["val"]
        if z.ndim != 2 or z.dtype != torch.float32 or z.size(1) <= 0:
            return
        b, w = map(int, z.shape)
        if l.args[1][0] != b or r.args[1][0] != b:
            return
        m = int(l.args[1][1])
        return (m, m + w, b, m + w + int(r.args[1][1]), x)

    def split(n):
        if isop(n, at.add.Tensor) and n.kwargs.get("alpha", 1) == 1:
            return split(n.args[0]) + split(n.args[1])
        return [leaf(n)]

    hits = []
    for n in reversed(list(g.nodes)):
        if not isop(n, at.add.Tensor) or not n.users:
            continue
        parts = split(n)
        if not all(parts) or len(parts) < 2:
            continue
        parts.sort(key=lambda x: x[0])
        if len({row[2:4] for row in parts}) != 1 or parts[0][0] != 0 or parts[-1][1] != parts[0][3]:
            continue
        if any(a[1] != b[0] for a, b in zip(parts, parts[1:])):
            continue
        with g.inserting_before(n):
            out = g.call_function(at.cat.default, ([x[-1] for x in parts], 1))
            out.meta.update(n.meta)
            n.replace_all_uses_with(out)
        hits.append([n.name, [b - a for a, b, *_ in parts]])
    assert hits
    return hits


def cols(g):
    hits = []
    for n in list(g.nodes):
        if not isop(n, at.clone.default):
            continue
        p = n.args[0]
        if not isop(p, at.permute.default) or list(p.args[1]) != [1, 0]:
            continue
        x = p.args[0]
        if not isop(x, at.index_select.default) or x.args[1] != 0:
            continue
        cp = x.args[0]
        if (
            not isop(cp, at.clone.default)
            or not isop(cp.args[0], at.permute.default)
            or list(cp.args[0].args[1]) != [1, 0]
        ):
            continue
        if not any(isop(t, torch.ops.fg_gp.aggregate.default) for t in n.users):
            continue
        with g.inserting_before(n):
            u = g.call_function(at.index_select.default, (cp.args[0].args[0], 1, x.args[2]))
            u.meta.update(n.meta)
            n.replace_all_uses_with(u)
        hits.append(n.name)
    assert hits
    return hits
