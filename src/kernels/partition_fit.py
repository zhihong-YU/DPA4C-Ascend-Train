"""Replace disjoint fit-feature slices with one split and a single concatenating adjoint."""

import torch
from edge_rules import swap, erase_dead

WIDTHS = (128, 136, 36, 1, 72, 16, 4, 2, 16, 2, 128)


def slices(base, widths):
    nodes = list(base.users)
    assert len(nodes) == len(widths)
    assert all(
        q.target == torch.ops.aten.slice.Tensor and not q.kwargs and len(q.args) == 4 for q in nodes
    )
    nodes.sort(key=lambda n: n.args[2])
    pos = 0
    for q, w in zip(nodes, widths, strict=True):
        assert tuple(q.args) == (base, 1, pos, pos + w)
        pos += w
    return nodes


def lower(gm):
    g = gm.graph
    at = torch.ops.aten
    (left,) = [
        u for u in g.nodes if u.target == at.slice.Tensor and tuple(u.args[1:]) == (1, 0, 411)
    ]
    base = left.args[0]
    assert base.target == at.div.Tensor
    outer = slices(base, (411, 2, 128))
    inner = slices(left, WIDTHS[:9])
    assert left is outer[0] and sum(WIDTHS) == 541
    with g.inserting_after(base):
        import fitparts

        parts = g.call_function(fitparts.ops.pieces.default, (base,))
    with g.inserting_before(left):
        swap(g, [*inner, *outer[1:]], parts)
    erase_dead(g, [*inner, *outer])
    g.lint()
    gm.recompile()
