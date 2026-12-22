"""Use the original feature blocks directly instead of assembling and slicing the same tensors."""

import torch
from edge_rules import swap, erase_dead
from partition_fit import slices


def lower(gm):
    graph = gm.graph
    at = torch.ops.aten
    nodes = list(graph.nodes)

    def catcut():
        for node in nodes:
            if node.target == at.cat.default and len(node.args) > 1 and node.args[1] == 1:
                if all(x.target == at.slice.Tensor for x in node.users) and node.users:
                    yield node

    (fact,) = [
        q
        for q in catcut()
        if len(q.args[0]) == 2 and any(tuple(x.args[1:]) == (1, 128, 176) for x in q.users)
    ]
    (back,) = [
        q
        for q in catcut()
        if len(q.args[0]) == 4 and any(tuple(x.args[1:]) == (1, 128, 223) for x in q.users)
    ]
    a, b = fact.args[0]
    assert a.target == b.target == at.div.Tensor
    tab = a.args[0].args[0]
    assert tab is b.args[0].args[0]
    for orig in (a, b):
        (alt,) = [
            q
            for q in nodes
            if q != orig and q.target == orig.target and tuple(q.args) == tuple(orig.args)
        ]
        alt.replace_all_uses_with(orig)
        graph.erase_node(alt)
    small = slices(fact, (128, 48, 40, 7))
    small[0].replace_all_uses_with(a)
    with graph.inserting_before(fact):
        split = graph.call_function(at.split_with_sizes.default, (b, [48, 40, 7], 1))
        swap(graph, small[1:], split)
    erase_dead(graph, [*small, fact])
    group = slices(back, (128, 95))
    group[0].replace_all_uses_with(back.args[0][0])
    with graph.inserting_before(back):
        suffix = graph.call_function(at.cat.default, (list(back.args[0][1:]), 1))
    group[1].replace_all_uses_with(suffix)
    erase_dead(graph, [*group, back])
    cols = sorted(tab.users, key=lambda q: q.args[2])
    assert len(cols) == 3 and all(q.target == at.slice.Tensor and q.args[1] == 1 for q in cols)
    assert [q.args[2] for q in cols] == [0, 2, 130]
    assert [q.args[3] for q in cols] == [2, 130, 2**63 - 1]
    with graph.inserting_before(cols[0]):
        parts = graph.call_function(at.split_with_sizes.default, (tab, [2, 128, 95], 1))
        swap(graph, cols, parts)
    erase_dead(graph, cols)
    graph.lint()
    gm.recompile()
