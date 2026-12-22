"""FX lowering for repeated count→frame maps, including arbitrary ragged batches."""

import operator
import torch
from edge_rules import counts

lib = torch.library.Library("fg_scan", "FRAGMENT")
lib.define("frame_ids(Tensor atom,Tensor counts,Tensor nloc) -> (Tensor,Tensor)")
_expected = {}


def fixed(x, y, width):
    from xf2_plane import same

    key = x.device, x.numel(), width
    if key not in _expected:
        _expected[key] = torch.full_like(x, width)
    target = _expected[key]
    return same(x, target) and (x.data_ptr() == y.data_ptr() or same(y, target))


def generate(atom, lengths, nloc):
    def fallback():
        end = lengths.cumsum(0)
        pos = torch.arange(atom.numel(), device=atom.device, dtype=torch.int64)
        ids = torch.searchsorted(end, pos, right=True).clamp_max(lengths.size(0) - 1)
        j = pos - (end - lengths).index_select(0, ids)
        return ids, j < nloc.index_select(0, ids)

    n = atom.numel()
    nf = lengths.numel()
    if (
        atom.device.type == "npu"
        and n > 0
        and nf > 0
        and n % nf == 0
        and lengths.shape == nloc.shape == (nf,)
        and lengths.device == nloc.device == atom.device
        and lengths.dtype == nloc.dtype == torch.int64
        and lengths.is_contiguous()
        and nloc.is_contiguous()
        and fixed(lengths, nloc, n // nf)
    ):
        ids = torch.div(
            torch.arange(n, device=atom.device, dtype=torch.int64), n // nf, rounding_mode="floor"
        )
        mask = torch.ones_like(atom, dtype=torch.bool)
        if counts["frames_direct"] == 0:
            a, b = fallback()
            assert torch.equal(a.cpu(), ids.cpu()) and torch.equal(b.cpu(), mask.cpu())
        counts["frames_direct"] += 1
        return ids, mask
    counts["frames_generic"] += 1
    return fallback()


lib.impl("frame_ids", generate, "CPU")
lib.impl("frame_ids", generate, "PrivateUse1")
lib.impl(
    "frame_ids",
    lambda a, l, n: (torch.empty_like(a), torch.empty_like(a, dtype=torch.bool)),
    "Meta",
)


def lower(gm):
    g = gm.graph
    at = torch.ops.aten

    def op(q, t):
        assert q.op == "call_function" and q.target == t, (q, t)
        return q.args

    def same(var, t, args):
        assert tuple(op(var, t)) == args, (var, args)

    def subgraph(q):
        vals, limit = op(q, at.minimum.default)
        assert vals.kwargs["dtype"] == limit.kwargs["dtype"] == torch.int64
        (search,) = op(vals, at._to_copy.default)
        cumul, pos = op(search, at.searchsorted.Tensor)
        assert search.kwargs.get("right") is True
        nc, axis = op(cumul, at.cumsum.default)
        assert axis == 0 and nc.op == "placeholder"
        (sz,) = op(limit, at._to_copy.default)
        total, one = op(sz, at.sub.Tensor)
        (ones,) = op(total, at.sum.default)
        same(ones, at.ones_like.default, (nc,))
        assert one == 1
        start, stop = op(pos, at.arange.start_step)
        assert start == 0 and pos.kwargs.get("dtype") == torch.int64
        return nc, stop

    roots = [
        n
        for n in g.nodes
        if n.target == at.minimum.default
        and n.args[0].target == at._to_copy.default
        and n.args[0].args[0].target == at.searchsorted.Tensor
    ]
    assert len(roots) >= 2
    nc, stop = subgraph(roots[0])
    assert all(subgraph(q) == (nc, stop) for q in roots)
    matches = []
    for t in g.nodes:
        if t.target != at.bitwise_and.Tensor:
            continue
        ge, lt = t.args
        if (
            ge.target == at.ge.Scalar
            and lt.target == at.lt.Tensor
            and ge.args[0].op == "placeholder"
        ):
            matches.append(t)
    (mask,) = matches
    ge, lt = mask.args
    atom, zero = ge.args
    assert zero == 0
    nloc = lt.args[1].args[0]
    masks = []
    for lt in g.nodes:
        if (
            lt.target != at.lt.Tensor
            or lt.args[0].target != at.sub.Tensor
            or lt.args[1].target != at.index_select.default
        ):
            continue
        if lt.args[1].args[0] is not nloc:
            continue
        offset, nloc_take = lt.args
        r0, st = op(offset, at.sub.Tensor)
        same(r0, at.arange.start_step, (0, stop))
        begin, d, ids1 = op(st, at.index_select.default)
        ends, nc2 = op(begin, at.sub.Tensor)
        same(ends, at.cumsum.default, (nc, 0))
        assert nc2 == nc
        nl, e, ids2 = op(nloc_take, at.index_select.default)
        assert nl is nloc and nloc.op == "placeholder" and d == e == 0
        for ids in (ids1, ids2):
            neg, wrapped, root = op(ids, at.where.self)
            assert root in roots
            same(neg, at.lt.Scalar, (root, 0))
            assert op(wrapped, at.add.Tensor)[0] == root
        masks.append(lt)
    assert masks
    with g.inserting_before(roots[0]):
        res = g.call_function(torch.ops.fg_scan.frame_ids.default, (atom, nc, nloc))
        fid = g.call_function(operator.getitem, (res, 0))
        valid = g.call_function(operator.getitem, (res, 1))
    for m in masks:
        m.replace_all_uses_with(valid)
    for f in roots:
        f.replace_all_uses_with(fid)
    # Delete only the now-unused, proven pure ancestor slice.
    todo = list(masks) + list(roots)
    while todo:
        n = todo.pop()
        if n.users or n.op != "call_function":
            continue
        todo.extend(n.all_input_nodes)
        g.erase_node(n)
    assert not any(q in set(g.nodes) for q in roots)
    g.lint()
    gm.recompile()
