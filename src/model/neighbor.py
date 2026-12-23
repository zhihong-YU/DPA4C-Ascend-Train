DENSE = True
"""Uniform non-periodic frames: derive all edges from current coordinates each call."""
import torch
import json
from deepmd.dpmodel.utils.neighbor_graph.graph import (
    NeighborGraph,
    pad_and_guard_edges,
    apply_pair_exclusion,
)


def compact_dense(x, a, cut, pair):
    nf, width = a.shape
    diff = x[:, None, :, :] - x[:, :, None, :]
    dist = torch.linalg.vector_norm(diff, dim=-1)
    axis = torch.arange(width, device=x.device)
    keep = ((dist <= cut) & (axis[:, None] != axis[None, :])).reshape(-1).nonzero().reshape(-1)
    vec = diff.reshape(-1, 3).index_select(0, keep)
    if width == 16 and keep.is_contiguous() and keep.numel() < 2**29:
        from edgeids import fresh

        idx, mask = fresh(keep)
        vec = torch.cat((vec, vec.new_zeros((2, 3))), dim=0)
    else:
        dst = torch.div(keep, width, rounding_mode="floor")
        src = dst - torch.remainder(dst, width) + torch.remainder(keep, width)
        idx, vec, mask = pad_and_guard_edges(torch.stack((src, dst), 0), vec, None)
    graph = NeighborGraph(
        n_node=torch.full((nf,), width, dtype=torch.int64, device=x.device),
        edge_index=idx,
        edge_vec=vec,
        edge_mask=mask,
    )
    if pair is not None:
        graph = apply_pair_exclusion(graph, a.reshape(-1), pair)
    return graph


def accelerated(gb, method, coord, atype, n_node, box, rcut, pair_excl, *, with_csr=False):
    with torch._C.DisableTorchFunction():
        if method != "dense" or box is not None or with_csr:
            return
        nf = n_node.numel()
        if nf < 1 or coord.dim() != 2 or coord.shape[1] != 3 or coord.shape[0] % nf:
            return
        width = coord.shape[0] // nf
        if width < 1 or atype.numel() != nf * width or coord.shape[0] * width >= 2**30:
            return
        if not bool((n_node == width).all() & (atype >= 0).all()):
            return
        import batch_packet
        import w4
        pack = batch_packet.current(atype,n_node,coord)
        if pack is not None:
            x = pack.coords.to(atype.device,non_blocking=True).reshape(nf,width,3)
            w4.counts["pinned_geometry"] += 1
            if w4.counts["pinned_geometry"] <= 2:
                assert torch.equal(x.cpu(),coord.float().reshape_as(x).cpu())
                if coord.requires_grad:
                    assert x.requires_grad
                    seed = torch.linspace(-1,1,coord.numel(),dtype=torch.float32).view_as(coord)
                    got, = torch.autograd.grad(pack.coords, coord, seed, retain_graph=True)
                    assert torch.equal(got, seed.to(coord))
        else:
            x = coord.to(dtype=torch.float32).to(atype.device).reshape(nf, width, 3)
        a = atype.reshape(nf, width)
        if DENSE:
            return compact_dense(x, a, rcut, pair_excl)
        return gb.build_neighbor_graph_for_method(
            method, x, a, box, rcut, pair_excl, with_csr=False
        )


def run(mapped, gb, method, coord, atype, n_node, *args, **kw):
    import w4

    result = accelerated(gb, method, coord, atype, n_node, *args, **kw)
    if result is None:
        w4.counts["generic_geometry"] += 1
        return mapped(method, coord, atype, n_node, *args, **kw)
    w4.counts["uniform_geometry"] += 1
    if w4.step == 0:
        ref = mapped(method, coord, atype, n_node, *args, **kw)
        compare = {}
        with torch._C.DisableTorchFunction():
            for k in ["edge_index", "edge_vec", "n_node", "edge_mask"]:
                x, y = getattr(result, k), getattr(ref, k)
                assert x.shape == y.shape and x.dtype == y.dtype and x.device == y.device, (
                    k,
                    x.shape,
                    y.shape,
                )
                assert torch.equal(x.cpu(), y.cpu()), k
                compare[k] = list(x.shape)
        (w4.out / "checked_geometry.json").write_text(json.dumps(compare))
    return result
