"""Dynamic flat-to-padded frame positions. Includes empty frames, no per-batch cache."""

import torch
import importlib

calls = {"prefix": 0, "original": 0}


def positions(counts, n):
    if counts.dim() != 1 or counts.dtype not in (torch.int32, torch.int64):
        raise ValueError("integer vector of atom counts required")
    if not counts.numel():
        if n:
            raise ValueError("missing counts")
        return 0, counts.new_empty(0)
    # Validate signed counts and shape. Never substitute the known training batch size.
    width = int(counts.max())
    if int(counts.min()) < 0:
        raise ValueError("negative frame length")
    ends = counts.cumsum(0)
    if int(ends[-1]) != n:
        raise ValueError("counts do not match atom axis")
    q = torch.arange(n, dtype=ends.dtype, device=counts.device)
    frame = torch.searchsorted(ends, q, right=True)
    starts = ends - counts
    return width, frame * width + (q - starts[frame])


def install():
    gb = importlib.import_module("deepmd.pt_expt.utils.graph_builder")
    mm = importlib.import_module("deepmd.pt_expt.model.make_model")
    original = gb.build_ragged_neighbor_graph
    assert mm.build_ragged_neighbor_graph is original
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(original))
    begin = source.index("    width = int(n_node.max())")
    end = source.index("    padded_coord = coord.new_zeros", begin)
    assert "padded_index = frame * width + slot" in source[begin:end]
    _SOURCE = (
        source[:begin]
        + "    width, padded_index = _candidate_positions(n_node,coord.shape[0])\n"
        + source[end:]
    )
    env = dict(vars(gb), _candidate_positions=positions)
    exec(compile("from __future__ import annotations\n" + _SOURCE, __file__, "exec"), env)
    mapped = env["build_ragged_neighbor_graph"]

    def dispatch(method, coord, atype, n_node, *args, **kwargs):
        use = n_node.device.type == "npu" and n_node.dtype == torch.int64 and n_node.dim() == 1
        calls["prefix" if use else "original"] += 1
        if use:
            import neighbor

            return neighbor.run(mapped, gb, method, coord, atype, n_node, *args, **kwargs)
        return (mapped if use else original)(method, coord, atype, n_node, *args, **kwargs)

    mm.build_ragged_neighbor_graph = dispatch
