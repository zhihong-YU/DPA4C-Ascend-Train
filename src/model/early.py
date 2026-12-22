"""Prepare a private pair of edge indices before the expensive force chain."""

import torch

lib = torch.library.Library("fg_scan", "DEF")
lib.define("prepare(Tensor x, int row, int modulus, int site) -> Tensor")


def prepare(x, row, modulus, site):
    i = torch.remainder(x.select(0, row), modulus)
    if x.device.type == "npu":
        import learned

        learned.enqueue(i, site)
    return i


for backend in ("CPU", "PrivateUse1", "Meta"):
    lib.impl("prepare", prepare, backend)


def lower(gm):
    g = gm.graph
    targets = [n for n in g.nodes if n.target == torch.ops.fg_gp.radial.default]
    assert len(targets) == 1
    radial = targets[0]
    anchor = next(n for n in g.nodes if n.op != "placeholder")
    for site, i in enumerate(radial.args[5:7]):
        assert i.target == torch.ops.aten.remainder.Scalar
        view, m = i.args
        assert type(m) is int and m > 0 and view.target == torch.ops.aten.select.int
        x, dim, row = view.args
        assert x.op == "placeholder" and dim == 0 and type(row) is int
        assert all(n is radial or n.target == torch.ops.aten.index_add.default for n in i.users)
        with g.inserting_before(anchor):
            fresh = g.call_function(torch.ops.fg_scan.prepare.default, (x, row, m, site))
        i.replace_all_uses_with(fresh)
        g.erase_node(i)
        if not view.users:
            g.erase_node(view)
    g.lint()
    gm.recompile()
