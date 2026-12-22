import torch
import json
from pathlib import Path

lib = torch.library.Library("edge_boundary", "DEF")
for key in ("core", "edge", "aggregate", "force", "end"):
    lib.define(key + "(Tensor(a) x) -> Tensor(a)")
    lib.impl(key, lambda x: x.view_as(x), "CompositeImplicitAutograd")


def lower(gm, outdir, variant):
    if variant != "Diag":
        import edge_rules

        edge_rules.lower(gm, outdir, variant)
    if "Diag" in variant:
        g = gm.graph
        ledger = {}
        nodes = {n.name: n for n in g.nodes}
        for name, key in [
            ("arg0_1", "core"),
            ("mm_3", "edge"),
            ("cat_3", "aggregate"),
            ("sum_8", "force"),
            ("index_add_14", "end"),
        ]:
            n = nodes[name]
            if name == "arg0_1":
                with g.inserting_before(next(q for q in g.nodes if q.op != "placeholder")):
                    a = g.call_function(getattr(torch.ops.edge_boundary, key).default, (n,))
            else:
                with g.inserting_after(n):
                    a = g.call_function(getattr(torch.ops.edge_boundary, key).default, (n,))
            n.replace_all_uses_with(a)
            a.args = (n,)
            ledger[key] = str(n.target)
        Path(outdir, "markers.json").write_text(json.dumps(ledger))
        g.lint()
        gm.recompile()


def finish(i, O):
    import sys

    if "edge_rules" in sys.modules:
        from edge_rules import counts

        if i in (0, 14, 49, 149):
            Path(O, "edge_hits.json").write_text(json.dumps(dict(counts)))
