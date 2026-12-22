"""Shape-checked rewrites of a shared-vector product, Gram VJP and trilinear contraction."""

from pathlib import Path
import json
import torch
import operator
from edge_rules import at, isop, find

B = at.bmm.default
R = at.reshape.default
P = at.permute.default
T = at.transpose.int
E = at.expand.default


def lower(gm, outdir, variant):
    g = gm.graph
    preserve = {n for n in g.nodes if not n.users}

    def call(f, *xs):
        return g.call_function(f, xs)

    def view(x, *dims):
        return call(R, x, list(dims))

    def perm(x, *p):
        return call(P, x, list(p))

    def tr(a):
        return call(T, a, 1, 2)

    def mm(a, b):
        return call(at.mm.default, a, b)

    def bmm(a, b):
        return call(B, a, b)

    def swap(old, new):
        new.meta.update(old.meta)
        old.replace_all_uses_with(new)

    def src(x):
        if isop(x, R) and isop(x.args[0], E) and tuple(x.args[1]) == tuple(x.args[0].args[1]):
            return x.args[0].args[0]

    def adj(m):
        a, b = m.args
        ta = find(a, T)
        tb = find(b, T)
        assert all(tuple(n.args[1:]) == (1, 2) for n in (ta, tb))
        db = find(ta, B)
        da = find(tb, B)
        d = db.args[1]
        assert db.args == (ta, d) and da.args == (d, tb)
        return d, da, db

    def nextmm(n):
        while True:
            (u,) = [v for v in n.users if not isop(v, T)]
            if isop(u, B):
                return u
            assert u.target in (R, E, P, at.clone.default)
            n = u

    def path(n, z):
        seq = []
        while n != z:
            seq.append(n)
            (n,) = n.users
        return seq

    changes = {"variant": variant}
    base = [n for n in g.nodes if isop(n, B)]
    if "Sym" in variant:
        hits = []
        for n in base:
            left, right = map(src, n.args)
            if (
                right is None
                or not isop(left, P)
                or left.args[0] != right
                or tuple(left.args[1]) != (0, 2, 1)
            ):
                continue
            b, h, w = n.args[1].args[1]
            assert list(n.args[0].args[1]) == [b, w, h]
            if w <= 1:
                continue
            d, da, db = adj(n)
            v = find(find(da, R), P)
            assert list(v.args[1]) == [0, 2, 1]
            plus = find(v, at.add.Tensor)
            assert set(plus.args) == {v, find(db, R)} and plus.kwargs.get("alpha", 1) == 1
            with g.inserting_before(plus):
                s = call(at.add.Tensor, d, tr(d))
                swap(plus, bmm(n.args[1], s))
            hits.append([b, h, w])
        assert hits
        changes["symmetric_vjp"] = hits
    if "Join" in variant:

        def group(n):
            a, b = n.args
            if not isop(a, R) or not isop(a.args[0], at.clone.default):
                return
            ex = a.args[0].args[0]
            if not isop(ex, E) or len(ex.args[1]) != 4:
                return
            if not isop(b, R) or not isop(b.args[0], E):
                return
            un = ex.args[0]
            pe = b.args[0].args[0]
            if not isop(un, at.unsqueeze.default) or un.args[1] != 1 or not isop(pe, P):
                return
            if tuple(pe.args[1]) != (0, 1, 3, 2):
                return
            return n, un.args[0], pe.args[0], ex.args[1]

        ((n, x, y, shape),) = [v for q in base if (v := group(q))]
        b, p, k, h = shape
        assert list(n.args[0].args[1]) == [b * p, k, h] and list(n.args[1].args[1]) == [b * p, h, k]
        d, da, db = adj(n)
        dv = find(da, R)
        sm = find(dv, at.sum.dim_IntList)
        assert list(dv.args[1]) == [b, p, k, h] and list(sm.args[1]) == [1] and sm.args[2]
        f = find(n, R)
        back = find(db, R)
        assert list(f.args[1]) == [b, p, k, k] and list(back.args[1]) == [b, p, h, k]
        with g.inserting_before(n):
            y2 = view(y, b, p * k, h)
            swap(f, perm(view(bmm(x, tr(y2)), b, k, p, k), 0, 2, 1, 3))
        with g.inserting_before(da if list(g.nodes).index(da) < list(g.nodes).index(db) else db):
            g2 = view(perm(view(d, b, p, k, k), 0, 2, 1, 3), b, k, p * k)
            swap(sm, view(bmm(g2, y2), b, 1, k, h))
            swap(back, perm(view(bmm(tr(g2), x), b, p, k, h), 0, 1, 3, 2))
        changes["shared"] = list(shape)
    if "Dual" in variant or "Flat" in variant:
        hits = []
        for m in base:
            a, coef = map(src, m.args)
            if not isop(coef, R) or not isop(coef.args[0], R) or not isop(a, P):
                continue
            if len(coef.args[0].args[1]) != 3:
                continue
            i, j, k = coef.args[0].args[1]
            b, u, h = m.args[0].args[1]
            assert (
                i == h
                and list(m.args[1].args[1]) == [b, i, j * k]
                and list(coef.args[1]) == [i, j * k]
            )
            ct = find(m.args[1], T)
            dx = find(ct, B)
            assert dx.args[1] is ct and tuple(ct.args[1:]) == (1, 2)
            if "Flat" in variant:
                with g.inserting_before(m):
                    swap(m, view(mm(view(a, b * u, i), coef), b, u, j * k))
                with g.inserting_before(dx):
                    swap(
                        dx,
                        view(mm(view(dx.args[0], b * u, j * k), call(at.t.default, coef)), b, u, i),
                    )
                hits.append([b, u, i, j, k])
                continue
            q = nextmm(m)
            r = nextmm(q)
            y, z = q.args[1], r.args[1]
            _, _, v = y.args[1]
            _, _, w = z.args[1]
            assert list(y.args[1]) == [b, j, v] and list(z.args[1]) == [b, k, w]
            assert list(q.args[0].args[1]) == [b, u * k, j] and list(r.args[0].args[1]) == [
                b,
                u * v,
                k,
            ]
            for start, end in [(m, q), (q, r)]:
                axes = [tuple(n.args[1]) for n in path(start, end.args[0]) if isop(n, P)]
                assert axes == [(0, 1, 3, 2)]
            if "Lean" in variant and u <= v * w:
                continue
            delta, tmp, dz = adj(r)
            dq, mid, dy = adj(q)
            assert tmp in path(tmp, dq) and mid in path(mid, dx)
            with g.inserting_before(r):
                yz = call(at.mul.Tensor, view(y, b, j, 1, v, 1), view(z, b, 1, k, 1, w))
                packed = view(perm(yz, 0, 3, 4, 1, 2), b * v * w, j * k)
                zc = view(mm(packed, call(at.t.default, coef)), b, v * w, i)
                swap(r, view(bmm(a, tr(zc)), b, u * v, w))
            with g.inserting_before(
                tmp if list(g.nodes).index(tmp) < list(g.nodes).index(dz) else dz
            ):
                ds = view(delta, b, u, v * w)
                swap(dx, bmm(ds, zc))
                dc = view(bmm(tr(ds), a), b * v * w, i)
                dp = perm(view(mm(dc, coef), b, v, w, j, k), 0, 3, 4, 1, 2)
                gy = call(
                    at.sum.dim_IntList,
                    call(at.mul.Tensor, dp, view(z, b, 1, k, 1, w)),
                    [2, 4],
                    False,
                )
                gz = call(
                    at.sum.dim_IntList,
                    call(at.mul.Tensor, dp, view(y, b, j, 1, v, 1)),
                    [1, 3],
                    False,
                )
                swap(dy, gy)
                swap(dz, gz)
            hits.append([b, u, v, w, i, j, k])
        assert hits
        changes["triple"] = hits
    if "Tail" in variant:
        import tail_rules

        changes["tail"] = tail_rules.lower(g, variant)
    import strip_rules

    if "Stitch" in variant:
        changes["disjoint"] = strip_rules.stitch(g)
    if "Cols" in variant or "Pick" in variant:
        changes["gather"] = strip_rules.cols(g)
    assert len(changes) > 1
    for node in reversed(list(g.nodes)):
        if not node.users and node not in preserve and node.op == "call_function":
            g.erase_node(node)
    g.lint()
    gm.recompile()
    Path(outdir, "layout-rewrites.json").write_text(json.dumps(changes, indent=2))
