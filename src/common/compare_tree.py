import torch


def compare(a, b):
    rows = []

    def visit(x, y, k):
        if torch.is_tensor(x):
            assert x.shape == y.shape and x.dtype == y.dtype
            u = x.double()
            v = y.double()
            assert torch.isfinite(u).all() and torch.isfinite(v).all()
            diff = (u - v).abs()
            rows.append(
                dict(
                    key=k,
                    n=u.numel(),
                    error2=float(diff.square().sum()),
                    base2=float(v.square().sum()),
                    maximum=float(diff.max()) if diff.numel() else 0.0,
                )
            )
        elif isinstance(x, dict):
            assert x.keys() == y.keys()
            for n in x:
                visit(x[n], y[n], k + "/" + str(n))
        elif isinstance(x, (list, tuple)):
            assert len(x) == len(y)
            for i, (p, q) in enumerate(zip(x, y)):
                visit(p, q, k + "/" + str(i))
        else:
            assert x == y, (k, x, y)

    visit(a, b, "")
    return dict(
        tensors=len(rows),
        l2=(sum(v["error2"] for v in rows) / max(sum(v["base2"] for v in rows), 1e-50)) ** 0.5,
        maximum=max(v["maximum"] for v in rows),
        rows=rows,
    )
