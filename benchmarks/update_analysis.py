"""Identify the largest contributions to a matched pair's first parameter update.

Run on trusted local outputs. The two directories must use the same workload,
initial parameter digest and matrix precision. No NPU is required.
"""

import argparse
import json
from pathlib import Path
import math


def measure(a, b):
    import torch

    if not a or a.keys() != b.keys():
        raise ValueError("Parameter names differ or were not recorded")
    items = {}
    for k in sorted(a):
        x, y = a[k], b[k]
        if x.shape != y.shape or not x.numel() or x.dtype != y.dtype:
            raise ValueError(f"Incompatible tensors for {k}")
        x, y = x.double(), y.double()
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError(f"Non-finite values for {k}")
        diff = x - y
        items[k] = dict(
            shape=list(x.shape),
            error2=diff.square().sum().item(),
            norm2=y.square().sum().item(),
            abs_max=diff.abs().max().item(),
            changed=(x != y).sum().item(),
            sign_flips=(x * y < 0).sum().item(),
        )
    return items


def relative(error, norm):
    return math.sqrt(error / max(norm, 1e-50))


def summary(gradients, updates):
    error = math.fsum(row["error2"] for row in updates.values())

    def total_l2(items):
        return relative(
            math.fsum(row["error2"] for row in items.values()),
            math.fsum(row["norm2"] for row in items.values()),
        )

    def detail(row):
        return dict(
            l2=relative(row["error2"], row["norm2"]),
            **{k: row[k] for k in ("abs_max", "changed", "sign_flips")},
        )

    key = max(updates, key=lambda k: updates[k]["error2"])
    fit = math.fsum(row["error2"] for k, row in updates.items() if "fitting_net." in k)
    out = dict(
        gradient_l2=total_l2(gradients),
        update_l2=total_l2(updates),
        fitting_share=fit / max(error, 1e-50),
    )
    if not error:
        return dict(out, largest_parameter=None)
    if key not in gradients or gradients[key]["shape"] != updates[key]["shape"]:
        raise ValueError("No matching gradient for the largest update discrepancy")
    return dict(
        out,
        largest_parameter=key,
        shape=updates[key]["shape"],
        layer_share=updates[key]["error2"] / error,
        gradient=detail(gradients[key]),
        update=detail(updates[key]),
    )


def analyze(left, right):
    import torch

    left, right = left.resolve(strict=True), right.resolve(strict=True)
    if left == right:
        raise ValueError("Use independent runs")
    for name, keys in (
        ("metadata", ("initial_parameter_sha256", "model", "batch", "warmup", "steps")),
        ("hf32", ("flags",)),
    ):
        a, b = [
            json.loads((p / (name + ".json")).read_text(encoding="utf-8")) for p in (left, right)
        ]
        if any(a[k] != b[k] for k in keys):
            raise ValueError(f"Different {name} fields")
    first_a, first_b = [
        json.loads((p / "steps.json").read_text(encoding="utf-8"))[0] for p in (left, right)
    ]
    if first_a["step"] != first_b["step"] or first_a["lr"] != first_b["lr"]:
        raise ValueError("Different first-step index or learning rate")

    def diffs(kind):
        return measure(
            *(
                torch.load(p / (kind + "-step001.pt"), map_location="cpu", weights_only=True)
                for p in (left, right)
            )
        )

    return summary(diffs("gradient"), diffs("updates"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("control", type=Path)
    args = ap.parse_args()
    print(json.dumps(analyze(args.candidate, args.control), indent=2, allow_nan=False))
