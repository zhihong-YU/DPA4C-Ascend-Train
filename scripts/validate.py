"""Validate full training artifacts, CPU gradient error and operator evidence."""

import math
import sys

import torch

from compare_tree import compare
from contract import BENCH, TRAIN, config, digest, finite, load, metrics, require, root, save
from policy import compare_steps, coverage, guard, pair_passes, strict


def read(run, key):
    obj = load(run / (key + ".json"))
    require(finite(obj), f"Nonfinite value in {key}")
    return obj


def state(run, name):
    return torch.load(run / (name + ".pt"), map_location="cpu", weights_only=False)


def gradient_report(run, ref):
    current = state(run, "gradient-preclip-step001")
    gold = state(ref, "gradients-step001-global")
    require(current.keys() == gold.keys() and len(gold) == 23, "Gradient names differ")
    rows = []
    for name, ref_tensor in gold.items():
        x, y = current[name].double(), ref_tensor.double()
        require(x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all(), name)
        delta = (x - y).abs()
        rows.append(
            dict(
                name=name,
                elements=x.numel(),
                max_abs=delta.max().item(),
                outside=int((delta > 1e-7 + 1e-4 * y.abs()).sum()),
                error_squared=delta.square().sum().item(),
                norm_squared=y.square().sum().item(),
            )
        )

    def total(key):
        return sum(item[key] for item in rows)

    require(total("elements") == 2188865, "Incomplete CPU reference")
    return dict(
        layers=rows,
        elements=total("elements"),
        outside=total("outside"),
        relative_l2=math.sqrt(total("error_squared") / total("norm_squared")),
    )


def training_state(run, reference=None):
    """Check all three final tensor trees. Optimizer drift is a diagnostic."""
    live = state(run, "final-state")
    other = state(reference, "final-state") if reference is not None else live
    out = {}
    for key in ("model", "optimizer", "ema"):
        detail = compare(live[key], other[key])
        require(detail["tensors"] > 0 and finite(detail), "Invalid final " + key)
        item = {"tensors": detail["tensors"], "elements": sum(row["n"] for row in detail["rows"])}
        if reference is not None:
            item["relative_l2"] = detail["l2"]
            item["max_absolute"] = detail["maximum"]
        out[key] = item
    return out


def initial_update_detail(data):
    total = sum(x["error2"] for x in data["rows"])
    rows = sorted(data["rows"], key=lambda x: -x["error2"])
    return dict(
        max_absolute=data["maximum"],
        largest_terms=[
            {"name": row["key"], "fraction_squared_error": row["error2"] / max(total, 1e-50)}
            for row in rows[:3]
        ],
    )


def paired(run, base):
    require(run.resolve() != base.resolve(), "Self-comparison is invalid")
    require(read(run, "hf32")["flags"] == read(base, "hf32")["flags"], "Different matrix modes")
    for key in ("initial_parameter_sha256", "batch", "warmup", "steps"):
        require(read(run, "metadata")[key] == read(base, "metadata")[key], key)
    pair = compare_steps(read(run, "steps"), read(base, "steps"))
    for key in ("gradient-step001", "updates-step001"):
        data = compare(state(run, key), state(base, key))
        pair[key] = data["l2"]
        if key == "updates-step001":
            pair["update_detail"] = initial_update_detail(data)
    a, b = [state(p, "state-001") for p in (run, base)]
    for i, key in enumerate(("optimizer", "ema")):
        pair[key] = compare(a[i], b[i])["l2"]
    x, y = [read(p, "loss-001") for p in (run, base)]
    require(x.keys() == y.keys(), "Loss terms differ")
    pair["first_loss_delta"] = max(abs(x[k] - y[k]) for k in x)
    pair["update_diagnostic_lt_1e_4"] = pair["updates-step001"] < 1e-4
    pair["passes"] = pair_passes(pair, TRAIN["matmul_hf32"])
    return pair


def inspect(run, base=None):
    ref = root("DPA4_DATA_ROOT") / "reference"
    result, steps, meta = [read(run, k) for k in ("result", "steps", "metadata")]
    require(result["status"] == "completed" and result["task"] == "training", "Incomplete run")
    require(len(steps) == result["optimizer_updates"] == 150, "Wrong number of updates")
    require([item["step"] for item in steps] == list(range(1, 151)), "Missing step")
    require([item["lr"] for item in steps] == read(ref, "lr-rank0")["values"][:150], "LR changed")
    require(all(r["grad_norm"] >= 0 and r["loss"] > 0 for r in steps), "Invalid norm or loss")
    require((meta["batch"], meta["warmup"], meta["steps"]) == (4864, 50, 100), "Wrong window")
    require(
        result["initial_parameter_sha256"]
        == meta["initial_parameter_sha256"]
        == TRAIN["initial_sha256"]
        != result["final_parameter_sha256"],
        "Model fingerprints",
    )
    require(read(run, "first-update-validation")["actual_update_l2"] > 0, "Empty update")
    require(
        meta["gradient_max_norm"] == TRAIN["max_norm"] and meta["ema"] == TRAIN["ema"],
        "Optimizer config",
    )
    hf = TRAIN["matmul_hf32"]
    probe = read(run, "hf32")
    require(
        probe["changed"] > 0
        and probe["flags"] == read(run, "hf32-final") == dict(matmul=hf, conv=False),
        "Matrix mode changed",
    )
    timing = read(run, "timing-controls")
    require(
        timing["warmup_updates"] == 50
        and timing["timed_updates"] == 100
        and timing["profiler_active_training_steps"]
        == BENCH["profile_steps"] + BENCH["clean_profile_steps"] + BENCH["runtime_profile_steps"]
        and timing["audit_final_training_step"] == 15,
        "Invalid profiler window",
    )
    require(
        not any(timing[k] for k in ["recording", "op_audit", "profiler_collecting"]),
        "Timing contaminated",
    )
    require(read(run, "cover")["flags"] == TRAIN["gems_flags"], "Unexpected operator selection")
    require(read(run, "branches")["branch"] == TRAIN["graph"], "Training graph changed")
    for name in ("vendor-sha256", "timing-dispatch/vendor-sha256"):
        require(read(run, name) == config("flaggems"), "Vendor hashes changed")
    counters = read(run, "w4")["counts"]
    require(counters["model_ema"] == 150, "Incomplete EMA updates")
    cpu = read(run, "trained-cpu-validation")
    require(
        cpu["sampled_frames"] == 24 and cpu["checkpoint_sha256"] == digest(run / "final-state.pt"),
        "Final checkpoint mismatch",
    )
    ini = read(run, "initial-output-validation")
    grad = gradient_report(run, ref)
    save(run / "reports/gradient.json", grad)
    scores = {
        "initial_energy": ini["energy"],
        "initial_force": ini["force"],
        "final_energy": cpu["errors"]["energy"]["rmse"],
        "final_force": cpu["errors"]["force"]["rmse"],
        "gradient_relative_l2": grad["relative_l2"],
        "outside": grad["outside"],
        "elements": grad["elements"],
        "clip_relative": read(run, "clipping-validation")["relative_error"],
        "max_loss": max(s["loss"] for s in steps),
        "start_loss": steps[0]["loss"],
        "end_loss": steps[-1]["loss"],
        "max_grad_norm": max(s["grad_norm"] for s in steps),
        "start_grad_norm": steps[0]["grad_norm"],
        "label_rmse": cpu["vs_labels"],
    }
    (audit,) = read(run, "reports/audit")
    require(audit["tag"] == run.name, "Coverage report points to another run")
    calls = coverage(audit["all"], counters)
    mfu = metrics(result["window_s"])
    require(math.isclose(mfu["step_ms"], result["step_ms"]), "Timer discrepancy")
    require(
        math.isclose(
            mfu["logical_reference_mfu_percent"], read(run, "mfu")["logical_reference_mfu_percent"]
        ),
        "MFU discrepancy",
    )
    pair = paired(run, base) if base is not None else None
    from evidence import fingerprint, verify_execution

    require(read(run, "execution-files") == fingerprint(), "Training code or configuration changed")
    require(base is None or base.resolve() != run.resolve(), "Choose an independent reference")
    if base is not None:
        cmp = read(base, "result")
        require(
            cmp["initial_parameter_sha256"] == TRAIN["initial_sha256"]
            and cmp["status"] == "completed"
            and cmp["optimizer_updates"] == 150
            and cmp["task"] == "training",
            "Control differs",
        )
        require(read(base, "hf32-final") == probe["flags"], "Control precision differs")
    proof = verify_execution(run, counters, read(run, "edge_hits"), calls)
    final = training_state(run, base)
    # The final comparison is diagnostic across independent training trajectories.
    if base is not None:
        require(
            all(final[key]["relative_l2"] < 0.01 for key in ("model", "ema")),
            "Divergent model or EMA compared to the control",
        )
    audit_names = read(run, "extra-gems")
    timed_names = read(run, "timing-dispatch/extra-gems")
    for track in (audit_names, timed_names):
        require(
            all(
                track["hits"].get(k, 0) > 0
                for k in (
                    "all",
                    "ne.Tensor",
                    "isfinite",
                    "arange",
                    "logical_and_",
                    "linalg_vector_norm",
                )
            ),
            "Missing extended operator execution",
        )
    calls["extra_kernels"] = dict(warmup_matches=audit_names["same"], active=timed_names["hits"])
    calls["scope"] = "Extended FlagGems including project Triton kernels"
    calls["by_operator"] = audit["all"]["operators"]
    calls["fully_covered_type_pct"] = 100 * calls["types_all"] / calls["types"]
    calls["type_pct"] = 100 * calls["types_any"] / calls["types"]
    passed = guard(scores) and (hf or strict(scores)) and calls["passes"]
    return dict(
        execution=proof,
        final_state=final,
        optimizer_updates=len(steps),
        precision="HF32" if hf else "FP32",
        training=mfu,
        coverage=calls,
        accuracy=scores,
        strict_cpu_pass=strict(scores),
        anomaly_guard_pass=guard(scores),
        comparison=pair,
        passes=passed and (pair is None or pair["passes"]),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    output = root("DPA4_OUTPUT_ROOT")
    paths = [output / s for s in sys.argv[1:]]
    summary = inspect(*paths)
    save(paths[0] / "reports/summary.json", summary)
    t = summary["training"]
    print(
        f"{summary['precision']} | {t['step_ms']:.3f} ms/step | MFU {t['logical_reference_mfu_percent']:.3f}%"
    )
    print("FlagGems (%)", summary["coverage"]["percent"])
    ledger = summary["coverage"]
    print(
        "Operator types with hits",
        ledger["types_any"],
        "/",
        ledger["types"],
        "fully covered",
        ledger["types_all"],
    )
    if summary["comparison"] is not None:
        print("Paired first update relative L2", summary["comparison"]["updates-step001"])
    print(
        "Strict CPU check",
        summary["strict_cpu_pass"],
        "Anomaly guard",
        summary["anomaly_guard_pass"],
    )
    print(paths[0] / "reports/summary.json")
    require(summary["passes"], "Training validation failed")
