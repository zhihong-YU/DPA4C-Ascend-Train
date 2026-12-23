"""Recompute summary statistics from public aggregates using only the standard library."""

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src/common"))
from contract import BENCH, TRAIN, metrics, require
from evidence import fingerprint
from policy import coverage, guard, pair_passes, strict

HF = TRAIN["matmul_hf32"]
MODE = "HF32" if HF else "FP32"
DEVICES = (4, 5, 6, 7) if HF else (0, 1)
PAIRS = (("B1", "A1"), ("B2", "A2"), ("A2", "A1"), ("B2", "B1"), ("B1", "C"))
STRINGS = {"version", "code_sha256", "candidate", "control", "operator", "sample", "experiment"}


def rows(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        require(header and len(set(header)) == len(header), f"Invalid header in {name}")
        for i, row in enumerate(reader, 2):
            require(None not in row and None not in row.values(), f"Ragged {name} line {i}")
            for k, s in row.items():
                if k in STRINGS:
                    continue
                if s == "":
                    row[k] = None
                else:
                    v = int(s) if s.isdigit() else float(s)
                    require(math.isfinite(v) and v >= 0, f"{name} line {i}, {k}")
                    row[k] = v
            yield row


def index(name, keys, target):
    found = {}
    for r in rows(name):
        k = tuple(r[x] for x in keys)
        require(k not in found, f"Duplicate {name} entry {k}")
        found[k] = r
    require(set(found) == target, f"Unexpected or missing {name} keys {set(found) ^ target}")
    return found


def close(x, y):
    require(math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-9), f"Mismatch between {x} and {y}")


def check_calls(keys, calls, trace):
    names = defaultdict(dict)
    for r in rows("operators"):
        k = (r["device"], r["version"])
        name = r["operator"]
        require(name and name not in names[k], f"Empty or repeated operator {k} {name}")
        names[k][name] = [r["calls"], r["hits"]]
    require(set(names) == {k for k in keys if k[1].startswith("B")}, "Operator sample mismatch")
    for k, r in calls.items():
        h, n = r["hits"], r["calls"]
        a, b = r["cap_hits"], r["cap_calls"]
        x, y = r["extra_hits"], r["extra_calls"]
        require(0 <= h <= n and 0 <= a <= b and 0 <= x <= y and 0 < b <= n, f"Invalid counts {k}")
        ratios = (100 * h / n, 100 * a / b, 100 * (h + x) / (n + y))
        for field, val in zip(("measured_pct", "capped_pct", "adjusted_pct"), ratios):
            close(r[field], val)
        require(min(ratios) >= BENCH["min_call_coverage_pct"], f"Low coverage {k}")
        require(0 < r["types_full"] <= r["types_hit"] <= r["types_total"], f"Type counts {k}")
        require(
            0 < r["kernel_hits"] <= r["kernel_count"]
            and 0 < r["matched_kernel_ms"] <= r["kernel_ms"],
            f"Kernel statistics {k}",
        )
        if k in names:
            # Counts from the prescribed three-step interval. Replay frequencies
            # and calibration are checked in the full on-device validation.
            z = coverage(
                dict(calls=n, fg=h, operators=names[k]),
                dict(clip_replay=146, score_replay=146, head_replay=145, head_eager=1),
            )
            require(
                z["counts_hits_then_total"]
                == dict(
                    measured=[h, n],
                    same_name_capped=[a, b],
                    replay_adjusted_estimate=[h + x, n + y],
                ),
                f"Operator counts for {k}",
            )
            require(
                (r["types_hit"], r["types_full"], r["types_total"])
                == (z["types_any"], z["types_all"], z["types"]),
                f"Invalid types {k}",
            )
            close(r["sensitivity_pct"], 100 * (h + x) / (n + y + max(27, trace[k]["added_tasks"])))
            require(
                r["sensitivity_pct"] >= BENCH["min_call_coverage_pct"], f"Replay sensitivity {k}"
            )


def check_samples(keys, trace):
    targets = {(d, s, "clean") for d, s in keys}
    targets.update((d, s, "runtime") for d, s in keys if s.startswith("B"))
    table = index("profile", ("device", "version", "sample"), targets)
    for k, r in table.items():
        d, s, source = k
        require(
            r["tasks"] > 0 and r["kernel_ms"] >= r["union_ms"] >= r["overlap_ms"],
            f"Invalid kernel intervals {k}",
        )
        require(abs(r["computing_ms"] - r["union_ms"]) < 0.1, f"Unexpected profile timeline {k}")
        require(
            abs(r["stage_ms"] - r["computing_ms"] - r["free_ms"]) < 0.1, f"Unexpected stage {k}"
        )
        require(
            r["matmul_only_ms"] + r["gate_only_ms"] + r["index_only_ms"]
            <= r["union_ms"] - r["overlap_ms"] + 1e-6,
            f"Exclusive time counted twice {k}",
        )
        if s[0] == "B":
            require(r["tasks"] == trace[d, s][source + "_tasks"], f"Recorded device launches {k}")
            require(
                r["matmul_gate_overlap_ms"] > 0 and r["matmul_table_overlap_ms"] > 0,
                f"Missing overlap {k}",
            )
            require(
                max(r["matmul_gate_overlap_ms"], r["matmul_table_overlap_ms"]) <= r["overlap_ms"],
                f"Profile overlap {k}",
            )
    history = list(rows("optimization"))
    require(
        {r["experiment"] for r in history}
        == {
            "port",
            "gate_rows",
            "angular_force",
            "matrix_batch",
            "replay",
            "unsafe_concat",
            "checked_concat",
            "operator_routes",
            "feature_views",
            "streamed",
            "index_tiles",
            "angular16",
            "narrow_copy",
            "two_copies",
        },
        "Incomplete optimization history",
    )
    for r in history:
        close(r["mfu_pct"], metrics(r["step_ms"] / 10)["logical_reference_mfu_percent"])
        if r["experiment"] == "unsafe_concat":
            require(
                not r["initial_state_pass"] and r["first_update_l2"] > 0.15,
                "Rejected run is mislabeled",
            )
        else:
            require(r["initial_state_pass"] and (HF or r["strict_pass"]), "Check history selection")
    return table


def check_matmul(timelines):
    """Validate the task counts, precision flags and exclusive-time decomposition."""
    groups = defaultdict(dict)
    for r in rows("matmul"):
        key = r["device"], r["version"], "runtime"
        require(key in timelines, f"Unexpected matrix record {key}")
        for field in ("m", "k", "n", "tasks", "duration_ns", "exclusive_ns", "hf32_eligible"):
            require(type(r[field]) is int, f"Non-integral matrix {field}")
        dims = r["m"], r["k"], r["n"]
        require(min(dims) > 0 and dims not in groups[key], f"Bad matrix dimensions {key} {dims}")
        require(
            r["tasks"] > 0 and r["hf32_eligible"] == int(HF) * r["tasks"],
            f"HF32 flag mismatch {key}",
        )
        require(
            0 <= r["exclusive_ns"] <= r["duration_ns"] and r["duration_ns"] > 0,
            f"Invalid matrix duration {key}",
        )
        groups[key][dims] = r
    require(set(groups) == {k for k in timelines if k[2] == "runtime"}, "Missing matrix samples")
    reference = None
    for key, values in groups.items():
        counts = {k: v["tasks"] for k, v in values.items()}
        require(len(counts) == 57 and sum(counts.values()) == 300, f"Matrix sample count {key}")
        if reference is not None:
            require(reference == counts, f"Matrix shape counts changed {key}")
        reference = counts
        close(
            sum(q["exclusive_ns"] for q in values.values()) / 3e6,
            timelines[key]["matmul_only_ms"],
        )
        require(
            sum(q["duration_ns"] for q in values.values()) / 3e6 <= timelines[key]["kernel_ms"],
            f"Invalid task time sum {key}",
        )


def check_updates(pairs):
    """Validate the layer-level first-step diagnostics against all paired updates."""
    work = index("updates", ("device", "pair"), {(d, j) for d in DEVICES for j in (1, 2)})
    for (d, i), r in work.items():
        full = pairs[d, f"B{i}", f"A{i}"]
        close(r["gradient_l2"], full["gradient-step001"])
        close(r["update_l2"], full["updates-step001"])
        close(r["layer_share"], full["largest_share"])
        require(
            r["rows"] == r["cols"] == 384 and 0 < r["layer_share"] <= r["fitting_share"] <= 1,
            f"Layer dimensions or contribution {d, i}",
        )
        require(
            r["layer_update_abs_max"] <= full["first_update_abs_max"] + 1e-12,
            f"Inconsistent update maximum {d, i}",
        )
        for stem in ("layer_gradient", "layer_update"):
            flips = r[stem + "_sign_flips"]
            changed = r[stem + "_changed"]
            require(
                type(flips) is int
                and type(changed) is int
                and 0 <= flips <= changed <= r["rows"] * r["cols"],
                f"Invalid count {d, i, stem}",
            )
            require(r[stem + "_l2"] > 0 and r[stem + "_abs_max"] > 0, f"Missing {stem} differences")


def check_replay_trials(pairs):
    """Validate the independent, same-gradient optimizer probes."""
    replay = index(
        "optimizer_replay",
        ("device", "version"),
        {(d, s + str(i)) for d in DEVICES for s in ("A", "B") for i in (1, 2)},
    )
    for (d, s), r in replay.items():
        for tag in ("injected", "update"):
            require(
                all(r[tag + suffix] == 0 for suffix in ("_l2", "_abs_max", "_changed")),
                f"Non-exact replay {d} {s} {tag}",
            )
        require(
            r["original_gradient_l2"] < 1e-4
            and r["original_gradient_changed"] <= 2188865
            and 0 < r["other_update_changed"] <= 2188865
            and r["other_update_l2"] > 0,
            f"Invalid diagnostic {d} {s}",
        )
        b = "B" + s[1]
        a = "A" + s[1]
        pair = pairs[d, b, a]
        close(r["other_update_abs_max"], pair["first_update_abs_max"])
        if s.startswith("B"):
            close(r["other_update_l2"], pair["updates-step001"])
            require(
                replay[d, a]["other_update_changed"] == r["other_update_changed"],
                f"Mismatch between paired changed counts {d} {s}",
            )
    return len(replay)


def check_sweep():
    """Reconcile development runs independently of the final benchmark."""
    data = list(rows("sweep"))
    require(len(data) == 1, "Expected one sweep summary")
    totals = data[0]
    require(all(type(v) is int for v in totals.values()), "Fractional sweep count")
    require(totals["pending"] == totals["waiting"] == 0, "Unfinished experiments")
    require(
        totals["completed"] + totals["failed"] + totals["not_launched"] == totals["jobs"]
        and 0 < totals["groups"] <= totals["jobs"],
        "Development run totals do not reconcile",
    )
    for k in ("base", "strict", "initial_fail", "no_pair", "low_coverage", "high_g", "high_update"):
        require(totals[k] <= totals["completed"], f"Out-of-range sweep count {k}")


def verify():
    def order(d):
        return ["C"] + (["A1", "B1", "B2", "A2"] if d % 2 == 0 else ["B1", "A1", "A2", "B2"])

    target = {(d, s) for d in DEVICES for s in order(d)}

    def table(name):
        return index(name, ("device", "version"), target)

    runs, acc, calls, trace = map(table, ("performance", "accuracy", "coverage", "verification"))
    pairs = index(
        "comparisons",
        ("device", "candidate", "control"),
        {(d, c, r) for d in DEVICES for c, r in PAIRS},
    )
    sha = hashlib.sha256(
        json.dumps(fingerprint(), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    for group in "ABC":
        hashes = {row["code_sha256"] for (d, s), row in trace.items() if s[0] == group}
        require(len(hashes) == 1, f"Different snapshots in {group}")
        if group == "B":
            from training_update import verify_training_update

            verify_training_update(hashes, sha)
    for d in DEVICES:
        last = -1
        for pos, s in enumerate(order(d), 1):
            k = d, s
            t, a, v = runs[k], acc[k], trace[k]
            start, end = v["window_start_offset_s"], v["window_end_offset_s"]
            require(t["position"] == pos and last < start < end, f"Execution order {k}")
            last = end
            total = (
                sum(
                    other["window_start_offset_s"] < end and other["window_end_offset_s"] > start
                    for other in trace.values()
                )
                - 1
            )
            require(total == v["concurrent_window_count"], f"Overlap mismatch {k}")
            require(abs(end - start - t["window_s"]) < 0.03, f"Window mismatch {k}")
            m = metrics(t["window_s"])
            close(t["step_ms"], m["step_ms"])
            close(t["mfu_pct"], m["logical_reference_mfu_percent"])
            close(t["tflops"], m["achieved_logical_tflops"])
            close(t["frames_per_s"], TRAIN["batch"] * 100 / t["window_s"])
            require(
                0 < t["step_median_ms"] <= t["step_p95_ms"]
                and 0 < t["allocated_gib"] <= t["reserved_gib"]
                and 0 < t["warmup_allocated_gib"] <= t["warmup_reserved_gib"],
                f"Timing or memory {k}",
            )
            require(
                type(a["outside"]) is int
                and a["outside"] <= 2188865
                and guard(a) == a["guard_pass"] == 1
                and strict(a) == a["strict_pass"]
                and (HF or strict(a)),
                f"CPU check {k}",
            )
            if s[0] == "B":
                require(
                    v["runtime_tasks"] == v["clean_tasks"] + v["added_tasks"] - v["removed_tasks"]
                    and min(v["runtime_tasks"], v["clean_tasks"]) > 0,
                    f"Device sample {k}",
                )
                require(
                    v["replay_relative_l2_max"] is not None and v["replay_abs_max"] is not None,
                    f"Missing replay check {k}",
                )
        for left, right in PAIRS:
            r = pairs[d, left, right]
            close(
                r["max_gradient_norm_ratio"],
                acc[d, left]["max_grad_norm"] / acc[d, right]["max_grad_norm"],
            )
            require(
                (r["updates-step001"] < 1e-4) == r["update_diagnostic_lt_1e_4"], "Update diagnostic"
            )
            require(
                r["largest_share"] <= 1 and pair_passes(r, HF) == r["passes"],
                f"Pair {d, left, right}",
            )
            if (left, right) in PAIRS[:2]:
                require(
                    r["passes"] and max(r["model_final_l2"], r["ema_final_l2"]) < 0.01,
                    f"Pair failed {d, left, right}",
                )
    check_calls(target, calls, trace)
    check_matmul(check_samples(target, trace))
    check_sweep()
    check_updates(pairs)
    check_replay_trials(pairs)
    return runs, acc, calls, trace, pairs


def median_result(runs, group, devices=DEVICES):
    times = [r["step_ms"] for (d, s), r in runs.items() if d in devices and s[0] == group]
    step = median(times)
    m = metrics(step * BENCH["measured_steps"] / 1000)
    return step, m["logical_reference_mfu_percent"], 1000 * TRAIN["batch"] / step


def main():
    runs, acc, calls, _, pairs = verify()
    print(f"{MODE} · {len(runs)} runs · {len(DEVICES) * 2} matched B/A pairs")
    ref = median_result(runs, "B")[0]
    for g in "CAB":
        step, mfu, rate = median_result(runs, g)
        print(
            f"{g}   {step:7.3f} ms    {mfu:6.3f}% MFU    {rate:7.1f} frames/s    B speedup {step / ref:.3f}x"
        )
    selected = [r for (_, s), r in acc.items() if s.startswith("B")]
    for check in ("strict_pass", "guard_pass"):
        print(f"{check}   {sum(r[check] for r in selected)}/{len(selected)}")
    for name in ("measured_pct", "capped_pct", "adjusted_pct", "sensitivity_pct"):
        print(f"{name} minimum   {min(r[name] for (_, s), r in calls.items() if s[0] == 'B'):.3f}%")
    vals = [r["updates-step001"] for (_, b, a), r in pairs.items() if (b, a) in PAIRS[:2]]
    print(f"First-update relative L2   {min(vals):.3%} to {max(vals):.3%}")
    print(f"First-step optimizer replay   {4 * len(DEVICES)} exact matches")
    print("Aggregate checks passed. Raw training artifacts are required for full validation.")


if __name__ == "__main__":
    main()
