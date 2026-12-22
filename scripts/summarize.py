"""Summarize already validated training reports, without importing torch."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/common"))
from contract import TRAIN, BENCH, finite, load, metrics, require


def report(source):
    path = Path(source)
    if path.is_dir():
        path = path / "reports/summary.json"
    path = path.resolve(strict=True)
    summary = load(path)
    require(finite(summary) and summary["passes"] is True, f"Invalid report {path}")
    expected = "HF32" if TRAIN["matmul_hf32"] else "FP32"
    require(summary["precision"] == expected, "Select reports from the checked-out branch")
    require(
        summary["optimizer_updates"] == 150 and summary["anomaly_guard_pass"], "Incomplete training"
    )
    require(TRAIN["matmul_hf32"] or summary["strict_cpu_pass"], "Strict CPU checks failed")
    current = summary["training"]
    for key, value in metrics(current["window_s"]).items():
        if isinstance(value, (int, float)):
            require(math.isclose(value, current[key], rel_tol=1e-10), f"Incompatible {key}")
    percentages = summary["coverage"]["percent"]
    require(
        set(percentages) == {"measured", "same_name_capped", "replay_adjusted_estimate"},
        "Missing coverage",
    )
    coverage = {
        **percentages,
        "runtime_sensitivity": summary["coverage"]["runtime_sensitivity"]["percent"],
    }
    require(
        all(BENCH["min_call_coverage_pct"] <= v <= 100 for v in coverage.values()), "Coverage gate"
    )
    return path, summary, coverage


def aggregate(sources, paired=False):
    data = [report(path) for path in sources]
    require(data and len({path for path, *_ in data}) == len(data), "Need distinct run paths")
    require(
        not paired or all(s.get("comparison") and s["comparison"]["passes"] for _, s, _ in data),
        "All runs need a successful paired check",
    )
    times = [s["training"]["window_s"] for _, s, _ in data]
    summary = metrics(statistics.median(times))
    return dict(
        precision=data[0][1]["precision"],
        runs=len(data),
        paired_runs=sum(s["comparison"] is not None for _, s, _ in data),
        strict_cpu_count=sum(s["strict_cpu_pass"] for _, s, _ in data),
        median_step_ms=summary["step_ms"],
        median_time_mfu_pct=summary["logical_reference_mfu_percent"],
        range_step_ms=[metrics(x)["step_ms"] for x in (min(times), max(times))],
        peak_tflops=BENCH["peak_tflops"],
        minimum_coverage_pct={k: min(c[k] for _, _, c in data) for k in data[0][2]},
        worst_accuracy={
            key: max(s["accuracy"][key] for _, s, _ in data)
            for key in (
                "initial_energy",
                "final_energy",
                "initial_force",
                "final_force",
                "gradient_relative_l2",
                "outside",
                "clip_relative",
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Run folder or reports/summary.json")
    parser.add_argument("--paired", action="store_true", help="Require a passed pair per candidate")
    args = parser.parse_args()
    print(json.dumps(aggregate(args.runs, args.paired), indent=2, allow_nan=False))
