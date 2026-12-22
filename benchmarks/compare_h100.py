"""Verify same-workload H100 windows and report MFU separately from throughput."""

import csv
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PEAK = {"FP32": 67.0, "TF32": 494.7}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def ratios(ascend_ms, h100_ms, ascend_peak, h100_peak, flops):
    """Step times include all ranks. FLOP count and peak describe a single device."""
    for item in (ascend_ms, h100_ms, ascend_peak, h100_peak, flops):
        require(math.isfinite(item) and item > 0, "Expected finite positive inputs")
    a_mfu = 100 * flops / 1e9 / ascend_ms / ascend_peak
    h_mfu = 100 * flops / 1e9 / h100_ms / h100_peak
    return {
        "ascend_mfu": a_mfu,
        "h100_mfu": h_mfu,
        "relative_mfu": 100 * a_mfu / h_mfu,
        "relative_speed": 100 * h100_ms / ascend_ms,
    }


def group_windows(records, keys, precision):
    """Reject missing cases, wrong precision, duplicated repeats and incomplete updates."""
    groups = {key: {} for key in keys}
    for row in records:
        key = (int(row["world_size"]), int(row["frames_per_rank"]))
        rep = int(row["replicate"])
        require(key in groups and row["precision"] == precision, f"Unexpected workload {key}")
        require(rep in (1, 2, 3) and rep not in groups[key], f"Invalid replicate {key}/{rep}")
        require(
            row["updates_per_rank"] == "150"
            and row["finite_checks"] == row["identical_final_parameters"] == "1",
            f"Ungraded training window {key}/{rep}",
        )
        ms = float(row["step_ms"])
        require(
            math.isfinite(ms) and ms > 0 and abs(ms - float(row["window_s"]) * 10) < 1e-6,
            f"Expected the wall time of 100 timed steps for {key}/{rep}",
        )
        require(
            0 < float(row["loss_end"]) < float(row["loss_start"]) < math.inf
            and 0 < float(row["peak_gradient_norm"]) < math.inf
            and 0 < float(row["allocated_gib"]) <= float(row["reserved_gib"]) <= 80,
            f"Inconsistent H100 metrics for {key}/{rep}",
        )
        groups[key][rep] = ms
    for key, group in groups.items():
        require(set(group) == {1, 2, 3}, f"Need three H100 observations for {key}")
    return groups


def measured_peaks(records, a_precision, h_precision):
    """Best of two synchronized windows at each square size, identical size grid."""
    values = {"Ascend": {}, "H100": {}}
    for row in records:
        target, mode = row["platform"], row["precision"]
        require(target in values, f"Unrecognized platform {target}")
        require(mode == (a_precision if target == "Ascend" else h_precision), "Wrong GEMM mode")
        n, rep = int(row["n"]), int(row["replicate"])
        require(
            n in (4096, 6144, 8192) and rep in (1, 2) and (n, rep) not in values[target],
            "Unexpected GEMM shape or replicate",
        )
        ms = float(row["step_ms"])
        error = float(row["relative_l2"])
        require(0 < ms < math.inf and 0 <= error < 1e-3, "Invalid GEMM observation")
        values[target][n, rep] = 2 * n**3 / ms / 1e9
    require(all(len(v) == 6 for v in values.values()), "Incomplete GEMM calibration")
    return tuple(max(values[p].values()) for p in ("Ascend", "H100"))


def compare():
    from scaling import analyze

    root = HERE.parent
    train = json.loads((root / "configs/train.json").read_text())
    benchmark = json.loads((root / "configs/benchmark.json").read_text())
    hf = train["matmul_hf32"]
    ascend, h100 = ("HF32", "TF32") if hf else ("FP32", "FP32")
    require((train["batch"], train["atoms_per_frame"]) == (4864, 16), "Changed reference shape")
    require((benchmark["warmup_steps"], benchmark["measured_steps"]) == (50, 100), "Changed timing")
    current = [r for r in read_csv("performance.csv") if r["version"] in ("B1", "B2")]
    require(len(current) == (8 if hf else 4), "Incomplete Ascend observations")
    base_ms = [float(r["step_ms"]) for r in current]
    flops = benchmark["logical_flops"]
    peak = benchmark["peak_tflops"]
    workload = {(1, 4864): (base_ms, flops)}
    for row in analyze():
        key = (int(row["world_size"]), int(row["frames_per_rank"]))
        require(key not in workload, f"Duplicate Ascend observation for {key}")
        workload[key] = ([row["step_ms"]], int(row["logical_flops_per_rank"]))
    windows = group_windows(read_csv("h100.csv"), workload, h100)
    a_ref, h_ref = measured_peaks(read_csv("gemm.csv"), ascend, h100)
    matched = group_windows(
        read_csv("h100_sync.csv"), {key for key in workload if key[0] == 2}, h100
    )
    result = []
    for (world, frames), (series, logical) in sorted(workload.items()):
        obs = windows[world, frames]
        a_ms, h_ms = median(series), median(obs.values())
        row = ratios(a_ms, h_ms, peak, PEAK[h100], logical)
        alt = ratios(a_ms, h_ms, a_ref, h_ref, logical)
        row.update(
            world=world,
            frames=frames,
            total_atoms=world * frames * 16,
            flops=logical,
            ascend=ascend,
            h100=h100,
            ascend_ms=a_ms,
            h100_ms=h_ms,
            ascend_observations=series,
            h100_observations=[obs[i] for i in (1, 2, 3)],
            ascend_fps=1000 * world * frames / a_ms,
            h100_fps=1000 * world * frames / h_ms,
            ascend_peak=peak,
            h100_peak=PEAK[h100],
            gemm_ascend_peak=a_ref,
            gemm_h100_peak=h_ref,
            gemm_ratios=alt,
        )
        if world == 2:
            observations = matched[world, frames]
            sync_ms = median(observations.values())
            row["sync_h100_ms"] = sync_ms
            row["sync_observations"] = [observations[i] for i in (1, 2, 3)]
            row["sync_ratios"] = ratios(a_ms, sync_ms, peak, PEAK[h100], logical)
        result.append(row)
    return result


def main():
    print("Cards  frames/card   atoms/step   Ascend MFU   H100 MFU   MFU ratio   speed ratio")
    rows = compare()
    for r in rows:
        print(
            f"{r['world']:5d} {r['frames']:12,d} {r['total_atoms']:12,d} "
            f"{r['ascend_mfu']:10.3f}% {r['h100_mfu']:9.3f}% "
            f"{r['relative_mfu']:10.2f}% {r['relative_speed']:12.2f}%"
        )
        if (r["world"], r["frames"]) == (1, 4864):
            alt = r["gemm_ratios"]["relative_mfu"]
    print(f"Standard case, measured GEMM denominators on both devices: {alt:.2f}%")
    for r in rows:
        if r["world"] == 2:
            print(
                f"Synchronous gradient averaging, {r['frames']:,} frames/card: "
                f"H100 {r['sync_h100_ms']:.3f} ms, MFU ratio {r['sync_ratios']['relative_mfu']:.2f}%"
            )


if __name__ == "__main__":
    main()
