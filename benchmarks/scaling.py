"""Recompute the post-optimization, constant-atoms-per-frame scaling study."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src/common"))


def analyze(folder=HERE):
    """Validate recorded aggregates and pair by local batch, never global batch."""
    from contract import require
    from policy import strict

    def config(name):
        return json.loads((folder.parent / "configs" / (name + ".json")).read_text())

    def records(name):
        with (folder / (name + ".csv")).open(encoding="utf-8") as src:
            return list(csv.DictReader(src))

    native = config("benchmark")
    high = config("train")["matmul_hf32"]
    reference = [
        float(v["step_ms"]) for v in records("performance") if v["version"].startswith("B")
    ]
    single = {4864: median(reference)}
    results = []
    seen = set()
    for raw in records("scaling"):
        r = {key: float(value) for key, value in raw.items()}
        require(all(math.isfinite(z) and z >= 0 for z in r.values()), "Invalid observation")
        n, world = int(raw["frames_per_rank"]), int(raw["world_size"])
        require(n >= 4864 and n % 256 == 0 and world in (1, 2), "Unexpected geometry")
        require((n, world) not in seen, "Duplicate experiment")
        seen.add((n, world))
        work = native["logical_flops"] + ((n - 4864) // 256) * 254122938112
        require(work == r["logical_flops_per_rank"], "Mismatch with shape-adjusted ledger")
        ms = r["step_ms"]
        require(ms > 0 and r["initial_loss"] > r["final_loss"] > 0, "Check training loss")
        mfu = work / 1e9 / ms / native["peak_tflops"] * 100
        require(abs(mfu - r["mfu_pct"]) < 0.00001, "Check per-device MFU")
        require(abs(1000 * world * n / ms - r["frames_per_s"]) < 0.002, "Check throughput")
        for prefix in ("", "warmup_"):
            a, b = [r[prefix + key + "_gib"] for key in ("allocated", "reserved")]
            require(0 < a <= b <= 64, "Inconsistent memory telemetry")
        require(1 <= r["loss_ratio"] < 2 and 1 <= r["norm_ratio"] < 2, "Unstable training")
        require(r["outside"] <= 2188865 and r["clip_relative"] < 1e-5, "Gradient check")
        require(max(r["initial_energy"], r["final_energy"]) < 2e-3, "Energy errors")
        require(max(r["initial_force"], r["final_force"]) < 1e-3, "Force errors")
        require(r["gradient_relative_l2"] < 1e-3 and (high or strict(r)), "Precision check")
        require(0 <= r["first_changed"] <= 2188865, "Sync count")
        require((r["first_changed"] > 0) == (world == 2), "Sync evidence")
        require(0 < r["cap_hits"] <= r["cap_calls"] <= r["calls"], "Call ledger")
        require(r["cap_hits"] <= r["hits"] <= r["calls"], "Call count")
        require(0 < r["types_full"] <= r["types_hit"] <= r["types"], "Type count")
        r["measured_pct"] = 100 * r["hits"] / r["calls"]
        r["capped_pct"] = 100 * r["cap_hits"] / r["cap_calls"]
        if world == 1:
            single[n] = ms
        results.append(r)
    require(any(w == 2 for _, w in seen) and len(single) >= 3, "Study incomplete")
    for r in results:
        n, w = int(r["frames_per_rank"]), int(r["world_size"])
        require(n in single, "Matched single-device reference missing")
        r["reference_ms"] = single[n]
        r["retained_pct"] = 100 * single[n] / r["step_ms"]
        r["speedup"] = w * r["retained_pct"] / 100
    return results


if __name__ == "__main__":
    print("NPU  atoms/device  ms/step   MFU/device   retained   speedup    calls")
    for row in analyze():
        print(
            f"{row['world_size']:3.0f}  {16 * row['frames_per_rank']:12.0f}  "
            f"{row['step_ms']:7.3f}   {row['mfu_pct']:7.3f}%    "
            f"{row['retained_pct']:6.2f}%    {row['speedup']:.3f}x    "
            f"{row['measured_pct']:.3f}%"
        )
    print("Scaling checks passed.")
