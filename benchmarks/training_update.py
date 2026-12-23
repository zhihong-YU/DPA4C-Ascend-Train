"""Verify the two source snapshots and recompute same-load training results."""

import csv
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_training_update(old_hashes, current_hash, path=HERE / "training_update.json"):
    from compare_h100 import compare
    from policy import guard, strict, pair_passes

    with path.open(encoding="utf-8") as stream:
        record = json.load(stream)
    require(
        {record["published_sha256"]} == old_hashes,
        "Historical training snapshot changed",
    )
    require(record["training_sha256"] == current_hash, "Current training snapshot changed")
    cfg = json.loads((HERE.parent / "configs/benchmark.json").read_text())
    training = json.loads((HERE.parent / "configs/train.json").read_text())
    hf = training["matmul_hf32"]
    require(record["mode"] == ("HF32" if hf else "FP32"), "Wrong branch")
    flops = cfg["logical_flops"]
    peak = cfg["peak_tflops"]
    require(
        (flops, cfg["measured_steps"], cfg["warmup_steps"]) == (4858283032336, 100, 50),
        "Work or measurement window changed",
    )
    with (HERE / "h100.csv").open(newline="") as stream:
        controls = [
            s
            for s in csv.DictReader(stream)
            if s["world_size"] == "1" and s["frames_per_rank"] == "4864"
        ]
    require(
        len(controls) == 3
        and all(
            s["precision"] == ("TF32" if hf else "FP32")
            and s["updates_per_rank"] == "150"
            and s["finite_checks"] == "1"
            for s in controls
        ),
        "Missing H100 controls",
    )
    ref_ms = median(float(s["step_ms"]) for s in controls)
    ref_mfu = flops / (1e7 * ref_ms * (494.7 if hf else 67.0))
    with (HERE / "performance.csv").open(newline="") as stream:
        prior_ms = median(
            float(r["step_ms"]) for r in csv.DictReader(stream) if r["version"] in ("B1", "B2")
        )
    original = compare()[0]
    require((original["world"], original["frames"]) == (1, 4864), "Wrong load")
    require(math.isclose(ref_mfu, original["h100_mfu"]), "Wrong reference MFU")
    require(
        math.isclose(100 * ref_ms / prior_ms, original["relative_speed"]),
        "Previous speed mismatch",
    )
    require(record["method"] in {"equal", "pairs"}, "Unknown radial plan")
    groups = 3647 if record["method"] == "equal" else 554497
    observations = record["observations"]
    require(
        sorted(r["device"] for r in observations) == [9, 13, 15],
        "Three independent cards required",
    )
    for item in observations:
        require(all(math.isfinite(x) for x in item.values()), "Nonfinite observation")
        require(item["groups"] == groups, "Wrong group count")
        require(item["pinned"] == item["offset"] == 151, "Incomplete input preparation")
        scores = dict(item, gradient_relative_l2=item["gradient_l2"])
        require(guard(scores) and item["guard_pass"] == 1, "Anomaly guard failed")
        require(
            int(strict(scores)) == item["strict_pass"] and (hf or strict(scores)),
            "Strict check failed",
        )
        pair = dict(
            loss_relative_l2=item["loss_l2"],
            max_loss_ratio=item["max_loss_ratio"],
            max_gradient_norm_ratio=item["gradient_peak_ratio"],
            optimizer=item["paired_opt"],
            ema=item["paired_ema"],
            first_loss_delta=item["loss_delta"],
        )
        pair["gradient-step001"] = item["paired_grad"]
        pair["updates-step001"] = item["paired_update"]
        require(pair_passes(pair, hf), "Comparison against same-mode training failed")
        require(
            0 < item["types_all"] <= item["types_any"] <= item["types"],
            "Inconsistent operator types",
        )
        require(
            item["adjusted_hits"] - item["hits"] == 564
            and item["adjusted_calls"] - item["calls"] == 798,
            "Replay correction differs",
        )
        for key, prefix in (
            ("measured", ""),
            ("capped", "capped_"),
            ("adjusted", "adjusted_"),
        ):
            numer, denom = item[prefix + "hits"], item[prefix + "calls"]
            require(
                0 < numer <= denom and math.isclose(100 * numer / denom, item[key], rel_tol=1e-7),
                "Coverage count mismatch",
            )
        require(
            item["step_ms"] > 0 and 0 < item["median_ms"] <= item["p95_ms"],
            "Invalid time",
        )
        require(item["outside"] >= 0 and item["outside"] <= 2188865, "Gradient counts")
        require(hf or item["outside"] == 0, "FP32 gradient tolerance")
        require(0 <= item["gradient_l2"] < (1e-3 if hf else 1e-4), "Gradient discrepancy")
        require(item["loss_l2"] < 0.01 and item["max_loss_ratio"] < 1.05, "Unstable loss")
        require(
            all(0 <= item[key] < 0.01 for key in ("model_l2", "ema_l2")),
            "Parameter drift",
        )
        for key in ("measured", "capped", "adjusted", "sensitivity"):
            require(
                cfg["min_call_coverage_pct"] <= item[key] <= 100,
                "Coverage outside range",
            )
        require(
            math.isclose(item["mfu"], flops / (1e7 * peak * item["step_ms"]), rel_tol=1e-7),
            "Inconsistent MFU",
        )
        require(
            math.isclose(item["relative_mfu"], item["mfu"] * 100 / ref_mfu, rel_tol=1e-7),
            "Inconsistent relative MFU",
        )
    step = median(s["step_ms"] for s in observations)
    return {
        "step_ms": step,
        "previous_ms": prior_ms,
        "h100_ms": ref_ms,
        "previous_mfu": original["ascend_mfu"],
        "gemm_relative_mfu": original["gemm_ratios"]["relative_mfu"] * prior_ms / step,
        "ascend_peak_tflops": peak,
        "h100_peak_tflops": original["h100_peak"],
        "frames_per_second": 4864000 / step,
        "mfu": flops / (1e7 * peak * step),
        "h100_mfu": ref_mfu,
        "relative_mfu": 100 * flops / (1e7 * peak * step * ref_mfu),
        "previous_relative_mfu": 100 * flops / (1e7 * peak * prior_ms * ref_mfu),
        "throughput_vs_h100": 100 * ref_ms / step,
        "speedup": prior_ms / step,
    }


if __name__ == "__main__":
    import verify
    import hashlib

    verify.verify()
    live = hashlib.sha256(
        json.dumps(verify.fingerprint(), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with (HERE / "verification.csv").open(newline="") as stream:
        historical = {
            r["code_sha256"] for r in csv.DictReader(stream) if r["version"] in ("B1", "B2")
        }
    print(json.dumps(verify_training_update(historical, live), indent=2, allow_nan=False))
