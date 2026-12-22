"""Admission policy for this fixed training workload. No scientific convergence claim."""

import math
from contract import BENCH, config, finite, require


def coverage(data, events):
    by_name = data["operators"]
    caps = config("operator_caps")
    require(
        all(len(v) == 2 and 0 <= v[1] <= v[0] for v in by_name.values()),
        "Malformed operator counts",
    )
    calls, hits = [sum(v[i] for v in by_name.values()) for i in (0, 1)]
    require((calls, hits) == (data["calls"], data["fg"]) and calls > 0, "Operator ledger mismatch")
    capped, matched = [
        sum(min(v[i], caps.get(k, [0, 0])[i]) for k, v in by_name.items()) for i in (0, 1)
    ]
    require(matched <= capped, "Invalid capped count")
    require(capped > 0, "Operator names do not match the reference")
    require(events["clip_replay"] == events["score_replay"] == 146, "Replay count changed")
    require(events["head_replay"] == 145 and events["head_eager"] == 1, "Head replay count changed")
    replay = BENCH["replay_calls"]
    extra, identified = [sum(pair[i] for pair in replay.values()) for i in (0, 1)]
    require((extra, identified) == (798, 564), "Replay calibration changed")
    values = {
        "measured": [hits, calls],
        "same_name_capped": [matched, capped],
        "replay_adjusted_estimate": [hits + identified, calls + extra],
    }
    ratios = {k: 100 * h / n for k, (h, n) in values.items()}
    return {
        "counts_hits_then_total": values,
        "percent": ratios,
        "types_any": sum(v[1] > 0 for v in by_name.values()),
        "types_all": sum(v[0] == v[1] for v in by_name.values()),
        "types": len(by_name),
        "passes": min(ratios.values()) >= BENCH["min_call_coverage_pct"],
    }


def strict(scores):
    return (
        finite(scores)
        and max(scores["initial_energy"], scores["final_energy"]) < 1e-5
        and max(scores["initial_force"], scores["final_force"]) < 1e-4
        and scores["gradient_relative_l2"] < 1e-4
        and scores["outside"] == 0
        and scores["clip_relative"] < 1e-5
    )


def guard(scores):
    # Loose HF32 anomaly limits. The strict result is always reported separately.
    return (
        finite(scores)
        and max(scores["initial_energy"], scores["final_energy"]) < 2e-3
        and max(scores["initial_force"], scores["final_force"]) < 1e-3
        and scores["gradient_relative_l2"] < 1e-3
        and scores["clip_relative"] < 1e-5
        and scores["max_loss"] < 2 * scores["start_loss"]
        and scores["max_grad_norm"] < 2 * scores["start_grad_norm"]
        and scores["end_loss"] < scores["start_loss"]
    )


def compare_steps(current, reference):
    require(len(current) == len(reference) == 150, "Need 150 matched updates")
    require(finite(current) and finite(reference), "Nonfinite series")
    for a, b in zip(current, reference):
        require((a["step"], a["lr"]) == (b["step"], b["lr"]), "Different learning-rate schedules")
        require(b["loss"] > 0, "Invalid control")
    norm = math.sqrt(sum(row["loss"] ** 2 for row in reference))
    diff = math.sqrt(sum((a["loss"] - b["loss"]) ** 2 for a, b in zip(current, reference)))
    return {
        "loss_relative_l2": diff / norm,
        "max_loss_ratio": max(a["loss"] / b["loss"] for a, b in zip(current, reference)),
        "max_gradient_norm_ratio": max(row["grad_norm"] for row in current)
        / max(row["grad_norm"] for row in reference),
    }


def pair_passes(values, hf32):
    common = (
        finite(values)
        and values["loss_relative_l2"] < 0.01
        and values["max_loss_ratio"] < 1.05
        and values["max_gradient_norm_ratio"] < 2
        and values["optimizer"] < 1e-4
        and values["ema"] < 1e-4
        and values["gradient-step001"] < 1e-4
    )
    if hf32:
        return common and values["updates-step001"] < 0.15 and values["first_loss_delta"] < 1e-3
    return common and values["first_loss_delta"] < 1e-5
