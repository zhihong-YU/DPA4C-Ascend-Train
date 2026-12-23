"""Independent checks on optimizer work, live replay and sampled NPU execution."""

import csv
import math
import re
from collections import Counter
from contract import BENCH, ROOT, digest, finite, load, require, save


def fingerprint():
    return {
        str(p.relative_to(ROOT)): digest(p)
        for path in ("scripts", "src", "configs")
        for p in sorted((ROOT / path).rglob("*"))
        if p.is_file() and p.suffix in (".py", ".sh", ".json")
    }


# Four model outputs, the active input derivative and all trainable parameters.
REPLAY_ELEMENTS = dict(
    zip(
        [
            "energy",
            "energy_redu",
            "energy_derv_r",
            "energy_derv_c_redu",
            *[f"derivative_{i}" for i in range(24)],
        ],
        [
            77824,
            4864,
            233472,
            43776,
            3326982,
            15232,
            16,
            11008,
            44032,
            1376,
            352256,
            528384,
            256,
            64,
            128,
            16,
            25600,
            12800,
            176128,
            517376,
            207744,
            384,
            147456,
            384,
            147456,
            384,
            384,
            1,
        ],
    )
)
assert len(REPLAY_ELEMENTS) == 28


def verify_core(info):
    require(finite(info), "Nonfinite graph reference")
    require(info["forward"] == info["backward"] == 122, "Missing model or reverse graph")
    require(info["inputs"] == 7 and info["output_seeds"] == [2, 3], "Graph signature changed")
    require(info["parameters"] == 23 and info["active_grads"] == 24, "Missing active parameter")
    require(info["copies"] == {"inputs": 847, "seeds": 242}, "Graph did not receive new inputs")
    require(
        info["bounds"] > 0 and info["forward_guards"] and info["backward_guards"], "No index guards"
    )
    rows = info["live_vs_eager"]
    require(info["eager_reference_step"] == 44 and len(rows) == 28, "Missing live comparison")
    require(
        {q["name"]: q["elements"] for q in rows} == REPLAY_ELEMENTS,
        "Output or derivative slots changed",
    )
    require(
        all(
            q["elements"] > 0
            and 0 <= q["relative_l2"]
            and 0 <= q["abs_max"]
            and (q["relative_l2"] < 1e-5 or q["abs_max"] < 1e-8)
            for q in rows
        ),
        "Graph mismatch",
    )
    return {
        "updates": info["backward"],
        "copies": info["copies"],
        "reference_step": 44,
        "verified_elements": sum(q["elements"] for q in rows),
        "relative_l2_max": max(q["relative_l2"] for q in rows),
        "abs_max": max(q["abs_max"] for q in rows),
    }


def histogram(run, prefix):
    (root,) = (run / prefix / "profile").glob("*_ascend_pt")
    config = load(root / "profiler_info.json")["config"]
    require(config["experimental_config"]["_profiler_level"] == "Level1", "Invalid profile level")
    require(
        {"ProfilerActivity.CPU", "ProfilerActivity.NPU"}
        <= set(config["common_config"]["activities"]),
        "Need CPU + NPU activities",
    )
    folder = root / "ASCEND_PROFILER_OUTPUT"
    for name in (
        "kernel_details.csv",
        "trace_view.json",
        "ascend_pytorch_profiler.db",
        "step_trace_time.csv",
    ):
        require((folder / name).stat().st_size > 0, "Incomplete profile " + name)
    with (folder / "step_trace_time.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        require(
            len(rows) == 3 and all(0 < float(r["Computing"]) <= float(r["Stage"]) for r in rows),
            "Invalid sample",
        )
    with (folder / "kernel_details.csv").open(encoding="utf-8-sig") as f:
        observed = Counter(re.sub(r"(_[0-9]+)+$", "", r["Type"]) for r in csv.DictReader(f))
    require(observed, "No kernels")
    return observed


def verify_execution(run, counts, edge, calls):
    require(finite(counts) and finite(edge), "Invalid execution counts")
    require(counts["pinned_geometry"] == 151, "Coordinate staging was skipped")
    require(
        load(run / "fp32-geometry-counts.json")["offset_in_background"] == 151,
        "Missing preparation of live atomic offsets",
    )
    require(
        edge["fresh_edges"] == 150 and counts["uniform_geometry"] == 151, "Edge creation changed"
    )
    require(
        counts["prefetch"] == 148
        and counts["prefetch_verified"] == 1
        and counts["prefetch_normalized"] == 151,
        "Input preparation changed",
    )
    require(
        counts["cpu_loss_short"] == 151
        and all(counts[f"cpu_loss_check_{k}"] < 1e-10 for k in (0, 26, 48)),
        "Loss or gradient mismatch",
    )
    require(
        counts["grouped_gram_calls"] == 150
        and counts["grouped_gram_inputs"] == 1350
        and counts["grouped_gram_verified"] == 10072880,
        "Gram execution changed",
    )
    require(
        counts["square_group"] == 146 and counts["square_group_elements"] == 1180928,
        "Square update changed",
    )
    data = {
        "gram_verified": counts["grouped_gram_verified"],
        "square_verified": counts["square_group_elements"],
        "fresh_edges": edge["fresh_edges"],
    }
    for key, n in {
        "fit_join_checked": 42_102_784,
        "span_verified": 316_063_290,
        "weight_rows_elements": 431_398_666,
        "weight_grad_elements": 285_011_458,
    }.items():
        require(edge[key] == n, "Missing validation of " + key)
        data[key] = n
    require(edge["fit_join"] == 30, "Expected feature adjoint")
    for key, expected in {
        "jet_parallel_reverse": 30, "dot_verified": 146387208, "dot_grad_verified": 292774416,
        "force_dot": 32, "force_dot_grad": 30, "jet_weight_frequency": 30, "jet_forward": 32, "jet_checked": 32, "jet_reverse": 30,
        "jet_pairs": 554497, "jet_directed": 1108994,
        "jet_expanded": 292774416, "jet_jvp_reference": 1024,
        "jet_directed_check": 4096, "weight_rows": 32, "weight_grad": 30,
        "sf_adjoint": 30, "sf_project": 32,
    }.items():
        require(edge[key] == expected, "Invalid paired radial work " + key)
        data[key] = edge[key]
    require(edge["jet_async"] == edge["jet_join"] and edge["jet_join"] > 0, "Jet stream")
    data["jet_async"] = edge["jet_async"]
    data["jet_checks"] = {k:v for k,v in edge.items() if k.startswith("jet_error_")}
    require(len(data["jet_checks"]) == 10 and finite(data["jet_checks"]), "Incomplete jet check")
    require("jet_reverse_radius" in load(run / "core-replay.json")["forward_guards"], "Radius guard")
    if BENCH.get("runtime_profile_steps"):
        data["core"] = verify_core(load(run / "core-replay.json"))
        require(
            load(run / "runtime-window.json")
            == dict(active_steps=[37, 38, 39], op_audit=False, recording=False),
            "Graph profile window",
        )
        left = histogram(run, "clean")
        right = histogram(run, "runtime")
        # Independent device evidence. A replayed operation is never counted again as a host API hit.
        for key in (
            "dpa4c_shell_force",
            "dpa4c_weight_rows",
            "dpa4c_weight_grad",
            "dpa4c_jet_gate",
            "dpa4c_jet_dual_basis",
            "dpa4c_jet_dot",
            "dpa4c_jet_vjp",
            "dpa4c_jet_pairs",
            "dpa4c_jet_expand",
            "dpa4c_jet_contract",
            "dpa4c_jet_curvature",
            "gp_strip",
            "dpa4c_pick",
            "dpa4c_reducepick",
            "dpa4c_fit_value",
            "dpa4c_fit_grad",
            "sf_adjoint",
            "sf_dot",
            "MatMulV2",
            "MatMulV3",
            "dpa4c_edge_remainder",
            "dpa4c_xyz_len",
        ):
            require(left[key] > 0 and right[key] > 0, "Missing execution of " + key)
        save(run / "reports" / "device-tasks.json", dict(clean=left, runtime=right))
        added = sum((right - left).values())
        data["sampled_tasks"] = {
            "clean": sum(left.values()),
            "runtime": sum(right.values()),
            "added": dict(right - left),
            "removed": dict(left - right),
        }
        # Extra copies or changed launches are charged as misses in a sensitivity estimate.
        h, n = calls["counts_hits_then_total"]["replay_adjusted_estimate"]
        allowance = max(3 * (7 + 2), added)
        conservative = 100 * h / (n + allowance)
        calls["runtime_sensitivity"] = dict(added_misses=allowance, percent=conservative)
        require(
            math.isfinite(conservative) and conservative >= BENCH["min_call_coverage_pct"],
            "Graph-adjusted coverage",
        )
    return data
