"""Measure kernel overlap in a validated three-step Ascend profile.
This descriptive sample is collected during warmup and is not used to compute MFU.
"""

import csv
import re
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean

FIELDS = "stage_ms computing_ms free_ms preparing_ms tasks kernel_ms union_ms overlap_ms top_type_exclusive_ms matmul_only_ms gate_only_ms index_only_ms matmul_gate_overlap_ms matmul_table_overlap_ms".split()


def profile_window(root, source):
    folder = Path(root) / source / "profile"
    (path,) = folder.glob("*_ascend_pt")
    level = json.loads((path / "profiler_info.json").read_text())["config"]["experimental_config"][
        "_profiler_level"
    ]
    if level != "Level1":
        raise ValueError("Expected Level1")
    out = path / "ASCEND_PROFILER_OUTPUT"

    def rows(name):
        with (out / (name + ".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    steps = rows("step_trace_time")
    if len(steps) != 3:
        raise ValueError("Expected three steps")
    result = {
        s.lower() + "_ms": mean(float(q[s]) for q in steps) / 1000
        for s in ("Stage", "Computing", "Free", "Preparing")
    }
    table = rows("kernel_details")
    events = []
    for i, t in enumerate(table):
        start = int(Decimal(t["Start Time(us)"]) * 1000)
        end = start + int(Decimal(t["Duration(us)"]) * 1000)
        if end > start:
            kind = re.sub(r"(_[0-9]+)+$", "", t["Type"])
            events.extend([(start, 1, i, kind), (end, 0, i, kind)])
    if not events:
        raise ValueError("Missing kernels")
    active = {}
    totals = Counter()
    only = Counter()
    last = 0
    for point, add, idx, kind in sorted(events):
        span = point - last
        if span and active:
            totals["kernel"] += len(active) * span
            totals["union"] += span
            if len(active) == 1:
                only[next(iter(active.values()))] += span
            else:
                totals["overlap"] += span
                concurrent = set(active.values())
                if concurrent & {"MatMulV2", "MatMulV3"}:
                    if concurrent & {"gc_exact", "gp_exact_gate"}:
                        totals["matmul_gate_overlap"] += span
                    if concurrent & {
                        "dpa4c_weight_rows",
                        "dpa4c_weight_grad",
                        "dpa4c_source_rows",
                        "sf_dot",
                    }:
                        totals["matmul_table_overlap"] += span
        if add:
            active[idx] = kind
        else:
            del active[idx]
        last = point
    if active:
        raise ValueError("Unbalanced events")
    totals["top_type_exclusive"] = max(only.values(), default=0)
    totals["matmul_only"] = only["MatMulV2"] + only["MatMulV3"]
    totals["gate_only"] = only["gp_exact_gate"] + only["gc_exact"]
    totals["index_only"] = only["dpa4c_pick"] + only["dpa4c_reducepick"]
    result["tasks"] = len(table)
    result.update({f: totals[f[:-3]] / 3e6 for f in FIELDS[5:]})
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for mode in ("clean", "runtime"):
        print(mode, json.dumps(profile_window(args.root, mode), indent=2))
