"""Report matrix shapes and exclusive device time in a three-step training sample.

For each MatMulV2/V3, subtract the union of *all* other task intervals inside
it. The reference implementation here uses interval subtraction, independent
of the full timeline sweep in profile_window.py. No NPU installation needed.
"""

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from profile_window import profile_window


def shape(row):
    """Recover logical M,K,N from A and B storage dimensions and output M,N."""

    def dims(s):
        if not re.fullmatch(r'[\d\s,;"]+', s):
            raise ValueError("Unrecognized profiler shape")
        return tuple(map(int, re.findall(r"\d+", s)))

    a, b, c, d = dims(row["Input Shapes"])
    m, n = dims(row["Output Shapes"])
    if min(m, n, a, b, c, d) <= 0:
        raise ValueError("Expected nonempty matrices")
    k = (a * b) // m
    if sorted((m, k)) != sorted((a, b)) or sorted((k, n)) != sorted((c, d)):
        raise ValueError("Incompatible matrix dimensions")
    return m, k, n


def exclusive(start, stop, index, intervals):
    """Return time with no other task, given intervals sorted by start time."""
    available = 0
    pos = start
    for begin, end, other in intervals:
        if begin >= stop or pos >= stop:
            break
        if other == index or end <= pos:
            continue
        available += max(0, begin - pos)
        pos = max(end, pos)
    return available + max(0, stop - pos)


def summarize(rows):
    intervals = []
    for idx, row in enumerate(rows):
        begin = int(Decimal(row["Start Time(us)"]) * 1000)
        elapsed = int(Decimal(row["Duration(us)"]) * 1000)
        if elapsed > 0:
            intervals.append((begin, begin + elapsed, idx))
    intervals.sort()
    result = defaultdict(lambda: [0, 0, 0, 0])
    for start, stop, idx in intervals:
        row = rows[idx]
        if row["Type"] not in {"MatMulV2", "MatMulV3"}:
            continue
        mode = row["HF32 Eligible"]
        if mode not in ("YES", "NO"):
            raise ValueError("Missing HF32 flag")
        acc = result[shape(row)]
        acc[0] += 1
        acc[1] += stop - start
        acc[2] += exclusive(start, stop, idx, intervals)
        acc[3] += int(mode == "YES")
    return result


def process(root):
    sample = profile_window(root, "runtime")
    (folder,) = (root / "runtime/profile").glob("*_ascend_pt")
    path = folder / "ASCEND_PROFILER_OUTPUT/kernel_details.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        stats = summarize(list(csv.DictReader(source)))
    if not stats or not math.isclose(
        sum(row[2] for row in stats.values()) / 3e6,
        sample["matmul_only_ms"],
        abs_tol=1e-9,
    ):
        raise ValueError("Matrix exclusive time differs from the timeline sweep")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    figures = process(args.root)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["m", "k", "n", "tasks", "duration_ns", "exclusive_ns", "hf32_eligible"])
    for key, counts in sorted(figures.items(), key=lambda item: -item[1][2]):
        out.writerow([*key, *counts])
