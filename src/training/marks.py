"""Record only warmup CPU intervals. No synchronization or tensor copies."""

from time import perf_counter_ns
import json
import os

active = False
rows = []


def begin(i):
    global active
    active = 30 <= i < 48
    if active:
        rows.append({"step": i + 1})


def mark(k):
    if active:
        rows[-1][k] = perf_counter_ns()


def dump(out):
    (out / "host-stamps.json").write_text(json.dumps(rows))
