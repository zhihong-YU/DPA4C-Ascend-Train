"""Shared, CPU-only checks for the fixed DPA4C training experiment."""

import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for b in iter(lambda: src.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(tree):
    if isinstance(tree, (tuple, list)):
        return all(map(finite, tree))
    if isinstance(tree, dict):
        return all(map(finite, tree.values()))
    return not isinstance(tree, float) or math.isfinite(tree)


def root(variable):
    value = os.environ.get(variable)
    require(value and Path(value).is_absolute(), f"Please set {variable} to an absolute path")
    return Path(value).resolve(strict=True)


def config(name):
    return load(ROOT / "configs" / (name + ".json"))


TRAIN = config("train")
BENCH = config("benchmark")


def metrics(seconds, steps=None):
    steps = BENCH["measured_steps"] if steps is None else steps
    require(steps == 100 and math.isfinite(seconds) and seconds > 0, "Invalid timing window")
    peak, flops = BENCH["peak_tflops"], BENCH["logical_flops"]
    rate = flops * steps / seconds / 1e12
    return {
        "logical_reference_mfu_percent": 100 * rate / peak,
        "logical_model_flops_per_step": flops,
        "achieved_logical_tflops": rate,
        "denominator_tflops_per_phyid": peak,
        "cards": 1,
        "steps": steps,
        "window_s": seconds,
        "step_ms": seconds * 1000 / steps,
        "timing_scope": "Full training step with optimizer, clipping, EMA and sync. Logical FLOPs exclude optimizer, clipping and EMA.",
    }


def training_reference(model, load_name, batch):
    require((model, load_name, batch) == ("DPA4C", "large", TRAIN["batch"]), "Unsupported workload")
    return root("DPA4_DATA_ROOT") / "reference"


def training_mfu(model, load_name, _alias, batch, steps, seconds, cards=1):
    require(cards == 1, "One device required")
    path = training_reference(model, load_name, batch) / "logical-flops-native-cpu.json"
    flops = load(path)
    require(flops["batch"] == batch and not flops["summary"]["unknown"], "Missing FLOP evidence")
    require(flops["summary"]["flops"] == BENCH["logical_flops"], "FLOP numerator changed")
    return dict(metrics(seconds, steps), flops_source_sha256=digest(path))
