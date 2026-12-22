"""Check the pinned code, input data and execution contract before training."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

from contract import BENCH, ROOT, TRAIN, config, digest, load, require, root, training_mfu


def tree_digest(directory):
    h = hashlib.sha256()
    files = sorted(directory.rglob("*.py"))
    for path in files:
        line = str(path.relative_to(directory)) + " " + digest(path) + "\n"
        h.update(line.encode())
    return dict(files=len(files), sha256=h.hexdigest())


def inspect():
    require(__debug__, "The kernels require Python assertions")
    require(sys.version_info[:2] == (3, 11), "Use the tested Python 3.11 runtime")
    require(
        (TRAIN["model"], TRAIN["batch"], TRAIN["atoms_per_frame"]) == ("DPA4C", 4864, 16),
        "Workload changed",
    )
    require((BENCH["warmup_steps"], BENCH["measured_steps"]) == (50, 100), "Timing changed")
    require(os.environ["DPA4_BRANCH"] == TRAIN["graph"], "Graph changed")
    data = root("DPA4_DATA_ROOT")
    dp = root("DPA4_DEEPMD_ROOT")
    fg = root("DPA4_FLAGGEMS_ROOT")
    for path, expected in [(data, config("inputs")), (fg, config("flaggems"))]:
        for name, sha in expected.items():
            require(digest(path / name) == sha, "Hash mismatch for " + str(path / name))
    for component, base in [("deepmd", dp), ("flag_gems", fg / "src")]:
        require(
            tree_digest(base / component) == config("runtime")[component],
            f"Expected the pinned {component} source snapshot",
        )
    ref = data / "reference"
    require(
        load(ref / "worker-rank0.json")["initial_parameter_sha256"] == TRAIN["initial_sha256"],
        "Initial parameters differ",
    )
    require(len(load(ref / "lr-rank0.json")["values"]) >= 151, "Incomplete learning-rate schedule")
    training_mfu("DPA4C", "large", None, TRAIN["batch"], 100, 1)
    for base in ["src", "scripts", "tests"]:
        for path in (ROOT / base).rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
    print("Source, input hashes and workload verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="store_true", help="Also check logical NPU 0")
    args = parser.parse_args()
    inspect()
    if args.device:
        import torch
        import torch_npu
        import triton

        require(
            torch.npu.is_available() and torch.npu.device_count() == 1,
            "Expose exactly one logical NPU to this worker",
        )
        torch.npu.set_device(0)
        print(
            torch.npu.get_device_name(0),
            torch.__version__,
            torch_npu.__version__,
            triton.__version__,
        )
