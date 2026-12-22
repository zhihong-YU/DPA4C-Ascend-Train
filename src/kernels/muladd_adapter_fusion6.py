"""Install the pinned Ascend FlagGems routes and training-specific operators."""

import contextlib
import importlib
import json
import os
import sys
from pathlib import Path

INCLUDE = ["sigmoid", "tanh", "mul", "mul_", "add", "add_"]


@contextlib.contextmanager
def enable_gems(output):
    global _CURRENT_OUT
    _CURRENT_OUT = Path(output)
    vendor = Path(os.environ["DPA4_FLAGGEMS_ROOT"]).resolve(strict=True)
    from contract import TRAIN

    flags = TRAIN["gems_flags"]
    assert flags == "1oMzD6SWPtE" and not os.getenv("CV8_PROBE")
    new = general = opt = indexed = variant = True
    extended = final = False
    sys.path.insert(0, str(vendor / "src"))
    import flag_gems
    from flag_gems.runtime.backend import get_backend_state

    if get_backend_state().ops_module is None:
        importlib.import_module("_ascend.ops")
    assert flag_gems.vendor_name == "ascend"
    import dataclasses

    fn = importlib.import_module("flag_gems.ops.sigmoid").sigmoid_forward
    original_config = fn.config
    fn.config = dataclasses.replace(fn.config, max_tile_size=8192)
    (Path(output) / "sigmoid-codegen-policy.json").write_text(
        json.dumps(
            dict(
                original=dataclasses.asdict(original_config),
                selected=dataclasses.asdict(fn.config),
                qualification="Only sigmoid codegen tile size changes; pinned scalar math and vendor source unchanged.",
            ),
            indent=2,
        )
        + "\n"
    )
    from contract import config, digest, require

    expected = config("flaggems")
    manifest = {name: digest(vendor / name) for name in expected}
    require(manifest == expected, "FlagGems files changed during the run")
    (Path(output) / "vendor-sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    record = os.environ.get("DPA4_GEMS_RECORD", "0") == "1"
    scope = os.environ.get("DPA4_GEMS_SCOPE", "activation")
    assert scope in ["activation", "full"]
    included = (
        os.environ.get("DPA4_GEMS_INCLUDE", ",".join(INCLUDE)).split(",")
        if scope == "activation"
        else None
    )
    from top5_matrix_dispatch import COUNTS, MatrixLayoutDispatch

    if set(flags) & set("fgh"):
        importlib.import_module("_ascend.ops.cv8x")
    if set(flags) & set("ij"):
        importlib.import_module("_ascend.ops.cv8y")
    if set(flags) & set("klm"):
        importlib.import_module("_ascend.ops.cv8z")
    if "n" in flags:
        importlib.import_module("_ascend.ops.cv8n")
    if set(flags) & set("pqs"):
        importlib.import_module("_ascend.ops.cv8p")
    if "t" in flags:
        importlib.import_module("_ascend.ops.cv8t")
    if new:
        importlib.import_module("_ascend.ops.op9")
    if "X" in flags:
        importlib.import_module("_ascend.ops.op9b")
    if set("YL") & set(flags):
        importlib.import_module("_ascend.ops.op9c")
    if general:
        importlib.import_module("_ascend.ops.gn1")
    if opt:
        importlib.import_module("_ascend.ops.gn2")
    if opt:
        importlib.import_module("_ascend.ops.cv8").route = importlib.import_module(
            "_ascend.ops.gn2"
        ).dispatch
    if indexed:
        importlib.import_module("_ascend.ops.cv8").route = importlib.import_module(
            "_ascend.ops.gn2i"
        ).dispatch
    if extended:
        importlib.import_module("_ascend.ops.cv8").route = importlib.import_module(
            "_ascend.ops.gn2z"
        ).dispatch
    if "K" in flags:
        importlib.import_module("_ascend.ops.cv8").route = importlib.import_module(
            "_ascend.ops.gn2k"
        ).dispatch
    if variant:
        importlib.import_module("_ascend.ops.cv8").route = importlib.import_module(
            "_ascend.ops.gn3"
        ).dispatch
    if set(flags) & set("TO"):
        importlib.import_module("_ascend.ops.cv8").route = importlib.import_module(
            "_ascend.ops.gn3extra"
        ).dispatch
    if final:
        importlib.import_module("_ascend.ops.cv8").route = importlib.import_module(
            "_ascend.ops.gn4"
        ).dispatch
    if "l" in flags:
        importlib.import_module("_ascend.ops.cv8").route = importlib.import_module(
            "_ascend.ops.gn4t"
        ).dispatch
    if record:
        import xf2_plane

        xf2_plane.validate(Path(output), True)
    if "M" in flags:
        from guard_copy import register

        register(importlib.import_module("_ascend.ops.cv8"))
    if opt and record and not os.getenv("CV8_PROBE") and "A" in flags:
        import torch

        # Only record the initial sampled callsites before the warmup profiler window.
        cv = importlib.import_module("_ascend.ops.cv8")
        delegate = cv.route
        samples = []

        def profile_rows(g, k, x, *args, **kwargs):
            if (
                k == "index_add"
                and len(samples) < 5
                and x.device.type == "npu"
                and x.dtype == torch.float32
                and x.ndim > 1
                and args[0] == 0
                and args[2].is_contiguous()
                and x.numel() > x.shape[0]
                and 1 < x.numel() // x.shape[0] <= 1024
            ):
                import numpy as np

                ids = args[1].detach().cpu().numpy()
                if ids.size:
                    samples.append(
                        dict(
                            shape=list(x.shape),
                            n=int(ids.size),
                            decreases=int((ids[1:] < ids[:-1]).sum()),
                            runs=int((ids[1:] != ids[:-1]).sum()) + 1,
                            unique=int(np.unique(ids).size),
                        )
                    )
                    (Path(output) / "index-patterns.json").write_text(json.dumps(samples))
            if len(samples) >= 5:
                cv.route = delegate
            return delegate(g, k, x, *args, **kwargs)

        cv.route = profile_rows
    extra = (
        importlib.import_module("_ascend.ops.cv8").install(flags, record, Path(output))
        if flags and not os.getenv("CV8_PROBE")
        else contextlib.nullcontext()
    )
    import fast_ops
    import extra_gems

    with (
        extra_gems.install(Path(output)),
        fast_ops.install(
            "MoveGapWeaveLutFastSlabTallStepHopBlockPanelPointPlanesSweepAutoTinyDualSwapMapWindowMultiFlexAheadNineSoloIntTakeBitsMidPickZZBase",
            output,
            record,
        ),
        extra,
        MatrixLayoutDispatch(record=record),
        flag_gems.use_gems(
            include=included,
            record=record,
            once=False,
            path=str(Path(output) / "gems-hit.log"),
        ),
    ):
        reg = flag_gems.current_work_registrar
        info = dict(
            mode=(
                "explicit_muladd_activation_subset"
                if scope == "activation"
                else "vendor_default_full"
            ),
            vendor=flag_gems.vendor_name,
            module=flag_gems.__file__,
            included=included,
            registered_keys=list(reg.all_keys),
            registered_functions=list(reg.all_ops),
            vendor_excluded=list(getattr(reg, "vendor_unused_ops_list", [])),
            record=record,
            qualification=(
                "Explicit real Mul/Add and activation subset; see cover.json for supplemental dispatch"
                if scope == "activation"
                else "Vendor default allowed registrations, not a guarantee of full compute coverage"
            )
            + "; FP64 compatibility remains CPU. Registration alone is not execution evidence.",
        )
        (Path(output) / "gems-registration.json").write_text(json.dumps(info, indent=2) + "\n")
        assert {
            "mul.Tensor",
            "mul.Scalar",
            "mul_.Tensor",
            "mul_.Scalar",
            "add.Tensor",
            "add.Scalar",
            "add_.Tensor",
            "add_.Scalar",
        } <= set(reg.all_keys), reg.all_keys
        try:
            yield
        finally:
            (Path(output) / "matrix-layout-hits.json").write_text(
                json.dumps(dict(COUNTS), indent=2) + "\n"
            )
            fn.config = original_config
            modules = [
                importlib.import_module(flag_gems.FULL_CONFIG_BY_FUNC[n][0][1].__module__)
                for n in ["mul", "add"]
            ]
            counts = {n: dict(m.DPA4C_COUNTS) for n, m in zip(["mul", "add"], modules)}
            layouts = modules[0].DPA4C_LAYOUTS
            (Path(output) / "muladd-layout-audit.json").write_text(
                json.dumps(list(layouts.values()), indent=2) + "\n"
            )
            (Path(output) / "muladd-counts.json").write_text(json.dumps(counts, indent=2) + "\n")


def audit_snapshot():
    import flag_gems

    result = {}
    if "_ascend.ops.cv8" in sys.modules:
        result.update(sys.modules["_ascend.ops.cv8"].COUNTS)
    for name in ["mul", "add"]:
        module = importlib.import_module(flag_gems.FULL_CONFIG_BY_FUNC[name][0][1].__module__)
        result.update(dict(module.DPA4C_COUNTS))
    module = importlib.import_module(flag_gems.FULL_CONFIG_BY_FUNC["mul"][0][1].__module__)
    (_CURRENT_OUT / "muladd-layout-audit.json").write_text(
        json.dumps(list(module.DPA4C_LAYOUTS.values()), indent=2) + "\n"
    )
    return result
