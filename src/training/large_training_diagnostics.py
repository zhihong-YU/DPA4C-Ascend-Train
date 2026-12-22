"""Diagnostic-only instrumentation. Profiling and stage-sync times are not benchmark results."""

from pathlib import Path
import contextlib
import json
import os
import time
import torch


class LargeTrainingDiagnostics:
    def __init__(self, out, warmup):
        self.out = Path(out)
        self.warmup = warmup
        self.mode = os.environ.get("DPA4_DIAGNOSTIC_MODE", "profile")
        assert self.mode in ["profile", "stages", "none"]
        self.i = -1
        self.prof = None
        self.collecting = False
        self.rows = []

    def begin(self, i):
        self.i = i
        if self.mode == "profile" and i == self.warmup:
            import torch_npu

            p = torch_npu.profiler
            self.prof = p.profile(
                activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                schedule=p.schedule(wait=0, warmup=1, active=3, repeat=1),
                record_shapes=False,
                with_stack=False,
                profile_memory=False,
                on_trace_ready=p.tensorboard_trace_handler(
                    str(self.out / "profile"), analyse_flag=True
                ),
                experimental_config=p._ExperimentalConfig(
                    profiler_level=p.ProfilerLevel.Level1,
                    export_type=[p.ExportType.Text, p.ExportType.Db],
                ),
            )
            self.prof.start()
            self.collecting = True

    @contextlib.contextmanager
    def stage(self, name):
        sync = (self.mode == "stages" and self.warmup <= self.i < self.warmup + 5) or (
            self.mode == "profile" and self.warmup + 4 <= self.i < self.warmup + 9
        )
        if sync:
            torch.npu.synchronize()
        t = time.perf_counter()
        with (
            torch.autograd.profiler.record_function("dpa_train::" + name)
            if self.collecting
            else contextlib.nullcontext()
        ):
            yield
        if sync:
            torch.npu.synchronize()
            self.rows.append(
                dict(step=self.i + 1, stage=name, wall_ms=(time.perf_counter() - t) * 1000)
            )

    def end(self):
        if self.collecting:
            self.prof.step()
            if self.i == self.warmup + 3:
                self.prof.stop()
                self.collecting = False

    def finish(self):
        if self.collecting:
            self.prof.stop()
            self.collecting = False
        out = dict(
            mode=self.mode,
            profile_warmup_model_updates=self.warmup,
            record_shapes=False,
            profiler_warmup_steps=1,
            profile_active_steps=3,
            rows=self.rows,
            qualification="Diagnostic only; profiler/export and explicit stage synchronizations perturb wall time. Use separate uninstrumented runs for performance/MFU.",
        )
        (self.out / "large-training-diagnostic.json").write_text(json.dumps(out, indent=2) + "\n")


def export_fx_graph(gm, out):
    import torch.fx

    def references(v):
        if isinstance(v, torch.fx.Node):
            return {"node": v.name}
        if isinstance(v, (tuple, list)):
            return [references(x) for x in v]
        if isinstance(v, dict):
            return {str(k): references(x) for k, x in v.items()}
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        return str(v)

    rows = []
    for n in gm.graph.nodes:
        val = n.meta.get("val", n.meta.get("tensor_meta"))
        meta = {}
        if hasattr(val, "shape"):
            meta = dict(shape=[str(x) for x in val.shape], dtype=str(val.dtype))
            try:
                meta["stride"] = [str(x) for x in val.stride()]
            except (AttributeError, TypeError):
                pass
        rows.append(
            dict(
                name=n.name,
                op=n.op,
                target=str(n.target),
                args=references(n.args),
                kwargs=references(n.kwargs),
                users=[x.name for x in n.users],
                **meta,
            )
        )
    (Path(out) / "force-fx-ledger.json").write_text(json.dumps(rows, indent=2) + "\n")
