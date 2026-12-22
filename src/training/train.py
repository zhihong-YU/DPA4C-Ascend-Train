"""Run the audited DPA4C single-device training benchmark."""

import argparse
import contextlib
import copy
import hashlib
import importlib
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch_npu
from index_select_layout import IndexSelectLayout
from optimizer_compat import OptimizerCompatibility
from precision_bridge import PrecisionBridge, move_model

from contract import TRAIN, BENCH, root, require
from math_mode import MATMUL_HF32

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tag", required=True)
a = p.parse_args()
require(__debug__, "Python optimization would disable bounds checking")
require(__import__("re").fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", a.tag), "Invalid run ID")
a.model = TRAIN["model"]
a.backend = "flaggems-" + ("hf32" if MATMUL_HF32 else "fp32") + "-compile"
a.device = "npu"
a.warmup = BENCH["warmup_steps"]
a.steps = BENCH["measured_steps"]
require((a.model, a.warmup, a.steps) == ("DPA4C", 50, 100), "Fixed training workload")
require(MATMUL_HF32 == TRAIN["matmul_hf32"], "Configuration and code disagree")
O = root("DPA4_OUTPUT_ROOT") / a.tag
O.mkdir(exist_ok=False)
__import__("os").chdir(O)


def write(n, d):
    (O / n).write_text(json.dumps(d, indent=2, default=str) + "\n")


from evidence import fingerprint

write("execution-files.json", fingerprint())


def digest(m):
    h = hashlib.sha256()
    for n, v in m.named_parameters():
        h.update(n.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cpu_state(v):
    if torch.is_tensor(v):
        return v.detach().cpu()
    if isinstance(v, dict):
        return {k: cpu_state(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(cpu_state(x) for x in v)
    return v


try:
    torch.manual_seed(TRAIN["seed"])
    np.random.seed(TRAIN["seed"])
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.npu.matmul.allow_hf32 = MATMUL_HF32
    torch.npu.conv.allow_hf32 = False
    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
    import hf_probe

    hf_probe.check(write, MATMUL_HF32)
    from contract import training_reference

    ref = training_reference(
        a.model,
        __import__("os").environ["DPA4_LOAD"],
        int(__import__("os").environ["DPA4_GLOBAL_BATCH"]),
    )
    cfg = json.loads((ref / "input.json").read_text())
    lrs = json.loads((ref / "lr-rank0.json").read_text())["values"]
    global_batch = int(__import__("os").environ["DPA4_GLOBAL_BATCH"])
    lo = 0
    hi = global_batch
    from deepmd.infer import DeepPot

    ckpt = root("DPA4_DATA_ROOT") / "init.pt"
    dp = DeepPot(str(ckpt), auto_batch_size=False)
    m = getattr(dp.deep_eval, "_dpmodel", None)
    if m is None:
        m = dp.deep_eval.dp.model["Default"]
    initial_tensors = {n: q.detach().cpu().clone() for n, q in m.named_parameters()}
    initial = digest(m)
    expected = json.loads((ref / "worker-rank0.json").read_text())["initial_parameter_sha256"]
    assert initial == expected, (initial, expected)
    for module in m.modules():
        if hasattr(module, "use_compile"):
            module.use_compile = False
        if hasattr(module, "use_amp"):
            module.use_amp = False
    if a.device == "npu":
        move_model(m)
        import cd_positions

        cd_positions.install()
    prefix = "deepmd.pt_expt"
    training = importlib.import_module(prefix + ".train.training")
    Wrapper = importlib.import_module(prefix + ".train.wrapper").ModelWrapper
    loss = training.get_loss(
        copy.deepcopy(cfg["loss"]),
        cfg["learning_rate"]["start_lr"],
        len(dp.get_type_map()),
        m,
    )
    wrapper = Wrapper(m, loss, model_params=cfg["model"])
    wrapper.train()
    from deepmd.pt.optimizer.hybrid_muon import (
        HybridMuonOptimizer,
        _GramNewtonSchulzOrthogonalizer,
    )

    # CANN adapter keeps the Gram recipe and compiles it through TorchAir.
    from npu_optimizer_full import clip_npu, install, suspend_modes

    optimizer_adaptation = install()
    write("optimizer-adaptation.json", optimizer_adaptation)
    from fp32_geometry import install

    geometry_mode, geometry_metadata = install(m)
    write("fp32-geometry.json", geometry_metadata)
    if __import__("os").environ.get("DPA4_JIT_OPTIMIZE") == "0":
        torch._C._set_graph_executor_optimize(False)
    if a.backend.endswith("-compile"):
        from npu_compile_scripted_fusion6 import install_lower

        compile_state = install_lower(m, O)
        write(
            "compile-request.json",
            dict(model_type=str(type(m)), boundary=compile_state["boundary"]),
        )
    from deepmd.pt_expt.train.ema import ModelEMA
    from deepmd.pt_expt.train.gradient import clip_grad_norm_

    # Native defaults match the normalized H100 optimizer; 1-rank ZeRO-1 has no partition communication.
    import w4

    w4.install_merged(HybridMuonOptimizer)
    optimizer = HybridMuonOptimizer(
        wrapper.parameters(),
        lr=lrs[0],
        weight_decay=cfg["optimizer"]["weight_decay"],
        named_parameters=tuple(wrapper.named_parameters()),
    )
    import w4

    w4.setup(m, loss, optimizer, O, "HMNGLASK")
    import dispatch2

    if "G" in w4.flags:
        clip_npu = w4.replay_clip(
            clip_npu, dispatch2.early_slots(wrapper) if set("RB").intersection(w4.flags) else None
        )
    if "S" in w4.flags:
        dispatch2.patch_scale(HybridMuonOptimizer, w4.counts)
    ema = ModelEMA(m, decay=cfg["training"].get("ema_decay", 0.999))
    dispatch2.model_ema(ema, m, w4.counts)
    frozen = torch.load(ref / "batch-input-rank0.pt", map_location="cpu", weights_only=False)[
        "batch"
    ]
    bridge = PrecisionBridge()
    device = torch.device(a.device)

    training.DEVICE = device
    from hostinput import Prefetch

    fresh = Prefetch(training, device, frozen, a.warmup, a.steps)

    def getdata():
        return fresh.get(i)

    ctx = contextlib.nullcontext()
    if a.backend.startswith("flaggems"):
        from muladd_adapter_fusion6 import enable_gems

        ctx = enable_gems(O)
    write(
        "metadata.json",
        dict(
            jit_optimize=__import__("os").environ.get("DPA4_JIT_OPTIMIZE", "default"),
            allocator_config=__import__("os").environ.get("PYTORCH_NPU_ALLOC_CONF", "default"),
            c4_training_impl=__import__("os").environ.get("DPA4_C4_TRAIN_IMPL", "ge"),
            task="training",
            load=__import__("os").environ["DPA4_LOAD"],
            model=a.model,
            backend=a.backend,
            steps=a.steps,
            warmup=a.warmup,
            batch=global_batch,
            global_batch=global_batch,
            atoms_per_frame=16,
            initial_parameter_sha256=initial,
            all_parameters_match=True,
            execution_mode="NPU graph replay of the TorchScript force core and its VJP. Live HybridMuon updates.",
            optimizer="HybridMuon native defaults; TorchAir GE compiled Gram + npugraph_ex square NS; half baddbmm accumulates FP32 and restores original output dtype; single-rank equivalent of ZeRO-1",
            ema=ema.decay,
            gradient_max_norm=5,
            precision=f"Matrix HF32={MATMUL_HF32}. FP32 parameters with CPU FP64 atomic energy offsets.",
            torch=torch.__version__,
            torch_npu=torch_npu.__version__,
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            pid=__import__("os").getpid(),
            started=time.time(),
        ),
    )
    from gems_execution_check import GemsExecutionAudit

    gems_execution = GemsExecutionAudit(O, a.backend)
    layout = IndexSelectLayout("axis0")
    from large_training_diagnostics import LargeTrainingDiagnostics

    diag = LargeTrainingDiagnostics(O, 5)
    rows = []
    op_rows = []

    def op_snapshot():
        from muladd_adapter_fusion6 import audit_snapshot

        return audit_snapshot()

    def op_end(step, phase, before):
        if step >= 15:
            return
        now = op_snapshot()
        delta = {k: now.get(k, 0) - before.get(k, 0) for k in set(now) | set(before)}
        op_rows.append(dict(step=step + 1, phase=phase, counts=delta))
        write("gems-phase-counts.json", op_rows)
        if step > 0 and phase == "forward_force_loss":
            assert delta.get("mul", 0) > 0 and delta.get("add", 0) > 0, delta

    stack = contextlib.ExitStack()
    stack.enter_context(ctx)
    with stack, bridge if a.device == "npu" else contextlib.nullcontext(), layout:
        for i in range(a.steps + a.warmup):
            if i == 15:
                diag.finish()
                diag.mode = "none"
                diag.prof = None
                stack.close()
                __import__("os").environ["DPA4_GEMS_RECORD"] = "0"
                __import__("os").environ["DPA4_OP_AUDIT"] = "0"
                __import__("logging").disable(__import__("logging").DEBUG)
                time_out = O / "timing-dispatch"
                time_out.mkdir()
                from muladd_adapter_fusion6 import enable_gems

                stack.enter_context(enable_gems(time_out))
                gems_execution.enabled = False
                diag.stage = lambda name: contextlib.nullcontext()
            import marks

            marks.begin(i)
            if i == 21:
                env = __import__("os").environ
                assert (
                    not gems_execution.enabled
                    and env["DPA4_GEMS_RECORD"] == env["DPA4_OP_AUDIT"] == "0"
                )
                (O / "clean").mkdir()
                diag = LargeTrainingDiagnostics(O / "clean", 21)
                assert diag.mode == "profile"
                write(
                    "clean-window.json",
                    dict(active_steps=[23, 24, 25], op_audit=False, recording=False),
                )
            if i == 25:
                assert not diag.collecting
                diag.finish()
                diag.mode = "none"
                diag.prof = None
                diag.stage = lambda name: contextlib.nullcontext()
            if i == 35:
                assert not diag.collecting and diag.mode == "none"
                (O / "runtime").mkdir()
                diag = LargeTrainingDiagnostics(O / "runtime", 35)
                assert diag.mode == "profile"
                write(
                    "runtime-window.json",
                    dict(active_steps=[37, 38, 39], op_audit=False, recording=False),
                )
            if i == 39:
                assert not diag.collecting
                diag.finish()
                diag.mode = "none"
                diag.prof = None
                diag.stage = lambda name: contextlib.nullcontext()
            if i == 48:
                marks.dump(O)
            diag.begin(i)
            layout.record = i == 0
            torch.npu.synchronize()
            if i == a.warmup:
                assert diag.mode == "none" and not diag.collecting and not gems_execution.enabled
                assert (
                    __import__("os").environ["DPA4_GEMS_RECORD"] == "0"
                    and __import__("os").environ["DPA4_OP_AUDIT"] == "0"
                )
                write(
                    "timing-controls.json",
                    dict(
                        warmup_updates=a.warmup,
                        timed_updates=a.steps,
                        profiler_active_training_steps=[7, 8, 9, 23, 24, 25, 37, 38, 39],
                        audit_final_training_step=15,
                        additional_warmup_after_audit=a.warmup - 15,
                        recording=False,
                        op_audit=False,
                        profiler_collecting=False,
                    ),
                )
                warmup_allocated_peak = torch.npu.max_memory_allocated()
                warmup_reserved_peak = torch.npu.max_memory_reserved()
                torch.npu.reset_peak_memory_stats()
                start = time.perf_counter()
                u0 = time.time()
            t = time.perf_counter()
            with diag.stage("zero_grad"), torch._C.DisableTorchFunction():
                optimizer.zero_grad(set_to_none=True)
            if marks.active:
                marks.mark("data")
            with diag.stage("data"):
                inp, lab = getdata()
            if marks.active:
                marks.mark("loaded")
            w4.begin(i, inp, lab)
            lr = lrs[i]
            for g in optimizer.param_groups:
                g["lr"] = lr
            import batch_ops as bo

            bo.FHITS.clear()
            hit_before = gems_execution.begin()
            before = op_snapshot() if i < 15 else None
            if marks.active:
                marks.mark("forward")
            with diag.stage("forward_force_loss"):
                pred, value, more = wrapper(**inp, cur_lr=lr, label=lab, task_key="Default")
            if marks.active:
                marks.mark("post")
            import replaycore

            if i <= replaycore.start:
                bo.finish_step(i)
            else:
                assert not bo.FHITS and replaycore.instance.F == i + 1 - replaycore.start
            import mega

            mega.finish(i, O)
            if i == 0:
                w4.check_loss(more, value)
            op_end(i, "forward_force_loss", before)
            gems_execution.end(i, hit_before)
            if i == 0:
                first = {k: v.detach().cpu().numpy() for k, v in pred.items() if torch.is_tensor(v)}
                np.savez_compressed(O / "predictions-initial.npz", **first)
                cpu = np.load(ref / "initial-reference.npz")
                checks = {
                    k: float(
                        np.sqrt(
                            np.mean(
                                ((first[k].reshape(cpu[k][lo:hi].shape) - cpu[k][lo:hi]) / scale)
                                ** 2
                            )
                        )
                    )
                    for k, scale in [("energy", 16), ("force", 1)]
                }
                write("initial-output-validation.json", checks)
                write(
                    "metrics-policy.json",
                    dict(criterion="full_step_mfu", accuracy="verified separately by validate.sh"),
                )
                assert all(__import__("math").isfinite(x) for x in checks.values())
            before = op_snapshot() if i < 15 else None
            if marks.active:
                marks.mark("backward")
            import rollcheck

            with (
                diag.stage("backward"),
                rollcheck.region() if 3 <= i < replaycore.start - 2 else contextlib.nullcontext(),
            ):
                value.backward()
            if marks.active:
                marks.mark("post_bw")
            op_end(i, "backward", before)
            # FP64 norm and mutation must share CPU storage; the device bridge alone
            # cannot make an in-place CPU mutation affect NPU gradients.
            with torch._C.DisableTorchFunction():
                if i == 0:
                    torch.save(
                        {
                            n: q.grad.detach().cpu()
                            for n, q in m.named_parameters()
                            if q.grad is not None
                        },
                        O / "gradient-preclip-step001.pt",
                    )
                if i == 0:
                    hgrad = torch.load(
                        ref / "gradients-step001-global.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    grad = {
                        n: q.grad.detach().cpu()
                        for n, q in m.named_parameters()
                        if q.grad is not None
                    }
                    assert grad.keys() == hgrad.keys(), (
                        "gradient_keyset_mismatch",
                        grad.keys() ^ hgrad.keys(),
                    )
                    rel = (
                        sum(
                            float(((grad[n].double() - hgrad[n].double()) ** 2).sum()) for n in grad
                        )
                        / sum(float((hgrad[n].double() ** 2).sum()) for n in hgrad)
                    ) ** 0.5
                    write(
                        "first-gradient-validation.json",
                        dict(
                            relative_l2_vs_cpu_strict=rel,
                            reference="matching global input; count-weighted strict CPU reference verified against frozen H100 small-load gradients",
                            elements=sum(v.numel() for v in grad.values()),
                        ),
                    )
                    assert __import__("math").isfinite(rel)
                    reference_norm = torch.sqrt(
                        sum(
                            (q.grad.detach().cpu().double() ** 2).sum()
                            for q in m.parameters()
                            if q.grad is not None
                        )
                    )
                with diag.stage("clip"), torch._C.DisableTorchFunction():
                    norm = clip_npu(wrapper.parameters(), 5.0)
                if i == 0:
                    write(
                        "clipping-validation.json",
                        dict(
                            cpu_fp64_norm=float(reference_norm),
                            npu_fp32_norm=float(norm.cpu()),
                            relative_error=float(abs(norm.cpu() - reference_norm) / reference_norm),
                        ),
                    )
                    assert __import__("math").isfinite(float(norm.cpu()))
            assert torch.isfinite(norm) and torch.isfinite(value), (i, norm, value)
            if i == 0:
                actual_norm = torch.sqrt(
                    sum(
                        (q.grad.detach().cpu().double() ** 2).sum()
                        for q in m.parameters()
                        if q.grad is not None
                    )
                ).item()
                write("clipped-norm.json", dict(value=actual_norm))
                assert __import__("math").isfinite(actual_norm)
            if marks.active:
                marks.mark("optimizer")
            with diag.stage("optimizer"), suspend_modes():
                if i == 32:
                    import cProfile
                    import pstats

                    opt_prof = cProfile.Profile()
                    opt_prof.enable()
                import direct

                direct.enabled = True
                try:
                    optimizer.step()
                finally:
                    direct.enabled = False
                if i == 32:
                    opt_prof.disable()
                    stats = pstats.Stats(opt_prof)
                    write(
                        "optimizer-host.json",
                        [
                            dict(
                                path=k[0].split("/")[-1],
                                line=k[1],
                                fn=k[2],
                                calls=v[1],
                                own=v[2],
                                total=v[3],
                            )
                            for k, v in stats.stats.items()
                        ],
                    )
            if i == 0:
                updates = {
                    n: q.detach().cpu() - initial_tensors[n] for n, q in m.named_parameters()
                }
                torch.save(updates, O / "updates-step001.pt")
                write(
                    "first-update-validation.json",
                    dict(
                        actual_update_l2=sum(
                            float(v.double().square().sum()) for v in updates.values()
                        )
                        ** 0.5,
                        scope="Matching H100 medium/large raw first-step updates unavailable; validate full initial gradient, clipping and optimizer primitives independently",
                    ),
                )
            if marks.active:
                marks.mark("ema")
            with diag.stage("ema"), torch._C.DisableTorchFunction():
                ema.update(m)
            if i == 0:
                torch.save(
                    cpu_state((optimizer.state_dict(), ema.state_dict())), O / "state-001.pt"
                )
            torch.npu.synchronize()
            if marks.active:
                marks.mark("end")
            dt = time.perf_counter() - t
            end = time.perf_counter()
            u1 = time.time()
            if i == replaycore.start:
                write("graph-build.json", dict(step=i + 1, wall=dt))
            assert i < 24 or dt < (90.0 if i == replaycore.start else 10.0), (
                "reject_slow_warm_candidate",
                i + 1,
                dt,
            )
            row = dict(
                step=i + 1,
                loss=float(value.detach().cpu()),
                grad_norm=float(norm.detach().item()),
                lr=lr,
                wall_s=dt,
            )
            rows.append(row)
            if i == 0 or (i + 1) % 10 == 0:
                print("TRAIN", i + 1, row, flush=True)
            if i == 0:
                torch.save(
                    {
                        n: q.grad.detach().cpu()
                        for n, q in m.named_parameters()
                        if q.grad is not None
                    },
                    O / "gradient-step001.pt",
                )
            del pred, value, more, inp, lab
            diag.end()
            if i in (0, 14, 49, 149):
                import paired_vjp

                import partition

                write("parts-hits.json", partition.COUNTS)
                import batch_ops as bo

                n = partition.COUNTS["groups"]
                write(
                    "branches.json",
                    dict(
                        branch=bo.BRANCH,
                        hits=bo.HITS,
                        forward=bo.TOTALS,
                        first=bo.FIRST,
                    ),
                )
                host_calls = min(i + 1, replaycore.start + 1)
                if i >= replaycore.start:
                    assert (
                        replaycore.instance.F == replaycore.instance.B == i + 1 - replaycore.start
                    )
                    assert host_calls + replaycore.instance.B - 1 == i + 1
                    if i >= 43:
                        assert replaycore.instance.checked
                        host_calls += 1
                assert n >= 3 and (not bo.enabled(6) or n > 3)
                assert (
                    partition.COUNTS["direct"] + __import__("edge_rules").counts["atom_sums"]
                    == (n - 1) * (host_calls)
                    and partition.COUNTS["other"] == 0
                ), partition.COUNTS
                from edge_rules import counts as gc_hits

                assert gc_hits["gate_du"] == gc_hits["gate_finish"] == host_calls, gc_hits
                assert all(bo.HITS[str(k)] == 0 for k in (5, 12, 13)), bo.HITS
                assert (
                    bo.HITS["14"] == 0 and gc_hits["sf_late"] == gc_hits["sf_adjoint"] == host_calls
                ), gc_hits
                for key in (4, 9, 10, 11):
                    if bo.enabled(key):
                        assert bo.HITS[str(key)] == host_calls, bo.HITS
                write("paired-hits.json", paired_vjp.COUNTS)
                assert paired_vjp.COUNTS == dict(fused=0, fallback=0, source=host_calls), (
                    paired_vjp.COUNTS
                )
        replaycore.finish(O)
        optimizer.zero_grad(set_to_none=True)
        inp, lab = getdata()
        pred, value, more = wrapper(
            **inp, cur_lr=lrs[min(len(rows), 150)], label=lab, task_key="Default"
        )
        values = {k: v.detach().cpu().numpy() for k, v in pred.items() if torch.is_tensor(v)}
        assert all(np.isfinite(x).all() for x in values.values())
        np.savez_compressed(O / "predictions-final.npz", **values)
        del pred, value, more
    final = digest(m)
    assert final != initial and all(torch.isfinite(q).all() for q in m.parameters())
    torch.save(
        dict(
            model=cpu_state(m.state_dict()),
            optimizer=cpu_state(optimizer.state_dict()),
            ema=cpu_state(ema.state_dict()),
            numerical_adaptation=dict(geometry=geometry_metadata, optimizer=optimizer_adaptation),
        ),
        O / "final-state.pt",
    )
    write("hf32-final.json", hf_probe.flags())
    write("steps.json", rows)
    write("map-dispatch.json", cd_positions.calls)
    import cd_grad

    write("grad-dispatch.json", cd_grad.hits)
    write("direct-count.json", dict(hits=direct.hits))
    import edge_rules

    write(
        "mf2-branch.json",
        dict(
            variant="Joint",
            features=("pipe", "bind", "direct", "host"),
            counts=dict(edge_rules.counts),
        ),
    )
    w4.finish()
    write(
        "result.json",
        dict(
            status="completed",
            task="training",
            load=__import__("os").environ["DPA4_LOAD"],
            model=a.model,
            backend=a.backend,
            step_ms=(end - start) / a.steps * 1000,
            window_s=end - start,
            window_start=u0,
            window_end=u1,
            loss_initial=rows[0]["loss"],
            loss_final=rows[-1]["loss"],
            initial_parameter_sha256=initial,
            final_parameter_sha256=final,
            optimizer_updates=len(rows),
            warmup_allocated_peak_bytes=warmup_allocated_peak,
            warmup_reserved_peak_bytes=warmup_reserved_peak,
            allocated_peak_bytes=torch.npu.max_memory_allocated(),
            reserved_peak_bytes=torch.npu.max_memory_reserved(),
            bridge_counts=dict(bridge.counts),
            qualification="50 warmup + 100 measured updates. Level1 profiling on steps 7-9, 23-25 and 37-39, operator audit through step 15.",
        ),
    )
    if a.backend.endswith("-compile"):
        assert compile_state["variants"], "compile_boundary_not_executed"
    if diag.mode != "none":
        diag.finish()
    if a.device == "npu" and diag.mode == "none":
        from contract import training_mfu

        write(
            "mfu.json",
            training_mfu(
                a.model,
                __import__("os").environ["DPA4_LOAD"],
                __import__("os").environ["DPA4_ZH_LOAD"],
                global_batch,
                a.steps,
                end - start,
                cards=1,
            ),
        )
    write(
        "layout.json",
        dict(
            variant=layout.variant,
            calls=dict(layout.calls),
            cases=list(layout.cases.values()),
        ),
    )
    from npu_optimizer_full import VALIDATIONS

    write("square-ns-validation.json", VALIDATIONS)
    assert VALIDATIONS and all(
        __import__("math").isfinite(x["relative_l2_vs_eager_compatibility"]) for x in VALIDATIONS
    )
    write("fp32-geometry-counts.json", dict(geometry_mode.counts))
    print("TRAIN_COMPLETED", a.tag, flush=True)
except BaseException:
    write(
        "failure.json",
        dict(
            traceback=traceback.format_exc(),
            completed_updates=len(rows) if "rows" in globals() else 0,
        ),
    )
    raise
