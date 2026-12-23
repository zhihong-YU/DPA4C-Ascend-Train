"""Compile a CPU-traced native force core on the frozen CANN TorchAir backend.

CPU tracing avoids NPU-specific first-backward nodes without Fake kernels.
Lifted parameter attributes are rebound to the live training Parameters; no
weight copy or cached prediction replaces a training step.
"""

import contextlib
import copy
import functools
import json
import time
import types
from pathlib import Path

import torch
from cann_dense_max import decompositions
from fp32_geometry import Float32Geometry
from torch.fx.experimental.proxy_tensor import make_fx
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten


def linear_index(shape, dim, index):
    dim = dim % len(shape)
    stride = 1
    for size in shape[dim + 1 :]:
        stride *= size
    linear = index.to(torch.int64) * stride
    stride = 1
    for axis in range(len(shape) - 1, -1, -1):
        if axis == dim:
            pass
        else:
            view = [1] * len(shape)
            view[axis] = -1
            linear = (
                linear + torch.arange(index.shape[axis], device=index.device).reshape(view) * stride
            )
        stride *= shape[axis]
    return linear.reshape(-1)


def gather_axis0(x, dim, index, **kw):
    return x.reshape(-1).index_select(0, linear_index(x.shape, dim, index)).reshape(index.shape)


def scatter_add_axis0(x, dim, index, source):
    assert index.shape == source.shape
    return (
        x.reshape(-1)
        .index_add(0, linear_index(x.shape, dim, index), source.reshape(-1))
        .reshape(x.shape)
    )


def index_put_linear(x, index, values, selection_shape, accumulate):
    source = values.expand(selection_shape).reshape(-1)
    base = x.reshape(-1)
    if not accumulate:
        source = source - base.index_select(0, index)
    return base.index_add(0, index, source).reshape(x.shape)


def index_put_linear_(x, index, values, selection_shape, accumulate):
    return x.copy_(index_put_linear(x, index, values, selection_shape, accumulate))


def index_add_axis0(x, dim, index, source):
    shape = [1] * x.ndim
    shape[dim] = -1
    ids = linear_index(x.shape, dim, index.view(shape).expand(source.shape))
    return x.reshape(-1).index_add(0, ids, source.reshape(-1)).reshape(x.shape)


def index_add_axis0_(x, dim, index, source):
    return x.copy_(index_add_axis0(x, dim, index, source))


def index_copy_scatter(x, dim, index, source):
    shape = [1] * x.ndim
    shape[dim] = -1
    expanded = index.view(shape).expand(source.shape)
    ids = linear_index(x.shape, dim, expanded)
    base = x.reshape(-1)
    old = base.index_select(0, ids)
    return base.index_add(0, ids, source.reshape(-1) - old).reshape(x.shape)


def index_copy_scatter_(x, dim, index, source):
    return x.copy_(index_copy_scatter(x, dim, index, source))


def native_index_add_axis0(x, dim, index, source):
    return (
        x.movedim(dim, 0)
        .contiguous()
        .index_add(0, index, source.movedim(dim, 0).contiguous())
        .movedim(0, dim)
        .contiguous()
    )


def native_index_add_axis0_(x, dim, index, source):
    return x.copy_(native_index_add_axis0(x, dim, index, source))


class TraceLayout(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if getattr(func, "__name__", "") == "index_select" and len(args) >= 3:
            x, d, idx = args[:3]
            if x.ndim == 2 and d in (1, -1) and x.dtype == torch.float32:
                return x.T.contiguous().index_select(0, idx).T.contiguous()
        return func(*args, **kw)


@contextlib.contextmanager
def suspend_modes():
    from torch.overrides import _get_current_function_mode_stack, _pop_mode_temporarily

    with contextlib.ExitStack() as stack:
        for _ in range(len(_get_current_function_mode_stack())):
            stack.enter_context(_pop_mode_temporarily())
        yield


def without_modes(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with suspend_modes():
            return fn(*args, **kwargs)

    return run


def install_lower(model, outdir, backend="npu"):
    from cann_segment_max import register_segment_max

    register_segment_max()
    name = (
        "core_compute"
        if hasattr(model, "core_compute")
        else (
            "forward_common_lower"
            if hasattr(model, "global_pt_float_precision")
            else "forward_common_lower_graph"
        )
    )
    with torch._C.DisableTorchFunction():
        cpu = copy.deepcopy(model).cpu()
    # The forward closure is deliberately unused; trace the model-owned force core.
    cpu_method = getattr(cpu, name)
    live_parameters = dict(model.named_parameters())
    live_buffers = dict(model.named_buffers())
    by_id = {id(v): live_parameters[n] for n, v in cpu.named_parameters()}
    by_id.update({id(v): live_buffers[n] for n, v in cpu.named_buffers()})
    cache = {}
    validation_cache = {}
    state = {"boundary": name, "backend": "torchscript_native_layout", "variants": []}

    @without_modes
    def forward(self, *args, **kwargs):
        flat, spec = tree_flatten((args, kwargs))
        flat = [
            (
                v.to(
                    device="npu:0",
                    dtype=torch.float32 if v.dtype == torch.float64 else v.dtype,
                )
                if torch.is_tensor(v)
                else v
            )
            for v in flat
        ]
        key = tuple(
            ((tuple(v.shape), str(v.dtype), v.requires_grad) if torch.is_tensor(v) else repr(v))
            for v in flat
        )
        indices = [i for i, v in enumerate(flat) if torch.is_tensor(v)]
        tensors = [flat[i] for i in indices]
        if key not in cache:
            t = time.perf_counter()
            with torch._C.DisableTorchFunction():
                sample = [
                    (
                        v.detach().cpu().requires_grad_(v.requires_grad)
                        if v.is_floating_point()
                        else v.detach().cpu()
                    )
                    for v in tensors
                ]

            def fn(*values):
                parts = list(flat)
                for idx, value in zip(indices, values):
                    parts[idx] = value
                aa, kk = tree_unflatten(parts, spec)
                return cpu_method(*aa, **kk)

            with Float32Geometry("cpu"), TraceLayout():
                gm = make_fx(
                    fn,
                    _allow_non_fake_inputs=True,
                    decomposition_table=decompositions(),
                )(*sample)
            with Float32Geometry("cpu"), TraceLayout():
                cpu_reference = fn(*sample)
            # Unique single-axis advanced assignment can use the GE IndexCopy lowering.
            for node in list(gm.graph.nodes):
                if node.op == "call_function" and node.target in (
                    torch.ops.aten.index_put.default,
                    torch.ops.aten.index_put_.default,
                ):
                    x, ind, val = node.args[:3]
                    axes = [i for i, v in enumerate(ind) if v is not None]
                    accumulate = len(node.args) > 3 and node.args[3]
                    if len(axes) != 1:
                        assert all(v is None or (v.op == "get_attr") for v in ind), (
                            "index_put_nonconstant_tuple",
                            ind,
                        )
                        shape = tuple(x.meta["val"].shape)
                        index_key = tuple(
                            (slice(None) if v is None else getattr(gm, v.target).detach().cpu())
                            for v in ind
                        )
                        positions = torch.arange(__import__("math").prod(shape)).reshape(shape)[
                            index_key
                        ]
                        if not accumulate:
                            assert positions.unique().numel() == positions.numel()
                        attr = "_dpa4_tuple_index_" + node.name
                        gm.register_buffer(attr, positions.reshape(-1).contiguous())
                        op = (
                            index_put_linear_
                            if node.target == torch.ops.aten.index_put_.default
                            else index_put_linear
                        )
                        with gm.graph.inserting_before(node):
                            index_node = gm.graph.get_attr(attr)
                            replacement = gm.graph.call_function(
                                op,
                                (
                                    x,
                                    index_node,
                                    val,
                                    tuple(positions.shape),
                                    accumulate,
                                ),
                            )
                        node.replace_all_uses_with(replacement)
                        gm.graph.erase_node(node)
                        continue
                    dim = axes[0]
                    idx = ind[dim]
                    # This rewrite is valid only for a one-dimensional, duplicate-free index.
                    if accumulate:
                        op = (
                            index_add_axis0_
                            if node.target == torch.ops.aten.index_put_.default
                            else index_add_axis0
                        )
                    else:
                        assert idx.op == "get_attr", ("index_put_dynamic_indices", idx)
                        iv = getattr(gm, idx.target)
                        assert iv.ndim == 1 and iv.unique().numel() == iv.numel()
                        op = (
                            index_copy_scatter_
                            if node.target == torch.ops.aten.index_put_.default
                            else index_copy_scatter
                        )
                    with gm.graph.inserting_before(node):
                        replacement = gm.graph.call_function(op, (x, dim, idx, val))
                    node.replace_all_uses_with(replacement)
                    gm.graph.erase_node(node)
            for node in list(gm.graph.nodes):
                if node.op == "call_function" and node.target in (
                    torch.ops.aten.index_copy.default,
                    torch.ops.aten.index_copy_.default,
                ):
                    x, dim, idx, val = node.args[:4]
                    op = (
                        index_copy_scatter_
                        if node.target == torch.ops.aten.index_copy_.default
                        else index_copy_scatter
                    )
                    with gm.graph.inserting_before(node):
                        replacement = gm.graph.call_function(op, (x, dim, idx, val))
                    node.replace_all_uses_with(replacement)
                    gm.graph.erase_node(node)
            fast_rewrites = {}
            for node in list(gm.graph.nodes):
                if node.op != "call_function":
                    continue
                op = None
                if node.target == torch.ops.aten.gather.default:
                    op = gather_axis0
                if node.target == torch.ops.aten.scatter_add.default:
                    op = scatter_add_axis0
                if op:
                    with gm.graph.inserting_before(node):
                        replacement = gm.graph.call_function(op, node.args, node.kwargs)
                    fast_rewrites[str(node.target)] = fast_rewrites.get(str(node.target), 0) + 1
                    node.replace_all_uses_with(replacement)
                    gm.graph.erase_node(node)
                elif node.target == torch.ops.aten.scatter_reduce.two:
                    assert (
                        node.args[1] == 0
                        and node.args[4] == "amax"
                        and node.kwargs.get("include_self", True)
                    )
                    index = node.args[2]
                    meta = index.meta.get("val")
                    assert (
                        meta is not None
                        and meta.ndim == 2
                        and (meta.stride(1) == 0 or meta.shape[1] == 1)
                    ), (
                        "segment_amax_requires_row_uniform_index",
                        index,
                        str(meta),
                        None if meta is None else meta.stride(),
                    )
                    fast_rewrites["segment_amax_converter"] = (
                        fast_rewrites.get("segment_amax_converter", 0) + 1
                    )
            # Let native reshape copy only when real NPU strides require it.
            for node in list(gm.graph.nodes):
                if node.op == "call_function" and node.target in (
                    torch.ops.aten.view.default,
                    torch.ops.aten._unsafe_view.default,
                ):
                    node.target = torch.ops.aten.reshape.default
                if (
                    node.op == "call_function"
                    and node.target
                    in (
                        torch.ops.aten.index_add.default,
                        torch.ops.aten.index_add_.default,
                    )
                    and node.args[1] != 0
                ):
                    assert node.kwargs.get("alpha", 1) == 1
                    op = (
                        native_index_add_axis0_
                        if node.target == torch.ops.aten.index_add_.default
                        else native_index_add_axis0
                    )
                    with gm.graph.inserting_before(node):
                        replacement = gm.graph.call_function(op, node.args[:4])
                    node.replace_all_uses_with(replacement)
                    gm.graph.erase_node(node)
            # Match the H100 force-training contract: restore all second derivatives.
            for node in list(gm.graph.nodes):
                if node.op == "call_function" and node.target == torch.ops.aten.detach.default:
                    node.replace_all_uses_with(node.args[0])
                    gm.graph.erase_node(node)

            def compare(value, reference):
                result = {}
                for field, rv in reference.items():
                    v = value.get(field)
                    if not isinstance(rv, torch.Tensor) or not rv.is_floating_point():
                        continue
                    x = v.detach().cpu().double()
                    y = rv.detach().cpu().double()
                    delta = x - y
                    result[field] = dict(
                        rmse=float(delta.square().mean().sqrt()),
                        max_abs=float(delta.abs().max()),
                        relative_l2=float(delta.norm() / y.norm().clamp(min=1.0e-30)),
                    )
                return result

            with torch.no_grad():
                cpu_fx = gm(*sample)
            checks = {"cpu_fx_vs_native": compare(cpu_fx, cpu_reference)}
            Path(outdir, "core-numerical-validation.json").write_text(json.dumps(checks, indent=2))
            assert all(
                all(__import__("math").isfinite(vv) for vv in v.values())
                for v in checks["cpu_fx_vs_native"].values()
            ), ("cpu_fx_validation_failed", checks)
            linked = 0
            unlinked_parameters = []
            with torch._C.DisableTorchFunction():
                for n, v in list(gm.named_parameters()) + list(gm.named_buffers()):
                    parent = gm
                    path = n.split(".")
                    for part in path[:-1]:
                        parent = getattr(parent, part)
                    if id(v) in by_id:
                        value = by_id[id(v)]
                        linked += int(isinstance(value, torch.nn.Parameter))
                    else:
                        if isinstance(v, torch.nn.Parameter):
                            unlinked_parameters.append(n)
                        value = v.to("npu:0")
                    setattr(parent, path[-1], value)
            assert not unlinked_parameters, (
                "unlinked_live_parameters",
                unlinked_parameters,
            )
            for node in gm.graph.nodes:
                if "device" in node.kwargs and node.kwargs["device"] is not None:
                    node.kwargs = {**node.kwargs, "device": torch.device("npu:0")}
            from register_fusions import lower_swiglu

            lower_swiglu(gm, outdir)
            from register_fusion6 import lower_fusion6

            lower_fusion6(gm, outdir)
            import paired_vjp

            paired_vjp.lower(gm, outdir)
            from large_training_diagnostics import export_fx_graph

            import mega

            mega.lower(gm, outdir, "SameFoldPipe")
            import pool_rules

            pool_rules.lower(gm, outdir, "TwinFuseJointWideRunsZipVYlm")
            pool_rules.inspect_indices(tensors, outdir)
            import group_rules

            group_rules.lower(gm, outdir, "GateThinLinkAllSumTile")
            import source_rules

            source_rules.lower(gm, outdir, "PackWideZip")
            import gp_rules

            gp_rules.lower(gm, outdir, "GatePoolFlatWide")
            import flat_gems

            flat_gems.activate()
            import rm_rules

            rm_rules.lower(gm, outdir, "TileFit")
            import layout_rules

            layout_rules.lower(gm, outdir, "JoinSymFlatStitchTailTwin")
            import early

            early.lower(gm)
            import frameids

            frameids.lower(gm)
            import cd_grad

            cd_grad.lower(gm, outdir)
            import fit384

            fit384.lower(gm)
            import xf2_rules

            xf2_rules.lower(gm, outdir, "FlatEq")
            import projected

            projected.lower(gm)
            import envelope

            envelope.lower(gm)
            import radwaves

            radwaves.lower(gm)
            import dualgrad

            dualgrad.lower(gm)
            import colmap

            colmap.lower(gm)
            import gategrad

            gategrad.lower(gm)
            import shellsum

            shellsum.lower(gm)
            import atom225

            atom225.lower(gm)
            import weightrows

            weightrows.lower(gm)
            import partition_fit

            partition_fit.lower(gm)
            import separate

            separate.lower(gm)
            import twinforce

            twinforce.lower(gm)
            import radial_jet
            radial_jet.lower(gm)
            export_fx_graph(gm, outdir)
            gm.graph.lint()
            gm.recompile()
            Path(outdir, "force-core.fx.py").write_text(gm.code)
            with torch.no_grad():
                npu_eager = gm(*tensors)
            with torch._C.DisableTorchFunction(), torch.no_grad():
                radial_jet.verify(*radial_jet.sample)
            radial_jet.sample = None
            radwaves.validate(*radwaves.sample)
            radwaves.sample = None
            checks["npu_eager_fx_vs_cpu_native"] = compare(npu_eager, cpu_reference)
            Path(outdir, "core-numerical-validation.json").write_text(json.dumps(checks, indent=2))
            assert all(
                __import__("math").isfinite(a)
                for v in checks["npu_eager_fx_vs_cpu_native"].values()
                for a in v.values()
            )

            # compile() must execute outside the TorchFunction precision modes.
            with torch._C.DisableTorchFunction():
                fields = tuple(k for k, v in cpu_reference.items() if isinstance(v, torch.Tensor))

                class TupleCore(torch.nn.Module):
                    def __init__(self, core):
                        super().__init__()
                        self.core = core

                    def forward(self, *values):
                        out = self.core(*values)
                        return tuple(out[k] for k in fields)

                tuple_core = TupleCore(gm)
                tuple_core.train(bool(model.training))
                with torch.set_grad_enabled(bool(model.training)):
                    traced = torch.jit.trace(
                        tuple_core, tuple(tensors), check_trace=False, strict=False
                    )
                live = dict(tuple_core.named_parameters())
                script_params = dict(traced.named_parameters())
                assert set(live) == set(script_params) and all(
                    live[n].data_ptr() == script_params[n].data_ptr() for n in live
                ), "script_parameter_storage_not_live"

                def opt(*values):
                    result = traced(*values)
                    out = {k: None for k in cpu_reference}
                    out.update(zip(fields, result))
                    return out

            cache[key] = opt
            validation_cache[key] = (checks, compare, cpu_reference)
            state["variants"].append(
                {
                    "shapes": [list(v.shape) for v in tensors],
                    "nodes": len(list(gm.graph.nodes)),
                    "linked_parameter_attributes": linked,
                    "trace_s": time.perf_counter() - t,
                    "fast_rewrites": fast_rewrites,
                }
            )
            Path(outdir, "compiled-lower.json").write_text(json.dumps(state, indent=2))
        checks, compare, cpu_reference = validation_cache[key]
        with torch._C.DisableTorchFunction(), torch.set_grad_enabled(bool(model.training)):
            import w4
            import replaycore
            import rollcheck
            import contextlib

            with (
                rollcheck.region()
                if 3 <= w4.step < replaycore.start - 2
                else contextlib.nullcontext()
            ):
                result = replaycore.execute(cache[key], tensors, live_parameters.values(), w4.step)
        if "compiled_vs_cpu_native" not in checks:
            checks["compiled_vs_cpu_native"] = compare(result, cpu_reference)
            Path(outdir, "core-numerical-validation.json").write_text(json.dumps(checks, indent=2))
            assert all(
                __import__("math").isfinite(a)
                for v in checks["compiled_vs_cpu_native"].values()
                for a in v.values()
            )
        return result

    setattr(model, name, types.MethodType(forward, model))
    return state
