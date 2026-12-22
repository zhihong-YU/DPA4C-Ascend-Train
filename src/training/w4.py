"""DPA4C training experiments. All adaptations consume fresh inputs each step."""

import dispatch2
import torch
import numpy as np
import copy
import collections
import json
import inspect
import textwrap
import importlib

counts = collections.Counter()
flags = ""
offset = None


def begin(i, inp, lab):
    global step
    step = i
    if i == 18 and "K" in flags:
        torch.npu.synchronize()
        torch.npu.empty_cache()
        counts["warm_trim"] += 1
    if i == 0:

        def spec(d):
            return {
                k: [str(v.dtype), str(v.device), list(v.shape)]
                for k, v in d.items()
                if torch.is_tensor(v)
            }

        (out / "inputs.json").write_text(json.dumps([spec(inp), spec(lab)]))


def restore(x, b):
    global offset
    full = x + b
    offset = (full, x, b)
    return full


def batch(frozen):
    # Rebuild container structure and allocate fresh arrays. Avoid deepcopy/pickling.
    if isinstance(frozen, np.ndarray) and not frozen.dtype.hasobject:
        return frozen.copy(order="K")
    if type(frozen) == dict:
        return {k: batch(v) for k, v in frozen.items()}
    if type(frozen) == list:
        return [batch(v) for v in frozen]
    if type(frozen) == tuple:
        return tuple(batch(v) for v in frozen)
    return copy.deepcopy(frozen)


def setup(m, loss, opt, O, v):
    global flags, out
    flags = v
    out = O
    if "D" in v:
        ns = m.call_common_ragged.__func__.__globals__
        orig = ns["build_ragged_neighbor_graph"]

        def graph(*a, **kw):
            counts["graph_" + str(a[0])] += 1
            return orig(*a, **kw)

        ns["build_ragged_neighbor_graph"] = graph
    if set(v) & set("EFH"):
        assert loss.loss_func == "mae" and loss.f_use_norm and loss.has_e and loss.has_f
        assert (
            not any(
                [
                    loss.has_v,
                    loss.has_pf,
                    loss.has_ae,
                    loss.has_gf,
                    loss.has_h,
                    loss.enable_atom_ener_coeff,
                ]
            )
            and loss.relative_f is None
        )
        orig = type(loss).call

        def call(self, learning_rate, natoms, model_dict, label_dict, mae=False):
            global offset
            orig_args = (self, learning_rate, natoms, model_dict, label_dict, mae)
            if mae or "n_node" not in model_dict:
                return orig(*orig_args)
            pred = dict(model_dict)
            lab = dict(label_dict)
            if "E" in flags:
                full, x, b = offset
                offset = None
                assert full is pred["energy"] and x.numel() == lab["energy"].numel()
                with torch._C.DisableTorchFunction():
                    target = lab["energy"].cpu().double().reshape_as(x)
                    adjusted = target - b
                    bad = (x - adjusted).sign() != (full - target).sign()
                    pred["energy"] = torch.where(bad, full, x)
                    lab["energy"] = torch.where(bad, target, adjusted)
                    counts["residual"] += 1
            if "H" not in flags and "F" not in flags:
                return orig(self, learning_rate, natoms, pred, lab, mae)
            with torch._C.DisableTorchFunction():
                # Host FP64 reference preserves the standard force/energy expression.
                import marks

                if marks.active:
                    marks.mark("loss_in")
                src = {k: pred[k].cpu() for k in ("energy", "n_node", "mask")}
                if "H" in flags:
                    src["force"] = pred["force"].cpu()
                    counts["host"] += 1
                    if marks.active:
                        marks.mark("copied")
                    import shortloss

                    answer = shortloss.run(orig, self, learning_rate, natoms, src, lab)
                    if marks.active:
                        marks.mark("loss_out")
                    return answer
                counts["force"] += 1
                mask = src["mask"].double().reshape(-1)
                lengths = src["n_node"].long()
                n = torch.segment_reduce(mask, "sum", lengths=lengths)
                inv = torch.where(n > 0, 1 / n.clamp_min(1), torch.zeros_like(n))
                err = (src["energy"] - lab["energy"]).abs().reshape(n.numel(), -1)
                e = (err.mean(1) * inv).mean()
                f = force_term(pred["force"], lab["force"], pred["mask"])
                ratio = learning_rate / self.starter_learning_rate
                pe = lab["find_energy"] * (
                    self.limit_pref_e + (self.start_pref_e - self.limit_pref_e) * ratio
                )
                pf = lab["find_force"] * (
                    self.limit_pref_f + (self.start_pref_f - self.limit_pref_f) * ratio
                )
                value = pe * e + pf * f
                more = {
                    "mae_e": self.display_if_exist(e, lab["find_energy"]),
                    "mae_f": self.display_if_exist(f, lab["find_force"]),
                    "rmse": value.sqrt(),
                }
                self.l2_l = value
                self.l2_more = more
                return value, more

        type(loss).call = call


def force_term(force, target, mask):
    # Experimental FP32 reduction. Compare direction against strict FP64 at small residuals.
    f = force.reshape(-1, 3)
    y = target.reshape_as(f).to(device=f.device, dtype=f.dtype)
    w = mask.reshape(-1).to(device=f.device, dtype=f.dtype)
    residual = y - f
    norm = torch.linalg.vector_norm(residual, dim=1)
    return ((norm * w).sum() / w.sum().clamp_min(1)).cpu().double()


def check_loss(more, value):
    with torch._C.DisableTorchFunction():
        (out / "loss-001.json").write_text(
            json.dumps(
                {
                    k: float(v.detach().cpu())
                    for k, v in dict(more, total=value).items()
                    if torch.is_tensor(v)
                }
            )
        )


def finish():
    (out / "w4.json").write_text(json.dumps(dict(flags=flags, counts=counts)))


def install_merged(cls):
    import deepmd.pt.optimizer.hybrid_muon as mod

    fn = inspect.unwrap(cls.step)
    src = textwrap.dedent(inspect.getsource(fn))
    src = src[src.index("def step(") :]
    a = src.index(
        "            for (rows, cols, _, _), bucket_entries in buckets.items():",
        src.index("if magma_muon:"),
    )
    b = src.index("        # === Step 3.6.", a)
    src = src[:a] + "            magma_scales_map = merged(self,buckets)\n" + src[b:]
    import score_graph
    import opt_head
    import w4

    cut = src.index("        # === Step 1. Adam update")
    end = src.index("        # === Step 3.4.")
    assert "muon_updates = _compute_muon_nesterov_updates(" in src[cut:end]
    src = (
        src[:cut]
        + """        if _worker.step>=4:
            active_entries,muon_updates,muon_grads,muon_momentum_buffers=head.run(self,group_idx,group,route)
        else:
"""
        + textwrap.indent(src[cut:end], "    ")
        + src[end:]
    )
    import batch_square

    src = batch_square.replace(src)
    ns = dict(
        fn.__globals__,
        merged=score_graph.replay,
        head=opt_head,
        _worker=w4,
        batch_square=batch_square,
    )
    exec(
        compile(
            src,
            "<merged-magma>",
            "exec",
            flags=__import__("__future__").annotations.compiler_flag,
        ),
        ns,
    )
    cls.step = torch.no_grad()(ns["step"])


def merged(self, buckets):
    import deepmd.pt.optimizer.hybrid_muon as h

    # Each bucket keeps its native norm and reduction shape. Batch the scalar chain only.
    result = {}
    grouped = collections.defaultdict(list)
    for (r, c, device, dtype), entries in buckets.items():
        grouped[device].append((r, c, entries))
    for device, group in grouped.items():
        records = []
        dots = []
        dens = []
        for r, c, entries in group:

            def collect(i):
                a = [item[i].reshape(item[0]["batch_size"], r * c).float() for item in entries]
                return a[0] if len(a) == 1 else torch.cat(a)

            grad, mom = collect(2), collect(3)
            dots.append((mom * grad).sum(1))
            if "N" in flags:
                norms = torch.cat((mom, grad), 0).norm(dim=1)
                n = mom.size(0)
                dens.append(norms[:n] * norms[n:])
                counts["paired_norm"] += 1
            else:
                dens.append(mom.norm(dim=1) * grad.norm(dim=1))
            for e, *_ in entries:
                param = e["param"]
                bs = e["batch_size"]
                st = self.state[param]
                old = st.get("magma_score")
                if old is None or old.shape != (bs,) or old.device != device:
                    old = torch.full((bs,), 0.5, dtype=torch.float32, device=device)
                records.append((param, bs, old.float(), len(entries) == 1))
        cos = (torch.cat(dots) / torch.cat(dens).clamp(min=h.MAGMA_EPS)).clamp(-1.0, 1.0)
        sig = torch.sigmoid(cos / h.MAGMA_TAU)
        raw = ((sig - h.MAGMA_SIGMOID_MIN) / (h.MAGMA_SIGMOID_MAX - h.MAGMA_SIGMOID_MIN)).clamp(
            0.0, 1.0
        )
        if "A" in flags:
            dispatch2.scores(self, records, raw, h, result, counts)
            counts["merged"] += 1
            continue
        off = 0
        decay = h.MAGMA_EMA_DECAY
        for param, bs, old, single in records:
            x = raw[off : off + bs]
            score = (
                decay * old + (1 - decay) * x
                if single
                else old.mul_(decay).add_(x, alpha=1 - decay)
            )
            self.state[param]["magma_score"] = score
            result[id(param)] = h.MAGMA_MIN_SCALE + (1 - h.MAGMA_MIN_SCALE) * score
            off += bs
        counts["merged"] += 1
    return result


def replay_clip(native, slots=None):
    cache = {}

    @torch.no_grad()
    def run(parameters, max_norm):
        params = list(parameters)
        grads = [p.grad for p in params if p.grad is not None]
        sig = tuple((v.shape, v.stride(), v.dtype, v.device) for v in grads), max_norm
        if (
            step < 4
            or not grads
            or any(
                v.layout != torch.strided or torch._debug_has_internal_overlap(v) != 0
                for v in grads
            )
            or len(set(v.untyped_storage().data_ptr() for v in grads)) != len(grads)
        ):
            counts["eager"] += 1
            return native(params, max_norm)
        if sig not in cache:
            from types import SimpleNamespace

            static = (dispatch2.bind_layout if "B" in flags else dispatch2.bind)(
                grads, slots, counts
            )
            graph = torch.npu.NPUGraph()
            torch.npu.synchronize()
            with torch.npu.graph(graph):
                norm = native(static, max_norm)
            cache.clear()
            cache[sig] = static, graph, norm
        static, graph, norm = cache[sig]
        assert not set(v.untyped_storage().data_ptr() for v in grads).intersection(
            s.grad.untyped_storage().data_ptr() for s in static
        )
        targets = [slot.grad for slot in static]
        assert len(targets) == len(grads) and all(
            a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
            for a, b in zip(targets, grads)
        )
        dst, src = [], []
        for a, b in zip(targets, grads):
            if a.is_contiguous() and b.is_contiguous():
                dst.append(a)
                src.append(b)
            else:
                a.copy_(b)
        assert len(dst) > 0
        torch._foreach_copy_(dst, src, non_blocking=True)
        counts["copy_dense"] += len(dst)
        if step in (4, 5, 26, 48):
            assert all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(targets, grads))
            counts["copy_tests"] += len(grads)
        counts["copy_group"] += 1
        graph.replay()
        active = [p for p in params if p.grad is not None]
        assert len(active) == len(static)
        for param, slot in zip(active, static):
            param.grad = slot.grad
        counts["bound_clips"] += 1
        import score_graph

        score_graph.bind([p.grad for p in active], static, step)
        counts["clip_replay"] += 1
        return norm.clone()

    return run
