"""Opt-in FP32 geometry with exact CPU FP64 atomic energy bias restoration.

Network parameter values are preserved. Fixed atomic energy offsets are removed
before FP32 computation and restored after it, so large absolute atomic energies
never round away the learned energy residual. This is a separate precision mode.
"""

from collections import Counter
import types
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map


class Float32Geometry(TorchFunctionMode):
    def __init__(self, device="npu:0"):
        self.counts = Counter()
        self.device = device

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = dict(kwargs or {})
        name = getattr(func, "__name__", "")
        if name in {
            "grad",
            "backward",
            "cpu",
            "numpy",
            "__get__",
            "__repr__",
            "__str__",
            "item",
            "tolist",
            "size",
            "dim",
            "numel",
            "is_floating_point",
        }:
            return func(*args, **kw)
        if name == "double":
            self.counts["double_as_fp32"] += 1
            return args[0].float()
        if name == "searchsorted" and "side" in kw:
            kw["right"] = kw.pop("side") == "right"

        def convert(x):
            if x is torch.float64:
                self.counts["fp64_dtype_as_fp32"] += 1
                return torch.float32
            if isinstance(x, torch.Tensor):
                if x.dtype == torch.float64:
                    x = x.float()
                    self.counts["fp64_tensor_as_fp32"] += 1
                if str(x.device) != self.device:
                    x = x.to(self.device)
                    self.counts["device_conversion"] += 1
            return x

        args = tree_map(convert, args)
        kw = tree_map(convert, kw)
        if "device" in kw and kw["device"] is not None:
            kw["device"] = self.device
        if name == "to":
            args = tuple(
                self.device
                if isinstance(x, (str, torch.device)) and str(x).startswith("cpu")
                else x
                for x in args
            )
        return func(*args, **kw)


def install(model):
    # Vesin has CPU/CUDA implementations only. Keep its integer neighbor search
    # on CPU, with transfers included in the measured native input path.
    import deepmd.pt_expt.utils.vesin_graph_builder as vg

    if not getattr(vg.vesin_search_ijs, "dpa4_host_search", False):
        old_search = vg.vesin_search_ijs

        def host_search(positions, cell, periodic, rcut, device):
            with torch._C.DisableTorchFunction():
                values = old_search(
                    positions.detach().cpu().double(),
                    None if cell is None else cell.detach().cpu().double(),
                    periodic,
                    rcut,
                    torch.device("cpu"),
                )
                return tuple(v.to(positions.device) for v in values)

        host_search.dpa4_host_search = True
        vg.vesin_search_ijs = host_search
    am = model.atomic_model
    fit = am.fitting_net
    bias = (
        am.out_bias[0, :, 0].detach().cpu().double() + fit.bias_atom_e[:, 0].detach().cpu().double()
    ).clone()
    import batch_packet
    batch_packet.configure(bias)
    am.out_bias.zero_()
    fit.bias_atom_e.zero_()
    for module in model.modules():
        for name in ["global_pt_float_precision", "global_pt_ener_float_precision"]:
            if hasattr(module, name):
                setattr(module, name, torch.float32)
    model._apply(lambda x: x.float().to("npu:0") if x.dtype == torch.float64 else x.to("npu:0"))
    mode = Float32Geometry()

    def wrap(original, ragged=False):
        def forward(self, coord, atype, *args, **kw):
            with mode:
                out = original(coord, atype, *args, **kw)
            with torch._C.DisableTorchFunction():
                packet = None
                if ragged:
                    lengths = out.get("n_node", kw.get("n_node", args[0] if args else None))
                    packet = batch_packet.current(atype, lengths, energy=True)
                if packet is None or mode.counts["offset_in_background"] < 2:
                    host_types = atype.detach().cpu().long()
                    offset = bias[host_types.clamp(min=0)] * (host_types >= 0)
                    if ragged:
                        total = torch.segment_reduce(offset.reshape(-1), "sum", lengths=lengths.cpu().long())
                    else:
                        total = offset.sum(dim=1)
                    if packet is not None:
                        assert torch.equal(offset,packet.offsets) and torch.equal(total,packet.total)
                if packet is not None:
                    offset, total = packet.offsets, packet.total
                    mode.counts["offset_in_background"] += 1
                if "energy" in out:
                    out["energy"] = out["energy"].cpu().double() + total.reshape(
                        out["energy"].shape
                    )
                if "atom_energy" in out:
                    out["atom_energy"] = out["atom_energy"].cpu().double() + offset.reshape(
                        out["atom_energy"].shape
                    )
            return out

        return types.MethodType(forward, model)

    model.forward = wrap(model.forward)
    if hasattr(model, "forward_ragged"):
        model.forward_ragged = wrap(model.forward_ragged, True)
    return mode, dict(
        precision="FP32 geometry/network/force/virial with FP64 atomic offset restored on CPU",
        atomic_bias=bias.tolist(),
        network_parameters_preserved=True,
    )
