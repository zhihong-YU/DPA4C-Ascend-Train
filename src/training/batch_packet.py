"""Prefetch frame offsets and coordinate conversion from the current CPU batch.

Device pointer, layout and mutation counters must match the current tensors.
The references keep their storage live until the next batch arrives.
"""
from dataclasses import dataclass
import torch

_bias = None
_live = None


def configure(bias):
    global _bias
    _bias = bias


def signature(x):
    return (x.device, x.dtype, x.data_ptr(), x._version, x.shape, x.stride())


@dataclass
class Packet:
    coords: torch.Tensor
    offsets: torch.Tensor
    total: torch.Tensor
    lengths: torch.Tensor


def prepare(data):
    x, a, n = (data[name] for name in ("coord", "atype", "n_node"))
    if n.dim() != 1 or a.numel() != x.shape[0]:
        return None
    assert _bias is not None and x.device.type == a.device.type == n.device.type == "cpu"
    at = a.long()
    off = _bias[at.clamp(min=0)] * (at >= 0)
    lengths = n.long()
    total = torch.segment_reduce(off.flatten(), "sum", lengths=lengths)
    # A differentiable copy keeps the exact double coordinate leaf and
    # propagates FP32 gradients back to it using the original dtype.
    host = torch.empty_like(x, dtype=torch.float32, pin_memory=True)
    host.copy_(x)
    assert host.requires_grad == x.requires_grad
    return Packet(host, off, total, lengths)


def attach(data, packet):
    global _live
    if packet is None:
        _live = None
        return
    a,n,x=(data[name] for name in ("atype","n_node","coord"))
    _live = (packet,(a,n,x),tuple(signature(t) for t in (a,n,x)))


def current(a, n, x=None, *, energy=False):
    if _live is None or not torch.is_tensor(n):
        return None
    packet, reference, keys = _live
    if signature(a) != keys[0]:
        return None
    if signature(n) != keys[1]:
        # A freshly built NeighborGraph may provide a new count vector.
        if not energy or not torch.equal(n.detach().cpu().long(), packet.lengths):
            return None
    if x is not None and (x is not reference[2] or signature(x) != keys[2]):
        return None
    return packet
