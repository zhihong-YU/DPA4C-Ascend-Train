"""Gather atom fields once and reduce their four adjoints straight to the atom rows."""

import torch
import triton
import numpy as np
import triton.language as tl
from gp_rules import register, ops
from edge_rules import counts
from xf2_plane import same
from pool_gems import cores

G = 77824
N = 1108994
FAST = True
_plan = None


def spans(i):
    global _plan
    assert i.ndim == 1 and i.numel() == N and i.dtype == torch.int64 and i.is_contiguous()
    if _plan is None:
        ids = i.detach().clone()
        x = ids.cpu().numpy()
        assert x[-2:].tolist() == [0, 0] and (x[1:-2] >= x[:-3]).all()
        assert 0 <= x[0] and x[-3] < G
        cnt = np.bincount(x[:-2], minlength=G)
        assert cnt.max() <= 16
        ptr = np.r_[0, cnt.cumsum(), len(x)].astype("int32")
        _plan = ids, torch.from_numpy(ptr).to(i.device)
        counts["atom_segments"] = G
    assert same(i, _plan[0]), "invalid row segments"
    return _plan[1]


@triton.jit
def dpa4c_atom_read(X, P, A, B, C, D, NG: tl.constexpr):
    for group in range(tl.program_id(0), NG + 1, tl.num_programs(0)):
        dest = tl.where(group < NG, group, 0)
        lo = tl.load(P + group)
        end = tl.load(P + group + 1)
        i = lo + tl.arange(0, 16)
        j = tl.arange(0, 128)
        x = X + dest * 225
        a = tl.load(x)
        b = tl.load(x + 1)
        c = tl.load(x + 2 + j)
        d = tl.load(x + 130 + j, j < 95, other=0.0)
        tl.store(A + i, a, i < end)
        tl.store(B + i, b, i < end)
        tl.store(
            C + i[:, None] * 128 + j[None, :],
            c[None, :] + tl.full((16, 128), 0.0, tl.float32),
            i[:, None] < end,
        )
        tl.store(
            D + i[:, None] * 95 + j[None, :],
            d[None, :] + tl.full((16, 128), 0.0, tl.float32),
            (i[:, None] < end) & (j[None, :] < 95),
        )


@triton.jit
def dpa4c_atom_sum(
    A,
    B,
    C,
    D,
    P,
    X,
    NG: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    SC: tl.constexpr,
    SD: tl.constexpr,
):
    for group in range(tl.program_id(0), NG + 1, tl.num_programs(0)):
        lo = tl.load(P + group)
        end = tl.load(P + group + 1)
        i = lo + tl.arange(0, 16)
        j = tl.arange(0, 128)
        a = tl.load(A + i * SA, i < end, other=0.0)
        b = tl.load(B + i * SB, i < end, other=0.0)
        c = tl.load(C + i[:, None] * SC + j[None, :], i[:, None] < end, other=0.0)
        d = tl.load(
            D + i[:, None] * SD + j[None, :], (i[:, None] < end) & (j[None, :] < 95), other=0.0
        )
        base = X + group * 225
        tl.store(base, tl.sum(a, 0))
        tl.store(base + 1, tl.sum(b, 0))
        tl.store(base + 2 + j, tl.sum(c, 0))
        tl.store(base + 130 + j, tl.sum(d, 0), j < 95)


opts = {"enable_fp_fusion": False, "num_stages": 1}


def read(x, i):
    assert x.shape == (G, 225) and x.dtype == torch.float32
    if FAST and x.device.type == "npu":
        ptr = spans(i)
        assert x.is_contiguous()
        vals = tuple(x.new_empty((N, j)) for j in [1, 1, 128, 95])
        dpa4c_atom_read[(cores,)](x, ptr, *vals, G, **opts)
        if counts["atom_reads"] < 4:
            with torch._C.DisableTorchFunction():
                ref = x.index_select(0, i).split([1, 1, 128, 95], 1)
                assert all(torch.equal(a, b) for a, b in zip(vals, ref))
                counts["atom_read_verified"] += N * 225
        counts["atom_reads"] += 1
        return vals
    return x.index_select(0, i).split([1, 1, 128, 95], 1)


def setup(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(inputs[1])


def grad(ctx, a, b, c, d):
    (i,) = ctx.saved_tensors
    values = (a, b, c, d)
    assert all(
        v.shape == (N, w) and v.dtype == torch.float32 and v.device == i.device
        for v, w in zip(values, (1, 1, 128, 95))
    )
    assert c.stride(1) == d.stride(1) == 1 and max(v.stride(0) for v in values) * N < 2**31
    if a.device.type != "npu" or torch.is_grad_enabled():
        return a.new_zeros((G, 225)).index_add(0, i, torch.cat(values, 1)), None
    ptr = spans(i)
    out = a.new_empty((G + 1, 225))
    dpa4c_atom_sum[(cores,)](*values, ptr, out, G, *(v.stride(0) for v in values), **opts)
    out[0].add_(out[-1])
    result = out[:G]
    if not counts["atom_sums"]:
        with torch._C.DisableTorchFunction():
            ref = torch.zeros_like(result).index_add(0, i, torch.cat(values, 1))
            dif = result - ref
            err = float((dif.norm() / ref.norm().clamp_min(1e-20)).cpu())
            assert err < 1e-5, err
            counts["atom_sum_relative"] = err
            counts["atom_sum_max"] = float(dif.abs().max().cpu())
    counts["atom_sums"] += 1
    return result, None


register("read225(Tensor x, Tensor i) -> (Tensor,Tensor,Tensor,Tensor)", read, setup, grad)


def lower(gm):
    graph = gm.graph
    (node,) = [
        q
        for q in graph.nodes
        if q.target == torch.ops.fg_partition.parts.default and tuple(q.args[1]) == (1, 1, 128, 95)
    ]
    expand = node.args[0]
    assert expand.target == torch.ops.aten.expand.default and tuple(expand.args[1]) == (N, 225)
    take = expand.args[0]
    assert take.target == torch.ops.aten.index_select.default and take.args[1] == 0
    assert len(take.users) == len(expand.users) == 1
    node.target = ops.read225.default
    node.args = (take.args[0], take.args[2])
    graph.erase_node(expand)
    graph.erase_node(take)
    graph.lint()
    gm.recompile()
