"""FlagGems cv8 extension for FP32 denominator rows/columns and strided negative."""

import triton
import torch
import triton.language as tl
from edge_rules import counts


@triton.jit
def cv8_shifted(
    X,
    Y,
    Z,
    N,
    H: tl.constexpr,
    SX: tl.constexpr,
    TX: tl.constexpr,
    SY: tl.constexpr,
    MODE: tl.constexpr,
    R: tl.constexpr,
):
    if MODE == 2:
        y = tl.load(
            tl.make_block_ptr(
                base=Y, shape=(H,), strides=(1,), offsets=(0,), block_shape=(H,), order=(0,)
            )
        )
    for t in range(tl.program_id(0), N // R, tl.num_programs(0)):
        if H == 2:
            p = tl.arange(0, R * 2)
            x = tl.load(X + (t * R + p // 2) * SX + (p % 2) * TX)
            tl.store(Z + t * R * 2 + p, -x)
        else:
            x = tl.load(
                tl.make_block_ptr(
                    base=X,
                    shape=(N, H),
                    strides=(SX, 1),
                    offsets=(t * R, 0),
                    block_shape=(R, H),
                    order=(1, 0),
                )
            )
            if MODE == 0:
                u = -x
            elif MODE == 1:
                d = tl.load(Y + (t * R + tl.arange(0, R)) * SY)
                u = x / d[:, None]
            else:
                u = x / y[None, :]
            tl.store(
                tl.make_block_ptr(
                    base=Z,
                    shape=(N, H),
                    strides=(H, 1),
                    offsets=(t * R, 0),
                    block_shape=(R, H),
                    order=(1, 0),
                ),
                u,
            )


def run(k, x, args, kw, record):
    if (
        kw
        or x.ndim != 2
        or x.size(0) != 77824
        or x.dtype != torch.float32
        or x.device.type != "npu"
        or x.layout != torch.strided
        or x.is_neg()
    ):
        return
    n, h = x.shape
    sx, tx = x.stride()
    if not (0 < sx < 2048 and (tx == 1 or (h == 2 and tx == 9))):
        return
    if k == "neg" and not args and not x.is_contiguous() and h in (95, 128):
        mode = 0
        y = x
    elif k == "div.Tensor" and len(args) == 1 and type(args[0]) is torch.Tensor:
        y = args[0]
        if y.dtype != x.dtype or y.device != x.device or y.is_neg() or y.layout != torch.strided:
            return
        if h in (95, 128) and y.shape == (n, 1) and y.stride(0) == 2:
            mode = 1
        elif h == 541 and y.shape == (1, h) and y.is_contiguous():
            mode = 2
        else:
            return
    else:
        return
    z = x.new_empty(x.shape)
    r = 512 if h == 2 else 32 if h <= 128 else 8
    assert n % r == 0
    from pool_gems import cores

    with torch.npu.device(x.device):
        cv8_shifted[(cores,)](
            x, y, z, n, h, sx, tx, y.stride(0), mode, r, num_stages=1, enable_fp_fusion=False
        )
    if record:
        key = "shift_" + str((mode, h, sx, tx))
        if not counts[key]:
            with torch.no_grad(), torch._C.DisableTorchFunction():
                xx = x.detach().cpu()
                ref = -xx if mode == 0 else xx / y.detach().cpu()
                val = z.detach().cpu()
                torch.testing.assert_close(val, ref, rtol=5e-6, atol=1e-7)
                counts["max_" + key] = float((ref - val).abs().max())
                counts["tested_" + key] = val.numel()
        counts[key] += 1
    return z
