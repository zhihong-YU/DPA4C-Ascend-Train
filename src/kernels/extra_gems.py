"""Scoped FlagGems kernels for fixed DPA4C tensor contracts.
Unknown shape, device or dtype uses the original PrivateUse1 kernel.
Each specialization is compared against that same native kernel at warmup.
"""

import torch
import triton
import json
import triton.language as tl
from contextlib import contextmanager
from collections import Counter
from flag_gems.utils import libentry
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config

cores = get_codegen_config().max_grid_size[0]
BATCH = 4864
ATOMS = 77824
EDGES = 1108994
VECTORS = ("linalg_vector_norm",)
ENABLED = VECTORS + (
    "remainder.Scalar",
    "pow.Tensor_Scalar",
    "all",
    "ne.Tensor",
    "logical_and_",
    "isfinite",
    "arange",
    "rsub.Scalar",
    "constant_pad_nd",
    "tanh_backward",
)


@libentry(cache_binding=True)
@triton.jit
def dpa4c_mask_all(A, B, N: tl.constexpr, T: tl.constexpr):
    v = tl.full((T,), 1, tl.int32)
    for t in range(0, tl.cdiv(N, T)):
        j = t * T + tl.arange(0, T)
        v = v & tl.load(A + j, j < N, other=1).to(tl.int32)
    tl.store(B, tl.min(v, 0))


@libentry(cache_binding=True)
@triton.jit
def dpa4c_exclude_self(A, B, Y):
    ids = tl.arange(0, 256)
    a = tl.load(A + ids // 16)
    b = tl.load(B + ids % 16)
    tl.store(Y + ids, a != b)


@libentry(cache_binding=True)
@triton.jit
def dpa4c_ramp(Y):
    j = tl.arange(0, 16)
    tl.store(Y + j, j.to(tl.int64))


@libentry(cache_binding=True)
@triton.jit
def dpa4c_valid_scalar(A, Y):
    x = tl.load(A)
    bits = x.to(tl.int32, bitcast=True)
    tl.store(Y, (bits & 2139095040) != 2139095040)


@libentry(cache_binding=True)
@triton.jit
def dpa4c_linear_route(A, B, Y, N: tl.constexpr, ROUTE: tl.constexpr, T: tl.constexpr):
    for t in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        j = t * T + tl.arange(0, T)
        a = tl.load(A + j, j < N, other=0)
        if ROUTE == 1:
            b = tl.load(B + j, j < N, other=0)
            z = (a != 0) & (b != 0)
        elif ROUTE == 2:
            z = 1.0 - a
        else:
            b = tl.load(B + j, j < N, other=0.0)
            z = a * (1.0 - b * b)
        tl.store(Y + j, z, j < N)


@libentry(cache_binding=True)
@triton.jit
def dpa4c_right_pad(X, Y, R: tl.constexpr, W: tl.constexpr, K: tl.constexpr, T: tl.constexpr):
    for t in range(tl.program_id(0), tl.cdiv(R * K, T), tl.num_programs(0)):
        j = t * T + tl.arange(0, T)
        col = j % K
        v = tl.load(X + (j // K) * W + col, (j < R * K) & (col < W), other=0.0)
        tl.store(Y + j, v, j < R * K)


def possible(name, a, kw):
    if name in ("pow.Tensor_Scalar", "remainder.Scalar", "arange", "rsub.Scalar"):
        y = extra(name, a, kw)
        if y is not None:
            return y
    if name == "arange":
        device = kw.get("device")
        if (
            len(a) == 1
            and type(a[0]) is int
            and a[0] == 16
            and kw.get("dtype") in (None, torch.long)
            and kw.get("layout") in (None, torch.strided)
            and not kw.get("pin_memory")
            and device is not None
            and torch.device(device).type == "npu"
        ):
            y = torch.empty((16,), dtype=torch.long, device=device)
            dpa4c_ramp[(1,)](y, num_stages=1)
            return y
        return None
    if not a or type(a[0]) != torch.Tensor:
        return None
    x = a[0]
    if x.device.type != "npu" or x.layout != torch.strided or x.is_neg() or not x.is_contiguous():
        return None
    n = x.numel()
    if name in VECTORS:
        return vector_geometry(name, a, kw, x)

    def launch(k, b, y):
        dpa4c_linear_route[(min(cores, triton.cdiv(n, 4096)),)](
            x, b, y, n, k, 4096, num_stages=1, enable_fp_fusion=False
        )
        return y

    def other():
        return (
            len(a) == 2
            and not kw
            and type(a[1]) == torch.Tensor
            and a[1].device == x.device
            and a[1].layout == torch.strided
            and a[1].dtype == x.dtype
            and not a[1].is_neg()
            and a[1].is_contiguous()
        )

    if name == "all" and x.dtype == torch.bool and n in (BATCH, ATOMS) and len(a) == 1 and not kw:
        y = x.new_empty(())
        dpa4c_mask_all[(1,)](x, y, n, 2048, num_stages=1)
        return y
    if (
        name == "ne.Tensor"
        and x.dtype == torch.long
        and x.shape == (16, 1)
        and other()
        and a[1].shape == (1, 16)
    ):
        y = x.new_empty((16, 16), dtype=torch.bool)
        dpa4c_exclude_self[(1,)](x, a[1], y, num_stages=1)
        return y
    if name == "isfinite" and x.dtype == torch.float32 and n == 1 and len(a) == 1 and not kw:
        y = torch.empty_like(x, dtype=torch.bool)
        dpa4c_valid_scalar[(1,)](x, y, num_stages=1)
        return y
    if (
        name == "logical_and_"
        and x.dtype == torch.bool
        and n == EDGES
        and other()
        and a[1].shape == x.shape
    ):
        if not torch._C._overlaps(x, a[1]):
            return launch(1, a[1], x)
    if name == "rsub.Scalar" and x.dtype == torch.float32 and n == EDGES and len(a) in (2, 3):
        alpha = a[2] if len(a) == 3 else kw.get("alpha", 1)
        if a[1] == 1 and alpha == 1:
            return launch(2, x, torch.empty_like(x))
    if (
        name == "tanh_backward"
        and x.dtype == torch.float32
        and x.shape == (70376, 512)
        and other()
        and a[1].shape == x.shape
    ):
        return launch(3, a[1], torch.empty_like(x))
    if name == "constant_pad_nd" and x.dtype == torch.float32 and x.shape == (1, 256, 688):
        value = a[2] if len(a) > 2 else kw.get("value", 0)
        if len(a) >= 2 and len(a[1]) == 2 and a[1][0] == 0 and 0 < a[1][1] <= 2048 and value == 0:
            k = 688 + a[1][1]
            y = x.new_empty((1, 256, k))
            dpa4c_right_pad[(cores,)](x, y, 256, 688, k, 2048, num_stages=1)
            return y
    return None


verified = {}


def route(name, keys, op, counters):
    def handle(*args, **kw):
        def original(a):
            return op.call_boxed(keys, *a, **kw)

        label = name
        if name in VECTORS and len(args) > 0:
            label += "_" + str(tuple(args[0].shape))
            if len(args) > 1 and type(args[1]) in (int, float):
                label += "_" + str(args[1])

        if name in ("pow.Tensor_Scalar", "rsub.Scalar") and len(args) > 1:
            label += "_" + str(args[1])
        if name == "arange" and args:
            label += "_" + str(args[0])
        if verified.get(label) is False:
            return original(args)
        test = label not in verified
        old = None
        if test and name == "logical_and_" and args and args[0].numel() == EDGES:
            old = args[0].clone()
        v = possible(name, args, kw)
        if v is None:
            counters["fallback_" + name] += 1
            return original(args)
        if test:
            with torch.no_grad(), torch._C.DisableTorchFunction():
                ref = original((old, *args[1:]) if old is not None else args)
                verified[label] = (
                    torch.equal(ref, v) and ref.dtype == v.dtype and ref.stride() == v.stride()
                )
                if not verified[label]:
                    if old is not None:
                        v.copy_(ref)
                        return v
                    return ref
        counters[name] += 1
        return v

    return handle


@contextmanager
def install(out):
    counters = Counter()
    keys = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)
    lib = torch.library.Library("aten", "IMPL", "PrivateUse1")
    try:
        for name in ENABLED:
            op = torch.library.get_kernel("aten::" + name, "PrivateUse1")
            lib.impl(name, route(name, keys, op, counters))
        yield
    finally:
        lib._destroy()
        (out / "extra-gems.json").write_text(
            json.dumps(dict(hits=counters, same=verified), indent=2)
        )


@libentry(cache_binding=True)
@triton.jit
def dpa4c_edge_remainder(X, Y, N: tl.constexpr, T: tl.constexpr):
    # 77824 = 4096 * 19. Division of a signed word pair by 4096
    # leaves a signed 52-bit quotient in 20, 16 and 16-bit limbs.
    # 2^20 mod 19 = 4 and 2^36 mod 19 = 1. The new quotient fits
    # 21 bits. The gather transports only exact small integers.
    j = tl.arange(0, T)
    for t in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        k = t * T + j
        w = tl.load(X + k, k < N, other=0)
        top = (w >> 16) & 65535
        high = (w & 65535) * 4 + (top & 32767) - (top & 32768)
        mix = tl.gather(high.to(tl.float32), j ^ 1, axis=0).to(tl.int32)
        small = 38912 + ((w >> 12) & 1048575) + mix
        # small in [6144,1355164]. The half-integer offset keeps the
        # quotient strictly inside its cell after an FP32 round trip.
        quot = ((small.to(tl.float32) + 0.5) * 0.05263157894736842).to(tl.int32)
        low = (small - 19 * quot) * 4096 + (w & 4095)
        tl.store(Y + k, tl.where((j & 1) == 1, 0, low), k < N)


@libentry(cache_binding=True)
@triton.jit
def dpa4c_ramp_atoms(Y, N: tl.constexpr):
    for k in range(tl.program_id(0), N // 1024, tl.num_programs(0)):
        j = k * 1024 + tl.arange(0, 1024)
        tl.store(Y + j, j.to(tl.int64))


@libentry(cache_binding=True)
@triton.jit
def dpa4c_polynomial(X, Y, N: tl.constexpr, P: tl.constexpr, T: tl.constexpr):
    for k in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        i = k * T + tl.arange(0, T)
        x = tl.load(X + i, i < N, other=0.0)
        if P == 6:
            y = 6.0 - x
        elif P == 2:
            y = x * x
        else:
            y = (x * x) * x
        tl.store(Y + i, y, i < N)


def extra(name, a, kw):
    if name == "arange":
        d = kw.get("device")
        if (
            len(a) == 1
            and type(a[0]) is int
            and a[0] == ATOMS
            and kw.get("dtype") in (None, torch.long)
            and kw.get("layout") in (None, torch.strided)
            and not kw.get("pin_memory")
            and d is not None
            and torch.device(d).type == "npu"
        ):
            y = torch.empty((ATOMS,), dtype=torch.long, device=d)
            dpa4c_ramp_atoms[(cores,)](y, ATOMS, num_stages=1)
            return y
        return None
    if len(a) != 2 or type(a[0]) != torch.Tensor or kw or type(a[1]) not in (int, float):
        return None
    x, p = a
    if x.device.type != "npu" or x.layout != torch.strided or x.is_neg() or not x.is_contiguous():
        return None
    n = x.numel()
    if (
        name == "remainder.Scalar"
        and len(a) == 2
        and not kw
        and type(a[1]) is int
        and a[1] == ATOMS
        and x.ndim == 1
        and x.dtype == torch.int64
        and n == EDGES
    ):
        y = torch.empty_like(x)
        dpa4c_edge_remainder[(cores,)](
            x.view(torch.int32),
            y.view(torch.int32),
            2 * n,
            4096,
            num_stages=1,
            enable_fp_fusion=False,
        )
        return y

    if (
        x.dtype == torch.float32
        and x.shape == (EDGES, 1)
        and ((name == "pow.Tensor_Scalar" and p in (2, 3)) or (name == "rsub.Scalar" and p == 6))
    ):
        y = torch.empty_like(x)
        dpa4c_polynomial[(cores,)](x, y, n, int(p), 4096, num_stages=1, enable_fp_fusion=False)
        return y
    return None


@libentry(cache_binding=True)
@triton.jit
def dpa4c_xyz_len(X, Y, N: tl.constexpr, T: tl.constexpr):
    i = tl.arange(0, 4 * T)
    j = tl.arange(0, T)
    for block in range(tl.program_id(0), N // T, tl.num_programs(0)):
        src = tl.load(X + 3 * block * T + i, i < 3 * T, other=0.0)
        x = tl.gather(src, j * 3, axis=0)
        y = tl.gather(src, j * 3 + 1, axis=0)
        z = tl.gather(src, j * 3 + 2, axis=0)
        tl.store(Y + block * T + j, tl.sqrt((x * x + y * y) + z * z))


def vector_geometry(name, a, kw, x):
    n = x.numel()
    if name == "linalg_vector_norm" and x.dtype == torch.float32 and x.shape == (BATCH, 16, 16, 3):
        if len(a) == 3 and a[1] == 2 and tuple(a[2]) in ((3,), (-1,)) and not kw:
            y = x.new_empty(x.shape[:-1])
            dpa4c_xyz_len[(cores,)](x, y, n // 3, 1024, num_stages=1, enable_fp_fusion=False)
            return y
    return None
