from math_mode import hfword

"""Small FP32 batched contractions. Contiguous batches, optional inner transpose."""
import triton
import triton.language as tl


@triton.jit
def vb_read(P, B, t, R: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
    ptr = tl.make_block_ptr(
        base=P,
        shape=(B * M * K,),
        strides=(1,),
        offsets=(t * R * M * K,),
        block_shape=(R * M * K,),
        order=(0,),
    )
    return tl.reshape(tl.load(ptr, boundary_check=(0,), padding_option="zero"), (R, M, K))


@triton.jit
def dpa4c_bmm_exact(
    A,
    B,
    Y,
    N,
    M: tl.constexpr,
    K: tl.constexpr,
    W: tl.constexpr,
    TA: tl.constexpr,
    TB: tl.constexpr,
    R: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        if TA:
            a = vb_read(A, N, t, R, K, M)
        else:
            a = vb_read(A, N, t, R, M, K)
        if TB:
            b = vb_read(B, N, t, R, W, K)
        else:
            b = vb_read(B, N, t, R, K, W)
        a = hfword(a)
        b = hfword(b)
        if TA and TB:
            u = tl.trans(b, 0, 2, 1)
            y = tl.sum(a[:, :, :, None] * u[:, :, None, :], axis=1)
        elif TA:
            y = tl.sum(a[:, :, :, None] * b[:, :, None, :], axis=1)
        elif TB:
            y = tl.sum(a[:, :, None, :] * b[:, None, :, :], axis=3)
        else:
            y = tl.sum(a[:, :, :, None] * b[:, None, :, :], axis=2)
        ptr = tl.make_block_ptr(
            base=Y,
            shape=(N * M * W,),
            strides=(1,),
            offsets=(t * R * M * W,),
            block_shape=(R * M * W,),
            order=(0,),
        )
        tl.store(ptr, tl.reshape(y, (R * M * W,)), boundary_check=(0,))
