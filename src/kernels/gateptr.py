import triton
import triton.language as tl


@triton.jit
def load_2d(X, N, lo, R: tl.constexpr, H: tl.constexpr, S: tl.constexpr):
    a = tl.make_block_ptr(
        base=X, shape=(N, H), strides=(S, 1), offsets=(lo, 0), block_shape=(R, H), order=(1, 0)
    )
    return tl.load(a, boundary_check=(0,), padding_option="zero")


@triton.jit
def store_2d(X, V, N, lo, R: tl.constexpr, H: tl.constexpr, S: tl.constexpr):
    ptr = tl.make_block_ptr(
        base=X, shape=(N, H), strides=(S, 1), offsets=(lo, 0), block_shape=(R, H), order=(1, 0)
    )
    tl.store(ptr, V, boundary_check=(0,))


@triton.jit
def gp_exact_gate(
    X,
    U,
    G,
    D,
    O,
    N,
    H: tl.constexpr,
    SU: tl.constexpr,
    SG: tl.constexpr,
    CG: tl.constexpr,
    SD: tl.constexpr,
    CD: tl.constexpr,
    R: tl.constexpr,
    M: tl.constexpr,
    FINAL: tl.constexpr,
    SIMPLE: tl.constexpr,
):
    for k in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        a = load_2d(X, N, k * R, R, H, 2 * H)
        b = load_2d(X + H, N, k * R, R, H, 2 * H)
        q = load_2d(G, N, k * R, R, H, SG)
        p = load_2d(G + H, N, k * R, R, H, SG)
        s = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
        t = a * s
        ds = (1.0 - s) * s
        fp = s + a * ds
        if SIMPLE:
            z = q * fp
        else:
            z = q * s + q * ds * a
        if FINAL:
            u = load_2d(U, N, k * R, R, H, SU)
            d = load_2d(D, N, k * R, R, H, SD)
            if SIMPLE:
                fpp = ds * (2.0 + a * (1.0 - 2.0 * s))
                da = (p * u + d * b) * fp + (q * (u * b)) * fpp
            else:
                tmp = u * b
                f = q * tmp + q * (tmp * a) * (1.0 - 2.0 * s)
                v = p * u + d * b
                da = (q * ds) * tmp + (v * s + (f + v * a) * ds)
            store_2d(O, da, N, k * R, R, H, 2 * H)
            store_2d(O + H, z * u + d * t, N, k * R, R, H, 2 * H)
        else:
            store_2d(O, p * t + z * b, N, k * R, R, H, H)


@triton.jit
def gc_exact(X, U, O, N, W: tl.constexpr, R: tl.constexpr, M: tl.constexpr, CHAIN: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        a = load_2d(X, N, i * R, R, W, 2 * W)
        b = load_2d(X + W, N, i * R, R, W, 2 * W)
        s = 1.0 / (1.0 + tl.exp2(-a * 1.4426950408889634))
        t = a * s
        if CHAIN:
            u = load_2d(U, N, i * R, R, W, W)
            z = u * b
            store_2d(O, z * s + ((z * a) * (1.0 - s)) * s, N, i * R, R, W, 2 * W)
            store_2d(O + W, u * t, N, i * R, R, W, 2 * W)
        else:
            store_2d(O, t * b, N, i * R, R, W, W)
