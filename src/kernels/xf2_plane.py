"""FlagGems geometry: coalesced coordinate reads, aligned component stores."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def xf2_plane(D, X, Y, Z, A, B, C, E, F, N, T: tl.constexpr, DIRECT: tl.constexpr):
    for k in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        u = k * T + tl.arange(0, T)
        mask = u < N
        if DIRECT:
            a = 3 * k * T + tl.arange(0, 4 * T)
            block = tl.load(D + a, a < 3 * N, other=0.0)
            ix = tl.arange(0, T) * 3
            x = tl.gather(block, ix, axis=0)
            y = tl.gather(block, ix + 1, axis=0)
            z = tl.gather(block, ix + 2, axis=0)
        else:
            x = tl.load(D + u, mask, other=0.0)
            y = tl.load(D + N + u, mask, other=0.0)
            z = tl.load(D + 2 * N + u, mask, other=0.0)
        tl.store(X + u, x, mask)
        tl.store(Y + u, y, mask)
        tl.store(Z + u, z, mask)
        tl.store(A + u, (x * 1.7320508075688772) * y, mask)
        tl.store(B + u, (y * 1.7320508075688772) * z, mask)
        tl.store(C + u, ((z * 3.0) * z - ((x * x + y * y) + z * z)) * 0.5, mask)
        tl.store(E + u, (x * 1.7320508075688772) * z, mask)
        tl.store(F + u, (x * x - y * y) * 0.8660254037844386, mask)


DIRECT = True


def planes(d):
    n = len(d)
    parts = [d.new_empty(n) for _ in range(8)]
    with torch.npu.device(d.device):
        direct = DIRECT and d.is_contiguous()
        rows = d if direct else d.transpose(0, 1).contiguous()
        block = 1024 if direct else 2048
        xf2_plane[(min(48, triton.cdiv(n, block)),)](
            rows, *parts, n, block, direct, num_stages=1, enable_fp_fusion=False
        )
    return (*parts[:3], torch.stack(parts[3:], dim=1))


def xyz_second(d):
    from _ascend.ops.dual_outer import xyz_second as orig

    if (
        d.ndim != 2
        or d.size(1) != 3
        or d.dtype != torch.float32
        or not 0 < len(d) < 2**28
        or d.stride(1) != 1
    ):
        return orig(d)
    return planes(d)


@triton.jit(do_not_specialize=["N"])
def xf2_same(A, B, BAD, N, T: tl.constexpr):
    pid = tl.program_id(0)
    bad = tl.full((T,), 0, tl.int32)
    for k in range(pid, tl.cdiv(N, T), tl.num_programs(0)):
        u = k * T + tl.arange(0, T)
        a = tl.load(A + u, u < N, other=0)
        b = tl.load(B + u, u < N, other=0)
        bad = bad | (a != b).to(tl.int32)
    tl.store(BAD + pid, tl.max(bad, axis=0))


def same(a, b):
    if (
        a.device.type != "npu"
        or a.device != b.device
        or a.dtype != b.dtype
        or a.dtype not in (torch.int32, torch.int64)
        or a.shape != b.shape
        or not 0 < a.numel() < 2**30
        or not a.is_contiguous()
        or not b.is_contiguous()
    ):
        return torch.equal(a, b)
    if a.dtype == torch.int64 and a.ndim > 0 and a.stride(-1) == b.stride(-1) == 1:
        a, b = a.view(torch.int32), b.view(torch.int32)
    n = a.numel()
    blocks = min(48, triton.cdiv(n, 4096))
    with torch.npu.device(a.device):
        bad = a.new_empty((blocks,), dtype=torch.int32)
        xf2_same[(blocks,)](a, b, bad, n, 4096, num_stages=1)
        import rollcheck

        return rollcheck.watch(bad, "plan_equal")


def validate(out, test_ids):
    from _ascend.ops.dual_outer import xyz_second as orig
    import json

    rng = torch.Generator().manual_seed(252)
    cases = ids = 0
    for n in (1, 53, 2049, 102401):
        for width in (3, 7):
            a = torch.randn(n, width, generator=rng).npu()[:, :3]
            # Preserve all four outputs, including the three saved for backward.
            for x, y in zip(orig(a), xyz_second(a)):
                assert torch.equal(x.cpu(), y.cpu()), (n, width, (x - y).abs().max())
            cases += 1
        if test_ids:
            for dtype in (torch.int32, torch.int64):
                a = torch.arange(n, dtype=dtype).npu()
                for delta in [0, 1, 2**32] if dtype == torch.int64 else [0, 1]:
                    b = torch.arange(n, dtype=dtype)
                    b[-1] += delta
                    assert same(a, b.npu()) == (delta == 0)
                    ids += 1
    (out / "plane-test.json").write_text(json.dumps(dict(cases=cases, ids=ids)))
