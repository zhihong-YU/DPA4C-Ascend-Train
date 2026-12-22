import torch
import triton
import triton.language as tl


@triton.jit
def gp_columns(X, I, Y, N, H: tl.constexpr, W: tl.constexpr, R: tl.constexpr, L: tl.constexpr):
    a = tl.arange(0, L)
    col = a % W
    row = tl.where(a < R * W, a // W, 0)
    idx = tl.load(I + col).to(tl.int32)
    loc = tl.where((idx >= 0) & (idx < H), idx, 0) + row * H
    for t in range(tl.program_id(0), tl.cdiv(N, R), tl.num_programs(0)):
        src = t * (R * H) + tl.arange(0, R * H)
        raw = tl.load(X + src, src < N * H, other=0.0)
        val = tl.gather(raw, loc, axis=0)
        out = t * (R * W) + a
        tl.store(Y + out, val, (out < N * W) & (a < R * W))


from gp_gems import cores, opts, counts

lib = torch.library.Library("fg_columns", "DEF")
lib.define("take(Tensor x,Tensor i) -> Tensor")


def cpu(x, i):
    return x.T.contiguous().index_select(0, i).T.contiguous()


def take(x, i):
    import bounded

    n, h = x.shape
    w = i.numel()
    region = getattr(bounded.state, "active", None)
    if region is None or not (
        n == 1108994
        and h in (16, 128)
        and w == 95
        and x.is_contiguous()
        and i.is_contiguous()
        and i.stride(0) == 1
        and i.ndim == 1
        and x.dtype == torch.float32
        and i.dtype == torch.int64
        and i.device == x.device
    ):
        return cpu(x, i)
    buf, pos = region
    if pos >= buf.size(0):
        return cpu(x, i)
    valid = torch.empty_like(i)
    y = x.new_empty((n, w))
    r = 64
    with torch.npu.device(x.device):
        bounded.op9_clean_ids[(48,)](
            i.view(torch.int32),
            valid.view(torch.int32),
            buf[pos],
            2 * w,
            h,
            True,
            2048,
            num_stages=1,
        )
        bounded.state.active = (buf, pos + 1)
        gp_columns[(cores,)](x, valid, y, n, h, w, r, 128 * r, **opts)
        key = "gp_columns_" + str(h)
        if not counts[key]:
            gold = cpu(x, i)
            assert torch.equal(y, gold)
            counts["column_check_" + str(h)] = int(y.numel())
        counts[key] += 1
    return y


def setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])
    ctx.shape = inputs[0].shape


def backward(ctx, grad):
    (i,) = ctx.saved_tensors
    n, h = ctx.shape
    return grad.new_zeros((1, 1)).expand(h, n).index_add(0, i, grad.T).T, None


lib.impl("take", cpu, "CPU")
lib.impl("take", take, "PrivateUse1")
torch.library.register_autograd("fg_columns::take", backward, setup_context=setup)


def lower(gm):
    g = gm.graph
    at = torch.ops.aten
    q = {n.name: n for n in g.nodes}
    for k, name in [(7, "clone_1"), (8, "clone_3")]:
        col = q["where_" + str(k)]
        dst = q[name]
        perm = dst.args[0]
        mid = perm.args[0]
        lens = mid.args[0]
        rev = lens.args[0]
        row = rev.args[0]
        assert dst.target == lens.target == at.clone.default
        assert perm.target == rev.target == at.permute.default and list(perm.args[1]) == list(
            rev.args[1]
        ) == [1, 0]
        assert mid.target == at.index_select.default and mid.args == (lens, 0, col)
        with g.inserting_before(dst):
            y = g.call_function(torch.ops.fg_columns.take.default, (row, col))
            y.meta.update(dst.meta)
            dst.replace_all_uses_with(y)
        for x in [dst, perm, mid, lens, rev]:
            assert not x.users
            g.erase_node(x)
    for j, h in ((9, 16), (10, 128)):
        op = q["index_add_" + str(j)]
        z = op.args[0]
        assert op.target == at.index_add.default and op.args[1] == 0
        assert (
            z.target == at.new_zeros.default
            and list(z.args[1]) == [h, 1108994]
            and len(z.users) == 1
        )
        with g.inserting_before(op):
            tiny = g.call_function(z.target, (z.args[0], [1, 1]), dict(z.kwargs))
            base = g.call_function(at.expand.default, (tiny, [h, 1108994]))
            op.replace_input_with(z, base)
        g.erase_node(z)
    g.lint()
    gm.recompile()
