import torch


def flags():
    return dict(matmul=bool(torch.npu.matmul.allow_hf32), conv=bool(torch.npu.conv.allow_hf32))


@torch.no_grad()
def check(write, enabled):
    rng = torch.Generator(device="cpu").manual_seed(785)
    a, b = [torch.randn(512, 512, generator=rng, dtype=torch.float32) for _ in range(2)]
    ref = a.double() @ b.double()
    x, y = a.npu(), b.npu()
    out = []
    for mode in (False, True):
        torch.npu.matmul.allow_hf32 = mode
        out.append((x @ y).cpu().double())
    torch.npu.matmul.allow_hf32 = enabled
    write(
        "hf32.json",
        dict(
            flags=flags(),
            changed=int((out[0] != out[1]).sum()),
            relative_l2_off_on=[float((t - ref).norm() / ref.norm()) for t in out],
        ),
    )
    assert (out[0] != out[1]).any().item(), "HF32 probe showed no change"
    assert flags() == dict(matmul=enabled, conv=False)
