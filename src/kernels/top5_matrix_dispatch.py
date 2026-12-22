"""Selective PrivateUse1 BMM routing; native generated autograd stays intact.

DPA2's device/autograd separation, with a captured native kernel for unmatched
contracts. No global Python dispatch mode participates in TorchScript execution.
"""

from collections import Counter
import importlib
import torch

COUNTS = Counter()


class MatrixLayoutDispatch:
    def __init__(self, record=False):
        self.record = record
        self.layout = importlib.import_module("_ascend.ops.bmm_layout_kernels")
        self.module = importlib.import_module("_ascend.ops.bmm")
        self.native = torch.library.get_kernel("aten::bmm", "PrivateUse1")
        self.keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)

    def value(self, a, b):
        if (
            type(a) is torch.Tensor
            and type(b) is torch.Tensor
            and a.ndim == 3
            and b.ndim == 3
            and a.device.type == "npu"
            and a.device == b.device
            and a.size(0) == b.size(0) == 77824
            and a.dtype == b.dtype == torch.float32
            and a.layout == b.layout == torch.strided
            and a.size(2) == b.size(1)
            and not (a.is_neg() or b.is_neg())
        ):
            n, m, k = a.shape
            w = b.size(2)
            import pickblock

            spec = pickblock.TILES.get((m, k, w))
            if spec is not None:
                return pickblock.apply(a, b, spec, self.layout._CORES, self.record, COUNTS)
            import reducepick

            spec = reducepick.TILES.get((m, k, w))
            if (m, k, w) == (3, 16, 16) and b.stride(0) == 1:
                spec = (False, False, 4)
            if spec is not None:
                return reducepick.apply(a, b, spec, self.layout._CORES, self.record, COUNTS)
            ta = a.stride(1) == 1
            tb = b.stride(1) == 1
            if (m, k, w) in ((16, 3, 8), (8, 3, 16)):
                a = a.transpose(1, 2).contiguous().transpose(1, 2)
                b = b.contiguous()
                ta, tb = True, False
            elif (m, k, w) == (5, 8, 8) and a.is_contiguous():
                b = b.transpose(1, 2).contiguous().transpose(1, 2)
                tb = True
            tile = {
                (3, 16, 16, False, False): 4,
                (3, 16, 16, False, True): 4,
                (5, 8, 8, False, True): 8,
                (16, 3, 16, True, False): 4,
                (16, 3, 8, True, False): 8,
                (8, 3, 16, True, False): 8,
                (8, 5, 8, True, False): 8,
            }.get((m, k, w, ta, tb))
            if (
                tile is not None
                and (a.transpose(1, 2) if ta else a).is_contiguous()
                and (b.transpose(1, 2) if tb else b).is_contiguous()
            ):
                import vbblock
                import triton

                key = "vb_" + str((m, k, w, ta, tb, tile))
                y = torch.empty((n, m, w), dtype=a.dtype, device=a.device)
                with torch.npu.device(a.device):
                    vbblock.dpa4c_bmm_exact[(min(self.layout._CORES, triton.cdiv(n, tile)),)](
                        a, b, y, n, m, k, w, ta, tb, tile, num_stages=1, enable_fp_fusion=False
                    )
                if self.record:
                    COUNTS[key] += 1
                    if COUNTS[key] == 1:
                        with torch.no_grad(), torch._C.DisableTorchFunction():
                            x, z = a.detach().cpu().double(), b.detach().cpu().double()
                            x, z = map(__import__("math_mode").ref_hf, (x, z))
                            gold = torch.bmm(x, z)
                            err = (gold - y.detach().cpu().double()).abs()
                            tol = torch.bmm(x.abs(), z.abs()) * 2e-5 + 2e-7
                            assert bool((err <= tol).all()), (
                                key,
                                float(err.max()),
                                float(gold.abs().max()),
                            )
                            COUNTS["checked_" + key] = int(err.numel())
                            COUNTS["max_" + key] = float(err.max())
                return y
        if (
            type(a) is torch.Tensor
            and type(b) is torch.Tensor
            and self.layout.supports_small_bmm(a, b)
        ):
            if self.record:
                COUNTS["aten.bmm_small_device"] += 1
            return self.module.bmm(a, b)
        if self.record:
            COUNTS["aten.bmm_native_unchanged"] += 1
        return self.native.call_boxed(self.keyset, a, b)

    def __enter__(self):
        self.lib = torch.library.Library("aten", "IMPL", "PrivateUse1")
        self.lib.impl("bmm", self.value)
        return self

    def __exit__(self, *exc):
        self.lib._destroy()
