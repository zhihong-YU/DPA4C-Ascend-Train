"""CPU-only preparation of the next fresh input, with all NPU copies on the training stream."""

import types
import batch_packet
import torch
import copy
from concurrent.futures import ThreadPoolExecutor


_next = None


def submit_next():
    global _next
    if _next is not None:
        worker, _next = _next, None
        assert worker.pending is None
        worker.pending = worker.pool.submit(worker.prepare)
        import w4
        w4.counts["deferred_prefetch"] += 1


class Prefetch:
    def __init__(self, training, device, frozen, warm, steps):
        self.frozen = frozen
        self.device = device
        self.warm = warm
        self.stop = warm + steps
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        f = training.Trainer.get_data
        self.get_cpu = types.FunctionType(
            f.__code__,
            dict(f.__globals__, DEVICE=torch.device("cpu")),
            f.__name__,
            f.__defaults__,
            f.__closure__,
        )
        self.get_cpu.__kwdefaults__ = f.__kwdefaults__
        self.native = f
        self.trainer = types.SimpleNamespace(
            multi_task=False, training_data_by_task={"Default": self}
        )
        self.checked = False

    def get_batch(self):
        return copy.deepcopy(self.frozen)

    def prepare(self):
        with torch._C.DisableTorchFunction():
            data = self.get_cpu(self.trainer)
            for obj in data:
                for k, v in obj.items():
                    if torch.is_tensor(v) and v.dtype != torch.float64:
                        obj[k] = v.pin_memory()
            return data, batch_packet.prepare(data[0])

    def get(self, i):
        import w4

        global _next
        assert _next is None
        assert self.pending is None or (i not in (0, self.warm) and i < self.stop)
        pair, packet = self.prepare() if self.pending is None else self.pending.result()
        self.pending = None
        if i not in (self.warm - 1, self.stop - 1) and i < self.stop - 1:
            if i >= self.warm:
                _next = self
            else:
                self.pending = self.pool.submit(self.prepare)
            w4.counts["prefetch"] += 1
        with torch._C.DisableTorchFunction():
            for obj in pair:
                for k, v in obj.items():
                    if torch.is_tensor(v):
                        assert v.device.type == "cpu"
                        if v.dtype != torch.float64:
                            obj[k] = v.to(self.device, non_blocking=True)
        batch_packet.attach(pair[0], packet)
        if not self.checked:
            baseline = self.native(self.trainer)
            with torch._C.DisableTorchFunction():
                for a, b in zip(pair, baseline):
                    assert a.keys() == b.keys()
                    for k, x in a.items():
                        y = b[k]
                        if not torch.is_tensor(x):
                            assert x == y
                            continue
                        assert (
                            x.device == y.device
                            and x.dtype == y.dtype
                            and x.requires_grad == y.requires_grad
                        ), k
                        assert torch.equal(x.cpu(), y.cpu()), k
                self.checked = True
                w4.counts["prefetch_verified"] += 1
        w4.counts["prefetch_normalized"] += 1
        return pair
