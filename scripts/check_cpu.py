"""Validate learned-weight NPU outputs against strict CPU geometry during validation."""

import pathlib
import json
import hashlib
import copy
import importlib
import argparse
import time
import numpy as np
import torch
from contract import root
import sys

Q = O = pathlib.Path(sys.argv[1]).resolve(strict=True)
meta = json.loads((Q / "metadata.json").read_text())
assert meta["model"] == "DPA4C" and meta["batch"] == 4864
model = meta["model"]
statepath = Q / "final-state.pt"
R = root("DPA4_DATA_ROOT")
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_float32_matmul_precision("highest")
from deepmd.infer import DeepPot

dp = DeepPot(str(R / "init.pt"), auto_batch_size=False)
m = getattr(dp.deep_eval, "_dpmodel", None)
if m is None:
    m = dp.deep_eval.dp.model["Default"]
original = {
    n: v.detach().clone()
    for n, v in m.named_buffers()
    if v.dtype == torch.float64 or n.endswith(("out_bias", "bias_atom_e"))
}
for module in m.modules():
    if hasattr(module, "use_compile"):
        module.use_compile = False
    if hasattr(module, "use_amp"):
        module.use_amp = False
state = torch.load(statepath, map_location="cpu", weights_only=False)
m.load_state_dict(state["model"], strict=True)
with torch.no_grad():
    for n, v in m.named_buffers():
        if n in original:
            v.copy_(original[n])
ref = R / "reference"
cfg = json.loads((ref / "input.json").read_text())
lr = json.loads((ref / "lr-rank0.json").read_text())["values"][150]
prefix = "deepmd.pt_expt"
training = importlib.import_module(prefix + ".train.training")
Wrapper = importlib.import_module(prefix + ".train.wrapper").ModelWrapper
loss = training.get_loss(
    copy.deepcopy(cfg["loss"]), cfg["learning_rate"]["start_lr"], len(dp.get_type_map()), m
)
wrapper = Wrapper(m, loss, model_params=cfg["model"])
wrapper.train()
training.DEVICE = torch.device("cpu")
B = 24
frozen = torch.load(R / "cpu-batch.pt", map_location="cpu", weights_only=False)["batch"]


class Data:
    def get_batch(self):
        return copy.deepcopy(frozen)


fake = object.__new__(training.Trainer)
fake.multi_task = False
fake.training_data_by_task = {"Default": Data()}
inp, lab = training.Trainer.get_data(fake)[:2]
pred, value, more = wrapper(**inp, cur_lr=lr, label=lab, task_key="Default")
npusaved = np.load(Q / "predictions-final.npz")
errors = {}
for k, scale in [("energy", 16), ("force", 1)]:
    x = pred[k].detach().numpy().reshape(B, -1)
    y = npusaved[k].reshape(meta["batch"], -1)[:B]
    d = (x - y) / scale
    errors[k] = dict(rmse=float(np.sqrt(np.mean(d * d))), max_abs=float(abs(d).max()))
assert all(np.isfinite(v) for g in errors.values() for v in g.values())
lab_all = torch.load(ref / "batch-input-rank0.pt", map_location="cpu", weights_only=False)["batch"]
scores = {}
for phase in ["initial", "final"]:
    out = np.load(Q / ("predictions-" + phase + ".npz"))
    for k, scale in [("energy", 16), ("force", 1)]:
        delta = (
            out[k].astype(np.float64).reshape(-1)
            - np.asarray(lab_all[k], dtype=np.float64).reshape(-1)
        ) / scale
        assert np.isfinite(delta).all()
        scores[phase + "_" + k] = float(np.sqrt(np.mean(delta**2)))
h = hashlib.sha256()
with statepath.open("rb") as f:
    for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
        h.update(b)
z = dict(
    tag=Q.name,
    model=model,
    load=meta["load"],
    checkpoint_sha256=h.hexdigest(),
    updates=150,
    sampled_frames=B,
    rank=0,
    errors=errors,
    vs_labels=scores,
    qualification="Same final trained weights and first fixed input frames; strict CPU FP64 geometry/bias versus saved full-batch NPU output. Numerical subset validation, no extra performance run and no final parameter-gradient claim.",
)
(O / "trained-cpu-validation.json").write_text(json.dumps(z, indent=2) + "\n")
print(json.dumps(z))
