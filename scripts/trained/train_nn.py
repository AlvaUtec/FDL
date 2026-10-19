#!/usr/bin/env python3
"""Stage 1 (GPU): CNN + MLP forecaster. One Slurm array task per seed (--seed or the
array index into cfg.models.nn.seeds). All data is moved to the GPU once; batches are
gathered by index; bf16 autocast on CUDA; early stopping on the weighted validation MSE.

HPO use (scripts/trained/hpo.py): --override '{"dropout": 0.3}' changes cfg.models.nn for this
run, --out/--tag redirect the checkpoint, and --val-metrics writes <tag>_val.json with the
validation RMSE/TIMSE (km/s) of the best epoch at the Benchlab issue hours."""
import json
import math
import os
import time

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from _common import load_all, load_cfg, parser, split_idx, sub, weights_for

from swp.models.nn import Inputs, Net, fit_stats

ap = parser(__doc__)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--epochs", type=int, default=None, help="override (smoke tests)")
ap.add_argument("--override", type=str, default=None, help="JSON dict merged into cfg.models.nn")
ap.add_argument("--out", type=str, default=None, help="output directory (default: run/models/nn)")
ap.add_argument("--tag", type=str, default=None, help="file stem (default: seed<seed>)")
ap.add_argument("--val-metrics", action="store_true", help="write <tag>_val.json (HPO)")
a = ap.parse_args()
cfg = load_cfg(a.config)
nc = dict(cfg["models"]["nn"])
if a.override:
    nc.update(json.loads(a.override))
seed = a.seed if a.seed is not None else nc["seeds"][int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))]
epochs = a.epochs or nc["epochs"]
torch.manual_seed(seed); np.random.seed(seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
print(f"seed={seed} device={dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''}", flush=True)

ds, meta, wfn = load_all(cfg)
lag, L, H = meta["availability_lag_h"], cfg["dataset"]["seq_hours"], meta["horizon_h"]
X, Y, base, pos, ch = (np.asarray(ds[k]) for k in ("X_tab", "Y", "base", "pos", "channels"))
tr, va = split_idx(ds, "train"), split_idx(ds, "val")
stats = fit_stats(X[tr], ch, pos[tr] - lag)
inp = Inputs(X, ch, pos, lag, L, stats, dev)
W = torch.from_numpy(weights_for(Y, cfg, wfn)).to(dev)
R = torch.from_numpy(np.nan_to_num((Y - base[:, None]) / 100.0)).to(dev)
tr_t, va_t = torch.from_numpy(tr).to(dev), torch.from_numpy(va).to(dev)

net = Net(X.shape[1], 10, nc["channels"], nc["hidden"], H, nc["dropout"]).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=nc["lr"], weight_decay=nc["weight_decay"])
bs = nc["batch_size"]
steps = math.ceil(len(tr) / bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=nc["lr"], total_steps=epochs * steps, pct_start=0.1)
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else dict(device_type="cpu", enabled=False)


def wmse(pred, idx):
    w = W[idx]
    return ((pred.float() - R[idx]) ** 2 * w).sum() / w.sum().clamp_min(1e-6)


@torch.no_grad()
def evaluate(idx_all):
    net.eval()
    num = den = 0.0
    for i in range(0, len(idx_all), 4 * bs):
        idx = idx_all[i:i + 4 * bs]
        with torch.autocast(**amp):
            p = net(*inp.batch(idx))
        w = W[idx]
        num += float(((p.float() - R[idx]) ** 2 * w).sum()); den += float(w.sum())
    net.train()
    return num / den * 1e4                              # back to (km/s)^2, TIMSE-weighted


out = Path(a.out) if a.out else sub(cfg, "models", "nn")
out.mkdir(parents=True, exist_ok=True)
tag = a.tag or f"seed{seed}"
hist, best, bad, t_start = [], float("inf"), 0, time.time()
best_state = None
for ep in range(1, epochs + 1):
    t = time.time(); tot = torch.zeros((), device=dev)
    perm = tr_t[torch.randperm(len(tr_t), device=dev)]
    for s in range(steps):
        idx = perm[s * bs:(s + 1) * bs]
        with torch.autocast(**amp):
            p = net(*inp.batch(idx))
        loss = wmse(p, idx)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); tot += loss.detach()
    v = evaluate(va_t)
    hist.append({"epoch": ep, "train_wmse": float(tot) / steps * 1e4, "val_wmse": v, "seconds": time.time() - t,
                 "lr": sched.get_last_lr()[0]})
    print(hist[-1], flush=True)
    if v < best:
        best, bad = v, 0
        best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        torch.save({"state_dict": net.state_dict(), "stats": {k: np.asarray(x) for k, x in stats.items()},
                    "n_tab": X.shape[1], "cfg": nc, "seq_hours": L, "lag": lag, "horizon_h": H, "seed": seed},
                   out / f"{tag}.pt")
    else:
        bad += 1
        if bad >= nc["patience"]:
            print("early stop"); break
json.dump({"seed": seed, "device": str(dev), "best_val_wmse": best, "train_seconds": time.time() - t_start,
           "cfg": nc, "history": hist}, open(out / f"history_{tag}.json", "w"), indent=1)

if a.val_metrics:                                   # validation scores of the best epoch, in km/s
    from swp.eval.metrics import rmse, timse
    net.load_state_dict(best_state); net.eval()
    cad = va[np.isin(pd.to_datetime(np.asarray(ds["t0"])[va], utc=True).hour, [0, 6, 12, 18])]
    preds = []
    with torch.no_grad():
        for i in range(0, len(cad), 8192):
            idx = torch.from_numpy(cad[i:i + 8192]).to(dev)
            with torch.autocast(**amp):
                preds.append(net(*inp.batch(idx)).float().cpu().numpy())
    P = np.concatenate(preds) * 100.0 + base[cad][:, None]
    y = Y[cad]
    res = {"tag": tag, "params": nc, "val_rmse": rmse(y, P), "val_timse": timse(y, P, "all"),
           "val_bias": float(np.nanmean(P - y)), "best_epoch": int(np.argmin([h["val_wmse"] for h in hist]) + 1),
           "epochs_run": len(hist), "train_seconds": time.time() - t_start}
    json.dump(res, open(out / f"{tag}_val.json", "w"), indent=1)
    print(res)
print("saved ->", out)
