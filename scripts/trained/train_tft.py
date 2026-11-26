#!/usr/bin/env python3
"""Track T (25 Nov): Temporal Fusion Transformer (swp.models.tft), one Slurm array task per seed.

Same dataset, splits, targets and loss as the run of --config (its mixed-loss weights: (1 - loss_mix) + loss_mix *
w_TIMSE(y)); residual vs persistence / 100 km/s; bf16 on CUDA; early stopping on the weighted validation MSE.
Preemption-safe: a checkpoint of the last epoch (model, optimiser, scheduler, history) is written every epoch and
picked up again when the job is requeued. At the end: predictions of every issue time of the dataset as
predictions/tft_s<seed>/shard_000.parquet (km/s; read by load_preds like any other model) and the variable-selection
weights at the issue hours 00/06/12/18 (models/tft/vsn_s<seed>.npz: static per t0, past per t0, future per t0 and
lead, float16).

    python scripts/trained/train_tft.py --config configs/trained_x3h_kmunet_s8_mix_cme.yaml [--seed 0] [--epochs N]
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from _common import D, load_all, load_cfg, parser, split_idx, sub, weights_for

from swp.models import tft as T

DEFAULTS = {"d": 64, "heads": 4, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 512, "epochs": 40,
            "patience": 6, "seeds": [0, 1, 2]}

ap = parser(__doc__)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--override", type=str, default=None, help="JSON dict merged into the TFT settings")
ap.add_argument("--max-train", type=int, default=None, help="smoke tests: at most this many training samples")
a = ap.parse_args()
cfg = load_cfg(a.config)
tc = {**DEFAULTS, **(cfg.get("models", {}).get("tft") or {}), **(json.loads(a.override) if a.override else {})}
seed = a.seed if a.seed is not None else tc["seeds"][int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))]
epochs = a.epochs or tc["epochs"]
torch.manual_seed(seed); np.random.seed(seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
print(f"seed={seed} device={dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''} settings {tc}", flush=True)

ds, meta, wfn = load_all(cfg)
lag, L, H = meta["availability_lag_h"], cfg["dataset"]["seq_hours"], meta["horizon_h"]
assert L % T.PATCH == 0, "seq_hours must be a multiple of 6"
X, Y, base, pos, ch = (np.asarray(ds[k]) for k in ("X_tab", "Y", "base", "pos", "channels"))
t0 = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
names = meta["feature_names"]
groups, F = T.layout(names)
tr, va = split_idx(ds, "train"), split_idx(ds, "val")
if a.max_train:
    tr = tr[np.linspace(0, len(tr) - 1, min(a.max_train, len(tr))).round().astype(int)]
print(f"samples {len(X)} (" + ", ".join(f"{k} {int((np.asarray(ds['split']) == c).sum())}" for k, c in D.SPLIT_CODES.items())
      + f"; train used {len(tr)}); {len(names)} columns -> {len(groups)} static variables, "
      f"{'no' if F is None else len(T.CME_FUTURE)} CME future variables + {len(T.CALENDAR)} calendar", flush=True)
stats = T.fit_stats(X[tr], ch, pos[tr] - lag)
inp = T.Inputs(X, groups, F, ch, pos, lag, L, t0.as_unit("ns").asi8, stats, dev, H)
stats["fscale"] = inp.fscale
Wt = torch.from_numpy(weights_for(Y, cfg, wfn)).to(dev)
R = torch.from_numpy(np.nan_to_num((Y - base[:, None]) / 100.0)).to(dev)
tr_t, va_t = torch.from_numpy(tr).to(dev), torch.from_numpy(va).to(dev)

net = T.TFT([len(g) for g in groups.values()], inp.n_future, H=H, d=tc["d"], heads=tc["heads"], dropout=tc["dropout"],
            seq_steps=L // T.PATCH).to(dev)
print(f"parameters: {T.n_params(net):,}", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
bs = tc["batch_size"]
steps = math.ceil(len(tr) / bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=epochs * steps, pct_start=0.1)
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else dict(device_type="cpu", enabled=False)
out = sub(cfg, "models", "tft")
out.mkdir(parents=True, exist_ok=True)
tag = f"s{seed}"
ck = out / f"last_{tag}.pt"


def wmse(p, idx):
    w = Wt[idx]
    return ((p.float() - R[idx]) ** 2 * w).sum() / w.sum().clamp_min(1e-6)


@torch.no_grad()
def evaluate(idx_all):
    net.eval()
    num = den = 0.0
    for i in range(0, len(idx_all), 4 * bs):
        idx = idx_all[i:i + 4 * bs]
        with torch.autocast(**amp):
            p = net(*inp.batch(idx))
        w = Wt[idx]
        num += float(((p.float() - R[idx]) ** 2 * w).sum()); den += float(w.sum())
    net.train()
    return num / den * 1e4


hist, best, bad, ep0 = [], float("inf"), 0, 1
if ck.exists():                                           # requeued: continue where the last epoch ended
    st = torch.load(ck, map_location=dev, weights_only=False)
    net.load_state_dict(st["state_dict"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    hist, best, bad, ep0 = st["hist"], st["best"], st["bad"], st["epoch"] + 1
    torch.set_rng_state(st["rng"])
    print(f"resumed from {ck} at epoch {ep0} (best {best:.1f})", flush=True)
t_start = time.time()
for ep in range(ep0, epochs + 1):
    if bad >= tc["patience"]:
        break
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
    hist.append({"epoch": ep, "train_wmse": float(tot) / steps * 1e4, "val_wmse": v, "seconds": round(time.time() - t, 1)})
    print(hist[-1], flush=True)
    if v < best:
        best, bad = v, 0
        torch.save({"state_dict": net.state_dict(), "stats": {k: np.asarray(x) for k, x in stats.items()},
                    "groups": {g: list(map(int, ix)) for g, ix in groups.items()},
                    "future_index": None if F is None else F.tolist(), "settings": tc, "seq_hours": L, "lag": lag,
                    "horizon_h": H, "seed": seed, "feature_names": names}, out / f"best_{tag}.pt")
    else:
        bad += 1
    torch.save({"state_dict": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": hist,
                "best": best, "bad": bad, "epoch": ep, "rng": torch.get_rng_state()}, ck)
if bad >= tc["patience"]:
    print("early stop", flush=True)
json.dump({"seed": seed, "best_val_wmse": best, "history": hist, "settings": tc, "train_seconds": time.time() - t_start,
           "static_variables": list(groups), "future_variables": T.future_names(F is not None)},
          open(out / f"history_{tag}.json", "w"), indent=1)

# ---------------------------------------------------------------- predictions + variable-selection weights
net.load_state_dict(torch.load(out / f"best_{tag}.pt", map_location=dev, weights_only=False)["state_dict"])
net.eval()
cad = np.isin(t0.hour, cfg["evaluate"]["issue_hours_utc"])
P, ws, wp, wf = [], [], [], []
t = time.time()
with torch.no_grad():
    for i in range(0, len(X), 4096):
        idx = torch.arange(i, min(i + 4096, len(X)), device=dev)
        with torch.autocast(**amp):
            p, w = net(*inp.batch(idx), weights=True)
        P.append(p.float().cpu().numpy())
        keep = torch.from_numpy(cad[i:i + 4096]).to(dev)
        ws.append(w["static"][keep].float().cpu().numpy()); wp.append(w["past"][keep].float().cpu().numpy())
        wf.append(w["future"][keep].float().cpu().numpy())
P = np.concatenate(P) * 100.0 + base[:, None]
print(f"predicted {len(P)} issue times in {time.time() - t:.0f} s", flush=True)
pd_dir = sub(cfg, "predictions", f"tft_{tag}")
pd_dir.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(P.astype(np.float32), columns=[f"p{k}" for k in range(1, H + 1)])
df.insert(0, "split", np.asarray(ds["split"]))
df.insert(0, "t0", t0)
df.to_parquet(pd_dir / "shard_000.parquet", index=False)
np.savez_compressed(out / f"vsn_{tag}.npz", t0=t0[cad].as_unit("ns").asi8, static=np.concatenate(ws).astype(np.float16),
                    past=np.concatenate(wp).astype(np.float16), future=np.concatenate(wf).astype(np.float16),
                    static_names=np.asarray(list(groups)), past_names=np.asarray(T.CHANNELS),
                    future_names=np.asarray(T.future_names(F is not None)))
print("saved ->", out, "and", pd_dir, flush=True)
