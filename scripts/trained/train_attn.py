#!/usr/bin/env python3
"""X5c (GPU): two-stage training of the attention forecaster (src/swp/models/attn.py), one seed.

Stage 1: in-situ tokens only (image tokens masked), train split (2000-2016 as v4), early stopping on
         the TIMSE-weighted validation MSE -> models/attn/attn1_seed<k>.pt (model name "attn1").
Stage 2: image tokens on, training rows with images (2010-05 -> 2016); for `freeze_epochs` only the
         image embeddings learn (the in-situ part keeps what it learned from 17 years), then all
         parameters with the smaller lr2 -> models/attn/attn2_seed<k>.pt (model name "attn").
Same loss as the NN: residual vs persistence / 100 km/s, weights from the official TIMSE.

    python scripts/trained/train_attn.py --config configs/trained_x5c_attn.yaml --seed 0
    python scripts/trained/train_attn.py --config ... --seed 0 --epochs 2      # smoke test
"""
import json
import math
import os
import time

import numpy as np
import torch
from _common import load_all, load_cfg, parser, split_idx, sub, weights_for

from swp.features.aia import GLOBAL
from swp.models.attn import AttnInputs, AttnNet, fit_stats, split_columns

ap = parser(__doc__)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, default=None, help="override both stages (smoke tests)")
a = ap.parse_args()
cfg = load_cfg(a.config)
mc = dict(cfg["models"]["attn"])
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
print(f"seed={a.seed} device={dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''}", flush=True)

ds, meta, wfn = load_all(cfg)
lag, L, H = meta["availability_lag_h"], cfg["dataset"]["seq_hours"], meta["horizon_h"]
X, Y, base, pos, chn = (np.asarray(ds[k]) for k in ("X_tab", "Y", "base", "pos", "channels"))
names = list(meta["feature_names"])
exs = cfg.get("aia", {}).get("extractors", [])
cols = split_columns(names, exs, GLOBAL)
tab, chcols, offsets, glob, avail = cols
print(f"tokens: tab {len(tab)} cols, ch {len(offsets)} offsets x {len(exs)} extractors, glob {len(glob)} cols, "
      f"aia_available {'yes' if avail is not None else 'no'}", flush=True)
tr, va = split_idx(ds, "train"), split_idx(ds, "val")
img_all = np.isfinite(X[:, avail]) & (X[:, avail] > 0.5) if avail is not None else np.ones(len(X), bool)
stats = fit_stats(X, chn, pos[tr] - lag, cols, tr[img_all[tr]])
inp = AttnInputs(X, chn, pos, lag, L, cols, stats, dev)
W = torch.from_numpy(weights_for(Y, cfg, wfn)).to(dev)
R = torch.from_numpy(np.nan_to_num((Y - base[:, None]) / 100.0)).to(dev)
net = AttnNet(len(tab), len(glob), len(exs), len(offsets), 10, L, H, mc["d_model"], mc["heads"], mc["enc_layers"],
              mc["dec_layers"], mc["ff"], mc["dropout"]).to(dev)
print(f"parameters: {sum(p.numel() for p in net.parameters()):,}", flush=True)
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else dict(device_type="cpu", enabled=False)
bs = mc["batch_size"]
out = sub(cfg, "models", "attn")
hist = {"seed": a.seed, "device": str(dev), "stages": {}}


def wmse(p, idx):
    w = W[idx]
    return ((p.float() - R[idx]) ** 2 * w).sum() / w.sum().clamp_min(1e-6)


@torch.no_grad()
def evaluate(idx_all, images):
    net.eval()
    num = den = 0.0
    for i in range(0, len(idx_all), 4 * bs):
        idx = idx_all[i:i + 4 * bs]
        with torch.autocast(**amp):
            p = net(*inp.batch(idx, images))
        w = W[idx]
        num += float(((p.float() - R[idx]) ** 2 * w).sum()); den += float(w.sum())
    net.train()
    return num / den * 1e4


def run_stage(name, rows, images, epochs, lr, freeze_epochs=0):
    rows_t = torch.from_numpy(rows).to(dev)
    va_t = torch.from_numpy(va).to(dev)
    steps = math.ceil(len(rows) / bs)
    best, bad, best_state, h = float("inf"), 0, None, []
    t0 = time.time()
    phases = [(freeze_epochs, True), (epochs - freeze_epochs, False)] if freeze_epochs else [(epochs, False)]
    ep = 0
    for n_ep, frozen in phases:
        if n_ep <= 0:
            continue
        img_ids = {id(p) for p in net.image_params}
        for p in net.parameters():
            p.requires_grad_(not frozen or id(p) in img_ids)
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr * (3 if frozen else 1), weight_decay=mc["weight_decay"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * (3 if frozen else 1), total_steps=n_ep * steps,
                                                    pct_start=0.1)
        bad = 0
        for _ in range(n_ep):
            ep += 1
            t = time.time(); tot = torch.zeros((), device=dev)
            perm = rows_t[torch.randperm(len(rows_t), device=dev)]
            for s in range(steps):
                idx = perm[s * bs:(s + 1) * bs]
                with torch.autocast(**amp):
                    p = net(*inp.batch(idx, images))
                loss = wmse(p, idx)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); tot += loss.detach()
            v = evaluate(va_t, images)
            h.append({"epoch": ep, "frozen": frozen, "train_wmse": float(tot) / steps * 1e4, "val_wmse": v,
                      "seconds": time.time() - t})
            print(name, h[-1], flush=True)
            if v < best:
                best, bad = v, 0
                best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= mc["patience"] and not frozen:
                    print(name, "early stop", flush=True)
                    break
    for p in net.parameters():
        p.requires_grad_(True)
    net.load_state_dict(best_state)
    hist["stages"][name] = {"best_val_wmse": best, "seconds": time.time() - t0, "history": h,
                            "train_rows": int(len(rows))}
    return best


def save(tag, images):
    torch.save({"state_dict": net.state_dict(), "stats": {k: np.asarray(x) for k, x in stats.items()},
                "cols": {"tab": tab, "ch": chcols.tolist(), "offsets": offsets, "glob": glob, "avail": avail},
                "dims": {"n_tab": len(tab), "n_glob": len(glob), "n_ch_feat": len(exs), "n_offsets": len(offsets)},
                "cfg": mc, "seq_hours": L, "lag": lag, "horizon_h": H, "seed": a.seed, "images": images,
                "extractors": exs}, out / f"{tag}_seed{a.seed}.pt")


e1 = a.epochs or mc["epochs1"]
e2 = a.epochs or mc["epochs2"]
fz = min(mc.get("freeze_epochs", 0), max(e2 - 1, 0))
run_stage("stage1", tr, False, e1, mc["lr1"])
save("attn1", False)
tr_img = tr[img_all[tr]]
print(f"stage 2: {len(tr_img)} training rows with images (of {len(tr)})", flush=True)
if len(tr_img) == 0:
    raise SystemExit("stage 2: too few training rows with images (check aia_available / the train split)")
run_stage("stage2", tr_img, True, e2, mc["lr2"], fz)
save("attn2", True)
json.dump(hist, open(out / f"history_attn_seed{a.seed}.json", "w"), indent=1)
print("saved ->", out)
