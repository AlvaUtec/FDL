#!/usr/bin/env python3
"""Hyperparameter search, one trial per Slurm array task (--trial = SLURM_ARRAY_TASK_ID).

Trial 0 = the current values in cfg.models.<model> (reference); trial i > 0 = a random draw
(seeded by i) from cfg.hpo.<model>.space. Every trial is scored on the VALIDATION split only,
at the Benchlab issue hours (00/06/12/18 UTC), so the test split stays untouched.

  xgb: trains the leads in cfg.hpo.xgb.leads (e.g. 6, 24, 48, 72) — enough to rank settings
       without fitting all 72 models; CPU or GPU.
  nn : runs scripts/trained/train_nn.py with --override (one seed, all 72 leads).

Output: <run>/hpo/<model>/trial_XXX.json  (params + val_rmse, val_timse, val_bias, ...)
Summarise with scripts/trained/hpo_summary.py.
"""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _common import ROOT, load_all, load_cfg, parser, split_idx, sub, weights_for

from swp.eval.metrics import rmse, timse

ap = parser(__doc__)
ap.add_argument("--model", required=True, choices=["xgb", "nn"])
ap.add_argument("--trial", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
a = ap.parse_args()
cfg = load_cfg(a.config)
hc = cfg["hpo"][a.model]
base_params = dict(cfg["models"][a.model])


def draw(space, trial):
    if trial == 0:
        return {}
    rng = random.Random(1000 + trial)
    return {k: rng.choice(v) for k, v in sorted(space.items())}


override = draw(hc["space"], a.trial)
params = {**base_params, **override}
out = sub(cfg, "hpo", a.model)
dst = out / f"trial_{a.trial:03d}.json"
print(f"{a.model} trial {a.trial}: override {override}", flush=True)
t_start = time.time()

if a.model == "xgb":
    from swp.models.xgb import device, fit_lead
    p = {k: v for k, v in params.items() if k != "n_tasks"}
    p["nthread"] = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    dev = hc.get("device") or device()
    ds, meta, wfn = load_all(cfg)
    tr, va = split_idx(ds, "train"), split_idx(ds, "val")
    Xtr, Xva = np.asarray(ds["X_tab"][tr]), np.asarray(ds["X_tab"][va])
    btr, bva = np.asarray(ds["base"][tr]), np.asarray(ds["base"][va])
    Ytr, Yva = np.asarray(ds["Y"][tr]), np.asarray(ds["Y"][va])
    Wtr, Wva = weights_for(Ytr, cfg, wfn), weights_for(Yva, cfg, wfn)
    cad = np.isin(pd.to_datetime(np.asarray(ds["t0"])[va], utc=True).hour, [0, 6, 12, 18])
    import xgboost as xgb
    dva_cad = xgb.DMatrix(Xva[cad])
    per_lead, ys, ps, ytr_s, ptr_s = [], [], [], [], []
    rng = np.random.default_rng(0)
    tr_sub = rng.choice(len(tr), size=min(len(tr), 50000), replace=False)   # train score on a subsample
    dtr_sub = xgb.DMatrix(Xtr[tr_sub])
    for k in hc["leads"]:
        t = time.time()
        b = fit_lead(Xtr, Ytr[:, k - 1] - btr, Wtr[:, k - 1], Xva, Yva[:, k - 1] - bva, Wva[:, k - 1], p, dev)
        n = int(b.best_iteration) + 1
        pv = bva[cad] + b.predict(dva_cad, iteration_range=(0, n))
        pt = btr[tr_sub] + b.predict(dtr_sub, iteration_range=(0, n))
        yv, yt = Yva[cad, k - 1], Ytr[tr_sub, k - 1]
        ys.append(yv); ps.append(pv); ytr_s.append(yt); ptr_s.append(pt)
        per_lead.append({"lead": k, "best_iteration": n, "val_rmse": rmse(yv, pv), "val_timse": timse(yv, pv, "all"),
                         "train_rmse": rmse(yt, pt), "seconds": time.time() - t})
        print(per_lead[-1], flush=True)
    y, P = np.concatenate(ys), np.concatenate(ps)
    res = {"model": "xgb", "trial": a.trial, "override": override, "params": p, "device": dev,
           "leads": hc["leads"], "val_rmse": rmse(y, P), "val_timse": timse(y, P, "all"),
           "val_bias": float(np.nanmean(P - y)), "train_rmse": rmse(np.concatenate(ytr_s), np.concatenate(ptr_s)),
           "per_lead": per_lead, "seconds": time.time() - t_start}

else:  # nn
    tag = f"trial_{a.trial:03d}"
    cmd = [sys.executable, str(ROOT / "scripts/trained/train_nn.py"), "--config", a.config,
           "--seed", str(hc.get("seed", 0)), "--override", json.dumps(override),
           "--out", str(out / "runs"), "--tag", tag, "--val-metrics"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    r = json.load(open(out / "runs" / f"{tag}_val.json"))
    hist = json.load(open(out / "runs" / f"history_{tag}.json"))["history"]
    bi = r["best_epoch"] - 1
    res = {"model": "nn", "trial": a.trial, "override": override, "params": r["params"],
           "val_rmse": r["val_rmse"], "val_timse": r["val_timse"], "val_bias": r["val_bias"],
           "train_rmse": float(np.sqrt(hist[bi]["train_wmse"])) if cfg.get("loss_weighting") == "none" else None,
           "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "seconds": time.time() - t_start}
    (out / "runs" / f"{tag}.pt").unlink(missing_ok=True)       # checkpoints are not needed after scoring

json.dump(res, open(dst, "w"), indent=1, default=float)
print("saved ->", dst, "| val_rmse", round(res["val_rmse"], 2), "| val_timse", round(res["val_timse"], 1))
