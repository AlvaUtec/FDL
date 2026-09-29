#!/usr/bin/env python3
"""Stage 1 (GPU if available): XGBoost, one model per lead. The 72 leads are split into
`n_tasks` groups; run one Slurm array task per group (--task = SLURM_ARRAY_TASK_ID)."""
import json
import os
import time

import numpy as np
import pandas as pd
from _common import Timer, load_all, load_cfg, parser, split_idx, sub, weights_for

from swp.models.xgb import device, fit_lead

ap = parser(__doc__)
ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
ap.add_argument("--leads", type=str, default=None, help="override, e.g. '1,24,72'")
a = ap.parse_args()
cfg = load_cfg(a.config)
p = dict(cfg["models"]["xgb"])
n_tasks = p.pop("n_tasks")
H = cfg["dataset"]["horizon_h"]
leads = [int(x) for x in a.leads.split(",")] if a.leads else \
    [int(k) + 1 for k in np.array_split(np.arange(H), n_tasks)[a.task]]
dev = device()
p["nthread"] = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
ds, meta, wfn = load_all(cfg)
tr, va = split_idx(ds, "train"), split_idx(ds, "val")
Xtr, Xva = np.asarray(ds["X_tab"][tr]), np.asarray(ds["X_tab"][va])
btr, bva = np.asarray(ds["base"][tr]), np.asarray(ds["base"][va])
Ytr, Yva = np.asarray(ds["Y"][tr]), np.asarray(ds["Y"][va])
Wtr, Wva = weights_for(Ytr, cfg, wfn), weights_for(Yva, cfg, wfn)
out = sub(cfg, "models", "xgb")
print(f"task {a.task}: leads {leads} on {dev}")
for k in leads:
    t = time.time()
    b = fit_lead(Xtr, Ytr[:, k - 1] - btr, Wtr[:, k - 1], Xva, Yva[:, k - 1] - bva, Wva[:, k - 1], p, dev)
    b.save_model(out / f"lead_{k:02d}.json")
    gain = b.get_score(importance_type="gain")
    names = meta["feature_names"]
    pd.Series({names[int(f[1:])]: v for f, v in gain.items()}, name="gain").to_csv(out / f"importance_lead_{k:02d}.csv")
    log = {"lead": k, "best_iteration": int(b.best_iteration), "best_val_rmse_residual": float(b.best_score),
           "seconds": time.time() - t, "device": dev}
    json.dump(log, open(out / f"log_lead_{k:02d}.json", "w"))
    print(log, flush=True)
