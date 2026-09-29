#!/usr/bin/env python3
"""Stage 1 (CPU): ridge regression, one model per lead, alpha chosen on validation.
Leads are fitted in parallel with joblib (uses all cores given by Slurm)."""
import json
import os

import joblib
import numpy as np
import pandas as pd
from _common import Timer, load_all, load_cfg, parser, split_idx, sub, weights_for

from swp.models.ridge import RidgeForecaster

a = parser(__doc__).parse_args()
cfg = load_cfg(a.config)
ds, meta, wfn = load_all(cfg)
tr, va = split_idx(ds, "train"), split_idx(ds, "val")
X, Y, base = ds["X_tab"], ds["Y"], ds["base"]
n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
m = RidgeForecaster(cfg["models"]["ridge"]["alphas"], n_jobs=n_jobs)
with Timer(f"fit ridge ({len(tr)} train / {len(va)} val, {n_jobs} jobs)") as t:
    m.fit(np.asarray(X[tr]), np.asarray(Y[tr]), np.asarray(base[tr]), weights_for(np.asarray(Y[tr]), cfg, wfn),
          np.asarray(X[va]), np.asarray(Y[va]), np.asarray(base[va]), weights_for(np.asarray(Y[va]), cfg, wfn))
out = sub(cfg, "models", "ridge")
joblib.dump(m, out / "model.joblib")
pd.DataFrame(m.val_scores_).to_csv(out / "val_scores_by_alpha.csv", index=False)
coef = pd.DataFrame(m.coef_, columns=meta["feature_names"], index=pd.RangeIndex(1, len(m.coef_) + 1, name="lead_h"))
coef.to_csv(out / "coefficients_standardized.csv")
json.dump({"train_seconds": t.dt, "alpha_by_lead": m.alpha_.tolist()}, open(out / "train_log.json", "w"), indent=1)
print("alpha per lead:", dict(zip(*np.unique(m.alpha_, return_counts=True))))
print("saved ->", out)
