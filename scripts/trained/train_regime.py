#!/usr/bin/env python3
"""X3e-2 (25 Oct): regime submodel for fast wind, one detector and one expert per lead.

Every model so far underestimates fast wind (bias about -190 km/s at V >= 700), where TIMSE weighs the
most: when an arrival is uncertain the regression goes half way. Two pieces per lead, on the dataset of
--config (default the image Ridge of the candidate, x3h_kmunet: in-situ + compression + coronal holes):
  detector  XGBoost classifier, p = P(V(t0 + h) >= --thr), early stopping on the validation log loss
  expert    Ridge on the residual vs persistence, trained only where V(t0 + h) >= --expert-thr (TIMSE
            weights, alpha on the validation rows of the same regime): the speed GIVEN fast wind
Saved as predictions "regime_p" (p, 0-1) and "regime_expert" (km/s) of that run, for
blend_runs.py --regime, which uses  y' = blend + lambda * p * (expert - blend)  with lambda per lead
band chosen on validation (lambda = 0: no change; 1: the mixture (1 - p) blend + p expert).
Prints the detector skill (AUC, Brier vs climatology) on validation and test.
Models are saved for live use (26 Oct, X7 / container): models/regime/detector_lead_XX.json (XGBoost, with
the best iteration stored as attribute) and models/regime/expert.npz (per-lead Ridge as plain arrays: median,
mean and sd of the preprocessing, coefficients, intercepts; no sklearn pickle). swp.live.models.Regime loads
them and reproduces regime_p / regime_expert exactly.

    python scripts/trained/train_regime.py --config configs/trained_x3h_kmunet.yaml
Slow regime (4 Nov, --below): the mirror image for the upward bias with slow wind. Detector p = P(V < --thr),
expert trained only where V <= --expert-thr; saved as models/regime_slow/ and predictions "regime_slow_p" /
"regime_slow_expert" (same file formats, so swp.live.models.Regime loads it from that directory):
    python scripts/trained/train_regime.py --config configs/trained_x3h_kmunet_s8.yaml --below --thr 400 --expert-thr 450
"""
import json
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from _common import D, load_all, load_cfg, parser, split_idx, sub, weights_for

from swp.models.ridge import Preproc
from swp.models.xgb import device

ap = parser(__doc__)
ap.add_argument("--thr", type=float, default=550.0, help="fast wind for the detector (km/s)")
ap.add_argument("--expert-thr", type=float, default=500.0, help="rows used to train the expert (km/s)")
ap.add_argument("--leads", default=None, help="subset for a quick test, e.g. '12,48'")
ap.add_argument("--below", action="store_true", help="slow regime: detector V < thr, expert on V <= expert-thr")
a = ap.parse_args()
cfg = load_cfg(a.config)
ds, meta, wfn = load_all(cfg)
X = np.asarray(ds["X_tab"], np.float32)
Y = np.asarray(ds["Y"], np.float64)
base = np.asarray(ds["base"], np.float64)
N, H = Y.shape
tr, va = split_idx(ds, "train"), split_idx(ds, "val")
W = weights_for(Y, cfg, wfn)
dev = device()
nthread = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
leads = [int(x) for x in a.leads.split(",")] if a.leads else list(range(1, H + 1))
P = np.full((N, H), np.nan, np.float32)
E = np.full((N, H), np.nan, np.float32)
dall = xgb.DMatrix(X, nthread=nthread)
params = {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "device": dev,
          "max_depth": 5, "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 20,
          "nthread": nthread}
alphas = cfg["models"]["ridge"]["alphas"]
logs = []
NAME = "regime_slow" if a.below else "regime"
event = (lambda v: v < a.thr) if a.below else (lambda v: v >= a.thr)
in_expert = (lambda v: v <= a.expert_thr) if a.below else (lambda v: v >= a.expert_thr)
out = sub(cfg, "models", NAME)
F = X.shape[1]
EXP = {"med": np.full((H, F), np.nan, np.float64), "mu": np.full((H, F), np.nan, np.float64),
       "sd": np.full((H, F), np.nan, np.float64), "coef": np.zeros((H, F), np.float64),
       "intercept": np.zeros(H, np.float64), "alpha": np.full(H, np.nan)}
print(f"{NAME} submodel: {len(leads)} leads, detector V {'<' if a.below else '>='} {a.thr:.0f}, expert on V "
      f"{'<=' if a.below else '>='} {a.expert_thr:.0f}, "
      f"device {dev}, train {len(tr)} / val {len(va)} rows", flush=True)
for k in leads:
    t = time.time()
    y = Y[:, k - 1]
    mtr, mva = tr[np.isfinite(y[tr])], va[np.isfinite(y[va])]
    dtr = xgb.QuantileDMatrix(X[mtr], event(y[mtr]).astype(np.float32), nthread=nthread)
    dva = xgb.QuantileDMatrix(X[mva], event(y[mva]).astype(np.float32), ref=dtr, nthread=nthread)
    b = xgb.train(params, dtr, num_boost_round=2000, evals=[(dva, "val")], early_stopping_rounds=100,
                  verbose_eval=False)
    P[:, k - 1] = b.predict(dall, iteration_range=(0, b.best_iteration + 1))
    b.set_attr(best_iteration=str(b.best_iteration))
    b.save_model(out / f"detector_lead_{k:02d}.json")
    # expert: Ridge on the fast-wind rows only
    etr, eva = mtr[in_expert(y[mtr])], mva[in_expert(y[mva])]
    pre = Preproc().fit(X[etr])
    Ztr, Zva = pre.transform(X[etr]), pre.transform(X[eva])
    rtr = y[etr] - base[etr]
    best = None
    for al in alphas:
        m = Ridge(alpha=al).fit(Ztr, rtr, sample_weight=W[etr, k - 1])
        err = np.average((base[eva] + m.predict(Zva) - y[eva]) ** 2, weights=W[eva, k - 1]) if len(eva) else 0.0
        if best is None or err < best[0]:
            best = (err, al, m)
    E[:, k - 1] = base + best[2].predict(pre.transform(X))
    EXP["med"][k - 1], EXP["mu"][k - 1], EXP["sd"][k - 1] = pre.med, pre.mu, pre.sd
    EXP["coef"][k - 1], EXP["intercept"][k - 1], EXP["alpha"][k - 1] = best[2].coef_, best[2].intercept_, best[1]
    logs.append({"lead": k, "best_iteration": int(b.best_iteration), "val_logloss": float(b.best_score),
                 "expert_alpha": best[1], "n_expert_train": int(len(etr)), "pos_rate_train": float(event(y[mtr]).mean()),
                 "seconds": round(time.time() - t, 1)})
    print(logs[-1], flush=True)

# skill of the detector at the Benchlab issue hours
t0 = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
split = np.asarray(ds["split"])
cad = np.isin(t0.hour, cfg["evaluate"]["issue_hours_utc"])
print("\ndetector skill (AUC; Brier score vs climatology of the train split):")
rows = []
for name in ("val", "test"):
    s = cad & (split == D.SPLIT_CODES[name])
    for k in [x for x in (6, 12, 24, 36, 48, 60, 72) if x in leads]:
        y = Y[s, k - 1]
        m = np.isfinite(y)
        lab, p = event(y[m]).astype(float), P[s, k - 1][m]
        clim = float(event(Y[tr, k - 1][np.isfinite(Y[tr, k - 1])]).mean())
        auc = roc_auc_score(lab, p) if 0 < lab.mean() < 1 else np.nan
        rows.append({"split": name, "lead": k, "pos_rate": lab.mean(), "AUC": auc, "Brier": np.mean((p - lab) ** 2),
                     "Brier_clim": np.mean((clim - lab) ** 2)})
R = pd.DataFrame(rows)
R["BSS"] = 1 - R.Brier / R.Brier_clim
print(R.round(3).to_string(index=False))
meta_cols = {"t0": t0, "split": split}
for name, A in ((f"{NAME}_p", P), (f"{NAME}_expert", E)):
    df = pd.DataFrame({**meta_cols, **{f"p{k}": A[:, k - 1] for k in range(1, H + 1)}})
    f = sub(cfg, "predictions", name) / "shard_000.parquet"
    df.to_parquet(f, index=False)
    print("wrote", f)
np.savez(out / "expert.npz", **EXP)
json.dump({"thr": a.thr, "expert_thr": a.expert_thr, "below": a.below, "feature_names": meta["feature_names"], "leads": logs}, open(out / "log.json", "w"), indent=1)
R.to_csv(out / "detector_skill.csv", index=False)
print("->", out)
