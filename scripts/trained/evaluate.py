#!/usr/bin/env python3
"""Stage 3 (CPU): gather all prediction shards and write the metric tables the notebook plots.
Headline metrics use the Benchlab cadence (issue hours in cfg.evaluate.issue_hours_utc) and
score every model on the same (t0, lead) pairs."""
import json

import numpy as np
import pandas as pd
from _common import D, Timer, load_all, load_cfg, parser, run_dir, sub

from swp.eval.metrics import mae, rmse, timse

a = parser(__doc__).parse_args()
cfg = load_cfg(a.config)
ecfg = cfg["evaluate"]
ds, meta, _ = load_all(cfg)
Y = np.asarray(ds["Y"], dtype=np.float64)
t0 = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
split = np.asarray(ds["split"])
H = Y.shape[1]
SPLITS = {v: k for k, v in D.SPLIT_CODES.items()}
ORDER = ["naive", "recurrence27", "trailing27_mean", "blend", "ridge", "xgb", "nn", "ensemble"]

P = {}
with Timer("load predictions"):
    for d in sorted((run_dir(cfg) / "predictions").iterdir()):
        shards = sorted(d.glob("shard_*.parquet"))
        if len(shards) != cfg["predict"]["n_shards"]:
            print(f"skip {d.name}: {len(shards)} shards"); continue
        df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
        assert len(df) == len(Y) and (df.t0.values == t0.values).all(), d.name
        P[d.name] = df[[f"p{k}" for k in range(1, H + 1)]].to_numpy(np.float64)
# simple averages of trained models (no extra training); default: ensemble = mean(ridge, xgb, nn)
for name, members in ecfg.get("ensembles", {"ensemble": ["ridge", "xgb", "nn"]}).items():
    if all(m in P for m in members):
        P[name] = np.mean([P[m] for m in members], axis=0)
        print(f"{name} = mean({', '.join(members)})")
models = [m for m in ORDER if m in P] + [m for m in P if m not in ORDER]
print("models:", models)

cad = np.isin(t0.hour, ecfg["issue_hours_utc"])
common = np.isfinite(Y) & np.all([np.isfinite(P[m]) for m in models], axis=0)
out = sub(cfg, "metrics")


def scores(mask_rows, cols=slice(None)):
    res = {}
    for m in models:
        y = np.where(common[mask_rows][:, cols], Y[mask_rows][:, cols], np.nan)
        p = P[m][mask_rows][:, cols]
        res[m] = {"TIMSE": timse(y, p), "RMSE": rmse(y, p), "MAE": mae(y, p),
                  "bias": float(np.nanmean(p - y)), "n": int(np.isfinite(y).sum())}
    return res


rows = []
for c, name in SPLITS.items():
    s = scores(cad & (split == c))
    for m in models:
        rows.append({"split": name, "model": m, **s[m],
                     "skill_vs_naive": 1 - s[m]["TIMSE"] / s["naive"]["TIMSE"],
                     "skill_vs_blend": 1 - s[m]["TIMSE"] / s["blend"]["TIMSE"]})
overall = pd.DataFrame(rows)
overall.to_csv(out / "overall.csv", index=False)
print(overall[overall.split == "test"].round(3).to_string(index=False))

with Timer("by lead"):
    rows = []
    for c, name in SPLITS.items():
        r = cad & (split == c)
        for k in range(H):
            s = scores(r, slice(k, k + 1))
            rows += [{"split": name, "lead_h": k + 1, "model": m, **s[m]} for m in models]
    pd.DataFrame(rows).to_csv(out / "by_lead.csv", index=False)

with Timer("by year / phase"):
    rows = []
    for y in np.unique(t0.year):
        r = cad & (t0.year == y) & (split >= 0)
        if r.sum() == 0:
            continue
        s = scores(r)
        maj = SPLITS[int(np.bincount(split[r]).argmax())]
        rows += [{"year": int(y), "split": maj, "model": m, **s[m]} for m in models]
    pd.DataFrame(rows).to_csv(out / "by_year.csv", index=False)
    rows = []
    for ph, (y0, y1) in ecfg["phases"].items():
        r = cad & (t0.year >= y0) & (t0.year <= y1) & (split >= 0)
        if r.sum() == 0:
            continue
        s = scores(r)
        rows += [{"phase": ph, "year_start": y0, "year_end": y1, "model": m, **s[m]} for m in models]
    pd.DataFrame(rows).to_csv(out / "by_phase.csv", index=False)

with Timer("by observed speed"):
    bins = ecfg["speed_bins"]
    rows = []
    for c, name in SPLITS.items():
        r = cad & (split == c)
        y = np.where(common[r], Y[r], np.nan)
        b = np.digitize(y, bins) - 1
        for i in range(len(bins) - 1):
            sel = b == i
            for m in models:
                e = P[m][r][sel] - y[sel]
                if e.size:
                    rows.append({"split": name, "bin": f"{bins[i]}-{bins[i + 1]}", "bin_lo": bins[i], "model": m,
                                 "RMSE": float(np.sqrt(np.mean(e ** 2))), "bias": float(e.mean()), "n": int(e.size)})
    pd.DataFrame(rows).to_csv(out / "by_speed.csv", index=False)

with Timer("fast-wind events"):
    thr = ecfg["event_threshold_kms"]
    rows = []
    for c, name in SPLITS.items():
        r = cad & (split == c)
        for lo, hi in [(1, 24), (25, 48), (49, 72)]:
            cols = slice(lo - 1, hi)
            y = Y[r][:, cols]; ok = common[r][:, cols]
            for m in models:
                o, f = y[ok] >= thr, P[m][r][:, cols][ok] >= thr
                tp, fp, fn, tn = (o & f).sum(), (~o & f).sum(), (o & ~f).sum(), (~o & ~f).sum()
                n = tp + fp + fn + tn
                exp = ((tp + fn) * (tp + fp) + (tn + fn) * (tn + fp)) / max(n, 1)
                rows.append({"split": name, "leads": f"{lo}-{hi} h", "model": m, "POD": tp / max(tp + fn, 1),
                             "FAR": fp / max(tp + fp, 1), "HSS": (tp + tn - exp) / max(n - exp, 1e-9),
                             "n_events": int(o.sum())})
    pd.DataFrame(rows).to_csv(out / "events.csv", index=False)

json.dump({"models": models, "n_issue_times_cadence": int(cad.sum()), "threshold_kms": ecfg["event_threshold_kms"]},
          open(out / "meta.json", "w"), indent=1)
print("saved ->", out)
