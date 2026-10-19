#!/usr/bin/env python3
"""Stage 3 (CPU): gather all prediction shards and write the metric tables the notebook plots.
Headline metrics use the Benchlab cadence (issue hours in cfg.evaluate.issue_hours_utc) and
score every model on the same (t0, lead) pairs.

TIMSE columns: TIMSE = pre-19-Oct hypothesis (every observation a threshold, kept so old tables
stay comparable); TIMSE_u = official definition (unique thresholds) pooled over the split;
TIMSE_90d = official definition on 90-day blocks, averaged = what the live window measures and
the number used for model selection. metrics/blocks.csv holds the per-block values,
metrics/paired.csv the paired comparison of every model against the references
(cfg.evaluate.paired_refs, default blend), and $SWP_RESULTS/leaderboard.csv collects one row
per (run, model, split) across runs. The holdout split is skipped unless report_holdout: true."""
import json
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from _common import D, ROOT, Timer, load_all, load_cfg, parser, run_dir, sub

from swp.eval.metrics import mae, rmse, timse
from swp.eval.paired import block_table, paired, verdict
from swp.paths import RESULTS

a = parser(__doc__).parse_args()
cfg = load_cfg(a.config)
ecfg = cfg["evaluate"]
ds, meta, _ = load_all(cfg)
Y = np.asarray(ds["Y"], dtype=np.float64)
t0 = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
split = np.asarray(ds["split"])
H = Y.shape[1]
SPLITS = {v: k for k, v in D.SPLIT_CODES.items()
          if k != "holdout" or ecfg.get("report_holdout", False)}
VISIBLE = np.isin(split, list(SPLITS))          # rows any table may use (holdout hidden)
BLOCK_DAYS = ecfg.get("block_days", 90)
REFS = ecfg.get("paired_refs", ["blend"])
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
        res[m] = {"TIMSE": timse(y, p, "all"), "TIMSE_u": timse(y, p, "unique"), "RMSE": rmse(y, p), "MAE": mae(y, p),
                  "bias": float(np.nanmean(p - y)), "n": int(np.isfinite(y).sum())}
    return res


with Timer(f"{BLOCK_DAYS}-day blocks + paired comparison"):
    btabs, prows = [], []
    for c, name in SPLITS.items():
        bt = block_table(Y, P, t0, rows=cad & (split == c), block_days=BLOCK_DAYS)
        bt.insert(0, "split", name)
        btabs.append(bt)
        for ref in [r for r in REFS if r in P]:
            for m in models:
                if m != ref:
                    res = paired(bt, m, ref)
                    prows.append({"split": name, **res, "verdict": verdict(res)})
    blocks = pd.concat(btabs, ignore_index=True)
    blocks.to_csv(out / "blocks.csv", index=False)
    paired_df = pd.DataFrame(prows)
    paired_df.to_csv(out / "paired.csv", index=False)
t90 = blocks.groupby(["split", "model"]).agg(TIMSE_90d=("TIMSE", "mean"), n_blocks=("TIMSE", "size"))

rows = []
for c, name in SPLITS.items():
    s = scores(cad & (split == c))
    for m in models:
        k = (name, m)
        rows.append({"split": name, "model": m, **s[m],
                     "TIMSE_90d": t90.TIMSE_90d.get(k, np.nan), "n_blocks": int(t90.n_blocks.get(k, 0)),
                     "skill_vs_naive": 1 - s[m]["TIMSE"] / s["naive"]["TIMSE"],
                     "skill_vs_blend": 1 - s[m]["TIMSE"] / s["blend"]["TIMSE"],
                     "skill90_vs_blend": 1 - t90.TIMSE_90d.get(k, np.nan) / t90.TIMSE_90d.get((name, "blend"), np.nan)})
overall = pd.DataFrame(rows)
overall.to_csv(out / "overall.csv", index=False)
print(overall[overall.split == "test"].round(3).to_string(index=False))
if len(paired_df):
    cols = ["split", "cand", "ref", "n_blocks", "mean_rel", "ci_lo", "ci_hi", "frac_blocks_better", "verdict"]
    print(paired_df[paired_df.split == "test"][cols].round(4).to_string(index=False))

# cross-run leaderboard (one row per run/model/split, latest evaluation wins)
try:
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True, timeout=10).stdout.strip()
except Exception:  # noqa: BLE001
    commit = ""
lb_rows = []
for _, r in overall.iterrows():
    pr = paired_df[(paired_df.split == r.split) & (paired_df.cand == r.model) & (paired_df.ref == REFS[0])] \
        if len(paired_df) else pd.DataFrame()
    pr = pr.iloc[0] if len(pr) else {}
    lb_rows.append({"evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "commit": commit,
                    "source": cfg["data"]["source"], "run": cfg["run_name"], "config": a.config,
                    "model": r.model, "split": r.split, "TIMSE_90d": r.TIMSE_90d, "n_blocks": r.n_blocks,
                    "TIMSE_u": r.TIMSE_u, "TIMSE_legacy": r.TIMSE, "RMSE": r.RMSE, "bias": r.bias,
                    "ref": REFS[0], "rel_vs_ref": pr.get("mean_rel", np.nan), "ci_lo": pr.get("ci_lo", np.nan),
                    "ci_hi": pr.get("ci_hi", np.nan), "frac_blocks_better": pr.get("frac_blocks_better", np.nan),
                    "verdict": pr.get("verdict", "")})
lb_file = RESULTS / "leaderboard.csv"
lb = pd.DataFrame(lb_rows)
if lb_file.exists():
    old = pd.read_csv(lb_file)
    key = ["source", "run", "model", "split"]
    old = old[~old.set_index(key).index.isin(lb.set_index(key).index)]
    lb = pd.concat([old, lb], ignore_index=True)
lb.sort_values(["split", "TIMSE_90d"]).to_csv(lb_file, index=False)
print("leaderboard ->", lb_file)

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
        r = cad & (t0.year == y) & VISIBLE
        if r.sum() == 0:
            continue
        s = scores(r)
        maj = SPLITS[int(np.bincount(split[r]).argmax())]
        rows += [{"year": int(y), "split": maj, "model": m, **s[m]} for m in models]
    pd.DataFrame(rows).to_csv(out / "by_year.csv", index=False)
    rows = []
    for ph, (y0, y1) in ecfg["phases"].items():
        r = cad & (t0.year >= y0) & (t0.year <= y1) & VISIBLE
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

json.dump({"models": models, "n_issue_times_cadence": int(cad.sum()), "threshold_kms": ecfg["event_threshold_kms"],
           "block_days": BLOCK_DAYS, "paired_refs": REFS, "splits_reported": list(SPLITS.values())},
          open(out / "meta.json", "w"), indent=1)
print("saved ->", out)
