#!/usr/bin/env python3
"""Collect the HPO trials of a run, rank them on validation, and write the tuned
hyperparameters to configs/tuned/<run_name>_best.yaml (used by the v3 configs via models_file).

Ranking metric: cfg.hpo.select_by (val_rmse or val_timse). Trial 0 is the current setting, so
the table shows directly how much the search gained. Ridge is not searched by trials: its alpha
grid is simply widened (cfg.hpo.ridge_alphas) and chosen per lead on validation as before."""
import json

import pandas as pd
import yaml
from _common import ROOT, load_cfg, parser, run_dir, sub

ap = parser(__doc__)
ap.add_argument("--out", default=None, help="tuned YAML (default: configs/tuned/<run_name>_best.yaml)")
a = ap.parse_args()
cfg = load_cfg(a.config)
key = cfg["hpo"].get("select_by", "val_rmse")
tuned = {"ridge": {"alphas": cfg["hpo"]["ridge_alphas"]}}
lines = [f"# HPO summary for run {cfg['run_name']} (ranked by {key}, validation split)"]

for model in ["xgb", "nn"]:
    files = sorted((run_dir(cfg) / "hpo" / model).glob("trial_*.json"))
    if not files:
        print(f"{model}: no trials found"); continue
    rows, params = [], {}
    for f in files:
        r = json.load(open(f))
        params[r["trial"]] = {k: v for k, v in r["params"].items() if k in cfg["hpo"][model]["space"]}
        rows.append({"trial": r["trial"], "val_rmse": r["val_rmse"], "val_timse": r["val_timse"],
                     "val_bias": r["val_bias"], "train_rmse": r.get("train_rmse"), "minutes": r["seconds"] / 60,
                     **{f"p_{k}": v for k, v in r["params"].items() if k in cfg["hpo"][model]["space"]}})
    df = pd.DataFrame(rows).sort_values(key).reset_index(drop=True)
    df.to_csv(sub(cfg, "hpo") / f"summary_{model}.csv", index=False)
    ref = df[df.trial == 0]
    best = df.iloc[0]
    print(f"\n=== {model}: {len(df)} trials (expected {cfg['hpo'][model]['n_trials']})")
    print(df.head(8).round(3).to_string(index=False))
    if len(ref):
        gain = 1 - best[key] / ref[key].iloc[0]
        print(f"best trial {int(best.trial)}: {key} {best[key]:.2f} vs current {ref[key].iloc[0]:.2f} ({gain:.1%} better)")
        lines.append(f"# {model}: best trial {int(best.trial)} {key}={best[key]:.2f} vs current {ref[key].iloc[0]:.2f}")
    tuned[model] = params[int(best.trial)]              # exact values from the trial file (keeps ints)

dst = ROOT / (a.out or f"configs/tuned/{cfg['run_name']}_best.yaml")
dst.parent.mkdir(parents=True, exist_ok=True)
with open(dst, "w") as f:
    f.write("\n".join(lines) + "\n")
    yaml.safe_dump({"models": tuned}, f, sort_keys=False)
print("\nwrote", dst)
print(open(dst).read())
