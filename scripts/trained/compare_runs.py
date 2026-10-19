#!/usr/bin/env python3
"""Paired comparison of models from different runs on 90-day blocks (protocol F1).

    python scripts/trained/compare_runs.py --ref configs/trained_v3_mse.yaml:ridge \
        --cand configs/trained_v3_mix25.yaml:ensemble configs/trained_v3_mix50.yaml:ridge+nn [--split test]

Targets, issue times and splits come from the reference run's dataset; candidates are joined on
t0, and every model is scored on the same (t0, lead) pairs at the Benchlab issue hours. Prints the
per-candidate result and appends it to $SWP_RESULTS/comparisons.csv. The holdout split is refused
unless --allow-holdout (it stays untouched until F5)."""
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from _common import D, load_cfg, run_dir

from swp.eval.paired import block_table, paired, verdict
from swp.paths import RESULTS


def spec(s):
    path, model = s.rsplit(":", 1)
    return load_cfg(path), model


def load_preds(cfg, model, H):
    """Predictions of one model as a DataFrame indexed by t0. Ensembles are not stored on disk:
    'ensemble' (or a name in cfg.evaluate.ensembles) and 'a+b+c' are rebuilt as the mean of members."""
    ens = cfg.get("evaluate", {}).get("ensembles", {"ensemble": ["ridge", "xgb", "nn"]})
    members = ens.get(model) or (model.split("+") if "+" in model else None)
    if members:
        parts = [load_preds(cfg, m, H) for m in members]
        idx = parts[0].index
        return sum(p.reindex(idx) for p in parts) / len(parts)
    shards = sorted((run_dir(cfg) / "predictions" / model).glob("shard_*.parquet"))
    assert shards, f"no predictions for {cfg['run_name']}:{model}"
    df = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True)
    return df.set_index("t0")[[f"p{k}" for k in range(1, H + 1)]]


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ref", required=True, help="config.yaml:model")
ap.add_argument("--cand", required=True, nargs="+", help="config.yaml:model ...")
ap.add_argument("--split", default="test")
ap.add_argument("--block-days", type=int, default=90)
ap.add_argument("--leads", default=None, help="e.g. 36-72: score only these lead hours")
ap.add_argument("--n-boot", type=int, default=5000)
ap.add_argument("--allow-holdout", action="store_true")
a = ap.parse_args()
if a.split == "holdout" and not a.allow_holdout:
    raise SystemExit("the holdout split is reserved for F5 (use --allow-holdout on purpose)")

rcfg, rmodel = spec(a.ref)
ds, meta = D.load(run_dir(rcfg) / "dataset")
Y = np.asarray(ds["Y"], np.float64)
H = Y.shape[1]
t0 = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
split = np.asarray(ds["split"])
hours = rcfg["evaluate"]["issue_hours_utc"]
rows = np.isin(t0.hour, hours) & (split == D.SPLIT_CODES[a.split])

ref_name = f"{rcfg['run_name']}:{rmodel}"
P = {ref_name: load_preds(rcfg, rmodel, H).reindex(t0).to_numpy(np.float64)}
for c in a.cand:
    ccfg, cmodel = spec(c)
    P[f"{ccfg['run_name']}:{cmodel}"] = load_preds(ccfg, cmodel, H).reindex(t0).to_numpy(np.float64)

if a.leads:
    lo, hi = map(int, a.leads.split("-"))
    Y = Y[:, lo - 1:hi]
    P = {k: v[:, lo - 1:hi] for k, v in P.items()}
table = block_table(Y, P, t0, rows=rows, block_days=a.block_days)
out = []
for name in P:
    if name == ref_name:
        continue
    res = paired(table, name, ref_name, n_boot=a.n_boot)
    out.append({"compared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "split": a.split,
                "block_days": a.block_days, "leads": a.leads or "1-72", **res, "verdict": verdict(res)})
df = pd.DataFrame(out)
cols = ["cand", "ref", "n_blocks", "TIMSE_cand", "TIMSE_ref", "mean_rel", "ci_lo", "ci_hi",
        "frac_blocks_better", "sign_test_p", "verdict"]
print(df[cols].round(4).to_string(index=False))
f = RESULTS / "comparisons.csv"
df.to_csv(f, mode="a", header=not f.exists(), index=False)
print("appended ->", f)
