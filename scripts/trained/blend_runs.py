#!/usr/bin/env python3
"""Blend two runs' forecasts, w * A + (1 - w) * B, with w chosen on the validation split (Exp X3, 24 Oct).

A is the reference (e.g. the v4 in-situ ensemble trained from 2000), B the candidate (e.g. the
2010-2016 Ridge with coronal-hole features). The weight is picked by TIMSE_90d on validation
(2017-04 -> 2020, shared by both runs), either one weight for all leads or one per lead band, and the
blend is then compared on the test blocks with the paired protocol (F1) against A and against B.

    python scripts/trained/blend_runs.py --a configs/trained_v4_insitu.yaml:ensemble \
        --b configs/trained_x3_kmunet.yaml:ridge [--bands 1-24,25-48,49-72] [--leads 36-72]

Targets, issue times and splits come from A's dataset (the runs share val / test / holdout dates).
The holdout is only scored with --holdout (the one-time check of a candidate chosen beforehand). Appends the test comparisons to $SWP_RESULTS/comparisons.csv.
Note: B's Ridge alpha was also chosen on this validation split (mild reuse, same for every w).
"""
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from _common import D, load_cfg, run_dir

from swp.eval.paired import block_table, paired, verdict
from swp.paths import RESULTS


def load_preds(cfg, model, H):
    """Same as compare_runs.load_preds (that script runs on import): 'ensemble' / 'a+b' = mean of members."""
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


def spec(s):
    path, model = s.rsplit(":", 1)
    cfg = load_cfg(path)
    return cfg, model, f"{cfg['run_name']}:{model}"


def timse90(Y, P, t0, rows, block_days):
    """Mean over blocks of the per-block TIMSE for each named prediction (same pairs for all)."""
    tab = block_table(Y, P, t0, rows=rows, block_days=block_days)
    return tab.groupby("model").TIMSE.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="reference config.yaml:model")
    ap.add_argument("--b", required=True, help="candidate config.yaml:model")
    ap.add_argument("--grid", type=float, default=0.05, help="step of the weight grid on [0, 1]")
    ap.add_argument("--bands", default="1-24,25-48,49-72", help="lead bands with their own weight ('' = one weight)")
    ap.add_argument("--leads", default=None, help="also report the test comparison on these leads, e.g. 36-72")
    ap.add_argument("--block-days", type=int, default=90)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--holdout", action="store_true",
                    help="also score the holdout split (2025-07 ->) with the SAME validation weights: the one-time "
                         "check of a pre-chosen candidate (F5). Never use it to choose between candidates.")
    a = ap.parse_args()

    acfg, amodel, aname = spec(a.a)
    bcfg, bmodel, bname = spec(a.b)
    ds, _ = D.load(run_dir(acfg) / "dataset")
    Y = np.asarray(ds["Y"], np.float64)
    H = Y.shape[1]
    t0 = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
    split = np.asarray(ds["split"])
    cad = np.isin(t0.hour, acfg["evaluate"]["issue_hours_utc"])
    val = cad & (split == D.SPLIT_CODES["val"])
    A = load_preds(acfg, amodel, H).reindex(t0).to_numpy(np.float64)
    B = load_preds(bcfg, bmodel, H).reindex(t0).to_numpy(np.float64)
    both = np.isfinite(A) & np.isfinite(B)
    A, B = np.where(both, A, np.nan), np.where(both, B, np.nan)       # identical pairs for every blend
    ws = np.round(np.arange(0, 1 + 1e-9, a.grid), 4)

    bands = [(1, H)] if not a.bands else [tuple(map(int, s.split("-"))) for s in a.bands.split(",")]
    W = np.zeros(H)
    print(f"A = {aname}   B = {bname}   blend = w * A + (1 - w) * B, w chosen on validation")
    for lo, hi in bands:
        sl = slice(lo - 1, hi)
        P = {f"w={w:.2f}": w * A[:, sl] + (1 - w) * B[:, sl] for w in ws}
        s = timse90(Y[:, sl], P, t0, val, a.block_days)
        wbest = float(s.idxmin().split("=")[1])
        W[sl] = wbest
        print(f"  leads {lo:2d}-{hi:2d}: val TIMSE_90d  A {s['w=1.00']:8.1f}  B {s['w=0.00']:8.1f}  "
              f"best w = {wbest:.2f} -> {s.min():8.1f}")
    blend = W[None, :] * A + (1 - W[None, :]) * B
    name = f"blend[{amodel}|{bname}]"

    out = []
    per_block = {}
    splits = ["test"] + (["holdout"] if a.holdout else [])
    for spl in splits:
        rows = cad & (split == D.SPLIT_CODES[spl])
        for leads in [None] + ([a.leads] if a.leads else []):
            sl = slice(0, H) if leads is None else slice(int(leads.split("-")[0]) - 1, int(leads.split("-")[1]))
            P = {aname: A[:, sl], bname: B[:, sl], name: blend[:, sl]}
            tab = block_table(Y[:, sl], P, t0, rows=rows, block_days=a.block_days)
            if spl == "holdout" and leads is None:
                per_block[spl] = tab
            for cand, ref in ((name, aname), (name, bname), (bname, aname)):
                res = paired(tab, cand, ref, n_boot=a.n_boot)
                out.append({"compared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "split": spl,
                            "block_days": a.block_days, "leads": leads or f"1-{H}", **res, "verdict": verdict(res),
                            "weights": " ".join(f"{lo}-{hi}:{W[lo - 1]:.2f}" for lo, hi in bands)})
    df = pd.DataFrame(out)
    cols = ["split", "leads", "cand", "ref", "n_blocks", "TIMSE_cand", "TIMSE_ref", "mean_rel", "ci_lo", "ci_hi",
            "frac_blocks_better", "sign_test_p", "verdict"]
    pd.set_option("display.width", 250)
    print("\npaired comparison, 90-day blocks (weights from validation):")
    print(df[cols].round(4).to_string(index=False))
    if "holdout" in per_block:
        t = per_block["holdout"].pivot_table(index=["block", "block_start"], columns="model", values="TIMSE")
        t["blend_vs_A"] = t[name] / t[aname] - 1
        print("\nholdout, block by block (few blocks: read the direction, not the p-value):")
        print(t.round(3).to_string())
    f = RESULTS / "comparisons.csv"
    df.to_csv(f, mode="a", header=not f.exists(), index=False)
    print("appended ->", f)


if __name__ == "__main__":
    main()
