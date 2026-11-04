#!/usr/bin/env python3
"""Status <= 8 (27 Oct): is it better to also use the ACE hours NOAA flags with status 1-8?

The hourly product marks ~12 % of the hours of 2021-2025 with status 1-8 ("bad data record") but most of
them still carry values; until now the parser blanked them (inputs and targets). If the official scoring
uses those hours, our models never saw them as targets; if it does not, nothing changes. So two systems,
each a full candidate (v4h ensemble + x3h image Ridge + regime, weights and lambda chosen on validation as
blend_runs.py / x7b_gaps.py do), scored on the test split (00/06/12/18 UTC, 90-day blocks) against BOTH
targets:
  cand      v4h_insitu + x3h_kmunet (status 0 only, the candidate)
  s8        v4h_s8 + x3h_kmunet_s8 (status <= 8 as inputs and targets), w / lambda fitted on the s8 target
  s8_fit0   the same models, w / lambda fitted on the status-0 target
  (+ the ensembles alone: v4h, v4h_s8)
  targets   Y0 = status 0 only (as the candidate was judged so far), Y8 = status <= 8, Yx = only the extra
            pairs (Y8 where Y0 is missing: how each system does on the hours it never saw)
Inputs differ too (status 1-8 hours visible to s8), as they would live with ace_status_max 8.

    OPENBLAS_NUM_THREADS=1 python scripts/live/s8_compare.py            # a few minutes (only stored predictions)
Output: $SWP_RESULTS/s8/s8_summary.csv, s8_timse.csv, s8_weights.json; rows appended to comparisons.csv.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from x7_stress import load_preds  # noqa: E402

from swp.eval.paired import block_table, paired, verdict  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

C = "configs/trained_{}.yaml"
PAIRS = {"cand": ("v4h_insitu", "x3h_kmunet"), "s8": ("v4h_s8", "x3h_kmunet_s8")}


def targets(run, t0):
    cfg = load_cfg(ROOT / C.format(run))
    ds, _ = D.load(run_dir(cfg) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    Y = pd.DataFrame(np.asarray(ds["Y"], np.float64), index=tt)
    return cfg, Y.reindex(t0).to_numpy(), tt, np.asarray(ds["split"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test", "holdout"],
                    help="holdout = the period 2025-07 onwards, only as a check (no decision is taken on it)")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", default=str(RESULTS / "s8"))
    a = ap.parse_args()
    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    H = 72

    # issue times: the cadence of the evaluation, present in both datasets
    c0 = load_cfg(ROOT / C.format("v4h_insitu"))
    ds0, _ = D.load(run_dir(c0) / "dataset")
    t_all = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds0["t0"]), utc=True))
    sp = np.asarray(ds0["split"])
    cad = np.isin(t_all.hour, c0["evaluate"]["issue_hours_utc"])
    _, _, t8, sp8 = targets("v4h_s8", t_all[:1])
    t8set = set(t8[np.isin(t8.hour, c0["evaluate"]["issue_hours_utc"])])
    tt = {k: pd.DatetimeIndex([x for x in t_all[cad & (sp == D.SPLIT_CODES[k])] if x in t8set])
          for k in ("val", a.split)}
    Y = {}
    for k, T in tt.items():
        Y[(k, "Y0")] = targets("v4h_insitu", T)[1]
        Y[(k, "Y8")] = targets("v4h_s8", T)[1]
        both = np.isfinite(Y[(k, "Y0")])
        d = np.abs(Y[(k, "Y0")][both] - Y[(k, "Y8")][both])
        assert d.max() < 1e-3, f"status-0 targets differ between the datasets ({d.max()})"
        Y[(k, "Yx")] = np.where(np.isfinite(Y[(k, "Y0")]), np.nan, Y[(k, "Y8")])
    T = tt[a.split]
    n0, n8 = np.isfinite(Y[(a.split, "Y0")]).sum(), np.isfinite(Y[(a.split, "Y8")]).sum()
    print(f"{a.split}: {len(T)} issue times; target pairs status 0: {n0:,}, status <= 8: {n8:,} "
          f"(+{100 * (n8 / n0 - 1):.1f} %)", flush=True)
    yx = Y[(a.split, "Yx")]
    print(f"  extra pairs: mean speed {np.nanmean(yx):.0f} km/s (status-0 pairs {np.nanmean(Y[(a.split, 'Y0')]):.0f}), "
          f">= 550 km/s: {100 * np.nanmean(yx[np.isfinite(yx)] >= 550):.1f} % "
          f"(status 0: {100 * np.nanmean(Y[(a.split, 'Y0')][np.isfinite(Y[(a.split, 'Y0')])] >= 550):.1f} %)", flush=True)

    def parts(name):
        ra, rb = PAIRS[name]
        cA, cB = load_cfg(ROOT / C.format(ra)), load_cfg(ROOT / C.format(rb))
        g = {}
        for k, TT in tt.items():
            g[k] = {"E": load_preds(cA, "ensemble", H).reindex(TT).to_numpy(np.float64),
                    "R": load_preds(cB, "ridge", H).reindex(TT).to_numpy(np.float64),
                    "p": load_preds(cB, "regime_p", H).reindex(TT).to_numpy(np.float64),
                    "e": load_preds(cB, "regime_expert", H).reindex(TT).to_numpy(np.float64)}
        return g

    G = {k: parts(k) for k in PAIRS}
    P, W = {}, {}
    for sysname, base, fit_on in (("cand", "cand", "Y0"), ("s8", "s8", "Y8"), ("s8_fit0", "s8", "Y0")):
        g = G[base]
        v = g["val"]
        Yv = Y[("val", fit_on)]
        ok = np.isfinite(v["E"]).all(1) & np.isfinite(v["R"]).all(1) & np.isfinite(v["p"]).all(1)
        w = BL.fit_weights(v["E"][ok], v["R"][ok], Yv[ok], tt["val"][ok])
        bl = BL.blend(v["E"][ok], v["R"][ok], BL.per_lead(w, H))
        lam = BL.fit_lambda(bl, v["p"][ok], v["e"][ok], Yv[ok], tt["val"][ok])
        W[sysname] = {"w_ensemble": [float(x) for x in w], "lambda": [float(x) for x in lam], "fit_on": fit_on}
        print(f"{sysname}: w {W[sysname]['w_ensemble']}, lambda {W[sysname]['lambda']} (validation, {fit_on})", flush=True)
        s = g[a.split]
        P[sysname] = BL.regime(BL.blend(s["E"], s["R"], BL.per_lead(w, H)), s["p"], s["e"], BL.per_lead(lam, H))
    P["v4h"], P["v4h_s8"] = G["cand"][a.split]["E"], G["s8"][a.split]["E"]
    (out / "s8_weights.json").write_text(json.dumps(W, indent=1))

    rows, tim = [], []
    for tgt in ("Y0", "Y8", "Yx"):
        for leads in ("1-72", "1-24"):
            lo, hi = map(int, leads.split("-"))
            sl = slice(lo - 1, hi)
            tab = block_table(Y[(a.split, tgt)][:, sl], {k: x[:, sl] for k, x in P.items()}, T)
            m = tab.groupby("model").TIMSE.mean()
            for k in P:
                tim.append({"target": tgt, "leads": leads, "system": k, "TIMSE_90d": float(m.get(k, np.nan)),
                            "n_pairs": int(tab[tab.model == k].n_pairs.sum())})
            for c, r in (("s8", "cand"), ("s8_fit0", "cand"), ("v4h_s8", "v4h")):
                res = paired(tab, c, r, n_boot=a.n_boot)
                rows.append({"compared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "split": a.split,
                             "block_days": 90, "leads": leads, "target": tgt, **res, "verdict": verdict(res)})
    df, TT = pd.DataFrame(rows), pd.DataFrame(tim)
    df.to_csv(out / "s8_summary.csv", index=False)
    TT.to_csv(out / "s8_timse.csv", index=False)
    f = RESULTS / "comparisons.csv"
    df.assign(cand=lambda d: "s8[" + d.target + "]:" + d.cand, ref=lambda d: "s8[" + d.target + "]:" + d.ref) \
      .drop(columns="target").to_csv(f, mode="a", header=not f.exists(), index=False)
    pd.set_option("display.width", 220)
    print("\nTIMSE_90d by target (Y0 status 0, Y8 status <= 8, Yx only the status 1-8 pairs):")
    print(TT.pivot_table(index=["target", "leads"], columns="system", values="TIMSE_90d").round(0).to_string())
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     worse=((1 - df.frac_blocks_better) * df.n_blocks).round().astype(int))
    print("\npaired (+ = worse than the reference):")
    print(show[["target", "leads", "cand", "ref", "mean", "lo", "hi", "worse", "n_blocks", "verdict"]].round(2)
          .to_string(index=False))
    print(f"-> {out}  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
