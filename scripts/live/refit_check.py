#!/usr/bin/env python3
"""Refit check (4 Nov): would the candidate be better trained with cycle 25 included?

The adopted s8 candidate learned from 2000-2016 (in-situ) and 2010-2016 (images): it never saw cycle 25, which
is what the live evaluation will look like. Runs *_r25 use the same recipe trained up to 2023-06 (validation
2023-10 -> 2025-03). Both are scored on 2025-07 onwards (status <= 8 targets, 00/06/12/18 UTC, 90-day blocks),
a period neither was trained or tuned on:
  cand_s8       the adopted candidate (weights / lambda of x7b_weights.json)
  r25_fixed     r25 models with the same weights / lambda (the recipe changes only by the data)
  r25_val       r25 models with weights / lambda chosen on its own validation (2023-10 -> 2025-03)
If r25 wins, the live bundle is retrained on all data up to now with the same recipe (no test left to check
that final refit: the decision rests on this comparison).

    OPENBLAS_NUM_THREADS=1 python scripts/live/refit_check.py
"""
import argparse
import json
import sys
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

H = 72


def system(runA, runB, t0):
    cA, cB = load_cfg(ROOT / "configs" / f"trained_{runA}.yaml"), load_cfg(ROOT / "configs" / f"trained_{runB}.yaml")
    g = {k: load_preds(c, m, H).reindex(t0).to_numpy(np.float64)
         for k, (c, m) in {"E": (cA, "ensemble"), "R": (cB, "ridge"), "p": (cB, "regime_p"), "e": (cB, "regime_expert")}.items()}
    return g


def combine(g, w, lam):
    return BL.regime(BL.blend(g["E"], g["R"], BL.per_lead(w, H)), g["p"], g["e"], BL.per_lead(lam, H))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2025-07-01")
    ap.add_argument("--weights", default=str(RESULTS / "x7_s8" / "x7b_weights.json"))
    a = ap.parse_args()
    W = json.load(open(a.weights))["cand_s8"]
    cR = load_cfg(ROOT / "configs" / "trained_v4h_s8_r25.yaml")
    ds, _ = D.load(run_dir(cR) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, cR["evaluate"]["issue_hours_utc"])
    T = tt[cad & (tt >= pd.Timestamp(a.start, tz="UTC"))]
    V = tt[cad & (sp == D.SPLIT_CODES["val"])]
    Y = pd.DataFrame(np.asarray(ds["Y"], np.float64), index=tt)
    YT, YV = Y.reindex(T).to_numpy(), Y.reindex(V).to_numpy()

    old = system(W["ensemble"], W["image_ridge"], T)
    new, newv = system("v4h_s8_r25", "x3h_kmunet_s8_r25", T), system("v4h_s8_r25", "x3h_kmunet_s8_r25", V)
    ok = np.isfinite(newv["E"]).all(1) & np.isfinite(newv["R"]).all(1) & np.isfinite(newv["p"]).all(1)
    wv = BL.fit_weights(newv["E"][ok], newv["R"][ok], YV[ok], V[ok])
    lv = BL.fit_lambda(BL.blend(newv["E"][ok], newv["R"][ok], BL.per_lead(wv, H)), newv["p"][ok], newv["e"][ok], YV[ok], V[ok])
    print(f"period {T.min():%Y-%m-%d} -> {T.max():%Y-%m-%d}: {len(T)} issue times; r25 weights on its validation "
          f"w {list(wv)}, lambda {list(lv)} (adopted: w {W['w_ensemble']}, lambda {W['lambda']})", flush=True)
    P = {"cand_s8": combine(old, W["w_ensemble"], W["lambda"]), "r25_fixed": combine(new, W["w_ensemble"], W["lambda"]),
         "r25_val": combine(new, wv, lv), "ens_s8": old["E"], "ens_r25": new["E"], "ridge_s8": old["R"], "ridge_r25": new["R"]}
    rows = []
    for leads in ("1-72", "1-24"):
        lo, hi = map(int, leads.split("-"))
        sl = slice(lo - 1, hi)
        tab = block_table(YT[:, sl], {k: v[:, sl] for k, v in P.items()}, T)
        for c, r in (("r25_fixed", "cand_s8"), ("r25_val", "cand_s8"), ("ens_r25", "ens_s8"), ("ridge_r25", "ridge_s8")):
            res = paired(tab, c, r)
            rows.append({"leads": leads, **res, "verdict": verdict(res)})
        if leads == "1-72":
            print("TIMSE per 90-day block:")
            print(tab.pivot_table(index="block_start", columns="model", values="TIMSE")[list(P)].round(0).to_string())
    df = pd.DataFrame(rows)
    out = RESULTS / "refit_r25"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "refit_check.csv", index=False)
    pd.set_option("display.width", 200)
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     better=(df.frac_blocks_better * df.n_blocks).round().astype(int))
    print("\npaired (+ = worse than the reference):")
    print(show[["leads", "cand", "ref", "TIMSE_cand", "TIMSE_ref", "mean", "lo", "hi", "better", "n_blocks", "verdict"]]
          .round(2).to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
