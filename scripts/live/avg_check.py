#!/usr/bin/env python3
"""A + B average (8 Nov): the last change considered before the 10 Nov deadline, from stored predictions only.

Systems (weights / lambda chosen on validation 2017-2020, never refitted here):
  A        cand_s8: v4h_s8 ensemble + x3h_kmunet_s8 image Ridge + regime (bundle v3)
  B        omni_s8: v4oh_s8 ensemble + the same image Ridge + regime (bundle v4omni)
  avg      (A + B) / 2                               -> bundle candidate_v5avg (export_bundle.py --set s8avg)
  avg_r25  the same average with the image Ridge + regime of the r25 refit (x3h_kmunet_s8_r25, trained to
           2023-06): only 2025-07 onwards is clean for it (its training / validation cover the test period)
Rules, fixed before running:
  (1) avg is packaged if it is better than A on test AND not worse on 2025-07 onwards (1-72 h). It was seen
      on 7 Nov (omni_s8_check.py, line "avg"); this run only reproduces it and adds the lead bands.
  (2) the r25 image Ridge replaces the s8 one inside the average only if avg_r25 is better than avg on
      2025-07 onwards (1-72 h, verdict "better") and not worse at 1-24 h.
October 2026 alone is printed as a smoke test (one partial block: it cannot tell 1-2 % apart).
--target y0 (9 Nov, Trillium has not yet fixed whether the official series keeps the ACE status 1-8 hours):
the same comparisons scored on status-0 targets only (the v4h_insitu dataset), to check that the choice holds
under either convention. Output to $SWP_RESULTS/avg_check_y0.

    OPENBLAS_NUM_THREADS=1 python scripts/live/avg_check.py [--target y0]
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

from swp.eval.metrics import timse  # noqa: E402
from swp.eval.paired import block_table, paired, verdict  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

H = 72
LEADS = ("1-72", "1-24", "25-48", "49-72")


def system(ens_run, img_run, w, lam, T):
    cA, cB = (load_cfg(ROOT / "configs" / f"trained_{r}.yaml") for r in (ens_run, img_run))
    E = load_preds(cA, "ensemble", H).reindex(T).to_numpy(np.float64)
    R, p, e = (load_preds(cB, m, H).reindex(T).to_numpy(np.float64) for m in ("ridge", "regime_p", "regime_expert"))
    return BL.regime(BL.blend(E, R, BL.per_lead(w, H)), p, e, BL.per_lead(lam, H))


def compare(Y, P, T, pairs, period):
    rows = []
    for leads in LEADS:
        lo, hi = map(int, leads.split("-"))
        sl = slice(lo - 1, hi)
        tab = block_table(Y[:, sl], {n: x[:, sl] for n, x in P.items()}, T)
        for c, r in pairs:
            res = paired(tab, c, r)
            rows.append({"period": period, "leads": leads, **res, "verdict": verdict(res)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="y8", choices=["y8", "y0"],
                    help="y8: status <= 8 targets (as decided); y0: status-0 targets only")
    args = ap.parse_args()
    WA = json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"]
    WB = json.load(open(RESULTS / "omni_s8" / "weights.json"))["cand_s8"]
    assert WA["ensemble"] == "v4h_s8" and WB["ensemble"] == "v4oh_s8", (WA["ensemble"], WB["ensemble"])
    print(f"A: {WA['ensemble']} w {WA['w_ensemble']} lambda {WA['lambda']} | B: {WB['ensemble']} w {WB['w_ensemble']} "
          f"lambda {WB['lambda']} | image Ridge {WA['image_ridge']}", flush=True)
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    Yall = pd.DataFrame(np.asarray(ds["Y"], np.float64), index=tt)
    if args.target == "y0":                     # status-0 targets of the same hours (status-0 dataset)
        c0 = load_cfg(ROOT / "configs" / "trained_v4h_insitu.yaml")
        ds0, _ = D.load(run_dir(c0) / "dataset")
        t00 = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds0["t0"]), utc=True))
        Y0 = pd.DataFrame(np.asarray(ds0["Y"], np.float64), index=t00)
        Y0 = Y0[~Y0.index.duplicated()].reindex(tt)
        both = np.isfinite(Y0.to_numpy()) & np.isfinite(Yall.to_numpy())
        d = np.abs(Y0.to_numpy()[both] - Yall.to_numpy()[both])
        assert d.size and d.max() < 1e-3, f"status-0 targets differ between the datasets ({d.max() if d.size else 'no pairs'})"
        print(f"target y0: {np.isfinite(Y0.to_numpy()).sum():,} status-0 pairs vs {np.isfinite(Yall.to_numpy()).sum():,} "
              "status <= 8 pairs over all issue times", flush=True)
        Yall = Y0
    rows, P_hold = [], None
    for k in ("test", "holdout"):
        T = tt[cad & (sp == D.SPLIT_CODES[k])]
        Y = Yall.reindex(T).to_numpy()
        P = {"A": system(WA["ensemble"], WA["image_ridge"], WA["w_ensemble"], WA["lambda"], T),
             "B": system(WB["ensemble"], WB["image_ridge"], WB["w_ensemble"], WB["lambda"], T)}
        P["avg"] = (P["A"] + P["B"]) / 2
        pairs = [("avg", "A"), ("B", "A")]
        if k == "holdout":
            P["A_r25"] = system(WA["ensemble"], "x3h_kmunet_s8_r25", WA["w_ensemble"], WA["lambda"], T)
            P["B_r25"] = system(WB["ensemble"], "x3h_kmunet_s8_r25", WB["w_ensemble"], WB["lambda"], T)
            P["avg_r25"] = (P["A_r25"] + P["B_r25"]) / 2
            pairs += [("avg_r25", "avg"), ("avg_r25", "A"), ("A_r25", "A")]
            P_hold = (T, Y, P)
        rows += compare(Y, P, T, pairs, k)
        print(f"{k}: {len(T)} issue times {T.min():%Y-%m-%d} -> {T.max():%Y-%m-%d}", flush=True)
    df = pd.DataFrame(rows)
    out = RESULTS / ("avg_check" if args.target == "y8" else "avg_check_y0")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "avg_check.csv", index=False)
    pd.set_option("display.width", 220)
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     better=(df.frac_blocks_better * df.n_blocks).round().astype(int))
    print("\n(+ = worse than the reference); test 16 blocks, holdout = 2025-07 onwards (6 blocks):")
    print(show[["period", "leads", "cand", "ref", "TIMSE_cand", "TIMSE_ref", "mean", "lo", "hi", "better", "n_blocks",
                "verdict"]].round(2).to_string(index=False))

    def v(period, c, r, leads="1-72"):
        s = df[(df.period == period) & (df.cand == c) & (df.ref == r) & (df.leads == leads)]
        return s.verdict.iloc[0] if len(s) else "n/a"
    r1 = v("test", "avg", "A") == "better" and v("holdout", "avg", "A") != "worse"
    r2 = v("holdout", "avg_r25", "avg") == "better" and v("holdout", "avg_r25", "avg", "1-24") != "worse"
    print(f"\nrule 1 (avg: better than A on test, not worse on 2025-07 onwards): {'PASSES' if r1 else 'does not pass'}")
    print(f"rule 2 (r25 image Ridge inside the average: better than avg on 2025-07 onwards, not worse at 1-24 h): "
          f"{'PASSES' if r2 else 'does not pass'}")
    print("-> package:", "candidate_v5avg_r25 (--set s8avg_r25)" if r1 and r2 else
          "candidate_v5avg (--set s8avg)" if r1 else "bundle v3 (A) stays")

    # smoke test: October 2026 alone (official TIMSE over the month, no blocks); also the last 90 days
    T, Y, P = P_hold
    for label, m in (("October 2026", (T >= pd.Timestamp("2026-10-01", tz="UTC")) & (T < pd.Timestamp("2026-11-01", tz="UTC"))),
                     ("last 90 days", T >= T.max() - pd.Timedelta(days=90))):
        if not m.any():
            print(f"{label}: no issue times in the stored predictions")
            continue
        ok = np.isfinite(Y[m])
        for x in P.values():
            ok &= np.isfinite(x[m])
        y = Y[m][ok]
        sc = {n: timse(y, x[m][ok]) for n, x in P.items()}
        print(f"{label} ({int(m.sum())} issue times, {y.size} pairs; smoke test only): " +
              ", ".join(f"{n} {s:,.0f}" for n, s in sc.items()))
    print("->", out)


if __name__ == "__main__":
    main()
