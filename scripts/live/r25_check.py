#!/usr/bin/env python3
"""Is the ~2 % of the r25 image Ridge real? (9 Nov). avg_check.py: the A + B average with the image Ridge + regime
of the r25 refit (trained 2010-06 -> 2023-06) vs the packaged average, on 2025-07 onwards (6 blocks, the only
period clean for r25): -2.01 % [-7.33, +3.38] (y8), -1.71 % (y0), 4/6 blocks. The interval is wide, so this
looks at how the gain is made, from stored predictions:
  - per 90-day block and per 30-day period: avg_r25 vs avg (and A_r25 vs A, B_r25 vs B), y8 and y0
  - leave one block out: the mean change without each block (is it one block?)
  - by lead band and by observed speed
Looser rule than the usual "better" (6 blocks cannot exclude 0 at 2 %), fixed before running: bundle
candidate_v5avg_r25 (already exported and replayed) replaces candidate_v5avg only if, with y8 AND with y0,
(1) the mean change is < 0 and at least 4 of 6 blocks are better, (2) it stays < 0 after removing any one
block, and (3) with y8 at least 60 % of the 30-day periods are better.

    OPENBLAS_NUM_THREADS=1 python scripts/live/r25_check.py
9 Nov: generalised to any image Ridge + regime run against any reference (same rule, same period, same weights):
    python scripts/live/r25_check.py --img x3h_kmunet_s8_r26 --ref-img x3h_kmunet_s8_r25        # r26 vs r25
    python scripts/live/r25_check.py --img x3h_kmunet_dino_s8_r25 --ref-img x3h_kmunet_s8_r25   # DINO vs r25
Columns: A / B / avg = the reference (--ref-img; default the packaged x3h_kmunet_s8), *_new = with --img.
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

from avg_deep import parts, sysw, targets  # noqa: E402

from swp.eval.paired import block_table, paired, verdict  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

H = 72
SPEED = [0, 400, 450, 550, 700, 2000]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--img", default="x3h_kmunet_s8_r25", help="image Ridge + regime run to test")
    ap.add_argument("--ref-img", default=None, help="reference image Ridge + regime run (default: that of A)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    WA = json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"]
    WB = json.load(open(RESULTS / "omni_s8" / "weights.json"))["cand_s8"]
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    T = tt[cad & (sp == D.SPLIT_CODES["holdout"])]
    Ys = {k: v.reindex(T).to_numpy() for k, v in targets(tt).items()}
    ref = a.ref_img or WA["image_ridge"]
    EA, R, p, e = parts(WA["ensemble"], ref, T)
    EB, _, _, _ = parts(WB["ensemble"], ref, T)
    _, R2, p2, e2 = parts(WA["ensemble"], a.img, T)
    print(f"new image run {a.img} vs reference {ref} (ensembles {WA['ensemble']} / {WB['ensemble']}, fixed weights)")
    P = {"A": sysw(EA, R, p, e, WA["w_ensemble"], WA["lambda"]), "B": sysw(EB, R, p, e, WB["w_ensemble"], WB["lambda"]),
         "A_new": sysw(EA, R2, p2, e2, WA["w_ensemble"], WA["lambda"]),
         "B_new": sysw(EB, R2, p2, e2, WB["w_ensemble"], WB["lambda"])}
    P["avg"], P["avg_new"] = (P["A"] + P["B"]) / 2, (P["A_new"] + P["B_new"]) / 2
    out = Path(a.out) if a.out else RESULTS / ("r25_check" if a.img == "x3h_kmunet_s8_r25" and a.ref_img is None
                                               else f"img_check_{a.img}_vs_{ref}")
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    print(f"2025-07 onwards: {len(T)} issue times {T.min():%Y-%m-%d} -> {T.max():%Y-%m-%d}", flush=True)
    res, rows = {}, []
    for tgt, Y in Ys.items():
        tab = block_table(Y, P, T)
        piv = tab.pivot_table(index="block_start", columns="model", values="TIMSE")
        rel = 100 * (piv["avg_new"] / piv["avg"] - 1)
        piv = piv.assign(n_t0=tab.drop_duplicates("block_start").set_index("block_start")["n_t0"],
                         avg_new_vs_avg=rel, A_new_vs_A=100 * (piv["A_new"] / piv["A"] - 1),
                         B_new_vs_B=100 * (piv["B_new"] / piv["B"] - 1))
        loo = [rel.drop(b).mean() for b in rel.index]
        m = block_table(Y, {k: P[k] for k in ("avg", "avg_new")}, T, block_days=30)
        mp = m.pivot_table(index="block_start", columns="model", values="TIMSE")
        mrel = 100 * (mp["avg_new"] / mp["avg"] - 1)
        res[tgt] = {"mean": rel.mean(), "better": int((rel < 0).sum()), "n": len(rel), "loo_max": max(loo),
                    "frac30": float((mrel < 0).mean()), "n30": len(mrel)}
        print(f"\n== target {tgt}: TIMSE per 90-day block, 1-72 h (- = new better)")
        print(piv[["n_t0", "A", "A_new", "B", "B_new", "avg", "avg_new", "A_new_vs_A", "B_new_vs_B", "avg_new_vs_avg"]]
              .round(2).to_string())
        print("   leave one block out, mean avg_new_vs_avg: " + ", ".join(f"{b:%Y-%m}: {x:+.2f}" for b, x in zip(rel.index, loo)))
        print(f"   30-day periods: new better in {int((mrel < 0).sum())} of {len(mrel)}; "
              + ", ".join(f"{b:%Y-%m} {x:+.1f}" for b, x in mrel.items()))
        piv.to_csv(out / f"blocks_{tgt}.csv")
        mrel.to_csv(out / f"periods30_{tgt}.csv")
        for leads in ("1-72", "1-24", "25-48", "49-72"):
            lo, hi = map(int, leads.split("-"))
            s = slice(lo - 1, hi)
            t2 = block_table(Y[:, s], {k: P[k][:, s] for k in ("avg", "avg_new")}, T)
            r = paired(t2, "avg_new", "avg")
            rows.append({"target": tgt, "leads": leads, **r, "verdict": verdict(r)})
    Y = Ys["y8"]
    if True:
        y = Y.ravel()
        ok = np.isfinite(y) & np.isfinite(P["avg"].ravel()) & np.isfinite(P["avg_new"].ravel())
        b = pd.cut(y[ok], SPEED, right=False)
        spd = []
        for k in ("avg", "avg_new"):
            err = P[k].ravel()[ok] - y[ok]
            g = pd.DataFrame({"bin": b, "e": err}).groupby("bin", observed=True).e
            for bn, mae, bias, n in zip(g.mean().index, g.apply(lambda x: x.abs().mean()), g.mean(), g.size()):
                spd.append({"model": k, "V_obs": str(bn), "n": int(n), "MAE": mae, "bias": bias})
        print("\nMAE / bias by observed speed (y8, km/s):")
        print(pd.DataFrame(spd).pivot_table(index="V_obs", columns="model", values=["MAE", "bias"], sort=False)
              .round(1).to_string())
    df = pd.DataFrame(rows)
    df.to_csv(out / "by_band.csv", index=False)
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     better=(df.frac_blocks_better * df.n_blocks).round().astype(int))
    print("\nnew vs reference by lead band:")
    print(show[["target", "leads", "TIMSE_cand", "TIMSE_ref", "mean", "lo", "hi", "better", "n_blocks", "verdict"]]
          .round(2).to_string(index=False))
    passed = all(r["mean"] < 0 and r["better"] >= 4 and r["loo_max"] < 0 for r in res.values()) and res["y8"]["frac30"] >= 0.6
    print("\nrule: " + "; ".join(f"{t}: mean {r['mean']:+.2f} %, {r['better']}/{r['n']} blocks better, worst leave-one-out "
                                  f"{r['loo_max']:+.2f} %, 30-day periods better {100 * r['frac30']:.0f} %" for t, r in res.items()))
    print(f"-> {'PASSES: ' + a.img + ' replaces ' + ref if passed else 'does not pass: ' + ref + ' stays'}")
    print("->", out)


if __name__ == "__main__":
    main()
