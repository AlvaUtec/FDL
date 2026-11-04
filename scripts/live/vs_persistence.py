#!/usr/bin/env python3
"""Shadow-run sanity check (2 Nov): how often and where does the candidate beat persistence in the backtest?

The first live forecasts (27 Oct, slow wind slowly decaying) were no better than persistence, the next ones
(31 Oct, a fast stream arriving) were 3x better. Is that what the backtest says should happen? On the test split
(00/06/12/18 UTC) the s8 candidate (offline predictions of v4h_s8 + x3h_kmunet_s8 + regime, weights of x7b) is
compared with persistence (the last speed before t0, as the models see it) and with the 27-day recurrence (the
speed one solar rotation earlier, added 4 Nov) per issue time, grouped by what the
wind did in the next 72 h (observed, status <= 8):
  calm slow     max < 450 km/s and max - min < 60          (persistence's best case)
  decline       persistence - min >= 80                    (wind slowing down, e.g. 27 Oct)
  arrival       max - persistence >= 100                   (a fast stream arrives, e.g. 31 Oct)
  other
Prints, per group: number of issue times, MAE of each (all observed leads), MAE ratio, share of issue times where
the candidate has the lower MAE, and mean bias. With --split holdout the same on 2025-07 onwards (no decisions
are taken on it).

    OPENBLAS_NUM_THREADS=1 python scripts/live/vs_persistence.py [--split test|holdout|val]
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

from swp.data.frame import load_frame  # noqa: E402
from swp.eval.paired import block_table, paired, verdict  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

H = 72


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test", "holdout"])
    ap.add_argument("--weights", default=str(RESULTS / "x7_s8" / "x7b_weights.json"))
    a = ap.parse_args()
    w = json.load(open(a.weights))["cand_s8"]
    cA = load_cfg(ROOT / "configs" / f"trained_{w['ensemble']}.yaml")
    cB = load_cfg(ROOT / "configs" / f"trained_{w['image_ridge']}.yaml")
    ds, _ = D.load(run_dir(cA) / "dataset")
    t_all = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sel = np.flatnonzero((np.asarray(ds["split"]) == D.SPLIT_CODES[a.split]) &
                         np.isin(t_all.hour, cA["evaluate"]["issue_hours_utc"]))
    t0 = t_all[sel]
    Y = np.asarray(ds["Y"][sel], np.float64)
    pers = np.repeat(np.asarray(ds["base"][sel], np.float64)[:, None], H, axis=1)
    # 27-day recurrence (4 Nov): the speed one solar rotation before each target hour (known at t0)
    v = load_frame(cA["data"])["V"]
    tt = t0.asi8[:, None] + (np.arange(1, H + 1)[None, :] * 3600 - 27 * 86400) * 10**9
    rec = v.reindex(pd.to_datetime(tt.ravel(), utc=True)).to_numpy(np.float64).reshape(len(t0), H)
    E = load_preds(cA, "ensemble", H).reindex(t0).to_numpy(np.float64)
    R = load_preds(cB, "ridge", H).reindex(t0).to_numpy(np.float64)
    p = load_preds(cB, "regime_p", H).reindex(t0).to_numpy(np.float64)
    e = load_preds(cB, "regime_expert", H).reindex(t0).to_numpy(np.float64)
    C = BL.regime(BL.blend(E, R, BL.per_lead(w["w_ensemble"], H)), p, e, BL.per_lead(w["lambda"], H))
    ok = np.isfinite(Y) & np.isfinite(C)
    keep = ok.sum(1) >= 24                                   # at least a day of observed leads
    Y, C, pers, rec, t0, ok = Y[keep], C[keep], pers[keep], rec[keep], t0[keep], ok[keep]
    mx, mn, b = np.nanmax(np.where(ok, Y, np.nan), 1), np.nanmin(np.where(ok, Y, np.nan), 1), pers[:, 0]
    group = np.full(len(t0), "other", object)
    group[(mx < 450) & (mx - mn < 60)] = "calm slow"
    group[b - mn >= 80] = "decline"
    group[mx - b >= 100] = "arrival"
    rows = []
    for g in ["calm slow", "decline", "arrival", "other", "all"]:
        m = np.ones(len(t0), bool) if g == "all" else group == g
        if not m.any():
            continue
        okg = ok[m]
        ec, ep = np.abs(C[m] - Y[m]), np.abs(pers[m] - Y[m])
        mae_c = np.nanmean(np.where(okg, ec, np.nan), 1)
        mae_p = np.nanmean(np.where(okg, ep, np.nan), 1)
        for leads, sl in (("1-72", slice(0, H)), ("1-24", slice(0, 24))):
            o = okg[:, sl]
            rows.append({"group": g, "leads": leads, "n_t0": int(m.sum()), "share": round(100 * m.mean(), 1),
                         "MAE_cand": float(ec[:, sl][o].mean()), "MAE_pers": float(ep[:, sl][o].mean()),
                         "ratio": float(ec[:, sl][o].mean() / ep[:, sl][o].mean()),
                         "cand_wins_%": float(100 * np.mean(np.nanmean(np.where(o, ec[:, sl], np.nan), 1)
                                                         < np.nanmean(np.where(o, ep[:, sl], np.nan), 1))),
                         "MAE_rec": float(np.nanmean(np.where(o, np.abs(rec[m] - Y[m])[:, sl], np.nan))),
                         "bias_cand": float((C[m] - Y[m])[:, sl][o].mean()),
                         "bias_pers": float((pers[m] - Y[m])[:, sl][o].mean())})
        del mae_c, mae_p
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"{a.split}: {len(t0)} issue times (>= 24 observed leads); candidate {w['ensemble']} + {w['image_ridge']} "
          f"+ regime, w {w['w_ensemble']}, lambda {w['lambda']}; persistence = last speed before t0")
    print(df.round(1).to_string(index=False))
    # the official metric on the same issue times: MAE treats every hour alike, TIMSE weighs fast wind much more
    print("\nTIMSE_90d (official metric, 90-day blocks) on the same issue times:")
    for leads, sl in (("1-72", slice(0, H)), ("1-24", slice(0, 24))):
        tab = block_table(Y[:, sl], {"cand": C[:, sl], "persistence": pers[:, sl], "recurrence27": rec[:, sl]}, t0)
        for c, ref in (("cand", "persistence"), ("cand", "recurrence27"), ("recurrence27", "persistence")):
            r = paired(tab, c, ref)
            if r.get("n_blocks"):
                print(f"  leads {leads}: {c} {r['TIMSE_cand']:,.0f} vs {ref} {r['TIMSE_ref']:,.0f}: "
                      f"{100 * r['mean_rel']:+.1f} % [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}], "
                      f"{c} better in {r['frac_blocks_better'] * r['n_blocks']:.0f}/{r['n_blocks']} blocks ({verdict(r)})")
        if leads == "1-72":
            piv = tab.pivot_table(index="block_start", columns="model", values="TIMSE")
            piv["cand_vs_rec_%"] = 100 * (piv["cand"] / piv["recurrence27"] - 1)
            print("  per 90-day block (TIMSE; - = candidate better than recurrence):")
            print(piv[["cand", "recurrence27", "persistence", "cand_vs_rec_%"]].round(0).to_string())
    out = RESULTS / "x7_s8" / f"vs_persistence_{a.split}.csv"
    df.to_csv(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
