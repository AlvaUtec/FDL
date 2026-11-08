#!/usr/bin/env python3
"""Final checks before choosing between A (bundle v3) and the A + B average (bundle v5avg), 8 Nov.
Stored predictions only; weights / lambda as in the bundles (validation 2017-2020).

  1. Block by block: TIMSE of A, B and avg on test (16 blocks) and 2025-07 onwards (6 blocks), and by 30-day
     periods since 2025-07, to see whether the recent months favour A (the 90-day smoke test of avg_check.py:
     A 4,280, avg 4,352, B 4,452) and whether B (OMNI) is getting worse lately.
  2. No-image fallback: in v5avg it is the mean of the two in-situ ensembles (v4h_s8, v4oh_s8); in v3 the v4h_s8
     ensemble alone. Rule fixed before running: the v5avg fallback is kept if it is not worse than v3's on test
     and on 2025-07 onwards (1-72 h); otherwise the live code should fall back to A's ensemble alone.

    OPENBLAS_NUM_THREADS=1 python scripts/live/final_check.py
"""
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


def parts(ens_run, img_run, T):
    cA, cB = (load_cfg(ROOT / "configs" / f"trained_{r}.yaml") for r in (ens_run, img_run))
    E = load_preds(cA, "ensemble", H).reindex(T).to_numpy(np.float64)
    R, p, e = (load_preds(cB, m, H).reindex(T).to_numpy(np.float64) for m in ("ridge", "regime_p", "regime_expert"))
    return E, R, p, e


def system(E, R, p, e, W):
    return BL.regime(BL.blend(E, R, BL.per_lead(W["w_ensemble"], H)), p, e, BL.per_lead(W["lambda"], H))


def main():
    WA = json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"]
    WB = json.load(open(RESULTS / "omni_s8" / "weights.json"))["cand_s8"]
    assert WA["ensemble"] == "v4h_s8" and WB["ensemble"] == "v4oh_s8"
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    Yall = pd.DataFrame(np.asarray(ds["Y"], np.float64), index=tt)
    out = RESULTS / "final_check"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    rows, tabs = [], []
    for k in ("test", "holdout"):
        T = tt[cad & (sp == D.SPLIT_CODES[k])]
        Y = Yall.reindex(T).to_numpy()
        EA, R, p, e = parts(WA["ensemble"], WA["image_ridge"], T)
        EB, RB, pB, eB = parts(WB["ensemble"], WB["image_ridge"], T)
        P = {"A": system(EA, R, p, e, WA), "B": system(EB, RB, pB, eB, WB)}
        P["avg"] = (P["A"] + P["B"]) / 2
        P["ensA"], P["ensB"] = EA, EB
        P["ens_mean"] = (EA + EB) / 2

        # 1. block by block (90 days), all leads
        tab = block_table(Y, {n: P[n] for n in ("A", "B", "avg")}, T)
        piv = tab.pivot_table(index="block_start", columns="model", values="TIMSE")[["A", "B", "avg"]]
        n = tab.drop_duplicates("block_start").set_index("block_start")["n_t0"]
        piv = piv.assign(n_t0=n, avg_vs_A=100 * (piv.avg / piv.A - 1), B_vs_A=100 * (piv.B / piv.A - 1))
        piv.insert(0, "period", k)
        tabs.append(piv)
        print(f"\n1. {k}: TIMSE per 90-day block, 1-72 h (avg_vs_A, B_vs_A in %; - = better than A)")
        print(piv.round({"A": 0, "B": 0, "avg": 0, "avg_vs_A": 2, "B_vs_A": 2}).to_string())
        if k == "holdout":
            m = block_table(Y, {n: P[n] for n in ("A", "B", "avg")}, T, block_days=30)
            mp = m.pivot_table(index="block_start", columns="model", values="TIMSE")[["A", "B", "avg"]]
            mp = mp.assign(n_t0=m.drop_duplicates("block_start").set_index("block_start")["n_t0"],
                           avg_vs_A=100 * (mp.avg / mp.A - 1), B_vs_A=100 * (mp.B / mp.A - 1))
            mp.to_csv(out / "holdout_30d.csv")
            print("\n1b. 2025-07 onwards by 30-day periods (one TIMSE per period; noisy, for the trend only)")
            print(mp.round({"A": 0, "B": 0, "avg": 0, "avg_vs_A": 2, "B_vs_A": 2}).to_string())
            print(f"    periods where avg beats A: {int((mp.avg_vs_A < 0).sum())} of {len(mp)}; "
                  f"B beats A: {int((mp.B_vs_A < 0).sum())} of {len(mp)}")

        # 2. no-image fallback: mean of the two ensembles vs A's ensemble alone (and the full systems for scale)
        for leads in ("1-72", "1-24"):
            lo, hi = map(int, leads.split("-"))
            sl = slice(lo - 1, hi)
            t2 = block_table(Y[:, sl], {n: P[n][:, sl] for n in ("ensA", "ensB", "ens_mean", "A")}, T)
            for c, r in (("ens_mean", "ensA"), ("ensB", "ensA"), ("ensA", "A")):
                res = paired(t2, c, r)
                rows.append({"period": k, "leads": leads, **res, "verdict": verdict(res)})
    pd.concat(tabs).to_csv(out / "blocks_90d.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out / "fallback.csv", index=False)
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     better=(df.frac_blocks_better * df.n_blocks).round().astype(int))
    print("\n2. No-image fallback (+ = worse than the reference); ensA = v3 fallback, ens_mean = v5avg fallback, "
          "ensA vs A = what losing the images costs:")
    print(show[["period", "leads", "cand", "ref", "TIMSE_cand", "TIMSE_ref", "mean", "lo", "hi", "better", "n_blocks",
                "verdict"]].round(2).to_string(index=False))
    v = df[(df.cand == "ens_mean") & (df.ref == "ensA") & (df.leads == "1-72")].set_index("period").verdict
    ok = v.get("test") != "worse" and v.get("holdout") != "worse"
    print(f"\nrule 2 (v5avg fallback not worse than v3's on test and 2025-07 onwards): {'PASSES' if ok else 'does not pass'}")
    print("->", out)


if __name__ == "__main__":
    main()
