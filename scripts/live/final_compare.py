#!/usr/bin/env python3
"""All the candidates side by side, for the final choice with Enrique (9 Nov). Stored predictions only.

Candidates (same in-situ ensembles and weights / lambda as A and B; only the image Ridge + regime changes):
  A          candidate s8 (v4h_s8 + x3h_kmunet_s8)                 bundle candidate_v3
  B          OMNI s8 (v4oh_s8 + x3h_kmunet_s8)                     bundle candidate_v4omni
  avg        (A + B) / 2                                            candidate_v5avg
  avg_r25    avg with the image Ridge + regime r25 (to 2023-06)     candidate_v5avg_r25  (ACTIVE)
  avg_r26    avg with r26 (to 2024-06)                              candidate_v5avg_r26
  avg_dino   avg with r25 + DINO features                           candidate_v5avg_r25_dino
  avg_r25r26 mean of avg_r25 and avg_r26 (post hoc idea, informative only: chosen after seeing 2025-07 ->)
Period 2025-07 onwards (6 blocks of 90 d, the only one clean for r25 / r26 / DINO), targets y8 and y0:
TIMSE per block, mean change per block vs the active one (avg_r25) and vs A, months better, the last 90 days,
and the gain in the more active vs the calmer half of the blocks (by the TIMSE of the active candidate).
Test 2021-04 -> 2025-03 only for A, B, avg (the refits were trained on it).

    OPENBLAS_NUM_THREADS=1 python scripts/live/final_compare.py
Output: $SWP_RESULTS/final_compare/{blocks_y8,blocks_y0,summary}.csv
"""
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

IMG = {"": "x3h_kmunet_s8", "_r25": "x3h_kmunet_s8_r25", "_r26": "x3h_kmunet_s8_r26", "_dino": "x3h_kmunet_dino_s8_r25"}
ACTIVE = "avg_r25"


def systems(T):
    WA = json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"]
    WB = json.load(open(RESULTS / "omni_s8" / "weights.json"))["cand_s8"]
    P = {}
    for tag, img in IMG.items():
        if not (run_dir(load_cfg(ROOT / "configs" / f"trained_{img}.yaml")) / "predictions" / "ridge").exists():
            print(f"  (no predictions for {img}: avg{tag} left out)")
            continue
        EA, R, p, e = parts(WA["ensemble"], img, T)
        EB = parts(WB["ensemble"], img, T)[0]
        a, b = sysw(EA, R, p, e, WA["w_ensemble"], WA["lambda"]), sysw(EB, R, p, e, WB["w_ensemble"], WB["lambda"])
        if tag == "":
            P["A"], P["B"] = a, b
        P[f"avg{tag}"] = (a + b) / 2
    if "avg_r25" in P and "avg_r26" in P:
        P["avg_r25r26"] = (P["avg_r25"] + P["avg_r26"]) / 2
    return P


def main():
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    out = RESULTS / "final_compare"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    summ = []
    for period, code in (("2025-07 ->", "holdout"), ("test 2021-04 -> 2025-03", "test")):
        T = tt[cad & (sp == D.SPLIT_CODES[code])]
        Ys = {k: v.reindex(T).to_numpy() for k, v in targets(tt).items()}
        P = systems(T)
        if code == "test":
            P = {k: v for k, v in P.items() if k in ("A", "B", "avg")}
        ref = ACTIVE if ACTIVE in P else "avg"
        print(f"\n===== {period}: {len(T)} issue times, candidates {list(P)}")
        for tgt, Y in Ys.items():
            tab = block_table(Y, P, T)
            piv = tab.pivot_table(index="block_start", columns="model", values="TIMSE")[list(P)]
            if code == "holdout":
                piv.round(0).to_csv(out / f"blocks_{tgt}.csv")
                print(f"\n-- {tgt}: TIMSE per 90-day block (1-72 h)")
                print(piv.round(0).to_string())
            m30 = block_table(Y, P, T, block_days=30).pivot_table(index="block_start", columns="model", values="TIMSE")
            act = piv[ref] >= piv[ref].median()
            for k in P:
                row = {"period": period, "target": tgt, "cand": k, "mean_TIMSE_block": piv[k].mean()}
                for r in dict.fromkeys([ref, "A"]):
                    if k == r:
                        continue
                    res = paired(tab, k, r)
                    rel = 100 * (piv[k] / piv[r] - 1)
                    row.update({f"vs_{r}_mean": 100 * res["mean_rel"], f"vs_{r}_lo": 100 * res["ci_lo"],
                                f"vs_{r}_hi": 100 * res["ci_hi"], f"vs_{r}_blocks": f"{int((rel < 0).sum())}/{len(rel)}",
                                f"vs_{r}_verdict": verdict(res),
                                f"vs_{r}_months": f"{int((m30[k] < m30[r]).sum())}/{len(m30)}"})
                    if code == "holdout":
                        row.update({f"vs_{r}_active_half": rel[act].mean(), f"vs_{r}_calm_half": rel[~act].mean(),
                                    f"vs_{r}_last_block": rel.iloc[-1]})
                summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(out / "summary.csv", index=False)
    for (period, tgt), g in S.groupby(["period", "target"], sort=False):
        print(f"\n== {period}, {tgt}: change per block in % (- = better); CI 95 %, blocks and 30-day months better")
        cols = [c for c in g.columns if c.startswith("vs_") and g[c].notna().any()] + ["mean_TIMSE_block"]
        print(g.set_index("cand")[cols].round(2).to_string())
    print("\nnotes: the refits (r25, r26, DINO) were trained on the test period, so only 2025-07 -> compares them;")
    print("       avg_r25r26 was thought of after seeing 2025-07 -> (post hoc, informative only); the rule chose avg_r25.")
    print("->", out)


if __name__ == "__main__":
    main()
