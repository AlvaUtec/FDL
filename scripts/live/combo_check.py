#!/usr/bin/env python3
"""Cheap post-hoc combinations of what is already trained (4 Nov), judged on test AND on 2025-07 onwards.

All from stored offline predictions, weights chosen on validation (2017-2020) only:
  cand_s8          the adopted candidate (reference)
  avg_s0           mean of cand_s8 and the status-0 candidate (v4h_insitu + x3h_kmunet + regime)
  avg_omni         mean of cand_s8 and the OMNI candidate (v4oh_insitu + x3h_kmunet + regime; tied -0.75 % before)
  avg_3            mean of the three
  rec_mix          (1 - a) cand_s8 + a * 27-day recurrence, a per lead band in 0 .. 0.5 on validation
                   (the recurrence got better than persistence in the recent period); where the recurrence
                   is missing the candidate is kept
Rule fixed before looking: a combination is worth packaging only if it is better than cand_s8 on test
(verdict better) AND not worse on 2025-07 onwards. Targets: status <= 8.

    OPENBLAS_NUM_THREADS=1 python scripts/live/combo_check.py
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

from swp.data.frame import load_frame  # noqa: E402
from swp.eval.paired import block_table, paired, verdict  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

H = 72
SYS = {"cand_s8": ("v4h_s8", "x3h_kmunet_s8", None),
       "cand_s0": ("v4h_insitu", "x3h_kmunet", ([0.80, 0.55, 0.50], [0.75, 1.0, 1.0])),
       "omni": ("v4oh_insitu", "x3h_kmunet", ([0.90, 0.65, 0.55], [0.50, 1.0, 1.0]))}


def build(name, t0, W8):
    a, b, wl = SYS[name]
    w, lam = (W8["w_ensemble"], W8["lambda"]) if wl is None else wl
    cA, cB = load_cfg(ROOT / "configs" / f"trained_{a}.yaml"), load_cfg(ROOT / "configs" / f"trained_{b}.yaml")
    E, R = (load_preds(c, m, H).reindex(t0).to_numpy(np.float64) for c, m in ((cA, "ensemble"), (cB, "ridge")))
    p, e = (load_preds(cB, m, H).reindex(t0).to_numpy(np.float64) for m in ("regime_p", "regime_expert"))
    return BL.regime(BL.blend(E, R, BL.per_lead(w, H)), p, e, BL.per_lead(lam, H))


def main():
    W8 = json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"]
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    sets = {k: tt[cad & (sp == D.SPLIT_CODES[k])] for k in ("val", "test", "holdout")}
    Yall = pd.DataFrame(np.asarray(ds["Y"], np.float64), index=tt)
    v = load_frame(c8["data"])["V"]
    out_rows = []
    P = {}
    for k, T in sets.items():
        tt0 = T.asi8[:, None] + (np.arange(1, H + 1)[None, :] * 3600 - 27 * 86400) * 10**9
        rec = v.reindex(pd.to_datetime(tt0.ravel(), utc=True)).to_numpy(np.float64).reshape(len(T), H)
        P[k] = {n: build(n, T, W8) for n in SYS}
        P[k]["rec"] = rec
        P[k]["Y"] = Yall.reindex(T).to_numpy()
    # recurrence weight per band on validation
    pv = P["val"]
    a_band = []
    for lo, hi in BL.BANDS:
        sl = slice(lo - 1, hi)
        best = None
        for a in np.round(np.arange(0, 0.51, 0.05), 2):
            mix = np.where(np.isfinite(pv["rec"][:, sl]), (1 - a) * pv["cand_s8"][:, sl] + a * pv["rec"][:, sl], pv["cand_s8"][:, sl])
            s = BL.timse90(pv["Y"][:, sl], {"m": mix}, sets["val"])["m"]
            if best is None or s < best[1]:
                best = (a, s)
        a_band.append(float(best[0]))
    print(f"recurrence weight per band (validation): {a_band}", flush=True)
    A = BL.per_lead(a_band, H)[None, :]
    pd.set_option("display.width", 200)
    for k in ("test", "holdout"):
        p = P[k]
        C = {"cand_s8": p["cand_s8"], "avg_s0": (p["cand_s8"] + p["cand_s0"]) / 2,
             "avg_omni": (p["cand_s8"] + p["omni"]) / 2, "avg_3": (p["cand_s8"] + p["cand_s0"] + p["omni"]) / 3,
             "rec_mix": np.where(np.isfinite(p["rec"]), (1 - A) * p["cand_s8"] + A * p["rec"], p["cand_s8"])}
        for leads in ("1-72", "1-24"):
            lo, hi = map(int, leads.split("-"))
            sl = slice(lo - 1, hi)
            tab = block_table(p["Y"][:, sl], {n: x[:, sl] for n, x in C.items()}, sets[k])
            for n in C:
                if n == "cand_s8":
                    continue
                r = paired(tab, n, "cand_s8")
                out_rows.append({"period": k, "leads": leads, **r, "verdict": verdict(r)})
    df = pd.DataFrame(out_rows)
    out = RESULTS / "combo_check"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "combo_check.csv", index=False)
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     better=(df.frac_blocks_better * df.n_blocks).round().astype(int))
    print("vs cand_s8 (+ = worse); test = 2021-04 -> 2025-03 (16 blocks), holdout = 2025-07 onwards (6 blocks):")
    print(show[["period", "leads", "cand", "TIMSE_cand", "TIMSE_ref", "mean", "lo", "hi", "better", "n_blocks", "verdict"]]
          .round(2).to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
