#!/usr/bin/env python3
"""Option B (6 Nov): the s8 candidate with the OMNI in-situ ensemble (v4oh_s8) instead of v4h_s8.

OMNI came out slightly better every time it was tried (status-0 versions: blend -1.3 %, with regime -0.75 %,
average with the s8 candidate -0.62 % better on test), never clearly. Here it is retrained with the ACE status 1-8
rows (as the adopted candidate) and judged as the candidate it would replace:
  omni_s8   v4oh_s8 ensemble + x3h_kmunet_s8 image Ridge + its regime, w and lambda chosen on validation
            (2017-2020, status <= 8 targets), as x7b_gaps.py did for cand_s8
  avg       mean of omni_s8 and cand_s8 (for information: it needs two ensembles in the bundle)
Scored against cand_s8 on test (16 blocks) and 2025-07 onwards (6 blocks). Rule (as for every change this week):
better on test and not worse on 2025-07 onwards. Writes the weights for export_bundle.py --set s8omni
($SWP_RESULTS/omni_s8/weights.json: cand_s8 -> the OMNI system, lag7_s8 / lag13_s8 copied from x7_s8).

    OPENBLAS_NUM_THREADS=1 python scripts/live/omni_s8_check.py
Official score (18 Nov, B3): the same for the mixed-loss runs, w / lambda chosen with the Benchlab ranking metric
(the reference candidate and its weights come from x7b_gaps.py --metric official):
    OPENBLAS_NUM_THREADS=1 python scripts/live/omni_s8_check.py --metric official --key cand_s8_mix \
        --omni-run v4oh_s8_mix --weights-in $SWP_RESULTS/x7_s8_official/x7b_weights.json --out $SWP_RESULTS/omni_s8_official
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


def parts(ens_run, img_run, T):
    cA, cB = load_cfg(ROOT / "configs" / f"trained_{ens_run}.yaml"), load_cfg(ROOT / "configs" / f"trained_{img_run}.yaml")
    g = {"E": load_preds(cA, "ensemble", H), "R": load_preds(cB, "ridge", H), "p": load_preds(cB, "regime_p", H),
         "e": load_preds(cB, "regime_expert", H)}
    return {k: v.reindex(T).to_numpy(np.float64) for k, v in g.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metric", default="timse", choices=sorted(BL.METRICS),
                    help="chooses w / lambda on validation and scores the table: timse (TIMSE_90d) or official")
    ap.add_argument("--weights-in", default=str(RESULTS / "x7_s8" / "x7b_weights.json"),
                    help="x7b_weights.json with the reference candidate (its image Ridge / regime are reused)")
    ap.add_argument("--key", default="cand_s8", help="system of --weights-in that the OMNI candidate would replace")
    ap.add_argument("--omni-run", default="v4oh_s8", help="the OMNI in-situ ensemble run")
    ap.add_argument("--out", default=str(RESULTS / "omni_s8"))
    a = ap.parse_args()
    col = BL.METRICS[a.metric]
    W = json.load(open(a.weights_in))
    w8 = W[a.key]
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    Yall = pd.DataFrame(np.asarray(ds["Y"], np.float64), index=tt)
    sets = {k: tt[cad & (sp == D.SPLIT_CODES[k])] for k in ("val", "test", "holdout")}
    G = {k: {"o": parts(a.omni_run, w8["image_ridge"], T), "c": parts(w8["ensemble"], w8["image_ridge"], T),
             "Y": Yall.reindex(T).to_numpy()} for k, T in sets.items()}
    v = G["val"]
    ok = np.isfinite(v["o"]["E"]).all(1) & np.isfinite(v["o"]["R"]).all(1) & np.isfinite(v["o"]["p"]).all(1)
    w = BL.fit_weights(v["o"]["E"][ok], v["o"]["R"][ok], v["Y"][ok], sets["val"][ok], metric=a.metric)
    bl = BL.blend(v["o"]["E"][ok], v["o"]["R"][ok], BL.per_lead(w, H))
    lam = BL.fit_lambda(bl, v["o"]["p"][ok], v["o"]["e"][ok], v["Y"][ok], sets["val"][ok], metric=a.metric)
    print(f"omni_s8 ({a.omni_run}): w {list(w)}, lambda {list(lam)} (validation, status <= 8, metric {a.metric}); "
          f"cand_s8 ({a.key}): w {w8['w_ensemble']}, lambda {w8['lambda']}", flush=True)

    def system(g, ww, ll):
        return BL.regime(BL.blend(g["E"], g["R"], BL.per_lead(ww, H)), g["p"], g["e"], BL.per_lead(ll, H))

    rows = []
    for k in ("test", "holdout"):
        g = G[k]
        P = {"cand_s8": system(g["c"], w8["w_ensemble"], w8["lambda"]), "omni_s8": system(g["o"], w, lam),
             "ens_omni_s8": g["o"]["E"], "ens_s8": g["c"]["E"]}
        P["avg"] = (P["cand_s8"] + P["omni_s8"]) / 2
        for leads in ("1-72", "1-24"):
            lo, hi = map(int, leads.split("-"))
            sl = slice(lo - 1, hi)
            tab = block_table(g["Y"][:, sl], {n: x[:, sl] for n, x in P.items()}, sets[k])
            for c, r in (("omni_s8", "cand_s8"), ("avg", "cand_s8"), ("ens_omni_s8", "ens_s8")):
                res = paired(tab, c, r, metric=col)
                rows.append({"period": k, "leads": leads, **res, "verdict": verdict(res)})
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "omni_s8_check.csv", index=False)
    Wb = dict(W)
    Wb[a.key] = {"w_ensemble": [float(x) for x in w], "lambda": [float(x) for x in lam], "ensemble": a.omni_run,
                 "image_ridge": w8["image_ridge"], "regime": w8["regime"], "fit_on": "validation targets of v4h_s8",
                 "fit_metric": a.metric}
    json.dump(Wb, open(out / "weights.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     better=(df.frac_blocks_better * df.n_blocks).round().astype(int))
    print("\n(+ = worse than the reference); test 16 blocks, holdout = 2025-07 onwards (6 blocks):")
    print(show[["period", "leads", "cand", "ref", f"{col}_cand", f"{col}_ref", "mean", "lo", "hi", "better", "n_blocks",
                "verdict"]].round(2).to_string(index=False))
    t = df[(df.cand == "omni_s8") & (df.leads == "1-72")].set_index("period")
    passed = t.at["test", "verdict"] == "better" and t.at["holdout", "verdict"] != "worse"
    if a.metric == "timse":
        print(f"\nrule (better on test, not worse on 2025-07 onwards, all leads): {'PASSES' if passed else 'does not pass'}")
    else:
        print(f"\n(metric {a.metric}: this table is informative; the B3 rule is applied by scripts/live/mix_check.py)")
    print("->", out)


if __name__ == "__main__":
    main()
