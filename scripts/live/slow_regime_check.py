#!/usr/bin/env python3
"""Slow regime (4 Nov): can a second, "slow" regime correction remove part of the upward bias with slow wind?

The s8 candidate overestimates slow wind (bias +62 km/s in declines, +75 in calm slow periods, test): with
TIMSE that is the right hedge while a fast stream cannot be ruled out. The fast regime (X3e-2) worked because
it is conditional on a detector; this is its mirror image, applied on top of the candidate:
    y'' = y' + mu * q * (slow_expert - y')
y' = candidate s8 (blend + fast regime), q = P(V < 400) of a detector per lead, slow_expert = Ridge trained
only on hours with V <= 450 (scripts/trained/train_regime.py --below), mu per lead band chosen on validation
(2017-2020, grid 0 .. 1). Scored on test (16 blocks) and on 2025-07 onwards (6 blocks), status <= 8 targets.
Rule fixed before looking: adopt only if better on test (verdict better) and not worse on 2025-07 onwards.
Also prints MAE / bias by observed speed, to check it helps slow hours without hurting fast ones.

    OPENBLAS_NUM_THREADS=1 python scripts/live/slow_regime_check.py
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
BINS = [0, 400, 450, 550, 2000]


def main():
    W = json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"]
    cA = load_cfg(ROOT / "configs" / f"trained_{W['ensemble']}.yaml")
    cB = load_cfg(ROOT / "configs" / f"trained_{W['image_ridge']}.yaml")
    ds, _ = D.load(run_dir(cA) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, cA["evaluate"]["issue_hours_utc"])
    Yall = pd.DataFrame(np.asarray(ds["Y"], np.float64), index=tt)
    sets = {k: tt[cad & (sp == D.SPLIT_CODES[k])] for k in ("val", "test", "holdout")}
    log = json.load(open(run_dir(cB) / "models" / "regime_slow" / "log.json"))
    print(f"slow regime: detector V < {log['thr']:.0f}, expert on V <= {log['expert_thr']:.0f}", flush=True)
    G = {}
    for k, T in sets.items():
        g = {"E": load_preds(cA, "ensemble", H), "R": load_preds(cB, "ridge", H), "p": load_preds(cB, "regime_p", H),
             "e": load_preds(cB, "regime_expert", H), "q": load_preds(cB, "regime_slow_p", H),
             "s": load_preds(cB, "regime_slow_expert", H)}
        g = {n: x.reindex(T).to_numpy(np.float64) for n, x in g.items()}
        g["cand"] = BL.regime(BL.blend(g["E"], g["R"], BL.per_lead(W["w_ensemble"], H)), g["p"], g["e"],
                              BL.per_lead(W["lambda"], H))
        g["Y"] = Yall.reindex(T).to_numpy()
        G[k] = g
    v = G["val"]
    ok = np.isfinite(v["cand"]).all(1) & np.isfinite(v["q"]).all(1)
    mu = BL.fit_lambda(v["cand"][ok], v["q"][ok], v["s"][ok], v["Y"][ok], sets["val"][ok],
                       grid=tuple(np.round(np.arange(0, 1.01, 0.1), 2)))
    print(f"mu per band (validation): {list(mu)}", flush=True)
    MU = BL.per_lead(mu, H)
    rows, spd = [], []
    for k in ("test", "holdout"):
        g = G[k]
        new = BL.regime(g["cand"], g["q"], g["s"], MU)
        for leads in ("1-72", "1-24"):
            lo, hi = map(int, leads.split("-"))
            sl = slice(lo - 1, hi)
            tab = block_table(g["Y"][:, sl], {"cand+slow": new[:, sl], "cand": g["cand"][:, sl]}, sets[k])
            r = paired(tab, "cand+slow", "cand")
            rows.append({"period": k, "leads": leads, **r, "verdict": verdict(r)})
        y = g["Y"].ravel()
        for name, x in (("cand", g["cand"]), ("cand+slow", new)):
            e = x.ravel() - y
            m = np.isfinite(e)
            b = pd.cut(y[m], BINS, right=False)
            t = pd.DataFrame({"bin": b, "e": e[m]}).groupby("bin", observed=True).e
            for bn, mae, bias, n in zip(t.mean().index, t.apply(lambda s: s.abs().mean()), t.mean(), t.size()):
                spd.append({"period": k, "model": name, "V_obs": str(bn), "n": int(n), "MAE": mae, "bias": bias})
        # detector skill on this split (lead 24, 48)
        for kk in (24, 48):
            yy, qq = g["Y"][:, kk - 1], g["q"][:, kk - 1]
            mm = np.isfinite(yy) & np.isfinite(qq)
            lab = (yy[mm] < log["thr"]).astype(float)
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(lab, qq[mm]) if 0 < lab.mean() < 1 else np.nan
            print(f"  {k}: slow detector lead {kk} h AUC {auc:.3f}, V < {log['thr']:.0f} in {100 * lab.mean():.1f} % of hours")
    df, S = pd.DataFrame(rows), pd.DataFrame(spd)
    out = RESULTS / "slow_regime"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "slow_regime_check.csv", index=False)
    S.to_csv(out / "by_speed.csv", index=False)
    json.dump({"mu": [float(x) for x in mu]}, open(out / "mu.json", "w"))
    pd.set_option("display.width", 200)
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     better=(df.frac_blocks_better * df.n_blocks).round().astype(int))
    print("\ncand + slow regime vs cand (+ = worse); test 16 blocks, holdout = 2025-07 onwards:")
    print(show[["period", "leads", "TIMSE_cand", "TIMSE_ref", "mean", "lo", "hi", "better", "n_blocks", "verdict"]]
          .round(2).to_string(index=False))
    print("\nMAE / bias by observed speed (km/s):")
    print(S.pivot_table(index=["period", "V_obs"], columns="model", values=["MAE", "bias"]).round(1).to_string())
    print("->", out)


if __name__ == "__main__":
    main()
