#!/usr/bin/env python3
"""A + B average, in depth (9 Nov): the final submission is the A + B average (bundle candidate_v5avg); A stays
fixed. Two questions: where does the average gain or lose, and can A and B be combined better than 50 / 50? Stored predictions only, both target conventions (y8 = status <= 8, as decided; y0 = status 0 only,
in case the official series keeps only those).

Diagnostics (test and 2025-07 onwards):
  by_lead     avg vs A per 6-hour lead bin (TIMSE_90d, paired over blocks)
  by_speed    MAE and bias of A, B and avg by observed speed
  errors      correlation of the errors of A and B per lead band and the variance reduction of averaging
              (the less correlated, the more averaging helps)
  activity    per 90-day block: avg vs A against how active the block was (TIMSE of A); Spearman rho
Three alternatives to the 50 / 50 average, all chosen on validation (2017-2020, status <= 8 targets), never on test:
  mix         y = a A + (1 - a) B with a per lead band (grid 0 .. 1, step 0.1); avg is a = 0.5
  gate        the same with a per lead band AND per bin of the fast-wind probability p of the regime detector
              (p < 0.1, 0.1-0.3, >= 0.3; A and B share it): B / avg gain in active periods and lose in calm ones
              (final_check.py), so the weight may need to depend on how active the wind is expected to be
  C           one system on the mean of the two in-situ ensembles: blend with the image Ridge + regime, w and
              lambda fitted on validation (as for A and B)
Rule fixed before running: an alternative replaces avg only if it is better than avg on test with y8 targets
(verdict better) and not worse than avg on 2025-07 onwards with y8, nor on test or 2025-07 onwards with y0
(1-72 h). Otherwise avg stays as packaged (bundle candidate_v5avg).

    OPENBLAS_NUM_THREADS=1 python scripts/live/avg_deep.py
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
BANDS = ("1-72", "1-24", "25-48", "49-72")
SPEED = [0, 400, 450, 550, 700, 2000]
PBINS = [0.0, 0.1, 0.3, 1.01]
GRID = np.round(np.arange(0, 1.01, 0.1), 1)


def fit_gate(A, B, p, Y, T, metric="timse"):
    """Weight of A per (lead band, p bin) minimising the validation TIMSE_90d of the band (metric="official":
    the Benchlab score per 90-day block, 18 Nov); coordinate descent over the p bins (2 passes), starting from
    0.5. Returns a (3 bands, 3 bins) array."""
    W = np.full((len(BL.BANDS), len(PBINS) - 1), 0.5)
    for i, (lo, hi) in enumerate(BL.BANDS):
        s = slice(lo - 1, hi)
        bins = np.digitize(p[:, s], PBINS) - 1
        for _ in range(2):
            for j in range(len(PBINS) - 1):
                cand = {}
                for a in GRID:
                    w = W[i][bins]
                    w = np.where(bins == j, a, w)
                    cand[f"{a:.1f}"] = w * A[:, s] + (1 - w) * B[:, s]
                W[i, j] = float(BL.score90(Y[:, s], cand, T, metric).idxmin())
    return W


def apply_gate(A, B, p, W):
    out = np.empty_like(A)
    for i, (lo, hi) in enumerate(BL.BANDS):
        s = slice(lo - 1, hi)
        w = W[i][np.clip(np.digitize(p[:, s], PBINS) - 1, 0, len(PBINS) - 2)]
        out[:, s] = w * A[:, s] + (1 - w) * B[:, s]
    return out


def parts(ens_run, img_run, T):
    cA, cB = (load_cfg(ROOT / "configs" / f"trained_{r}.yaml") for r in (ens_run, img_run))
    E = load_preds(cA, "ensemble", H).reindex(T).to_numpy(np.float64)
    R, p, e = (load_preds(cB, m, H).reindex(T).to_numpy(np.float64) for m in ("ridge", "regime_p", "regime_expert"))
    return E, R, p, e


def sysw(E, R, p, e, w, lam):
    return BL.regime(BL.blend(E, R, BL.per_lead(w, H)), p, e, BL.per_lead(lam, H))


def sl(leads):
    lo, hi = map(int, leads.split("-"))
    return slice(lo - 1, hi)


def targets(tt):
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds8, _ = D.load(run_dir(c8) / "dataset")
    t8 = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds8["t0"]), utc=True))
    Y8 = pd.DataFrame(np.asarray(ds8["Y"], np.float64), index=t8).reindex(tt)
    c0 = load_cfg(ROOT / "configs" / "trained_v4h_insitu.yaml")
    ds0, _ = D.load(run_dir(c0) / "dataset")
    t0 = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds0["t0"]), utc=True))
    Y0 = pd.DataFrame(np.asarray(ds0["Y"], np.float64), index=t0)
    Y0 = Y0[~Y0.index.duplicated()].reindex(tt)
    both = np.isfinite(Y0.to_numpy()) & np.isfinite(Y8.to_numpy())
    assert np.abs(Y0.to_numpy()[both] - Y8.to_numpy()[both]).max() < 1e-3, "status-0 targets differ"
    return {"y8": Y8, "y0": Y0}


def main():
    WA = json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"]
    WB = json.load(open(RESULTS / "omni_s8" / "weights.json"))["cand_s8"]
    assert WA["ensemble"] == "v4h_s8" and WB["ensemble"] == "v4oh_s8" and WA["image_ridge"] == WB["image_ridge"]
    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    Ys = targets(tt)
    sets = {k: tt[cad & (sp == D.SPLIT_CODES[k])] for k in ("val", "test", "holdout")}
    out = RESULTS / "avg_deep"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    P, Y = {}, {}
    for k, T in sets.items():
        EA, R, p, e = parts(WA["ensemble"], WA["image_ridge"], T)
        EB, _, _, _ = parts(WB["ensemble"], WB["image_ridge"], T)
        P[k] = {"A": sysw(EA, R, p, e, WA["w_ensemble"], WA["lambda"]),
                "B": sysw(EB, R, p, e, WB["w_ensemble"], WB["lambda"]), "EA": EA, "EB": EB, "R": R, "p": p, "e": e}
        P[k]["avg"] = (P[k]["A"] + P[k]["B"]) / 2
        Y[k] = {t: Ys[t].reindex(T).to_numpy() for t in Ys}

    # alternatives, chosen on validation with y8 targets
    v, Tv, Yv = P["val"], sets["val"], Y["val"]["y8"]
    ok = np.isfinite(v["A"]).all(1) & np.isfinite(v["B"]).all(1)
    a_band = []
    for lo, hi in BL.BANDS:
        s = slice(lo - 1, hi)
        cand = {f"{a:.1f}": a * v["A"][ok, s] + (1 - a) * v["B"][ok, s] for a in np.round(np.arange(0, 1.01, 0.1), 1)}
        a_band.append(float(BL.timse90(Yv[ok][:, s], cand, Tv[ok]).idxmin()))
    okg = ok & np.isfinite(v["p"]).all(1)
    WG = fit_gate(v["A"][okg], v["B"][okg], v["p"][okg], Yv[okg], Tv[okg])
    EM = (v["EA"] + v["EB"]) / 2
    okc = ok & np.isfinite(EM).all(1) & np.isfinite(v["R"]).all(1) & np.isfinite(v["p"]).all(1)
    wC = BL.fit_weights(EM[okc], v["R"][okc], Yv[okc], Tv[okc])
    lamC = BL.fit_lambda(BL.blend(EM[okc], v["R"][okc], BL.per_lead(wC, H)), v["p"][okc], v["e"][okc], Yv[okc], Tv[okc])
    print(f"validation: mix weight of A per band {a_band} (avg = 0.5); C (ensemble mean): w {list(wC)}, lambda {list(lamC)}",
          flush=True)
    print("validation: gate weight of A per band (rows 1-24 / 25-48 / 49-72 h) x p bin (p < 0.1, 0.1-0.3, >= 0.3):\n"
          + "\n".join(f"   {r}" for r in WG.tolist()), flush=True)
    A = BL.per_lead(a_band, H)[None, :]
    for k in ("test", "holdout"):
        q = P[k]
        q["mix"] = A * q["A"] + (1 - A) * q["B"]
        q["gate"] = apply_gate(q["A"], q["B"], q["p"], WG)
        q["C"] = sysw((q["EA"] + q["EB"]) / 2, q["R"], q["p"], q["e"], wC, lamC)

    rows, lead_rows, spd_rows, err_rows, act_rows = [], [], [], [], []
    models = ("A", "B", "avg", "mix", "gate", "C")
    for k in ("test", "holdout"):
        T, q = sets[k], P[k]
        for tgt in ("y8", "y0"):
            Yk = Y[k][tgt]
            for leads in BANDS:
                s = sl(leads)
                tab = block_table(Yk[:, s], {m: q[m][:, s] for m in models}, T)
                for c, r in (("avg", "A"), ("mix", "avg"), ("gate", "avg"), ("C", "avg"), ("B", "A")):
                    res = paired(tab, c, r)
                    rows.append({"period": k, "target": tgt, "leads": leads, **res, "verdict": verdict(res)})
                if leads == "1-72":         # activity: gain per block vs how active the block was
                    piv = tab.pivot_table(index="block_start", columns="model", values="TIMSE")
                    for b, r_ in piv.iterrows():
                        act_rows.append({"period": k, "target": tgt, "block_start": b, "TIMSE_A": r_["A"],
                                         "avg_vs_A": 100 * (r_["avg"] / r_["A"] - 1), "B_vs_A": 100 * (r_["B"] / r_["A"] - 1)})
            if tgt == "y8":
                for lo in range(1, H + 1, 6):           # by 6-hour lead bin
                    s = slice(lo - 1, lo + 5)
                    tab = block_table(Yk[:, s], {m: q[m][:, s] for m in ("A", "avg")}, T)
                    res = paired(tab, "avg", "A", n_boot=1000)
                    lead_rows.append({"period": k, "leads": f"{lo}-{lo + 5}", "mean": 100 * res["mean_rel"],
                                      "lo": 100 * res["ci_lo"], "hi": 100 * res["ci_hi"],
                                      "better": round(res["frac_blocks_better"] * res["n_blocks"]), "n_blocks": res["n_blocks"]})
                y = Yk.ravel()
                m_ok = np.isfinite(y) & np.isfinite(q["A"].ravel()) & np.isfinite(q["B"].ravel())
                b = pd.cut(y[m_ok], SPEED, right=False)
                for m in ("A", "B", "avg"):
                    err = q[m].ravel()[m_ok] - y[m_ok]
                    g = pd.DataFrame({"bin": b, "e": err}).groupby("bin", observed=True).e
                    for bn, mae, bias, n in zip(g.mean().index, g.apply(lambda x: x.abs().mean()), g.mean(), g.size()):
                        spd_rows.append({"period": k, "model": m, "V_obs": str(bn), "n": int(n), "MAE": mae, "bias": bias})
                for leads in BANDS[1:]:
                    s = sl(leads)
                    eA, eB = (q[m][:, s] - Yk[:, s] for m in ("A", "B"))
                    mm = np.isfinite(eA) & np.isfinite(eB)
                    eA, eB = eA[mm], eB[mm]
                    va, vb, vm = eA.var(), eB.var(), ((eA + eB) / 2).var()
                    err_rows.append({"period": k, "leads": leads, "corr_eA_eB": float(np.corrcoef(eA, eB)[0, 1]),
                                     "sd_A": float(np.sqrt(va)), "sd_B": float(np.sqrt(vb)),
                                     "var_avg_vs_A_%": 100 * (vm / va - 1), "mean_err_A": float(eA.mean()),
                                     "mean_err_B": float(eB.mean())})

    df = pd.DataFrame(rows)
    df.to_csv(out / "compare.csv", index=False)
    for name, x in (("by_lead", lead_rows), ("by_speed", spd_rows), ("errors", err_rows), ("activity", act_rows)):
        pd.DataFrame(x).to_csv(out / f"{name}.csv", index=False)
    json.dump({"mix_weight_A": a_band, "gate_weight_A": WG.tolist(), "gate_p_bins": PBINS, "C_w": [float(x) for x in wC], "C_lambda": [float(x) for x in lamC]},
              open(out / "alternatives.json", "w"), indent=1)

    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     better=(df.frac_blocks_better * df.n_blocks).round().astype(int))
    cols = ["period", "target", "leads", "cand", "ref", "TIMSE_cand", "TIMSE_ref", "mean", "lo", "hi", "better",
            "n_blocks", "verdict"]
    print("\n1. Comparisons (+ = worse than the reference); test 16 blocks, holdout = 2025-07 onwards (6 blocks)")
    print(show[show.leads == "1-72"][cols].round(2).to_string(index=False))
    print("\n   by lead band (avg vs A and the alternatives vs avg):")
    print(show[(show.leads != "1-72") & show.ref.eq("avg") | (show.leads != "1-72") & show.cand.eq("avg")][cols]
          .round(2).to_string(index=False))
    print("\n2. avg vs A by 6-hour lead bin (y8, %; - = avg better):")
    print(pd.DataFrame(lead_rows).pivot_table(index="leads", columns="period", values=["mean", "better"], sort=False)
          .round(2).to_string())
    print("\n3. MAE / bias by observed speed (y8, km/s):")
    print(pd.DataFrame(spd_rows).pivot_table(index=["period", "V_obs"], columns="model", values=["MAE", "bias"], sort=False)
          .round(1).to_string())
    print("\n4. Errors of A and B (y8): correlation and variance of the average vs A")
    print(pd.DataFrame(err_rows).round(3).to_string(index=False))
    act = pd.DataFrame(act_rows)
    from scipy.stats import spearmanr
    print("\n5. Gain vs block activity (1-72 h): Spearman rho between TIMSE of A and avg_vs_A (negative = gains more "
          "in active blocks)")
    for (k, tgt), g in act.groupby(["period", "target"]):
        rho, pv = spearmanr(g.TIMSE_A, g.avg_vs_A)
        top = g[g.TIMSE_A >= g.TIMSE_A.median()].avg_vs_A.mean()
        bot = g[g.TIMSE_A < g.TIMSE_A.median()].avg_vs_A.mean()
        print(f"   {k:8s} {tgt}: rho {rho:+.2f} (p {pv:.2f}, {len(g)} blocks); avg_vs_A in the more active half "
              f"{top:+.2f} %, in the calmer half {bot:+.2f} %")

    def ver(per, tgt, c, r="avg"):
        s = df[(df.period == per) & (df.target == tgt) & (df.cand == c) & (df.ref == r) & (df.leads == "1-72")]
        return s.verdict.iloc[0] if len(s) else "n/a"
    print("\n6. Rule (replace avg only if better on test y8, and not worse on 2025-07 y8 nor test / 2025-07 y0):")
    for c in ("mix", "gate", "C"):
        ok_ = ver("test", "y8", c) == "better" and all(ver(p_, t_, c) != "worse"
                                                      for p_, t_ in (("holdout", "y8"), ("test", "y0"), ("holdout", "y0")))
        print(f"   {c}: {'PASSES -> replace avg' if ok_ else 'does not pass -> avg stays'}")
    print("->", out)


if __name__ == "__main__":
    main()
