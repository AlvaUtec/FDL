#!/usr/bin/env python3
"""Phase D (18 Nov night, claude/fase_d_fdl.md section 1): two more checks with the official Benchlab score on top of
the adopted mixed-loss system. Stored predictions only, CPU. Nothing is refitted except what each piece says.
The rules were fixed in claude/fase_d_fdl.md before any number was seen and are applied here as written. 2025-07 ->
has been looked at many times, so both pieces look at it ONLY after their clean periods pass (the decision is the
same as evaluating everything; a piece that fails earlier is simply not shown there).

  d2  "mix4": cand = mean of four complete systems instead of two:
        A_mix, B_mix      v4h_s8_mix / v4oh_s8_mix + image Ridge and regime *_mix, w / lambda of the adopted bundle
        A_timse, B_timse  v4h_s8 / v4oh_s8 + the TIMSE image Ridge and regime, w / lambda = "ow" of mix_check.py
                          (the active runs with weights chosen on validation with the official score)
      No weight is refitted. RULE D2: mix4 replaces the cand of the mix only if
        (1) validation 2017-04 -> 2020, y8, TIMSE weight: mean change per 90-day block < 0, bootstrap 95 % CI upper
            bound < 0 and >= 60 % of blocks better;
        (2) test 2021-04 -> 2025-03, y8: mean < 0 and CI upper bound < 0;
        and only then (3) 2025-07 ->, y8: mean <= 0, and not worse than +0.2 % with y0 targets nor with the v / v^2
            weights. If (1) or (2) fail, 2025-07 -> is not computed.
  d3  Monotone map of the output per lead band, fitted on validation 2017-04 -> 2020 on --cand (Collin et al. 2024,
      arXiv 2410.05068: the output is mapped to the distribution of the observations):
        qmap     quantile mapping: nodes at the quantiles 0.01, 0.05, 0.10, ..., 0.95, 0.99 of the prediction ->
                 the same quantiles of the observed y8 (pairs of the band pooled), linear in between, slope 1 outside
        qmap_a   the same map applied partially, y + alpha * (qmap(y) - y), alpha per band from {0, 0.25, 0.5, 0.75, 1}
                 by the official score on validation (alpha = 1 is qmap, alpha = 0 the identity). Added by the
                 experiments chat before any number was seen: a full quantile map inflates the variance of a
                 regression output (Collin's own timeline RMSE rises 68.1 -> 75.1 while the peak RMSE falls), and
                 the score is half plain RMSE
        qmap_p   the map applied only upwards and only as far as the regime detector says fast wind is coming:
                 y + min(1, beta * p) * max(qmap(y) - y, 0), p = P(V >= 550) of the regime submodel, beta per band
                 from {0, 0.5, 1, 1.5, 2} by the official score on validation. Alvaro's idea (18 Nov 20:57, before
                 any number was seen): "if we know they are coming, use that one instead of the other"
        boxcox   Collin's parametric version (Box-Cox of predictions and of observations, standardise, invert):
                 reported on validation and test only, never a candidate
      RULE D3 (route A's): the map is adopted if (a) test, y8: mean < 0, CI upper bound < 0, >= 60 % of blocks;
      (b) 2025-07 ->, y8: mean < 0 and >= 4/6 blocks; (c) 2025-07 ->: not worse than +0.2 % with y0 nor v / v^2.
      Order fixed before running: qmap first; qmap_a only if qmap fails (a); qmap_p only if both fail (a). Only the
      first one that passes (a) is evaluated on 2025-07 ->, and if it fails there no other one is tried. qmap and
      qmap_a are plain node maps (rules["qmap"] of the bundle); qmap_p would also need the detector's p in the live
      map (not written: only if it passes (a)). Also printed: RMSE and bias by observed speed (< 400, 400-550, 550-700, >= 700 km/s)
      before and after, to see whether a gain comes from the fast tail or from flattening the slow wind.
      --cand: mix (default; informative unless the final cand is the mix), stack (D1: the stacked members of
      phase_c_extra.py) or mix4. The map goes on the FINAL cand once (fase_d section 1, "Orden y combinacion").

    OPENBLAS_NUM_THREADS=1 python scripts/live/phase_d_check.py [--only d2,d3] [--cand mix|stack|mix4]
Output: $SWP_RESULTS/phase_d/d2_{candidates,blocks,checks}.csv, d2_decision.json; d3_<cand>_{candidates,blocks,
checks,bins}.csv, d3_<cand>_decision.json (its "qmap", present only when the rule passes, is what
export_bundle.py --qmap reads).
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

import mix_check as MC  # noqa: E402
import phase_c_check as PC  # noqa: E402

from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

H = 72
Q_NODES = np.round(np.r_[0.01, np.arange(0.05, 0.951, 0.05), 0.99], 2)      # 19 nodes + the two extremes
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BETAS = (0.0, 0.5, 1.0, 1.5, 2.0)
CLIP = (200.0, 1500.0)                                                     # as the live forecast
SPEED_BINS = ((-np.inf, 400.0, "< 400"), (400.0, 550.0, "400-550"), (550.0, 700.0, "550-700"), (700.0, np.inf, ">= 700"))
P_ = lambda x: "PASS" if x else "fail"  # noqa: E731


# ------------------------------------------------------------------------------------------------ systems
def load_ow():
    """w / lambda of the active (TIMSE) runs chosen on validation with the official score ("ow" of mix_check.py)."""
    w = json.load(open(RESULTS / "mix_check_mix" / "decision.json"))["weights_ow"]
    return [w["A"], w["B"]]


def load_stack():
    if not hasattr(BL, "stack_members"):
        raise SystemExit("--cand stack needs the phase D live code (swp.live.blend.stack_members): git pull first")
    return json.load(open(RESULTS / "phase_c" / "extra_choices.json"))["stack"]


def nodes_map(y, q, bands=BL.BANDS):
    """The map of the nodes q = {"x": [[..] per band], "y": [[..] per band]}: piecewise linear through them and with
    slope 1 outside (the offset of the end node continues). The same arithmetic as swp.live.blend.qmap, the function
    the live forecast calls (tests/test_phase_d_live.py checks that the two agree); kept here so that this script
    runs on the repository as it was before the phase D live code."""
    y = np.asarray(y, np.float64)
    out = y.copy()
    for (lo, hi), xs, ys in zip(bands, q["x"], q["y"]):
        xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
        v = y[..., lo - 1:hi]
        out[..., lo - 1:hi] = np.interp(v, xs, ys) + (v - np.clip(v, xs[0], xs[-1]))
    return out


def build(S, period, Wow=None, stack=None):
    """{name: (N, H)} for one period. Validation / test use the 2010-2016 image Ridges (clean), 2025-07 -> the r26
    ones (as submitted), exactly as mix_check.py / phase_c_check.py."""
    T = S["per"][period]
    recent = period == "recent"
    img_m = PC.IMG_LIVE_M if recent else PC.IMG_VAL_M
    out = {f"{k}_mix": MC.member(e, img_m, T, w) for k, e, w in zip("AB", PC.ENS_M, S["Wmix"])}
    out["mix"] = (out["A_mix"] + out["B_mix"]) / 2
    out["p_regime"] = MC.preds(img_m, "regime_p", T)        # P(V >= 550) of the regime submodel of the mix (for qmap_p)
    if Wow is not None:
        img_t = MC.IMG_LIVE if recent else MC.IMG_VAL
        out.update({f"{k}_timse": MC.member(e, img_t, T, w) for k, e, w in zip("AB", MC.ENS, Wow)})
        out["timse_ow"] = (out["A_timse"] + out["B_timse"]) / 2
        out["mix4"] = (out["A_mix"] + out["B_mix"] + out["A_timse"] + out["B_timse"]) / 4
    if stack is not None:
        R, p, e = (MC.preds(img_m, m, T) for m in ("ridge", "regime_p", "regime_expert"))
        mem = []
        for en, c in zip(PC.ENS_M, stack):
            fam = {f: MC.preds(en, f, T) for f in ("ridge", "xgb", "nn")}
            st = BL.stack_members({**fam, "image": R}, c["weights_ridge_xgb_nn_image"], H)
            mem.append(BL.regime(st, p, e, BL.per_lead(c["lambda"], H)))
        out["stack"] = sum(mem) / len(mem)
    return out


def row(K, period, tgt, w, cand, ref):
    r = K[(K.period == period) & (K.target == tgt) & (K.weight == w) & (K.cand == cand) & (K.ref == ref)]
    return r.iloc[0] if len(r) else None


def fmt(r):
    return "missing" if r is None else f"{r['mean_%']:+.2f} % [{r['lo_%']:+.2f}, {r['hi_%']:+.2f}] {r['better']}"


# ------------------------------------------------------------------------------------------------ rules
def rule_d2_clean(K, cand="mix4", ref="mix"):
    """(1) validation and (2) test of rule D2. A missing row fails."""
    v, t = row(K, "val", PC.HEAD_T, PC.HEAD_W, cand, ref), row(K, "test", PC.HEAD_T, PC.HEAD_W, cand, ref)
    ok1 = v is not None and v["mean_%"] < 0 and v["hi_%"] < 0 and v["frac_better"] >= 0.6
    ok2 = t is not None and t["mean_%"] < 0 and t["hi_%"] < 0
    return bool(ok1), bool(ok2)


def rule_d2_recent(K, cand="mix4", ref="mix"):
    """(3) of rule D2: 2025-07 ->, y8 mean <= 0; y0 / v / v^2 not worse than +0.2 %."""
    m = row(K, "recent", PC.HEAD_T, PC.HEAD_W, cand, ref)
    cs = [row(K, "recent", t_, w_, cand, ref) for t_, w_ in PC.ALT]
    return bool(m is not None and m["mean_%"] <= 0 and all(c is not None and c["mean_%"] <= 0.2 for c in cs))


def rule_d3_test(K, cand, ref):
    """(a) of rule D3 (route A's): test, y8: mean < 0, CI upper bound < 0, >= 60 % of blocks."""
    t = row(K, "test", PC.HEAD_T, PC.HEAD_W, cand, ref)
    return bool(t is not None and t["mean_%"] < 0 and t["hi_%"] < 0 and t["frac_better"] >= 0.6)


def rule_d3_recent(K, cand, ref):
    """(b), (c) of rule D3: 2025-07 ->, y8: mean < 0 and >= 4/6 blocks; y0 / v / v^2 not worse than +0.2 %."""
    m = row(K, "recent", PC.HEAD_T, PC.HEAD_W, cand, ref)
    cs = [row(K, "recent", t_, w_, cand, ref) for t_, w_ in PC.ALT]
    ok_b = m is not None and m["mean_%"] < 0 and m["frac_better"] >= 4 / 6 - 1e-9
    ok_c = all(c is not None and c["mean_%"] <= 0.2 for c in cs)
    return bool(ok_b), bool(ok_c)


# ------------------------------------------------------------------------------------------------ D2
def d2(S, out):
    print("\n" + "=" * 30 + " D2: cand of four members (mix4), rule D2 " + "=" * 30)
    Wow = load_ow()
    for k, w in zip("AB", Wow):
        print(f"  {k}_timse ('ow', official weights of the active runs, not refitted): w {w['w_ensemble']}  lambda {w['lambda']}")
    rows, blocks, checks = [], [], []
    names = ["mix", "mix4", "timse_ow", "A_mix", "B_mix", "A_timse", "B_timse"]
    for period in ("val", "test"):
        M = build(S, period, Wow)
        PC.score(period, {k: M[k] for k in names}, S["Ys"], S["per"][period], [("mix4", "mix"), ("timse_ow", "mix")],
                 rows, blocks, checks)
    K = pd.DataFrame(checks)
    ok1, ok2 = rule_d2_clean(K)
    ok3 = None
    if ok1 and ok2:
        M = build(S, "recent", Wow)
        PC.score("recent", {k: M[k] for k in ("mix", "mix4")}, S["Ys"], S["per"]["recent"], [("mix4", "mix")],
                 rows, blocks, checks)
    C, K = PC.save(out, "d2", rows, blocks, checks)
    for period in ("val", "test"):
        PC.show(C, period, names)
    print("\n== paired vs the mix, % change of the official score per 90-day block (- = better); validation and test")
    print(K[(K.period != "recent") & (K.weight == PC.HEAD_W)].round(2).to_string(index=False))
    print(f"\nRULE D2, mix4 vs mix: (1) validation {fmt(row(K, 'val', 'y8', 'timse', 'mix4', 'mix'))} -> {P_(ok1)} | "
          f"(2) test {fmt(row(K, 'test', 'y8', 'timse', 'mix4', 'mix'))} -> {P_(ok2)}")
    if ok1 and ok2:
        ok3 = rule_d2_recent(K)
        PC.show(C, "recent", ["mix", "mix4"])
        print(K[K.period == "recent"].round(2).to_string(index=False))
        print(f"RULE D2 (3) 2025-07 ->: {PC.HEAD_T} {fmt(row(K, 'recent', PC.HEAD_T, PC.HEAD_W, 'mix4', 'mix'))}; {" / ".join(t + " " + w for t, w in PC.ALT)} <= +0.2 % "
              f"-> {P_(ok3)}")
    else:
        print("RULE D2 (3): 2025-07 -> NOT computed (the rule looks at it only after validation and test pass)")
    passed = bool(ok1 and ok2 and ok3)
    print(f"D2 -> {'mix4 PASSES rule D2' if passed else 'mix4 does NOT replace the cand of the mix'}")
    json.dump({"rule": "val: mean < 0, CI upper < 0, >= 60 % blocks; test: mean < 0, CI upper < 0; then 2025-07 ->: "
                       "y8 mean <= 0, y0 / v / v2 <= +0.2 %", "validation": ok1, "test": ok2, "recent": ok3,
               "pass": passed, "weights_timse_members": dict(zip("AB", Wow))}, open(out / "d2_decision.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ D3
def band_pairs(P, Y, lo, hi):
    p, y = P[:, lo - 1:hi], Y[:, lo - 1:hi]
    ok = np.isfinite(p) & np.isfinite(y)
    return p[ok], y[ok]


def fit_qmap(P, Y, q=Q_NODES, bands=BL.BANDS):
    """Quantile-mapping nodes per band: x = quantiles of the prediction, y = the same quantiles of the observation
    (pairs of the band pooled). x is made strictly increasing and y non-decreasing."""
    X, Yq = [], []
    for lo, hi in bands:
        p, y = band_pairs(P, Y, lo, hi)
        x = np.quantile(p, q)
        for i in range(1, len(x)):
            if x[i] <= x[i - 1]:
                x[i] = x[i - 1] + 1e-6
        X.append([float(v) for v in x])
        Yq.append([float(v) for v in np.maximum.accumulate(np.quantile(y, q))])
    return {"x": X, "y": Yq}


def partial(qm, alpha):
    """The map y + alpha(band) * (qmap(y) - y), as nodes (still piecewise linear with the same x)."""
    return {"x": qm["x"], "y": [[x + a * (y - x) for x, y in zip(xs, ys)] for xs, ys, a in zip(qm["x"], qm["y"], alpha)]}


def fit_alpha(P, Y, T, qm, alphas=ALPHAS, bands=BL.BANDS):
    """alpha per band minimising the official score of the band's leads on the rows given (validation)."""
    ok = np.isfinite(P).all(1)
    out = []
    for b, (lo, hi) in enumerate(bands):
        sl = slice(lo - 1, hi)
        cand = {}
        for a in alphas:
            al = [0.0] * len(bands)
            al[b] = a
            cand[f"{a:.2f}"] = apply_map(P[ok], partial(qm, al))[:, sl]
        out.append(float(BL.score90(Y[ok][:, sl], cand, T[ok], "official").idxmin()))
    return out


def apply_map(P, qm):
    return np.clip(nodes_map(P, qm), *CLIP)


def apply_gated(P, p, qm, beta, bands=BL.BANDS):
    """qmap_p: y + min(1, beta(band) * p) * max(qmap(y) - y, 0). Never below y; y itself where p is missing."""
    up = np.maximum(nodes_map(P, qm, bands) - P, 0.0)
    g = np.clip(BL.per_lead(beta, P.shape[-1], bands) * np.where(np.isfinite(p), p, 0.0), 0.0, 1.0)
    return np.clip(P + g * up, *CLIP)


def fit_beta(P, p, Y, T, qm, betas=BETAS, bands=BL.BANDS):
    """beta per band minimising the official score of the band's leads on the rows given (validation)."""
    ok = np.isfinite(P).all(1)
    out = []
    for b, (lo, hi) in enumerate(bands):
        sl = slice(lo - 1, hi)
        cand = {}
        for be in betas:
            bb = [0.0] * len(bands)
            bb[b] = be
            cand[f"{be:.2f}"] = apply_gated(P[ok], p[ok], qm, bb)[:, sl]
        out.append(float(BL.score90(Y[ok][:, sl], cand, T[ok], "official").idxmin()))
    return out


def fit_boxcox(P, Y, bands=BL.BANDS):
    """Collin et al. 2024: per band, Box-Cox lambda (maximum likelihood) of predictions and of observations and the
    mean / sd of each transformed sample."""
    from scipy import stats
    out = []
    for lo, hi in bands:
        p, y = band_pairs(P, Y, lo, hi)
        tp, l1 = stats.boxcox(p)
        ty, l2 = stats.boxcox(y)
        out.append({"lambda_pred": float(l1), "mu_pred": float(tp.mean()), "sd_pred": float(tp.std()),
                    "lambda_obs": float(l2), "mu_obs": float(ty.mean()), "sd_obs": float(ty.std())})
    return out


def apply_boxcox(P, par, bands=BL.BANDS):
    from scipy import special
    out = np.array(P, np.float64)
    for (lo, hi), c in zip(bands, par):
        v = out[:, lo - 1:hi]
        with np.errstate(all="ignore"):
            z = (special.boxcox(v, c["lambda_pred"]) - c["mu_pred"]) / c["sd_pred"]
            m = special.inv_boxcox(c["mu_obs"] + c["sd_obs"] * z, c["lambda_obs"])
        out[:, lo - 1:hi] = np.where(np.isfinite(m), m, v)      # where the inverse does not exist: unchanged
    return np.clip(out, *CLIP)


def speed_bins(period, P, Y):
    """RMSE and bias by observed speed, on the pairs every candidate has."""
    ok = np.isfinite(Y)
    for p in P.values():
        ok &= np.isfinite(p)
    rows = []
    for lo, hi, label in SPEED_BINS:
        m = ok & (Y >= lo) & (Y < hi)
        for k, p in P.items():
            d = (p - Y)[m]
            rows.append({"period": period, "speed_kms": label, "cand": k, "n_pairs": int(m.sum()),
                         "rmse": float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan,
                         "bias_kms": float(d.mean()) if len(d) else np.nan})
    return rows


def show_bins(B, period):
    g = B[B.period == period]
    if not len(g):
        return
    order = [x[2] for x in SPEED_BINS]
    n = g.drop_duplicates("speed_kms").set_index("speed_kms").n_pairs.reindex(order)
    print(f"\n-- {period}: RMSE (km/s) by observed speed, {PC.HEAD_T} (pairs per bin: {({k: int(v) for k, v in n.items()})})")
    print(g.pivot_table(index="speed_kms", columns="cand", values="rmse", sort=False).reindex(order).round(1).to_string())
    print(f"-- {period}: bias (km/s) by observed speed")
    print(g.pivot_table(index="speed_kms", columns="cand", values="bias_kms", sort=False).reindex(order).round(1).to_string())


def d3(S, out, cand):
    print("\n" + "=" * 30 + f" D3: monotone map of the output on '{cand}', rule D3 " + "=" * 30)
    need = {"Wow": load_ow() if cand == "mix4" else None, "stack": load_stack() if cand == "stack" else None}
    Tv = S["per"]["val"]
    Yv = S["Ys"][PC.HEAD_T].reindex(Tv).to_numpy()
    Mv = build(S, "val", **need)
    Pv = Mv[cand]
    qm = fit_qmap(Pv, Yv)
    alpha = fit_alpha(Pv, Yv, Tv, qm)
    qa = partial(qm, alpha)
    beta = fit_beta(Pv, Mv["p_regime"], Yv, Tv, qm)
    bc = fit_boxcox(Pv, Yv)
    print("fitted on validation 2017-04 -> 2020 (y8), per lead band 1-24 / 25-48 / 49-72 h:")
    for b, (lo, hi) in enumerate(BL.BANDS):
        probe = np.array([[350.0, 400.0, 450.0, 500.0, 550.0, 600.0, 700.0]])
        g = nodes_map(probe, {"x": [qm["x"][b]], "y": [qm["y"][b]]}, ((1, probe.shape[1]),))[0]
        print(f"  band {lo}-{hi}: prediction quantiles 1 % / 50 % / 99 % = {qm['x'][b][0]:.0f} / {qm['x'][b][len(Q_NODES) // 2]:.0f} / "
              f"{qm['x'][b][-1]:.0f}; observed = {qm['y'][b][0]:.0f} / {qm['y'][b][len(Q_NODES) // 2]:.0f} / {qm['y'][b][-1]:.0f} km/s; "
              f"qmap sends 350 / 400 / 450 / 500 / 550 / 600 / 700 -> " + " / ".join(f"{v:.0f}" for v in g)
              + f"; alpha {alpha[b]}; beta (qmap_p) {beta[b]}; Box-Cox lambda pred {bc[b]['lambda_pred']:.2f}, obs {bc[b]['lambda_obs']:.2f}")
    variants = {"qmap": lambda P, p: apply_map(P, qm), "qmap_a": lambda P, p: apply_map(P, qa),
                "qmap_p": lambda P, p: apply_gated(P, p, qm, beta), "boxcox": lambda P, p: apply_boxcox(P, bc)}
    rows, blocks, checks, bins = [], [], [], []
    for period in ("val", "test"):
        T = S["per"][period]
        M = Mv if period == "val" else build(S, period, **need)
        base = M[cand]
        P = {cand: base, **{k: f(base, M["p_regime"]) for k, f in variants.items()}}
        PC.score(period, P, S["Ys"], T, [(k, cand) for k in variants], rows, blocks, checks)
        bins += speed_bins(period, P, S["Ys"][PC.HEAD_T].reindex(T).to_numpy())
    K = pd.DataFrame(checks)
    order = ["qmap"]
    if any(alpha) and alpha != [1.0] * len(alpha):       # alpha all 0 (identity) or all 1 (= qmap): nothing new
        order.append("qmap_a")
    if any(beta):                                        # beta all 0: the identity
        order.append("qmap_p")
    a_ok = {k: rule_d3_test(K, k, cand) for k in order}
    chosen = next((k for k in order if a_ok[k]), None)
    ok_b = ok_c = None
    if chosen:
        T = S["per"]["recent"]
        M = build(S, "recent", **need)
        base = M[cand]
        P = {cand: base, chosen: variants[chosen](base, M["p_regime"])}
        PC.score("recent", P, S["Ys"], T, [(chosen, cand)], rows, blocks, checks)
        bins += speed_bins("recent", P, S["Ys"][PC.HEAD_T].reindex(T).to_numpy())
    tag = f"d3_{cand}"
    C, K = PC.save(out, tag, rows, blocks, checks)
    B = pd.DataFrame(bins)
    B.to_csv(out / f"{tag}_bins.csv", index=False)
    for period in ("val", "test"):
        PC.show(C, period, [cand, *variants])
        show_bins(B, period)
    print("\n== paired vs the cand, % change of the official score per 90-day block (- = better); validation is where the "
          "maps were fitted (in-sample), test is (a) of the rule")
    print(K[(K.period != "recent") & (K.weight == PC.HEAD_W)].round(2).to_string(index=False))
    for k in order:
        print(f"RULE D3 (a), {k} vs {cand}: test {fmt(row(K, 'test', 'y8', 'timse', k, cand))} -> {P_(a_ok[k])}")
    if "qmap_a" not in order:
        print(f"  qmap_a: alpha {alpha} = {'the identity' if not any(alpha) else 'qmap'}: not a separate candidate")
    if "qmap_p" not in order:
        print(f"  qmap_p: beta {beta} = the identity: not a candidate")
    print(f"informative (never a candidate): boxcox vs {cand}: test {fmt(row(K, 'test', 'y8', 'timse', 'boxcox', cand))}")
    if chosen:
        ok_b, ok_c = rule_d3_recent(K, chosen, cand)
        PC.show(C, "recent", [cand, chosen])
        show_bins(B, "recent")
        print(K[K.period == "recent"].round(2).to_string(index=False))
        print(f"RULE D3, {chosen} vs {cand}: (b) 2025-07 -> {PC.HEAD_T} {fmt(row(K, 'recent', PC.HEAD_T, PC.HEAD_W, chosen, cand))} -> {P_(ok_b)} | "
              f"(c) {" / ".join(t + " " + w for t, w in PC.ALT)} <= +0.2 % -> {P_(ok_c)}")
    else:
        print("RULE D3 (b), (c): 2025-07 -> NOT computed (no map passed (a) on test)")
    passed = bool(chosen and ok_b and ok_c)
    print(f"D3 on '{cand}' -> {chosen + ' PASSES rule D3' if passed else 'no map is adopted'}")
    dec = {"cand": cand, "rule": "(a) test y8: mean < 0, CI upper < 0, >= 60 % blocks; (b) 2025-07 -> y8: mean < 0, >= 4/6; "
                                 "(c) 2025-07 ->: y0 / v / v2 <= +0.2 %; order qmap, qmap_a, qmap_p",
           "test": a_ok, "chosen": chosen, "recent": ok_b, "robust": ok_c, "pass": passed,
           "fitted": {"q_nodes": [float(x) for x in Q_NODES], "qmap": qm, "alpha": alpha, "qmap_a": qa, "beta_p": beta,
                      "boxcox": bc}}
    if passed and chosen == "qmap_p":
        dec["qmap_p"] = {"x": qm["x"], "y": qm["y"], "beta": beta}
        print("NOTE: qmap_p needs the detector's p inside the live map (swp.live.blend / forecast.py): not written yet; "
              "export_bundle.py --qmap will refuse this file until it is")
    elif passed:
        dec["qmap"] = qm if chosen == "qmap" else qa            # read by export_bundle.py --qmap
    json.dump(dec, open(out / f"{tag}_decision.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="d2,d3")
    ap.add_argument("--cand", default="mix", choices=["mix", "stack", "mix4"], help="d3: the system the map is fitted on")
    ap.add_argument("--out", default=str(RESULTS / "phase_d"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    S = PC.setup()
    todo = [x for x in a.only.split(",") if x]
    if "d2" in todo:
        d2(S, out)
    if "d3" in todo:
        d3(S, out, a.cand)
    print("\n->", out)


if __name__ == "__main__":
    main()
