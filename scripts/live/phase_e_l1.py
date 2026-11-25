#!/usr/bin/env python3
"""Phase E, level L1 (25 Nov): the CME expert applied after the cand, nothing retrained.

    y' = y + lambda_band * min(S, 1) * max(A - y, 0)                       (swp.live.cme.expert, the live function)
S(tau) = sum over the Earth arrivals known at t0 (WSA-ENLIL runs of DONKI, publication margin, newest run per CME)
of kernel(tau - arrival; sigma); A(tau) = their kernel-weighted expected speed at L1, a * v_cone ** b.

Fixed before any score (plan_semana section 3.3, E2b; registro_e_m):
  margin   6 h (rule: p95 of the entry delay of the runs since 2021, rounded up, within [1, 6]; measured 9.02 h).
  period   amplitude and lambda use 2013-01 -> 2020 only (Alvaro, 25 Nov, before any L1 score: the ENLIL runs of
           2010-2012 were entered in DONKI years later).
  (a, b)   least squares of log V_obs on log v_cone, 2013-01 -> 2020: V_obs = mean observed speed in the 24 h
           after the Richardson & Cane disturbance matched (+-24 h) to the predicted arrival. If b is outside
           [0, 1] or R2 < 0.1 -> a constant (the mean V_obs).
  choice   sigma in {12, 18, 24} h, weight of glancing blows / minor impacts in {0, 1}, lambda per band in
           {0, 0.25, 0.5, 0.75, 1}: lowest official score (pct, status-0 targets) per 90-day block on the train
           issue times of 2013-2016 that have stored predictions (in-sample for the models) + validation;
           validation alone has ~38 arrivals. If no train predictions are stored: validation only (said).
  rule L1  (1) test 2021-04 -> 2025-03: mean < 0, CI upper < 0, >= 60 % of blocks, no block worse than +1 %;
           (2) 2025-07 -> (y0): mean <= -1.0 %; (3) plain RMSE not worse than +0.5 % (test and 2025-07 ->).
           (2) and (3) on 2025-07 -> are computed only if (1) passes.

Diagnostics (plan_semana section 3.5, informative, fixed before the scores):
  D-E1  change by stratum of (t0, lead) hours: ICME (inside a Richardson & Cane event, disturbance -> end, or within
        +-24 h of a shock of the DONKI IPS list at Earth), false alarm (kernel of the chosen sigma > 0, no ICME),
        quiet (every kernel 0, no ICME; the expert must change nothing there: checked), other (only a wider
        kernel > 0). n, RMSE and bias before / after, share of the change of the squared error (plain and with the
        official weights of each lead over the period). 2025-07 -> only if rule (1) passes, as the rule itself.
  D-E2  the fit V_obs = a * v_cone^b: a, b, R2, n, period; variants (maximum instead of mean, direct hits only).
        One fit for every lead band: neither V_obs nor v_cone depends on the lead.

    OPENBLAS_NUM_THREADS=1 python scripts/live/phase_e_l1.py [--bases stack,mix] [--margin 6]
Output: $SWP_RESULTS/phase_e/l1_{fit,grid,checks,blocks}.csv, l1_<base>_decision.json (its "cme", present only when
the rule passes, is what export_bundle.py --cme reads).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import donki_fetch as DF  # noqa: E402

from swp.live import blend as BL  # noqa: E402
from swp.live import cme as C  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

H = 72
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
GB_WEIGHTS = (0.0, 1.0)
TGT, W = "y0", "pct"
P_ = lambda x: "PASS" if x else "fail"  # noqa: E731


def load_runs():
    R = DF.root()
    recs = []
    for f in sorted((R / "raw" / "enlil").glob("*.json")):
        recs += json.loads(f.read_bytes())
    return C.parse_enlil(recs), R


def terms(T, runs, rule, margin):
    """(S, A) of every issue time of T -> two (N, H) arrays."""
    dones = np.asarray([r["done"] for r in runs], np.int64)
    S, A = np.zeros((len(T), H)), np.zeros((len(T), H))
    for i, t in enumerate(T.as_unit("ns").asi8):
        act = C.active(int(t), C.near(runs, dones, int(t)), margin, H, float(rule["sigma"]))
        if act:
            S[i], A[i] = C.expert_terms(int(t), act, rule, H)
    return S, A


FIT_LO, FIT_HI = "2013-01-01", "2021-01-01"


def truth_ns():
    """(R&C starts, R&C ends, IPS shocks at Earth) as sorted int64 ns arrays; label end of the R&C list (ns)."""
    import phase_e_check as PE
    R = DF.root()
    page = sorted((R / "raw" / "rc").glob("*.htm"))[-1].read_text(encoding="latin-1")
    S_, E_ = PE.intervals(PE.parse_rc(page), 0)
    ips = []
    for f in sorted((R / "raw" / "ips").glob("*.json")):
        ips += [C._ns(x["eventTime"]) for x in json.loads(f.read_bytes()) if x.get("location") == "Earth" and x.get("eventTime")]
    rev = PE.revised(page)
    return S_, E_, np.sort(np.asarray(ips, np.int64)), (rev.value if rev is not None else int(E_.max()))


def icme_mask(tau, truth):
    import phase_e_check as PE
    S_, E_, ips, _ = truth
    near = np.zeros(tau.shape, bool)
    if len(ips):
        j = np.clip(np.searchsorted(ips, tau), 1, len(ips) - 1)
        near = np.minimum(np.abs(tau - ips[j - 1]), np.abs(ips[j] - tau)) <= 24 * C.HOUR_NS
    return PE.in_intervals(tau, S_, E_) | near


def strata_rows(base, period, Y, y, y2, S_used, S_any, icme, lab):
    """D-E1 on one period: rows per stratum."""
    from swp.eval.metrics import official_weights
    ok = np.isfinite(Y) & np.isfinite(y) & lab
    Wt = np.zeros(Y.shape)
    for k in range(Y.shape[1]):
        m = ok[:, k]
        if m.any():
            Wt[m, k] = official_weights(Y[m, k], W)
    e1, e2 = np.where(ok, (y - Y) ** 2, 0.0), np.where(ok, (y2 - Y) ** 2, 0.0)
    d, dw = (e2 - e1).sum(), (Wt * (e2 - e1)).sum()
    strata = {"ICME": icme, "false alarm": ~icme & (S_used > 0), "quiet": ~icme & (S_any == 0),
              "other": ~icme & (S_used == 0) & (S_any > 0)}
    rows = []
    for name, sel in strata.items():
        m = ok & sel
        n = int(m.sum())
        rows.append({"base": base, "period": period, "stratum": name, "n_hours": n, "share_%": 100 * n / max(int(ok.sum()), 1),
                     "rmse_ref": float(np.sqrt(e1[m].mean())) if n else np.nan, "rmse_cme": float(np.sqrt(e2[m].mean())) if n else np.nan,
                     "bias_ref": float((y - Y)[m].mean()) if n else np.nan, "bias_cme": float((y2 - Y)[m].mean()) if n else np.nan,
                     "d_sse_%": 100 * (e2 - e1)[m].sum() / e1.sum(), "d_wsse_%": 100 * (Wt * (e2 - e1))[m].sum() / (Wt * e1).sum(),
                     "max_abs_change_kms": float(np.abs(y2 - y)[m].max()) if n else 0.0})
    rows.append({"base": base, "period": period, "stratum": "all", "n_hours": int(ok.sum()), "share_%": 100.0,
                 "rmse_ref": float(np.sqrt(e1[ok].mean())), "rmse_cme": float(np.sqrt(e2[ok].mean())),
                 "bias_ref": float((y - Y)[ok].mean()), "bias_cme": float((y2 - Y)[ok].mean()),
                 "d_sse_%": 100 * d / e1.sum(), "d_wsse_%": 100 * dw / (Wt * e1).sum(),
                 "max_abs_change_kms": float(np.abs(y2 - y)[ok].max())})
    return rows


def fit_amplitude(runs, v, margin, lo=FIT_LO, hi=FIT_HI):
    """log V_obs = log a + b log v_cone on the predicted arrivals of [lo, hi) matched to an R&C disturbance."""
    import phase_e_audit as AU
    import phase_e_check as PE
    R = DF.root()
    pages = sorted((R / "raw" / "rc").glob("*.htm"))
    rc = PE.parse_rc(pages[-1].read_text(encoding="latin-1"))
    rc_ns = np.sort(pd.DatetimeIndex(rc.disturbance).as_unit("ns").asi8)
    a_ns, b_ns = pd.Timestamp(lo, tz="UTC").value, pd.Timestamp(hi, tz="UTC").value
    vi = v.dropna()
    idx = vi.index.as_unit("ns").asi8
    rows = []
    for r in AU.known_arrivals(runs, margin):
        if not (a_ns <= r["arrival"] < b_ns) or not np.isfinite(r["v"]):
            continue
        d = rc_ns - r["arrival"]
        j = np.abs(d).argmin()
        if abs(d[j]) > 24 * C.HOUR_NS:
            continue
        i0, i1 = np.searchsorted(idx, rc_ns[j], "left"), np.searchsorted(idx, rc_ns[j] + 24 * C.HOUR_NS, "right")
        if i1 - i0 >= 6:
            rows.append({"id": r["id"], "v_cone": r["v"], "v_obs": float(vi.iloc[i0:i1].mean()),
                         "v_obs_max": float(vi.iloc[i0:i1].max()), "gb": r["gb"] or r["minor"]})
    df = pd.DataFrame(rows)
    out = {"n": len(df), "const": None, "a": None, "b": None, "r2": None, "period": [lo, hi], "variants": {}}

    def ls(d, col):
        if len(d) < 10:
            return {"n": len(d)}
        x, y = np.log(d.v_cone.to_numpy()), np.log(d[col].to_numpy())
        b, la = np.polyfit(x, y, 1)
        return {"n": len(d), "a": float(np.exp(la)), "b": float(b),
                "r2": float(1 - np.sum((y - (la + b * x)) ** 2) / np.sum((y - y.mean()) ** 2))}
    if len(df):
        out["variants"] = {"mean 24 h, all": ls(df, "v_obs"), "max 24 h, all": ls(df, "v_obs_max"),
                           "mean 24 h, direct hits": ls(df[~df.gb], "v_obs"), "mean 24 h, glancing / minor": ls(df[df.gb], "v_obs")}
    if len(df) >= 10:
        x, y = np.log(df.v_cone.to_numpy()), np.log(df.v_obs.to_numpy())
        b, la = np.polyfit(x, y, 1)
        r2 = 1 - np.sum((y - (la + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)
        out.update(a=float(np.exp(la)), b=float(b), r2=float(r2), mean_v_obs=float(df.v_obs.mean()),
                   resid_std_kms=float(np.std(df.v_obs - np.exp(la) * df.v_cone ** b)))
        if not (0.0 <= b <= 1.0) or r2 < 0.1:
            out["const"] = float(df.v_obs.mean())
    elif len(df):
        out["const"] = float(df.v_obs.mean())
    return out, df


def band_scores(Y, P, T):
    """Mean over 90-day blocks of the official score of each band -> (n_bands,)."""
    from swp.eval.metrics import official_blocks
    return np.asarray([official_blocks(Y[:, lo - 1:hi], P[:, lo - 1:hi], T, weight=W).score.mean() for lo, hi in BL.BANDS])


def choose(Y, y, T, pre):
    """pre: {(sigma, gb): (S, A)} on the selection issue times. -> (best rule part, grid rows)."""
    rows, best = [], None
    lam_full = lambda lam: np.repeat(np.asarray(lam, float), [hi - lo + 1 for lo, hi in BL.BANDS])  # noqa: E731
    for (sigma, gb), (S, A) in pre.items():
        per = np.asarray([band_scores(Y, C.apply_expert(y, S, A, lam_full([l] * len(BL.BANDS))), T) for l in LAMBDAS])
        lam = [LAMBDAS[int(per[:, k].argmin())] for k in range(len(BL.BANDS))]
        tot = float(np.mean(per.min(0)))
        for l, row in zip(LAMBDAS, per):
            rows.append({"sigma": sigma, "gb_weight": gb, "lambda": l, **{f"band{k + 1}": row[k] for k in range(len(row))}})
        if best is None or tot < best[0] - 1e-12:
            best = (tot, sigma, gb, lam)
    return {"sigma": best[1], "gb_weight": best[2], "lambda": [float(x) for x in best[3]]}, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bases", default="stack,mix")
    ap.add_argument("--margin", type=float, default=C.MARGIN_H)
    ap.add_argument("--out", default=str(RESULTS / "phase_e"))
    a = ap.parse_args()
    import mix_check as MC
    import phase_c_check as PC
    import phase_d_check as PD
    from official_check import paired
    from swp.features import dataset as D
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    S0 = PC.setup()
    runs, R = load_runs()
    print(f"\n{'=' * 30} L1: CME expert after the cand (margin {a.margin:g} h; {len(runs)} runs, "
          f"{sum(r['arrival'] is not None for r in runs)} with an Earth arrival) {'=' * 30}")
    v = PC.speed_series(S0["cfg"])
    v.index = pd.to_datetime(v.index, utc=True)
    fit, pairs = fit_amplitude(runs, v, a.margin)
    pairs.to_csv(out / "l1_fit.csv", index=False)
    print(f"D-E2 / amplitude, {FIT_LO} -> {FIT_HI}: {fit['n']} predicted arrivals matched to an R&C disturbance (+-24 h); "
          f"V_obs = a * v_cone^b: a {fit['a']}, b {fit['b']}, R2 {fit['r2']}, residual sd {fit.get('resid_std_kms')} km/s; "
          f"mean V_obs {fit.get('mean_v_obs')} -> " + (f"CONSTANT {fit['const']:.0f} km/s (fit not usable)" if fit["const"] is not None else "the fit is used"))
    for name, f in fit["variants"].items():
        print(f"   D-E2 variant {name}: " + ", ".join(f"{k} {x:.3g}" if isinstance(x, float) else f"{k} {x}" for k, x in f.items()))
    print("   D-E2: one fit for the three lead bands (neither V_obs nor v_cone depends on the lead)")
    amp = {"a": fit["a"], "b": fit["b"], "const": fit["const"]}
    truth = truth_ns()
    if fit["a"] is None and fit["const"] is None:
        raise SystemExit("no amplitude: no matched arrivals in train")
    # issue times: train 2011-2016 at the cadence of the evaluation + the three periods
    tt, sp = S0["tt"], np.asarray(S0["ds"]["split"])
    cad = np.isin(tt.hour, S0["cfg"]["evaluate"]["issue_hours_utc"])
    per = dict(S0["per"])
    per["train"] = tt[cad & (sp == D.SPLIT_CODES["train"]) & (tt >= pd.Timestamp(FIT_LO, tz="UTC"))]
    S0["per"] = per
    stack = PD.load_stack()
    grid = [(s, g) for s in C.SIGMAS for g in GB_WEIGHTS]
    pre = {p: {k: terms(per[p], runs, {**amp, "sigma": k[0], "gb_weight": k[1]}, a.margin) for k in grid} for p in per}
    for p in per:
        S18 = pre[p][(18.0, 1.0)][0]
        print(f"   {p}: {len(per[p])} issue times, {int((S18.max(1) > 0).sum())} with an active arrival, lead hours with "
              f"weight > 0: {100 * (S18 > 0).mean() if S18.size else 0.0:.1f} %")
    lam_full = lambda lam: np.repeat(np.asarray(lam, float), [hi - lo + 1 for lo, hi in BL.BANDS])  # noqa: E731
    checks, blocks, grids, strata = [], [], [], []
    tau = {p: per[p].as_unit("ns").asi8[:, None] + np.arange(1, H + 1)[None, :] * C.HOUR_NS for p in per}
    icme = {p: icme_mask(tau[p], truth) for p in per}
    lab = {p: tau[p] <= truth[3] for p in per}
    S_any = {p: pre[p][(max(C.SIGMAS), 1.0)][0] for p in per}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for base in [b for b in a.bases.split(",") if b]:
            print(f"\n{'-' * 20} base: {base} {'-' * 20}")
            B = {}
            for p in per:
                try:
                    B[p] = PD.build(S0, p if p != "train" else "train", stack=stack)[base]
                except Exception as e:  # noqa: BLE001  (no stored predictions of the train issue times)
                    print(f"   {p}: no stored predictions ({type(e).__name__}: {str(e)[:80]})")
            Yv = {p: S0["Ys"][TGT].reindex(per[p]).to_numpy() for p in per}
            sel = [p for p in ("train", "val") if p in B and np.isfinite(B[p]).any()]
            n_tr = int(np.isfinite(B["train"]).all(1).sum()) if "train" in B else 0
            if n_tr < 400:
                sel = ["val"]
            print(f"   selection on: {' + '.join(sel)} (train issue times with stored predictions: {n_tr}"
                  + ("; in-sample for the models" if "train" in sel else "; VALIDATION ONLY: few arrivals, declared") + ")")
            Ts = per[sel[0]].append([per[p] for p in sel[1:]]) if len(sel) > 1 else per[sel[0]]
            cat = lambda d: np.concatenate([d[p] for p in sel])  # noqa: E731
            pre_s = {k: (cat({p: pre[p][k][0] for p in sel}), cat({p: pre[p][k][1] for p in sel})) for k in grid}
            part, rows = choose(cat(Yv), cat(B), Ts, pre_s)
            grids += [{"base": base, **r} for r in rows]
            rule = {**amp, **part, "margin_h": a.margin}
            print(f"   chosen: sigma {rule['sigma']:g} h, weight of glancing / minor {rule['gb_weight']:g}, lambda per band "
                  f"{rule['lambda']}")
            K, blk = {}, {}
            for p in ("val", "test", "recent"):
                Sx, Ax = pre[p][(rule["sigma"], rule["gb_weight"])]
                P = {base: B[p], f"{base}_cme": C.apply_expert(B[p], Sx, Ax, lam_full(rule["lambda"]))}
                tabs = MC.score_tables(P, {TGT: S0["Ys"][TGT]}, per[p])
                t1, t0_ = tabs[(TGT, W, f"{base}_cme")], tabs[(TGT, W, base)]
                rel = 100 * (t1.score / t0_.score - 1)
                K[p] = {**paired(t1.score, t0_.score), "worst_block_%": float(rel.max()),
                        "rmse_%": float(100 * (t1.rmse / t0_.rmse - 1).mean()), "score": float(t1.score.mean()),
                        "score_base": float(t0_.score.mean()),
                        "max_shift_kms": float(np.nanmax(P[f"{base}_cme"] - P[base]))}
                blk[p] = (pd.DataFrame({"base": base, "period": p, "block_start": t0_.block_start, "score_base": t0_.score,
                                            "score_cme": t1.score, "rel_%": rel, "rmse_rel_%": 100 * (t1.rmse / t0_.rmse - 1)}))
            off = all(l == 0 for l in rule["lambda"])
            t = K["test"]
            ok1 = (not off) and t["mean_%"] < 0 and t["hi_%"] < 0 and t["frac_better"] >= 0.6 and t["worst_block_%"] <= 1.0
            ok3t = t["rmse_%"] <= 0.5
            show = ["val", "test"] + (["recent"] if ok1 else [])
            blocks += [blk[p] for p in show]
            for p in show:
                k = K[p]
                print(f"   {p:6s} {TGT} {W}: {k['score_base']:.2f} -> {k['score']:.2f}  {k['mean_%']:+.2f} % "
                      f"[{k['lo_%']:+.2f}, {k['hi_%']:+.2f}] {k['better']}; worst block {k['worst_block_%']:+.2f} %; plain RMSE "
                      f"{k['rmse_%']:+.2f} %; largest shift {k['max_shift_kms']:.0f} km/s")
                checks.append({"base": base, "period": p, **k})
            r = K["recent"]
            ok2 = ok1 and r["mean_%"] <= -1.0
            ok3 = ok3t and (not ok1 or r["rmse_%"] <= 0.5)
            passed = bool(ok1 and ok2 and ok3)
            print(f"   rule L1 ({base}): (1) test {P_(ok1)}" + (" [every lambda is 0: the expert is off]" if off else "")
                  + (f"; (2) 2025-07 -> <= -1.0 % {P_(ok2)}; (3) RMSE {P_(ok3)}" if ok1 else
                     "; (2) 2025-07 -> not looked at (rule: only if (1) passes)") + f"  ->  {'PASS' if passed else 'does not pass'}")
            for p in ["train"] * ("train" in sel) + show:
                Sx, Ax = pre[p][(rule["sigma"], rule["gb_weight"])]
                rows = strata_rows(base, p, Yv[p], B[p], C.apply_expert(B[p], Sx, Ax, lam_full(rule["lambda"])), Sx,
                                   S_any[p], icme[p], lab[p])
                strata += rows
                q = [r for r in rows if r["stratum"] in ("quiet", "other")]
                if any(r["max_abs_change_kms"] != 0 for r in q):
                    raise SystemExit(f"D-E1 BUG: the expert changed hours without any kernel ({base}, {p}): {q}")
            print(f"   D-E1 ({base}): change by stratum (d_sse / d_wsse = share of the period's squared error, plain / "
                  "official weights; quiet and other: 0 exact, checked)")
            print(pd.DataFrame([r for r in strata if r["base"] == base]).drop(columns=["base", "max_abs_change_kms"])
                  .round({"share_%": 1, "rmse_ref": 1, "rmse_cme": 1, "bias_ref": 1, "bias_cme": 1, "d_sse_%": 3, "d_wsse_%": 3})
                  .to_string(index=False))
            dec = {"base": base, "passed": passed, "rule": {"test": bool(ok1), "recent": bool(ok2) if ok1 else None,
                                                           "rmse": bool(ok3)}, "chosen": rule, "fit": fit,
                   "selection": sel, "checks": {p: K[p] for p in show}}
            if passed:
                dec["cme"] = rule
            (out / f"l1_{base}_decision.json").write_text(json.dumps(dec, indent=1, default=float))
    pd.DataFrame(checks).to_csv(out / "l1_checks.csv", index=False)
    pd.DataFrame(grids).to_csv(out / "l1_grid.csv", index=False)
    pd.DataFrame(strata).to_csv(out / "l1_strata.csv", index=False)
    if blocks:
        pd.concat(blocks).to_csv(out / "l1_blocks.csv", index=False)
        bt = pd.concat(blocks)
        print("\n-- test, per block (% change of the official score, - = better)")
        print(bt[bt.period == "test"].assign(block_start=lambda d: pd.to_datetime(d.block_start).dt.date)
              .pivot_table(index="block_start", columns="base", values="rel_%").round(2).to_string())
    print("\n->", out)


if __name__ == "__main__":
    main()
