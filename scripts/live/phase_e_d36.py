#!/usr/bin/env python3
"""Phase E diagnostics D-E6 and D-E3 (25 Nov, plan_semana section 3.5; informative, fixed before the numbers).

D-E6  L1 on mix with rules["cme"] EXACTLY as in the bundle candidate_v5avg_r26_mix_lag7_cme (nothing refitted) on
      2026-07-24 -> the last issue time with stored predictions and ACE targets (a period never used), plus the
      per-block breakdown of 2025-07 -> (90-day and 30-day blocks). Official score (y0, pct) over the whole window and
      per 30-day block with the paired bootstrap, plain RMSE, issue times with an active arrival, strata with the
      DONKI IPS shocks at Earth (the Richardson & Cane list ends 2026-07-23).
      ALARM (fixed): L1 worse than +0.5 % on the score of that window -> stop the upload and discuss.
D-E3  sensitivity of L1 on mix: sigma 12 / 18 / 24 h, each with its glancing weight and lambdas chosen as in the rule
      (train 2013-2016 + validation), and the deployed rule with the publication margin of the bundle (6 h) vs the
      measured p95 of the entry delay rounded up (10 h). Test and 2025-07 ->: mean and CI over 90-day blocks.
      A change of sign between neighbouring sigmas is flagged as fragile.

    OPENBLAS_NUM_THREADS=1 python scripts/live/phase_e_d36.py [--bundle $SWP_RESULTS/bundle/candidate_v5avg_r26_mix_lag7_cme]
Output: $SWP_RESULTS/phase_e/d6_*.csv, d3_*.csv, d36.json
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

import mix_check as MC  # noqa: E402
import phase_c_check as PC  # noqa: E402
import phase_d_check as PD  # noqa: E402
import phase_e_l1 as L1  # noqa: E402
from official_check import paired  # noqa: E402

from swp.eval import metrics as M  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.live import cme as C  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

H = 72
TGT, W = PC.HEAD_T, PC.HEAD_W
D6_FROM = "2026-07-24"
ALARM = 0.5
MARGIN_P95 = 10.0                      # p95 of the entry delay since 2021 = 9.02 h, rounded up


def lam_full(lam):
    return np.repeat(np.asarray(lam, float), [hi - lo + 1 for lo, hi in BL.BANDS])


def common(Y, *P):
    ok = np.isfinite(Y)
    for p in P:
        ok &= np.isfinite(p)
    return np.where(ok, Y, np.nan)


def blocks(Y, P0, P1, T, days):
    Yc = common(Y, P0, P1)
    b0 = M.official_blocks(Yc, np.where(np.isfinite(P0), P0, 0.0), T, block_days=days, weight=W)
    b1 = M.official_blocks(Yc, np.where(np.isfinite(P1), P1, 0.0), T, block_days=days, weight=W)
    return pd.DataFrame({"block_start": b0.block_start, "n_t0": b0.n_t0, "score_mix": b0.score, "score_l1": b1.score,
                         "rel_%": 100 * (b1.score / b0.score - 1), "rmse_mix": b0.rmse, "rmse_l1": b1.rmse,
                         "rmse_rel_%": 100 * (b1.rmse / b0.rmse - 1)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=str(RESULTS / "bundle" / "candidate_v5avg_r26_mix_lag7_cme"))
    ap.add_argument("--out", default=str(RESULTS / "phase_e"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    rule = json.load(open(Path(a.bundle) / "candidate.json"))["rules"]["cme"]
    margin = float(rule["margin_h"])
    S = PC.setup()
    runs, _ = L1.load_runs()
    res = {"rule": rule}
    print(f"\n{'=' * 30} D-E6: L1 on mix with rules.cme of {Path(a.bundle).name} (not refitted) {'=' * 30}")
    print(f"rules.cme: {json.dumps(rule)}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        T_all = S["per"]["recent"]
        mix_all = MC.avg(PC.ENS_M, PC.IMG_LIVE_M, T_all, S["Wmix"])
        Sx_all, Ax_all = L1.terms(T_all, runs, rule, margin)
        l1_all = C.apply_expert(mix_all, Sx_all, Ax_all, lam_full(rule["lambda"]))
        Y_all = S["Ys"][TGT].reindex(T_all).to_numpy()
        have = np.isfinite(mix_all).all(1) & np.isfinite(Y_all).any(1)
        last = T_all[have].max()
        print(f"stored predictions and {TGT} targets: recent issue times {T_all.min()} -> {T_all.max()}; last issue time "
              f"with predictions and at least one target {last}; last target hour with {TGT}: "
              f"{S['Ys'][TGT].dropna(how='all').index.max() + pd.Timedelta(hours=72)} (approx.)")
        sel = (T_all >= pd.Timestamp(D6_FROM, tz="UTC")) & have
        T6, mix6, l16, Y6 = T_all[sel], mix_all[sel], l1_all[sel], Y_all[sel]
        Yc = common(Y6, mix6, l16)
        s0, s1 = M.official_score(Yc, np.nan_to_num(mix6)), M.official_score(Yc, np.nan_to_num(l16))
        ok = np.isfinite(Yc)
        r0, r1 = np.sqrt(np.mean((mix6 - Y6)[ok] ** 2)), np.sqrt(np.mean((l16 - Y6)[ok] ** 2))
        act = int((Sx_all[sel].max(1) > 0).sum())
        rel = 100 * (s1 / s0 - 1)
        print(f"\nD-E6 window {T6.min()} -> {T6.max()}: {len(T6)} issue times, {int(ok.sum())} pairs; issue times with an "
              f"active arrival (sigma {rule['sigma']:g} h, weight of glancing {rule['gb_weight']:g}) {act}; largest shift "
              f"{np.nanmax(l16 - mix6):.1f} km/s")
        print(f"   official score ({TGT}, {W}) over the whole window: mix {s0:.3f} -> mix + L1 {s1:.3f}  ({rel:+.3f} %); "
              f"plain RMSE {r0:.2f} -> {r1:.2f} ({100 * (r1 / r0 - 1):+.3f} %); bias {np.mean((mix6 - Y6)[ok]):+.2f} -> "
              f"{np.mean((l16 - Y6)[ok]):+.2f} km/s")
        b30 = blocks(Y6, mix6, l16, T6, 30)
        print("   30-day blocks of the window:")
        print(b30.assign(block_start=lambda d: pd.to_datetime(d.block_start).dt.date).round(3).to_string(index=False))
        pr = paired(b30.score_l1, b30.score_mix) if b30.score_mix.notna().sum() >= 2 else {}
        if pr:
            print(f"   paired over 30-day blocks: {pr['mean_%']:+.2f} % [{pr['lo_%']:+.2f}, {pr['hi_%']:+.2f}] {pr['better']}")
        alarm = bool(rel > ALARM)
        print(f"   ALARM (fixed: L1 worse than +{ALARM} % on the window): {'YES -> stop the upload and discuss' if alarm else 'no'}")
        ips = L1.truth_ns()[2]
        tau = T6.as_unit("ns").asi8[:, None] + np.arange(1, H + 1)[None, :] * C.HOUR_NS
        icme = L1.icme_mask(tau, (np.empty(0, np.int64), np.empty(0, np.int64), ips, np.iinfo(np.int64).max))
        S24 = L1.terms(T6, runs, {**rule, "sigma": 24.0, "gb_weight": 1.0}, margin)[0]
        st = pd.DataFrame(L1.strata_rows("mix", "d6", Y6, mix6, l16, Sx_all[sel], S24, icme, np.ones_like(icme)))
        st.to_csv(out / "d6_strata.csv", index=False)
        n_ips = int(((ips >= T6.as_unit("ns").asi8.min()) & (ips <= tau.max())).sum())
        print(f"   strata (ICME = within +-24 h of one of the {n_ips} IPS shocks at Earth of the window; quiet and other must "
              "not change):")
        print(st.drop(columns=["base", "period"]).round(3).to_string(index=False))
        if any(r["max_abs_change_kms"] != 0 for r in st.to_dict("records") if r["stratum"] in ("quiet", "other")):
            raise SystemExit("D-E6 BUG: the expert changed hours without any kernel")
        b90 = blocks(Y_all, mix_all, l1_all, T_all, 90)
        b30r = blocks(Y_all, mix_all, l1_all, T_all, 30)
        print("\n-- 2025-07 ->, 90-day blocks (mix vs mix + L1):")
        print(b90.assign(block_start=lambda d: pd.to_datetime(d.block_start).dt.date).round(3).to_string(index=False))
        print("-- 2025-07 ->, 30-day blocks:")
        print(b30r.assign(block_start=lambda d: pd.to_datetime(d.block_start).dt.date).round(3).to_string(index=False))
        for name, df in (("d6_blocks30", b30), ("d6_recent_blocks90", b90), ("d6_recent_blocks30", b30r)):
            df.to_csv(out / f"{name}.csv", index=False)
        res["d6"] = {"from": str(T6.min()), "to": str(T6.max()), "n_t0": len(T6), "n_pairs": int(ok.sum()),
                     "t0_with_arrival": act, "score_mix": s0, "score_l1": s1, "rel_%": rel, "rmse_mix": r0, "rmse_l1": r1,
                     "paired30": pr, "alarm": alarm, "ips_shocks": n_ips}

        # ---------------------------------------------------------------- D-E3
        print(f"\n{'=' * 30} D-E3: sensitivity of L1 on mix (informative) {'=' * 30}")
        tt, sp = S["tt"], np.asarray(S["ds"]["split"])
        cad = np.isin(tt.hour, S["cfg"]["evaluate"]["issue_hours_utc"])
        per = dict(S["per"])
        per["train"] = tt[cad & (sp == D.SPLIT_CODES["train"]) & (tt >= pd.Timestamp(L1.FIT_LO, tz="UTC"))]
        S["per"] = per
        B = {p: PD.build(S, p)["mix"] for p in ("train", "val", "test", "recent")}
        Yp = {p: S["Ys"][TGT].reindex(per[p]).to_numpy() for p in B}
        amp = {k: rule.get(k) for k in ("a", "b", "const")}
        sel_p = [p for p in ("train", "val") if np.isfinite(B[p]).all(1).sum() >= 400]
        Ts = per[sel_p[0]].append([per[p] for p in sel_p[1:]]) if len(sel_p) > 1 else per[sel_p[0]]
        rows = []

        def evaluate(name, r, mg):
            out_ = {"variant": name, "sigma": r["sigma"], "gb_weight": r["gb_weight"], "lambda": r["lambda"], "margin_h": mg}
            for p in ("test", "recent"):
                Sx, Ax = L1.terms(per[p], runs, r, mg)
                P = {"mix": B[p], "l1": C.apply_expert(B[p], Sx, Ax, lam_full(r["lambda"]))}
                tabs = MC.score_tables(P, {TGT: S["Ys"][TGT]}, per[p])
                k = paired(tabs[(TGT, W, "l1")].score, tabs[(TGT, W, "mix")].score)
                out_.update({f"{p}_mean_%": k["mean_%"], f"{p}_lo_%": k["lo_%"], f"{p}_hi_%": k["hi_%"], f"{p}_better": k["better"]})
            rows.append(out_)
            print(f"   {name:28s} sigma {r['sigma']:4.0f} h, glancing {r['gb_weight']:g}, lambda {r['lambda']}, margin {mg:g} h: "
                  f"test {out_['test_mean_%']:+.2f} % [{out_['test_lo_%']:+.2f}, {out_['test_hi_%']:+.2f}] {out_['test_better']}; "
                  f"2025-07 -> {out_['recent_mean_%']:+.2f} % [{out_['recent_lo_%']:+.2f}, {out_['recent_hi_%']:+.2f}] "
                  f"{out_['recent_better']}")

        print(f"   choice on {' + '.join(sel_p)} as in the rule; amplitude of the bundle (a {amp['a']}, b {amp['b']})")
        for s in C.SIGMAS:
            pre = {(s, g): tuple(np.concatenate([L1.terms(per[p], runs, {**amp, "sigma": s, "gb_weight": g}, margin)[i]
                                                 for p in sel_p]) for i in (0, 1)) for g in L1.GB_WEIGHTS}
            part, _ = L1.choose(np.concatenate([Yp[p] for p in sel_p]), np.concatenate([B[p] for p in sel_p]), Ts, pre)
            evaluate(f"sigma {s:g} (own lambda)", {**amp, **part}, margin)
        evaluate("deployed rule", rule, margin)
        evaluate(f"deployed rule, margin {MARGIN_P95:g} h", rule, MARGIN_P95)
        d3 = pd.DataFrame(rows)
        d3.to_csv(out / "d3_sensitivity.csv", index=False)
        sg = d3.iloc[:3]
        flips = [p for p in ("test", "recent") if (np.sign(sg[f"{p}_mean_%"]).nunique() > 1)]
        print("   sign between sigma 12 / 18 / 24: " + ("FRAGILE (changes sign on " + ", ".join(flips) + ")" if flips else
                                                       "same sign on test and 2025-07 ->"))
        res["d3"] = {"rows": rows, "fragile_on": flips}
    json.dump(res, open(out / "d36.json", "w"), indent=1, default=str)
    print("\n->", out)


if __name__ == "__main__":
    main()
