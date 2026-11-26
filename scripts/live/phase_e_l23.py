#!/usr/bin/env python3
"""Phase E, levels L2 and L3 (25 Nov): the models retrained with the CME features (configs *_mix_cme) against the
cand (mix). Stored predictions only, CPU. Definitions and rules fixed before the numbers (plan_semana 3.3, re-plan).

  mix      the cand of the active submission (weights of its bundle)
  mix_l1   mix + the CME expert of phase_e_l1.py (l1_mix_decision.json; the level that passed its rule)
  L2       mix with ONLY the regime detector + expert replaced by the ones of the image runs trained with the CME
           features; same ensembles, same image Ridge, same w / lambda as the cand
  L2_l1    L2 + the same CME expert as mix_l1 (informative)
  L3       everything retrained with the CME features: ensembles A and B, image Ridge, regime; w / lambda chosen
           again on validation 2017-04 -> 2020 with the official score (as they were for the mix)
  L3_w     L3 with the w / lambda of the mix (informative: what the features do without re-choosing weights)
Validation / test use the image run trained on 2010-2016, 2025-07 -> the r26 one.

  rule L2 (= rule L1, against cand + L1): L2 vs mix_l1: test mean < 0, CI upper < 0, >= 60 % of blocks, no block
          worse than +1 %; 2025-07 -> (y0) <= -1.0 %; plain RMSE not worse than +0.5 %. 2025-07 -> only if test passes.
  rule L3 (= rule of B3): L3 vs mix: validation mean < 0, CI < 0, >= 60 %; 2025-07 -> mean < 0 and >= 4/6;
          robustness rows <= +0.2 %.
Diagnostic D-E1: change by stratum (ICME / false alarm / quiet / other, as in phase_e_l1.py; for these levels the
quiet stratum may change: the whole model is different). 2025-07 -> strata only when the rule gets that far.

    OPENBLAS_NUM_THREADS=1 python scripts/live/phase_e_l23.py
Output: $SWP_RESULTS/phase_e/l23_{candidates,blocks,checks,strata}.csv, l23_decision.json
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
import phase_e_l1 as L1  # noqa: E402

from swp.live import blend as BL  # noqa: E402
from swp.live import cme as C  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

H = 72
HT, HW, ALT = PC.HEAD_T, PC.HEAD_W, PC.ALT
SUF = "cme"
ENS_C = tuple(f"{e}_{SUF}" for e in PC.ENS_M)                 # v4h_s8_mix_cme, v4oh_s8_mix_cme
IMG_VAL_C, IMG_LIVE_C = f"{PC.IMG_VAL_M}_{SUF}", f"{PC.IMG_LIVE_M}_{SUF}"
P_ = lambda x: "PASS" if x else "fail"  # noqa: E731
PAIRS = [("mix_l1", "mix"), ("L2", "mix"), ("L2", "mix_l1"), ("L2_l1", "mix_l1"), ("L3", "mix"), ("L3_w", "mix"),
         ("L3", "mix_l1"), ("L3", "L2")]


def member_l2(ens, img, img_c, T, w):
    """Ensemble and image Ridge of the cand, regime (p, expert) of the image run with the CME features."""
    E, R = MC.preds(ens, "ensemble", T), MC.preds(img, "ridge", T)
    p, e = MC.preds(img_c, "regime_p", T), MC.preds(img_c, "regime_expert", T)
    return MC.sysw(E, R, p, e, w["w_ensemble"], w["lambda"])


def get(K, period, tgt, w, cand, ref):
    r = K[(K.period == period) & (K.target == tgt) & (K.weight == w) & (K.cand == cand) & (K.ref == ref)]
    return r.iloc[0] if len(r) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l1", default=str(RESULTS / "phase_e" / "l1_mix_decision.json"))
    ap.add_argument("--out", default=str(RESULTS / "phase_e"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    S = PC.setup()
    rule = json.load(open(a.l1))["chosen"]
    margin = float(rule.get("margin_h", C.MARGIN_H))
    runs, _ = L1.load_runs()
    truth = L1.truth_ns()
    lam = np.repeat(np.asarray(rule["lambda"], float), [hi - lo + 1 for lo, hi in BL.BANDS])
    print(f"\n{'=' * 30} L2 / L3: models with the CME features vs the cand; {HT}, weight {HW} {'=' * 30}")
    print(f"CME expert of mix_l1 / L2_l1 (from {a.l1}): {json.dumps(rule)}")
    Tv = S["per"]["val"]
    Yv = S["Ys"][HT].reindex(Tv).to_numpy()
    W3 = [MC.fit_official(e, IMG_VAL_C, Tv, Yv) for e in ENS_C]
    for m, w, w0 in zip("AB", W3, S["Wmix"]):
        print(f"  L3 {m}: w {w['w_ensemble']} lambda {w['lambda']}   [mix: w {w0['w_ensemble']} lambda {w0['lambda']}]")
    rows, blocks, checks, strata, keep = [], [], [], [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for period in ("val", "test", "recent"):
            T = S["per"][period]
            recent = period == "recent"
            img, img_c = (PC.IMG_LIVE_M, IMG_LIVE_C) if recent else (PC.IMG_VAL_M, IMG_VAL_C)
            Sx, Ax = L1.terms(T, runs, rule, margin)
            mix = MC.avg(PC.ENS_M, img, T, S["Wmix"])
            l2 = sum(member_l2(e, img, img_c, T, w) for e, w in zip(PC.ENS_M, S["Wmix"])) / len(PC.ENS_M)
            P = {"mix": mix, "mix_l1": C.apply_expert(mix, Sx, Ax, lam), "L2": l2, "L2_l1": C.apply_expert(l2, Sx, Ax, lam),
                 "L3": MC.avg(ENS_C, img_c, T, W3), "L3_w": MC.avg(ENS_C, img_c, T, S["Wmix"])}
            PC.score(period, P, S["Ys"], T, PAIRS, rows, blocks, checks)
            tau = T.as_unit("ns").asi8[:, None] + np.arange(1, H + 1)[None, :] * C.HOUR_NS
            S18 = L1.terms(T, runs, {**rule, "sigma": 18.0, "gb_weight": 1.0}, margin)[0]
            S24 = L1.terms(T, runs, {**rule, "sigma": 24.0, "gb_weight": 1.0}, margin)[0]
            keep[period] = (P, S["Ys"][HT].reindex(T).to_numpy(), S18, S24, L1.icme_mask(tau, truth), tau <= truth[3])
    Cc, K = PC.save(out, "l23", rows, blocks, checks)
    for period in ("val", "test"):
        PC.show(Cc, period)
    k = K[(K.weight == HW) & (K.target == HT)]
    print(f"\n== paired, % change of the official score per 90-day block (- = first is better); {HT}, weight {HW}; "
          "validation and test")
    print(k[k.period != "recent"].round(2).to_string(index=False))

    # rule L2: as rule L1, against cand + L1
    def rule_l1(cand, ref):
        t = get(K, "test", HT, HW, cand, ref)
        bl = pd.read_csv(out / "l23_blocks.csv")
        g = bl[(bl.period == "test") & (bl.target == HT) & (bl.weight == HW)]
        c_, r_ = g[g.cand == cand].set_index("block").score, g[g.cand == ref].set_index("block").score
        rel = 100 * (c_ / r_ - 1)
        rm = g[g.cand == cand].set_index("block").rmse / g[g.cand == ref].set_index("block").rmse
        ok1 = bool(t["mean_%"] < 0 and t["hi_%"] < 0 and t["frac_better"] >= 0.6 and rel.max() <= 1.0)
        return ok1, float(rel.max()), float(100 * (rm.mean() - 1))

    res = {}
    for cand, ref in (("L2", "mix_l1"), ("L2_l1", "mix_l1")):
        ok1, worst, rmse_t = rule_l1(cand, ref)
        line = f"RULE L2 ({cand} vs {ref}): (1) test {P_(ok1)} (worst block {worst:+.2f} %, plain RMSE {rmse_t:+.2f} %)"
        ok2 = ok3 = None
        if ok1:
            r = get(K, "recent", HT, HW, cand, ref)
            bl = pd.read_csv(out / "l23_blocks.csv")
            g = bl[(bl.period == "recent") & (bl.target == HT) & (bl.weight == HW)]
            rm = 100 * ((g[g.cand == cand].set_index("block").rmse / g[g.cand == ref].set_index("block").rmse).mean() - 1)
            ok2, ok3 = bool(r["mean_%"] <= -1.0), bool(rmse_t <= 0.5 and rm <= 0.5)
            line += (f"; (2) 2025-07 -> {r['mean_%']:+.2f} % [{r['lo_%']:+.2f}, {r['hi_%']:+.2f}] {r['better']} <= -1.0 % "
                     f"{P_(ok2)}; (3) RMSE {P_(ok3)} (2025-07 -> {rm:+.2f} %)")
        else:
            line += "; (2) 2025-07 -> not looked at"
        res[cand] = {"test": ok1, "recent": ok2, "rmse": ok3, "passed": bool(ok1 and ok2 and ok3)}
        print(line + f"  ->  {'PASS' if res[cand]['passed'] else 'does not pass'}")

    # rule L3: as B3, against the cand
    v, r = get(K, "val", HT, HW, "L3", "mix"), get(K, "recent", HT, HW, "L3", "mix")
    ok1 = bool(v["mean_%"] < 0 and v["hi_%"] < 0 and v["frac_better"] >= 0.6)
    line = f"RULE L3 (L3 vs mix, rule of B3): (1) validation {P_(ok1)}"
    ok2 = ok3 = None
    if ok1:
        cs = [get(K, "recent", t, w, "L3", "mix") for t, w in ALT]
        ok2 = bool(r["mean_%"] < 0 and r["frac_better"] >= 4 / 6 - 1e-9)
        ok3 = bool(all(c is not None and c["mean_%"] <= 0.2 for c in cs))
        line += (f"; (2) 2025-07 -> {r['mean_%']:+.2f} % [{r['lo_%']:+.2f}, {r['hi_%']:+.2f}] {r['better']} {P_(ok2)}; "
                 f"(3) robustness {PC.ALT_LABEL}: " + ", ".join(f"{c['mean_%']:+.2f} %" for c in cs) + f" {P_(ok3)}")
    else:
        line += "; (2) 2025-07 -> not looked at"
    res["L3"] = {"val": ok1, "recent": ok2, "robust": ok3, "passed": bool(ok1 and ok2 and ok3)}
    print(line + f"  ->  {'PASS' if res['L3']['passed'] else 'does not pass'}")

    # D-E1 by stratum (recent only for the levels whose rule reached 2025-07 ->)
    for cand, ref, reached in (("L2", "mix_l1", res["L2"]["test"]), ("L2", "mix", res["L2"]["test"]),
                               ("L3", "mix", res["L3"]["val"]), ("mix_l1", "mix", True)):
        for period in ["val", "test"] + (["recent"] if reached else []):
            P, Y, S18, S24, icme, lab = keep[period]
            strata += [{**x, "cand": cand, "ref": ref} for x in
                       L1.strata_rows(cand, period, Y, P[ref], P[cand], S18, S24, icme, lab)]
    St = pd.DataFrame(strata)
    St.to_csv(out / "l23_strata.csv", index=False)
    print("\n== D-E1: change by stratum, cand vs ref (false alarm = kernel of 18 h > 0 without ICME; quiet = no kernel "
          "of 24 h; d_sse / d_wsse = share of the period's squared error of the ref, plain / official weights)")
    print(St.drop(columns=["base", "max_abs_change_kms"])[["cand", "ref", "period", "stratum", "n_hours", "share_%",
          "rmse_ref", "rmse_cme", "bias_ref", "bias_cme", "d_sse_%", "d_wsse_%"]].rename(
          columns={"rmse_cme": "rmse_cand", "bias_cme": "bias_cand"}).round(
          {"share_%": 1, "rmse_ref": 1, "rmse_cand": 1, "bias_ref": 1, "bias_cand": 1, "d_sse_%": 3, "d_wsse_%": 3}).to_string(index=False))
    seen = ["mix", "mix_l1"] + (["L3", "L3_w"] if res["L3"]["val"] else []) + \
        (["L2"] if res["L2"]["test"] else []) + (["L2_l1"] if res["L2_l1"]["test"] else [])
    if len(seen) > 2:                                  # 2025-07 -> only for the levels whose rule got that far
        PC.show(Cc, "recent", cands=seen)
        print(k[(k.period == "recent") & k.cand.isin(seen) & k.ref.isin(seen)].round(2).to_string(index=False))
    json.dump({"target": HT, "weight": HW, "rules": res, "L3_weights": W3, "l1_rule": rule}, open(out / "l23_decision.json", "w"),
              indent=1)
    print("\n->", out)


if __name__ == "__main__":
    main()
