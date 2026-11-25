#!/usr/bin/env python3
"""M3 / M5 (25 Nov): the systems that can be delivered, re-measured with the published scorer (pct) and status-0
targets (y0). Stored predictions only, CPU. Nothing is refitted except "mix_pct" (which is that refit).

  cur      r26 active before 19 Nov (TIMSE runs; weights of its bundle)
  mix      the adopted mixed-loss system = the cand of the active submission #10 (weights of its bundle)
  stack    D1: the stacked members exactly as prepared (phase_c/extra_choices.json, chosen 18 Nov with the old
           weight; NOT refitted here)
  mix_pct  the mix runs with w / lambda chosen again on validation 2017-04 -> 2020 with pct + y0 (the same code as
           mix_check.fit_official); validation / test use the 2010-2016 image Ridge, 2025-07 -> the r26 one
Pairs and rules (the ones of the phases, only the metric changes; reglas_oficiales section 5):
  B3    mix vs cur         validation mean < 0, CI < 0, >= 60 %; 2025-07 -> mean < 0 and >= 4/6; robustness <= +0.2 %
  C4.5  stack vs mix       live-code rule of phase C: validation mean < 0, CI < 0, >= 60 %; test mean < 0;
                           2025-07 -> y0 <= -1.0 %; 2025-07 -> other target <= 0. Also printed: whether the gain
                           holds on validation AND test with CI < 0 (what Alvaro decided on 18 Nov to go by).
  B3'   mix_pct vs mix     rule of B3, against the active cand
M5 (fixed): the cand to deliver is the first that passes: (1) stack, (2) mix_pct, (3) the active mix.
Informative (added 25 Nov before the numbers): RMSE and bias with observed V < 400 km/s, and by speed bin.

    OPENBLAS_NUM_THREADS=1 python scripts/live/m3_check.py
Output: $SWP_RESULTS/m3/{candidates,blocks,checks,bins}.csv, decision.json (mix_pct weights inside)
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

from swp.paths import RESULTS  # noqa: E402

HT, HW, ALT = PC.HEAD_T, PC.HEAD_W, PC.ALT
P_ = lambda x: "PASS" if x else "fail"  # noqa: E731
PAIRS = [("mix", "cur"), ("stack", "mix"), ("mix_pct", "mix"), ("stack", "mix_pct")]


def get(K, period, tgt, w, cand, ref):
    r = K[(K.period == period) & (K.target == tgt) & (K.weight == w) & (K.cand == cand) & (K.ref == ref)]
    return r.iloc[0] if len(r) else None


def rule_b3(K, cand, ref):
    v, r = get(K, "val", HT, HW, cand, ref), get(K, "recent", HT, HW, cand, ref)
    cs = [get(K, "recent", t, w, cand, ref) for t, w in ALT]
    ok1 = v is not None and v["mean_%"] < 0 and v["hi_%"] < 0 and v["frac_better"] >= 0.6
    ok2 = r is not None and r["mean_%"] < 0 and r["frac_better"] >= 4 / 6 - 1e-9
    ok3 = all(c is not None and c["mean_%"] <= 0.2 for c in cs)
    return bool(ok1), bool(ok2), bool(ok3)


def rule_live(K, cand, ref, min_gain=-1.0):
    v, t = get(K, "val", HT, HW, cand, ref), get(K, "test", HT, HW, cand, ref)
    r, r2 = get(K, "recent", HT, HW, cand, ref), get(K, "recent", ALT[0][0], ALT[0][1], cand, ref)
    return (bool(v is not None and v["mean_%"] < 0 and v["hi_%"] < 0 and v["frac_better"] >= 0.6),
            bool(t is not None and t["mean_%"] < 0), bool(r is not None and r["mean_%"] <= min_gain),
            bool(r2 is not None and r2["mean_%"] <= 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RESULTS / "m3"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    S = PC.setup()
    print(f"\n{'=' * 30} M3: re-measure with target {HT}, weight {HW} (robustness rows: {ALT}) {'=' * 30}")
    stack = PD.load_stack()
    Tv = S["per"]["val"]
    Yv = S["Ys"][HT].reindex(Tv).to_numpy()
    Wpct = [MC.fit_official(e, PC.IMG_VAL_M, Tv, Yv) for e in PC.ENS_M]
    for m, w, w0 in zip("AB", Wpct, S["Wmix"]):
        print(f"  mix_pct {m}: w {w['w_ensemble']} lambda {w['lambda']}   [mix: w {w0['w_ensemble']} lambda {w0['lambda']}]")
    same = all(w["w_ensemble"] == w0["w_ensemble"] and w["lambda"] == w0["lambda"] for w, w0 in zip(Wpct, S["Wmix"]))
    rows, blocks, checks, bins = [], [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for period in ("val", "test", "recent"):
            T = S["per"][period]
            recent = period == "recent"
            B = PD.build(S, period, stack=stack)
            P = {"cur": MC.avg(MC.ENS, MC.IMG_LIVE if recent else MC.IMG_VAL, T, S["Wcur"]), "mix": B["mix"], "stack": B["stack"],
                 "mix_pct": MC.avg(PC.ENS_M, PC.IMG_LIVE_M if recent else PC.IMG_VAL_M, T, Wpct)}
            PC.score(period, P, S["Ys"], T, PAIRS, rows, blocks, checks)
            Y = S["Ys"][HT].reindex(T).to_numpy()
            bins += PD.speed_bins(period, P, Y)
            ok = np.isfinite(Y) & (Y < 400)
            for p in P.values():
                ok &= np.isfinite(p)
            print(f"-- {period}: observed V < 400 km/s ({int(ok.sum())} pairs, {HT}): RMSE / bias  " + "; ".join(
                f"{k} {np.sqrt(np.mean((p - Y)[ok] ** 2)):.1f} / {np.mean((p - Y)[ok]):+.1f}" for k, p in P.items()))
    C, K = PC.save(out, "m3", rows, blocks, checks)
    Bn = pd.DataFrame(bins)
    Bn.to_csv(out / "m3_bins.csv", index=False)
    for period in ("val", "test", "recent"):
        PC.show(C, period)
        PD.show_bins(Bn, period)
    PC.show(C, "recent", tgt=ALT[0][0], wname=ALT[0][1])
    print(f"\n== paired, % change of the official score per 90-day block (- = first is better); weight {HW}")
    print(K[K.weight == HW].round(2).to_string(index=False))
    print(f"\n== robustness rows on 2025-07 ->: {ALT}")
    print(K[(K.period == "recent") & np.asarray([(t, w) in ALT for t, w in zip(K.target, K.weight)], bool)].round(2).to_string(index=False))
    b3 = rule_b3(K, "mix", "cur")
    lv = rule_live(K, "stack", "mix")
    v, t = get(K, "val", HT, HW, "stack", "mix"), get(K, "test", HT, HW, "stack", "mix")
    holds = bool(v["mean_%"] < 0 and v["hi_%"] < 0 and t["mean_%"] < 0 and t["hi_%"] < 0)
    b3p = (False, False, False) if same else rule_b3(K, "mix_pct", "mix")
    print(f"\nRULE B3  mix vs cur: (1) validation {P_(b3[0])} | (2) 2025-07 -> {P_(b3[1])} | (3) robustness {P_(b3[2])}  ->  "
          f"{'mix stays' if all(b3) else 'B3 DOES NOT PASS with the published scorer'}")
    print(f"RULE C4.5 stack vs mix (live-code rule): (1) validation {P_(lv[0])} | (2) test {P_(lv[1])} | (3) 2025-07 -> "
          f"{HT} <= -1.0 % {P_(lv[2])} | (4) 2025-07 -> {ALT[0][0]} <= 0 {P_(lv[3])}  ->  {P_(all(lv))}; "
          f"gain with CI < 0 on validation AND test (the 18 Nov criterion): {P_(holds)}")
    print("RULE B3' mix_pct vs mix: " + ("the same weights as the mix: nothing to compare" if same else
          f"(1) validation {P_(b3p[0])} | (2) 2025-07 -> {P_(b3p[1])} | (3) robustness {P_(b3p[2])}  ->  {P_(all(b3p))}"))
    m5 = "stack" if all(lv) else ("mix_pct" if all(b3p) else "mix (active: nothing to upload)")
    print(f"\nM5 (fixed order: stack by its rule -> mix_pct by B3 -> the active mix): {m5}"
          + ("" if all(lv) or not holds else "   [stack fails the written live-code rule but keeps the 18 Nov criterion: "
             "Alvaro decides]"))
    json.dump({"target": HT, "weight": HW, "alt": ALT, "mix_pct": Wpct, "mix_pct_equals_mix": same,
               "b3_mix_vs_cur": b3, "live_rule_stack_vs_mix": lv, "stack_holds_val_and_test": holds,
               "b3_mix_pct_vs_mix": b3p, "m5": m5}, open(out / "decision.json", "w"), indent=1)
    print("\n->", out)


if __name__ == "__main__":
    main()
