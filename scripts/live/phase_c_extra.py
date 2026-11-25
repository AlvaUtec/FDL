#!/usr/bin/env python3
"""Phase C, C4.5 (18 Nov): two ideas that were discarded with TIMSE, measured again with the official Benchlab score on
top of the adopted mixed-loss system ("mix" = candidate_v5avg_r26_mix, its weights read from the bundle's files).
Stored predictions only, CPU. Neither can go into a bundle without new live code, so this only says whether that
would be worth doing.

  rec     blend with the 27-day recurrence: y = (1 - a) mix + a rec27 where the recurrence exists (the speed one
          rotation before the target hour is often missing), else the mix; a per lead band, grid 0 .. 0.30 step 0.05
  stack   stacking: in each member (A, B) the blend w * ensemble + (1 - w) * image Ridge is replaced by four weights
          (in-situ Ridge, XGBoost, net, image Ridge; simplex, step 0.1) per lead band, then the regime correction with
          lambda refitted; the system is the mean of the two members as now
Everything is chosen on validation 2017-04 -> 2020 (image Ridge 2010-2016, y8 targets, official score) and scored
against the mix on validation, test 2021-04 -> 2025-03 (image Ridge 2010-2016, clean) and 2025-07 -> (image Ridge r26).

Rule proposed on 18 Nov before running (Alvaro confirms or changes the threshold): live code is written for an idea
only if (1) validation: mean change per 90-day block < 0, bootstrap 95 % CI upper bound < 0, >= 60 % of blocks;
(2) test: mean < 0; (3) 2025-07 ->, y8: mean <= -1.0 %; (4) 2025-07 ->, y0: mean <= 0.

    OPENBLAS_NUM_THREADS=1 python scripts/live/phase_c_extra.py [--only rec,stack]
Output: $SWP_RESULTS/phase_c/extra_{candidates,blocks,checks}.csv, extra_choices.json
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mix_check as MC  # noqa: E402
import phase_c_check as PC  # noqa: E402

from swp.eval.metrics import official_blocks  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

H = 72
GRID_A = np.round(np.arange(0, 0.3001, 0.05), 2)
STEP = 0.1
MIN_GAIN = -1.0                                    # % on 2025-07 ->, y8 (proposed threshold for writing live code)


def off(Y, P, T):
    """Mean official score over the 90-day blocks (the columns of Y are the leads scored)."""
    return float(official_blocks(Y, P, T).score.mean())


def simplex(k=4, step=STEP):
    n = int(round(1 / step))
    return [np.round(np.array(c) * step, 4) for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]


def with_rec(mix, rec, a_band):
    a = BL.per_lead(a_band, H)[None, :]
    return np.where(np.isfinite(rec), (1 - a) * mix + a * rec, mix)


def fit_rec(mix, rec, Y, T):
    out = []
    for lo, hi in BL.BANDS:
        s = slice(lo - 1, hi)
        sc = [off(Y[:, s], np.where(np.isfinite(rec[:, s]), (1 - a) * mix[:, s] + a * rec[:, s], mix[:, s]), T) for a in GRID_A]
        out.append(float(GRID_A[int(np.argmin(sc))]))
    return out


def fit_stack(comps, Y, T):
    """comps: list of 4 (N, H) arrays (Ridge, XGBoost, net, image Ridge). -> [[4 weights] per band]."""
    W = simplex(len(comps))
    out = []
    for lo, hi in BL.BANDS:
        s = slice(lo - 1, hi)
        c = [x[:, s] for x in comps]
        sc = [off(Y[:, s], sum(w[i] * c[i] for i in range(len(c))), T) for w in W]
        out.append([float(x) for x in W[int(np.argmin(sc))]])
    return out


def stack_blend(comps, Wb):
    out = np.empty_like(comps[0])
    for (lo, hi), w in zip(BL.BANDS, Wb):
        s = slice(lo - 1, hi)
        out[:, s] = sum(w[i] * comps[i][:, s] for i in range(len(comps)))
    return out


def live_rule(K, cand, min_gain=MIN_GAIN):
    """(validation, test, recent y8, recent y0) of the proposed rule for `cand` vs mix."""
    def get(period, tgt):
        r = K[(K.period == period) & (K.target == tgt) & (K.weight == PC.HEAD_W) & (K.cand == cand) & (K.ref == "mix")]
        return r.iloc[0] if len(r) else None
    v, t, r8, r0 = get("val", PC.HEAD_T), get("test", PC.HEAD_T), get("recent", PC.HEAD_T), get("recent", PC.ALT[0][0])
    return (bool(v is not None and v["mean_%"] < 0 and v["hi_%"] < 0 and v["frac_better"] >= 0.6),
            bool(t is not None and t["mean_%"] < 0), bool(r8 is not None and r8["mean_%"] <= min_gain),
            bool(r0 is not None and r0["mean_%"] <= 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="rec,stack")
    ap.add_argument("--out", default=str(RESULTS / "phase_c"))
    a = ap.parse_args()
    todo = [x for x in a.only.split(",") if x]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 500)
    S = PC.setup()
    print("\n" + "=" * 30 + " C4.5: recurrence blend and stacking with the official score (informative) " + "=" * 30)
    v = PC.speed_series(S["cfg"]) if "rec" in todo else None
    G = {}
    for period in ("val", "test", "recent"):
        T = S["per"][period]
        img = PC.IMG_LIVE_M if period == "recent" else PC.IMG_VAL_M
        R, p, e = (MC.preds(img, m, T) for m in ("ridge", "regime_p", "regime_expert"))
        fam = [[MC.preds(en, m, T) for m in ("ridge", "xgb", "nn")] for en in PC.ENS_M]
        mem = [PC.sysw(sum(f) / 3.0, R, p, e, w["w_ensemble"], w["lambda"]) for f, w in zip(fam, S["Wmix"])]
        G[period] = {"T": T, "R": R, "p": p, "e": e, "fam": fam, "mix": sum(mem) / len(mem),
                     "rec": PC.recurrence27(v, T) if v is not None else None}
        ref = MC.avg(PC.ENS_M, img, T, S["Wmix"])              # the mix exactly as phase_c_check.py / mix_check.py build it
        print(f"  {period}: max |mix rebuilt from the three families - mix| = {np.nanmax(np.abs(G[period]['mix'] - ref)):.2g} km/s")
    g, Tv = G["val"], S["per"]["val"]
    Yv = S["Ys"][PC.HEAD_T].reindex(Tv).to_numpy()
    ok = np.isfinite(g["mix"]).all(1)
    choice = {}
    if "rec" in todo:
        t = time.time()
        choice["rec"] = fit_rec(g["mix"][ok], g["rec"][ok], Yv[ok], Tv[ok])
        cov = {k: float(np.isfinite(G[k]["rec"]).mean()) for k in G}
        print(f"rec: weight of the 27-day recurrence per band (validation, official score): {choice['rec']}; share of "
              f"(issue time, lead) with a recurrence value: {({k: round(x, 3) for k, x in cov.items()})}  ({time.time() - t:.0f} s)")
    if "stack" in todo:
        t = time.time()
        choice["stack"] = []
        for i, f in enumerate(g["fam"]):
            comps = [x[ok] for x in f] + [g["R"][ok]]
            Wb = fit_stack(comps, Yv[ok], Tv[ok])
            lam = BL.fit_lambda(stack_blend(comps, Wb), g["p"][ok], g["e"][ok], Yv[ok], Tv[ok], metric="official")
            choice["stack"].append({"weights_ridge_xgb_nn_image": Wb, "lambda": [float(x) for x in lam]})
            w = S["Wmix"][i]
            print(f"stack, member {'AB'[i]}: weights (in-situ Ridge, XGBoost, net, image Ridge) per band {Wb}, lambda {list(lam)}"
                  f"  [mix: ensemble {w['w_ensemble']} = each family a third of that, lambda {w['lambda']}]")
        print(f"  ({time.time() - t:.0f} s)")
    json.dump(choice, open(out / "extra_choices.json", "w"), indent=1)
    rows, blocks, checks = [], [], []
    for period, q in G.items():
        P = {"mix": q["mix"]}
        if "rec" in choice:
            P["rec"] = with_rec(q["mix"], q["rec"], choice["rec"])
        if "stack" in choice:
            mem = [BL.regime(stack_blend(list(f) + [q["R"]], c["weights_ridge_xgb_nn_image"]), q["p"], q["e"],
                             BL.per_lead(c["lambda"], H)) for f, c in zip(q["fam"], choice["stack"])]
            P["stack"] = sum(mem) / len(mem)
        PC.score(period, P, S["Ys"], q["T"], [(k, "mix") for k in P if k != "mix"], rows, blocks, checks)
    C, K = PC.save(out, "extra", rows, blocks, checks)
    for period in G:
        PC.show(C, period)
    print(f"\n== paired vs the mix, % change of the official score per 90-day block (- = better); weight {PC.HEAD_W} (the others in the CSV)")
    print(K[K.weight == PC.HEAD_W].round(2).to_string(index=False))
    for k in [x for x in ("rec", "stack") if x in choice]:
        r = live_rule(K, k)
        P_ = lambda x: "PASS" if x else "fail"  # noqa: E731
        print(f"proposed rule for live code, {k}: (1) validation {P_(r[0])} | (2) test {P_(r[1])} | (3) 2025-07 -> {PC.HEAD_T} <= "
              f"{MIN_GAIN:+.1f} % {P_(r[2])} | (4) 2025-07 -> {PC.ALT[0][0]} {P_(r[3])}  ->  "
              f"{'worth writing the live code' if all(r) else 'not worth touching the live code'}")
    print("\n->", out)


if __name__ == "__main__":
    main()
