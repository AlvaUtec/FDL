#!/usr/bin/env python3
"""B3 (18 Nov): does the mixed-loss retraining replace the active system with the official Benchlab score?
Stored predictions only, CPU (claude/metrica_oficial_fdl.md, section 4).

Systems (each = mean of A and B; A / B = w * ensemble + (1 - w) * image Ridge, then the regime correction):
  cur      the ACTIVE one: v4h_s8 / v4oh_s8 + image Ridge and regime r26, w / lambda as deployed (chosen with TIMSE)
  mix      the same architecture with the runs *_<suffix> (loss_weighting mix) and w / lambda chosen on validation
           with the official score (x7b_gaps.py / omni_s8_check.py --metric official: what export_bundle.py reads)
  mix+calib  mix + the linear calibration y' = y + a + (b - 1)(y - 400) per lead band, a / b fitted on validation
  ow       (informative only, no rule fixed for it) the active runs with w / lambda refitted with the official score
On validation 2017-04 -> 2020 and on test 2021-04 -> 2025-03 the r26 image Ridge is in-sample (trained to 2024-06),
so there the systems use the 2010-2016 image Ridge + regime (x3h_kmunet_s8[_<suffix>]), exactly as the weights
of the active system were chosen; 2025-07 onwards uses r26. Test with r26 is printed too, marked in-sample.

Rule fixed before running (B3). mix replaces r26 only if, with the official score (TIMSE weight, y8 targets):
  (1) validation: mean change per 90-day block < 0, bootstrap CI upper bound < 0 and >= 60 % of blocks better
      (as (a) of route A; set by Alvaro on 18 Nov before anything was run);
  (2) 2025-07 ->: mean change < 0 and >= 4/6 blocks better;
  (3) 2025-07 ->: not worse than +0.2 % with y0 targets nor with the v and v^2 weights.
The calibration goes on top of mix only with the rule of official_check.py (route A) taken on mix:
  (a) test (2010-2016 image Ridge): mean < 0, bootstrap CI upper bound < 0 and >= 60 % of blocks better;
  (b) 2025-07 ->: mean < 0 and >= 4/6 blocks better;  (c) 2025-07 ->: not worse than +0.2 % with y0, v, v^2.

    OPENBLAS_NUM_THREADS=1 python scripts/live/mix_check.py [--suffix mix]
Output: $SWP_RESULTS/mix_check_<suffix>/{candidates.csv, blocks.csv, checks.csv, decision.json}
(decision.json: verdicts, weights, and "calib" when adopted = the file for export_bundle.py --calib)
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

from avg_deep import sysw, targets  # noqa: E402
from official_check import GRID_A, GRID_B, WEIGHTS, block_stats, fit_calib, paired  # noqa: E402
from x7_stress import load_preds  # noqa: E402

from swp.eval.metrics import official_blocks  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.paths import RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

H = 72
ENS = ("v4h_s8", "v4oh_s8")                     # A, B
IMG_VAL, IMG_LIVE = "x3h_kmunet_s8", "x3h_kmunet_s8_r26"
_cache = {}


def preds(run, model, T):
    if (run, model) not in _cache:
        p = load_preds(load_cfg(ROOT / "configs" / f"trained_{run}.yaml"), model, H)
        if p is None:
            raise FileNotFoundError(f"{run}: no stored predictions '{model}'")
        _cache[(run, model)] = p[~p.index.duplicated()]
    return _cache[(run, model)].reindex(T).to_numpy(np.float64)


def member(ens, img, T, w):
    """One member (A or B): blend + regime with the weights dict w (w_ensemble, lambda)."""
    E = preds(ens, "ensemble", T)
    R, p, e = (preds(img, m, T) for m in ("ridge", "regime_p", "regime_expert"))
    return sysw(E, R, p, e, w["w_ensemble"], w["lambda"])


def avg(ens_runs, img, T, weights):
    return sum(member(e, img, T, w) for e, w in zip(ens_runs, weights)) / len(ens_runs)


def fit_official(ens, img, Tv, Yv):
    """w / lambda of one member on validation with the official score (same rows and code as x7b_gaps.py)."""
    E = preds(ens, "ensemble", Tv)
    R, p, e = (preds(img, m, Tv) for m in ("ridge", "regime_p", "regime_expert"))
    ok = np.isfinite(E).all(1) & np.isfinite(R).all(1) & np.isfinite(p).all(1)
    w = BL.fit_weights(E[ok], R[ok], Yv[ok], Tv[ok], metric="official")
    lam = BL.fit_lambda(BL.blend(E[ok], R[ok], BL.per_lead(w, H)), p[ok], e[ok], Yv[ok], Tv[ok], metric="official")
    return {"w_ensemble": [float(x) for x in w], "lambda": [float(x) for x in lam]}


def score_tables(P, Ys, T):
    """P: {name: (N, H)}; scored on the pairs every candidate has. -> {(target, weight, name): official_blocks}."""
    ok = np.ones((len(T), H), bool)
    for p in P.values():
        ok &= np.isfinite(p)
    tabs = {}
    for tgt, Ydf in Ys.items():
        Y = np.where(ok, Ydf.reindex(T).to_numpy(), np.nan)
        for wname in WEIGHTS:
            for k, p in P.items():
                tabs[(tgt, wname, k)] = official_blocks(Y, p, T, weight=wname).assign(
                    bias_kms=float(np.nanmean(np.where(np.isfinite(Y), p - Y, np.nan))))
    return tabs


def rule_b3(K, cand, val_period="val", recent="recent"):
    """The B3 rule for `cand` vs cur. K: checks frame. Returns (ok1, ok2, ok3, rows used)."""
    def get(period, tgt, w):
        r = K[(K.period == period) & (K.target == tgt) & (K.weight == w) & (K.cand == cand) & (K.ref == "cur")]
        return r.iloc[0] if len(r) else None
    v, r = get(val_period, "y8", "timse"), get(recent, "y8", "timse")
    cs = [get(recent, "y0", "timse"), get(recent, "y8", "v"), get(recent, "y8", "v2")]
    ok1 = v is not None and v["mean_%"] < 0 and v["hi_%"] < 0 and v["frac_better"] >= 0.6
    ok2 = r is not None and r["mean_%"] < 0 and r["frac_better"] >= 4 / 6 - 1e-9
    ok3 = all(c is not None and c["mean_%"] <= 0.2 for c in cs)
    return bool(ok1), bool(ok2), bool(ok3)


def rule_calib(K):
    """Route A's rule for the calibration, taken on mix (mix+calib vs mix)."""
    def get(period, tgt, w):
        r = K[(K.period == period) & (K.target == tgt) & (K.weight == w) & (K.cand == "mix+calib") & (K.ref == "mix")]
        return r.iloc[0] if len(r) else None
    a, b = get("test", "y8", "timse"), get("recent", "y8", "timse")
    cs = [get("recent", "y0", "timse"), get("recent", "y8", "v"), get("recent", "y8", "v2")]
    ok_a = a is not None and a["mean_%"] < 0 and a["hi_%"] < 0 and a["frac_better"] >= 0.6
    ok_b = b is not None and b["mean_%"] < 0 and b["frac_better"] >= 4 / 6 - 1e-9
    ok_c = all(c is not None and c["mean_%"] <= 0.2 for c in cs)
    return bool(ok_a), bool(ok_b), bool(ok_c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffix", default="mix", help="runs <run>_<suffix> (configs trained_<run>_<suffix>.yaml)")
    ap.add_argument("--weights", default=None, help="x7b_weights.json of x7b_gaps.py --metric official (member A)")
    ap.add_argument("--weights2", default=None, help="weights.json of omni_s8_check.py --metric official (member B)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    suf = a.suffix
    tag = "" if suf == "mix" else f"_{suf}"
    fW = Path(a.weights or RESULTS / f"x7_s8_official{tag}" / "x7b_weights.json")
    fW2 = Path(a.weights2 or RESULTS / f"omni_s8_official{tag}" / "weights.json")
    out = Path(a.out or RESULTS / f"mix_check_{suf}")
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    key = f"cand_s8_{suf}"
    ens_m = tuple(f"{e}_{suf}" for e in ENS)
    img_val_m, img_live_m = f"{IMG_VAL}_{suf}", f"{IMG_LIVE}_{suf}"

    c8 = load_cfg(ROOT / "configs" / "trained_v4h_s8.yaml")
    ds, _ = D.load(run_dir(c8) / "dataset")
    tt = pd.DatetimeIndex(pd.to_datetime(np.asarray(ds["t0"]), utc=True))
    sp = np.asarray(ds["split"])
    cad = np.isin(tt.hour, c8["evaluate"]["issue_hours_utc"])
    Ys = targets(tt)
    per = {k: tt[cad & (sp == D.SPLIT_CODES[c])] for k, c in (("val", "val"), ("test", "test"), ("recent", "holdout"))}
    Tv = per["val"]
    Yv = Ys["y8"].reindex(Tv).to_numpy()

    # ---- weights: the active ones (deployed), the mixed-loss ones (official metric), and "ow" (informative)
    Wcur = [json.load(open(RESULTS / "x7_s8" / "x7b_weights.json"))["cand_s8"],
            json.load(open(RESULTS / "omni_s8" / "weights.json"))["cand_s8"]]
    assert [w["ensemble"] for w in Wcur] == list(ENS), [w["ensemble"] for w in Wcur]
    here = [fit_official(e, img_val_m, Tv, Yv) for e in ens_m]
    Wmix, src = [], []
    for f, e, h in zip((fW, fW2), ens_m, here):
        if f.exists() and key in json.load(open(f)):
            w = json.load(open(f))[key]
            assert w["ensemble"] == e, (str(f), w["ensemble"], e)
            same = w["w_ensemble"] == h["w_ensemble"] and w["lambda"] == h["lambda"]
            src.append(f"{f} ({'= refit here' if same else 'WARNING: differs from the refit here ' + json.dumps(h)})")
            Wmix.append(w)
        else:
            src.append(f"fitted here (no {key} in {f}: run x7b_gaps.py / omni_s8_check.py --metric official before the bundle)")
            Wmix.append(h)
    Wow = [fit_official(e, IMG_VAL, Tv, Yv) for e in ENS]
    print("weights (w ensemble per band 1-24 / 25-48 / 49-72 h; lambda), chosen on validation 2017-04 -> 2020:")
    for name, Ws in (("cur (deployed, TIMSE)", Wcur), (f"mix ({suf}, official)", Wmix), ("ow (active runs, official)", Wow)):
        for m, w in zip("AB", Ws):
            print(f"  {name:28s} {m}: w {w['w_ensemble']}  lambda {w['lambda']}")
    for m, s in zip("AB", src):
        print(f"  mix {m} weights from: {s}")

    # ---- systems per period
    def systems(T, img, img_m):
        return {"cur": avg(ENS, img, T, Wcur), "mix": avg(ens_m, img_m, T, Wmix), "ow": avg(ENS, img, T, Wow)}

    Pval = systems(Tv, IMG_VAL, img_val_m)
    calib = fit_calib(block_stats(Yv, Pval["mix"], Tv, "timse"))
    print(f"calibration fitted on validation on mix (y8, TIMSE weight): {calib}")
    if any(x in (GRID_A[0], GRID_A[-1]) for x in calib["a"]) or any(x in (GRID_B[0], GRID_B[-1]) for x in calib["b"]):
        print(f"  NOTE: a calibration value sits on the edge of its grid (a {GRID_A[0]:g} .. {GRID_A[-1]:g}, "
              f"b {GRID_B[0]:g} .. {GRID_B[-1]:g}): the optimum may lie outside")
    periods = {"val": (Tv, Pval, "validation 2017-04 -> 2020, image Ridge 2010-2016 (w / lambda / calib chosen here)"),
               "test": (per["test"], systems(per["test"], IMG_VAL, img_val_m),
                        "test 2021-04 -> 2025-03, image Ridge 2010-2016 (clean)"),
               "test_r26": (per["test"], systems(per["test"], IMG_LIVE, img_live_m),
                            "test 2021-04 -> 2025-03, image Ridge r26 (IN-SAMPLE for the image part: informative only)"),
               "recent": (per["recent"], systems(per["recent"], IMG_LIVE, img_live_m),
                          "2025-07 ->, image Ridge r26 (the systems as they would be submitted)")}
    rows, blocks, checks = [], [], []
    for pname, (T, P, _) in periods.items():
        P["mix+calib"] = BL.calibrate(P["mix"], calib)
        tabs = score_tables(P, Ys, T)
        for (tgt, wname, k), t in tabs.items():
            rows.append({"period": pname, "target": tgt, "weight": wname, "cand": k, "score": t.score.mean(),
                         "rmse": t.rmse.mean(), "wrmse": t.wrmse.mean(), "bias_kms": t.bias_kms.iloc[0], "n_blocks": len(t)})
            blocks.append(t.assign(period=pname, target=tgt, weight=wname, cand=k).reset_index())
        for tgt in Ys:
            for wname in WEIGHTS:
                for k, r in (("mix", "cur"), ("mix+calib", "cur"), ("ow", "cur"), ("mix+calib", "mix")):
                    checks.append({"period": pname, "target": tgt, "weight": wname, "cand": k, "ref": r,
                                   **paired(tabs[(tgt, wname, k)].score, tabs[(tgt, wname, r)].score)})
    C, K = pd.DataFrame(rows), pd.DataFrame(checks)
    C.to_csv(out / "candidates.csv", index=False)
    pd.concat(blocks).to_csv(out / "blocks.csv", index=False)
    K.to_csv(out / "checks.csv", index=False)
    for pname, (T, _, label) in periods.items():
        g = C[(C.period == pname) & (C.target == "y8") & (C.weight == "timse")]
        print(f"\n== {pname}: {label}; {len(T)} issue times, {int(g.n_blocks.iloc[0])} blocks; y8, TIMSE weight "
              "(score = official, lower is better)")
        print(g.set_index("cand")[["score", "rmse", "wrmse", "bias_kms"]].round(2).to_string())
    print("\n== paired, % change of the official score per 90-day block (- = better); y8 / timse is the main row")
    print(K.round(2).to_string(index=False))
    piv = pd.concat(blocks)
    piv = piv[(piv.period == "recent") & (piv.target == "y8") & (piv.weight == "timse")].pivot_table(
        index="block_start", columns="cand", values="score")
    print("\n== 2025-07 ->, official score per 90-day block (y8, TIMSE weight)")
    print(piv[["cur", "mix", "mix+calib", "ow"]].round(2).to_string())

    # ---- rules (fixed before running; see the module docstring)
    m1, m2, m3 = rule_b3(K, "mix")
    adopt_mix = m1 and m2 and m3
    ca, cb, cc = rule_calib(K)
    adopt_calib = adopt_mix and ca and cb and cc
    o1, o2, o3 = rule_b3(K, "ow")
    P_ = lambda x: "PASS" if x else "fail"  # noqa: E731
    print(f"\nRULE B3, mix vs cur: (1) validation {P_(m1)} | (2) 2025-07 -> {P_(m2)} | (3) y0 / v / v2 {P_(m3)}"
          f"  ->  {'ADOPT mix' if adopt_mix else 'mix does NOT replace r26'}")
    print(f"calibration on top of mix (route A's rule): (a) test {P_(ca)} | (b) 2025-07 -> {P_(cb)} | (c) y0 / v / v2 {P_(cc)}"
          f"  ->  {'with calib' if adopt_calib else 'without calib'}")
    print(f"informative (no rule was fixed for it): ow under the B3 rule: (1) {P_(o1)} | (2) {P_(o2)} | (3) {P_(o3)}")
    dec = {"suffix": suf, "adopt_mix": bool(adopt_mix), "adopt_calib_on_mix": bool(adopt_calib),
           "rule_mix": {"validation": m1, "recent": m2, "robust": m3}, "rule_calib": {"test": ca, "recent": cb, "robust": cc},
           "ow_informative": {"validation": o1, "recent": o2, "robust": o3},
           "weights_mix": dict(zip("AB", Wmix)), "weights_mix_source": dict(zip("AB", src)),
           "weights_ow": dict(zip("AB", Wow)), "calib_fitted": calib}
    if adopt_calib:
        dec["calib"] = calib                              # read by export_bundle.py --calib
    json.dump(dec, open(out / "decision.json", "w"), indent=1)
    if adopt_mix:
        print(f"bundle: python scripts/live/export_bundle.py --set s8avg_r26_{suf} --weights {fW} --weights2 {fW2}"
              + (f" --calib {out / 'decision.json'}" if adopt_calib else "")
              + f" --out {RESULTS / 'bundle' / f'candidate_v5avg_r26_{suf}'}")
    print("->", out)


if __name__ == "__main__":
    main()
