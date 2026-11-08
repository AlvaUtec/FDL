#!/usr/bin/env python3
"""X7 (26 Oct): what each live failure costs the candidate, on the test split (16 blocks of 90 d,
issue hours 00/06/12/18 UTC), and which fallback to use.

The candidate is rebuilt from its saved models, issue time by issue time, with the live code path
(swp.live.features.features_at + swp.live.models):
    y = blend(v4h ensemble, x3h Ridge; w per band) + lam * p * (expert - blend)      [regime X3e-2]
Variants (each compared with "ideal" = everything available, as in training):
  ideal          parity check: must reproduce the stored offline predictions (printed max |diff|)
  ace_hide<g>    the g hours before the last usable ACE row are missing at t0. g = 1 is the live
                 situation without the rtsw fill (the sohoftp row t appears at ~t + 1 h 17 min, so at t0
                 the last row is t0 - 2 h); larger g = an ACE gap that reaches t0
  ace_fill[_v<sd>]  task 30: the hidden last hour rebuilt from the rtsw 1-minute feed, which (F0, 19 Oct)
                 carries only speed and |B|: V and Bt kept (V + Gaussian error of sd km/s for a partial
                 hour), N, T and Bz of that hour missing
  ace_fill5[_c2] / ace_fillvb_c2 / ace_fillv_c2   X7d (2 Nov): the hidden last hour rebuilt from the feed as it
                 is now (all five channels, or V + Bt, or V only), exact or with the per-channel Gaussian error
                 measured in C2 (--fill-noise, sd per channel of the rebuilt last hour vs the official value)
  lag2           models retrained with availability_lag_h = 2 (v4h_lag2 + x3h_kmunet_lag2 [+ its regime]),
                 weights and lambda re-chosen on validation: the alternative to ace_hide1
  img_stale<s>   AIA images s hours older than now allowed (availability_min + s h; the 14 h max age
                 still applies, so the oldest lags can drop out)
  noimg_v4h      no AIA: v4h ensemble alone (the planned fallback)
  noimg_impute   no AIA: candidate with the image features missing (Ridge median-imputes, XGBoost NaN)
  noimg_reginsitu  no AIA: v4h ensemble + a regime trained on in-situ features only (if
                 train_regime.py was run on --regime-insitu; lambda chosen on validation)
  nohmi_impute   no HMI: candidate with the magnetic features missing
  nohmi_nomag    no HMI: x3h_kmunet_nomag Ridge in the blend (regime fed with missing HMI)
  img_keep_<lags>[_nohmi]  8 Nov (live jsoc1 at ~10 s per request: the 240 s image budget ran out after the
                 first lags): only the image features of those lags (e.g. img_keep_0-1-2-3: lags 0-3 downloaded,
                 4, 5, 6, 27 missing), the rest imputed as live; _nohmi also blanks the magnetic features
                 (HMI not downloaded, which saves requests). Compared with ideal and with noimg_v4h
Output: $SWP_RESULTS/x7/x7_summary.csv (+ x7_blocks.csv, parity.json); rows appended to comparisons.csv.

    OMP_NUM_THREADS=8 python scripts/live/x7_stress.py            # all variants (~15-25 min on 8 CPU)
    python scripts/live/x7_stress.py --limit 300 --variants ideal,ace_hide1   # quick check
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.data.frame import load_frame  # noqa: E402
from swp.eval.paired import block_table, paired, verdict  # noqa: E402
from swp.features import dataset as D  # noqa: E402
from swp.live import blend as BL  # noqa: E402
from swp.live.features import features_at  # noqa: E402
from swp.live.models import run_models  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402
from swp.runs import load_cfg, run_dir  # noqa: E402

ALL = ["ideal", "ace_hide1", "ace_hide2", "ace_hide6", "ace_hide12", "ace_hide24", "ace_fill", "ace_fill_v5",
       "ace_fill_v10", "lag2",
       "img_stale6", "img_stale12", "img_stale24", "noimg_v4h", "noimg_impute", "noimg_reginsitu",
       "nohmi_impute", "nohmi_nomag"]


def load_preds(cfg, model, H=72):
    ens = cfg.get("evaluate", {}).get("ensembles", {"ensemble": ["ridge", "xgb", "nn"]})
    members = ens.get(model)
    if members:
        parts = [load_preds(cfg, m, H) for m in members]
        return sum(p.reindex(parts[0].index) for p in parts) / len(parts)
    shards = sorted((run_dir(cfg) / "predictions" / model).glob("shard_*.parquet"))
    if not shards:
        return None
    df = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True)
    return df.set_index("t0")[[f"p{k}" for k in range(1, H + 1)]]


def floats(s):
    return [float(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="configs/trained_v4h_insitu.yaml", help="in-situ ensemble run (ridge, xgb, nn)")
    ap.add_argument("--b", default="configs/trained_x3h_kmunet.yaml", help="image Ridge run, holds models/regime")
    ap.add_argument("--nomag", default="configs/trained_x3h_kmunet_nomag.yaml")
    ap.add_argument("--lag2-a", default="configs/trained_v4h_lag2.yaml")
    ap.add_argument("--lag2-b", default="configs/trained_x3h_kmunet_lag2.yaml")
    ap.add_argument("--regime-insitu", default="configs/trained_v4h_insitu.yaml",
                    help="run whose predictions regime_p / regime_expert come from an in-situ-only regime")
    ap.add_argument("--w", default="0.80,0.55,0.50", help="weight of the ensemble per band (validation 2017-2020)")
    ap.add_argument("--lam", default="0.75,1.00,1.00", help="regime lambda per band (validation)")
    ap.add_argument("--variants", default=",".join(ALL))
    ap.add_argument("--fill-noise", default="V=9.5,N=2.4,T=35000,Bt=0.7,Bz=2.0",
                    help="X7d: sd of the rebuilt last hour per channel (C2, ACE, margin 15 min)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N issue times (quick check)")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", default=str(RESULTS / "x7"))
    a = ap.parse_args()
    t_start = time.time()
    variants = [v for v in a.variants.split(",") if v]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cA, cB = load_cfg(ROOT / a.a), load_cfg(ROOT / a.b)
    dsA, mA = D.load(run_dir(cA) / "dataset")
    dsB, mB = D.load(run_dir(cB) / "dataset")
    H = mA["horizon_h"]
    tA = pd.DatetimeIndex(pd.to_datetime(np.asarray(dsA["t0"]), utc=True))
    tB = pd.DatetimeIndex(pd.to_datetime(np.asarray(dsB["t0"]), utc=True))
    hours = cA["evaluate"]["issue_hours_utc"]
    sel = np.flatnonzero((np.asarray(dsA["split"]) == D.SPLIT_CODES[a.split]) & np.isin(tA.hour, hours))
    if a.limit:
        sel = sel[:a.limit]
    t0 = tA[sel]
    iB = tB.get_indexer(t0)
    assert (iB >= 0).all(), "issue times of the two runs differ"
    Y = np.asarray(dsA["Y"][sel], np.float64)
    namesA, namesB = mA["feature_names"], mB["feature_names"]
    nI = len(namesA)
    assert namesB[:nI] == namesA, "x3h must start with the v4h in-situ features"
    XB_off = np.asarray(dsB["X_tab"][iB], np.float32)
    img_cols = np.arange(nI, len(namesB))
    print(f"X7 on {a.split}: {len(sel)} issue times ({t0.min():%Y-%m-%d} -> {t0.max():%Y-%m-%d}), "
          f"{nI} in-situ + {len(img_cols)} image features; variants: {', '.join(variants)}", flush=True)

    w = BL.per_lead(floats(a.w), H)
    lam = BL.per_lead(floats(a.lam), H)
    mods_A = run_models(run_dir(cA), ("ridge", "xgb", "nn"), H)
    mods_B = run_models(run_dir(cB), ("ridge", "regime"), H)
    assert set(mods_A) == {"ridge", "xgb", "nn"} and set(mods_B) == {"ridge", "regime"}, \
        f"missing models: A {sorted(mods_A)}, B {sorted(mods_B)} (regime: rerun train_regime.py)"

    frame = load_frame(cA["data"])
    cache = {}

    def insitu(hide, keep=(), sd=0.0, noise=None):
        noise = noise if noise is not None else ({"V": sd} if sd else None)
        key = (hide, tuple(keep), tuple(sorted((noise or {}).items())))
        if key not in cache:
            t = time.time()
            cache[key] = features_at(frame, t0, cA, hide_h=hide, keep=keep, noise=noise)
            assert cache[key]["names"] == namesA
            print(f"  in-situ features, hide {hide} h, keep {list(keep)}, V error sd {sd}: {time.time() - t:.0f} s",
                  flush=True)
        return cache[key]

    def members(f, XB):
        """Predictions of every member for in-situ features f and the full x3h matrix XB."""
        X, base, win = f["X"], f["base"], f["channels"]
        r = {"ridgeA": mods_A["ridge"].predict(X, base), "xgbA": mods_A["xgb"].predict(X, base),
             "nnA": mods_A["nn"].predict(X, base, win), "ridgeB": mods_B["ridge"].predict(XB, base)}
        r["ens"] = (r["ridgeA"] + r["xgbA"] + r["nnA"]) / 3.0
        r["p"], r["expert"] = mods_B["regime"].predict(XB, base)
        return r

    def candidate(r, ridgeB=None):
        bl = BL.blend(r["ens"], r["ridgeB"] if ridgeB is None else ridgeB, w)
        return BL.regime(bl, r["p"], r["expert"], lam)

    def with_insitu(f, XB=None):
        XB = XB_off.copy() if XB is None else XB.copy()
        XB[:, :nI] = f["X"]
        return XB

    P, notes = {}, {}
    f0 = insitu(0)
    r0 = members(f0, with_insitu(f0))
    P["ideal"] = candidate(r0)

    # parity with the offline pipeline (features and every member)
    par = {"features_max_abs_diff": float(np.nanmax(np.abs(f0["X"] - np.asarray(dsA["X_tab"][sel], np.float32)))),
           "features_nan_mismatch": int((np.isnan(f0["X"]) != np.isnan(np.asarray(dsA["X_tab"][sel]))).sum())}
    off = {"ridgeA": (cA, "ridge"), "xgbA": (cA, "xgb"), "nnA": (cA, "nn"), "ridgeB": (cB, "ridge"),
           "p": (cB, "regime_p"), "expert": (cB, "regime_expert")}
    for k, (c, m) in off.items():
        o = load_preds(c, m, H)
        if o is not None:
            o = o.reindex(t0).to_numpy(np.float64)
            par[f"{k}_max_abs_diff"] = float(np.nanmax(np.abs(r0[k] - o)))
    print("parity with the offline predictions (max |diff|; km/s, p in probability):")
    for k, v in par.items():
        print(f"  {k:24s} {v:.4g}")
    json.dump(par, open(out_dir / "parity.json", "w"), indent=1)

    for v in variants:
        if v == "ideal":
            continue
        try:
            if v.startswith("ace_hide"):
                f = insitu(int(v[len("ace_hide"):]))
                P[v] = candidate(members(f, with_insitu(f)))
            elif v in ("ace_fill5", "ace_fill5_c2", "ace_fillvb_c2", "ace_fillv_c2") or v.startswith("ace_fillk_"):
                if v.startswith("ace_fillk_"):          # X7d-2 (4 Nov): any channel set, e.g. ace_fillk_V-N-Bt-Bz_c2
                    keep = tuple(v[len("ace_fillk_"):].removesuffix("_c2").split("-"))
                    assert set(keep) <= {"V", "N", "T", "Bt", "Bz"}, keep
                else:
                    keep = ("V", "N", "T", "Bt", "Bz") if "fill5" in v else (("V", "Bt") if "fillvb" in v else ("V",))
                nz = {k: float(x) for k, x in (p.split("=") for p in a.fill_noise.split(","))}
                noise = {k: s for k, s in nz.items() if k in keep} if v.endswith("_c2") else None
                f = insitu(1, keep=keep, noise=noise or {})
                P[v] = candidate(members(f, with_insitu(f)))
                notes[v] = f"kept {list(keep)}, error sd {noise or 0}"
            elif v.startswith("ace_fill"):
                sd = float(v.split("_v")[1]) if "_v" in v else 0.0
                f = insitu(1, keep=("V", "Bt"), sd=sd)
                P[v] = candidate(members(f, with_insitu(f)))
            elif v.startswith("img_stale"):
                from swp.features import aia
                s = int(v[len("img_stale"):])
                acfg = dict(cB["aia"], availability_min=cB["aia"].get("availability_min", 18) + 60 * s)
                Xa, na, _ = aia.build_features(t0.asi8, acfg, DATA)
                assert na == namesB[nI:], "image feature names changed"
                XB = with_insitu(f0)
                XB[:, nI:] = Xa
                P[v] = candidate(members(f0, XB))
                notes[v] = f"image rows with no image at all: {float(np.isnan(Xa).all(1).mean()):.1%}"
            elif v.startswith("img_keep_"):           # 8 Nov: only some lags downloaded (image budget)
                import re
                spec = v[len("img_keep_"):]
                nohmi = spec.endswith("_nohmi")
                spec = spec.removesuffix("_nohmi")
                keep = {int(x) for x in spec.split("-")} if spec != "none" else set()
                lag_of = {j: int(m.group(1)) for j in img_cols if (m := re.search(r"_lag(\d+)d$", namesB[j]))}
                drop = [j for j, d in lag_of.items() if d not in keep]
                if nohmi:
                    drop = sorted(set(drop) | {j for j in img_cols if "_br_mean" in namesB[j] or "_imbalance" in namesB[j]})
                XB = with_insitu(f0)
                XB[:, drop] = np.nan
                P[v] = candidate(members(f0, XB))
                notes[v] = (f"kept lags {sorted(keep)}{' without HMI' if nohmi else ''}: {len(img_cols) - len(drop)} of "
                            f"{len(img_cols)} image features ({len(img_cols) - len(lag_of)} without a lag in the name)")
            elif v == "noimg_v4h":
                P[v] = r0["ens"].astype(np.float64)
            elif v == "noimg_impute":
                XB = with_insitu(f0)
                XB[:, nI:] = np.nan
                P[v] = candidate(members(f0, XB))
            elif v == "nohmi_impute" or v == "nohmi_nomag":
                cN = load_cfg(ROOT / a.nomag)
                _, mN = D.load(run_dir(cN) / "dataset")
                mag = [j for j, n in enumerate(namesB) if n not in set(mN["feature_names"])]
                assert mag and all(j >= nI for j in mag)
                notes[v] = f"{len(mag)} magnetic features"
                XB = with_insitu(f0)
                XB[:, mag] = np.nan
                r = members(f0, XB)
                if v == "nohmi_impute":
                    P[v] = candidate(r)
                else:
                    mN_ridge = run_models(run_dir(cN), ("ridge",), H)["ridge"]
                    _, mNmeta = D.load(run_dir(cN) / "dataset")
                    keep = [namesB.index(n) for n in mNmeta["feature_names"]]
                    P[v] = candidate(r, ridgeB=mN_ridge.predict(XB[:, keep], f0["base"]))
            elif v in ("lag2", "noimg_reginsitu"):
                # offline predictions on validation (to choose weights / lambda) and on the evaluated split
                dsv_t = tA[(np.asarray(dsA["split"]) == D.SPLIT_CODES["val"]) & np.isin(tA.hour, hours)]
                ival = tA.get_indexer(dsv_t)
                Yv = np.asarray(dsA["Y"][ival], np.float64)
                both = dsv_t.append(t0)
                if v == "lag2":
                    c2a, c2b = load_cfg(ROOT / a.lag2_a), load_cfg(ROOT / a.lag2_b)
                    E2, R2 = load_preds(c2a, "ensemble", H), load_preds(c2b, "ridge", H)
                    p2, e2 = load_preds(c2b, "regime_p", H), load_preds(c2b, "regime_expert", H)
                    if E2 is None or R2 is None:
                        raise FileNotFoundError("lag-2 runs have no predictions yet")
                    E2, R2 = (x.reindex(both).to_numpy(np.float64) for x in (E2, R2))
                    nv = len(dsv_t)
                    w2 = BL.fit_weights(E2[:nv], R2[:nv], Yv, dsv_t)
                    bl2 = BL.blend(E2, R2, BL.per_lead(w2, H))
                    msg = f"weights {w2}"
                    if p2 is not None:
                        p2, e2 = (x.reindex(both).to_numpy(np.float64) for x in (p2, e2))
                        l2 = BL.fit_lambda(bl2[:nv], p2[:nv], e2[:nv], Yv, dsv_t)
                        bl2 = BL.regime(bl2, p2, e2, BL.per_lead(l2, H))
                        msg += f", lambda {l2}"
                    else:
                        msg += ", no regime (train_regime.py not run on the lag-2 run)"
                    P[v] = bl2[nv:]
                    notes[v] = msg
                else:
                    cR = load_cfg(ROOT / a.regime_insitu)
                    pR, eR = load_preds(cR, "regime_p", H), load_preds(cR, "regime_expert", H)
                    if pR is None:
                        raise FileNotFoundError("no in-situ regime predictions (train_regime.py --config v4h)")
                    E = load_preds(cA, "ensemble", H).reindex(both).to_numpy(np.float64)
                    pR, eR = (x.reindex(both).to_numpy(np.float64) for x in (pR, eR))
                    nv = len(dsv_t)
                    lr = BL.fit_lambda(E[:nv], pR[:nv], eR[:nv], Yv, dsv_t)
                    P[v] = BL.regime(E, pR, eR, BL.per_lead(lr, H))[nv:]
                    notes[v] = f"lambda {lr}"
            else:
                raise ValueError(f"unknown variant {v}")
            print(f"  {v}: done {notes.get(v, '')}", flush=True)
        except (FileNotFoundError, AssertionError, KeyError) as e:
            print(f"  {v}: SKIPPED ({type(e).__name__}: {e})", flush=True)

    # paired comparisons on the same (t0, lead) pairs
    pairs = [(v, "ideal") for v in P if v != "ideal"]
    extra = [("ace_fill5", "ace_hide1"), ("ace_fill5_c2", "ace_hide1"), ("ace_fillvb_c2", "ace_hide1"),
             ("ace_fillv_c2", "ace_hide1"), ("ace_fill5_c2", "ace_fillvb_c2"), ("lag2", "ace_hide1"), ("ace_fill", "ace_hide1"), ("ace_fill_v5", "ace_hide1"),
             ("ace_fill_v10", "ace_hide1"), ("ace_fill", "lag2"), ("ace_fill_v10", "lag2"), ("noimg_impute", "noimg_v4h"), ("noimg_reginsitu", "noimg_v4h"),
             ("nohmi_nomag", "nohmi_impute"), ("img_stale24", "noimg_v4h")]
    pairs += [p for p in extra if p[0] in P and p[1] in P]
    pairs += [(v, "ace_hide1") for v in P if v.startswith("ace_fillk_") and "ace_hide1" in P]
    pairs += [(v, "noimg_v4h") for v in P if v.startswith("img_keep_") and "noimg_v4h" in P]
    rows, blocks = [], []
    for leads in ("1-72", "1-24"):
        lo, hi = map(int, leads.split("-"))
        sl = slice(lo - 1, hi)
        tab = block_table(Y[:, sl], {k: x[:, sl] for k, x in P.items()}, t0)
        if leads == "1-72":
            blocks.append(tab)
        for cand, ref in pairs:
            r = paired(tab, cand, ref, n_boot=a.n_boot)
            rows.append({"compared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "split": a.split,
                         "block_days": 90, "leads": leads, **r, "verdict": verdict(r),
                         "note": notes.get(cand, "")})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "x7_summary.csv", index=False)
    pd.concat(blocks).to_csv(out_dir / "x7_blocks.csv", index=False)
    if not a.limit:
        f = RESULTS / "comparisons.csv"
        cc = df.drop(columns=["note"]).assign(cand=lambda d: "x7:" + d.cand, ref=lambda d: "x7:" + d.ref)
        cc.to_csv(f, mode="a", header=not f.exists(), index=False)
    pd.set_option("display.width", 220)
    show = df.assign(mean=100 * df.mean_rel, lo=100 * df.ci_lo, hi=100 * df.ci_hi,
                     worse=((1 - df.frac_blocks_better) * df.n_blocks).round().astype(int))
    print(f"\nX7 on {a.split} ({len(sel)} issue times): change of TIMSE_90d vs the reference (+ = worse)")
    print(show[["leads", "cand", "ref", "TIMSE_cand", "TIMSE_ref", "mean", "lo", "hi", "worse", "n_blocks",
                "verdict"]].round(2).to_string(index=False))
    print(f"\n-> {out_dir}  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
