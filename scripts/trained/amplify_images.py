#!/usr/bin/env python3
"""Exp X3e (1): does the image signal gain from being amplified? ("make the whisper a shout", 24 Oct)

Ridge is linear, so its forecast splits exactly into the in-situ part and the image part:
    P = base + Z_insitu @ c_insitu + Z_img @ c_img + b
The attribution showed the image part points the right way but is small (+30 km/s on fast wind
where ~190 are missing). Here the image part is scaled by k:
    P_k = P + (k - 1) * Z_img @ c_img
with one k per lead band chosen by TIMSE_90d on validation, then judged on the test blocks (paired,
F1) against k = 1. k > 1 that also wins on test means the Ridge was timid (regularisation); k ~ 1 means
the limit is information / arrival timing, and amplifying only adds false alarms.

The scaled forecast is written as model "ridge_amp" (one shard, every split) so compare_runs.py and
blend_runs.py can use it, e.g. --b configs/trained_x3d_vote_cmt.yaml:ridge_amp. The holdout is never
scored here.

    python scripts/trained/amplify_images.py --config configs/trained_x3d_vote_cmt.yaml
"""
import argparse
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from _common import D, load_cfg, run_dir, sub

from swp.eval.paired import block_table, paired, verdict
from swp.features.aia import GLOBAL
from swp.paths import RESULTS


def image_mask(names, cfg):
    exs = cfg.get("aia", {}).get("extractors", [])
    return np.array([any(n.startswith(f"{e}_") for e in exs) or any(n.startswith(f"{g}_lag") for g in GLOBAL)
                     or n == "aia_available" for n in names])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--kmax", type=float, default=4.0)
    ap.add_argument("--kstep", type=float, default=0.25)
    ap.add_argument("--bands", default="1-24,25-48,49-72")
    ap.add_argument("--block-days", type=int, default=90)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()

    cfg = load_cfg(a.config)
    ds, meta = D.load(run_dir(cfg) / "dataset")
    names = list(meta["feature_names"])
    img = image_mask(names, cfg)
    assert img.any(), "no image features in this run"
    m = joblib.load(run_dir(cfg) / "models" / "ridge" / "model.joblib")
    X = np.asarray(ds["X_tab"], np.float64)
    base = np.asarray(ds["base"], np.float64)
    Y = np.asarray(ds["Y"], np.float64)
    H = Y.shape[1]
    t0 = pd.to_datetime(np.asarray(ds["t0"]), utc=True)
    split = np.asarray(ds["split"])
    Z = m.pre.transform(X)
    P = base[:, None] + Z @ m.coef_.T + m.intercept_[None, :]
    C = Z[:, img] @ m.coef_[:, img].T                                  # image part (km/s), exact
    hours = cfg.get("evaluate", {}).get("issue_hours_utc", [0, 6, 12, 18])
    cad = np.isin(t0.hour, hours)
    val, test = cad & (split == D.SPLIT_CODES["val"]), cad & (split == D.SPLIT_CODES["test"])
    ks = np.round(np.arange(0.0, a.kmax + 1e-9, a.kstep), 4)

    name = cfg["run_name"]
    print(f"{name}: {img.sum()} image features; image part on test: mean |C| = {np.nanmean(np.abs(C[test])):.1f} km/s")
    K = np.ones(H)
    bands = [tuple(map(int, s.split("-"))) for s in a.bands.split(",")]
    for lo, hi in bands:
        sl = slice(lo - 1, hi)
        cand = {f"k={k:.2f}": P[:, sl] + (k - 1) * C[:, sl] for k in ks}
        s = block_table(Y[:, sl], cand, t0, rows=val, block_days=a.block_days).groupby("model").TIMSE.mean()
        kbest = float(s.idxmin().split("=")[1])
        K[sl] = kbest
        curve = "  ".join(f"{k:.2f}:{s[f'k={k:.2f}']:.0f}" for k in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0) if f"k={k:.2f}" in s)
        print(f"  leads {lo:2d}-{hi:2d}: best k on validation = {kbest:.2f}   (val TIMSE_90d by k: {curve})")
    Pk = P + (K[None, :] - 1) * C

    rows = []
    for leads, sl in (("1-72", slice(0, H)), ("36-72", slice(35, H))):
        tab = block_table(Y[:, sl], {f"{name}:ridge_amp": Pk[:, sl], f"{name}:ridge": P[:, sl]}, t0, rows=test,
                          block_days=a.block_days)
        res = paired(tab, f"{name}:ridge_amp", f"{name}:ridge", n_boot=a.n_boot)
        rows.append({"compared_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "split": "test",
                     "block_days": a.block_days, "leads": leads, **res, "verdict": verdict(res),
                     "k": " ".join(f"{lo}-{hi}:{K[lo - 1]:.2f}" for lo, hi in bands)})
    df = pd.DataFrame(rows)
    cols = ["leads", "cand", "ref", "n_blocks", "TIMSE_cand", "TIMSE_ref", "mean_rel", "ci_lo", "ci_hi",
            "frac_blocks_better", "sign_test_p", "verdict"]
    pd.set_option("display.width", 250)
    print("\ntest, amplified vs original Ridge (paired, 90-day blocks):")
    print(df[cols].round(4).to_string(index=False))
    f = RESULTS / "comparisons.csv"
    df.to_csv(f, mode="a", header=not f.exists(), index=False)

    # bias on fast wind before / after, test, all leads
    ok = test[:, None] & np.isfinite(Y)
    for lo_v, hi_v in ((0, 450), (550, 700), (700, 3000)):
        s = ok & (Y >= lo_v) & (Y < hi_v)
        print(f"  V_obs {lo_v}-{hi_v}: bias {np.mean((P - Y)[s]):+6.1f} -> {np.mean((Pk - Y)[s]):+6.1f} km/s, "
              f"RMSE {np.sqrt(np.mean(((P - Y)[s]) ** 2)):5.1f} -> {np.sqrt(np.mean(((Pk - Y)[s]) ** 2)):5.1f}")

    out = sub(cfg, "predictions", "ridge_amp") / "shard_000.parquet"
    pd.DataFrame({"t0": t0, "split": split, **{f"p{k}": Pk[:, k - 1].astype(np.float32) for k in range(1, H + 1)}}
                 ).to_parquet(out, index=False)
    print("wrote", out, "(model name ridge_amp, every split)")


if __name__ == "__main__":
    main()
