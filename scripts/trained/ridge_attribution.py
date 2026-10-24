#!/usr/bin/env python3
"""Attribution of a Ridge run with image features (Exp X3, part 1 of the attribution item, 24 Oct).

Ridge is linear, so the forecast splits exactly into per-feature contributions (standardised feature x
coefficient, per lead). This script reports, for the image features (coronal-hole extractors and the
global AIA features) versus the in-situ ones:
  1. coefficient map lead x central-meridian offset for the cm_timeline features (<ex>_cmt<k>d), and the
     implied transit time (lead - offset) where each lead's weight peaks: physics says 2-5 days;
  2. mean contribution of the image features (km/s) on the test split by observed speed and lead band:
     do the images push the forecast up when fast wind arrives, or mostly down in slow wind?
  3. the same on fast-wind arrivals (observed V >= 550 km/s while V at t0 < 450 km/s).

    python scripts/trained/ridge_attribution.py --config configs/trained_x3d_kmunet_cmt.yaml
Output: <run>/attribution/ (coef_cmt_<ex>.csv/.png per extractor with a timeline, contrib_by_speed.csv)
and a summary on stdout. Contributions are relative to the training mean of each feature (standardised
inputs): positive = the images push the forecast above what the in-situ part alone would say.
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from _common import D, load_cfg, run_dir, sub

from swp.features.aia import GLOBAL

SPEED_BINS = [0, 350, 400, 450, 500, 550, 600, 700, 2000]
BANDS = [(1, 24), (25, 48), (49, 72)]


def coef_map(m, cmt, ex, cfg, out):
    """Coefficients of <ex>_cmt<k>d (standardised units) as a lead x offset map, its peak per lead and
    the implied transit time; csv + png in out."""
    offs = np.array([float(n.split("_cmt")[1][:-1]) for _, n in cmt])
    order = np.argsort(offs)
    offs = offs[order]
    C = m.coef_[:, [cmt[k][0] for k in order]]                       # (H, n_offsets)
    cdf = pd.DataFrame(C, columns=[cmt[k][1] for k in order], index=pd.RangeIndex(1, C.shape[0] + 1, name="lead_h"))
    cdf.to_csv(out / f"coef_cmt_{ex}.csv")
    print(f"\n1. {ex}: where each lead's central-meridian weight peaks (implied transit = lead - offset):")
    for h in (12, 24, 36, 48, 60, 72):
        if h > C.shape[0]:
            continue
        r = C[h - 1]
        print(f"   lead {h:2d} h: peak at offset {offs[np.argmax(r)]:+.1f} d -> transit {h / 24 - offs[np.argmax(r)]:4.1f} d   "
              f"(coef {r.max():+.2f}; most negative {r.min():+.2f} at {offs[np.argmin(r)]:+.1f} d)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        step = float(np.median(np.diff(offs))) if len(offs) > 1 else 0.5
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
        v = float(np.abs(C).max()) or 1.0
        im = ax.imshow(C, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
                       extent=[offs[0] - step / 2, offs[-1] + step / 2, 0.5, C.shape[0] + 0.5])
        hh = np.arange(1, C.shape[0] + 1)
        for tr in (2, 3, 4, 5):
            ax.plot(hh / 24 - tr, hh, "k--", lw=0.6)
            ax.text(hh[-1] / 24 - tr, hh[-1] + 1, f"{tr} d", fontsize=7, ha="center")
        ax.set_xlim(offs[0] - step / 2, offs[-1] + step / 2)
        ax.set_xlabel("central-meridian passage relative to t0 (days)")
        ax.set_ylabel("lead (h)")
        ax.set_title(f"{cfg['run_name']} / {ex}: Ridge coefficient of the CH area (standardised); dashed = transit",
                     fontsize=9)
        fig.colorbar(im, ax=ax)
        fig.savefig(out / f"coef_cmt_{ex}.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    ds, meta = D.load(run_dir(cfg) / "dataset")
    names = list(meta["feature_names"])
    m = joblib.load(run_dir(cfg) / "models" / "ridge" / "model.joblib")
    exs = cfg.get("aia", {}).get("extractors", [])
    img = np.array([any(n.startswith(f"{e}_") for e in exs) or any(n.startswith(f"{g}_lag") for g in GLOBAL)
                    or n == "aia_available" for n in names])
    out = sub(cfg, "attribution")
    print(f"{cfg['run_name']}: {img.sum()} image features of {len(names)}")

    # 1. coefficient map over the central-meridian offsets, one per extractor
    for ex in exs:
        cmt = [(i, n) for i, n in enumerate(names) if n.startswith(f"{ex}_cmt")]
        if cmt:
            coef_map(m, cmt, ex, cfg, out)

    # 2-3. contribution of the image features on the chosen split
    hours = cfg.get("evaluate", {}).get("issue_hours_utc", [0, 6, 12, 18])   # Benchlab cadence, as evaluate.py
    t0h = pd.to_datetime(np.asarray(ds["t0"]), utc=True).hour
    rows = np.flatnonzero((np.asarray(ds["split"]) == D.SPLIT_CODES[a.split]) & np.isin(t0h, hours))
    X = np.asarray(ds["X_tab"][rows], np.float64)
    Y = np.asarray(ds["Y"][rows], np.float64)
    base = np.asarray(ds["base"][rows], np.float64)
    Z = m.pre.transform(X)
    contrib = Z[:, img] @ m.coef_[:, img].T                       # (N, H) km/s from the image features
    res = []
    for lo, hi in BANDS:
        sl = slice(lo - 1, hi)
        y, c = Y[:, sl].ravel(), contrib[:, sl].ravel()
        arr = ((Y[:, sl] >= 550) & (base[:, None] < 450)).ravel()
        ok = np.isfinite(y)
        for b0, b1 in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
            s = ok & (y >= b0) & (y < b1)
            res.append({"leads": f"{lo}-{hi}", "V_obs": f"{b0}-{b1}", "n": int(s.sum()),
                        "image_contrib_mean": float(c[s].mean()) if s.any() else np.nan})
        s = ok & arr
        res.append({"leads": f"{lo}-{hi}", "V_obs": "arrival (V>=550, V(t0)<450)", "n": int(s.sum()),
                    "image_contrib_mean": float(c[s].mean()) if s.any() else np.nan})
    r = pd.DataFrame(res)
    r.to_csv(out / "contrib_by_speed.csv", index=False)
    print(f"\n2-3. mean contribution of the image features (km/s) on {a.split}, by observed speed:")
    print(r.pivot(index="V_obs", columns="leads", values="image_contrib_mean").round(1).to_string())
    print("->", out)


if __name__ == "__main__":
    main()
