#!/usr/bin/env python3
"""Exp X2 - diagnostics of the ca and chm extractors on a sample of full targets (193+211+171+HMI).

    srun -p mit_quicktest -c 8 --mem=16G -t 00:15:00 python scripts/aia/diagnose_masks.py --per-year 12

For every sampled target it reports (fractions of the visible hemisphere, %):
  th                 fixed-threshold mask (reference)
  ca_nomag, ca       CATCH-like mask without / with the flux-imbalance check  -> effect of HMI on ca
  chm_<pair>_fb      1 if the valley fit of that channel pair fell back to median - 4 MAD
  chm_<pair>         pixels below that pair's segmentation line alone
  ca_flip            ca with the HMI map turned by 180 deg (null test: the magnetic information is useless
                     if this equals ca)
  corr_171_B(_flip)  Spearman correlation of log I171 with |B_r| on the disk (alignment check: active
                     regions are bright in 171 and strongly magnetised)
  ca_drop_share(_flip)  % of the ca_nomag area in regions with flux imbalance < 10 %
  chm_and            below all three lines; chm_clean after area >= 1000 arcsec^2; chm after the
                     unipolarity check (the extractor output)
Output: per-year means on stdout and every row in $SWP_RESULTS/ch_qc/diagnose_masks.csv.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "aia"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from swp.aia import extractors as E  # noqa: E402
from swp.aia.image import R_MAX, mag_on_grid, prep_euv, read_fits  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402

PAIRS = (("171", "193"), ("171", "211"), ("193", "211"))
FIRST = [None]                                   # target whose FITS headers are printed


def frac(m, geo):
    r, lat, lon, mu, rpix = geo
    w = np.where(np.isfinite(r) & (r < R_MAX), 1.0 / np.maximum(np.nan_to_num(mu, nan=1), 0.2), 0.0)
    return 100 * float((w * m).sum() / (2 * np.pi * rpix * rpix))


def diagnose(item):
    t, p = item
    try:
        d, h = read_fits(p[193]); I193, geo, _ = prep_euv(d, h)
        d, h2 = read_fits(p[211]); I211, _, _ = prep_euv(d, h2, geo)
        d, h3 = read_fits(p[171]); I171, _, _ = prep_euv(d, h3, geo)
        dm, hm = read_fits(p["hmi"]); br = E.br_on_aia(mag_on_grid(dm, hm), geo)
        hf = hm.copy(); hf["CROTA2"] = float(hm.get("CROTA2", 0.0)) + 180.0          # null test: HMI turned 180 deg
        brf = E.br_on_aia(mag_on_grid(dm, hf), geo)
        out = {"target_utc": t, "th": frac(E.threshold(I193, geo), geo)}
        ca0 = E.catch_like(I193, geo, None)[0]
        out["ca_nomag"] = frac(ca0, geo)
        out["ca"] = frac(E.catch_like(I193, geo, br)[0], geo)
        out["ca_flip"] = frac(E.catch_like(I193, geo, brf)[0], geo)
        # alignment: active regions are bright in 171 and have strong |B|; a wrong HMI geometry kills this
        ok = E._inner(I171, geo) & np.isfinite(br) & np.isfinite(brf)
        li = np.log10(np.clip(I171[ok], 1e-3, None))
        out["corr_171_B"] = float(pd.Series(li).corr(pd.Series(np.abs(br[ok])), method="spearman"))
        out["corr_171_B_flip"] = float(pd.Series(li).corr(pd.Series(np.abs(brf[ok])), method="spearman"))
        # imbalance of each ca region (without the magnetic check): share of the CH area that would be dropped
        from scipy import ndimage
        lab, n = ndimage.label(ca0)
        for key, b in (("", br), ("_flip", brf)):
            drop = tot = 0.0
            for k in range(1, n + 1):
                reg = lab == k
                v = b[reg]; v = v[np.isfinite(v)]
                if not v.size:
                    continue
                tot += reg.sum()
                if abs(v.sum()) / max(np.abs(v).sum(), 1e-9) < 0.10:
                    drop += reg.sum()
            out[f"ca_drop_share{key}"] = 100 * drop / tot if tot else np.nan
        if t == FIRST[0]:
            out["hmi_hdr"] = " ".join(f"{k}={hm.get(k)}" for k in ("CROTA2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2",
                                                                   "CDELT1", "RSUN_OBS", "R_SUN", "CRLT_OBS", "NAXIS1"))
            out["aia_hdr"] = " ".join(f"{k}={h3.get(k)}" for k in ("CROTA2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2",
                                                                   "CDELT1", "RSUN_OBS", "R_SUN", "CRLT_OBS", "NAXIS1"))
        inner = E._inner(I193, geo) & np.isfinite(I171) & np.isfinite(I211)
        L = {k: np.log10(np.clip(v, 1e-3, None)) for k, v in (("171", I171), ("193", I193), ("211", I211))}
        m = inner.copy()
        for a, b in PAIRS:
            la, lb = L[a][inner], L[b][inner]
            alpha, beta = E._valley_line(la, lb)
            cand = np.zeros_like(inner)
            cand[inner] = (la + lb) / 2 < alpha + beta * (la - lb)
            out[f"chm_{a}_{b}_fb"] = float(beta == 0.0)
            out[f"chm_{a}_{b}"] = frac(cand, geo)
            m &= cand
        out["chm_and"] = frac(m, geo)
        out["chm_clean"] = frac(E.clean(m, min_px=int(np.ceil(1000 / 2.4 ** 2)), close_r=1), geo)
        out["chm"] = frac(E.chimera_like(I171, I193, I211, geo, br, float(h.get("CDELT1", 2.4))), geo)
        out["error"] = ""
        return out
    except Exception as e:  # noqa: BLE001
        return {"target_utc": t, "error": f"{type(e).__name__}: {e}"[:200]}


def main():
    from extract_features import targets_for_year
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2011,2014,2016,2018,2019,2020,2022,2024,2025")
    ap.add_argument("--per-year", type=int, default=12)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--out", type=Path, default=RESULTS / "ch_qc" / "diagnose_masks.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    items = []
    for y in [int(v) for v in a.years.split(",")]:
        tg = {t: p for t, p in targets_for_year(DATA / "aia_synoptic", y).items() if 171 in p and "hmi" in p}
        ts = sorted(tg)
        for t in rng.choice(ts, min(a.per_year, len(ts)), replace=False):
            items.append((t, tg[t]))
    FIRST[0] = items[0][0] if items else None
    with Pool(a.workers) as pool:
        rows = pool.map(diagnose, items)
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    ok = df[df.error == ""].copy()
    print(f"{len(ok)} targets ok, {int((df.error != '').sum())} errors -> {a.out}")
    if (df.error != "").any():
        print(df.loc[df.error != "", ["target_utc", "error"]].head().to_string(index=False))
    for c in ("hmi_hdr", "aia_hdr"):
        if c in ok:
            print(c, ":", ok[c].dropna().iloc[0] if ok[c].notna().any() else "-")
    ok["year"] = ok.target_utc.str[:4]
    cols = [c for c in ok.columns if c not in ("target_utc", "error", "year", "hmi_hdr", "aia_hdr")]
    pd.set_option("display.width", 250)
    g = ok.groupby("year")[cols].mean().round(2)
    print(g.T.to_string())


if __name__ == "__main__":
    main()
