#!/usr/bin/env python3
"""Exp X2 / km - validation pairs: exact Inceoglu et al. 2022 preprocessing vs what we can do live.

For one year (Slurm array task), every 14 days at 11:40 UT (the synoptic target time):
  exact   level-1 4096^2 193 + 211 from JSOC (aia.lev1_euv_12s) -> aiapy.psf.deconvolve (aiapy PSF,
          25 iterations) -> aiapy.calibrate.register (level 1.5, 0.6"/px, centred) -> resample to
          1024^2 with a spline (as in the paper) -> our prep (DN/s, Verbeeck limb, / disk median) -> km
  approx  the 1024^2 synoptic 193 + 211 we already have -> Richardson-Lucy with the aiapy PSF binned
          4x4 (src/swp/aia/psf.py, our approximation, the only option live) -> same prep -> km
  current the synoptic images without deconvolution -> km   (what the first extraction used)
Exposure and degradation are per-image scalars and the km contrast window is taken per image in log
space, so they do not change the km mask (not applied here).

Outputs ($SWP_DATA/km_pairs/<YYYY>/):
  <YYYYMMDD>.npz   deconvolved 1024^2 images (exact_193, exact_211, approx_193, approx_211, float32) and
                   the three km masks -> also the training pairs for a learned translation, if needed
  metrics_<YYYY>.csv  per date: km area fraction (exact / approx / current), IoU exact-approx and
                   exact-current, seconds per stage
  $SWP_RESULTS/km_pairs_qc/<YYYYMMDD>.png  first two dates of each year: 193 exact vs synoptic + masks
The 4096^2 downloads are deleted after processing.

    sbatch slurm/aia/03_km_pairs.sbatch            # array 2011-2025
    python scripts/aia/km_pairs.py --year 2016 --email you@mit.edu --limit 2
"""
import os
import argparse
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "aia"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from swp.aia import extractors as E  # noqa: E402
from swp.aia.image import R_MAX, geometry, prep_euv, read_fits  # noqa: E402
from swp.aia.psf import load_psf, richardson_lucy  # noqa: E402
from swp.paths import DATA, RESULTS  # noqa: E402

WAVES = (193, 211)
REC = re.compile(r"\[(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z\]\[(\d+)\]")


def clean_header(hdr):
    """Copy of a FITS header without cards astropy cannot parse (seen in AIA files, e.g. OSCNMEAN)."""
    from astropy.io import fits
    out = fits.Header()
    for c in hdr.cards:
        if c.keyword in ("", "COMMENT", "HISTORY"):
            continue
        try:
            out[c.keyword] = c.value
        except Exception:  # noqa: BLE001
            pass
    return out


def load_map(path):
    import sunpy.map
    from astropy.io import fits
    with fits.open(path) as h:
        hdu = next(x for x in h if getattr(x, "data", None) is not None and np.ndim(x.data) == 2)
        return sunpy.map.Map(np.asarray(hdu.data, dtype=np.float32), clean_header(hdu.header))


def export_year(client, year, dest, limit=0):
    """One JSOC export per channel, every 14 days at 11:40 UT. Returns {(YYYYMMDD, wave): path}."""
    out = {}
    for w in WAVES:
        q = f"aia.lev1_euv_12s[{year}.01.01_11:40:00/365d@14d][{w}]{{image}}"
        print("export", q, flush=True)
        t = time.time()
        r = client.export(q, method="url", protocol="fits")
        r.wait(sleep=10, timeout=7200)
        if not r.has_succeeded():
            raise RuntimeError(f"export failed: status {r.status}")
        urls = r.urls
        if limit:
            keep = [i for i, rec in zip(urls.index, urls.record) if REC.search(str(rec))][:limit]
            urls = urls.loc[keep]
        files = r.download(str(dest), index=urls.index)
        print(f"  ready + downloaded in {time.time() - t:.0f} s, {len(files)} files", flush=True)
        for rec, p in zip(files.record, files.download):
            m = REC.search(str(rec))
            if m and p and Path(p).exists():
                out[(m.group(1) + m.group(2) + m.group(3), int(m.group(7)))] = Path(p)
    return out


def exact_1024(path, psf):
    """level 1 4096^2 -> deconvolved, registered, 1024^2 spline resample. Returns (data, header, secs)."""
    import astropy.units as u
    from aiapy.calibrate import register
    from aiapy.psf import deconvolve
    t0 = time.time()
    m = load_map(path)
    md = deconvolve(m, psf=psf)
    t1 = time.time()
    m15 = register(md)
    m1k = m15.resample(u.Quantity([1024, 1024], u.pix), method="spline")
    hdr = clean_header(m1k.fits_header)
    return np.asarray(m1k.data, np.float32), hdr, (t1 - t0, time.time() - t1)


def km_mask(d193, h193, d211, h211):
    I193, geo, _ = prep_euv(d193, h193)
    I211, _, _ = prep_euv(d211, h211, geo)
    return E.kmeans_2cc(I193, I211, geo), geo


def frac(m, geo):
    r, lat, lon, mu, rpix = geo
    w = np.where(np.isfinite(r) & (r < R_MAX), 1.0 / np.maximum(np.nan_to_num(mu, nan=1), 0.2), 0.0)
    return 100 * float((w * m).sum() / (2 * np.pi * rpix * rpix))


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def qc_png(out, day, ex193, sy193, masks, geo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
    on = np.isfinite(geo[0])
    for a, img, title in ((ax[0], ex193, "exact: level 1 deconvolved -> 1024"), (ax[1], sy193, "synoptic 1024")):
        v = np.where(on, np.log10(np.clip(img, 1, None)), np.nan)
        a.imshow(v, origin="lower", cmap="gray", vmin=np.nanpercentile(v, 1), vmax=np.nanpercentile(v, 99.5))
        for (name, m), c in zip(masks.items(), ("cyan", "magenta", "yellow")):
            a.contour(m.astype(float), levels=[0.5], colors=c, linewidths=0.6)
        a.set_title(title, fontsize=9)
        a.axis("off")
    hs = [plt.Line2D([], [], color=c, label=f"km {n} {frac(m, geo):.1f}%")
          for (n, m), c in zip(masks.items(), ("cyan", "magenta", "yellow"))]
    ax[0].legend(handles=hs, loc="lower left", fontsize=8)
    fig.suptitle(f"{day} 11:40 UT  193 A", fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    import drms
    from extract_features import targets_for_year
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--email", default=os.environ.get("JSOC_EMAIL"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N dates (test)")
    ap.add_argument("--psf", type=Path, default=DATA / "aia_psf")
    ap.add_argument("--out", type=Path, default=DATA / "km_pairs")
    a = ap.parse_args()
    if not a.email:
        ap.error("--email (or JSOC_EMAIL) is required: an address registered at JSOC")
    out = a.out / str(a.year)
    out.mkdir(parents=True, exist_ok=True)
    syn = {t[:10].replace("-", ""): p for t, p in targets_for_year(DATA / "aia_synoptic", a.year, hmi_fill=False).items()
           if t.endswith("T11:40")}
    psf4k = {w: load_psf(w, str(a.psf), 4096) for w in WAVES}
    psf1k = {w: load_psf(w, str(a.psf), 1024) for w in WAVES}
    tmp = out / "_lev1"
    tmp.mkdir(exist_ok=True)
    files = export_year(drms.Client(email=a.email), a.year, tmp, a.limit)
    days = sorted({d for d, _ in files})
    rows = []
    for k, day in enumerate(days):
        row = {"date": day}
        try:
            if not all((day, w) in files for w in WAVES):
                raise RuntimeError("missing a level-1 channel")
            if day not in syn:
                raise RuntimeError("no synoptic target at 11:40")
            ex, ap_, cur = {}, {}, {}
            for w in WAVES:
                d, h, (t_dec, t_reg) = exact_1024(files[(day, w)], psf4k[w])
                ex[w] = (d, h)
                row[f"s_deconv4k_{w}"], row[f"s_register_{w}"] = t_dec, t_reg
                ds, hs = read_fits(syn[day][w])
                t = time.time()
                ap_[w] = (richardson_lucy(ds, psf1k[w]), hs)
                row[f"s_deconv1k_{w}"] = time.time() - t
                cur[w] = (ds, hs)
            m_ex, g_ex = km_mask(*ex[193], *ex[211])
            m_ap, g_sy = km_mask(*ap_[193], *ap_[211])
            m_cu, _ = km_mask(*cur[193], *cur[211])
            row.update(km_exact=frac(m_ex, g_ex), km_approx=frac(m_ap, g_sy), km_current=frac(m_cu, g_sy),
                       iou_exact_approx=iou(m_ex, m_ap), iou_exact_current=iou(m_ex, m_cu),
                       rsun_px_exact=g_ex[4], rsun_px_synoptic=g_sy[4])
            np.savez_compressed(out / f"{day}.npz", exact_193=ex[193][0], exact_211=ex[211][0],
                                approx_193=ap_[193][0], approx_211=ap_[211][0],
                                km_exact=m_ex, km_approx=m_ap, km_current=m_cu)
            if k < 2:
                qc_png(RESULTS / "km_pairs_qc" / f"{day}.png", day, ex[193][0], cur[193][0],
                       {"exact": m_ex, "approx": m_ap, "current": m_cu}, g_sy)
            row["error"] = ""
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in row.items()}, flush=True)
        rows.append(row)
        for w in WAVES:                                   # free disk as we go
            p = files.get((day, w))
            if p and p.exists():
                p.unlink()
    pd.DataFrame(rows).to_csv(out / f"metrics_{a.year}.csv", index=False)
    shutil.rmtree(tmp, ignore_errors=True)
    ok = pd.DataFrame(rows)
    ok = ok[ok.error == ""] if len(ok) else ok
    if len(ok):
        print(ok[["km_exact", "km_approx", "km_current", "iou_exact_approx", "iou_exact_current"]].describe()
              .round(3).to_string())


if __name__ == "__main__":
    main()
