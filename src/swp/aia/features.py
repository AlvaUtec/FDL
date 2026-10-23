"""Per-target-time features from all CH extractors (Exp X2). Shared by training and the live container.

process_target({193: path, 211: path, 171: path or None, "hmi": path or None}) -> dict of features:
  <ex>_frac            CH area / visible hemisphere (projection-corrected, r < 0.95)
  <ex>_frac_low        same, |lat| < 30 deg
  <ex>_frac_cm15       |lat| < 30 and |CM longitude| < 15 deg
  <ex>_lon<L>          |lat| < 30, CM longitude in [L, L+10), L = -60 ... +50 (east < 0)
  <ex>_lat_cm30        area-weighted mean latitude of the CH within |lon| < 30
  <ex>_nreg, <ex>_largest   number of regions, area of the largest one
  <ex>_dark            mean log10 intensity (193) inside the CH
  <ex>_br_mean, <ex>_br_abs, <ex>_imbalance   with a magnetogram: signed / unsigned mean B_r, |sum|/sum|.|
  ca_unc               CATCH-like boundary uncertainty (relative area spread)
  vote_unc             disagreement of kmunet / ca / chm at the boundary (extractors.vote_unc); vote and
                       vote_unc only when all three exist (171 at 11:40 / 23:40), NaN otherwise
plus global: logI193_mean, bright_cm30 (active-region proxy), logmed<ch> = log10 of the
degradation-corrected on-disk median in DN/s (solar-activity level; NaN without correction table), quality,
hmi_dt_h = age of the magnetogram used (h; the 05:40/17:40 targets use the 23:40/11:40 one, rotated
differentially to the EUV time, so ca is computed the same way at every issue time).
Extractors: th, kmunet (needs the U-Net weights, unet.model_path), ca, chm (needs 171), vote (see
extractors.py). Missing inputs -> NaN features.
"""
import numpy as np
from scipy import ndimage

from . import extractors as E
from . import unet as U
from .image import R_MAX, geometry, mag_on_grid, prep_euv, read_fits

LON_EDGES = np.arange(-60, 61, 10)
LAT_BAND = 30.0


def dns(data, hdr, geo):
    """DN/s on the disk (NaN elsewhere): the synoptic files are DN, not exposure-normalised."""
    exp = float(hdr.get("EXPTIME", 1.0)) or 1.0
    return np.where(np.isfinite(data) & np.isfinite(geo[0]), data / exp, np.nan).astype(np.float32)


def obs_time(hdr):
    """Observation time of an AIA ('2016-03-01T11:40:05.84Z') or HMI ('2016.03.01_11:36:00_TAI') header;
    the 37 s TAI-UTC offset is irrelevant here. None if missing."""
    import re

    import pandas as pd
    s = str(hdr.get("T_OBS") or hdr.get("DATE-OBS") or "").strip()
    m = re.match(r"(\d{4})[.-](\d{2})[.-](\d{2})[T_ ](\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)", s)
    if not m:
        return None
    y, mo, d, hh, mi, ss = m.groups()
    return pd.Timestamp(f"{y}-{mo}-{d}T{hh}:{mi}:00") + pd.Timedelta(seconds=float(ss))   # ss may be 60


def mask_features(m, I193, geo, br=None):
    r, lat, lon, mu, rpix = geo
    if m is None:
        return {}
    w = np.where(np.isfinite(r) & (r < R_MAX), 1.0 / np.maximum(np.nan_to_num(mu, nan=1), 0.2), 0.0)
    hemi = 2 * np.pi * rpix * rpix
    low = np.abs(np.nan_to_num(lat, nan=99)) < LAT_BAND
    lonz = np.nan_to_num(lon, nan=999)
    f = {"frac": (w * m).sum() / hemi, "frac_low": (w * (m & low)).sum() / hemi,
         "frac_cm15": (w * (m & low & (np.abs(lonz) < 15))).sum() / hemi}
    for a, b in zip(LON_EDGES[:-1], LON_EDGES[1:]):
        f[f"lon{a:+d}"] = (w * (m & low & (lonz >= a) & (lonz < b))).sum() / hemi
    cm = m & (np.abs(lonz) < 30)
    wt = (w * cm).sum()
    f["lat_cm30"] = (w * cm * np.nan_to_num(lat)).sum() / wt if wt > 0 else np.nan
    lab, n = ndimage.label(m)
    f["nreg"] = float(n)
    f["largest"] = (np.bincount(lab.ravel(), weights=w.ravel())[1:].max() / hemi) if n else 0.0
    f["dark"] = float(np.nanmean(np.log10(np.clip(I193[m], 1e-3, None)))) if m.any() else np.nan
    if br is not None:
        b = br[m]
        b = b[np.isfinite(b)]
        f["br_mean"] = float(b.mean()) if b.size else np.nan
        f["br_abs"] = float(np.abs(b).mean()) if b.size else np.nan
        f["imbalance"] = float(abs(b.sum()) / max(np.abs(b).sum(), 1e-9)) if b.size else np.nan
    return {k: float(v) for k, v in f.items()}


def process_target(paths, with_masks=False, degr_table=None):
    """paths: {193: file, 211: file, 171: file|None, 'hmi': file|None}. 193 and 211 are required.
    degr_table: path of the AIA correction table (degradation.py) for the absolute-brightness features."""
    d193, h193 = read_fits(paths[193])
    I193, geo, med193 = prep_euv(d193, h193, degr_table=degr_table)
    out = {"t_obs": str(h193.get("T_OBS") or ""), "quality": float(h193.get("QUALITY", 0) or 0),
           "logmed193": float(np.log10(med193)) if med193 > 0 else np.nan}
    d211, h211 = read_fits(paths[211])
    if d211.shape != d193.shape:
        raise ValueError("193/211 shapes differ")
    I211, _, med211 = prep_euv(d211, h211, geo, degr_table=degr_table)
    out["logmed211"] = float(np.log10(med211)) if med211 > 0 else np.nan
    out["quality"] = max(out["quality"], float(h211.get("QUALITY", 0) or 0))
    I171 = None
    if paths.get(171):
        d171, h171 = read_fits(paths[171])
        if d171.shape == d193.shape:
            dns171 = dns(d171, h171, geo)
            I171, _, med171 = prep_euv(d171, h171, geo, degr_table=degr_table)
            out["logmed171"] = float(np.log10(med171)) if med171 > 0 else np.nan
    br = None
    out["hmi_dt_h"] = np.nan
    if paths.get("hmi"):                       # same target time or the latest earlier one (<= 7 h)
        dm, hm = read_fits(paths["hmi"])
        ta, tm = obs_time(h193), obs_time(hm)
        dt = (ta - tm).total_seconds() / 86400 if ta is not None and tm is not None else 0.0
        out["hmi_dt_h"] = 24 * dt
        br = E.br_on_aia(mag_on_grid(dm, hm), geo, dt)
    inner = np.isfinite(I193) & (geo[0] < R_MAX)
    out["logI193_mean"] = float(np.nanmean(np.log10(np.clip(I193[inner], 1e-3, None))))
    lonz = np.nan_to_num(geo[2], nan=999)
    w = np.where(inner, 1.0 / np.maximum(np.nan_to_num(geo[3], nan=1), 0.2), 0.0)
    out["bright_cm30"] = float((w * ((I193 > 2.5) & inner & (np.abs(lonz) < 30))).sum() / (2 * np.pi * geo[4] ** 2))
    masks = {"th": E.threshold(I193, geo), "kmunet": U.kmunet_mask(I193, I211, h193, inner)}
    masks["ca"], out["ca_unc"] = E.catch_like(I193, geo, br)
    masks["chm"] = (E.chimera_like(dns171, dns(d193, h193, geo), dns(d211, h211, geo), geo, br,
                                   float(h193.get("CDELT1", 2.4))) if I171 is not None else None)
    trio = [masks["kmunet"], masks["ca"], masks["chm"]]
    full = all(m is not None for m in trio)            # same definition at every hour: needs all three
    masks["vote"] = E.vote(trio) if full else None
    out["vote_unc"] = E.vote_unc(trio) if full else np.nan
    for ex, m in masks.items():
        for k, v in mask_features(m, I193, geo, br).items():
            out[f"{ex}_{k}"] = v
    out["has171"] = float(I171 is not None)
    out["hashmi"] = float(br is not None)
    if with_masks:
        return out, masks, (I193, geo)
    return out
