"""Coronal-hole features as tabular inputs (Exp X3): concatenation of several extractors.

Per-target-time features come from scripts/aia/extract_features.py ($SWP_DATA/ch_features/*.parquet,
definitions in src/swp/aia/features.py). For an issue time t0 and each lag L (days) we take the latest
target time whose 193 image has T_OBS <= t0 - availability_min - L and is no older than max_age_h
(NaN otherwise). This is done separately for every extractor, for its magnetic features (HMI from the
same target time or the latest earlier one, <= 7 h) and for the global features, so a missing 171 or
HMI image only blanks the features that need it. Lags 0-6 d follow a coronal hole across the disk; 27 d is the same longitude
one rotation earlier (recurrence without L1 history). availability_min = 18: the live NRT latency is
~16 min and the training images are taken at HH:40, 20 min before each issue time.
availability_flag: true adds aia_available (1 if any image feature exists) for training from 2000 (X3a).
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = ["frac", "frac_low", "frac_cm15"] + [f"lon{a:+d}" for a in range(-60, 60, 10)] + \
       ["lat_cm30", "largest", "dark", "unc"]   # unc: ca_unc and vote_unc stay with their own extractor
MAG = ["br_mean", "imbalance"]
GLOBAL = ["logI193_mean", "bright_cm30"]          # extractor-independent, in every arm
# Absolute on-disk brightness (degradation-corrected). Off by default: the AIA response table (V10,
# also the latest VER_NUM in JSOC aia.response, checked 2026-10-19) has a flat last epoch from
# 2020-06-01 (EFFA_P1 ~ 0), so after 2020 these features mix instrument degradation with solar
# activity, exactly in the test / holdout period. Enable with aia.absolute_brightness: true.
ABSOLUTE = ["logmed193", "logmed211"]


def load_table(root, drop_bad_quality=True):
    files = sorted(Path(root).glob("ch_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no CH feature files in {root} (run scripts/aia/extract_features.py)")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return prepare_table(df, drop_bad_quality)


def prepare_table(df, drop_bad_quality=True, quality_ignore=0):
    """Rows of process_target outputs (+ target_utc, error) -> the sorted table build_features reads.
    Used for the parquet archive and, live, for the targets processed in the container (swp.live).
    quality_ignore: QUALITY bits that do not make an image bad (live: the near-real-time flag of the NRT
    images, swp.live.images.NRT_QUALITY_BITS; the final archive never has it)."""
    if "error" not in df:
        df = df.assign(error="")
    df = df[(df.error.fillna("") == "") & df.t_obs.notna() & (df.t_obs.astype(str) != "")]
    df = df.assign(t_obs=pd.to_datetime(df.t_obs, utc=True))
    if drop_bad_quality:
        q = pd.to_numeric(df.quality, errors="coerce").fillna(0).astype("int64")
        df = df[(q & ~int(quality_ignore)) == 0]
    t = df.t_obs
    t = t.dt.tz_convert(None) if t.dt.tz is not None else t
    df = df.assign(_t=t.to_numpy().astype("datetime64[ns]").astype(np.int64))
    return df.sort_values("_t").drop_duplicates("_t").reset_index(drop=True)


def groups(cols, extractors, magnetic=True, glob=True, absolute=False):
    """[(name, key column, feature columns)] present in the table."""
    out = []
    for ex in extractors:
        base = [f"{ex}_{c}" for c in BASE if f"{ex}_{c}" in cols]
        if base:
            out.append((ex, f"{ex}_frac", base))
        mag = [f"{ex}_{c}" for c in MAG if f"{ex}_{c}" in cols]
        if magnetic and mag:
            out.append((f"{ex}_mag", f"{ex}_br_mean", mag))
    if glob:
        g = [c for c in GLOBAL + (ABSOLUTE if absolute else []) if c in cols]
        out.append(("global", "logI193_mean", g))
    return out


def _targets(df, ex, key=None):
    """Rows usable for extractor ex (finite key column; vote only from targets with all three methods)."""
    key = key or f"{ex}_frac"
    g = df[np.isfinite(df[key].to_numpy(float))]
    if ex.startswith("vote") and "has171" in g:
        # vote = 2 of {kmunet, ca, chm}: only targets with all three (171 at 11:40 / 23:40). Files
        # extracted before 22 Oct 2026 also hold a 2-of-2 vote at 05:40 / 17:40: never use it, so the
        # definition does not change with the hour of the issue time (like chm, the 06 / 18 UT issues
        # take the target 6 h earlier).
        g = g[g.has171.to_numpy(float) == 1]
    return g


def cm_timeline(df, ex, t0, avail, max_age, offsets_days, omega=13.2, max_gap_h=6.0):
    """Exp X3d-A: coronal-hole area aligned by the time it crosses the central meridian (CM).

    A hole seen at heliographic longitude L (deg, east < 0) at time tau crosses the CM at
    tau - L / omega (omega = 13.2 deg/day, synodic Carrington rate); its wind reaches the Earth some
    2-5 days later (Vrsnak et al. 2007; Rotter et al. 2012). Instead of the same hole showing up in
    different longitude columns at every lag, each hole appears once, at its CM-passage time:
      offset k <= 0 (crossed already): CM-slice area (|lon| < 15 deg, |lat| < 30 deg) of the image taken
                    closest before t0 + k (within max_gap_h), the best (face-on) measurement;
      offset k > 0 (still east): area of the 10-deg longitude band where the hole is now, from the
                    latest image, L = -omega (t0 + k - tau); NaN beyond 60 deg east (~4.5 d).
    Values are area per degree of longitude (frac_cm15 / 30, lon band / 10), comparable across k.
    Each lead's Ridge then picks the offsets that match its transit time (lead - k ~ 2-5 d)."""
    day, hour = 86400 * 10**9, 3600 * 10**9
    g = _targets(df, ex)
    times = g._t.to_numpy()
    out = np.full((len(t0), len(offsets_days)), np.nan, np.float32)
    names = [f"{ex}_cmt{k:+.1f}d" for k in offsets_days]
    if not len(times):
        return out, names
    cm = g[f"{ex}_frac_cm15"].to_numpy(np.float32) / 30.0
    edges = np.arange(-60, 61, 10)
    bands = np.stack([g[f"{ex}_lon{a:+d}"].to_numpy(np.float32) / 10.0 for a in edges[:-1]], axis=1)
    cutoff = t0 - avail
    i_last = np.searchsorted(times, cutoff, side="right") - 1          # latest image usable at t0
    j_last = np.maximum(i_last, 0)
    ok_last = (i_last >= 0) & ((cutoff - times[j_last]) <= max_age)
    for c, k in enumerate(offsets_days):
        if k <= 0:
            q = np.minimum(t0 + int(round(k * day)), cutoff)
            i = np.searchsorted(times, q, side="right") - 1
            j = np.maximum(i, 0)
            ok = (i >= 0) & ((q - times[j]) <= max_gap_h * hour)
            out[:, c] = np.where(ok, cm[j], np.nan)
        else:
            dt = (t0 + int(round(k * day)) - times[j_last]) / day       # days from that image to CM passage
            L = -omega * dt
            b = np.floor((L - edges[0]) / 10).astype(int)
            ok = ok_last & (b >= 0) & (b < len(edges) - 1)
            out[:, c] = np.where(ok, bands[j_last, np.clip(b, 0, len(edges) - 2)], np.nan)
    return out, names


def b0_deg(t_ns):
    """Heliographic latitude of the Earth (deg, +-7.25: 0 in early June and December, +7.25 in early
    September), from the day of year; enough to weight the hole latitude (Exp X3c)."""
    doy = pd.DatetimeIndex(pd.to_datetime(np.asarray(t_ns, dtype=np.int64))).dayofyear.to_numpy()
    return 7.25 * np.sin(2 * np.pi * (doy - 158) / 365.25)


def cm_modified(df, ex, t0, avail, offsets_days, kind, max_gap_h=6.0, lat_sigma=15.0):
    """Exp X3c (idea C): central-meridian area times a property of the hole, past offsets only (k <= 0,
    the face-on CM slice of the image closest before t0 + k, as in cm_timeline).
      lat   area x exp(-((lat_cm30 - B0) / lat_sigma)^2): holes centred near the Earth's heliographic
            latitude feed the ecliptic (Hofmeister et al. 2018; polar extensions mostly do not);
      absB  area x |br_mean| (G): the mean radial field in the hole ~ open flux of the slice (field
            strength relates to peak speed, Hofmeister et al. 2018; needs HMI).
    No hole in the slice -> 0 (not missing); missing property with a hole -> that image is skipped."""
    day, hour = 86400 * 10**9, 3600 * 10**9
    tag = {"lat": "cmL", "absB": "cmB"}[kind]
    offs = [k for k in offsets_days if k <= 0]
    names = [f"{ex}_{tag}{k:+.1f}d" for k in offs]
    out = np.full((len(t0), len(offs)), np.nan, np.float32)
    g = _targets(df, ex)
    if not len(g):
        return out, names
    area = g[f"{ex}_frac_cm15"].to_numpy(np.float64) / 30.0
    if kind == "lat":
        lat = g[f"{ex}_lat_cm30"].to_numpy(np.float64)
        mod = np.where(np.isfinite(lat), np.exp(-((lat - b0_deg(g._t.to_numpy())) / lat_sigma) ** 2), 0.0)
    else:
        col = f"{ex}_br_mean"
        mod = np.abs(g[col].to_numpy(np.float64)) if col in g else np.full(len(g), np.nan)
    v = np.where(area == 0, 0.0, area * mod)
    keep = np.isfinite(v)
    times, v = g._t.to_numpy()[keep], v[keep].astype(np.float32)
    if not len(times):
        return out, names
    cutoff = t0 - avail
    for c, k in enumerate(offs):
        q = np.minimum(t0 + int(round(k * day)), cutoff)
        i = np.searchsorted(times, q, side="right") - 1
        j = np.maximum(i, 0)
        ok = (i >= 0) & ((q - times[j]) <= max_gap_h * hour)
        out[:, c] = np.where(ok, v[j], np.nan)
    return out, names


def build_features(t0_ns, acfg, data_root, table=None, extra_tables=None):
    """t0_ns: int64 ns issue times. Returns (X (N, F) float32 with NaN where no image, names, info).
    acfg.ch_lags (default true): per-extractor features at lags_days. acfg.cmt: {offsets_days, omega,
    max_gap_h}: central-meridian timeline per extractor (cm_timeline, Exp X3d-A); cmt.modifiers
    ([lat, absB], lat_sigma): area x hole property at CM passage (cm_modified, Exp X3c).
    table: an already prepared table (prepare_table) instead of reading data_root (live use).
    extra_tables: {dir: prepared table} for acfg.extra (archive replay); otherwise, with `table`, the extra
    columns are read from `table` itself (live rows carry them), else from data_root / dir."""
    exs = acfg.get("extractors", ["kmunet", "ca", "chm", "vote"])
    lags = acfg.get("lags_days", [0, 1, 2, 3, 4, 5, 6, 27])
    avail = int(acfg.get("availability_min", 18) * 60 * 10**9)
    max_age = int(acfg.get("max_age_h", 14) * 3600 * 10**9)
    day = 86400 * 10**9
    df = table if table is not None else load_table(Path(data_root) / acfg.get("dir", "ch_features"),
                                                    acfg.get("drop_bad_quality", True))
    t0 = np.asarray(t0_ns, dtype=np.int64)
    cols, names, info = [], [], {"n_targets": int(len(df))}
    ch_lags = acfg.get("ch_lags", True)
    for gname, key, feats in groups(df.columns, exs, acfg.get("magnetic", True), acfg.get("global", True),
                                    acfg.get("absolute_brightness", False)):
        if gname != "global" and not ch_lags:
            continue
        feats = [c for c in feats if df[c].notna().any()]       # e.g. logmed* without correction table
        if not feats:
            continue
        g = _targets(df, gname.split("_mag")[0] if gname != "global" else "global", key)
        times = g._t.to_numpy()
        F = g[feats].to_numpy(np.float32)
        info[f"n_{gname}"] = int(len(g))
        for lag in lags:
            cutoff = t0 - avail - lag * day
            i = np.searchsorted(times, cutoff, side="right") - 1
            j = np.maximum(i, 0)
            ok = (i >= 0) & ((cutoff - times[j]) <= max_age) if len(times) else np.zeros(len(t0), bool)
            cols.append(np.where(ok[:, None], F[j], np.nan) if len(times) else np.full((len(t0), len(feats)), np.nan))
            names += [f"{c}_lag{lag}d" for c in feats]
            if lag == lags[0]:
                info[f"coverage_lag0_{gname}"] = float(ok.mean())
    cmt = acfg.get("cmt")
    if cmt:
        offs = cmt.get("offsets_days", [x / 2 for x in range(-12, 10)])          # -6 ... +4.5 d
        for ex in exs:
            if f"{ex}_frac_cm15" not in df:
                continue
            Xc, nc = cm_timeline(df, ex, t0, avail, max_age, offs, cmt.get("omega", 13.2), cmt.get("max_gap_h", 6.0))
            cols.append(Xc)
            names += nc
            info[f"coverage_cmt0_{ex}"] = float(np.isfinite(Xc[:, offs.index(0.0)]).mean()) if 0.0 in offs else np.nan
            for kind in cmt.get("modifiers", []):                       # Exp X3c (idea C)
                Xm, nm = cm_modified(df, ex, t0, avail, offs, kind, cmt.get("max_gap_h", 6.0),
                                     cmt.get("lat_sigma", 15.0))
                cols.append(Xm)
                names += nm
                info[f"coverage_{kind}0_{ex}"] = float(np.isfinite(Xm[:, -1]).mean()) if Xm.shape[1] else np.nan
    for ext in acfg.get("extra") or []:
        # 9 Nov (DINO): extra per-target tables with the same layout (target_utc, t_obs, quality, error +
        # feature columns starting with `prefix`), aligned at the same lags as the coronal-hole features.
        # Offline they are read from DATA/<dir>; live (table given) the columns are in the table's own rows.
        pre = ext["prefix"]
        if extra_tables and ext["dir"] in extra_tables:
            dfe = extra_tables[ext["dir"]]
        elif table is not None:
            dfe = df
        else:
            dfe = load_table(Path(data_root) / ext["dir"], acfg.get("drop_bad_quality", True))
        feats = [c for c in dfe.columns if c.startswith(pre)]
        if not feats:
            continue
        g = dfe[np.isfinite(dfe[feats[0]].to_numpy(float))]
        times = g._t.to_numpy()
        F = g[feats].to_numpy(np.float32)
        info[f"n_{pre}"] = int(len(g))
        for lag in ext.get("lags_days", lags):
            cutoff = t0 - avail - lag * day
            i = np.searchsorted(times, cutoff, side="right") - 1
            j = np.maximum(i, 0)
            ok = (i >= 0) & ((cutoff - times[j]) <= max_age) if len(times) else np.zeros(len(t0), bool)
            cols.append(np.where(ok[:, None], F[j], np.nan) if len(times) else np.full((len(t0), len(feats)), np.nan))
            names += [f"{c}_lag{lag}d" for c in feats]
    X = np.concatenate(cols, axis=1).astype(np.float32)
    if acfg.get("availability_flag", False):
        # 1 where any image feature exists, 0 otherwise (before SDO, 2010-05). Lets a model train on the
        # full in-situ history (2000 ->) with the image features imputed where they are missing: the flag
        # absorbs the offset of the imputed rows, so the image coefficients come from the SDO era (the
        # missing-indicator method). Live it is always 1. Exp X3a.
        flag = np.isfinite(X).any(axis=1).astype(np.float32)
        X, names = np.concatenate([X, flag[:, None]], axis=1), names + ["aia_available"]
        info["frac_available"] = float(flag.mean())
    return X, names, info
