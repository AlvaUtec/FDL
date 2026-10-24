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
    df = df[(df.error == "") & df.t_obs.notna()]
    if drop_bad_quality:
        df = df[df.quality == 0]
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


def build_features(t0_ns, acfg, data_root):
    """t0_ns: int64 ns issue times. Returns (X (N, F) float32 with NaN where no image, names, info)."""
    exs = acfg.get("extractors", ["kmunet", "ca", "chm", "vote"])
    lags = acfg.get("lags_days", [0, 1, 2, 3, 4, 5, 6, 27])
    avail = int(acfg.get("availability_min", 18) * 60 * 10**9)
    max_age = int(acfg.get("max_age_h", 14) * 3600 * 10**9)
    day = 86400 * 10**9
    df = load_table(Path(data_root) / acfg.get("dir", "ch_features"), acfg.get("drop_bad_quality", True))
    t0 = np.asarray(t0_ns, dtype=np.int64)
    cols, names, info = [], [], {"n_targets": int(len(df))}
    for gname, key, feats in groups(df.columns, exs, acfg.get("magnetic", True), acfg.get("global", True),
                                    acfg.get("absolute_brightness", False)):
        feats = [c for c in feats if df[c].notna().any()]       # e.g. logmed* without correction table
        if not feats:
            continue
        g = df[np.isfinite(df[key].to_numpy(float))]
        if gname.startswith("vote") and "has171" in g:
            # vote = 2 of {kmunet, ca, chm}: only targets with all three (171 at 11:40 / 23:40). Files
            # extracted before 22 Oct 2026 also hold a 2-of-2 vote at 05:40 / 17:40: never use it, so the
            # definition does not change with the hour of the issue time (like chm, the 06 / 18 UT issues
            # take the target 6 h earlier).
            g = g[g.has171.to_numpy(float) == 1]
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
