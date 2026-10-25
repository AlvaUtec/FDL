"""NASA SPDF OMNI2 hourly (low-resolution OMNI), used to extend the in-situ training history back to
the 1960s (Exp X10, 25 Oct 2026).

Source: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_YYYY.dat, format in omni2.text
(55 words per record). Words used: 1 year, 2 decimal day, 3 hour, 9 field magnitude average |B|
(fill 999.9), 17 Bz GSM (999.9), 23 proton temperature (9999999.), 24 proton density (999.9),
25 plasma flow speed (9999.). Multi-spacecraft (IMP, ISEE, Wind, ACE ...), hourly averages of data
time-shifted to the Earth's bow shock nose (~1 h ahead of L1); coverage of plasma before 1995 is
patchy (gaps of days are common). Rows are labelled by the start of the hour.
"""
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"
WORDS = {"Bt": (8, 999.9), "Bz": (16, 999.9), "T": (22, 9999999.0), "N": (23, 999.9), "V": (24, 9999.0)}


def parse_omni2(text):
    """OMNI2 records -> DataFrame indexed by UTC hour with V, N, T, Bt, Bz (NaN for fill values)."""
    rows = []
    for line in text.splitlines():
        f = line.split()
        if len(f) != 55:
            continue
        rows.append([int(f[0]), int(f[1]), int(f[2])] + [float(f[i]) for i, _ in WORDS.values()])
    if not rows:
        return pd.DataFrame(columns=list(WORDS), index=pd.DatetimeIndex([], tz="UTC", name="time"))
    a = np.array(rows, dtype=np.float64)
    t = (pd.to_datetime(a[:, 0].astype(int).astype(str), format="%Y", utc=True)
         + pd.to_timedelta(a[:, 1] - 1, unit="D") + pd.to_timedelta(a[:, 2], unit="h"))
    out = {}
    for j, (name, (_, fill)) in enumerate(WORDS.items()):
        x = a[:, 3 + j]
        out[name] = np.where(np.abs(x - fill) < 1e-6 * max(1.0, fill) + 1e-3, np.nan, x)
    df = pd.DataFrame(out, index=pd.DatetimeIndex(t, name="time"))
    df.loc[df["T"] <= 0, "T"] = np.nan
    df.loc[df["N"] <= 0, "N"] = np.nan
    return df[~df.index.duplicated()].sort_index()


LIMITS = {"V": (200.0, 1200.0), "N": (0.05, 100.0), "T": (1e3, 5e6), "Bt": (0.0, 200.0), "Bz": (-200.0, 200.0)}
SPEED_BINS = (350.0, 450.0)            # the bins OMNI used for its Wind normalisation (omni2_doc_addition)


def clean(df):
    """Impossible values -> NaN (single-point spikes and magnetosheath leftovers that OMNI warns about)."""
    out = df.copy()
    for c, (lo, hi) in LIMITS.items():
        if c in out:
            x = out[c]
            out[c] = x.where((x >= lo) & (x <= hi))
    return out


def speed_bin(v):
    return np.digitize(np.asarray(v, float), SPEED_BINS)        # 0: < 350, 1: 350-450, 2: > 450 (NaN -> 2)


def calibration_factors(omni, ace, period):
    """Median ratio ACE RTSW / OMNI of N and T per OMNI speed bin over the overlap `period` (both series
    exist): OMNI densities and temperatures are normalised to Wind/SWE, the live inputs and the target
    are ACE real-time. Returns {"N": [f0, f1, f2], "T": [...], "n_hours": [...]} (median of log ratios)."""
    lo, hi = (pd.Timestamp(x, tz="UTC") for x in period)
    o = omni[(omni.index >= lo) & (omni.index <= hi)]
    j = o.join(ace[["N", "T", "V"]], how="inner", rsuffix="_ace")
    fac = {"N": [], "T": [], "n_hours": []}
    b = speed_bin(j["V"])
    for k in range(3):
        m = (b == k) & np.isfinite(j["V"])
        nh = []
        for c in ("N", "T"):
            r = np.log(j.loc[m, f"{c}_ace"] / j.loc[m, c])
            r = r[np.isfinite(r)]
            fac[c].append(float(np.exp(np.median(r))) if len(r) > 100 else 1.0)
            nh.append(int(len(r)))
        fac["n_hours"].append(min(nh))
    return fac


def apply_calibration(df, fac):
    out = df.copy()
    b = speed_bin(out["V"])
    for c in ("N", "T"):
        out[c] = out[c] * np.asarray(fac[c])[b]
    return out


def load_omni(path):
    """The parsed parquet written by scripts/download_omni.py."""
    df = pd.read_parquet(Path(path))
    df.index = pd.DatetimeIndex(df.index, name="time")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df
