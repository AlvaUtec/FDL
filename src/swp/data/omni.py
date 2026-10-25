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


def clean(df):
    """Impossible values -> NaN (single-point spikes and magnetosheath leftovers that OMNI warns about)."""
    out = df.copy()
    for c, (lo, hi) in LIMITS.items():
        if c in out:
            x = out[c]
            out[c] = x.where((x >= lo) & (x <= hi))
    return out


EDGES = np.arange(250.0, 851.0, 25.0)  # 25 km/s speed bins for the calibration curve


def calibration_factors(omni, ace, period, edges=EDGES, min_hours=100):
    """Smooth calibration curve ACE RTSW / OMNI of N and T as a function of the OMNI speed, over the
    overlap `period` (both series exist): OMNI densities and temperatures are normalised to Wind/SWE,
    the live inputs and the target are ACE real time. Median log ratio per 25 km/s bin (bins with fewer
    than min_hours take the nearest valid bin); apply_calibration interpolates linearly in V, so there is
    no jump at bin edges (a step at 350 km/s would fake density jumps when the speed crosses it).
    Also returns the median N and T ratio per year (does the ACE scale drift?)."""
    lo, hi = (pd.Timestamp(x, tz="UTC") for x in period)
    o = omni[(omni.index >= lo) & (omni.index <= hi)]
    j = o.join(ace[["N", "T", "V"]], how="inner", rsuffix="_ace")
    v = j["V"].to_numpy(float)
    centers = (edges[:-1] + edges[1:]) / 2
    b = np.digitize(v, edges) - 1
    fac = {"v": centers.tolist()}
    for c in ("N", "T"):
        r = np.log(j[f"{c}_ace"].to_numpy(float) / j[c].to_numpy(float))
        ok = np.isfinite(r) & np.isfinite(v)
        med, cnt = np.full(len(centers), np.nan), np.zeros(len(centers), int)
        for k in range(len(centers)):
            m = ok & (b == k)
            cnt[k] = int(m.sum())
            if cnt[k] >= min_hours:
                med[k] = np.median(r[m])
        good = np.flatnonzero(np.isfinite(med))
        if len(good) == 0:
            med[:] = 0.0
        else:
            for k in np.flatnonzero(~np.isfinite(med)):
                med[k] = med[good[np.argmin(np.abs(good - k))]]
        fac[c] = np.exp(med).tolist()
        fac[f"n_{c}"] = cnt.tolist()
        yr = pd.Series(r[ok], index=j.index[ok]).groupby(j.index[ok].year).median()
        fac[f"{c}_by_year"] = {int(y): round(float(np.exp(x)), 3) for y, x in yr.items()}
    return fac


def apply_calibration(df, fac):
    out = df.copy()
    v = out["V"].to_numpy(float)
    v = np.where(np.isfinite(v), v, 400.0)
    for c in ("N", "T"):
        out[c] = out[c] * np.interp(v, fac["v"], fac[c])
    return out


def summary(fac):
    """Short text of the curve at a few speeds and of the yearly N ratio."""
    at = {s: (round(float(np.interp(s, fac["v"], fac["N"])), 3), round(float(np.interp(s, fac["v"], fac["T"])), 3))
          for s in (300, 350, 400, 450, 500, 600, 700)}
    return f"(N, T) factor at V = {at}; N ratio by year {fac.get('N_by_year')}"


def load_omni(path):
    """The parsed parquet written by scripts/download_omni.py."""
    df = pd.read_parquet(Path(path))
    df.index = pd.DatetimeIndex(df.index, name="time")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df
