"""Solar-cycle-phase features (24 Oct 2026, after the holdout diagnosis).

A Ridge trained on 2010-2016 only (cycle 24) was 10 % worse than one trained on 2000-2016 in the
2025-26 holdout (cycle 25 decline): the models need to know where in the ~11-year cycle they are.
Inputs: monthly sunspot number and F10.7 of NOAA SWPC (scripts/download_solar_indices.py). Only
TRAILING means of complete months published before t0 are used (month end + publish_lag_days <= t0);
the official smoothed values are centred 13-month means (they use future months) and are never used.

Features (per index, ssn and f107):
  <i>_mean_3m, <i>_mean_13m   trailing means (activity level)
  <i>_trend_12m              mean of the last 6 months minus the 6 before (rising > 0, declining < 0):
                             separates the rise and the decline of a cycle at the same activity level
"""
from pathlib import Path

import numpy as np
import pandas as pd

INDICES = ("ssn", "f107")


def load_monthly(root):
    f = Path(root) / "solar_indices" / "monthly.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing (run scripts/download_solar_indices.py)")
    df = pd.read_csv(f)
    df["end"] = (pd.to_datetime(df.month + "-01", utc=True) + pd.offsets.MonthBegin(1))
    return df.sort_values("end").reset_index(drop=True)


def build_features(t0_ns, scfg, data_root, monthly=None):
    """t0_ns: int64 ns issue times -> (X (N, F) float32, names, info)."""
    df = load_monthly(data_root) if monthly is None else monthly
    lag = pd.Timedelta(days=scfg.get("publish_lag_days", 7))
    t0 = pd.to_datetime(np.asarray(t0_ns, dtype=np.int64), utc=True)
    ends = df["end"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    avail = (t0 - lag).as_unit("ns").asi8
    last = np.searchsorted(ends, avail, side="right") - 1          # last month published before t0
    cols, names = [], []
    for ix in scfg.get("indices", list(INDICES)):
        v = df[ix].to_numpy(np.float64)
        csum = np.concatenate([[0.0], np.nancumsum(v)])
        cnt = np.concatenate([[0], np.cumsum(np.isfinite(v))])

        def mean(k_end, n):                                         # mean of months (k_end-n, k_end]
            lo = np.clip(k_end - n + 1, 0, None)
            hi = k_end + 1
            c = cnt[hi] - cnt[lo]
            return np.where((k_end >= n - 1) & (c >= max(1, n // 2)), (csum[hi] - csum[lo]) / np.maximum(c, 1), np.nan)

        ok = last >= 0
        k = np.where(ok, last, 0)
        m3, m13 = mean(k, 3), mean(k, 13)
        trend = mean(k, 6) - mean(k - 6, 6)
        for arr, nm in ((m3, "mean_3m"), (m13, "mean_13m"), (trend, "trend_12m")):
            cols.append(np.where(ok, arr, np.nan).astype(np.float32))
            names.append(f"{ix}_{nm}")
    X = np.stack(cols, axis=1)
    info = {"last_month_used": str(df.month.iloc[int(last.max())]) if (last >= 0).any() else None}
    return X, names, info
