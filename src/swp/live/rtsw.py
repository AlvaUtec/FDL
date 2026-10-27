"""Task 30 / stage C4 (draft 26 Oct; margins tuned with the rtsw probe, stage C2): rebuild missing hourly
ACE rows from the SWPC real-time 1-minute JSON, using only minutes published before t0.

services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json and rtsw_mag_1m.json hold the last ~24 h of 1-minute
data of several spacecraft (ACE, SOLAR1 = the active one since 2026, IMAP), ~5-10 min behind real time.
NOAA's hourly product is the mean of the minutes of the hour, so the hour t0 - 1 h (published only at
~t0 + 17 min, too late) and any hour missing in the hourly files can be rebuilt as the mean of the minutes
of that hour with time_tag <= t0 - margin (the publication delay of the feed: median 6.6 min, max 13.6 min in
the probe of 26-27 Oct, so 15 min by default). Only cells that are
missing in the hourly frame are filled; a cell needs >= min_minutes valid minutes from one spacecraft,
taken in the priority order of `sources` (ACE first: it is the scored instrument). X7 (26 Oct): the filled
last hour (V and Bt, the fields the feed carried in F0) recovers ~85 % of the cost of the missing hour on
leads 1-24 h if exact, ~70 % with a 5 km/s error.
"""
import json

import numpy as np
import pandas as pd

URLS = {"wind": "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json",
        "mag": "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"}
FIELDS = {"V": ("wind", ["proton_speed", "speed"]), "N": ("wind", ["proton_density", "density"]),
          "T": ("wind", ["proton_temperature", "temperature"]), "Bt": ("mag", ["bt"]),
          "Bz": ("mag", ["bz_gsm", "bz"])}


def records(raw):
    """JSON bytes -> DataFrame (time UTC, source, numeric fields)."""
    js = json.loads(raw)
    if js and isinstance(js[0], list):                     # header row + rows
        js = [dict(zip(js[0], r)) for r in js[1:]]
    df = pd.DataFrame(js)
    if df.empty or "time_tag" not in df:
        return pd.DataFrame(columns=["time", "source"])
    t = pd.to_datetime(df["time_tag"], utc=True, errors="coerce")
    df = df.assign(time=t, source=df.get("source", "unknown").astype(str).str.upper()).dropna(subset=["time"])
    return df


def hourly(wind, mag, t0, fill_hours=24, margin_min=15, min_minutes=30, sources=("ACE", "SOLAR1", "IMAP"),
           offsets=None):
    """Hourly means for the hours t0 - fill_hours .. t0 - 1 h from the minutes published by t0 - margin.
    Returns (values DataFrame index = hour start, columns V N T Bt Bz; sources DataFrame of the same shape
    with the spacecraft used, '' where no value)."""
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    hours = pd.date_range(t0 - pd.Timedelta(hours=fill_hours), t0 - pd.Timedelta(hours=1), freq="1h",
                          unit="ns", name="time")
    cut = t0 - pd.Timedelta(minutes=margin_min)
    vals = pd.DataFrame(np.nan, index=hours, columns=list(FIELDS))
    srcs = pd.DataFrame("", index=hours, columns=list(FIELDS))
    dfs = {"wind": wind, "mag": mag}
    offsets = offsets or {}
    for col, (prod, keys) in FIELDS.items():
        df = dfs[prod]
        if df is None or df.empty:
            continue
        key = next((k for k in keys if k in df.columns), None)
        if key is None:
            continue
        d = df[(df.time <= cut) & (df.time >= hours[0])]
        x = pd.to_numeric(d[key], errors="coerce")
        d = d.assign(x=x, hour=d.time.dt.floor("h"))[np.isfinite(x)]
        for src in sources:
            g = d[d.source == src].groupby("hour").x.agg(["mean", "count"])
            g = g[g["count"] >= min_minutes]
            todo = [h for h in g.index if h in vals.index and not np.isfinite(vals.at[h, col])]
            for h in todo:
                vals.at[h, col] = g.at[h, "mean"] + offsets.get(src, {}).get(col, 0.0)
                srcs.at[h, col] = src
    return vals, srcs


def fill(frame, t0, wind, mag, after=None, **kw):
    """Fill the missing cells of `frame` (hourly, V N T Bt Bz) for the last fill_hours hours before t0.
    after: only hours later than this (default: all missing hours of the window). Live uses the last hourly
    row NOAA had published at t0: published hours that are missing for us (status 9 = no data, or status 1-8,
    which the parser blanks) stay missing, as in training (see forecast.py).
    Returns (filled frame, report)."""
    vals, srcs = hourly(wind, mag, t0, **kw)
    dtypes = frame.dtypes.to_dict()
    out = frame.astype("float64")              # pandas 3 refuses lossy float64 -> float32 cell writes
    rep = {"filled": {}, "sources": {}}
    for col in vals.columns:
        if col not in out:
            continue
        idx = [h for h in vals.index if h in out.index and not np.isfinite(out.at[h, col]) and np.isfinite(vals.at[h, col])
               and (after is None or h > after)]
        for h in idx:
            out.at[h, col] = vals.at[h, col]
        rep["filled"][col] = len(idx)
        used = srcs.loc[idx, col].value_counts().to_dict() if idx else {}
        rep["sources"][col] = {str(k): int(v) for k, v in used.items()}
    last = pd.Timestamp(t0).tz_convert("UTC") - pd.Timedelta(hours=1)
    rep["last_hour_V"] = float(out.at[last, "V"]) if last in out.index and np.isfinite(out.at[last, "V"]) else None
    rep["last_hour_V_source"] = srcs.at[last, "V"] if last in srcs.index else ""
    return out.astype(dtypes), rep


def fetch(get):
    """Download both feeds -> (wind records, mag records, report)."""
    out, rep = {}, {}
    for k, url in URLS.items():
        try:
            out[k] = records(get(url))
            rep[k] = {"ok": True, "n": int(len(out[k])), "fields": sorted(out[k].columns.astype(str).tolist()),
                      "last": str(out[k].time.max()) if len(out[k]) else None}
        except Exception as e:  # noqa: BLE001
            out[k] = None
            rep[k] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
    return out.get("wind"), out.get("mag"), rep
