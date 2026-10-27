"""Hourly ACE (the scored NOAA SWPC ACE/SWEPAM 1-hour product) for one issue time, with the t0 rule.

Live: the monthly files of sohoftp (sdb/ace/monthly/YYYYMM_ace_{swepam,mag}_1h.txt) for the ~14 months
before t0. Each file is rewritten every hour (~HH:17) and the row labelled t (mean of t .. t+59 min)
appears at ~t + 1 h 17 min (F0, rtsw probe 26 Oct). The tournament rule is "the fetch may happen after t0;
the information may not": a row is kept only if t + pub_delay <= t0 (default 77 min, so the last row is
t0 - 2 h), even if the downloaded copy of the file was rewritten after t0 (row-level reading of the rule,
asked to the organizers on 26 Oct). Archive: the same frame from the local monthly archive (replay /
parity tests), with the same rule or the training assumption (last row t0 - lag).
"""
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.ace_rtsw import BASE_URL, parse_rtsw_file
from ..data.frame import CHANNELS

HIST_MONTHS = 14


def months_back(t0, n=HIST_MONTHS):
    t = pd.Timestamp(t0).tz_convert("UTC")
    m = pd.Period(year=t.year, month=t.month, freq="M")
    return [(m - k) for k in range(n - 1, -1, -1)]


def _get(url, timeout=20, tries=3):
    import time
    import urllib.request
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fdl-swp-live"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1 + k)
    raise RuntimeError(f"{url}: {err}")


def to_frame(sw, mg, index):
    """swepam / mag tables (parse_rtsw_file) -> the training frame columns V N T Bt Bz on `index`."""
    out = pd.DataFrame(index=index)
    out["V"] = sw["Vp"].reindex(index) if len(sw) else np.nan
    out["N"] = sw["Np"].reindex(index) if len(sw) else np.nan
    out["T"] = sw["Tp"].reindex(index) if len(sw) else np.nan
    out["Bt"] = mg["Bt"].reindex(index) if len(mg) else np.nan
    out["Bz"] = mg["Bz_gsm"].reindex(index) if len(mg) else np.nan
    out = out[CHANNELS].astype("float32")
    out.index.name = "time"
    return out


def apply_rule(frame, t0, pub_delay_min=77):
    """Blank every row that was not published at t0 (label + pub_delay > t0)."""
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    late = frame.index + pd.Timedelta(minutes=pub_delay_min) > t0
    out = frame.copy()
    out.loc[late, :] = np.nan
    return out


def hourly_index(t0, hours_before):
    t0 = pd.Timestamp(t0).tz_convert("UTC").floor("h")
    return pd.date_range(t0 - pd.Timedelta(hours=hours_before), t0, freq="1h", unit="ns", name="time")


def live_frame(t0, work_dir, pub_delay_min=77, n_months=HIST_MONTHS, get=_get):
    """Download the monthly swepam + mag files and build the frame up to t0 (inclusive, blanked rows NaN).
    Returns (frame, report). A month that fails to download is reported and left missing."""
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    rep = {"files": [], "pub_delay_min": pub_delay_min}
    tabs = {"swepam": [], "mag": []}
    for m in months_back(t0, n_months):
        for prod in ("swepam", "mag"):
            name = f"{m.year:04d}{m.month:02d}_ace_{prod}_1h.txt"
            info = {"file": name}
            try:
                data = get(f"{BASE_URL}/{name}")
                p = work / name
                p.write_bytes(data)
                df, issued = parse_rtsw_file(p, prod)
                tabs[prod].append(df)
                info.update(ok=True, rows=len(df), issued=str(issued) if issued else None)
            except Exception as e:  # noqa: BLE001
                info.update(ok=False, error=f"{type(e).__name__}: {e}"[:200])
            rep["files"].append(info)
    from .features import HIST_H
    idx = hourly_index(t0, HIST_H + 48)
    cat = lambda xs: pd.concat(xs).sort_index().pipe(lambda d: d[~d.index.duplicated(keep="last")]) if xs else pd.DataFrame()  # noqa: E731
    sw, mg = cat(tabs["swepam"]), cat(tabs["mag"])
    for d in (sw, mg):
        if len(d):
            d.index = pd.DatetimeIndex(d.index).tz_convert("UTC").as_unit("ns")
    frame = apply_rule(to_frame(sw, mg, idx), t0, pub_delay_min)
    rep.update(summary(frame, t0))
    # last hourly row NOAA had published at t0 (whatever its status): later hours may be rebuilt from rtsw;
    # earlier missing ones (status 9 = no data, or status 1-8 = "bad data record", which our parser blanks)
    # stay missing, because the models were trained with exactly those hours missing
    pub = sw.index[sw.index + pd.Timedelta(minutes=pub_delay_min) <= t0] if len(sw) else []
    rep["last_row_published"] = str(pub.max()) if len(pub) else None
    return frame, rep


def archive_frame(t0, full_frame, mode="live", lag_h=1, pub_delay_min=77, hours_before=None):
    """The frame a past t0 would have seen, cut from a local archive frame (swp.data.frame.load_frame).
    mode 'live': the publication rule (last row t0 - 2 h); 'train': rows <= t0 - lag_h (training assumption)."""
    from .features import HIST_H
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    hb = hours_before or HIST_H + 48
    idx = hourly_index(t0, hb)
    fr = full_frame[list(CHANNELS)].reindex(idx)
    if mode == "train":
        fr.loc[fr.index > t0 - pd.Timedelta(hours=lag_h), :] = np.nan
    else:
        fr = apply_rule(fr, t0, pub_delay_min)
    return fr


def gap_hours(frame, t0):
    """Hours of missing speed between the last valid row and t0 - 1 h (0 = the t0 - 1 h row exists)."""
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    v = frame["V"]
    v = v[v.index <= t0 - pd.Timedelta(hours=1)]
    last = v.last_valid_index()
    if last is None:
        return 10**6
    return int(round((t0 - pd.Timedelta(hours=1) - last).total_seconds() / 3600))


def summary(frame, t0):
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    v = frame["V"]
    last = v.last_valid_index()
    out = {"last_valid_V": str(last) if last is not None else None, "gap_h": gap_hours(frame, t0)}
    for h in (24, 168, 27 * 24, 365 * 24):
        w = v[v.index > t0 - timedelta(hours=h)]
        out[f"valid_frac_{h}h"] = float(np.isfinite(w.to_numpy()).mean()) if len(w) else 0.0
    return out

