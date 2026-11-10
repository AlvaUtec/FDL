"""Hourly ACE (the scored NOAA SWPC ACE/SWEPAM 1-hour product) for one issue time, with the t0 rule.

Live: the monthly files of sohoftp (sdb/ace/monthly/YYYYMM_ace_{swepam,mag}_1h.txt) for the ~14 months
before t0. Each file is rewritten every hour (~HH:17) and the row labelled t (mean of t .. t+59 min)
appears at ~t + 1 h 17 min (F0, rtsw probe 26 Oct). The tournament rule is "the fetch may happen after t0;
the information may not". Per downloaded file (27 Oct, probe: files are issued at ~HH:10, sometimes an hour
is skipped): if its ":Issued:" time is <= t0 the copy is exactly what existed at t0 and all its rows are
used; if it was rewritten after t0, a row is kept only if t + pub_delay <= t0 (default 77 min, so the last
row is t0 - 2 h; row-level reading of the rule, asked to the organizers on 26 Oct). Archive: the same frame
from the local monthly archive (replay / parity tests), with the same rule or the training assumption
(last row t0 - lag). status_max: as swp.data.ace_rtsw.parse_rtsw_file (0 = nominal rows only, as training;
8 only with models trained with data.status_max 8).
"""
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.ace_rtsw import BASE_URL, parse_rtsw_file
from ..data.frame import CHANNELS

HIST_MONTHS = 14


SOHO_DOWN_AFTER = 4     # newest monthly files that must all fail before sohoftp is considered down
SWPC_JSON = {"swepam": "https://services.swpc.noaa.gov/json/ace/swepam/ace_swepam_1h.json",
             "mag": "https://services.swpc.noaa.gov/json/ace/mag/ace_mag_1h.json"}
_JSON_COLS = {"swepam": {"S_swepam": "dsflag", "Np": "dens", "Vp": "speed", "Tp": "temperature"},
              "mag": {"S_mag": "dsflag", "Bx_gsm": "gsm_bx", "By_gsm": "gsm_by", "Bz_gsm": "gsm_bz",
                      "Bt": "bt", "B_lat": "gsm_lat", "B_lon": "gsm_lon"}}


def swpc_json_table(raw, product, status_max=0):
    """SWPC JSON (services.swpc.noaa.gov/json/ace/<product>/ace_<product>_1h.json, last ~30 days) -> the
    same table as parse_rtsw_file: same columns, values rounded as in the monthly file, rows with status
    > status_max blanked; the hours the file marks status 9 (no data) are simply absent from the JSON."""
    import json
    cols = _JSON_COLS[product]
    rec = json.loads(raw)
    rows = []
    for r in rec:
        try:
            t = pd.Timestamp(r["time_tag"]).tz_localize("UTC")
        except Exception:  # noqa: BLE001
            continue
        rows.append([t] + [np.nan if r.get(k) is None else float(r[k]) for k in cols.values()])
    names = list(cols)
    df = pd.DataFrame(rows, columns=["time"] + names).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    for c in names[1:]:
        if c == "Tp":                                # file: 3 significant digits (e.g. 2.74e+05)
            df[c] = df[c].map(lambda x: float(f"{x:.2e}") if np.isfinite(x) else np.nan)
        else:
            df[c] = df[c].round(1)
    s = names[0]
    df[s] = df[s].fillna(9)
    df.loc[df[s] > status_max, names[1:]] = np.nan
    df[s] = df[s].astype("int8")
    return df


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
    raise RuntimeError(f"{url}: {err}") from err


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


def published_rows(df, issued, t0, pub_delay_min=77):
    """Bool mask of the rows of one parsed file that were public at t0: all rows (up to t0 - 1 h) if the
    file was issued by t0, else the rows with label + pub_delay <= t0."""
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    if issued is not None:
        iss = pd.Timestamp(issued)
        iss = iss.tz_localize("UTC") if iss.tzinfo is None else iss.tz_convert("UTC")
        if iss <= t0:
            return np.asarray(idx <= t0 - pd.Timedelta(hours=1))
    return np.asarray(idx + pd.Timedelta(minutes=pub_delay_min) <= t0)


def live_frame(t0, work_dir, pub_delay_min=77, n_months=HIST_MONTHS, get=_get, status_max=0):
    """Download the monthly swepam + mag files and build the frame up to t0 (inclusive, blanked rows NaN).
    Returns (frame, report). A month that fails to download is reported and left missing."""
    t0 = pd.Timestamp(t0).tz_convert("UTC")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    rep = {"files": [], "pub_delay_min": pub_delay_min, "status_max": status_max}
    tabs = {"swepam": [], "mag": []}
    pub_labels = []
    failed = {"swepam": [], "mag": []}           # months whose monthly file could not be used (10 Nov)
    n_tried = n_ok = 0
    # newest month first (the result does not depend on the order: the tables are concatenated and sorted);
    # if sohoftp is down (the 4 newest files all fail) the older months are not even tried (10 Nov: a hanging
    # server would otherwise eat 28 files x 3 tries x 20 s) and the SWPC JSON below covers the last ~30 days
    for m in reversed(months_back(t0, n_months)):
        for prod in ("swepam", "mag"):
            name = f"{m.year:04d}{m.month:02d}_ace_{prod}_1h.txt"
            info = {"file": name}
            if n_ok == 0 and n_tried >= SOHO_DOWN_AFTER:
                info.update(ok=False, error="skipped: sohoftp down (the newest files all failed)")
                rep["files"].append(info)
                failed[prod].append(m)
                continue
            n_tried += 1
            try:
                data = get(f"{BASE_URL}/{name}")
                p = work / name
                p.write_bytes(data)
                df, issued = parse_rtsw_file(p, prod, status_max)
                ok = published_rows(df, issued, t0, pub_delay_min)
                if len(df):
                    df = df.astype("float64")
                    df.loc[~ok, :] = np.nan              # not public at t0 (row-level rule)
                if prod == "swepam" and ok.any():        # last row public at t0, whatever its status
                    pub_labels.append(pd.DatetimeIndex(df.index[ok]).max())
                tabs[prod].append(df)
                iss = pd.Timestamp(issued) if issued else None
                if iss is not None and iss.tzinfo is None:
                    iss = iss.tz_localize("UTC")
                info.update(ok=True, rows=len(df), issued=str(issued) if issued else None,
                            issued_by_t0=bool(iss is not None and iss <= t0), rows_public=int(ok.sum()))
                n_ok += 1
            except Exception as e:  # noqa: BLE001
                info.update(ok=False, error=f"{type(e).__name__}: {e}"[:200])
                failed[prod].append(m)
            rep["files"].append(info)
    rep["files"].reverse()                       # oldest first, as before
    # 10 Nov, fallback only: months whose monthly file failed are taken from the SWPC JSON of the same
    # product (same values rounded as in the file, same status flags; ~30 days; checked 10 Nov over 589 h:
    # |dV| <= 0.05 km/s, status identical), with the row-level publication rule (label + 77 min <= t0).
    # Nothing changes when every monthly file downloads.
    for prod in ("swepam", "mag"):
        if not failed[prod]:
            continue
        info = {"product": prod, "months": [str(m) for m in failed[prod]]}
        try:
            df = swpc_json_table(get(SWPC_JSON[prod]), prod, status_max)
            months = pd.PeriodIndex(df.index.tz_convert(None), freq="M") if len(df) else []
            df = df[months.isin(failed[prod])] if len(df) else df
            ok = published_rows(df, None, t0, pub_delay_min) if len(df) else np.zeros(0, bool)
            if len(df):
                df = df.astype("float64")
                df.loc[~ok, :] = np.nan
                if prod == "swepam" and ok.any():
                    pub_labels.append(pd.DatetimeIndex(df.index[ok]).max())
                tabs[prod].append(df)
            info.update(ok=True, rows=int(len(df)), rows_public=int(np.sum(ok)))
        except Exception as e:  # noqa: BLE001
            info.update(ok=False, error=f"{type(e).__name__}: {e}"[:200])
        rep.setdefault("swpc_json", []).append(info)
    from .features import HIST_H
    idx = hourly_index(t0, HIST_H + 48)
    cat = lambda xs: pd.concat(xs).sort_index().pipe(lambda d: d[~d.index.duplicated(keep="last")]) if xs else pd.DataFrame()  # noqa: E731
    sw, mg = cat(tabs["swepam"]), cat(tabs["mag"])
    for d in (sw, mg):
        if len(d):
            d.index = pd.DatetimeIndex(d.index).tz_convert("UTC").as_unit("ns")
    frame = to_frame(sw, mg, idx)
    frame.loc[frame.index > t0 - pd.Timedelta(hours=1), :] = np.nan
    rep.update(summary(frame, t0))
    # last hourly row NOAA had published at t0 (whatever its status): later hours may be rebuilt from rtsw;
    # earlier missing ones (status 9 = no data, or status > status_max = "bad data record", which the parser
    # blanks) stay missing, because the models were trained with exactly those hours missing
    last = max(pub_labels) if pub_labels else None
    if last is not None:
        last = pd.Timestamp(last)
        last = last.tz_localize("UTC") if last.tzinfo is None else last.tz_convert("UTC")
    rep["last_row_published"] = str(last) if last is not None else None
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

