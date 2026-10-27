"""NOAA SWPC ACE real-time (RTSW) monthly hourly archives.

Source: https://sohoftp.nascom.nasa.gov/sdb/ace/monthly/
  YYYYMM_ace_swepam_1h.txt  plasma: density, bulk speed, temperature  <- Benchlab target
  YYYYMM_ace_mag_1h.txt     IMF (GSM): Bx, By, Bz, Bt, lat, lon
Rows are labelled by the start of the hour. Status S: 0 nominal, 1-8 bad, 9 no data.
Each file carries an ":Issued:" header, kept so we can reason about publication time.
"""
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://sohoftp.nascom.nasa.gov/sdb/ace/monthly"
PRODUCTS = {
    "swepam": ["S_swepam", "Np", "Vp", "Tp"],
    "mag": ["S_mag", "Bx_gsm", "By_gsm", "Bz_gsm", "Bt", "B_lat", "B_lon"],
}
MISSING = {"Np": -9999.9, "Vp": -9999.9, "Tp": -1.0e5,
           "Bx_gsm": -999.9, "By_gsm": -999.9, "Bz_gsm": -999.9, "Bt": -999.9,
           "B_lat": -999.9, "B_lon": -999.9}
_ISSUED = re.compile(r"^:Issued:\s+(\d{4}) (\w{3}) (\d{2}) (\d{4}) UT")


def parse_rtsw_file(path, product, status_max=0):
    """Parse one monthly file -> (DataFrame indexed by UTC hour, issued datetime|None).
    status_max: keep the values of rows with status S <= status_max (0 = nominal only, the default and what
    every run before 27 Oct used; 8 = also the "bad data record" rows 1-8 that still carry values, ~12 % of
    the hours in 2021-2025; status 9 = no data is always missing)."""
    cols = PRODUCTS[product]
    rows, issued = [], None
    for line in Path(path).read_text(errors="replace").splitlines():
        m = _ISSUED.match(line)
        if m:
            issued = datetime.strptime(" ".join(m.groups()), "%Y %b %d %H%M").replace(tzinfo=timezone.utc)
            continue
        f = line.split()
        if len(f) != 6 + len(cols) or not f[0].isdigit():
            continue
        ts = datetime(int(f[0]), int(f[1]), int(f[2]), int(f[3][:2]), int(f[3][2:]), tzinfo=timezone.utc)
        rows.append([ts] + [float(x) for x in f[6:]])
    df = pd.DataFrame(rows, columns=["time"] + cols).set_index("time")
    for c in cols[1:]:
        df.loc[np.isclose(df[c], MISSING[c]), c] = np.nan
    s = cols[0]
    bad = df[s] > status_max
    df.loc[bad, cols[1:]] = np.nan          # default: keep only nominal records
    df[s] = df[s].astype("int8")
    return df, issued


def download_month(year, month, product, out_dir, retries=3, timeout=30):
    name = f"{year:04d}{month:02d}_ace_{product}_1h.txt"
    dest = Path(out_dir) / name
    for k in range(retries):
        try:
            with urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=timeout) as r:
                data = r.read()
            dest.write_bytes(data)
            return dest
        except Exception as exc:  # noqa: BLE001
            if k == retries - 1:
                raise RuntimeError(f"{name}: {exc}") from exc
            time.sleep(1 + k)


def load_rtsw(rtsw_dir, products=("swepam", "mag"), status_max=0):
    """Concatenate all monthly files in rtsw_dir into one hourly DataFrame.

    Adds column `issued_<product>` with each row's file publication time.
    """
    rtsw_dir = Path(rtsw_dir)
    frames = []
    for p in products:
        parts = []
        for f in sorted(rtsw_dir.glob(f"*_ace_{p}_1h.txt")):
            df, issued = parse_rtsw_file(f, p, status_max)
            df[f"issued_{p}"] = pd.Timestamp(issued) if issued else pd.NaT
            parts.append(df)
        if parts:
            d = pd.concat(parts)
            frames.append(d[~d.index.duplicated(keep="last")])
    out = pd.concat(frames, axis=1).sort_index()
    full = pd.date_range(out.index[0], out.index[-1], freq="1h", tz="UTC")
    out = out.reindex(full)
    out.index.name = "time"
    return out
